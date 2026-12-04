"""Regression tests for macro replay fixes (Defects A/B/C/D/E) with zero real OS input."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import threading
import time
import unittest
from unittest.mock import patch

from src.autopilot import macro_runner as mr


class _FakeInteraction:
    def __init__(self):
        self.hwnd = 0
        self.events = []

    def send_key_down(self, key, activate=False):
        self.events.append(('down', key))
        return True

    def send_key_up(self, key):
        self.events.append(('up', key))
        return True


class _FakeFlight:
    def __init__(self):
        self.released = 0

    def release_all(self):
        self.released += 1


class _FakeTask:
    def __init__(self, *, headings=(), screen='world', config=None, guard_results=None):
        self.storage_root = Path('.')
        self.config = dict(config or {'飞行速度(单位)': 800.0, '地面速度(单位)': 300.0})
        self._patrol_last_world_frame = None
        self._flight = _FakeFlight()
        self.executor = SimpleNamespace(interaction=_FakeInteraction(), hwnd=0)
        self._headings = list(headings)
        self._screen = screen
        self._guard_results = list(guard_results) if guard_results is not None else [True]
        self.frames_taken = 0
        self.sent_mouse = []
        self.logs = []
        self.guard_calls = 0

    def _patrol_budget(self):
        return None

    def _patrol_control_config(self):
        return {'mode': 'fixed_wasd'}

    def _first_stage(self, msg):
        self.logs.append(msg)

    def log_info(self, msg, notify=False):
        self.logs.append(msg)

    def next_frame(self):
        self.frames_taken += 1
        return f'frame-{self.frames_taken}'

    def _diagnostic_screen(self, frame):
        return self._screen

    def active_and_send_mouse_delta(self, dx, dy, activate=False, steps=3, delay=0.005):
        self.sent_mouse.append((dx, dy))
        return True

    def sleep(self, sec):
        pass

    def _patrol_ground_guard(self):
        self.guard_calls += 1
        if len(self._guard_results) > 1:
            return self._guard_results.pop(0)
        return self._guard_results[0]


class _SeqArrow:
    def __init__(self, headings):
        self._it = iter(headings)

    def read_robust_frame(self, frame):
        try:
            h = next(self._it)
        except StopIteration:
            return SimpleNamespace(accepted=False, heading=None)
        return SimpleNamespace(accepted=True, heading=h)


class MacroReplayFixesTests(unittest.TestCase):
    def test_a_within_8deg_does_not_move_mouse(self):
        task = _FakeTask()
        seq = _SeqArrow([6.5])
        with patch.object(mr, '_macro_can_continue', return_value=True), \
             patch('src.autopilot.arrow.ArrowReader', return_value=seq):
            row = mr._align_start_heading(task, 0.0)
        self.assertEqual(row['status'], 'already_aligned')
        self.assertEqual(task.sent_mouse, [])
        self.assertEqual(task.frames_taken, 1)

    def test_a_official_tp_heading_overrides_noisy_recorded_heading(self):
        task = _FakeTask()
        # 贡多洛镇·简易节点: icon (160.33, -83.23), landing_yaw_deg=323.22 => heading_deg=126.78
        route = [{'departure_ref': {'map_id': 'felis', 'kind': 'teleport', 'x': 160.33, 'y': -83.23}}]
        seq = _SeqArrow([122.0])
        with patch.object(mr, '_macro_can_continue', return_value=True), \
             patch('src.autopilot.arrow.ArrowReader', return_value=seq):
            row = mr._align_start_heading(task, 134.0, route=route)
        self.assertEqual(row['expected_source'], 'official_table')
        self.assertAlmostEqual(row['requested'], 126.78, places=2)
        self.assertEqual(row['status'], 'already_aligned')
        self.assertEqual(task.sent_mouse, [])

    def test_a_hard_reject_above_25deg_without_mouse_pulses(self):
        task = _FakeTask()
        seq = _SeqArrow([90.0])
        with patch.object(mr, '_macro_can_continue', return_value=True), \
             patch('src.autopilot.arrow.ArrowReader', return_value=seq):
            with self.assertRaises(RuntimeError) as ctx:
                mr._align_start_heading(task, 0.0)
        self.assertIn('不符', str(ctx.exception))
        self.assertEqual(task.sent_mouse, [])
        self.assertEqual(task.frames_taken, 1)

    def test_a_fixed_camera_rejects_mid_drift_without_blind_turn(self):
        task = _FakeTask()
        seq = _SeqArrow([15.0])
        with patch.object(mr, '_macro_can_continue', return_value=True), \
             patch('src.autopilot.arrow.ArrowReader', return_value=seq):
            with self.assertRaises(RuntimeError) as ctx:
                mr._align_start_heading(task, 0.0)
        self.assertIn('固定镜头', str(ctx.exception))
        self.assertEqual(task.sent_mouse, [])

    def test_a_calibrated_camera_turn_mode_sends_single_correction_pulse(self):
        task = _FakeTask()
        task._patrol_control_config = lambda: {'mode': 'camera_turn_w', 'pixels_per_degree': 12.0}
        seq = _SeqArrow([15.0, 2.0])
        with patch.object(mr, '_macro_can_continue', return_value=True), \
             patch('src.autopilot.arrow.ArrowReader', return_value=seq):
            row = mr._align_start_heading(task, 0.0)
        self.assertEqual(row['status'], 'aligned')
        self.assertEqual(len(task.sent_mouse), 1)
        self.assertEqual(task.sent_mouse[0], (180, 0))
        self.assertEqual(task.frames_taken, 2)

    def test_b_dirty_pointer_acceleration_degrades_gracefully(self):
        batches = []
        task = _FakeTask()
        track = {
            'start_heading': None,
            'pointer_acceleration': [6, None, 1],
            'events': [{'t': 0.0, 'kind': 'mouse', 'dx': 16, 'dy': 0}],
        }
        report = {}
        with patch.object(mr, '_macro_can_continue', return_value=True), \
             patch('src.interaction.mouse.send_relative_mouse_batch', side_effect=lambda c, _: batches.append(list(c))), \
             patch('src.interaction.native_input.find_native_input_host', return_value=None):
            res = mr.run_macro_route(task, [], track, report)
        self.assertEqual(res['status'], 'complete')
        self.assertFalse(report['acceleration']['ok'])
        flat = [pt for b in batches for pt in b]
        self.assertTrue(all(abs(dx) <= 4 and abs(dy) <= 4 for dx, dy in flat))
        self.assertEqual(sum(dx for dx, _ in flat), 16)

    def test_official_table_bundled_in_desktop_build(self):
        from tools import build_desktop
        rel = 'assets/map/official_tables/map_scale_and_tp.json'
        self.assertIn(rel, build_desktop.PROGRAM_MAP_ASSETS)
        self.assertIn(rel, build_desktop.REQUIRED_INPUTS)
        self.assertTrue((build_desktop.ROOT / rel).is_file())

    def test_a_none_start_heading_is_skipped_compatibly(self):
        task = _FakeTask()
        row = mr._align_start_heading(task, None)
        self.assertEqual(row['status'], 'skipped')
        self.assertEqual(row['reason'], 'no_start_heading')
        self.assertEqual(task.sent_mouse, [])

    def test_a_unreadable_world_frame_rejects_instead_of_silent_pass(self):
        task = _FakeTask(screen='bigmap')
        with patch.object(mr, '_macro_can_continue', return_value=True), \
             patch('src.autopilot.arrow.ArrowReader', return_value=_SeqArrow([0.0])):
            with self.assertRaises(RuntimeError) as ctx:
                mr._align_start_heading(task, 0.0)
        self.assertIn('no_world_frame', str(ctx.exception))

    def test_b_pointer_acceleration_restored_on_success_and_error(self):
        written = []
        batches = []

        def fake_write(val):
            written.append(list(val))
            return True

        def fake_batch(chunks, can):
            batches.append(list(chunks))

        task = _FakeTask()
        track = {
            'start_heading': None,
            'pointer_acceleration': [6, 10, 1],
            'events': [{'t': 0.0, 'kind': 'mouse', 'dx': 40, 'dy': 0}],
        }
        report = {}
        with patch.object(mr, '_macro_can_continue', return_value=True), \
             patch('src.interaction.flight.FlightController._read_pointer_acceleration', return_value=[0, 0, 0]), \
             patch('src.interaction.flight.FlightController._write_pointer_acceleration', side_effect=fake_write), \
             patch('src.interaction.mouse.send_relative_mouse_batch', side_effect=fake_batch), \
             patch('src.interaction.native_input.find_native_input_host', return_value=None):
            res = mr.run_macro_route(task, [], track, report)
        self.assertEqual(res['status'], 'complete')
        self.assertEqual(written, [[6, 10, 1], [0, 0, 0]])
        self.assertEqual(batches, [[(40, 0)]])
        self.assertTrue(report['acceleration']['ok'])
        self.assertTrue(report['acceleration']['applied'])

    def test_b_split_fallback_for_legacy_macro_without_snapshot(self):
        batches = []
        task = _FakeTask()
        track = {
            'start_heading': None,
            'events': [{'t': 0.0, 'kind': 'mouse', 'dx': 20, 'dy': 0}],
        }
        report = {}
        with patch.object(mr, '_macro_can_continue', return_value=True), \
             patch('src.interaction.mouse.send_relative_mouse_batch', side_effect=lambda c, _: batches.append(list(c))), \
             patch('src.interaction.native_input.find_native_input_host', return_value=None):
            mr.run_macro_route(task, [], track, report)
        self.assertTrue(report.get('legacy_macro_acceleration'))
        flat = [pt for b in batches for pt in b]
        self.assertTrue(all(abs(dx) <= 4 and abs(dy) <= 4 for dx, dy in flat))
        self.assertEqual(sum(dx for dx, _ in flat), 20)

    def test_c_speed_mismatch_rejects_with_both_numbers(self):
        task = _FakeTask(config={'飞行速度(单位)': 1200.0, '地面速度(单位)': 300.0})
        track = {
            'reference_flight_speed': 800.0,
            'reference_ground_speed': 300.0,
            'events': [{'t': 0.0, 'kind': 'key_down', 'key': 'W'}],
        }
        report = {}
        with patch.object(mr, '_macro_can_continue', return_value=True):
            with self.assertRaises(RuntimeError) as ctx:
                mr.run_macro_route(task, [], track, report)
        self.assertIn('800', str(ctx.exception))
        self.assertIn('1200', str(ctx.exception))
        self.assertEqual(task.executor.interaction.events, [])
        self.assertGreaterEqual(task._flight.released, 1)
        self.assertEqual(report['macro_rejected']['reason'], 'speed_mismatch')

    def test_d_world_guard_probe_stops_on_lost_world_and_cleans_thread(self):
        task = _FakeTask(guard_results=[True, False, False, False])
        with patch.object(mr, '_macro_can_continue', return_value=True):
            probe = mr._WorldGuardProbe(task, period=0.02, stale_limit=0.05).start()
            try:
                deadline = time.perf_counter() + 1.0
                while probe.alive() and time.perf_counter() < deadline:
                    time.sleep(0.02)
                self.assertFalse(probe.alive())
                self.assertGreater(probe.summary()['checked'], 0)
            finally:
                probe.stop()
            self.assertFalse(probe._thread.is_alive())

    def test_e_split_oversized_preserves_total_displacement(self):
        parts = mr._split_oversized(1000, -500)
        self.assertTrue(all(abs(dx) <= 360 and abs(dy) <= 360 for dx, dy in parts))
        self.assertEqual(sum(dx for dx, _ in parts), 1000)
        self.assertEqual(sum(dy for _, dy in parts), -500)
        self.assertEqual(mr._split_oversized(5, -3), ((5, -3),))
        self.assertEqual(mr._split_oversized(0, 0), ())


if __name__ == '__main__':
    unittest.main()
