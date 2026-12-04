from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np

from src.autopilot.aa_runner import AAPatrolRunner
from src.perception.world_range import WorldRangeProbe
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask


class _SlowOcr:
    def __init__(self, delay_s: float):
        self.delay_s = delay_s

    def initialize(self):
        return True

    def __call__(self, *args, **kwargs):
        time.sleep(self.delay_s)
        return []


def _make_task_stub(root: Path, configured_speed: float = 907.0):
    task = SpecialKiboScanTask.__new__(SpecialKiboScanTask)
    task._speed_reference_path = lambda: root / SpecialKiboScanTask.SPEED_REFERENCE_FILE
    task.config = {'飞行速度(单位)': configured_speed}
    task._first_report = {}
    task._readonly = False
    task.logs = []
    task.log_info = lambda msg, **kw: task.logs.append(msg)
    task.info_set = lambda k, v: None
    return task


class TestV81WorldRangeAndSpeedCache(unittest.TestCase):
    # --- 1. WorldRangeProbe close timeout ---
    def test_world_range_probe_close_waits_for_slow_ocr_without_false_timeout(self):
        probe = WorldRangeProbe(_SlowOcr(0.38))
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        ok = probe.submit(
            frame,
            {
                'captured_at': time.perf_counter(),
                'frame_id': 'f1',
                'run_id': 'r1',
                'route_id': 'rt1',
                'map_id': 'felis',
            },
        )
        self.assertTrue(ok)
        # Give worker thread a moment to enter _run
        time.sleep(0.05)
        # Previously timeout=0.2 returned False and aborted multi-route switching!
        self.assertTrue(probe.close())

    # --- 2. Speed cache hardening ---
    def test_speed_cache_rejects_low_drop_high_spike_and_duplicate_frames(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            task = _make_task_stub(root, 907.0)
            rep = task._first_report
            # Sudden drop: [907, 420, 430] must NOT write cache
            task._note_measured_speed(907, report=rep, frame_id='f1', airborne=True, steady_cruise=True)
            task._note_measured_speed(420, report=rep, frame_id='f2', airborne=True, steady_cruise=True)
            task._note_measured_speed(430, report=rep, frame_id='f3', airborne=True, steady_cruise=True)
            self.assertFalse(task._speed_reference_path().exists())

            # Spike: [907, 1907] must NOT write cache
            task._note_measured_speed(1907, report=rep, frame_id='f4', airborne=True, steady_cruise=True)
            self.assertFalse(task._speed_reference_path().exists())

            # Same native frame repeated 3 times must NOT write cache
            rep2 = {}
            task._note_measured_speed(750, report=rep2, frame_id='same_f', airborne=True, steady_cruise=True)
            task._note_measured_speed(750, report=rep2, frame_id='same_f', airborne=True, steady_cruise=True)
            task._note_measured_speed(750, report=rep2, frame_id='same_f', airborne=True, steady_cruise=True)
            self.assertFalse(task._speed_reference_path().exists())

            # Non-airborne or non-steady-cruise samples must NOT write cache
            rep3 = {}
            task._note_measured_speed(750, report=rep3, frame_id='a1', airborne=False, steady_cruise=True)
            task._note_measured_speed(750, report=rep3, frame_id='a2', airborne=True, steady_cruise=False)
            task._note_measured_speed(750, report=rep3, frame_id='a3', airborne=True, steady_cruise=False)
            self.assertFalse(task._speed_reference_path().exists())

    def test_speed_cache_confirms_3_distinct_steady_frames_and_adopts_v2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            task = _make_task_stub(root, 907.0)
            rep = task._first_report
            task._note_measured_speed(750, report=rep, frame_id='f1', airborne=True, steady_cruise=True)
            task._note_measured_speed(752, report=rep, frame_id='f2', airborne=True, steady_cruise=True)
            self.assertFalse(task._speed_reference_path().exists())
            task._note_measured_speed(749, report=rep, frame_id='f3', airborne=True, steady_cruise=True)
            self.assertTrue(task._speed_reference_path().is_file())
            saved = json.loads(task._speed_reference_path().read_text(encoding='utf-8'))
            self.assertEqual(saved['schema_version'], 2)
            self.assertEqual(saved['observed_cruise'], 750)
            self.assertNotIn('observed_peak', saved)

            # New session adopts v2 cache
            task2 = _make_task_stub(root, 907.0)
            self.assertEqual(task2._patrol_reference_speed(), 750.0)
            self.assertEqual(task2._first_report['speed_reference']['status'], 'adopted')

    def test_speed_cache_ignores_legacy_v1_and_stale_v2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            task = _make_task_stub(root, 907.0)
            path = task._speed_reference_path()
            # Legacy v1 (no schema_version)
            path.write_text(json.dumps({'observed_cruise': 876, 'observed_peak': 1200, 'samples': 2}), encoding='utf-8')
            self.assertIsNone(task._patrol_reference_speed())
            self.assertEqual(task._first_report['speed_reference']['status'], 'ignored_legacy')
            # File preserved on disk
            self.assertTrue(path.is_file())

            # Stale v2 (10 days old)
            old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
            path.write_text(
                json.dumps({'schema_version': 2, 'observed_cruise': 750, 'confirmed_at': old_ts}),
                encoding='utf-8',
            )
            self.assertIsNone(task._patrol_reference_speed())
            self.assertEqual(task._first_report['speed_reference']['status'], 'ignored_stale')

    # --- 3. Smooth altitude horizontal room scales with active panel_speed ---
    def test_corner_smooth_room_scales_with_panel_speed(self):
        # Leg length: 50m (163.84 units). For 4.0s ascend from_pos=(0,0):
        # need_m = 4.0 * 7.64 * (panel/907) + 12.0
        # At panel=750: 4.0 * 7.64 * 0.8269 + 12.0 = 37.27m <= 40m -> True
        # At panel=907: 4.0 * 7.64 + 12.0 = 42.56m > 40m -> False
        # At panel=1043: 4.0 * 7.64 * 1.15 + 12.0 = 47.14m > 45m -> False
        runner = AAPatrolRunner.__new__(AAPatrolRunner)
        runner.units = 3.2768
        runner.route = [
            {'x': 0.0, 'y': 0.0},
            {'x': 40.0 * 3.2768, 'y': 0.0, 'must_reach': True},
        ]
        runner.brain = None

        runner.panel_speed = 750.0
        self.assertTrue(runner._corner_smooth_room(0, 4.0, from_pos=(0.0, 0.0)))

        runner.panel_speed = 907.0
        self.assertFalse(runner._corner_smooth_room(0, 4.0, from_pos=(0.0, 0.0)))

        # Leg 45m: fits at 907 (42.56m) but NOT at 1043 (47.14m)
        runner.route[1]['x'] = 45.0 * 3.2768
        runner.panel_speed = 907.0
        self.assertTrue(runner._corner_smooth_room(0, 4.0, from_pos=(0.0, 0.0)))
        runner.panel_speed = 1043.0
        self.assertFalse(runner._corner_smooth_room(0, 4.0, from_pos=(0.0, 0.0)))

    # --- 4. Continuous-flight airborne TP departure +3.0m height compensation ---
    def test_airborne_departure_compensates_3m_only_when_already_airborne_at_departure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            task = _make_task_stub(root, 907.0)
            ascends = []
            takeoffs = []
            task._flight = SimpleNamespace(
                takeoff_mode=None,
                takeoff=lambda screen_guard=None: (takeoffs.append(True), True)[1],
                ascend=lambda sec, screen_guard=None: (ascends.append(sec), True)[1],
            )
            task._patrol_world_guard = lambda: True
            task._super_diag_capture = lambda *a, **kw: None
            task._patrol_hud = None

            # Case 1: already airborne at departure -> skips takeoff, ascends ~0.68s (+3.0m)
            task._patrol_flight_state = lambda label: True
            task._patrol_takeoff(0.0, departure=True)
            self.assertEqual(takeoffs, [])
            self.assertEqual(len(ascends), 1)
            self.assertAlmostEqual(ascends[0], 0.68, places=2)
            self.assertEqual(task._first_report['takeoff_attempts'][-1]['airborne_compensation_m'], 3.0)

            # Case 2: grounded at departure -> runs normal takeoff, no +3.0m compensation
            ascends.clear()
            takeoffs.clear()
            states = iter([False, True])
            task._patrol_flight_state = lambda label: next(states)
            task._patrol_takeoff(0.0, departure=True)
            self.assertEqual(takeoffs, [True])
            self.assertEqual(ascends, [])

            # Case 3: mid-route takeoff (departure=False) even if airborne -> no compensation
            ascends.clear()
            takeoffs.clear()
            task._patrol_flight_state = lambda label: True
            task._patrol_takeoff(0.0, departure=False)
            self.assertEqual(takeoffs, [])
            self.assertEqual(ascends, [])


if __name__ == '__main__':
    unittest.main()
