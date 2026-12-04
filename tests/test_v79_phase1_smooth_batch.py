"""Phase 1 regressions: stationary 180deg U-turn, Brain->Runner->Actuator 17m/braking-boundary, click_down guard, and real _run_short_patrol batch loop."""
from __future__ import annotations

import math
import sys
import types
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as State
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from src.autopilot.brain import ALIGN, CRUISE, STOPPING, Command
from src.autopilot.geometry import bearing, unit
from src.interaction import mouse as mouse_mod
from src.map.geometry import Point
from src.map.patrol_recovery import RouteExecutionFailure
from src.map.wasd_navigation import Measurement, NavigationError, SmoothAltitudeInterrupted
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
from tests import test_v78_deferred_smooth as _v78

W1 = _v78.W1
W2 = _v78.W2
AT_START = _v78.AT_START
U = _v78.U


class Phase1UTurnAndBrainRunnerTests(unittest.TestCase):
    def _rig(self):
        helper = _v78.DeferredSmoothTests('test_expired_deferred_action_is_reported_without_pressing_auxiliary')
        f, r, edges = helper.rig()
        def _sleep(dt):
            r.clock.t += dt
        def _loop(time_out=0.0, **_):
            end = r.clock.t + max(0.0, float(time_out)) + 0.01
            while r.clock.t < end:
                r.clock.t = min(end, r.clock.t + 0.1)
                yield None
        r.clock.sleep = _sleep
        r.task.loop = _loop
        r.est.on_brake = Mock()
        r.brake_seconds = 0.12
        self.addCleanup(helper.doCleanups)
        return helper, f, r, edges

    def _state(self, t, xy, yaw, holding=False):
        return State(
            t=t, position=xy, position_sigma=1.0 * U, velocity=(0.0, 0.0), speed=0.0,
            camera_yaw=yaw, arrow_heading=yaw, arrow_captured_at=t, arrow_sigma=2.0,
            pixels_per_degree=4.0, holding=holding, hold_seconds=0.0, last_fix_at=t,
        )

    def test_stationary_175deg_uturn_rotates_past_90_without_blind_pivot(self):
        _, _, r, _ = self._rig()
        brain = r.brain
        brain.cursor = 3
        brain._set(ALIGN, 0.0)
        desired = brain._pursuit(self._state(0.0, W1, 0.0), 3, 0.0)
        yaw = (desired - 175.0) % 360.0
        t = 0.0
        total_rotated = 0.0
        for _ in range(12):
            t += 0.1
            st = self._state(t, W1, yaw, holding=False)
            cmd = Command()
            brain._align(t, st, [], brain.target, 200.0 * U, 0.1, cmd)
            if brain.phase == CRUISE:
                break
            self.assertEqual(brain.phase, ALIGN)
            self.assertFalse(cmd.hold)
            if cmd.yaw_pixels:
                self.assertLess(cmd.yaw_pixels, 0)
                brain.note_yaw(cmd.yaw_pixels, st.pixels_per_degree)
                step_deg = -cmd.yaw_pixels / st.pixels_per_degree
                total_rotated += step_deg
                yaw = (yaw + step_deg) % 360.0
        self.assertGreater(total_rotated, 90.0)
        self.assertEqual(brain.phase, CRUISE)

    def test_new_waypoint_stationary_align_never_exceeds_180deg_budget(self):
        _, _, r, _ = self._rig()
        brain = r.brain
        brain._advance(0.0)
        brain._set(ALIGN, 0.0)
        desired = brain._pursuit(self._state(0.0, W2, 0.0), brain.cursor, 0.0)
        stuck_yaw = (desired - 175.0) % 360.0
        dispatched_deg = 0.0
        for i in range(1, 20):
            t = i * 0.1
            st = self._state(t, W2, stuck_yaw, holding=False)
            cmd = Command()
            brain._align(t, st, [], brain.target, 200.0 * U, 0.1, cmd)
            self.assertFalse(cmd.hold)
            if cmd.yaw_pixels:
                brain.note_yaw(cmd.yaw_pixels, st.pixels_per_degree)
                dispatched_deg += abs(cmd.yaw_pixels) / st.pixels_per_degree
        self.assertLessEqual(dispatched_deg, brain.STATIONARY_ALIGN_BURST_DEGREES + 0.25)

    def test_180deg_boundary_sign_jitter_stays_direction_locked(self):
        _, _, r, _ = self._rig()
        brain = r.brain
        brain.cursor = 3
        brain._set(ALIGN, 0.0)
        desired = brain._pursuit(self._state(0.0, W1, 0.0), 3, 0.0)
        cmd1 = Command()
        brain._align(0.1, self._state(0.1, W1, (desired - 179.0) % 360.0), [], brain.target, 200.0 * U, 0.1, cmd1)
        self.assertLess(cmd1.yaw_pixels, 0)
        self.assertEqual(brain._align_turn_dir, 1.0)
        for dt_idx, offset in enumerate((179.0, 180.0), start=2):
            cmd = Command()
            brain._align(0.1 * dt_idx, self._state(0.1 * dt_idx, W1, (desired + offset) % 360.0),
                         [], brain.target, 200.0 * U, 0.1, cmd)
            self.assertLess(cmd.yaw_pixels, 0)
            self.assertEqual(brain._align_turn_dir, 1.0)

    def test_real_brain_runner_actuator_17m_same_leg_realign_preserves_deferred_and_delivers_brake(self):
        helper, f, r, edges = self._rig()
        r.brain.phase = CRUISE
        # Exact 17m before W2 along W1->W2: < 1.5*wp.radius (18m) yet well before braking boundary (~5.6m)
        ux, uy = unit(bearing(W2[0] - W1[0], W2[1] - W1[1]))
        pos_17m = (W2[0] - ux * 17.0 * U, W2[1] - uy * 17.0 * U)
        self.assertLess(math.dist(pos_17m, W2), r.brain.target.radius * 1.5)
        st = helper.tick(f, 1.2, pos_17m)
        st = replace(st, camera_yaw=(st.camera_yaw + 140.0) % 360.0, holding=True, hold_seconds=1.2)
        r.est.state.return_value = st
        cmd = r._decide(st.t, st)
        self.assertEqual(r.brain.phase, STOPPING)
        self.assertEqual(r.brain._stop_reason, 'large_turn_stop')
        self.assertTrue(cmd.brake)
        safe_cmd = r._safety(st.t, st, cmd)
        self.assertIsNotNone(r._deferred_takeoff_climb)
        r._actuate(st.t, st, safe_cmd)
        self.assertEqual(r.act.stats['brakes'], 1)
        self.assertIn(('up', 'w'), [(e[0], e[1]) for e in edges])

    def test_real_brain_runner_actuator_past_braking_boundary_delivers_brake_and_closes_deferred(self):
        helper, f, r, edges = self._rig()
        r.brain.phase = CRUISE
        past_pos = (W2[0] + 20.0 * U, W2[1])
        st = helper.tick(f, 1.2, past_pos)
        st = replace(st, camera_yaw=(st.camera_yaw + 140.0) % 360.0, holding=True, hold_seconds=1.2)
        r.est.state.return_value = st
        cmd = r._decide(st.t, st)
        self.assertEqual(r.brain.phase, STOPPING)
        self.assertTrue(cmd.brake)
        safe_cmd = r._safety(st.t, st, cmd)
        self.assertFalse(safe_cmd.hold)
        self.assertIsNone(r._deferred_takeoff_climb)
        self.assertEqual(r.act.stats['brakes'], 1)
        self.assertIn(('up', 'w'), [(e[0], e[1]) for e in edges])
        rec = r.report['altitude_actions'][-1]
        self.assertEqual(rec['status'], 'completed')
        self.assertEqual(rec['actual_mode'], 'stopped_fallback')
        self.assertEqual(rec['fallback_reason'], 'deferred_smooth_window_ended')
        self.assertIn(2, r.task._patrol_altitude_done)

    def test_crossing_braking_boundary_during_yaw_move_blocks_deferred_space_down(self):
        helper, f, r, edges = self._rig()
        r.brain.phase = CRUISE
        from src.autopilot.guidance import stop_distance
        leg_a, leg_b = r.brain.leg(3)
        seg_len = math.dist(leg_a, leg_b)
        ux, uy = (leg_b[0] - leg_a[0]) / seg_len, (leg_b[1] - leg_a[1]) / seg_len
        move_speed = max(7.64 * U, r.brain._planning_speed(helper.tick(f, 1.0, AT_START)))
        brake_bound = stop_distance(r.brain.g, move_speed, brake=r.brain.cfg.brake_enabled) + 0.5 * U
        # At sampling time t=1.0, remaining = brake_bound + 0.12m (just BEFORE braking boundary!)
        pos_before = (leg_b[0] - ux * (brake_bound + 0.12 * U), leg_b[1] - uy * (brake_bound + 0.12 * U))
        st = helper.tick(f, 1.0, pos_before)
        r.clock.t = 1.0
        cmd = Command(hold=True, yaw_pixels=40)
        safe_cmd = r._safety(st.t, st, cmd)
        self.assertIsNotNone(r._deferred_takeoff_climb)
        # Simulate 0.20s yaw move during super()._actuate -> conservative remaining crosses brake_bound
        orig_yaw = r.act.yaw
        def _slow_yaw(px):
            r.clock.t += 0.20
            return orig_yaw(px)
        r.act.yaw = _slow_yaw
        r._actuate(st.t, st, safe_cmd)
        self.assertIsNone(r._deferred_takeoff_climb)
        # W must be released BEFORE stationary space down (never concurrent W+space past braking boundary)
        w_ups = [i for i, e in enumerate(edges) if e[0] == 'up' and e[1] == 'w']
        sp_downs = [i for i, e in enumerate(edges) if e[0] == 'down' and e[1] == 'space']
        self.assertTrue(w_ups and sp_downs and w_ups[0] < sp_downs[0])
        rec = r.report['altitude_actions'][-1]
        self.assertEqual(rec['actual_mode'], 'stopped_fallback')
        self.assertEqual(rec['fallback_reason'], 'deferred_smooth_window_ended')

    def test_crossing_braking_boundary_during_60ms_input_lock_wait_blocks_space_down(self):
        helper, f, r, edges = self._rig()
        r.brain.phase = CRUISE
        st = helper.tick(f, 1.0, AT_START, original=True, first=True)
        r.clock.t = 1.0
        # Attach a lock that simulates 60ms wait while acquiring interaction._input_lock
        lock_entered = [False]
        class _SlowLock:
            def __enter__(self_lock):
                lock_entered[0] = True
                r.clock.t += 0.06
            def __exit__(self_lock, *exc):
                return False
        r.task.executor.interaction._input_lock = _SlowLock()
        # 40ms remaining before braking boundary (e.g. 5.02m vs 4.98m), so 60ms lock wait crosses it inside lock
        r._queue_deferred_climb(st)
        r._vertical_queue[-1]['pre_dispatch_brake_deadline'] = 1.04
        r._start_vertical(st.t, st, Command(hold=True, continue_only=True))
        self.assertTrue(lock_entered[0])
        w_ups = [i for i, e in enumerate(edges) if e[0] == 'up' and e[1] == 'w']
        sp_downs = [i for i, e in enumerate(edges) if e[0] == 'down' and e[1] == 'space']
        self.assertTrue(w_ups and sp_downs and w_ups[0] < sp_downs[0])
        rec = r.report['altitude_actions'][-1]
        self.assertEqual(rec['actual_mode'], 'stopped_fallback')
        self.assertEqual(rec['fallback_reason'], 'deferred_smooth_window_ended')


class Phase1MouseAndWorldGuardTests(unittest.TestCase):
    def test_non_bigmap_frames_without_positive_world_evidence_pause_batch(self):
        task = object.__new__(SpecialKiboScanTask)
        task._flight = State(_held_keys=set(), interruption_reason=None, release_all=lambda: True, hold=Mock(return_value=True))
        task._special_motion = None
        task._special_flush = lambda: None
        task._patrol_interrupted = False
        task._first_failure_close_map = lambda: None
        task._patrol_close_wasd_b = lambda: True
        task._wasd_b_perception = None
        task._aa_shadow_runner = None
        task._aa_report_runner = None
        task._perception_trial = None
        task.log_info = Mock()
        task.sleep = Mock()
        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        task.loop = lambda time_out=3.0, raise_if_time_out=False: iter([blank, blank, blank])
        # Non-bigmap probe returns 'world', but blank frames have NO positive flight wing or arrow evidence
        task._screen_from_frame = lambda frame: 'world'
        task._is_esc_menu_open = lambda frame: False
        task._patrol_detect_map_screen = lambda frame: None
        task._patrol_heading_reader = lambda: State(read=lambda f: State(accepted=False))
        with patch('src.tasks.onetime.special_kibo_scan_task.game_input_allowed', return_value=True):
            self.assertFalse(task._confirm_positive_world_screen())
            exc = SmoothAltitudeInterrupted('stale', reason='frame_stale', dispatched=False, release_confirmed=True)
            self.assertEqual(task._classify_smooth_altitude_batch_action(exc, retries_used=0), 'pause')

    def test_click_down_focus_loss_during_final_set_cursor_pos_blocks_mouse_event(self):
        task = object.__new__(SpecialKiboScanTask)
        task._patrol_budget = Mock()
        task._patrol_map_frame = Mock()
        task.get_game_hwnd = Mock(return_value=12345)
        task._background_interaction = None
        allowed = [True]
        fake_win32api = types.SimpleNamespace(SetCursorPos=Mock(), mouse_event=Mock())
        fake_win32con = types.SimpleNamespace(MOUSEEVENTF_WHEEL=0x0800)
        fake_win32gui = types.SimpleNamespace(ClientToScreen=Mock(return_value=(100, 200)))

        def _lose_focus_on_final_move(sx, sy):
            allowed[0] = False

        fake_user32 = types.SimpleNamespace(
            SetCursorPos=Mock(side_effect=_lose_focus_on_final_move),
            mouse_event=Mock(),
        )
        with patch.dict(sys.modules, {'win32api': fake_win32api, 'win32con': fake_win32con}), \
             patch('src.interaction.input_regions.hud_path_blocked', return_value=False), \
             patch('src.tasks.onetime.special_kibo_scan_task.win32gui', fake_win32gui, create=True), \
             patch('src.interaction.mouse.win32gui', fake_win32gui, create=True), \
             patch('src.interaction.mouse.user32', fake_user32), \
             patch('src.tasks.onetime.special_kibo_scan_task.click_down', mouse_mod.click_down), \
             patch('src.tasks.onetime.special_kibo_scan_task.click_up', Mock()) as click_up_mock, \
             patch('src.tasks.onetime.special_kibo_scan_task.game_input_allowed', side_effect=lambda *_: allowed[0]), \
             patch('src.tasks.onetime.special_kibo_scan_task.time.sleep'):
            with self.assertRaisesRegex(NavigationError, '按下前大地图失去前台'):
                task._patrol_map_input(100, 200)
        fake_user32.SetCursorPos.assert_called_once_with(100, 200)
        fake_user32.mouse_event.assert_not_called()
        click_up_mock.assert_not_called()

    def test_map_drag_focus_loss_during_final_set_cursor_pos_blocks_mouse_event(self):
        task = object.__new__(SpecialKiboScanTask)
        task._patrol_budget = Mock()
        task._patrol_map_frame = Mock()
        task.get_game_hwnd = Mock(return_value=12345)
        task._background_interaction = None
        task._first_report = {'teleport': {}}
        task.log_info = Mock()
        task.sleep = Mock()
        allowed = [True]
        fake_win32api = types.SimpleNamespace(SetCursorPos=Mock(), mouse_event=Mock())
        fake_win32con = types.SimpleNamespace(MOUSEEVENTF_WHEEL=0x0800)
        fake_win32gui = types.SimpleNamespace(ClientToScreen=Mock(side_effect=lambda h, pt: pt))

        def _lose_focus_on_drag_down(sx, sy):
            allowed[0] = False

        fake_user32 = types.SimpleNamespace(
            SetCursorPos=Mock(side_effect=_lose_focus_on_drag_down),
            mouse_event=Mock(),
        )
        with patch.dict(sys.modules, {'win32api': fake_win32api, 'win32con': fake_win32con}), \
             patch('src.interaction.input_regions.hud_path_blocked', return_value=False), \
             patch('src.tasks.onetime.special_kibo_scan_task.win32gui', fake_win32gui, create=True), \
             patch('src.interaction.mouse.win32gui', fake_win32gui, create=True), \
             patch('src.interaction.mouse.user32', fake_user32), \
             patch('src.tasks.onetime.special_kibo_scan_task.click_down', mouse_mod.click_down), \
             patch('src.tasks.onetime.special_kibo_scan_task.click_up', Mock()) as click_up_mock, \
             patch('src.tasks.onetime.special_kibo_scan_task.game_input_allowed', side_effect=lambda *_: allowed[0]):
            with self.assertRaisesRegex(NavigationError, '拖动按下前大地图失去前台'):
                task._patrol_map_drag(200, 0, steps=2)
        fake_user32.SetCursorPos.assert_called_once()
        fake_user32.mouse_event.assert_not_called()
        click_up_mock.assert_not_called()


class Phase1RealProductionBatchLoopTests(unittest.TestCase):
    def _make_route(self, route_id, name, *, input_track=None):
        r = State(
            route_id=route_id, name=name, recorded_path=False,
            input_track=input_track, macro_track=None, recorded_edit=None,
            waypoints=[dict(id='w0', x=0.0, y=0.0), dict(id='w1', x=100.0, y=0.0)],
            departure_input=None, departure_input_digest=None,
            to_dict=lambda: dict(route_id=route_id, name=name,
                                 waypoints=[dict(id='w0', x=0.0, y=0.0), dict(id='w1', x=100.0, y=0.0)]),
        )
        return r

    def _build_batch_task(self, routes):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        task = SpecialKiboScanTask(metadata_only=True)
        task.data_root = Path(tmp.name)
        task.config = {'地图': 'alpha', '运行模式': '全地图巡航', '巡航控制方式': '固定镜头 WASD'}
        task._ui_readonly = True
        task._flight = State(_held_keys=set(), interruption_reason=None, last_pulse=None,
                             release_all=Mock(return_value=True), hold=Mock(return_value=True))
        task.log_info = Mock()
        task.sleep = Mock()
        task.validate_detection_assets = Mock()
        task._patrol_preflight_resolution = Mock()
        task._patrol_control_config = Mock(return_value={'mode': '固定镜头 WASD'})
        task._wasd_context_now = Mock(return_value=State(camera_id='cam'))
        task._special_flush = Mock()
        task._patrol_save_stop_frame = Mock()
        task._first_failure_close_map = Mock()
        task._patrol_ensure_world_screen = Mock(return_value=True)
        task._patrol_ensure_clean_start = Mock()
        task._patrol_load_base_image = Mock(return_value=np.zeros((64, 64, 3), dtype=np.uint8))
        task._patrol_start_origin = Mock(return_value=(State(position=Point(0.0, 0.0), source='init', verified=True, frame_id='f0'), 1.0))
        task._patrol_selected_routes = Mock(return_value=routes)
        task._patrol_minimap_reset = Mock()
        task._patrol_minimap_reset_localization_state = Mock()
        task._patrol_ensure_route_corridor = Mock()
        task._patrol_build_minimap_matcher = Mock()
        task._patrol_takeoff = Mock()
        task._patrol_record = Mock()
        task._patrol_start_speed = Mock(return_value=30.0)
        task._speed_gain = Mock(return_value=1.0)
        task._patrol_arrival_heading = 0.0
        task._patrol_close_wasd_b = Mock(return_value=True)
        task._wasd_b_perception = None
        task._aa_shadow_runner = None
        task._aa_report_runner = None
        task._perception_trial = None
        task._patrol_interrupted = False
        task._patrol_units = U
        task._patrol_map_id = 'alpha'
        task._registry = State(get=Mock(return_value=State(
            map_id='alpha', units_per_meter=U,
            boundary=[(-1000.0, -1000.0), (1000.0, -1000.0), (1000.0, 1000.0), (-1000.0, 1000.0)],
            holes=(), teleports=[], bosses=[], scan_grid={},
            minimap=State(radius_m=80.0, discover_m=45.0, forget_m=80.0),
        )))
        task._patrol_catalog = State(points=[])
        task._patrol_store = State(pending=Mock(return_value=[]))
        task._super_diag_capture = Mock()
        task._patrol_setup = Mock()
        return task

    def _run_batch(self, task, *, tp_side_effect, follow_side_effect,
                   world_confirmed=True, replay_mock=None):
        tp_mock = Mock(side_effect=tp_side_effect)
        task._patrol_teleport = tp_mock
        task._patrol_follow_route = Mock(side_effect=follow_side_effect)
        task._confirm_positive_world_screen = Mock(return_value=world_confirmed)
        replay_run = replay_mock if replay_mock is not None else Mock(return_value={'passed': []})
        fake_timeline = State(samples=[{'x': 0.0, 'y': 0.0, 'phase': 'air'}])
        with patch('src.tasks.onetime.special_kibo_scan_task.game_input_allowed', return_value=True), \
             patch('src.tasks.onetime.special_kibo_scan_task.load_patrol_points', return_value=State(points=[])), \
             patch('src.tasks.onetime.special_kibo_scan_task.map_identity', return_value='alpha'), \
             patch('src.tasks.onetime.special_kibo_scan_task.BigMapRegistrar', return_value=Mock()), \
             patch('src.tasks.onetime.special_kibo_scan_task.plan_authored_departure',
                   side_effect=lambda r, wm, u: (r.waypoints, {'name': f'tp-{r.route_id}', 'x': 0.0, 'y': 0.0})), \
             patch('src.tasks.input_track_replay.prepare', return_value=fake_timeline), \
             patch('src.tasks.input_track_replay.run', replay_run):
            task._run_short_patrol(full_map=True)
        return tp_mock, replay_run

    def test_real_batch_loop_live_shadow_runner_blocks_next_tp(self):
        routes = [self._make_route('206', 'r206'), self._make_route('207', 'r207')]
        task = self._build_batch_task(routes)
        tp_calls = []

        def _tp(tp, *_):
            tp_calls.append(tp['name'])
            task._first_report['teleport'] = {
                'target': tp, 'status': 'arrival marker verified',
                'arrival_visual_verified': True, 'arrival_source': 'minimap', 'landing_frame_id': 'f1',
            }
            return State(position=Point(0.0, 0.0), source='minimap', verified=True, frame_id='f1'), 1.0

        def _follow(*_, **__):
            task._aa_shadow_runner = object()  # Old shadow runner still alive!
            raise SmoothAltitudeInterrupted('stuck', reason='vertical_stuck', dispatched=True, release_confirmed=True)

        with self.assertRaises(SmoothAltitudeInterrupted):
            self._run_batch(task, tp_side_effect=_tp, follow_side_effect=_follow, world_confirmed=True)
        self.assertEqual(tp_calls, ['tp-206'])

    def test_real_batch_loop_unobserved_tp_fresh_fix_blocks_next_recorded_replay(self):
        routes = [self._make_route('206', 'r206'), self._make_route('207', 'r207', input_track=object())]
        task = self._build_batch_task(routes)
        tp_calls = []
        replay_mock = Mock(return_value={'passed': []})

        def _tp(tp, *_):
            tp_calls.append(tp['name'])
            if tp['name'] == 'tp-206':
                task._first_report['teleport'] = {
                    'target': tp, 'status': 'arrival marker verified',
                    'arrival_visual_verified': True, 'arrival_source': 'minimap', 'landing_frame_id': 'f1',
                }
                return State(position=Point(0.0, 0.0), source='minimap', verified=True, frame_id='f1'), 1.0
            # Route 207 (recorded): simulate NO observed teleport (no report['teleport'] metadata),
            # only a fresh localization fix at the old position with verified=True!
            return State(position=Point(0.0, 0.0), source='minimap', verified=True, frame_id='f1'), 1.0

        def _follow(*_, **__):
            raise SmoothAltitudeInterrupted('stuck', reason='vertical_stuck', dispatched=True, release_confirmed=True)

        with self.assertRaises(SmoothAltitudeInterrupted) as ctx:
            self._run_batch(task, tp_side_effect=_tp, follow_side_effect=_follow,
                            world_confirmed=True, replay_mock=replay_mock)
        self.assertEqual(ctx.exception.reason, 'tp_unverified_after_smooth_interrupt')
        self.assertEqual(tp_calls, ['tp-206', 'tp-207'])
        replay_mock.assert_not_called()

    def test_real_batch_loop_route_execution_failure_unconfirmed_cleanup_never_retries_or_tps_next(self):
        routes = [self._make_route('206', 'r206'), self._make_route('207', 'r207')]
        task = self._build_batch_task(routes)
        tp_calls = []

        def _tp(tp, *_):
            tp_calls.append(tp['name'])
            task._first_report['teleport'] = {
                'target': tp, 'status': 'arrival marker verified',
                'arrival_visual_verified': True, 'arrival_source': 'minimap', 'landing_frame_id': 'f1',
            }
            return State(position=Point(0.0, 0.0), source='minimap', verified=True, frame_id='f1'), 1.0

        from src.map.patrol_recovery import FailureCode

        def _follow(*_, **__):
            raise RouteExecutionFailure(
                'cleanup unconfirmed',
                code=FailureCode.RECONFIRM_TIMEOUT,
                cursor=1,
                confirmed=False,
                pulses=0,
                report={},
            )

        with self.assertRaises(RouteExecutionFailure):
            self._run_batch(task, tp_side_effect=_tp, follow_side_effect=_follow, world_confirmed=True)
        # Must NOT retry 206 -> 206 -> 207
        self.assertEqual(tp_calls, ['tp-206'])

    def test_real_batch_loop_pipeline_stopped_false_receipt_blocks_next_tp(self):
        routes = [self._make_route('206', 'r206'), self._make_route('207', 'r207')]
        task = self._build_batch_task(routes)
        tp_calls = []

        def _tp(tp, *_):
            tp_calls.append(tp['name'])
            task._first_report['teleport'] = {
                'target': tp, 'status': 'arrival marker verified',
                'arrival_visual_verified': True, 'arrival_source': 'minimap', 'landing_frame_id': 'f1',
                'arrival_wait': {'loading_seen': True},
            }
            return State(position=Point(0.0, 0.0), source='minimap', verified=True, frame_id='f1'), 1.0

        def _follow(*_, **__):
            # Synchronous report path leaves pipeline_stopped=False with NO residual runner handles
            task._first_report['autopilot'] = {'pipeline_stopped': False}
            raise SmoothAltitudeInterrupted('stuck', reason='vertical_stuck', dispatched=True, release_confirmed=True)

        with self.assertRaises(SmoothAltitudeInterrupted):
            self._run_batch(task, tp_side_effect=_tp, follow_side_effect=_follow, world_confirmed=True)
        self.assertEqual(tp_calls, ['tp-206'])

    def test_real_batch_loop_production_tp_wait_without_loading_blocks_next_recorded_replay(self):
        routes = [self._make_route('206', 'r206'), self._make_route('207', 'r207', input_track=object())]
        task = self._build_batch_task(routes)
        tp_calls = []
        replay_mock = Mock(return_value={'passed': []})

        def _tp(tp, *_):
            tp_calls.append(tp['name'])
            if tp['name'] == 'tp-206':
                task._first_report['teleport'] = {
                    'target': tp, 'status': 'arrival marker verified',
                    'arrival_visual_verified': True, 'arrival_source': 'minimap', 'landing_frame_id': 'f1',
                    'arrival_wait': {'loading_seen': True},
                }
                return State(position=Point(0.0, 0.0), source='minimap', verified=True, frame_id='f1'), 1.0
            # Route 207: run REAL production _patrol_wait_tp_arrival where fake click only closed panel:
            # HUD stays high on every frame (no loading screen), waits >= 6s, then writes full arrival metadata!
            task._first_report['teleport'] = {'target': tp, 'status': 'selecting'}
            now_clock = [100.0]
            def _frames(time_out=45):
                for dt in (0.0, 2.5, 6.5):
                    now_clock[0] = 100.0 + dt
                    yield np.zeros((1080, 1920, 3), dtype=np.uint8), now_clock[0]
            task._first_fresh_frames = _frames
            task._diagnostic_screen = lambda frame: 'world'
            task._world_hud_score = lambda frame: 0.99  # High HUD every frame -> left_old_view stays False
            with patch('src.tasks.onetime.special_kibo_scan_task.time.perf_counter', side_effect=lambda: now_clock[0]):
                task._patrol_wait_tp_arrival(cached=None)
            # Even after production arrival step writes complete verified landing fields:
            task._first_report['teleport'].update(
                status='arrival marker verified',
                arrival_visual_verified=True,
                arrival_source='bigmap_player_marker',
                landing_frame_id='f2',
            )
            return State(position=Point(0.0, 0.0), source='bigmap_player_marker', verified=True, frame_id='f2'), 1.0

        def _follow(*_, **__):
            raise SmoothAltitudeInterrupted('stuck', reason='vertical_stuck', dispatched=True, release_confirmed=True)

        with self.assertRaises(SmoothAltitudeInterrupted) as ctx:
            self._run_batch(task, tp_side_effect=_tp, follow_side_effect=_follow,
                            world_confirmed=True, replay_mock=replay_mock)
        self.assertEqual(ctx.exception.reason, 'tp_unverified_after_smooth_interrupt')
        self.assertFalse(task._first_report['teleport']['arrival_wait']['loading_seen'])
        self.assertEqual(tp_calls, ['tp-206', 'tp-207'])
        replay_mock.assert_not_called()

    def test_real_batch_loop_navigation_error_with_dispatched_unknown_action_never_retries(self):
        routes = [self._make_route('206', 'r206'), self._make_route('207', 'r207')]
        task = self._build_batch_task(routes)
        tp_calls = []

        def _tp(tp, *_):
            tp_calls.append(tp['name'])
            task._first_report['teleport'] = {
                'target': tp, 'status': 'arrival marker verified',
                'arrival_visual_verified': True, 'arrival_source': 'minimap', 'landing_frame_id': 'f1',
                'arrival_wait': {'loading_seen': True},
            }
            return State(position=Point(0.0, 0.0), source='minimap', verified=True, frame_id='f1'), 1.0

        def _follow(*_, **__):
            task._first_report.setdefault('altitude_actions', []).append({
                'waypoint_index': 0,
                'status': 'interrupted',
                'hold_receipt': {'pressed_at': 10.0, 'release_confirmed': True},
                'actual_hold_seconds': 7.0,
            })
            raise NavigationError('航点升降后飞行状态未确认；请调整升降动作后再继续')

        with self.assertRaisesRegex(NavigationError, '禁止自动重传'):
            self._run_batch(task, tp_side_effect=_tp, follow_side_effect=_follow, world_confirmed=True)
        # Must NOT re-TP and re-dispatch Space 7s on route 206
        self.assertEqual(tp_calls, ['tp-206'])

    def test_real_batch_loop_single_frame_hud_miss_blocks_while_real_loading_recovers(self):
        # 1) Even TWO consecutive normal world frames with missed HUD at the same position must NOT pass as TP!
        routes = [self._make_route('206', 'r206'), self._make_route('207', 'r207', input_track=object())]
        task = self._build_batch_task(routes)
        replay_mock = Mock(return_value={'passed': []})
        # Textured bright world frame (mean ~120, std ~50) — NOT a dark/uniform loading screen
        textured_world = np.tile(np.array([40, 120, 200], dtype=np.uint8), (64, 64, 1))
        textured_world[::2, :, :] = 220

        def _tp_two_hud_misses_same_pos(tp, *_):
            if tp['name'] == 'tp-206':
                task._first_report['teleport'] = {
                    'target': tp, 'status': 'arrival marker verified',
                    'arrival_visual_verified': True, 'arrival_source': 'minimap', 'landing_frame_id': 'f1',
                    'arrival_wait': {'loading_seen': True, 'loading_visual_seen': True},
                }
                return State(position=Point(0.0, 0.0), source='minimap', verified=True, frame_id='f1'), 1.0
            task._first_report['teleport'] = {'target': tp, 'status': 'selecting'}
            now_clock = [100.0]
            scores = iter([0.99, 0.0, 0.0, 0.99, 0.99])  # TWO consecutive missed HUD frames on bright world scene
            def _frames(time_out=45):
                for dt in (0.0, 0.4, 0.8, 1.2, 3.5):
                    now_clock[0] = 100.0 + dt
                    yield textured_world, now_clock[0]
            task._first_fresh_frames = _frames
            task._diagnostic_screen = lambda frame: 'world'
            task._world_hud_score = lambda frame: next(scores)
            with patch('src.tasks.onetime.special_kibo_scan_task.time.perf_counter', side_effect=lambda: now_clock[0]):
                task._patrol_wait_tp_arrival(cached=None)
            task._first_report['teleport'].update(
                status='arrival marker verified', arrival_visual_verified=True,
                arrival_source='bigmap_player_marker', landing_frame_id='f2',
            )
            return State(position=Point(0.0, 0.0), source='bigmap_player_marker', verified=True, frame_id='f2'), 1.0

        def _follow(*_, **__):
            raise SmoothAltitudeInterrupted('stuck', reason='vertical_stuck', dispatched=True, release_confirmed=True)

        with self.assertRaises(SmoothAltitudeInterrupted) as ctx:
            self._run_batch(task, tp_side_effect=_tp_two_hud_misses_same_pos, follow_side_effect=_follow,
                            world_confirmed=True, replay_mock=replay_mock)
        self.assertEqual(ctx.exception.reason, 'tp_unverified_after_smooth_interrupt')
        self.assertFalse(task._first_report['teleport']['arrival_wait']['loading_visual_seen'])
        replay_mock.assert_not_called()

        # 2) Positive case: real position change + verified landing -> recovers and runs replay!
        task2 = self._build_batch_task(routes)
        replay_ok = Mock(return_value={'status': 'complete', 'pulses': 0, 'waypoints': 2, 'passed': []})
        def _tp_real_loading(tp, *_):
            if tp['name'] == 'tp-206':
                task2._first_report['teleport'] = {
                    'target': tp, 'status': 'arrival marker verified',
                    'arrival_visual_verified': True, 'arrival_source': 'minimap', 'landing_frame_id': 'f1',
                    'arrival_wait': {'loading_seen': True, 'loading_visual_seen': True},
                }
                return State(position=Point(0.0, 0.0), source='minimap', verified=True, frame_id='f1'), 1.0
            task2._first_report['teleport'] = {'target': tp, 'status': 'selecting'}
            now_clock = [100.0]
            scores = iter([0.0, 0.0, 0.99, 0.99])  # Real dark loading transition frames
            def _frames(time_out=45):
                for dt in (0.0, 0.5, 1.5, 4.0):
                    now_clock[0] = 100.0 + dt
                    yield np.zeros((1080, 1920, 3), dtype=np.uint8), now_clock[0]
            task2._first_fresh_frames = _frames
            task2._diagnostic_screen = lambda frame: 'world'
            task2._world_hud_score = lambda frame: next(scores)
            with patch('src.tasks.onetime.special_kibo_scan_task.time.perf_counter', side_effect=lambda: now_clock[0]):
                task2._patrol_wait_tp_arrival(cached=None)
            task2._first_report['teleport'].update(
                status='arrival marker verified', arrival_visual_verified=True,
                arrival_source='bigmap_player_marker', landing_frame_id='f3',
            )
            return State(position=Point(500.0, 500.0), source='bigmap_player_marker', verified=True, frame_id='f3'), 1.0

        self._run_batch(task2, tp_side_effect=_tp_real_loading, follow_side_effect=_follow,
                        world_confirmed=True, replay_mock=replay_ok)
        self.assertTrue(task2._first_report['teleport']['arrival_wait']['loading_visual_seen'])
        replay_ok.assert_called_once()

    def test_async_shutdown_closes_world_range_probe_and_missing_receipt_blocks_next_tp(self):
        # 1) Production AAPatrolRunner._shutdown_reports stops pipeline FIRST, then closes a probe
        #    even if the last slow job lazily created _world_range_probe during pipeline.stop()!
        helper = _v78.DeferredSmoothTests('test_expired_deferred_action_is_reported_without_pressing_auxiliary')
        f, r, _ = helper.rig()
        self.addCleanup(helper.doCleanups)
        r._async_report = True
        r._started_at = 0.0
        r.passed = []
        r._reanchors = 0
        r.counter = r.initial_counter = 0
        r._held_total = 0.0
        r._aa_io_failure = None
        r._invalidate_endpoint = Mock()
        r._exit_brake = Mock()
        r._drain = Mock(return_value=None)
        r.finish_reports = Mock(return_value=True)
        r._world_range_probe = None
        late_probe = State(close=Mock(return_value=True))
        def _stop_pipeline_with_late_slow_job():
            # Simulate last slow job creating _world_range_probe while pipeline is stopping
            r._world_range_probe = late_probe
            return True
        r.pipeline = State(stop=Mock(side_effect=_stop_pipeline_with_late_slow_job))
        r._shutdown_reports()
        late_probe.close.assert_called_once()
        self.assertTrue(r.auto_report['world_range_stopped'])
        self.assertIn('world_range', r.auto_report['started_workers'])

        # 2) Missing world_range_stopped receipt when world_range was started blocks next TP in real batch loop
        routes = [self._make_route('206', 'r206'), self._make_route('207', 'r207')]
        task = self._build_batch_task(routes)
        tp_calls = []
        def _tp(tp, *_):
            tp_calls.append(tp['name'])
            task._first_report['teleport'] = {
                'target': tp, 'status': 'arrival marker verified',
                'arrival_visual_verified': True, 'arrival_source': 'minimap', 'landing_frame_id': 'f1',
                'arrival_wait': {'loading_seen': True, 'loading_confirmed': True},
            }
            return State(position=Point(0.0, 0.0), source='minimap', verified=True, frame_id='f1'), 1.0
        def _follow(*_, **__):
            task._first_report['autopilot'] = {'started_workers': ['pipeline', 'world_range'], 'pipeline_stopped': True}
            raise SmoothAltitudeInterrupted('stuck', reason='vertical_stuck', dispatched=True, release_confirmed=True)
        with self.assertRaises(SmoothAltitudeInterrupted):
            self._run_batch(task, tp_side_effect=_tp, follow_side_effect=_follow, world_confirmed=True)
        self.assertEqual(tp_calls, ['tp-206'])


if __name__ == '__main__':
    unittest.main()
