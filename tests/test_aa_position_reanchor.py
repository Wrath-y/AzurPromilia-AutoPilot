"""低纹理停稳补位：真实 AA 脑、假时钟、取图/输入均为替身。"""
from collections import deque
from dataclasses import replace
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from src.autopilot.aa_brain import AABrain
from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.brain import BrainConfig, Waypoint
from src.autopilot.estimator import NavState
from src.autopilot.guidance import GuidanceConfig
from src.autopilot.localizer import Fix
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError


class PositionReanchorTests(unittest.TestCase):
    def setUp(self):
        r = self.runner = AAPatrolRunner.__new__(AAPatrolRunner)
        r.clock = SimpleNamespace(perf_counter=lambda: self.now)
        self.now = 102.4
        r.units = 1.
        r.bcfg = BrainConfig(units=1.)
        r.brain = AABrain([Waypoint(0, 0, 5, point_id='test'), Waypoint(30, 0, 5)], r.bcfg, GuidanceConfig(units=1.))
        brain = r.brain
        brain.phase = 'pivot'
        brain._retry_used = True
        brain._recovery_deadline = 109.
        brain._reconfirm = self.recovery = dict(started=100., deadline=102.5,
            origin=(0., 0.), origin_sigma=1., quiet_since=101., released_since=100.2,
            diagnostics=dict(fix_count=0, gates=dict(released=True, stop_speed=True, drift=True,
                arrow_count=True, arrow_span=True, arrow_fresh=True)))
        r.strategy = '大地图+小地图'
        r._position_reanchor_used = False
        r._reanchors = 0
        r._reconfirm_local_results = (self.recovery, deque(Fix(None, 2., time, reason=reason)
            for time, reason in ((101.85, 'few_matches'), (102.06, 'few_inliers'),
                                 (102.16, 'votes_outside_window'), (102.37, 'few_inliers'))))
        r.flight = SimpleNamespace(_lock=threading.RLock(), _held_keys=set())
        r.act = SimpleNamespace(cancelled=Mock(return_value=False), keys_released=Mock(return_value=True),
                                input_allowed=Mock(return_value=True))
        r._world_airborne = Mock(return_value=SimpleNamespace(stamp=102.3))
        r._tick_frame_fresh = Mock(return_value=True)
        r._control_frame_stamp = 102.3
        r._resumed_at = 100.
        r._context = object()
        r.task = SimpleNamespace(_patrol_position_reanchor_pair=Mock(side_effect=self.pair))
        r.est = SimpleNamespace(observe_anchor=Mock(),
                                state=Mock(return_value=SimpleNamespace(holding=False, speed=0., position=(1., 0.))))
        r.controller = SimpleNamespace(clearance=Mock(return_value=100), safe_leg=Mock(return_value=True))
        r._check_context = Mock()
        r._check_mask_config = Mock()
        r._halt = Mock()
        r._resume = Mock()
        r._envelope = Mock(return_value='ok')
        r._raw_fixes = []
        r._event = Mock()
        r.report = dict(calibration_strategy=dict(bigmap_midroute_fixes=0))
        r.auto_report = dict(stats=dict(anchors=0))

    def measure(self, stamp, x=1., *, frame='frame', source='bigmap_player_marker'):
        return SimpleNamespace(verified=True, position=Point(x, 0.), context=self.runner._context,
                               frame_id=frame, captured_at=stamp, source=source)

    def pair(self, label, deadline, checkpoint):
        self.assertAlmostEqual(deadline, 108.3)
        checkpoint()
        self.now = 106.
        checkpoint()
        return self.measure(104.), 2., self.measure(104.3, frame='second'), 2.1

    def test_position_only_no_arrival_no_heading_no_new_turn_budget(self):
        r = self.runner
        self.assertTrue(r._position_reanchor_allowed(self.now, self.recovery))
        r._position_reanchor()
        r.est.observe_anchor.assert_called_once_with((1., 0.), 2.1, 104.3, source='bigmap_position_only')
        self.assertEqual(r.brain.cursor, 0)
        self.assertEqual(r.brain.passed, [])
        self.assertTrue(r.brain._retry_used)
        self.assertEqual(r.brain._recovery_deadline, 109.)
        self.assertFalse(r._position_reanchor_allowed(self.now, self.recovery))
        with self.assertRaises(NavigationError):
            r._position_reanchor()
        r.task._patrol_position_reanchor_pair.assert_called_once()

    def test_not_when_accepted_sample_conflicts_or_no_world_or_only_minimap(self):
        r = self.runner
        r.strategy = '仅小地图'
        self.assertFalse(r._position_reanchor_allowed(self.now, self.recovery))
        r.strategy = '大地图+小地图'
        r._world_airborne.return_value = None
        self.assertFalse(r._position_reanchor_allowed(self.now, self.recovery))
        r._world_airborne.return_value = SimpleNamespace(stamp=102.3)
        r.act.keys_released.return_value = False
        self.assertFalse(r._position_reanchor_allowed(self.now, self.recovery))
        r.act.keys_released.return_value = True
        r._reconfirm_local_results[1].append(Fix((100., 0.), 1., 102.39, accepted=True))
        with self.assertRaises(NavigationError):
            r._position_reanchor()
        r.task._patrol_position_reanchor_pair.assert_not_called()

    def test_no_stale_or_conflicting_or_late_map_measurements(self):
        for why in ('stale', 'conflict', 'same_frame', 'late', 'not_original_marker'):
            with self.subTest(why=why):
                self.setUp()
                r = self.runner

                def read(*_):
                    self.now = 108.4 if why == 'late' else 106.
                    first = self.measure(101. if why == 'stale' else 104.)
                    second = self.measure(104.3, 8. if why == 'conflict' else 1.,
                        frame='frame' if why == 'same_frame' else 'second',
                        source='tp_observation_cache' if why == 'not_original_marker' else 'bigmap_player_marker')
                    return first, 2., second, 2.

                r.task._patrol_position_reanchor_pair.side_effect = read
                with self.assertRaises(NavigationError):
                    r._position_reanchor()
                r.est.observe_anchor.assert_not_called()
                r._resume.assert_not_called()
                self.assertTrue(r._position_reanchor_used)
                self.assertEqual(r.brain.passed, [])

    def test_aa_requires_new_direction_and_guard_after_position_anchor(self):
        r = self.runner
        r._position_reanchor()
        r.brain.position_reanchor_resume_allowed = r._position_reanchor_resume_allowed
        r._resumed_at = 106.
        state = NavState(t=106., position=(1., 0.), velocity=(0., 0.), position_sigma=2., speed=0.,
            camera_yaw=0., camera_sigma=2., character_heading=0., character_sigma=2., turn_rate=40.,
            speed_gain=1., pixels_per_degree=12., holding=False, last_fix_at=104.3, steady=False,
            arrow_heading=0., arrow_sigma=3., arrow_captured_at=105.)
        for at in (106.05, 106.2, 106.35):
            self.assertFalse(r.brain.tick(at, replace(state, t=at, arrow_captured_at=at), []).hold)
        # 三箭头不是开图前的或旧场景的守卫，仍不复飞。
        self.assertIsNotNone(r.brain._reconfirm)
        at = 106.45
        r._control_frame_stamp = at
        r._world_airborne.return_value = SimpleNamespace(stamp=at)
        good = replace(state, t=at, arrow_captured_at=at)
        self.assertFalse(r.brain.tick(at, good, []).hold)
        self.assertIsNone(r.brain._reconfirm)
        r._envelope.return_value = 'geometry'
        self.assertFalse(r.brain.tick(at+.1, good, []).hold)
        self.assertEqual(r.brain.phase, 'failed')


if __name__ == '__main__':
    unittest.main()
