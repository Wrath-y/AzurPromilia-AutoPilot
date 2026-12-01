"""206 b9adaaaa 数值回放及有界恢复；只用纯状态机和SimFlight，不发真实输入。"""
from dataclasses import replace
import unittest
from unittest.mock import patch

from src.map.camera_navigation import CameraNavConfig, PositionFix
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError
from tools.camera_navigation_sim import fixture, short_route


ARC = {'镜头弧线过点': True}


class Replay206Tests(unittest.TestCase):
    def test_100_camera_9039_character_small_yaw_can_confirm_after_W(self):
        runner, _, _, _ = fixture(config=ARC)
        nav = runner.nav
        nav.camera_heading = 90.39
        nav.observe_character(90.39, 100., now=100.)
        nav.commit_yaw(-144, at=100.1, moving=False)  # 9.6°，旧>=8/<4门控误拒
        nav.start_forward(100.2)
        nav.observe_character(90.39, 100.7, now=100.7)
        self.assertTrue(nav.observe_character(90.39, 100.95, now=100.95))
        self.assertTrue(nav.heading_confirmed)
        self.assertFalse(nav._calib_samples)

    def test_stationary_small_yaw_arrow_never_confirms_camera(self):
        runner, _, _, _ = fixture(config=ARC)
        nav = runner.nav
        nav.observe_character(90.39, 100., now=100.)
        nav.camera_heading = 90.39
        nav.commit_yaw(-144, at=100.1, moving=False)
        for t in (100.7, 100.95, 101.2):
            self.assertFalse(nav.observe_character(90.39, t, now=t))
        self.assertAlmostEqual(nav.camera_heading, 99.99)
        self.assertEqual(nav.follow_rejection, 'stationary_or_follow_window')

    def test_32_camera_275_character_error_keeps_continuous_W(self):
        runner, task, _, clock = fixture(config=ARC)
        runner._forward(Point(1000., 0.))
        for _ in range(12):
            runner.nav.character_at = clock.now
            runner.nav.character_heading = 62.5
            runner.nav.camera_heading = 86.8
            self.assertNotEqual(runner._arc_steer(Point(0., 1000.)), 'diverged')
            clock.sleep(.35)
        self.assertEqual(task._flight.direction_held, 'W')
        self.assertFalse([e for e in task._flight.events if e['event'] == 'W_up'])

    def timeout_nav(self, *, arrow=True, position=True):
        runner, _, _, _ = fixture(config=ARC)
        nav = runner.nav
        nav.config = replace(nav.config, blind_seconds=12., blind_meters=90.)
        nav.start_forward(100.)
        nav.camera_heading = 45.  # 缺乏稳定跟随，不在角度观测容差内
        nav._held_since_fix, nav._distance_since_fix = .27, 2.82
        if position:
            nav.last_fix = PositionFix(Point(1., 0.), 102.5, 'minimap', 8., .6)
        if arrow:
            nav.character_heading, nav.character_at = 0., 102.5
        return nav

    def test_027_seconds_282_meters_timeout_prefers_local_recovery(self):
        nav = self.timeout_nav()
        action = nav.decide(Point(500., 0.), now=102.6)
        self.assertEqual((action.kind, action.reason), ('recover', 'W_follow_evidence_timeout'))
        self.assertEqual((nav.blind_held, nav.blind_distance), (.27, 2.82))
        self.assertEqual(nav.blind_limits(102.6), (12., 90.))

    def test_missing_position_or_heading_retains_safe_map_fallback(self):
        for arrow, position in ((False, True), (True, False), (False, False)):
            nav = self.timeout_nav(arrow=arrow, position=position)
            self.assertEqual(nav.decide(Point(500., 0.), now=102.6).kind, 'reanchor')
            self.assertEqual((nav.blind_held, nav.blind_distance), (.27, 2.82))

    def test_actual_360_over_15_is_24_not_90_and_user_cap_is_kept(self):
        runner, task, _, clock = fixture(config=ARC)
        runner.nav.config = replace(runner.nav.config, max_pixels=360)
        runner._forward(Point(1000., 0.))
        runner.nav.character_heading, runner.nav.character_at = 0., clock.now
        self.assertEqual(runner._arc_steer(Point(0., 1000.)), 'stepped')
        event = next(e for e in runner.camera_report['events'] if e['event'] == 'arc_yaw')
        self.assertEqual(abs(event['mouse_dx']), 360)
        self.assertAlmostEqual(event['actual_delta_deg'], 24.)
        self.assertGreater(event['requested_delta_deg'], 80.)
        self.assertTrue(event['limited'])
        self.assertEqual(runner.settings['max_pixels'], 200)  # 未改用户设置


class RecoveryProtocolTests(unittest.TestCase):
    def moving_runner(self):
        runner, task, physics, clock = fixture(short_route((0., 200.)), config=ARC)
        runner.cursor = 1
        runner._forward(Point(0., 200.))
        return runner, task, physics, clock

    def test_large_98_to_130_error_growth_requests_recovery(self):
        runner, _, _, clock = self.moving_runner()
        nav = runner.nav
        result = None
        for gap in (98., 110., 130.):
            nav.character_heading = (90.-gap) % 360.
            nav.camera_heading, nav.character_at = 90., clock.now
            result = runner._arc_steer(Point(0., 1000.))
            clock.sleep(.45)
        self.assertEqual(result, 'diverged')
        self.assertIn(runner._arc_recovery_reason, ('arc_error_growth', 'arc_long_follow'))

    def test_large_reverse_oscillation_requests_bounded_recovery(self):
        runner, _, _, clock = self.moving_runner()
        for gap in (70., -70., 70.):
            runner.nav.character_heading = (90.-gap) % 360.
            runner.nav.character_at = clock.now
            runner.nav.camera_heading = 90.
            result = runner._arc_steer(Point(0., 1000.))
            clock.sleep(.45)
        self.assertEqual(result, 'diverged')
        self.assertEqual(runner._arc_recovery_reason, 'arc_oscillation')

    def test_moderate_angle_stagnation_with_measured_approach_keeps_W(self):
        runner, task, _, clock = self.moving_runner()
        for i in range(12):
            nav = runner.nav
            nav.last_fix = PositionFix(Point(0., i*2.), clock.now, 'minimap', 8., .6)
            nav.character_heading, nav.character_at = 55., clock.now
            nav.camera_heading = 90.
            self.assertNotEqual(runner._arc_steer(Point(0., 1000.)), 'diverged')
            clock.sleep(.4)
        self.assertEqual(task._flight.direction_held, 'W')
        self.assertIsNone(runner._turn_episode)
        self.assertFalse([e for e in task._flight.events if e['event'] == 'W_up'])
        self.assertFalse([e for e in task._flight.events if e['event'] == 'S_tap'])

    def test_recovery_settles_then_statically_aligns_before_next_W(self):
        runner, task, physics, clock = self.moving_runner()
        physics.position = Point(15., 0.)
        runner.nav.estimate = physics.position
        runner.nav._held_since_fix, runner.nav._distance_since_fix = .27, 2.82
        runner._recover_alignment('arc_error_growth')
        events = task._flight.events
        up = next(i for i,e in enumerate(events) if e['event'] == 'W_up')
        yaws = [e for e in events[up+1:] if e['event'] == 'yaw']
        self.assertTrue(yaws)
        self.assertTrue(all(not e['moving'] for e in yaws))
        self.assertIsNone(task._flight.direction_held)
        self.assertEqual(runner.nav.heading_phase, 'align')
        aligned = next(e for e in runner.camera_report['events'] if e['event'] == 'local_recovery_aligned')
        self.assertLessEqual(abs(aligned['camera_error_deg']), 15.)
        runner._forward(Point(0., 200.))
        self.assertEqual(runner.nav.heading_phase, 'following')
        self.assertGreater(task._flight.events[-1]['at'], yaws[-1]['at'])
        self.assertLessEqual(runner._recoveries[1][1], runner.MAX_RECOVERY_SECONDS_PER_LEG)

    def test_recovery_does_not_reset_or_extend_blind_budget_without_new_fix(self):
        runner, _, _, _ = self.moving_runner()
        nav = runner.nav
        runner._stop('test_budget_snapshot')
        nav._held_since_fix, nav._distance_since_fix = 2., 20.
        def sense(frame, stamp):
            nav.last_fix = PositionFix(nav.estimate, stamp, 'minimap', 8., .6)
            nav.character_heading, nav.character_at = 0., stamp
        with patch.object(runner, '_sense', side_effect=sense), patch.object(runner, '_settle_stop'):
            runner._recover_alignment('W_follow_evidence_timeout')
        self.assertGreater(nav.blind_held, 2.)
        self.assertAlmostEqual(nav.blind_distance-20., (nav.blind_held-2.)*nav.speed_upper)
        self.assertTrue(any(item.kind == 'coast' for item in nav._history))
        self.assertEqual(nav.blind_limits(runner.clock.now), (8., 60.))

    def test_recovery_count_and_total_time_are_bounded(self):
        for budget in ((2, 0.), (0, 24.)):
            runner, task, _, _ = self.moving_runner()
            runner._recoveries[1] = budget
            with self.assertRaisesRegex(NavigationError, '恢复次数/总时长耗尽'):
                runner._recover_alignment('arc_oscillation')
            self.assertFalse(task._flight._held_keys)

    def test_recovery_yaw_denial_never_restarts_W(self):
        runner, task, _, _ = self.moving_runner()
        task._flight.fail_yaw = True
        with self.assertRaisesRegex(NavigationError, '派发未确认'):
            runner._recover_alignment('arc_error_growth')
        self.assertFalse(task._flight._held_keys)
        self.assertEqual(len([e for e in task._flight.events if e['event'] == 'W_down']), 1)

    def test_recovery_near_ordinary_point_hands_back_to_real_arrival_without_empty_yaws(self):
        runner, task, physics, clock = fixture(short_route((50.,0.),(90.,0.)), config=ARC)
        runner.cursor=1
        physics.position=Point(45.,0.)
        from src.map.camera_navigation import CameraNavigation
        runner.nav=CameraNavigation(PositionFix(physics.position,clock.now,'tp_cache',1.),
            220.,speed=12.,config=runner.nav.config,speed_model=runner.nav.speed_model)
        runner._forward(Point(50.,0.))
        runner._recover_alignment('arc_error_growth')
        # 一张到点帧只交回普通等待；下一张独立采集才能走真实到达处理。
        if runner.cursor==1:
            clock.sleep(.3)
            frame,stamp=runner._guard()
            runner._sense(frame,stamp)
            self.assertTrue(runner._finish_current_arrival(runner.route[1],Point(50.,0.),12.))
        self.assertEqual(runner.cursor,2)
        self.assertEqual(runner.passed[-1]['point_id'],runner.route[1]['point_id'])
        self.assertFalse([e for e in task._flight.events if e['event']=='yaw'])
        self.assertFalse(task.map_events)
        self.assertEqual(runner._recoveries[1][0],1)
        self.assertNotIn(2,runner._recoveries)

    def test_arrival_pending_appearing_during_yaw_settle_exits_recovery_loop(self):
        runner, task, physics, clock = fixture(short_route((50.,0.),(90.,0.)), config=ARC)
        runner.cursor=1
        runner.nav.camera_heading=220.
        runner.nav.last_fix=PositionFix(physics.position,clock.now,'minimap',8.,.6)
        original_settle=runner._settle_stop
        calls=[]
        def settle():
            calls.append(clock.now)
            if len(calls)==2:  # _yaw内部收束后才出现普通点附近位置。
                physics.position=Point(45.,0.)
                runner.nav.estimate=physics.position
            original_settle()
            if len(calls)>=2:
                runner.nav.last_fix=PositionFix(physics.position,clock.now,'minimap',8.,.6)
        with patch.object(runner,'_settle_stop',side_effect=settle):
            runner._recover_alignment('arc_error_growth')
        self.assertLessEqual(len(calls),3)
        self.assertFalse([e for e in task._flight.events if e['event']=='yaw'])
        self.assertFalse(task.map_events)
        self.assertEqual(runner._recoveries[1][0],1)

    def test_stop_diagnostics_include_parent_reason_cursor_errors_and_budgets(self):
        runner, _, _, _ = self.moving_runner()
        runner._stop('arc_error_growth')
        event = next(e for e in runner.camera_report['events'] if e['event'] == 'camera_stop')
        self.assertEqual(event['reason'], 'arc_error_growth')
        self.assertEqual(event['cursor'], 1)
        for key in ('camera_error_deg', 'character_error_deg', 'position_evidence_age',
                    'character_evidence_age', 'blind_held_seconds', 'blind_distance_m',
                    'effective_blind_seconds', 'effective_blind_distance_m', 'follow_rejection'):
            self.assertIn(key, event)

    def test_normally_converging_ninety_corner_keeps_W_without_local_recovery(self):
        runner, task, physics, _ = fixture(short_route((0., 90.), (90., 90.), (90., 180.)), config=ARC)
        physics.turn_rate = 27.5
        self.assertEqual(runner.run()['status'], 'complete')
        self.assertFalse([e for e in runner.camera_report['events'] if e['event'] == 'local_recovery_start'],
                         [e for e in runner.camera_report['events'] if e['event'] in
                          ('arc_no_progress', 'heading_follow_rejected', 'heading_confirmed', 'yaw_committed')][:50])
        self.assertEqual(len([e for e in task._flight.events if e['event'] == 'W_up']), 1)
        self.assertFalse([e for e in runner.camera_report['events'] if e['event'] == 'turn_throttle_off'])
        self.assertFalse([e for e in task._flight.events if e['event'] == 'S_tap'])


if __name__ == '__main__':
    unittest.main()
