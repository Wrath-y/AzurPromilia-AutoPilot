"""间断W、残速账本及206/201恢复的离线协议；不发送真实输入。"""
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

from src.map.camera_navigation import PositionFix
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError
from tools.camera_navigation_sim import fixture, short_route


class TurnThrottleTests(unittest.TestCase):
    def moving(self):
        runner, task, physics, clock = fixture(short_route((500., 0.)), config={'镜头弧线过点': True})
        runner.cursor = 1
        runner._turn_throttle_enabled = True  # 仅内部协议测试，不走生产自动入口。
        physics.coast_seconds = 4.8
        runner._forward(Point(500., 0.))
        runner.nav.character_heading, runner.nav.character_at = 0., clock.now
        runner.nav.last_fix = PositionFix(physics.position, clock.now, 'minimap', 8., .6)
        return runner, task, physics, clock

    def test_obvious_turn_releases_without_S_or_settle_and_off_cannot_restart(self):
        runner, task, physics, clock = self.moving()
        self.assertFalse(runner._turn_throttle(90.))
        clock.sleep(.81)
        with patch.object(runner, '_settle_stop', side_effect=AssertionError('不许settle')):
            self.assertTrue(runner._turn_throttle(90.))
            runner._forward(Point(500., 0.))
        self.assertIsNone(task._flight.direction_held)
        self.assertFalse([e for e in task._flight.events if e['event'] == 'S_tap'])
        before = physics.velocity
        self.assertGreater(before, 0.)
        frame, stamp = runner._guard()
        runner._sense(frame, stamp)
        clock.sleep(.35)
        runner._forward(Point(500., 0.))
        self.assertEqual(task._flight.direction_held, 'W')
        self.assertGreater(physics.velocity, before*.8)
        self.assertGreater(runner.nav._w_initial_fraction, .5)

    def test_nearly_constant_coast_still_consumes_budget_and_off_checks_envelope(self):
        runner, task, physics, clock = self.moving()
        physics.coast_seconds = 60.
        runner._turn_throttle(90.)
        clock.sleep(.81)
        runner._turn_throttle(90.)
        velocity = physics.velocity
        distance = runner.nav.blind_distance
        clock.sleep(.2)
        runner._consume()
        self.assertGreater(physics.velocity, velocity*.98)
        self.assertGreater(runner.nav.blind_distance, distance)
        runner.controller.safe_leg = lambda a,b: False
        with self.assertRaisesRegex(NavigationError, '滑行.*安全包络'):
            runner._forward(Point(500., 0.))
        self.assertIsNone(task._flight.direction_held)

    def test_failed_release_cannot_claim_off(self):
        runner, task, _, clock = self.moving()
        runner._turn_throttle(90.)
        clock.sleep(.81)
        with patch.object(task._flight, 'release_all'):
            with self.assertRaisesRegex(NavigationError, '松键未确认'):
                runner._turn_throttle(90.)
        self.assertEqual(runner._turn_episode['phase'], 'on')

    def test_small_turn_and_straight_do_not_enter_episode(self):
        runner, task, _, clock = self.moving()
        for error in (0., 12., 27.5):
            self.assertFalse(runner._turn_throttle(error))
            clock.sleep(.1)
        self.assertIsNone(runner._turn_episode)
        self.assertFalse([e for e in task._flight.events if e['event'] == 'W_up'])

    def test_missing_position_does_not_start_new_throttle(self):
        runner, _, _, clock = self.moving()
        clock.sleep(1.)
        self.assertFalse(runner._turn_throttle(90.))
        self.assertIsNone(runner._turn_episode)

    def test_episode_hysteresis_and_wall_limit_do_not_renew_on_resume(self):
        runner, _, _, clock = self.moving()
        runner._turn_throttle(90.)
        episode = runner._turn_episode
        runner._turn_throttle(22.)
        self.assertIs(runner._turn_episode, episode)
        clock.sleep(.81)
        runner._turn_throttle(90.)
        started, follow = episode['started'], runner.nav._follow_started
        clock.sleep(.36)
        runner._forward(Point(500., 0.))
        self.assertEqual(runner._turn_episode['started'], started)
        self.assertEqual(runner.nav._follow_started, follow)
        clock.sleep(runner.TURN_MAX_SECONDS)
        with patch.object(runner, '_recover_alignment') as recovery:
            runner._turn_throttle(90.)
        recovery.assert_called_once_with('turn_throttle_budget_exhausted')

    def test_coast_timestamp_tail_and_repress_preserve_nonzero_velocity(self):
        runner, task, _, clock = self.moving()
        clock.sleep(1.)
        runner._guard()
        task._flight.release_all()
        runner._consume()
        nav = runner.nav
        stopped = clock.now
        distance, duration = nav.blind_distance, nav.blind_held
        clock.sleep(.35)
        runner._consume()
        coast = [s for s in nav._history if s.kind == 'coast']
        self.assertTrue(coast)
        self.assertAlmostEqual(coast[-1].pressed_at, stopped)
        self.assertGreater(nav.blind_distance, distance)
        self.assertGreater(nav.blind_held, duration)
        self.assertGreater(nav._anchor_distance, 0.)
        tail, held = nav.motion_after(stopped+.1)
        self.assertGreater(tail.x, 0.)
        self.assertAlmostEqual(held, .25, places=5)
        self.assertGreater(nav.distance_after(stopped+.1), tail.x)
        prediction = nav.prediction_at(stopped+.1)
        self.assertLess(prediction.x, nav.estimate.x)
        nav.start_forward(clock.now)
        self.assertGreater(nav._w_initial_fraction, .8)

    def test_off_is_not_stationary_endpoint_and_learning_paused(self):
        runner, _, _, clock = self.moving()
        runner._turn_throttle(90.)
        clock.sleep(.81)
        runner._turn_throttle(90.)
        nav = runner.nav
        for dt in (0., .2, .4):
            fix = PositionFix(Point(0., 0.), clock.now+dt, 'minimap', 8., .6)
            nav._note_stationary(fix, True)
        self.assertIsNone(nav.stationary_endpoint(Point(0., 0.), now=clock.now+.4, radius=12.))
        self.assertTrue(nav.speed_learning_paused)

    def test_production_never_creates_duty_even_on_large_error(self):
        runner, task, _, clock = fixture(short_route((500., 0.)), config={'镜头弧线过点': True})
        runner.cursor = 1
        runner._forward(Point(500., 0.))
        runner.nav.character_heading, runner.nav.character_at = 0., clock.now
        runner.nav.last_fix = PositionFix(Point(0., 0.), clock.now, 'minimap', 8., .6)
        self.assertFalse(runner._turn_throttle(90.))
        self.assertIsNone(runner._turn_episode)
        self.assertEqual(task._flight.direction_held, 'W')
        self.assertFalse(task._first_report['continuous_motion']['turn_throttle']['enabled'])

    def test_stale_arrow_off_advances_and_wall_budget_remains_bounded(self):
        runner, task, _, clock = self.moving()
        runner._turn_throttle(90.)
        clock.sleep(.81)
        runner._turn_throttle(90.)
        self.assertEqual(runner._turn_episode['phase'], 'off')
        runner.nav.character_at = clock.now-10.
        clock.sleep(.36)
        runner._arc_steer(Point(500., 0.))
        self.assertEqual(runner._turn_episode['phase'], 'on')
        self.assertFalse([e for e in task._flight.events if e['event'] == 'yaw'])
        clock.sleep(runner.TURN_MAX_SECONDS)
        with patch.object(runner, '_recover_alignment') as recovery:
            runner._arc_steer(Point(500., 0.))
        recovery.assert_called_once_with('turn_throttle_budget_exhausted')

    def test_coast_envelope_uses_same_release_axis_as_motion_ledger(self):
        runner, _, _, clock = self.moving()
        runner._turn_throttle(90.)
        clock.sleep(.81)
        runner._turn_throttle(90.)
        runner.nav.character_heading, runner.nav.character_at = 90., clock.now
        legs=[]
        runner.controller.safe_leg = lambda a,b: legs.append((a,b)) or True
        runner._check_coast_envelope()
        a,b=legs[-1]
        self.assertGreater(b.x,a.x)
        self.assertAlmostEqual(b.y,a.y)


class SlowFollowArbitrationTests(unittest.TestCase):
    def test_normal_route_completes_under_slow_perception_without_zero_W_map_loop(self):
        for latency in (.3,.5,.7):
            with self.subTest(latency=latency):
                runner,task,physics,clock=fixture(
                    short_route((0.,90.),(90.,90.),(90.,180.)),
                    config={'镜头弧线过点':True})
                runner.reader.latency,runner.reader.clock=latency,clock
                self.assertEqual(runner.run()['status'],'complete')
                self.assertGreater(runner.nav.total_held,1.)
                self.assertEqual(len(task.map_events),1)  # 只允许最后的真实终点确认。
                self.assertFalse([e for e in runner.camera_report['events']
                                  if e['event']=='turn_throttle_start'])
                requests=[e for e in runner.camera_report['events'] if e['event']=='reanchor_requested']
                self.assertTrue(requests)
                self.assertTrue(all(e['reason']=='route_end_confirmation' for e in requests))
                self.assertFalse(task._flight._held_keys)

    def test_processing_clock_advances_without_faking_capture_freshness_or_yaw_starvation(self):
        for latency in (.3,.5,.7):
            with self.subTest(latency=latency):
                runner, task, physics, clock = fixture(short_route((500., 0.)),
                    config={'镜头弧线过点': True})
                runner.cursor=1
                runner._forward(Point(500., 0.))
                # 先确认原轴，再实际派发小舵；read消耗真实模拟钟，帧stamp仍是采集时刻。
                for _ in range(10):
                    frame,stamp=runner._guard()
                    runner._sense(frame,stamp)
                    runner._forward(Point(500., 0.))
                self.assertTrue(runner.nav.heading_confirmed)
                # 请求超过12°观测死区、但仍在15°fine范围内，专测pending门。
                origin=runner.nav.control_position(clock.now)
                angle=math.radians(runner.nav.camera_heading+13.)
                aim=Point(origin.x+500.*math.cos(angle),origin.y+500.*math.sin(angle))
                self.assertEqual(runner._arc_steer(aim), 'stepped')
                committed=runner.nav._last_yaw_at
                runner.reader.latency, runner.reader.clock=latency,clock
                confirmed=None
                for _ in range(8):
                    frame,stamp=runner._guard()
                    before=clock.now
                    runner._sense(frame,stamp)
                    self.assertAlmostEqual(clock.now-before,latency)
                    self.assertLess(stamp,clock.now)
                    if runner.nav.heading_confirmed:
                        confirmed=runner.nav._confirmed_at
                        break
                    runner._arc_steer(aim)
                    self.assertEqual(runner.nav._last_yaw_at,committed)
                    runner._forward(aim)
                self.assertIsNotNone(confirmed)
                self.assertGreaterEqual(confirmed-committed,
                    runner.nav.config.follow_min_seconds+runner.nav.config.follow_stable_seconds-1e-6)
                self.assertEqual(runner.nav.config.frame_max_age,.75)
                self.assertFalse(task.map_events)
                self.assertFalse([e for e in task._flight.events if e['event']=='W_up'])


class HeadingFacadeWiringTests(unittest.TestCase):
    def rebuild(self, runner, task, **kwargs):
        from src.map.camera_patrol import CameraPatrolRunner
        origin, error = runner._origin
        return CameraPatrolRunner(task, runner.controller, runner.route, origin, error,
                                  start_counter=0, clock=runner.clock, **kwargs)

    def test_three_modes_pass_to_facade_constructor_and_report_diagnostics(self):
        from pathlib import Path
        for mode in ('legacy', 'experimental', 'shadow'):
            runner, task, _, _ = fixture()
            task.config['小地图朝向算法'] = mode
            task._first_out = Path('isolated-output')
            reader = unittest.mock.Mock()
            reader.diagnostics = {'requested_mode': mode, 'effective_mode': mode}
            with patch('src.map.camera_patrol.CharacterHeadingFacade', return_value=reader) as factory:
                created = self.rebuild(runner, task)
            factory.assert_called_once_with(task.storage_root, mode=mode,
                shadow_output=task._first_out/'heading_shadow_compare.jsonl')
            self.assertIs(created.reader, reader)
            self.assertEqual(created._heading_diagnostics()['requested_mode'], mode)
            reader.set_context.assert_called_once_with(run_id='isolated-output', route_id='sim')

    def test_shared_run_context_not_overwritten_by_missing_task_run_id(self):
        from pathlib import Path
        runner, task, _, _ = fixture()
        class Reader:
            def __init__(self):
                self.context={'run_id':'shared-real-run'}
            def set_context(self,**context):
                self.context.update(context)
        reader=Reader()
        self.rebuild(runner,task,heading_reader=reader)
        self.assertEqual(reader.context['run_id'],'shared-real-run')
        task._first_out=Path('actual-run-id')
        self.rebuild(runner,task,heading_reader=reader)
        self.assertEqual(reader.context['run_id'],'actual-run-id')
        task._first_run_id='explicit-run-id'
        self.rebuild(runner,task,heading_reader=reader)
        self.assertEqual(reader.context['run_id'],'explicit-run-id')

    def test_shared_factory_and_explicit_injection_have_priority(self):
        runner, task, _, _ = fixture()
        shared, injected = unittest.mock.Mock(), unittest.mock.Mock()
        task._patrol_heading_reader = unittest.mock.Mock(return_value=shared)
        with patch('src.map.camera_patrol.CharacterHeadingFacade') as constructor:
            self.assertIs(self.rebuild(runner, task).reader, shared)
            self.assertIs(self.rebuild(runner, task, heading_reader=injected).reader, injected)
        task._patrol_heading_reader.assert_called_once_with()
        constructor.assert_not_called()


class AnchorRecoveryTests(unittest.TestCase):
    def test_206_short_W_two_310_arrows_close_once_then_bounded_W_validation(self):
        runner, task, physics, clock = fixture(short_route((500., 0.)))
        runner.cursor = 1
        runner.nav.camera_heading = 310.
        physics.character = physics.camera = 310.
        runner._forward(Point(500., 0.))
        clock.sleep(.12)  # 合计约.22s，不够preceding_W_follow
        runner._anchor('W_follow_evidence_timeout')
        self.assertFalse(runner.nav.heading_confirmed)
        self.assertEqual(len(task.map_events), 1)
        self.assertEqual(len(task.map_closes), 1)
        self.assertIsNotNone(runner._heading_recovery)
        self.assertAlmostEqual(runner.nav.camera_heading, 310.)
        runner._forward(Point(500., 0.))
        for _ in range(8):
            frame, stamp = runner._guard()
            runner._sense(frame, stamp)
            runner._check_heading_recovery()
            clock.sleep(.15)
        self.assertTrue(runner.nav.heading_confirmed)
        self.assertIsNone(runner._heading_recovery)
        self.assertEqual(len(task.map_events), 1)

    def test_bounded_validation_cannot_reopen_map_on_failure(self):
        runner, task, _, clock = fixture(short_route((500., 0.)))
        runner.cursor = 1
        runner._heading_recovery = dict(started=clock.now-8., held=0., distance=0., attempts=0)
        with self.assertRaisesRegex(NavigationError, '验证不足.*不循环开图'):
            runner._check_heading_recovery()
        self.assertFalse(task.map_events)
        self.assertFalse(task._flight._held_keys)

    def test_201_stable_independent_progress_clears_streak_not_total_guard(self):
        runner, _, _, clock = fixture(short_route((500., 0.)))
        runner._heading_anchors = 2
        nav = runner.nav
        nav.reanchors = 7
        nav.heading_phase, nav.camera_source = 'confirmed', 'minimap_arrow+W_follow'
        nav.last_fix = PositionFix(Point(0., 0.), clock.now, 'minimap', 8., .6)
        runner._check_heading_recovery()
        clock.sleep(1.6)
        nav.total_held += 1.5
        nav.last_fix = PositionFix(Point(12., 0.), clock.now, 'minimap', 8., .6)
        runner._check_heading_recovery()
        self.assertEqual(runner._heading_anchors, 0)
        self.assertEqual(nav.reanchors, 7)
        nav.camera_heading = 0.
        self.assertFalse(nav._confirm_heading(46.84, clock.now, 'minimap_displacement'))
        self.assertAlmostEqual(nav.camera_heading, 0.)

    def test_consecutive_failure_still_stops_before_third_map(self):
        runner, task, _, _ = fixture(short_route((500., 0.)))
        runner._heading_anchors = 2
        with self.assertRaisesRegex(NavigationError, '连续缺失'):
            runner._anchor('W_follow_evidence_timeout')
        self.assertFalse(task.map_events)


if __name__ == '__main__':
    unittest.main()
