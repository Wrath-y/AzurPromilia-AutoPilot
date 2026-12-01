"""合成 NavState 验证实测转身与回线阻尼合同；无输入、无仿真、无用户配置。"""
import math
import unittest
from dataclasses import replace

from src.autopilot.brain import ANCHOR, CRUISE, PIVOT, STOPPING, Brain, Waypoint
from src.autopilot.estimator import NavState
from src.autopilot.guidance import GuidanceConfig
from src.autopilot.settled_course import SettledCourseBrain, SettledCourseConfig


class SettledCourseTests(unittest.TestCase):
    def prepared(self, **options):
        cfg = SettledCourseConfig(units=1., cruise_speed=9., **options)
        route = [Waypoint(-200., 0., 12.), Waypoint(0., 0., 12.),
                 Waypoint(200., 0., 12.), Waypoint(300., 100., 12., final=True)]
        return SettledCourseBrain(route, cfg, GuidanceConfig(units=1.),
                                  start_cursor=2, departure=(0., 0.))

    def state(self, t, **changes):
        state = NavState(
            t=t, position=(30., 0.), velocity=(0., 0.), position_sigma=.3,
            speed=0., camera_yaw=0., camera_sigma=1., character_heading=90.,
            character_sigma=1., turn_rate=90., speed_gain=1., pixels_per_degree=5.,
            holding=False, last_fix_at=t, steady=False, hold_seconds=0.,
            turn_rate_samples=3, arrow_heading=90., arrow_captured_at=t, arrow_sigma=1.)
        return replace(state, **changes)

    def step(self, brain, t, **changes):
        return brain.tick(t, self.state(t, **changes), [])

    def events(self, brain, name):
        return [event for event in brain.events if event.get('event') == name]

    def requested_tap(self, brain=None, **options):
        brain = self.prepared(**options) if brain is None else brain
        for t in (0., .2, .21):
            self.assertFalse(self.step(brain, t).hold)
        self.assertEqual(brain.phase, PIVOT)
        requested = .4
        cmd = self.step(brain, requested)
        self.assertTrue(cmd.hold)
        self.assertFalse(cmd.brake)
        self.assertEqual(len(self.events(brain, 'settled_turn_start')), 1)
        return brain, requested

    def pressed_tap(self, **options):
        brain, requested = self.requested_tap(**options)
        pressed = requested + .05
        brain.observe_motion(epoch=1, pressed_at=pressed)
        cmd = self.step(brain, pressed + .01, holding=True, speed=9., hold_seconds=.01)
        self.assertTrue(cmd.hold)
        self.assertFalse(cmd.brake)
        return brain, requested, pressed

    def held_launch(self):
        brain, requested, pressed = self.pressed_tap()
        for elapsed in (.16, .28, .36):
            cmd = self.step(brain, pressed + elapsed, holding=True, speed=9.,
                            hold_seconds=elapsed, arrow_heading=0.)
            self.assertTrue(cmd.hold)
            self.assertFalse(cmd.brake)
        self.assertEqual(brain.phase, CRUISE)
        self.assertEqual(len(self.events(brain, 'settled_launch_start')), 1)
        return brain, requested, pressed, pressed + .36

    def cruise_pair(self):
        brain = self.prepared()
        original = Brain(brain.route, brain.cfg, brain.g, start_cursor=2, departure=(0., 0.))
        for item in (brain, original):
            item._set(CRUISE, 0.)
        return brain, original

    def cruise_state(self, t=1., *, y=4., lateral=-3., **changes):
        vx = math.sqrt(9. ** 2 - lateral ** 2)
        heading = math.degrees(math.atan2(lateral, vx)) % 360.
        state = self.state(t, position=(30., y), velocity=(vx, lateral), speed=9.,
                           holding=True, hold_seconds=2., steady=True,
                           character_heading=heading, arrow_heading=heading)
        return replace(state, **changes)

    def fixes(self, t=1., *, y=4., lateral=-3., sigma=.3):
        vx = math.sqrt(9. ** 2 - lateral ** 2)
        return [dict(source='sift', captured_at=t - age,
                     position=(30. - vx * age, y - lateral * age), sigma=sigma)
                for age in (.6, .3, 0.)]

    def restart(self, brain, t, action):
        if action == 'reanchor':
            brain.on_anchor(t, (0., 0.), .3, confirm=False)
        elif action == 'interrupt':
            brain.interrupt(t, 'synthetic_guard')
            self.assertFalse(self.step(brain, t + .001).hold)
            brain.resume(t + .01, 'synthetic_guard_cleared')
        else:
            brain.resume(t, 'synthetic_resume')

    def test_late_actual_press_holds_for_scaled_duration(self):
        for scale in (.5, 1., 1.6):
            with self.subTest(scale=scale):
                brain, requested = self.requested_tap(pivot_tap_scale=scale)
                self.assertTrue(self.step(brain, requested + .15).hold)
                self.assertEqual(self.events(brain, 'settled_tap_started'), [])
                pressed = requested + .2
                brain.observe_motion(epoch=1, pressed_at=pressed)
                duration = .35 * scale
                for elapsed in (.01, duration - .001):
                    cmd = self.step(brain, pressed + elapsed, holding=True,
                                    speed=9., hold_seconds=elapsed)
                    self.assertTrue(cmd.hold)
                    self.assertFalse(cmd.brake)
                    self.assertEqual(cmd.yaw_pixels, 0)
                    self.assertEqual(brain.phase, PIVOT)
                cmd = self.step(brain, pressed + duration + .001, holding=True,
                                speed=9., hold_seconds=duration + .001)
                self.assertFalse(cmd.hold)
                self.assertTrue(cmd.brake)
                starts = self.events(brain, 'settled_tap_started')
                self.assertEqual(len(starts), 1)
                self.assertAlmostEqual(starts[0]['requested_at'], requested)
                self.assertAlmostEqual(starts[0]['pressed_at'], pressed)
                self.assertAlmostEqual(starts[0]['seconds'], duration)

    def test_old_epoch_cannot_acknowledge_or_release_current_tap(self):
        brain = self.prepared()
        brain.observe_motion(epoch=7, pressed_at=0.)
        brain, requested = self.requested_tap(brain)
        for epoch in (6, 7):
            brain.observe_motion(epoch=epoch, pressed_at=requested + .05)
        self.assertTrue(self.step(brain, requested + .1, holding=True, speed=9.).hold)
        self.assertEqual(self.events(brain, 'settled_tap_started'), [])
        pressed = requested + .2
        brain.observe_motion(epoch=8, pressed_at=pressed)
        self.assertTrue(self.step(brain, pressed + .01, holding=True, speed=9.).hold)
        brain.observe_motion(epoch=7, pressed_at=requested + .05,
                             ended_at=pressed + .02, released_at=pressed + .03,
                             release_confirmed=True)
        cmd = self.step(brain, pressed + .34, holding=True, speed=9., hold_seconds=.34)
        self.assertTrue(cmd.hold)
        self.assertFalse(cmd.brake)
        starts = self.events(brain, 'settled_tap_started')
        self.assertEqual([event['epoch'] for event in starts], [8])
        self.assertAlmostEqual(starts[0]['pressed_at'], pressed)
        self.assertEqual(self.events(brain, 'settled_turn_end'), [])

    def test_dispatch_confirmation_wait_is_bounded(self):
        brain, requested = self.requested_tap()
        self.assertTrue(self.step(brain, requested + .59).hold)
        cmd = self.step(brain, requested + .61)
        self.assertFalse(cmd.hold)
        self.assertTrue(cmd.brake)
        self.assertEqual(brain.phase, STOPPING)
        ended = self.events(brain, 'settled_turn_end')
        self.assertEqual(len(ended), 1)
        self.assertEqual(ended[0]['reason'], 'settled_hold_unconfirmed')
        self.assertFalse(ended[0]['reached'])
        self.assertEqual(self.events(brain, 'settled_launch_start'), [])
        self.assertEqual(self.events(brain, 'stop')[-1]['after'], ANCHOR)

    def test_next_tap_waits_at_least_point_fifteen_after_s_completed(self):
        brain, _, pressed = self.pressed_tap()
        release_requested = pressed + .36
        cmd = self.step(brain, release_requested, holding=True, speed=9., hold_seconds=.36)
        self.assertFalse(cmd.hold)
        self.assertTrue(cmd.brake)
        released = release_requested + .02
        brain.observe_motion(epoch=1, pressed_at=pressed, ended_at=release_requested + .01,
                             released_at=released, release_confirmed=True)
        # W 已松开且暂停时间已过，S 尚未完成仍不能再次请求 W。
        for t in (released + .01, released + .16):
            self.assertFalse(self.step(brain, t).hold)
        brake_completed = 1.1
        brain.on_brake_completed(brake_completed)
        self.assertFalse(self.step(brain, brake_completed).hold)
        self.assertFalse(self.step(brain, brake_completed + .149).hold)
        commands = [self.step(brain, brake_completed + offset) for offset in (.16, .36)]
        self.assertTrue(any(cmd.hold for cmd in commands))
        second_press = brake_completed + .37
        brain.observe_motion(epoch=2, pressed_at=second_press)
        self.assertTrue(self.step(brain, second_press + .01, holding=True, speed=9.).hold)
        releases = self.events(brain, 'settled_tap_released')
        self.assertEqual(len(releases), 1)
        self.assertAlmostEqual(releases[0]['released_at'], released)
        self.assertAlmostEqual(releases[0]['brake_completed_at'], brake_completed)
        self.assertAlmostEqual(releases[0]['held_seconds'], released - pressed)
        starts = self.events(brain, 'settled_tap_started')
        self.assertEqual([event['epoch'] for event in starts], [1, 2])
        self.assertGreaterEqual(starts[-1]['pressed_at'] - brake_completed, .15)

    def test_fresh_direction_in_same_w_hands_off_without_release(self):
        brain, _, pressed = self.pressed_tap()
        for elapsed in (.16, .28, .34):
            cmd = self.step(brain, pressed + elapsed, holding=True, speed=9.,
                            hold_seconds=elapsed, arrow_heading=0.)
            self.assertTrue(cmd.hold)
            self.assertFalse(cmd.brake)
            self.assertEqual(brain.phase, PIVOT)
        launched = pressed + .36
        cmd = self.step(brain, launched, holding=True, speed=9., hold_seconds=.36,
                        arrow_heading=0.)
        self.assertTrue(cmd.hold)
        self.assertFalse(cmd.brake)
        self.assertEqual(brain.phase, CRUISE)
        ended = self.events(brain, 'settled_turn_end')
        self.assertEqual(len(ended), 1)
        self.assertTrue(ended[0]['reached'])
        self.assertEqual(ended[0]['reason'], 'measured_while_held')
        for offset in (.1, .24, .37):
            cmd = self.step(brain, launched + offset, holding=True, speed=9.,
                            hold_seconds=.36 + offset, arrow_heading=0.)
            self.assertTrue(cmd.hold)
            self.assertFalse(cmd.brake)
        launch_end = self.events(brain, 'settled_launch_end')
        self.assertEqual(len(launch_end), 1)
        self.assertTrue(launch_end[0]['reached'])
        self.assertEqual(launch_end[0]['reason'], 'direction_captured')
        self.assertEqual(len(self.events(brain, 'settled_tap_started')), 1)
        self.assertEqual(self.events(brain, 'settled_tap_released'), [])
        self.assertEqual(self.events(brain, 'stop'), [])

    def test_repeated_arrow_frame_cannot_prove_held_direction_ready(self):
        brain, _, pressed = self.pressed_tap()
        captured = pressed + .16
        for elapsed in (.16, .28):
            cmd = self.step(brain, pressed + elapsed, holding=True, speed=9.,
                            hold_seconds=elapsed, character_heading=0., arrow_heading=0.,
                            arrow_captured_at=captured)
            self.assertTrue(cmd.hold)
        cmd = self.step(brain, pressed + .36, holding=True, speed=9., hold_seconds=.36,
                        character_heading=0., arrow_heading=0., arrow_captured_at=captured)
        self.assertFalse(cmd.hold)
        self.assertTrue(cmd.brake)
        self.assertEqual(self.events(brain, 'settled_launch_start'), [])
        self.assertFalse(any(event['reached'] for event in self.events(brain, 'settled_turn_end')))

    def test_turn_budget_is_not_reached_and_launch_has_a_deadline(self):
        brain, _, pressed = self.pressed_tap(pivot_max_s=1.)
        release_requested = pressed + .36
        cmd = self.step(brain, release_requested, holding=True, speed=9., hold_seconds=.36)
        self.assertTrue(cmd.brake)
        brain.observe_motion(epoch=1, pressed_at=pressed, ended_at=release_requested,
                             released_at=release_requested + .01, release_confirmed=True)
        brain.on_brake_completed(.9)
        self.assertFalse(self.step(brain, .9).hold)
        launched = 1.21
        cmd = self.step(brain, launched)
        self.assertTrue(cmd.hold)
        self.assertFalse(cmd.brake)
        self.assertEqual(brain.phase, CRUISE)
        ended = self.events(brain, 'settled_turn_end')
        self.assertEqual(len(ended), 1)
        self.assertFalse(ended[0]['reached'])
        self.assertEqual(ended[0]['reason'], 'tap_budget_exhausted')
        for elapsed in (.2, 1., 2.49):
            cmd = self.step(brain, launched + elapsed, holding=True, speed=9.,
                            hold_seconds=elapsed, arrow_heading=90.)
            self.assertTrue(cmd.hold)
            self.assertFalse(cmd.brake)
        cmd = self.step(brain, launched + 2.51, holding=True, speed=9., hold_seconds=2.51)
        self.assertFalse(cmd.hold)
        self.assertTrue(cmd.brake)
        self.assertEqual(brain.phase, STOPPING)
        launch_end = self.events(brain, 'settled_launch_end')
        self.assertEqual(len(launch_end), 1)
        self.assertEqual(launch_end[0]['reason'], 'launch_timeout')
        self.assertFalse(launch_end[0]['reached'])
        self.assertEqual(self.events(brain, 'stop')[-1]['after'], ANCHOR)
        self.assertEqual(brain.passed, [])

    def test_changed_target_cannot_consume_old_pivot_done(self):
        brain = self.prepared()
        # 模拟基类上一目标遗留的完成标志，不构造任何转身私有字典。
        brain._pivot_done = True
        brain.route[2] = Waypoint(200., 200., 12.)
        for t in (0., .2):
            cmd = self.step(brain, t, position=(0., 0.), camera_yaw=45.,
                            character_heading=0., arrow_heading=0., turn_rate=60.)
            self.assertFalse(cmd.hold)
        self.assertEqual(brain.phase, PIVOT)
        self.assertEqual(len(self.events(brain, 'settled_turn_start')), 1)
        self.assertEqual(self.events(brain, 'settled_launch_start'), [])

    def test_invalid_arrow_aborts_launch_without_claiming_reached(self):
        bad_readings = [dict(arrow_heading=None), dict(arrow_heading=True),
                        dict(arrow_heading=math.nan), dict(arrow_heading=math.inf),
                        dict(arrow_sigma=0.), dict(arrow_sigma=9.), dict(arrow_sigma=math.nan),
                        dict(arrow_captured_at=None), dict(arrow_captured_at=True),
                        dict(arrow_captured_at=.1), dict(arrow_captured_at=2.)]
        for changes in bad_readings:
            with self.subTest(reading=changes):
                brain, _, _, launched = self.held_launch()
                cmd = self.step(brain, launched + .1, holding=True, speed=9., **changes)
                self.assertFalse(cmd.hold)
                self.assertTrue(cmd.brake)
                self.assertEqual(brain.phase, STOPPING)
                ended = self.events(brain, 'settled_launch_end')
                self.assertEqual(len(ended), 1)
                self.assertFalse(ended[0]['reached'])
                self.assertEqual(ended[0]['reason'], 'launch_observation_unavailable')

    def test_interrupt_resume_and_reanchor_retire_turn_launch_and_damping(self):
        for action in ('interrupt', 'resume', 'reanchor'):
            for stage in ('tap', 'launch'):
                with self.subTest(action=action, stage=stage):
                    if stage == 'tap':
                        brain, _, pressed = self.pressed_tap()
                    else:
                        brain, _, pressed, _ = self.held_launch()
                    self.restart(brain, 1., action)
                    mark = len(brain.events)
                    brain.observe_motion(epoch=1, pressed_at=pressed, ended_at=1.02,
                                         released_at=1.03, release_confirmed=True)
                    brain.on_brake_completed(1.04)
                    for t in (1.05, 1.25):
                        self.step(brain, t, character_heading=0., arrow_heading=0.)
                    self.assertEqual(brain.phase, CRUISE)
                    # 新巡航不应继承旧交接的 2.5 秒截止时间。
                    for t in (1.3, 3.4):
                        cmd = self.step(brain, t, holding=True, speed=9., hold_seconds=t - 1.25)
                        self.assertTrue(cmd.hold)
                        self.assertFalse(cmd.brake)
                    cmd = self.step(brain, 3.5, holding=True, speed=9., position_sigma=26.)
                    self.assertFalse(cmd.hold)
                    retired = {'settled_tap_started', 'settled_turn_end', 'settled_launch_end'}
                    self.assertFalse(any(event.get('event') in retired for event in brain.events[mark:]))
            with self.subTest(action=action, stage='damping'):
                brain, original = self.cruise_pair()
                state = self.cruise_state()
                damped = brain.tick(1., state, self.fixes())
                plain = original.tick(1., state, self.fixes())
                self.assertLess(abs(damped.yaw_pixels), abs(plain.yaw_pixels))
                for item in (brain, original):
                    self.restart(item, 1.05, action)
                    item._set(CRUISE, 1.1)
                state = self.cruise_state(1.2)
                self.assertEqual(brain.tick(1.2, state, []), original.tick(1.2, state, []))

    def test_returning_to_line_retracts_steering_without_w_change_or_reversal(self):
        for side in (-1., 1.):
            for distance in (.8, 4.):
                with self.subTest(side=side, distance=distance):
                    brain, original = self.cruise_pair()
                    y, lateral = side * distance, -side * 3.
                    state = self.cruise_state(y=y, lateral=lateral)
                    fixes = self.fixes(y=y, lateral=lateral)
                    damped = brain.tick(1., state, fixes)
                    plain = original.tick(1., state, fixes)
                    self.assertGreater(abs(plain.yaw_pixels), 0)
                    self.assertLess(abs(damped.yaw_pixels), abs(plain.yaw_pixels))
                    self.assertGreaterEqual(damped.yaw_pixels * plain.yaw_pixels, 0)
                    self.assertEqual((damped.hold, damped.brake, damped.request),
                                     (plain.hold, plain.brake, plain.request))
                    self.assertTrue(damped.hold)
                    self.assertEqual(brain.cursor, original.cursor)
                    self.assertEqual(brain.passed, [])

    def test_outward_motion_does_not_weaken_course_correction(self):
        for side in (-1., 1.):
            with self.subTest(side=side):
                brain, original = self.cruise_pair()
                state = self.cruise_state(y=side * 4., lateral=side * 3.)
                fixes = self.fixes(y=side * 4., lateral=side * 3.)
                cmd = brain.tick(1., state, fixes)
                self.assertEqual(cmd, original.tick(1., state, fixes))
                self.assertGreater(abs(cmd.yaw_pixels), 0)
                self.assertTrue(cmd.hold)
                self.assertFalse(cmd.brake)

    def test_already_switched_arc_restores_original_steering(self):
        brain, original = self.cruise_pair()
        state = self.cruise_state()
        damped = brain.tick(1., state, self.fixes())
        plain = original.tick(1., state, self.fixes())
        self.assertLess(abs(damped.yaw_pixels), abs(plain.yaw_pixels))
        # 与既有夹具一样设置阶段标志，避免复制转角计划的内部结构。
        for item in (brain, original):
            item._switched = True
        state = self.cruise_state(1.2)
        cmd = brain.tick(1.2, state, [])
        self.assertEqual(cmd, original.tick(1.2, state, []))
        self.assertLess(cmd.yaw_pixels, 0)
        self.assertTrue(cmd.hold)
        self.assertFalse(cmd.brake)

    def test_line_band_latches_until_outer_hysteresis_boundary(self):
        brain, original = self.cruise_pair()
        for t, y in ((1., .4), (1.4, 1.2), (1.6, 1.2), (2., 1.7)):
            with self.subTest(t=t, cross_track=y):
                state = self.cruise_state(t, y=y, lateral=0., position_sigma=1.)
                fixes = (self.fixes(t, y=y, lateral=0.) if t == 1. else
                         [dict(source='sift', captured_at=t, position=state.position, sigma=.3)])
                cmd = brain.tick(t, state, fixes)
                plain = original.tick(t, state, fixes)
                self.assertTrue(cmd.hold)
                self.assertFalse(cmd.brake)
                self.assertGreater(abs(plain.yaw_pixels), 0)
                if y < 1.5:
                    self.assertEqual(cmd.yaw_pixels, 0)
                else:
                    self.assertEqual(cmd, plain)

    def test_duplicate_positions_cannot_manufacture_damping_evidence(self):
        brain, original = self.cruise_pair()
        rows = self.fixes()
        duplicated = [rows[0], rows[-1], dict(rows[-1]), dict(rows[-1])]
        for t in (1., 1.1):
            state = self.cruise_state(t)
            self.assertEqual(brain.tick(t, state, duplicated), original.tick(t, state, duplicated))
        # 第三个独立采样到来后才允许提前撤角。
        state = self.cruise_state(1.2, y=3.4)
        fresh = [dict(source='sift', captured_at=1.2, position=state.position, sigma=.3)]
        damped = brain.tick(1.2, state, fresh)
        plain = original.tick(1.2, state, fresh)
        self.assertLess(abs(damped.yaw_pixels), abs(plain.yaw_pixels))

    def test_stale_positions_do_not_damp_until_fresh_evidence_arrives(self):
        brain, original = self.cruise_pair()
        state = self.cruise_state(2.)
        rows = self.fixes(1.5)
        self.assertEqual(brain.tick(2., state, rows), original.tick(2., state, rows))
        state = self.cruise_state(2.2, y=1.9)
        fresh = [dict(source='sift', captured_at=2.2, position=state.position, sigma=.3)]
        damped = brain.tick(2.2, state, fresh)
        plain = original.tick(2.2, state, fresh)
        self.assertLess(abs(damped.yaw_pixels), abs(plain.yaw_pixels))

    def test_high_sigma_positions_do_not_damp(self):
        for sigma in (3.01, 12.):
            with self.subTest(sigma=sigma):
                brain, original = self.cruise_pair()
                state = self.cruise_state()
                fixes = self.fixes(sigma=sigma)
                cmd = brain.tick(1., state, fixes)
                self.assertEqual(cmd, original.tick(1., state, fixes))
                self.assertTrue(cmd.hold)
                self.assertGreater(abs(cmd.yaw_pixels), 0)

    def test_position_arrow_direction_or_magnitude_disagreement_does_not_damp(self):
        for lateral, arrow in ((-3., 20.), (-6., 0.)):
            with self.subTest(lateral=lateral, arrow=arrow):
                brain, original = self.cruise_pair()
                state = self.cruise_state(lateral=lateral, arrow_heading=arrow)
                fixes = self.fixes(lateral=lateral)
                cmd = brain.tick(1., state, fixes)
                self.assertEqual(cmd, original.tick(1., state, fixes))
                self.assertTrue(cmd.hold)
                self.assertGreater(abs(cmd.yaw_pixels), 0)
    def test_budget_during_unconfirmed_dispatch_does_not_continue_holding(self):
        brain, requested = self.requested_tap(pivot_max_s=.25)
        cmd = self.step(brain, .46)
        self.assertFalse(cmd.hold)
        self.assertTrue(cmd.brake)
        self.assertEqual(self.events(brain, 'settled_turn_end')[-1]['reason'], 'settled_hold_unconfirmed')

    def test_budget_after_release_waits_for_stop_and_post_brake_pause(self):
        brain, _, pressed = self.pressed_tap(pivot_max_s=.65)
        release_requested = pressed+.36
        self.assertTrue(self.step(brain, release_requested, holding=True, speed=9., hold_seconds=.36).brake)
        brain.observe_motion(epoch=1, pressed_at=pressed, ended_at=.82, released_at=.83, release_confirmed=True)
        brain.on_brake_completed(.9)
        self.assertFalse(self.step(brain, .91, speed=2.).hold)
        self.assertFalse(self.step(brain, 1.0).hold)
        self.assertTrue(self.step(brain, 1.1).hold)
        self.assertEqual(self.events(brain, 'settled_launch_start')[-1]['reason'], 'tap_budget_exhausted')

    def test_normal_stop_clears_pending_launch_without_claiming_capture(self):
        brain, _, _, launched = self.held_launch()
        brain._begin_stop(launched+.1, after='arrive', reason='final')
        endings=self.events(brain, 'settled_launch_end')
        self.assertEqual(len(endings),1)
        self.assertEqual(endings[0]['reason'],'normal_stop:final')
        self.assertFalse(endings[0]['reached'])
        self.assertIsNone(brain._launch)

    def test_slow_return_outside_line_band_retains_original_control(self):
        brain, original=self.cruise_pair()
        state=self.cruise_state(y=6., lateral=-.5)
        fixes=self.fixes(y=6., lateral=-.5)
        self.assertEqual(brain.tick(1.,state,fixes),original.tick(1.,state,fixes))


if __name__ == '__main__':
    unittest.main()
