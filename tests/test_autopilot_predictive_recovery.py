"""合成导航状态验证恢复合同；无输入、无截图、无用户数据。"""
import unittest
from dataclasses import replace

from src.autopilot.brain import ALIGN, ANCHOR, CRUISE, STOPPED, STOPPING, Brain, Waypoint
from src.autopilot.estimator import EstimatorConfig, NavEstimator
from src.autopilot.guidance import GuidanceConfig
from src.autopilot.predictive_recovery import PredictiveRecoveryBrain, PredictiveRecoveryConfig


class RecoveryTests(unittest.TestCase):
    def prepared(self, **options):
        cfg = PredictiveRecoveryConfig(units=1., cruise_speed=9., response_path_enabled=True, **options)
        route = [Waypoint(-200., 0., 12.), Waypoint(0., 0., 12.), Waypoint(200., 0., 12.),
                 Waypoint(300., 100., 12., final=True)]
        brain = PredictiveRecoveryBrain(route, cfg, GuidanceConfig(units=1.), start_cursor=2,
                              departure=(0., 0.))
        brain._set(CRUISE, 0.)
        brain._managed_cursor = 2
        est = NavEstimator(EstimatorConfig(units=1.), (30., 7.5), .3, 0., camera_yaw=0.)
        state = replace(est.state(), t=1., position=(30., 7.5), speed=9., velocity=(0., 9.),
                        holding=True, hold_seconds=2., last_fix_at=1., character_heading=90.,
                        arrow_heading=90., arrow_captured_at=1., arrow_sigma=1.)
        return brain, state

    def fixes(self, *rows):
        return [dict(source='sift', position=(30., y), captured_at=stamp, sigma=.3)
                for stamp, y in rows]

    def test_one_fix_duplicate_old_or_small_deviation_does_not_stop(self):
        brain, st = self.prepared()
        for fixes in (self.fixes((1., 8.)), self.fixes((1., 8.), (1., 9.)),
                      self.fixes((-1., 7.), (-.8, 8.)), self.fixes((.75, 1.), (1., 2.))):
            self.assertIsNone(brain._deviating(1., st, fixes))

    def test_growing_measured_deviation_predicts_before_recovery(self):
        brain, st = self.prepared()
        fixes = self.fixes((.75, 6.2), (1., 7.5))
        evidence = brain._deviating(1., st, fixes)
        self.assertIsNotNone(evidence)
        self.assertGreater(evidence['prediction']['nominal_peak_m'], evidence['measured_m'])
        cmd = brain.tick(1., st, fixes)
        self.assertFalse(cmd.hold)
        self.assertTrue(cmd.brake)
        self.assertEqual(brain.phase, STOPPING)
        self.assertEqual(brain._after_stop, ALIGN)
        self.assertEqual(brain.cursor, 2)
        self.assertEqual(brain.passed, [])
        self.assertFalse(any(e.get('event') == 'stall' for e in brain.events))

    def test_recovering_deviation_does_not_stop(self):
        brain, st = self.prepared()
        st = replace(st, arrow_heading=270., character_heading=270.)
        self.assertIsNone(brain._deviating(1., st, self.fixes((.75, 8.), (1., 7.5))))

    def test_forecast_alone_is_not_a_stop(self):
        brain, st = self.prepared()
        self.assertGreater(brain._prediction(1., st)['no_response_peak_m'], 10.)
        self.assertIsNone(brain._deviating(1., st, self.fixes((.75, 2.), (1., 3.))))

    def test_recovery_stops_aligns_then_launches_without_pivot_taps(self):
        brain, st = self.prepared()
        brain._recover(1., 'synthetic_deviation')
        stopped = replace(st, t=1.2, speed=0., velocity=(0., 0.), holding=False, hold_seconds=0.,
                          arrow_captured_at=1.2, last_fix_at=1.2)
        brain.tick(1.2, stopped, self.fixes((1.1, 7.5), (1.2, 7.5)))
        brain.tick(1.3, replace(stopped, t=1.3, arrow_captured_at=1.3), self.fixes((1.1, 7.5), (1.3, 7.5)))
        self.assertEqual(brain.phase, ALIGN)
        cmd = brain.tick(1.4, replace(stopped, t=1.4, arrow_captured_at=1.4), self.fixes((1.1, 7.5), (1.4, 7.5)))
        self.assertFalse(cmd.hold)
        self.assertNotEqual(cmd.yaw_pixels, 0)
        aim = brain._recovery['aim']
        self.assertGreater(aim[0], 30.)
        self.assertEqual(aim[1], 0.)
        import math
        heading = math.degrees(math.atan2(aim[1]-7.5, aim[0]-30.)) % 360
        for t in (1.5, 1.7):
            cmd = brain.tick(t, replace(stopped, t=t, camera_yaw=heading, arrow_captured_at=t),
                             self.fixes((1.1, 7.5), (t, 7.5)))
        self.assertEqual(brain.phase, CRUISE)
        cmd = brain.tick(1.8, replace(stopped, t=1.8, camera_yaw=heading, arrow_captured_at=1.8),
                         self.fixes((1.5, 7.5), (1.8, 7.5)))
        self.assertTrue(cmd.hold)
        self.assertFalse(cmd.brake)
        self.assertFalse(any(e.get('event') == 'pivot_start' for e in brain.events))
        self.assertFalse(any(cmd.request == 'anchor' for cmd in (cmd,)))

    def test_second_recovery_uses_existing_failure_policy(self):
        brain, st = self.prepared()
        brain._recover(1., 'first')
        brain._recover(2., 'second')
        self.assertIsNone(brain._recovery)
        self.assertEqual(brain._after_stop, ANCHOR)
        self.assertEqual(brain._stalls[2], 1)
        self.assertEqual(sum(e.get('event') == 'path_recovery_stop' for e in brain.events), 1)

    def test_recovery_does_not_launch_while_still_moving(self):
        brain, st = self.prepared()
        brain._recover(1., 'first')
        brain._set(STOPPED, 3.6)
        cmd = brain.tick(3.7, replace(st, t=3.7, holding=False, speed=2., arrow_captured_at=3.7),
                         self.fixes((3.5, 7.), (3.7, 7.)))
        self.assertFalse(cmd.hold)
        self.assertIsNone(brain._recovery)
        self.assertEqual(brain._after_stop, ANCHOR)

    def test_stale_observation_and_external_release_fail_closed(self):
        for kind in ('stale', 'release'):
            brain, st = self.prepared()
            brain._path = dict(started=0., held_at=0.)
            if kind == 'stale':
                st = replace(st, arrow_captured_at=0.)
            else:
                st = replace(st, holding=False, hold_seconds=0.)
            cmd = brain.tick(1., st, self.fixes((.8, 1.), (1., 1.)))
            self.assertFalse(cmd.hold)
            self.assertEqual(brain._after_stop, ANCHOR)

    def release(self, brain, st, released, epoch, *, confirmed=True):
        brain.observe_motion(epoch=epoch, pressed_at=released-.5)
        held = replace(st, t=released-.05, camera_yaw=0., arrow_heading=50.,
                       arrow_captured_at=released-.05, arrow_sigma=1.)
        brain._record_arrow(released-.05, held)
        brain.observe_motion(epoch=epoch, pressed_at=released-.5, ended_at=released,
                             released_at=released if confirmed else None, release_confirmed=confirmed)
        return held

    def test_two_release_episodes_are_needed_and_expire(self):
        brain, st = self.prepared()
        for epoch, released in enumerate((1., 2.), 1):
            held = self.release(brain, st, released, epoch)
            observed = replace(held, t=released+.2, holding=False, arrow_heading=70.,
                               arrow_captured_at=released+.2)
            brain._observe_response(released+.2, observed)
            brain._observe_response(released+.3, observed)
        self.assertTrue(brain._response_policy)
        self.assertEqual(len(brain._response_history), 2)
        brain._observe_response(200., replace(st, t=200., arrow_captured_at=200.))
        self.assertFalse(brain._response_policy)
        self.assertEqual(brain._response_history, [])

    def test_camera_change_and_old_frame_cannot_prove_rebound(self):
        brain, st = self.prepared()
        self.release(brain, st, 1., 1)
        brain._observe_response(1.2, replace(st, holding=False, camera_yaw=10., arrow_heading=80., arrow_captured_at=1.2))
        self.assertEqual(brain._response_history, [])
        self.release(brain, st, 2., 2)
        brain._observe_response(2.2, replace(st, holding=False, arrow_heading=80., arrow_captured_at=2.))
        self.assertEqual(brain._response_history, [])

    def test_unconfirmed_release_old_epoch_and_reset_do_not_prove_rebound(self):
        brain, st = self.prepared()
        self.release(brain, st, 1., 1, confirmed=False)
        brain._observe_response(1.2, replace(st, holding=False, camera_yaw=0., arrow_heading=80., arrow_captured_at=1.2))
        self.assertEqual(brain._response_history, [])
        brain.resume(1.3, 'guard')
        brain.observe_motion(epoch=1, pressed_at=.5, ended_at=1., released_at=1., release_confirmed=True)
        self.assertIsNone(brain._release_window)
        self.release(brain, st, 2., 2)
        brain.observe_motion(epoch=1, pressed_at=.5, ended_at=1., released_at=1., release_confirmed=True)
        self.assertEqual(brain._release_window['epoch'], 2)

    def test_old_cursor_release_cannot_create_current_evidence(self):
        brain, st = self.prepared()
        brain.observe_motion(epoch=1, pressed_at=.5)
        brain._record_arrow(.9, replace(st, t=.9, arrow_captured_at=.9))
        brain._advance(1.)
        brain.observe_motion(epoch=1, pressed_at=.5, ended_at=1., released_at=1., release_confirmed=True)
        self.assertIsNone(brain._release_window)

    def test_old_fix_epoch_cannot_trigger_deviation(self):
        brain, st = self.prepared(monitor_all_legs=True)
        brain._fix_epoch_at = 1.
        self.assertIsNone(brain._deviating(1.1, replace(st, t=1.1, arrow_captured_at=1.1),
                                         self.fixes((.8, 6.5), (1., 8.))))

    def test_resume_anchor_interrupt_clear_old_response(self):
        for action in ('resume', 'anchor', 'interrupt'):
            brain, st = self.prepared()
            brain._response_history = [dict(at=0.), dict(at=.5)]
            brain._response_policy = True
            if action == 'resume':
                brain.resume(1., 'guard')
            elif action == 'anchor':
                brain.on_anchor(1., (30., 7.), .3, confirm=False)
            else:
                brain.interrupt(1., 'guard')
            self.assertFalse(brain._response_policy)
            self.assertEqual(brain._response_history, [])
            self.assertIsNone(brain._managed_cursor)

    def test_corner_transition_is_not_a_straight_deviation(self):
        brain, st = self.prepared(monitor_all_legs=True)
        fixes = self.fixes((.75, 6.2), (1., 7.5))
        for row in fixes:
            row['position'] = (10., row['position'][1])
        self.assertIsNone(brain._deviating(1., replace(st, position=(10., 7.5)), fixes))
        brain._switched = True
        self.assertIsNone(brain._deviating(1., st, self.fixes((.75, 6.2), (1., 7.5))))

    def test_late_velocity_rebound_waits_without_launching(self):
        brain, st = self.prepared()
        brain._recover(1., 'first')
        brain._set(ALIGN, 1.3)
        cmd = brain.tick(1.4, replace(st, t=1.4, holding=False, speed=2., arrow_captured_at=1.4),
                         self.fixes((1.1, 7.5), (1.4, 7.5)))
        self.assertFalse(cmd.hold)
        self.assertEqual(cmd.yaw_pixels, 0)
        self.assertIsNotNone(brain._recovery)
        self.assertEqual(brain.phase, ALIGN)

    def test_normal_stop_retires_recovery_without_false_failure(self):
        brain, st = self.prepared(monitor_all_legs=True)
        brain._recover(1., 'first')
        brain._recovery['stage'] = 'join'
        brain._begin_stop(3., after='arrive', reason='closest_approach')
        self.assertIsNone(brain._recovery)
        self.assertTrue(brain._recovery_retired)
        self.assertEqual(brain._stalls, {})
        self.assertIsNone(brain._deviating(3., replace(st, t=3., arrow_captured_at=3.),
                                         self.fixes((2.75, 6.5), (3., 8.))))

    def test_recovery_failure_cannot_add_stalls_each_tick(self):
        brain, st = self.prepared(monitor_all_legs=True)
        brain._recover(1., 'first')
        brain._recover(2., 'second')
        brain.on_anchor(3., (30., 8.), .3, confirm=False)
        self.assertTrue(brain._recovery_retired)
        self.assertIsNone(brain._deviating(3., replace(st, t=3., arrow_captured_at=3.),
                                         self.fixes((2.75, 6.5), (3., 8.))))
        self.assertEqual(brain._stalls[2], 1)
        brain._advance(4.)
        self.assertFalse(brain._recovery_retired)

    def test_disabled_strategy_is_command_and_event_identical(self):
        brain, st = self.prepared()
        brain.cfg.response_path_enabled = False
        brain._managed_cursor = None
        old = Brain(brain.route, brain.cfg, brain.g, start_cursor=2, departure=(0., 0.))
        old._set(CRUISE, 0.)
        for t in (1., 1.1, 1.2, 1.4):
            state = replace(st, t=t, position=(30.+t, 2.), arrow_captured_at=t, last_fix_at=t)
            self.assertEqual(brain.tick(t, state, []), old.tick(t, state, []))
        self.assertEqual(brain.events, old.events)


if __name__ == '__main__':
    unittest.main()
