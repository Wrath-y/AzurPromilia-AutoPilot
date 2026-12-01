"""短按回摆恢复：仅离线状态与物理假设，不发送游戏输入。"""
import math
import unittest
from dataclasses import replace

from src.autopilot.brain import CRUISE, PIVOT, STOPPING, Waypoint
from src.autopilot.pivot_recovery_candidate import PivotRecoveryBrain as Brain
from src.autopilot.pivot_recovery_candidate import PivotRecoveryConfig as BrainConfig
from src.autopilot.estimator import EstimatorConfig, NavEstimator
from src.autopilot.geometry import angle_diff
from src.autopilot.guidance import GuidanceConfig
from src.autopilot.pivot import PivotResponse, fresh_arrow


class PivotRecoveryTests(unittest.TestCase):
    def prepared(self, **options):
        options.setdefault('pivot_recovery_enabled', True)
        cfg = BrainConfig(units=1., cruise_speed=10., **options)
        brain = Brain([Waypoint(300., 0., 12.), Waypoint(0., 0., 12.),
                       Waypoint(500., 0., 12., final=True)],
                      cfg, GuidanceConfig(units=1.), start_cursor=2, departure=(0., 0.))
        brain.passed.append(dict(cursor=1, kind='minimap_navigation_arrival'))
        est = NavEstimator(EstimatorConfig(units=1.), (0., 0.), 1., 0., camera_yaw=0.)
        base = replace(est.state(0.), character_heading=100., turn_rate=90.,
                       arrow_heading=100., arrow_sigma=2., arrow_captured_at=0.)
        brain.tick(0., base, [])
        brain.tick(.2, replace(base, t=.2, arrow_captured_at=.2), [])
        self.assertEqual(brain.phase, PIVOT)
        return brain, base

    def tick(self, brain, base, t, heading, *, holding=False, **changes):
        state = replace(base, t=t, holding=holding, speed=3. if holding else 0.,
                        hold_seconds=max(0., t - 1.3) if holding else 0.,
                        arrow_heading=heading, arrow_captured_at=t, last_fix_at=t)
        return brain.tick(t, replace(state, **changes), [])

    def recover(self, **options):
        brain, base = self.prepared(**options)
        self.assertTrue(self.tick(brain, base, .3, 80.).hold)
        self.assertTrue(self.tick(brain, base, .61, 55., holding=True).brake)
        self.assertTrue(self.tick(brain, base, .8, 80.).hold)
        self.assertTrue(self.tick(brain, base, 1.11, 55., holding=True).brake)
        self.assertTrue(self.tick(brain, base, 1.3, 80.).hold)
        return brain, base

    def test_two_rebounds_start_one_continuous_hold_without_yaw_or_brake(self):
        brain, base = self.recover()
        self.assertIsNotNone(brain._pivot['response'].started)
        for t, heading in ((1.4, 80.), (1.6, 50.), (1.8, 25.), (1.9, 16.),
                           (2., 10.), (2.1, 8.), (2.2, 6.)):
            cmd = self.tick(brain, base, t, heading, holding=True)
            self.assertTrue(cmd.hold)
            self.assertFalse(cmd.brake)
            self.assertEqual(cmd.yaw_pixels, 0)
        self.assertEqual(brain.phase, CRUISE)
        end = next(e for e in brain.events if e['event'] == 'pivot_end')
        self.assertEqual(end['reason'], 'arrow_aligned')
        self.assertTrue(end['follow_confirmed'])

    def test_disabled_recovery_keeps_original_tap(self):
        brain, base = self.recover(pivot_recovery_enabled=False)
        self.assertIsNone(brain._pivot['response'].started)
        self.assertTrue(self.tick(brain, base, 1.61, 50., holding=True).brake)

    def test_small_initial_gap_keeps_original_tap(self):
        brain, base = self.prepared()
        response = PivotResponse(brain.cfg, 45.)
        for start, before, released in ((.3, 45., 20.), (.8, 40., 15.)):
            response.next_tap(start, replace(base, arrow_heading=before, arrow_captured_at=start))
            response.release(start + .31, replace(base, arrow_heading=released, arrow_captured_at=start + .31))
        self.assertFalse(response.next_tap(1.3, replace(base, arrow_heading=35., arrow_captured_at=1.3)))

    def test_bad_or_repeated_measurement_cannot_trigger_recovery(self):
        for option in ({'arrow_captured_at': .3}, {'arrow_captured_at': 9.},
                       {'arrow_sigma': math.inf}, {'arrow_sigma': 15.}, {'arrow_heading': math.nan}):
            brain, base = self.prepared()
            response = brain._pivot['response']
            for start in (.3, .8, 1.3):
                state = replace(base, arrow_heading=90., arrow_captured_at=start)
                self.assertFalse(response.next_tap(start, replace(state, **option)))
                response.release(start + .31, replace(base, arrow_heading=60., arrow_captured_at=start + .31))
            self.assertEqual(response.rebounds, 0)

    def test_missing_arrow_and_model_alignment_do_not_report_success(self):
        brain, base = self.recover()
        cmd = self.tick(brain, base, 1.8, None, holding=True, character_heading=0.)
        self.assertFalse(cmd.hold)
        self.assertTrue(cmd.brake)
        self.assertEqual(brain.phase, STOPPING)
        end = next(e for e in brain.events if e['event'] == 'pivot_end')
        self.assertFalse(end['reached'])
        self.assertEqual(end['reason'], 'hold_arrow_stale')

    def test_reused_arrow_cannot_fill_settle_window(self):
        brain, base = self.recover()
        for t in (1.9, 2., 2.1, 2.2):
            self.tick(brain, base, t, 0., holding=True, arrow_captured_at=1.9)
            self.assertEqual(brain.phase, PIVOT)
        self.assertFalse(any(e['event'] == 'pivot_end' for e in brain.events))

    def test_time_distance_and_unexpected_release_abort_hold(self):
        for t, changes, reason in ((3.11, {}, 'hold_timeout'),
                                   (1.5, {'position': (13., 0.)}, 'hold_distance_limit'),
                                   (1.5, {'holding': False}, 'hold_interrupted')):
            brain, base = self.recover()
            self.tick(brain, base, 1.4, 75., holding=True)
            holding = changes.pop('holding', True)
            cmd = self.tick(brain, base, t, 70., holding=holding, **changes)
            self.assertFalse(cmd.hold)
            self.assertEqual(brain.phase, STOPPING)
            end = next(e for e in brain.events if e['event'] == 'pivot_end')
            self.assertEqual(end['reason'], reason)
            self.assertFalse(end['reached'])

    def test_fresh_arrow_wraps_without_treating_north_as_large_change(self):
        brain, base = self.recover()
        for t, h in ((1.6, 50.), (1.8, 5.), (1.9, 359.), (2., 1.), (2.1, 0.)):
            self.tick(brain, base, t, h, holding=True)
        self.assertEqual(brain.phase, CRUISE)
        self.assertIsNone(fresh_arrow(2., replace(base, arrow_captured_at=2.1), brain.cfg))

    def test_runner_resume_aborts_window_instead_of_restarting_budget(self):
        brain, base = self.recover()
        brain.resume(1.5, 'keys_released_externally')
        self.assertEqual(brain.phase, STOPPING)
        self.assertIsNone(brain._pivot)
        self.assertEqual(brain._stalls[brain.cursor], 1)
        end = next(e for e in brain.events if e['event'] == 'pivot_end')
        self.assertEqual(end['reason'], 'hold_interrupted')
        self.assertFalse(end['reached'])
        self.assertFalse(self.tick(brain, base, 1.6, 80.).hold)

    def simulate_pivot(self, recovery):
        brain, base = self.prepared(pivot_recovery_enabled=recovery)
        t, heading, held_at, speed, x, y = .2, 100., None, 0., 0., 0.
        brakes = 0
        while t < 8.:
            t += 1. / 12.
            if held_at is not None:
                for step in range(10):
                    dt = 1. / 120.
                    now = t - 1. / 12. + (step + 1) * dt
                    if now - held_at >= .1:
                        heading = (heading + angle_diff(0., heading) * (1 - math.exp(-dt / .4))) % 360
                    speed = min(9.07, speed + 9.07 / .9 * dt)
                    x += speed * math.cos(math.radians(heading)) * dt
                    y += speed * math.sin(math.radians(heading)) * dt
            st = replace(base, t=t, character_heading=heading, arrow_heading=heading,
                         arrow_captured_at=t, holding=held_at is not None,
                         hold_seconds=0. if held_at is None else t - held_at,
                         position=(x, y), speed=speed, last_fix_at=t)
            cmd = brain.tick(t, st, [])
            if cmd.brake:
                brakes += 1
                heading = (heading + .15 * angle_diff(180., heading)) % 360
                held_at, speed = None, 0.
            elif cmd.hold and held_at is None:
                held_at = t
            elif not cmd.hold:
                held_at = None
            if brain.phase != PIVOT:
                return brain, dict(seconds=t-.2, gap=abs(angle_diff(0., heading)), lateral=abs(y), brakes=brakes)
        self.fail('转身没有退出')

    def test_lag_and_rebound_stop_trapping_turn_in_repeated_taps(self):
        _, old = self.simulate_pivot(False)
        brain, new = self.simulate_pivot(True)
        self.assertEqual(brain.phase, CRUISE)
        self.assertLess(new['seconds'], old['seconds'])
        self.assertLess(new['lateral'], old['lateral'])
        self.assertLess(new['brakes'], old['brakes'])
        self.assertLessEqual(new['gap'], brain.cfg.pivot_exit_gap_deg)
        self.assertGreater(old['gap'], brain.cfg.pivot_exit_gap_deg)

    def test_recorded_212_second_waypoint_rebounds_trigger_recovery(self):
        brain, base = self.prepared()
        response = PivotResponse(brain.cfg, 87.)
        # 94b01b80 / route_212_1 / cursor 2，时间相对 pivot_start；仅验证触发，不推演新轨迹。
        rows = ((.64, 300.6, False), (.97, 272.1, True), (1.13, 280.3, False),
                (1.48, 266.8, True), (1.71, 287.3, False), (2.05, 261.4, True),
                (2.31, 280.5, False))
        triggered = []
        for t, heading, released in rows:
            state = replace(base, camera_yaw=215.8, arrow_heading=heading, arrow_captured_at=t-.04)
            if released:
                response.release(t, state)
            elif response.next_tap(t, state):
                triggered.append(t)
        self.assertEqual(triggered, [2.31])

    def test_good_turn_progress_and_target_crossing_are_not_rebounds(self):
        brain, base = self.prepared()
        for headings in ((100., 75., 73., 48., 45.), (100., -3., 15., -4., 12.)):
            response = PivotResponse(brain.cfg, 100.)
            for i, heading in enumerate(headings):
                t = .3 + i * .2
                state = replace(base, arrow_heading=heading, arrow_captured_at=t)
                if i % 2:
                    response.release(t, state)
                else:
                    self.assertFalse(response.next_tap(t, state))

    def test_near_target_does_not_start_long_hold(self):
        brain, base = self.prepared()
        brain.route[2] = replace(brain.route[2], x=20.)
        for t, h, holding in ((.3, 80., False), (.61, 55., True), (.8, 80., False),
                               (1.11, 55., True), (1.3, 80., False)):
            self.tick(brain, base, t, h, holding=holding)
        self.assertIsNone(brain._pivot['response'].started)
        self.assertTrue(self.tick(brain, base, 1.61, 50., holding=True).brake)

    def test_converging_rebounds_do_not_activate_recovery(self):
        brain, base = self.prepared()
        for t, heading, holding in ((.3, 100., False), (.61, 70., True),
                                    (.8, 90., False), (1.11, 60., True), (1.3, 80., False)):
            self.tick(brain, base, t, heading, holding=holding)
        self.assertIsNone(brain._pivot['response'].started)
        self.assertTrue(self.tick(brain, base, 1.61, 55., holding=True).brake)

    def test_only_confirmed_hairpin_departure_is_eligible(self):
        brain, base = self.prepared()
        self.assertTrue(brain._pivot_recovery_allowed(base))
        for first in (Waypoint(-300., 0., 12.), Waypoint(0., 300., 12.), Waypoint(0., 0., 12.)):
            brain.route[0] = first
            self.assertFalse(brain._pivot_recovery_allowed(base))
        brain.route[0] = Waypoint(300., 0., 12.)
        self.assertFalse(brain._pivot_recovery_allowed(replace(base, position=(20., 0.))))
        brain.passed[-1]['kind'] = 'skipped'
        self.assertFalse(brain._pivot_recovery_allowed(base))
        brain.passed.clear()
        self.assertFalse(brain._pivot_recovery_allowed(base))
        brain.cursor = 1
        self.assertFalse(brain._pivot_recovery_allowed(base))

    def test_recovery_requires_time_for_whole_window(self):
        brain, base = self.prepared()
        brain._pivot['started'] = -4.
        for t, heading, holding in ((.3, 80., False), (.61, 55., True),
                                    (.8, 80., False), (1.11, 55., True), (1.3, 80., False)):
            self.tick(brain, base, t, heading, holding=holding)
        self.assertIsNone(brain._pivot['response'].started)

    def test_position_loss_during_short_hold_brakes_and_invalidates_evidence(self):
        brain, base = self.recover()
        cmd = self.tick(brain, base, 1.5, 60., holding=True, position_sigma=30.)
        self.assertTrue(cmd.brake)
        self.assertFalse(cmd.hold)
        self.assertEqual(brain.phase, STOPPING)
        self.assertIsNone(brain._pivot)
        end = next(e for e in brain.events if e['event'] == 'pivot_end')
        self.assertEqual(end['reason'], 'lost')
        self.assertFalse(end['reached'])

    def test_safety_interrupt_brakes_short_recovery_without_reusing_window(self):
        brain, base = self.recover()
        brain.interrupt(1.5, 'envelope_uncertainty')
        cmd = self.tick(brain, base, 1.5, 60., holding=True)
        self.assertTrue(cmd.brake)
        self.assertFalse(cmd.hold)
        self.assertIsNone(brain._pivot)
        self.assertEqual(brain._stalls[brain.cursor], 1)

    def test_stable_but_unaligned_arrow_is_not_follow_confirmation(self):
        brain, base = self.recover()
        for t in (1.6, 1.7, 1.8, 1.9, 2., 2.1, 2.2):
            self.tick(brain, base, t, 35., holding=True, character_heading=0.)
            self.assertEqual(brain.phase, PIVOT)
        self.assertFalse(any(e['event'] == 'pivot_end' for e in brain.events))

    def test_candidate_requires_explicit_opt_in(self):
        self.assertFalse(BrainConfig().pivot_recovery_enabled)

    def test_runtime_still_uses_production_brain(self):
        from src.autopilot.brain import Brain as ProductionBrain
        from src.autopilot.runner import Brain as RuntimeBrain

        self.assertIs(RuntimeBrain, ProductionBrain)
        self.assertIsNot(RuntimeBrain, Brain)


if __name__ == '__main__':
    unittest.main()
