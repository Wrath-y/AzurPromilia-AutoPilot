"""反馈纯核的事件/几何契约；不以伪造物理证明转弯可行。"""
from dataclasses import replace
import math
import unittest

from src.map.geometry import Point
from src.map.camera_feedback_control import (
    APPROACH, RECOVER, ROTATE_ACQUIRE, TRACK, Config, ControlState,
    Observation, Reference, step, wrap,
)


class FeedbackControlTests(unittest.TestCase):
    def setUp(self):
        self.ref = Reference(0, Point(0., 0.), Point(100., 0.))
        self.o = Observation(10., 10., Point(20., 0.), 0., 0., 8., 0.)

    def test_cruise_is_continuous_not_duty_cycle(self):
        s = ControlState()
        for t in (10., 10.1, 10.2, 10.3):
            s, i = step(s, replace(self.o, now=t, captured_at=t-.05,
                                  position=Point(20.+8.*(t-10.), 0.), w_held=True), self.ref)
            self.assertTrue(i.hold_w)
            self.assertIsNone(i.max_hold_seconds)
            self.assertEqual(i.phase, TRACK)
            self.assertFalse(i.brake_s)

    def test_release_old_fit_cannot_authorize_another_acceleration(self):
        o = replace(self.o, role_heading_deg=90., vx=0.)
        state, first = step(ControlState(), o, self.ref, Config(allow_s_brake=True))
        self.assertTrue(first.brake_at_deadline)
        end = state.hold_deadline
        state, old = step(state, replace(o, now=end+.02, captured_at=end-.03), self.ref)
        self.assertFalse(old.hold_w)
        self.assertIsNotNone(state.rearm_after)
        state, new = step(state, replace(o, now=end+.2, captured_at=end+.1), self.ref)
        self.assertTrue(new.hold_w)

    def test_track_rejoin_speed_limit_does_not_start_corner_budget(self):
        ref = replace(self.ref, end=Point(200., 0.))
        s = ControlState()
        for index in range(8):
            t = 10.+index
            o = replace(self.o, now=t, captured_at=t, position=Point(index*10.,12.-index),
                        vx=4., vy=-.5, role_heading_deg=330.)
            s, intent = step(s, o, ref)
            self.assertEqual(intent.phase, TRACK)
            self.assertIsNone(s.turn_started)
            self.assertNotEqual(intent.reason, 'turn_distance_budget')

    def test_los_and_lateral_damping_share_one_reference(self):
        _, i = step(ControlState(), replace(self.o, position=Point(20., 1.), vy=-4.), self.ref)
        self.assertGreater(wrap(i.heading_deg), 0.)
        self.assertEqual(i.lateral_velocity, -4.)
        self.assertEqual(i.cross_track, 1.)

    def test_duplicate_old_and_invalid_time_do_not_advance_or_authorize(self):
        s, _ = step(ControlState(), self.o, self.ref)
        for o in (replace(self.o, now=10.1, position=Point(90., 0.)),
                  replace(self.o, now=10.1, captured_at=9.),
                  replace(self.o, now=9., captured_at=9.)):
            ns, i = step(s, o, self.ref)
            self.assertEqual(ns, s)
            self.assertFalse(i.hold_w)
            self.assertFalse(i.brake_s)
            self.assertEqual(i.yaw_delta_deg, 0.)

    def test_predicted_position_or_velocity_cannot_self_certify(self):
        for o in (replace(self.o, position_measured=False),
                  replace(self.o, velocity_quality='predicted'),
                  replace(self.o, velocity_error=5.),
                  replace(self.o, captured_at=7.),
                  replace(self.o, vx=math.nan)):
            s, i = step(ControlState(), o, self.ref)
            self.assertIsNone(s.last_capture)
            self.assertFalse(i.hold_w)

    def test_actual_speed_and_delay_move_approach_earlier(self):
        ref = replace(self.ref, next_heading_deg=90.)
        o = replace(self.o, position=Point(75., 0.), vx=8.)
        _, fast = step(ControlState(), o, ref)
        _, slow = step(ControlState(), replace(o, vx=2.), ref)
        self.assertEqual(fast.phase, APPROACH)
        self.assertEqual(slow.phase, TRACK)
        self.assertLess(fast.target_speed, 8.)

    def test_acquire_goal_is_fixed_and_camera_does_not_rotate_role(self):
        o = replace(self.o, position=Point(0., 0.), vx=0., role_heading_deg=90.)
        s, i = step(ControlState(), o, self.ref)
        self.assertEqual(i.phase, ROTATE_ACQUIRE)
        goal = i.heading_deg
        s, i = step(s, replace(o, now=10.1, captured_at=10.1,
                              camera_heading_deg=goal, position=Point(1., 1.)), self.ref)
        self.assertEqual(i.heading_deg, goal)
        self.assertEqual(i.phase, ROTATE_ACQUIRE)
        self.assertFalse(i.turn_acquired)
        self.assertTrue(i.hold_w)
        self.assertGreater(i.max_hold_seconds, Config().response_delay_seconds)

    def test_feedback_response_window_accounts_for_residual_speed(self):
        c = Config(acquire_speed=4.)
        o = replace(self.o, position=Point(0., 0.), role_heading_deg=90., vx=0., w_held=True)
        _, a = step(ControlState(), o, self.ref, c)
        _, b = step(ControlState(), replace(o, vx=1.), self.ref, c)
        self.assertTrue(a.hold_w and b.hold_w)
        self.assertAlmostEqual(b.max_hold_seconds, a.max_hold_seconds)
        self.assertGreater(b.target_speed, a.target_speed)
        self.assertAlmostEqual(a.max_hold_seconds, (a.target_speed-0.)/c.acceleration_bound)
        _, fast = step(ControlState(), replace(o, vx=8.), self.ref, c)
        self.assertFalse(fast.hold_w)

    def test_acquire_authorization_deadline_is_fixed_across_new_frames(self):
        o = replace(self.o, position=Point(0., 0.), role_heading_deg=90., vx=0.)
        s, a = step(ControlState(), o, self.ref)
        original_deadline = s.hold_deadline
        self.assertTrue(a.hold_w)
        s, b = step(s, replace(o, now=10.15, captured_at=10.05, w_held=True), self.ref)
        self.assertTrue(b.hold_w)
        self.assertEqual(s.hold_deadline, original_deadline)
        self.assertAlmostEqual(b.max_hold_seconds, original_deadline-10.15)
        _, expired = step(s, replace(o, now=original_deadline+.01,
                                     captured_at=original_deadline, w_held=True), self.ref)
        self.assertFalse(expired.hold_w)

    def test_response_window_infeasible_fails_explicitly(self):
        o = replace(self.o, role_heading_deg=180., vx=0.)
        _, i = step(ControlState(), o, self.ref,
                    Config(response_delay_seconds=2.))
        self.assertEqual(i.reason, 'role_response_window_exceeds_speed_cap')
        self.assertEqual(i.phase, RECOVER)
        self.assertFalse(i.hold_w)

    def test_endpoint_is_finite_after_projection_saturation(self):
        o = replace(self.o, position=Point(106., 1.), vx=0.)
        _, i = step(ControlState(), o, self.ref)
        self.assertGreater(abs(wrap(i.heading_deg)), 150.)
        self.assertFalse(i.geometric_captured)
        self.assertEqual(i.phase, ROTATE_ACQUIRE)

    def test_capture_radius_is_not_switch_radius_and_not_business_arrival(self):
        for x, captured in ((94., False), (98., True)):
            _, i = step(ControlState(), replace(self.o, position=Point(x, 0.), vx=0.), self.ref)
            self.assertEqual(i.geometric_captured, captured)
            self.assertFalse(i.turn_acquired)
            if captured:
                self.assertEqual(i.reason, 'geometric_capture_pending_evidence')
                self.assertFalse(i.hold_w)

    def test_corner_capture_latches_goal_but_only_role_can_acquire(self):
        ref = replace(self.ref, next_heading_deg=45.)
        o = replace(self.o, position=Point(99., -2.4), vx=0.)
        s, i = step(ControlState(), o, ref)
        self.assertTrue(i.geometric_captured)
        self.assertFalse(i.turn_acquired)
        self.assertGreater(i.heading_deg, 40.)
        s, i = step(s, replace(o, now=11., captured_at=11., camera_heading_deg=45.), ref)
        self.assertFalse(i.turn_acquired)
        s, i = step(s, replace(o, now=12., captured_at=12., camera_heading_deg=45.,
                              role_heading_deg=43.), ref)
        self.assertTrue(i.turn_acquired)
        self.assertFalse(i.hold_w)

    def test_turn_budgets_do_not_reset_across_w_release_brake(self):
        ref = replace(self.ref, next_heading_deg=45.)
        o = replace(self.o, position=Point(99., -2.4), vx=0.)
        s, _ = step(ControlState(), o, ref)
        start = s.turn_started
        for k in range(1, 4):
            s, i = step(s, replace(o, now=10.+k, captured_at=10.+k,
                                  position=Point(99., -2.4+float(k)), brake_applied=k == 2,
                                  w_held=k == 1), ref)
            self.assertEqual(s.turn_started, start)
            self.assertAlmostEqual(i.turn_distance, k)
        s, i = step(s, replace(o, now=191., captured_at=191.), ref)
        self.assertEqual(i.reason, 'turn_time_budget')
        self.assertFalse(i.hold_w)
        s, again = step(s, replace(o, now=192., captured_at=192.), ref)
        self.assertEqual(again.reason, 'turn_time_budget')

    def test_corner_corridor_independent_of_cumulative_distance_budget(self):
        ref = replace(self.ref, next_heading_deg=90.)
        s, _ = step(ControlState(), replace(self.o, position=Point(99., -2.4), vx=0.), ref)
        _, i = step(s, replace(self.o, now=11., captured_at=11.,
                              position=Point(116., 0.), vx=0.), ref)
        self.assertEqual(i.reason, 'corner_corridor')
        self.assertFalse(i.hold_w)

    def test_s_requires_permission_release_coast_threshold_and_no_pending(self):
        ref = self.ref
        o = replace(self.o, position=Point(99., 0.), vx=8., w_held=True)
        c = Config(allow_s_brake=True)
        s, i = step(ControlState(), o, ref, c)
        self.assertFalse(i.brake_s)
        s, i = step(s, replace(o, now=11., captured_at=11., w_held=False), ref, c)
        self.assertFalse(i.brake_s)
        s, i = step(s, replace(o, now=12., captured_at=12., w_held=False), ref, c)
        self.assertTrue(i.brake_s)
        s, i = step(s, replace(o, now=16., captured_at=16., w_held=False), ref, c)
        self.assertFalse(i.brake_s, '未确认的 S 不得每帧重发')
        _, i = step(ControlState(release_at=0.), replace(o, w_held=False), ref)
        self.assertFalse(i.brake_s, '默认配置禁止 S')

    def test_velocity_stamp_age_changes_bounded_authorization(self):
        o = replace(self.o, role_heading_deg=90., vx=0., w_held=True)
        _, fresh = step(ControlState(), o, self.ref)
        _, old = step(ControlState(), replace(o, velocity_captured_at=9.3), self.ref)
        self.assertTrue(fresh.hold_w)
        self.assertFalse(old.hold_w)
        self.assertGreater(old.velocity_age, fresh.velocity_age)

    def test_noisy_raw_walk_is_not_reported_as_measured_motion(self):
        ref = replace(self.ref, next_heading_deg=45.)
        o = replace(self.o, position=Point(99., -2.4), vx=0., position_error=1.)
        state, _ = step(ControlState(), o, ref)
        for k in range(1, 20):
            state, intent = step(state, replace(o, now=10.+k*.2, captured_at=10.+k*.2,
                                  position=Point(99.+.2*(-1)**k, -2.4)), ref)
        self.assertGreater(intent.raw_turn_distance, intent.turn_distance_lower)
        self.assertEqual(intent.turn_distance_lower, 0.)
        self.assertFalse(state.fault)

    def test_s_cooldown_is_checked_before_acceleration(self):
        o = replace(self.o, role_heading_deg=90., vx=0., brake_completed_at=9.8)
        state, intent = step(ControlState(), o, self.ref, Config(allow_s_brake=True))
        self.assertFalse(intent.hold_w)
        self.assertEqual(state.last_brake_at, 9.8)

    def test_fallback_geometry_rejection_does_not_block_initial_straight(self):
        ref = replace(self.ref, next_heading_deg=90.)
        c = Config(cruise_speed=9.07, response_delay_seconds=.35,
                   role_rate_deg=25., acceleration_bound=9.07/.9)
        _, intent = step(ControlState(), replace(self.o, position=Point(0., 0.), vx=0.), ref, c)
        self.assertTrue(intent.hold_w)
        self.assertEqual(intent.phase, TRACK)

    def test_fallback_missing_velocity_only_preserves_existing_deadline(self):
        state = ControlState(cursor=0, fallback_stage='CAPTURE', hold_deadline=10.5)
        o = replace(self.o, velocity_quality='invalid', w_held=True)
        for now in (10., 10.1, 10.3):
            unchanged, intent = step(state, replace(o, now=now, captured_at=now), self.ref)
            self.assertEqual(unchanged, state)
            self.assertTrue(intent.hold_w)
            self.assertEqual(intent.yaw_delta_deg, 0.)
            self.assertAlmostEqual(now+intent.max_hold_seconds, 10.5)
        for changed in (replace(o, now=10.6, captured_at=10.6), replace(o, w_held=False),
                        replace(o, vx=math.nan), replace(o, now=9., captured_at=10.)):
            _, intent = step(state, changed, self.ref)
            self.assertFalse(intent.hold_w)
            self.assertEqual(intent.yaw_delta_deg, 0.)
        _, intent = step(replace(state, fault='turn_distance_budget'), o, self.ref)
        self.assertFalse(intent.hold_w)

    def test_fallback_postbrake_full_window_precedes_new_w(self):
        c = Config(cruise_speed=9.07, response_delay_seconds=.35,
                   role_rate_deg=25., acceleration_bound=9.07/.9, allow_s_brake=True)
        ref = replace(self.ref, next_heading_deg=90.)
        state = ControlState(cursor=0, fallback_stage='OBSERVE', rearm_after=9.,
                             fallback_entry=Point(88., -4.), turn_started=8.,
                             corner_latched=True)
        o = replace(self.o, now=13., captured_at=12.5, position=Point(100., 0.), vx=0.,
                    velocity_captured_at=11.5, velocity_window_started_at=9.1,
                    brake_completed_at=9.2)
        _, old = step(state, o, ref, c)
        self.assertFalse(old.hold_w)
        self.assertEqual(old.reason, 'fallback_postbrake_window')
        updated, fresh = step(state, replace(o, velocity_window_started_at=9.3), ref, c)
        self.assertTrue(fresh.hold_w)
        self.assertEqual(updated.turn_started, 8.)

    def test_wrapped_role_gap_not_long_way_round(self):
        o = replace(self.o, role_heading_deg=359., camera_heading_deg=359.)
        _, i = step(ControlState(), o, self.ref)
        self.assertEqual(i.yaw_delta_deg, 1.)
        self.assertEqual(i.phase, TRACK)


if __name__ == '__main__':
    unittest.main()
