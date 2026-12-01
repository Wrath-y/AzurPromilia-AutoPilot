"""反馈小场的历史观测、物理执行和验收反例；不导入真实输入。"""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.map.geometry import Point
from tools.benchmark_camera_feedback import (
    BRAKE_SECONDS, CAPTURE_CADENCE, FRAME_AGE, LIMITS, PROFILES, SCENARIOS,
    SPEED_MPS, TRUTH_INTERVAL, UNITS, IntentExecutor, PositionVelocityFit,
    Profile, Scenario, audit_turn_budgets, evaluate, make_simulation, observation_uncertainty, run_case,
)


def row(t, x, y, cursor=1, vx=0., vy=0., role=0.):
    return dict(t=t, x=x, y=y, vx=vx, vy=vy, cursor=cursor,
                camera=0., role=role, W_held=False)


def intent(**kwargs):
    return SimpleNamespace(**dict(dict(hold_w=False, brake_s=False, yaw_delta_deg=0.,
                                        max_hold_seconds=None), **kwargs))


class FeedbackMetricCounterexamples(unittest.TestCase):
    def setUp(self):
        self.scenario = Scenario('straight_offset', ((0., 0.), (120., 0.)))
        self.arrivals = [dict(cursor=1, x=120., y=0., speed=0., role=0.)]

    def score(self, truth, **kwargs):
        return evaluate(truth, self.scenario, kwargs.get('arrivals', self.arrivals),
                        kwargs.get('status', 'complete'))

    def test_exact_straight_and_stopped_endpoint_pass(self):
        self.assertTrue(self.score([row(i * .2, i, 0.) for i in range(121)])['passed'])

    def test_snaking_final_arrival_is_rejected(self):
        truth = [row(i * .2, i, 2. * math.sin(i * math.pi / 5.)) for i in range(121)]
        truth[-1]['y'] = 0.
        result = self.score(truth)
        self.assertFalse(result['passed'])
        self.assertFalse(result['gates']['crossings'])
        self.assertTrue(result['gates']['ordered_arrivals'])

    def test_single_peak_not_hidden_by_good_percentile(self):
        truth = [row(i * .2, i, 11. if i == 60 else 0.) for i in range(121)]
        result = self.score(truth)
        self.assertTrue(result['gates']['straight_p95'])
        self.assertFalse(result['gates']['straight_peak'])

    def test_systematic_offset_not_hidden_by_final_arrival(self):
        truth = [row(i * .2, i, 0. if i in (0, 120) else 6.) for i in range(121)]
        self.assertFalse(self.score(truth)['gates']['straight_p95'])

    def test_skipped_cursor_rejected(self):
        truth = [row(0., 0., 0.), row(1., 120., 0., cursor=3)]
        self.assertFalse(self.score(truth)['gates']['zero_skipped'])

    def test_final_inertia_is_not_discarded(self):
        truth = [row(i * .2, i, 0.) for i in range(121)] + [row(30., 130., 0., vx=2.)]
        result = self.score(truth)
        self.assertFalse(result['gates']['final_settled_center'])
        self.assertFalse(result['gates']['final_settled_speed'])

    def test_sharp_full_speed_circle_not_through(self):
        scenario = SCENARIOS['hairpin180']
        arrivals = [dict(cursor=1, x=80., y=0., speed=SPEED_MPS, role=180.),
                    dict(cursor=2, x=0., y=0., speed=0., role=180.)]
        truth = [row(0., 0., 0.), row(10., 80., 0.), row(20., 0., 0., cursor=2)]
        result = evaluate(truth, scenario, arrivals, 'complete')
        self.assertFalse(result['gates']['sharp_turn_not_fullspeed'])

    def test_stopped_outside_three_meters_not_twelve_meter_arrival(self):
        arrivals = [dict(cursor=1, x=115., y=0., speed=0., role=0.)]
        self.assertFalse(self.score([row(0., 0., 0.), row(20., 115., 0.)],
                                    arrivals=arrivals)['gates']['stop_center'])

    def test_corner_corridor_is_line_corridor_not_disk_around_corner(self):
        scenario = SCENARIOS['corner90']
        truth = [row(0., 0., 0.), row(5., 40., 0.), row(10., 80., 0.),
                 row(15., 80., 40., cursor=2), row(20., 80., 80., cursor=2)]
        arrivals = [dict(cursor=1, x=80., y=0., speed=0.),
                    dict(cursor=2, x=80., y=80., speed=0.)]
        result = evaluate(truth, scenario, arrivals, 'complete')
        self.assertTrue(result['gates']['corner_corridor'])
        self.assertEqual(result['corner_corridor_peak_m'], 0.)
        truth[1]['y'] = 15.01
        self.assertFalse(evaluate(truth, scenario, arrivals, 'complete')['gates']['corner_corridor'])

    def corner_score(self, truth, *, status='complete', arrivals=None):
        if arrivals is None:
            arrivals = [dict(cursor=1, x=80., y=0., speed=0., role=90., t=15., kind='turn_acquired'),
                        dict(cursor=2, x=80., y=80., speed=0., role=90., t=25., kind='settled')]
        return evaluate(truth, SCENARIOS['corner90'], arrivals, status)

    def test_captured_corner_allows_legal_outgoing_line_before_business_cursor_switch(self):
        truth = [row(0., 0., 0.), row(5., 40., 0.), row(10., 80., 0.),
                 row(15., 80., 20., role=90.), row(20., 80., 40., role=90.),
                 row(25., 80., 80., role=90.)]
        result = self.corner_score(truth)
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['corner_corridor_peak_m'], 0.)
        self.assertEqual(len(result['geometric_handoffs']), 1)
        self.assertEqual(result['geometric_capture_times'][1], 10.)

    def test_near_outgoing_line_without_original_capture_cannot_handoff(self):
        truth = [row(0., 0., 0.), row(5., 40., 0.), row(10., 76., 4.),
                 row(15., 80., 20.), row(20., 80., 40.), row(25., 80., 80.)]
        result = self.corner_score(truth)
        self.assertFalse(result['passed'])
        self.assertFalse(result['gates']['ordered_geometric_captures'])
        self.assertFalse(result['gates']['adjacent_exit_handoffs'])
        self.assertFalse(result['gates']['corner_corridor'])
        self.assertEqual(result['geometric_handoffs'], [])

    def test_handoff_never_returns_to_old_neighbor_line_to_hide_excursion(self):
        truth = [row(0., 0., 0.), row(5., 40., 0.), row(10., 80., 0.),
                 row(15., 80., 20.), row(20., 40., 0.), row(25., 80., 80.)]
        result = self.corner_score(truth)
        self.assertFalse(result['passed'])
        self.assertFalse(result['gates']['corner_corridor'])
        self.assertEqual(len(result['geometric_handoffs']), 1)
        self.assertEqual(result['corner_corridor_peak_m'], 40.)

    def test_geometric_handoff_does_not_claim_turn_or_business_completion(self):
        truth = [row(0., 0., 0.), row(5., 40., 0.), row(10., 80., 0.),
                 row(15., 80., 20.), row(20., 80., 40.), row(25., 80., 80.)]
        result = self.corner_score(truth, status='timeout', arrivals=[])
        self.assertTrue(result['gates']['corner_corridor'])
        self.assertTrue(result['gates']['adjacent_exit_handoffs'])
        self.assertFalse(result['gates']['complete'])
        self.assertFalse(result['gates']['ordered_arrivals'])
        self.assertFalse(result['gates']['turn_completion_evidence'])
        self.assertFalse(result['passed'])

    def test_outgoing_snaking_after_capture_still_counts_crossings(self):
        truth = [row(0., 0., 0.), row(5., 40., 0.), row(10., 80., 0.)]
        truth.extend(row(10. + i * .1, 80. + 2. * math.sin(i * math.pi / 4.), i)
                     for i in range(1, 81))
        result = self.corner_score(truth)
        self.assertTrue(result['gates']['corner_corridor'])
        self.assertFalse(result['gates']['crossings'])
        self.assertFalse(result['passed'])

    def test_capture_does_not_allow_handoff_to_nonadjacent_route_segment(self):
        scenario = Scenario('ordered_segments', ((0., 0.), (80., 0.), (80., 80.), (0., 80.)))
        truth = [row(0., 0., 0.), row(5., 40., 0.), row(10., 80., 0.),
                 row(15., 80., 20.), row(20., 40., 80.), row(25., 0., 80.)]
        arrivals = [dict(cursor=i, x=p[0], y=p[1], speed=0.) for i, p in enumerate(scenario.points) if i]
        result = evaluate(truth, scenario, arrivals, 'complete')
        self.assertFalse(result['passed'])
        self.assertFalse(result['gates']['ordered_geometric_captures'])
        self.assertFalse(result['gates']['corner_corridor'])
        self.assertEqual(len(result['geometric_handoffs']), 1)

    def test_truth_turn_budget_ignores_approach_and_motion_after_acquisition(self):
        truth = [row(0., 0., 0.), row(10., 120., 0.), row(11., 150., 0.),
                 row(12., 180., 0.), row(20., 280., 0.)]
        observations = [dict(cursor=1, now=10., state=dict(turn_started=10., turn_distance=0.),
                             intent=dict(turn_acquired=False)),
                        dict(cursor=1, now=12., state=dict(turn_started=10., turn_distance=2.,
                                                          turn_distance_lower=1., turn_distance_upper=3.),
                             intent=dict(turn_acquired=True)),
                        dict(cursor=2, now=20., state=dict(turn_started=None),
                             intent=dict(turn_acquired=False))]
        audit = audit_turn_budgets(truth, observations, 60.)
        self.assertEqual(audit['episodes'][0]['truth_path_m'], 60.)
        self.assertTrue(audit['truth_within_budget'])
        truth[2]['x'] = 181.
        self.assertFalse(audit_turn_budgets(truth, observations, 60.)['truth_within_budget'])

    def test_camera_alignment_and_claimed_turn_cannot_replace_actual_role_alignment(self):
        truth = [row(0., 0., 0.), row(5., 40., 0.), row(10., 80., 0.),
                 row(15., 80., 20.), row(20., 80., 40.), row(25., 80., 80.)]
        for sample in truth:
            sample['camera'] = 90.
        result = self.corner_score(truth)
        self.assertFalse(result['gates']['independent_role_acquisition'])
        self.assertFalse(result['passed'])

    def test_business_turn_before_later_real_role_acquisition_is_rejected(self):
        truth = [row(0., 0., 0.), row(5., 40., 0.), row(10., 80., 0.),
                 row(15., 80., 20.), row(20., 80., 40., role=90.), row(25., 80., 80., role=90.)]
        result = self.corner_score(truth)
        self.assertFalse(result['gates']['independent_role_acquisition'])

    def test_role_alignment_outside_exit_capture_cross_does_not_acquire(self):
        truth = [row(0., 0., 0.), row(5., 40., 0.), row(10., 80., 0.),
                 row(15., 84., 20., role=90.), row(20., 84., 40., role=90.)]
        result = self.corner_score(truth)
        self.assertFalse(result['gates']['independent_role_acquisition'])

    def test_runtime_empty_labels_do_not_prove_budget_coverage(self):
        truth = [row(0., 0., 0.), row(1., 40., 0.), row(2., 80., 0.)]
        observations = [dict(cursor=1, now=sample['t'], state=dict(turn_started=None),
                             intent=dict(turn_acquired=False)) for sample in truth]
        self.assertFalse(audit_turn_budgets(truth, observations, 60.)['truth_within_budget'])

    def test_runtime_same_corner_reset_does_not_grant_another_sixty_meters(self):
        truth = [row(0., 0., 0.), row(1., 40., 0.), row(2., 80., 0.)]
        observations = [dict(cursor=1, now=0., state=dict(turn_started=0.), intent=dict(turn_acquired=False)),
                        dict(cursor=1, now=1., state=dict(turn_started=1.), intent=dict(turn_acquired=False)),
                        dict(cursor=1, now=2., state=dict(turn_started=1.), intent=dict(turn_acquired=False))]
        audit = audit_turn_budgets(truth, observations, 60.)
        self.assertEqual(len(audit['episodes']), 2)
        self.assertEqual(audit['corner_union_audits'][0]['union_truth_path_m'], 80.)
        self.assertFalse(audit['truth_within_budget'])

    def test_runtime_independent_motion_covers_unreported_eighty_meter_turn(self):
        scenario = SCENARIOS['corner90']
        truth = [row(0., 65., 0.), row(1., 80., 0., role=20.), row(2., 65., 0., role=40.),
                 row(3., 80., 0., role=60.), row(4., 65., 0., role=80.),
                 row(5., 80., 0., role=85.), row(6., 80., 20., role=90.)]
        for sample in truth:
            sample['W_held'] = True
        observations = [dict(cursor=1, now=sample['t'], state=dict(turn_started=None),
                             intent=dict(turn_acquired=False)) for sample in truth]
        audit = audit_turn_budgets(truth, observations, 60., scenario=scenario)
        self.assertEqual(audit['episodes'], [])
        self.assertGreater(audit['corner_union_audits'][0]['independent_truth_path_m'], 60.)
        self.assertFalse(audit['truth_within_budget'])

    def test_runtime_preentry_role_motion_is_backtracked_and_not_certified_complete(self):
        truth = [row(0., 40., 0.), row(1., 50., 2., role=20.), row(2., 60., 3., role=40.),
                 row(3., 70., 3., role=60.), row(4., 80., 0., role=80.),
                 row(5., 80., 20., role=90.)]
        for sample in truth:
            sample['W_held'] = True
        audit = audit_turn_budgets(truth, [], 60., scenario=SCENARIOS['corner90'])
        self.assertFalse(audit['coverage_complete'])
        self.assertFalse(audit['truth_within_budget'])
        self.assertEqual(audit['independent_episodes'][0]['started_at'], 0.)
        self.assertEqual(audit['independent_episodes'][0]['coverage'], 'incomplete_preentry_role_motion')

    def test_runtime_already_turned_entry_baseline_cannot_claim_preentry_coverage(self):
        truth = [row(0., 65., 0., role=40.), row(1., 75., 0., role=60.),
                 row(2., 80., 0., role=80.), row(3., 80., 20., role=90.)]
        for sample in truth:
            sample['W_held'] = True
        audit = audit_turn_budgets(truth, [], 60., scenario=SCENARIOS['corner90'])
        self.assertFalse(audit['coverage_complete'])
        self.assertEqual(audit['independent_episodes'][0]['coverage'], 'unknown_preentry_baseline_not_aligned')

    def test_runtime_reported_range_is_unioned_not_shrunk_to_physical_start(self):
        truth = [row(0., 0., 0.), row(1., 65., 0.), row(2., 75., 0., role=20.),
                 row(3., 80., 0., role=60.), row(4., 80., 20., role=90.)]
        for sample in truth:
            sample['W_held'] = True
        observations = [dict(cursor=1, now=0., state=dict(turn_started=0.), intent=dict(turn_acquired=False)),
                        dict(cursor=1, now=4., state=dict(turn_started=0.), intent=dict(turn_acquired=True))]
        audit = audit_turn_budgets(truth, observations, 60., scenario=SCENARIOS['corner90'])
        union = audit['corner_union_audits'][0]
        self.assertLess(union['independent_truth_path_m'], 60.)
        self.assertEqual(union['reported_truth_path_m'], 100.)
        self.assertEqual(union['union_truth_path_m'], 100.)
        self.assertFalse(audit['truth_within_budget'])

    def test_frozen_gates_and_small_scene_count(self):
        self.assertEqual(len(SCENARIOS), 4)
        self.assertEqual((LIMITS['straight_p95_m'], LIMITS['straight_peak_m'],
                          LIMITS['corner_corridor_m'], LIMITS['duration_seconds']), (5., 10., 15., 180.))
        self.assertEqual((LIMITS['waypoint_range_m'], LIMITS['stop_center_m']), (12., 3.))
        self.assertEqual(set(PROFILES), {'clean', 'slow_holdout'})


class PositionObserverTests(unittest.TestCase):
    def frame(self, t, x, y, dropped=False):
        return SimpleNamespace(stamp=t, position=Point(x * UNITS, y * UNITS), dropped=dropped)

    def test_linear_position_derivative_in_meters_not_truth(self):
        fit = PositionVelocityFit()
        for i in range(6):
            result = fit.observe(self.frame(100. + i * .15, 2. * i * .15, -3. * i * .15))
        self.assertEqual(result['quality'], 'measured')
        self.assertAlmostEqual(result['vx'], 2.)
        self.assertAlmostEqual(result['vy'], -3.)

    def test_half_second_processed_captures_can_form_trusted_fit(self):
        fit = PositionVelocityFit()
        for i in range(3):
            result = fit.observe(self.frame(100. + i * .5, i, 0.))
        self.assertEqual(result['quality'], 'measured')
        self.assertEqual(result['samples'], 3)
        self.assertAlmostEqual(result['vx'], 2.)
        self.assertAlmostEqual(result['effective_velocity_at'], 100.5)
        self.assertAlmostEqual(result['velocity_window_lag_seconds'], .5)

    def test_accelerating_fit_reports_mean_stamp_not_last_capture_truth(self):
        fit = PositionVelocityFit()
        acceleration = 2.
        for i in range(3):
            t = i * .5
            result = fit.observe(self.frame(100. + t, .5 * acceleration * t * t, 0.))
        self.assertAlmostEqual(result['vx'], acceleration * .5)
        self.assertNotAlmostEqual(result['vx'], acceleration * 1.)
        self.assertAlmostEqual(result['effective_velocity_at'], 100.5)
        self.assertAlmostEqual(result['velocity_window_lag_seconds'], .5)

    def test_processed_window_reports_full_start_end_and_effective_times(self):
        fit = PositionVelocityFit()
        for t in (100., 100.45, 100.9):
            result = fit.observe(self.frame(t, 2. * (t - 100.), 0.))
        self.assertAlmostEqual(result['velocity_window_started_at'], 100.)
        self.assertAlmostEqual(result['effective_velocity_at'], 100.45)
        self.assertAlmostEqual(result['velocity_window_ended_at'], 100.9)
        fit.observe(self.frame(101.35, 0., 0., dropped=True))
        self.assertNotIn(101.35, [sample[0] for sample in fit.samples])

    def test_position_error_is_declared_statistical_not_truth_bound(self):
        clean = observation_uncertainty(PROFILES['clean'])
        slow = observation_uncertainty(PROFILES['slow_holdout'])
        self.assertEqual(clean['position_error_m'], 0.)
        self.assertAlmostEqual(slow['position_error_m'], 1.05)
        self.assertAlmostEqual(slow['position_error_confidence'], 1. - math.exp(-4.5))
        self.assertIn('not_guaranteed', slow['model'])

    def test_missing_residual_and_duplicate_do_not_fabricate_valid_velocity(self):
        fit = PositionVelocityFit()
        first = self.frame(100., 0., 0.)
        for _ in range(5):
            self.assertEqual(fit.observe(first)['quality'], 'invalid')
        for i in range(1, 6):
            result = fit.observe(self.frame(100. + i * .15, 10. if i % 2 else -10., 0.))
        self.assertEqual(result['quality'], 'invalid')
        self.assertGreater(result['residual_m'], 1.)
        self.assertEqual(fit.observe(self.frame(101., 0., 0., True))['quality'], 'invalid')


class HistoricalFeedbackPhysicsTests(unittest.TestCase):
    def simulation(self, profile=None):
        return make_simulation(SCENARIOS['corner90'], profile or PROFILES['clean'])

    def test_old_position_and_role_retain_actual_capture(self):
        clock, physics, task, sensor, _ = self.simulation()
        task._flight.start_direction('W', screen_guard=lambda: True)
        task._flight.camera_yaw_moving(-90. * physics.true_ppd, screen_guard=lambda: True)
        clock.sleep(.65)
        frame = sensor.frame(clock.now - .35)
        old = (frame.position, frame.character, frame.stamp)
        self.assertLess(frame.position.x, physics.position.x)
        self.assertLess(frame.character, physics.character)
        clock.sleep(.5)
        self.assertEqual(old, (frame.position, frame.character, frame.stamp))

    def test_physics_rates_acceleration_and_coast_unchanged(self):
        for rate in (25., 27.5, 32.):
            profile = Profile('physics', rate, .15, .3)
            clock, physics, task, _, _ = self.simulation(profile)
            self.assertAlmostEqual(physics.speed / UNITS, 9.07)
            self.assertEqual(physics.coast_seconds, 4.8)
            physics.camera = 180.
            task._flight.start_direction('W', screen_guard=lambda: True)
            clock.sleep(.45)
            self.assertAlmostEqual(physics.velocity / UNITS, SPEED_MPS / 2., delta=.06)
            self.assertLessEqual(abs((physics.character + 180.) % 360. - 180.), rate * .31)
            task._flight.release_all()
            frozen_role = physics.character
            initial_speed = physics.velocity
            clock.sleep(2.4)
            self.assertEqual(physics.character, frozen_role)
            self.assertAlmostEqual(physics.velocity, initial_speed / 2., delta=.05)

    def test_slow_role_requires_real_continuous_w_response_delay(self):
        clock, physics, task, _, _ = self.simulation(PROFILES['slow_holdout'])
        task._flight.camera_yaw(-90. * physics.true_ppd, screen_guard=lambda: True)
        task._flight.start_direction('W', screen_guard=lambda: True)
        clock.sleep(.3)
        self.assertEqual(physics.character, 0.)
        clock.sleep(.15)
        self.assertGreater(physics.character, 0.)
        task._flight.release_all()
        frozen = physics.character
        clock.sleep(.5)
        self.assertEqual(physics.character, frozen)

    def test_processing_sleep_obeys_feedback_hold_deadline(self):
        clock, physics, task, _, executor = self.simulation()
        captured_at = clock.now
        executor.apply(intent(hold_w=True, max_hold_seconds=.2), captured_at, 'measured')
        clock.sleep(.5)
        self.assertIsNone(task._flight.direction_held)
        self.assertAlmostEqual(executor.timed_releases[0], captured_at + .2)
        executor.apply(intent(hold_w=True, max_hold_seconds=.2), captured_at, 'measured')
        self.assertIsNone(task._flight.direction_held)
        self.assertGreater(physics.position.x, 0.)

    def test_preauthorized_deadline_brake_keeps_real_pulse_cost(self):
        clock, physics, task, _, executor = self.simulation()
        start = clock.now
        executor.apply(intent(hold_w=True, max_hold_seconds=.4, brake_at_deadline=True), start, 'measured')
        clock.sleep(.45)
        self.assertIsNone(task._flight.direction_held)
        self.assertGreater(physics.velocity, 0.)
        event = next(e for e in task._flight.events if e['event'] == 'S_tap')
        self.assertAlmostEqual(event['at'], start+.4)
        self.assertEqual(event['seconds'], BRAKE_SECONDS)
        clock.sleep(.08)
        self.assertEqual(physics.velocity, 0.)
        self.assertGreaterEqual(clock.now, start+.4+BRAKE_SECONDS)

    def test_new_frame_cannot_roll_existing_limited_deadline(self):
        clock, _, task, _, executor = self.simulation()
        start = clock.now
        executor.apply(intent(hold_w=True, max_hold_seconds=.4), start, 'measured')
        clock.sleep(.2)
        executor.apply(intent(hold_w=True, max_hold_seconds=.4), clock.now, 'measured')
        clock.sleep(.21)
        self.assertIsNone(task._flight.direction_held)
        self.assertAlmostEqual(executor.timed_releases[0], start + .4)

    def test_deadline_during_yaw_cannot_restart_from_predeadline_capture(self):
        clock, _, task, _, executor = self.simulation()
        start = clock.now
        executor.apply(intent(hold_w=True, max_hold_seconds=.2), start, 'measured')
        clock.sleep(.19)
        executor.apply(intent(hold_w=True, max_hold_seconds=.4, yaw_delta_deg=10.), clock.now, 'measured')
        self.assertIsNone(task._flight.direction_held)
        self.assertAlmostEqual(executor.timed_releases[0], start + .2)
        self.assertEqual(len([e for e in task._flight.events if e['event'] == 'W_down']), 1)

    def test_yaw_longer_than_authorization_never_adds_w_after_expiry(self):
        clock, _, task, _, executor = self.simulation()
        task._flight.yaw_latency = .5
        start = clock.now
        executor.apply(intent(hold_w=True, max_hold_seconds=.1, yaw_delta_deg=10.), start, 'measured')
        self.assertAlmostEqual(clock.now, start + .5)
        self.assertIsNone(task._flight.direction_held)
        self.assertFalse(any(e['event'] == 'W_down' for e in task._flight.events))

    def test_yaw_cost_is_deducted_from_approved_relative_duration(self):
        clock, _, task, _, executor = self.simulation()
        start = clock.now
        executor.apply(intent(hold_w=True, max_hold_seconds=.1, yaw_delta_deg=10.),
                       start, 'measured', approved_at=start)
        self.assertAlmostEqual(executor.hold_until, start + .1)
        clock.sleep(.09)
        self.assertIsNone(task._flight.direction_held)
        self.assertAlmostEqual(executor.timed_releases[0], start + .1)

    def test_explicit_approval_time_cannot_restart_relative_duration_after_dispatch_delay(self):
        clock, _, task, _, executor = self.simulation()
        approved_at = clock.now
        clock.sleep(.2)
        executor.apply(intent(hold_w=True, max_hold_seconds=.1), approved_at, 'measured',
                       approved_at=approved_at)
        self.assertIsNone(task._flight.direction_held)

    def test_deadline_during_yaw_runs_preauthorized_s_without_restarting_w(self):
        clock, physics, task, _, executor = self.simulation()
        start = clock.now
        executor.apply(intent(hold_w=True, max_hold_seconds=.2, brake_at_deadline=True), start, 'measured')
        clock.sleep(.19)
        executor.apply(intent(hold_w=True, max_hold_seconds=.4, yaw_delta_deg=10.,
                              brake_at_deadline=True), clock.now, 'measured')
        self.assertIsNone(task._flight.direction_held)
        self.assertEqual(len([e for e in task._flight.events if e['event'] == 'W_down']), 1)
        self.assertIsNone(executor.last_brake_completed_at)
        clock.sleep(.12)
        self.assertEqual(physics.velocity, 0.)
        self.assertAlmostEqual(executor.last_brake_completed_at, start + .2 + BRAKE_SECONDS)

    def test_shorter_held_authorization_is_installed_before_long_yaw(self):
        clock, _, task, _, executor = self.simulation()
        start = clock.now
        executor.apply(intent(hold_w=True, max_hold_seconds=1.), start, 'measured')
        clock.sleep(.1)
        task._flight.yaw_latency = .5
        approved_at = clock.now
        executor.apply(intent(hold_w=True, max_hold_seconds=.01, yaw_delta_deg=10.,
                              brake_at_deadline=True), approved_at, 'measured', approved_at=approved_at)
        self.assertIsNone(task._flight.direction_held)
        self.assertAlmostEqual(executor.timed_releases[0], approved_at + .01)
        self.assertAlmostEqual(executor.last_brake_completed_at, approved_at + .01 + BRAKE_SECONDS)
        self.assertEqual(len([e for e in task._flight.events if e['event'] == 'W_down']), 1)

    def test_deadline_and_formal_s_share_completion_feedback_and_cooldown(self):
        clock, _, task, _, executor = self.simulation()
        start = clock.now
        executor.apply(intent(hold_w=True, max_hold_seconds=.4, brake_at_deadline=True), start, 'measured')
        clock.sleep(.45)
        self.assertIsNone(executor.last_brake_completed_at)
        self.assertFalse(executor.apply(intent(brake_s=True), clock.now, 'measured'))
        clock.sleep(.08)
        completed = executor.last_brake_completed_at
        self.assertAlmostEqual(completed, start + .4 + BRAKE_SECONDS)
        before = clock.now
        self.assertFalse(executor.apply(intent(brake_s=True), clock.now, 'measured'))
        self.assertEqual(clock.now, before)
        self.assertEqual(len([e for e in task._flight.events if e['event'] == 'S_tap']), 1)
        clock.sleep(completed + executor.brake_cooldown - clock.now)
        self.assertTrue(executor.apply(intent(brake_s=True), clock.now, 'measured'))
        self.assertAlmostEqual(executor.last_brake_completed_at, completed + executor.brake_cooldown + BRAKE_SECONDS)

    def test_formal_s_cooldown_also_blocks_deadline_s(self):
        clock, _, task, _, executor = self.simulation()
        executor.apply(intent(brake_s=True), clock.now, 'measured')
        executor.apply(intent(hold_w=True, max_hold_seconds=.4, brake_at_deadline=True), clock.now, 'measured')
        clock.sleep(.6)
        self.assertEqual(len([e for e in task._flight.events if e['event'] == 'S_tap']), 1)
        self.assertTrue(any(e['event'] == 'brake_rejected' for e in executor.brake_events))

    def test_continuous_w_uses_input_heartbeat_not_remaining_measurement_age(self):
        clock, _, task, _, executor = self.simulation()
        start = clock.now
        executor.apply(intent(hold_w=True), start, 'measured')
        clock.sleep(1.)
        self.assertEqual(task._flight.direction_held, 'W')
        clock.sleep(1.)
        self.assertIsNone(task._flight.direction_held)
        self.assertAlmostEqual(executor.timed_releases[0], start + task._flight.HEARTBEAT_SECONDS)

    def test_old_measurement_cannot_create_new_authorization(self):
        clock, _, task, _, executor = self.simulation()
        executor.apply(intent(hold_w=True), clock.now-.8, 'measured')
        self.assertIsNone(task._flight.direction_held)

    def test_s_pulse_cost_is_real_and_never_rotates_role(self):
        clock, physics, task, _, executor = self.simulation()
        executor.apply(intent(hold_w=True), clock.now, 'measured')
        clock.sleep(.4)
        before, role = clock.now, physics.character
        executor.apply(intent(brake_s=True), clock.now, 'measured')
        self.assertAlmostEqual(clock.now - before, BRAKE_SECONDS)
        self.assertEqual(physics.character, role)
        self.assertEqual(physics.velocity, 0.)
        self.assertEqual(task._flight.events[-1]['event'], 'S_tap')

    def test_capture_and_truth_cadence_and_seed_are_fixed(self):
        first = self.simulation(PROFILES['slow_holdout'])
        second = self.simulation(PROFILES['slow_holdout'])
        for sim in (first, second):
            sim[0].sleep(1.)
        self.assertEqual([(f.position, f.character, f.dropped) for f in first[3].frames],
                         [(f.position, f.character, f.dropped) for f in second[3].frames])
        self.assertTrue(all(abs(b - a - CAPTURE_CADENCE) < 1e-8
                            for a, b in zip(first[3].stamps, first[3].stamps[1:])))
        self.assertTrue(all(abs(b['t'] - a['t'] - TRUTH_INTERVAL) < 1e-8
                            for a, b in zip(first[3].truth, first[3].truth[1:])))
        self.assertEqual(FRAME_AGE, .08)

    def test_virtual_reference_capture_cannot_skip_original_waypoint(self):
        from src.map.camera_feedback_control import Intent

        def virtual_capture(state, observation, reference, config):
            return state, Intent(0., 0., False, False, 0., 'TRACK', 'virtual_capture',
                                 geometric_captured=True, turn_acquired=True)

        with patch('src.map.camera_feedback_control.step', virtual_capture):
            result = run_case(SCENARIOS['corner90'], PROFILES['clean'])
        self.assertEqual(result['arrivals'], [])
        self.assertTrue(all(record['cursor'] == 1 for record in result['observations']))
        self.assertFalse(any(record['geometric_captured'] for record in result['observations']))
        self.assertFalse(result['metrics']['passed'])

    def test_original_capture_is_recorded_even_if_virtual_reference_flag_is_false(self):
        from src.map.camera_feedback_control import Intent

        def acquired(state, observation, reference, config):
            return state, Intent(0., 0., False, False, 0., 'TRACK', 'acquired',
                                 geometric_captured=False, turn_acquired=True)

        scenario = Scenario('original_capture', ((0., 0.), (2., 0.), (120., 0.)))
        with patch('src.map.camera_feedback_control.step', acquired):
            result = run_case(scenario, PROFILES['clean'])
        self.assertEqual(len(result['arrivals']), 1)
        self.assertEqual(result['arrivals'][0]['cursor'], 1)
        self.assertEqual((result['arrivals'][0]['x'], result['arrivals'][0]['y']), (0., 0.))
        self.assertFalse(result['metrics']['passed'])

    def test_clean_straight_smoke_records_only_historical_observations(self):
        result = run_case(SCENARIOS['straight_offset'], PROFILES['clean'])
        self.assertTrue(result['observations'])
        for record in result['observations']:
            self.assertGreaterEqual(record['now'] - record['captured_at'], .1 - 1e-8)
            observed = record['observation']
            self.assertEqual(observed['velocity_captured_at'], record['fit'].get('effective_velocity_at'))
            self.assertEqual(observed['velocity_window_started_at'], record['fit'].get('velocity_window_started_at'))
            self.assertEqual(observed['position_error'], 0.)
        self.assertEqual(result['source_hashes'], result['source_hashes_after'])
        self.assertIn('not_game_calibrated', result['physics_evidence'])
        self.assertTrue(result['metrics']['gates']['straight_peak'], result['metrics'])
        self.assertTrue(result['metrics']['gates']['straight_p95'], result['metrics'])


if __name__ == '__main__':
    unittest.main()
