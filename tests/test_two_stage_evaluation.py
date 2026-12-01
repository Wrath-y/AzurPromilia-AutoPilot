"""两阶段离线评估的合成轨迹和质量门；不读取用户航线或执行真实输入。"""
import argparse
import unittest
from copy import deepcopy
from unittest.mock import patch

from src.autopilot import sim
from tools.check_two_stage_turns import (
    add_config_arguments, compare, config_overrides, leg_metrics, non_regression, phase_metrics,
)


class TwoStageEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.route = [dict(x=x, y=y) for x, y in ((-200., 0.), (0., 0.), (0., 200.), (200., 200.))]
        self.metrics = dict(status='complete', elapsed_s=100., straight_p95_m=1.,
                            straight_max_m=2., corner_max_m=3., passed=3, skipped=0,
                            anchors=0, ordered=True, length_ratio=1.1)
        self.legs = dict(adjacent_max_m={'1': 1., '2': 2., '3': 3.},
                         outgoing_max_m={'1': 1., '2': 2., '3': 3.})
        self.events = [dict(event='two_stage_enter', cursor=2, at=1.),
                       dict(event='two_stage_hold_start', cursor=2, at=1.2),
                       dict(event='two_stage_end', cursor=2, at=2.2,
                            reached=True, reason='arrow_aligned')]

    def result(self, *, trajectory=None, events=None, metrics=None):
        return sim.SimResult(
            profile='synthetic', status='complete', elapsed=100.,
            passed=[dict(cursor=cursor, kind='minimap_navigation_arrival') for cursor in (1, 2, 3)],
            trajectory=([(0., -200., 0., 1, 'cruise', 0., 0.),
                         (1.2, -40., 0., 2, 'pivot', 0., 0.),
                         (2.2, -20., 4., 2, 'cruise', 0., 0.),
                         (3., 0., 200., 3, 'cruise', 0., 0.)]
                        if trajectory is None else trajectory),
            events=[] if events is None else events,
            metrics=dict(self.metrics if metrics is None else metrics))

    def phase_result(self):
        # 真值在当前出段左侧；ex/ey 故意远离真值，禁止误用估计坐标统计偏差。
        samples = ((.9, -160., 0., 2), (1.2, -40., 0., 2), (2.2, -20., 4., 2),
                   (2.4, -6., 40., 2), (2.5, 100., 500., 3), (3.19, -2., 60., 2),
                   (3.2, -4., 80., 2), (3.4, -8., 100., 2), (3.8, 500., 400., 3))
        return self.result(trajectory=[(t, x, y, cursor, 'cruise', 9999., 9999.)
                                       for t, x, y, cursor in samples])

    def test_leg_metrics_separate_adjacent_path_and_outgoing_segment(self):
        result = self.result(trajectory=[(0., -40., 0., 2, 'pivot', 9999., 9999.),
                                         (1., -20., 4., 2, 'cruise', 9999., 9999.)])
        self.assertEqual(leg_metrics(result, self.route, 2.),
                         dict(adjacent_max_m={'2': 2.}, outgoing_max_m={'2': 20.}))

    def test_phase_metrics_use_truth_cursor_and_hold_fine_after_boundaries(self):
        rows = phase_metrics(self.phase_result(), self.route, 2., self.events, 1.)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['cursor'], 2)
        self.assertTrue(row['reached'])
        self.assertEqual(row['reason'], 'arrow_aligned')
        self.assertEqual(row['hold'], dict(samples=2, start_at=1.2, end_at=2.2,
                                           outgoing_max_m=20., adjacent_max_m=2.))
        self.assertEqual(row['fine'], dict(samples=2, start_at=2.4, end_at=3.19,
                                           outgoing_max_m=3., adjacent_max_m=3.))
        self.assertEqual(row['after'], dict(samples=2, start_at=3.2, end_at=3.4,
                                            outgoing_max_m=4., adjacent_max_m=4.))

    def test_failed_hold_has_no_fine_stage(self):
        events = deepcopy(self.events)
        events[-1].update(reached=False, reason='hold_distance_limit')
        row = phase_metrics(self.phase_result(), self.route, 2., events, 1.)[0]
        self.assertFalse(row['reached'])
        self.assertEqual(row['reason'], 'hold_distance_limit')
        self.assertIsNone(row['fine'])
        self.assertEqual(row['hold']['samples'], 2)
        self.assertEqual(row['after']['samples'], 4)
        self.assertEqual(row['after']['start_at'], 2.4)

    def test_missing_phase_events_remain_unmeasured(self):
        result = self.phase_result()
        self.assertEqual(phase_metrics(result, self.route, 2., [], 1.), [])
        for events, reason in ((self.events[:1], 'hold_not_started'),
                               (self.events[:2], 'missing_end_event')):
            with self.subTest(reason=reason):
                row = phase_metrics(result, self.route, 2., events, 1.)[0]
                self.assertEqual(row['reason'], reason)
                for stage in ('hold', 'fine', 'after'):
                    self.assertIsNone(row[stage])
                self.assertFalse(row.get('reached', False))

    def test_zero_fine_duration_assigns_post_hold_samples_to_after(self):
        row = phase_metrics(self.phase_result(), self.route, 2., self.events, 0.)[0]
        self.assertIsNone(row['fine'])
        self.assertEqual(row['after']['samples'], 4)
        self.assertEqual(row['after']['start_at'], 2.4)
        self.assertEqual(row['hold']['end_at'], 2.2)

    def test_untriggered_identical_quality_is_labeled_without_intervention(self):
        quality = non_regression(self.metrics, self.metrics, self.legs, self.legs, [])
        self.assertTrue(quality['passed'])
        self.assertEqual(quality['failures'], [])
        self.assertEqual(quality['intervention'], 'not_triggered')
        self.assertEqual(quality['target_cursors'], [])
        self.assertIsNone(quality['split'])
        self.assertFalse(quality['time_is_quality_gate'])
        self.assertEqual(quality['elapsed_delta_s'], 0.)

    def test_faster_completion_cannot_hide_global_quality_regressions(self):
        cases = (('status', 'timeout', 'completion_regressed'),
                 ('skipped', 1, 'skipped_increased'), ('anchors', 1, 'anchors_increased'),
                 ('ordered', False, 'order_regressed'), ('passed', 2, 'fewer_passed_records'),
                 ('straight_p95_m', 2., 'straight_p95_m_increased'),
                 ('straight_max_m', 3., 'straight_max_m_increased'),
                 ('corner_max_m', 4., 'corner_max_m_increased'))
        for key, value, failure in cases:
            with self.subTest(metric=key):
                after = dict(self.metrics, elapsed_s=50.)
                after[key] = value
                quality = non_regression(self.metrics, after, self.legs, self.legs, [2])
                self.assertFalse(quality['passed'])
                self.assertIn(failure, quality['failures'])
                self.assertEqual(quality['elapsed_delta_s'], -50.)
        for elapsed in (50., 150.):
            with self.subTest(elapsed=elapsed):
                quality = non_regression(self.metrics, dict(self.metrics, elapsed_s=elapsed),
                                         self.legs, self.legs, [2])
                self.assertTrue(quality['passed'])
                self.assertFalse(quality['time_is_quality_gate'])

    def test_leg_regressions_distinguish_target_following_and_preceding(self):
        after = deepcopy(self.legs)
        after['adjacent_max_m'].update({'1': 1.5, '2': 2.5, '3': 3.5})
        after['outgoing_max_m']['3'] = 4.
        quality = non_regression(self.metrics, dict(self.metrics, elapsed_s=50.),
                                 self.legs, after, [2, 2])
        self.assertFalse(quality['passed'])
        self.assertEqual(quality['target_cursors'], [2])
        self.assertEqual(quality['intervention'], 'entered')
        self.assertCountEqual(quality['failures'], ['adjacent_max_m_increased', 'outgoing_max_m_increased'])
        self.assertEqual(quality['split']['adjacent_max_m'],
                         dict(preceding={'1': .5}, target={'2': .5}, following={'3': .5}))
        self.assertEqual(quality['split']['outgoing_max_m'],
                         dict(preceding={}, target={}, following={'3': 1.}))

    def test_adjacent_improvement_cannot_hide_outgoing_regression(self):
        after = deepcopy(self.legs)
        after['adjacent_max_m']['2'] = 1.
        after['outgoing_max_m']['2'] = 4.
        quality = non_regression(self.metrics, self.metrics, self.legs, after, [2])
        self.assertFalse(quality['passed'])
        self.assertEqual(quality['failures'], ['outgoing_max_m_increased'])
        self.assertEqual(quality['increased_legs_m']['adjacent_max_m'], {})
        self.assertEqual(quality['split']['outgoing_max_m']['target'], {'2': 2.})

    def test_missing_following_leg_is_not_treated_as_zero_error(self):
        for metric in ('adjacent_max_m', 'outgoing_max_m'):
            with self.subTest(metric=metric):
                after = deepcopy(self.legs)
                del after[metric]['3']
                quality = non_regression(self.metrics, self.metrics, self.legs, after, [2])
                self.assertFalse(quality['passed'])
                self.assertEqual(quality['missing_legs'][metric], ['3'])
                self.assertIn(metric + '_missing_legs', quality['failures'])

    def test_quality_tolerance_applies_to_global_and_per_leg_errors(self):
        for delta, passed in ((.005, True), (.02, False)):
            with self.subTest(delta=delta):
                metrics = dict(self.metrics, straight_p95_m=1. + delta)
                legs = deepcopy(self.legs)
                legs['adjacent_max_m']['2'] += delta
                legs['outgoing_max_m']['3'] += delta
                quality = non_regression(self.metrics, metrics, self.legs, legs, [2], epsilon=.01)
                self.assertEqual(quality['passed'], passed)
                self.assertEqual(quality['epsilon_m'], .01)

    def test_ablation_arguments_keep_defaults_and_accept_explicit_zero_fine(self):
        parser = argparse.ArgumentParser()
        add_config_arguments(parser)
        self.assertEqual(config_overrides(parser.parse_args([])), {})
        args = parser.parse_args(['--fine-seconds', '0', '--fine-yaw-rate-deg-s', '0',
                                  '--pivot-hold-min-s', '.1', '--pivot-hold-max-s', '.5',
                                  '--pivot-hold-travel-m', '6'])
        self.assertEqual(config_overrides(args), dict(fine_seconds=0., fine_yaw_rate_deg_s=0.,
                                                     pivot_hold_min_s=.1, pivot_hold_max_s=.5,
                                                     pivot_hold_travel_m=6.))

    def test_ablation_rejects_invalid_windows_and_nonfinite_values(self):
        cases = [dict(fine_seconds=-1.), dict(fine_seconds=float('nan')),
                 dict(fine_yaw_rate_deg_s=float('inf')), dict(pivot_hold_min_s=-1.),
                 dict(pivot_hold_max_s=0.), dict(pivot_hold_travel_m=0.),
                 dict(pivot_hold_min_s=2.), dict(pivot_hold_min_s=1., pivot_hold_max_s=.5)]
        for values in cases:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    config_overrides(argparse.Namespace(**values))

    def test_compare_reports_unfinished_intervention_as_quality_failure(self):
        before = self.result()
        after = self.result(events=self.events[:2])
        with patch.object(sim, 'run_sim', side_effect=[before, after]):
            row = compare(self.route, 2., sim.PROFILES['nominal'], None, {})
        self.assertEqual(row['quality']['intervention'], 'entered')
        self.assertFalse(row['quality']['passed'])
        self.assertTrue(row['quality']['failures'])
        self.assertEqual(row['phases'][0]['reason'], 'missing_end_event')
        self.assertIsNone(row['phases'][0]['hold'])

    def test_compare_rejects_hold_events_without_truth_samples(self):
        cases = ([], [(1.2, -40., 0., 1, 'pivot', 0., 0.),
                      (2.4, -20., 4., 2, 'cruise', 0., 0.)])
        for trajectory in cases:
            with self.subTest(trajectory=trajectory):
                before = self.result(trajectory=trajectory)
                after = self.result(trajectory=trajectory, events=self.events)
                with patch.object(sim, 'run_sim', side_effect=[before, after]):
                    row = compare(self.route, 2., sim.PROFILES['nominal'], None, {})
                self.assertEqual(row['phases'][0]['reason'], 'arrow_aligned')
                self.assertIsNone(row['phases'][0]['hold'])
                self.assertFalse(row['quality']['passed'])
                self.assertEqual(row['quality']['failures'], ['intervention_evidence_incomplete'])

    def test_compare_applies_ablation_only_to_candidate_and_reports_configuration(self):
        with patch.object(sim, 'run_sim', side_effect=[self.result(), self.result()]) as run:
            row = compare(self.route, 2., sim.PROFILES['nominal'], None, {},
                          overrides=dict(fine_seconds=0., fine_yaw_rate_deg_s=20.))
        baseline, candidate = run.call_args_list
        self.assertNotIn('brain_cfg', baseline.kwargs)
        self.assertTrue(candidate.kwargs['brain_cfg'].two_stage_enabled)
        self.assertEqual(candidate.kwargs['brain_cfg'].fine_seconds, 0.)
        self.assertEqual(row['config']['fine_seconds'], 0.)
        self.assertEqual(row['config']['fine_yaw_rate_deg_s'], 20.)
        self.assertEqual(row['quality']['intervention'], 'not_triggered')
        self.assertTrue(row['quality']['passed'])
        self.assertEqual(row['phases'], [])


if __name__ == '__main__':
    unittest.main()
