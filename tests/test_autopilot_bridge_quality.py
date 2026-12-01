"""VO 来源/预算仅离线诊断；不调用输入、捕获器或用户运行数据。"""
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from src.autopilot.brain import Brain, BrainConfig
from src.autopilot.estimator import EstimatorConfig, NavEstimator, PositionFilter
from src.autopilot.guidance import GuidanceConfig
from src.autopilot.runner import AutopilotPatrolRunner
from src.autopilot.localizer import Fix
from src.autopilot.odometry import MinimapOdometry, OdometryReading


class OdometryProvenanceTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)

    def frame(self, shift=0, flat=False):
        patch = np.random.default_rng(17).integers(25, 220, (161, 161, 3), dtype=np.uint8)
        if flat:
            patch.fill(100)
        patch = cv2.warpAffine(patch, np.float32([[1, 0, shift], [0, 1, 0]]), (161, 161))
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[43:204, 64:225] = patch
        return frame

    def test_interval_identity_overlap_and_reused_key_are_not_independent(self):
        odo = MinimapOdometry(.5, min_interval=0.)
        self.assertIsNone(odo.update(self.frame(), 0.))
        a = odo.update(self.frame(-3), .4)
        b = odo.update(self.frame(-5), .6)
        self.assertTrue(a.accepted and b.accepted)
        self.assertEqual((a.source_start, a.source_end), (0., .4))
        self.assertAlmostEqual(a.captured_at, .2)
        self.assertEqual(a.key_id, b.key_id)
        self.assertNotEqual(a.frame_id, b.frame_id)
        self.assertEqual((a.key_uses, b.key_uses), (1, 2))
        self.assertAlmostEqual(b.overlap_seconds, .4)
        self.assertGreater(min(b.texture_rms), 1.)
        self.assertFalse(b.to_dict()['independent_camera_evidence'])
        self.assertEqual(b.to_dict()['quality_mode'], 'diagnostics_only')
        self.assertIsNone(odo.update(self.frame(), .6))
        self.assertIsNone(odo.update(self.frame(), .5))
        odo.reset()
        odo.update(self.frame(), 2.)
        c = odo.update(self.frame(-3), 2.5)
        self.assertGreater(c.key_id, b.frame_id)
        self.assertEqual(c.overlap_seconds, 0.)

    def test_flat_texture_stays_untrusted_not_fake_quality(self):
        odo = MinimapOdometry(.5)
        odo.update(self.frame(flat=True), 0.)
        reading = odo.update(self.frame(flat=True), .55)
        self.assertFalse(reading.accepted)
        self.assertLess(max(reading.texture_rms), 1e-4)
        self.assertEqual(reading.texture_fraction, (0., 0.))

    def test_prediction_residual_is_diagnostic_not_independent_evidence(self):
        odo = MinimapOdometry(.5)
        odo.update(self.frame(), 0.)
        reading = odo.update(self.frame(-4), .5, predicted_velocity=(16., 0.))
        self.assertTrue(reading.search_limited)
        self.assertLess(reading.prediction_residual_px, 1.)


class BridgeBudgetTests(unittest.TestCase):
    def estimator(self):
        return NavEstimator(EstimatorConfig(units=1., speed=9.), (0., 0.), 1., 0., camera_yaw=0.)

    def reading(self, start=0., end=.5, velocity=(0., 0.), **kwargs):
        reading = OdometryReading((start+end)*.5, end-start, (0., 0.), velocity,
            .1, .8, 20., False, True, source_start=start, source_end=end,
            key_id=1, frame_id=int(end*100)+2, key_uses=1,
            texture_rms=(12., 12.), texture_fraction=(.7, .7))
        return replace(reading, **kwargs)

    def test_vo_does_not_refresh_absolute_fix_or_create_arrival_evidence(self):
        est = self.estimator()
        est.advance(.5)
        self.assertTrue(est.observe_odometry(self.reading()))
        snapshot = est.bridge_quality()
        self.assertEqual(est.state().last_fix_at, 0.)
        self.assertFalse(est.recent_fixes)
        self.assertEqual(snapshot['absolute_age_s'], .5)
        self.assertTrue(snapshot['vo_continuous'])
        self.assertFalse(snapshot['control_enabled'])
        self.assertFalse(snapshot['quality_verified'])
        self.assertTrue(snapshot['last_odometry']['fused'])
        self.assertFalse(snapshot['independent_camera_evidence'])

    def test_gap_resume_new_key_arrow_and_hold_do_not_buy_absolute_budget(self):
        est = self.estimator()
        est.advance(.5)
        est.observe_odometry(self.reading())
        self.assertTrue(est.bridge_quality(1.7)['vo_continuous'])
        self.assertFalse(est.bridge_quality(1.7001)['vo_continuous'])
        before = est.bridge_quality()
        est.break_odometry_continuity('navigation_resume')
        self.assertFalse(est.bridge_quality()['vo_continuous'])
        est.observe_arrow(SimpleNamespace(accepted=True, heading=0., sigma_deg=2.), .6)
        est.on_hold(True, .7)
        est.advance(2.)
        est.observe_odometry(self.reading(1.5, 2., key_id=90))
        after = est.bridge_quality()
        self.assertEqual(after['last_trusted_absolute_at'], before['last_trusted_absolute_at'])
        self.assertEqual(after['absolute_age_s'], 2.)
        self.assertGreater(after['conservative_drift_m'], before['conservative_drift_m'])
        self.assertFalse(est.recent_fixes)

    def test_fusion_rejection_missing_provenance_and_quality_rejection_are_visible(self):
        est = self.estimator()
        est.advance(.5)
        self.assertFalse(est.observe_odometry(self.reading(velocity=(1e6, 0.))))
        snapshot = est.bridge_quality()
        self.assertEqual(snapshot['last_odometry']['fusion_reason'], 'gate')
        self.assertFalse(snapshot['vo_continuous'])
        self.assertTrue(est.observe_odometry(self.reading(source_start=None)))
        self.assertFalse(est.bridge_quality()['last_odometry']['provenance_valid'])
        self.assertFalse(est.bridge_quality()['vo_continuous'])
        est.observe_odometry(self.reading(accepted=False, reason='psr'))
        self.assertEqual(est.bridge_quality()['last_odometry']['fusion_reason'], 'psr')

    def test_optional_diagnostic_failure_never_changes_fusion_or_throws(self):
        def fail_serialization():
            raise ValueError('synthetic diagnostic serialization failure')
        for extra in ({'dt': None}, {'source_start': 0., 'source_end': .5},
                      {'to_dict': fail_serialization}):
            with self.subTest(extra=list(extra)):
                est = self.estimator()
                est.advance(.5)
                reading = SimpleNamespace(captured_at=.25, velocity=(0., 0.), sigma=.1,
                    speed=0., accepted=True, **extra)
                self.assertTrue(est.observe_odometry(reading))
                diagnostic = est.bridge_quality()
                self.assertIn('diagnostic_error', diagnostic['last_odometry'])
                self.assertFalse(diagnostic['vo_continuous'])
                self.assertEqual(est.state().last_fix_at, 0.)
                from src.autopilot.recorder import jsonable
                __import__('json').dumps(jsonable(diagnostic), allow_nan=False)

    def test_sigma_contraction_never_contracts_independent_motion_budget(self):
        est = self.estimator()
        est.pos.latest.x[2:] = (5., 0.)
        est.advance(.5)
        first = est.bridge_quality()
        est.pos.latest.P[:2, :2] = np.eye(2)*1e-12
        est.pos.latest.x[2:] = (-5., 0.)
        est.advance(1.)
        second = est.bridge_quality()
        self.assertGreater(second['distance_since_absolute_m'], first['distance_since_absolute_m'])
        self.assertGreater(second['conservative_drift_m'], first['conservative_drift_m'])
        self.assertGreater(second['conservative_drift_m'], est.state().position_sigma)
        self.assertGreater(second['distance_since_absolute_m'], math.dist(est.state().position, (0., 0.)))
        est.advance(10.01)
        self.assertFalse(est.bridge_quality()['within_original_age_limit'])
        self.assertFalse(est.bridge_quality()['within_original_drift_limit'])

    def test_delayed_real_fix_rebases_at_capture_not_consumption_time(self):
        est = self.estimator()
        for t in (.5, 1., 1.5, 2.):
            est.advance(t)
        self.assertTrue(est.observe_fix(Fix((0., 0.), 1., 1., accepted=True)))
        snapshot = est.bridge_quality()
        self.assertEqual(snapshot['last_trusted_absolute_at'], 1.)
        self.assertEqual(snapshot['absolute_age_s'], 1.)
        self.assertGreater(snapshot['motion_envelope_m'], 0.)
        self.assertEqual(est.state().last_fix_at, 1.)
        est.hold_in_place(2., 3.)
        self.assertEqual(est.bridge_quality()['last_trusted_absolute_at'], 1.)

    def test_bridge_rejected_candidates_cannot_reset_or_renew_budget(self):
        est = self.estimator()
        for stamp in (.1, .2, .3):
            est.advance(stamp)
            self.assertFalse(est.observe_fix(Fix((1000., 0.), 1., stamp, accepted=True), allow_reset=False))
        self.assertEqual(est.state().last_fix_at, 0.)
        self.assertEqual(est.bridge_quality()['last_trusted_absolute_at'], 0.)
        self.assertFalse(est.recent_fixes)
        self.assertFalse(est.pos._rejected)
        self.assertFalse(any(e['event'] == 'position_reset' for e in est.drain_events()))
        # 显式禁止 reset 也不能为下一次普通候选留下两票。
        self.assertFalse(est.observe_fix(Fix((1000., 0.), 1., .4, accepted=True)))

    def test_original_lost_limits_ignore_vo_and_diagnostic_budget(self):
        est = self.estimator()
        brain = Brain([SimpleNamespace(xy=(100., 0.))], BrainConfig(), GuidanceConfig(units=1.))
        est.on_hold(True, 0.)
        est.advance(10.01)
        est.observe_odometry(self.reading(9.5, 10.01))
        self.assertTrue(brain._lost(10.01, est.state()))
        self.assertEqual(est.state().last_fix_at, 0.)
        fresh = replace(est.state(), holding=False, last_fix_at=10., position_sigma=25.01)
        self.assertTrue(brain._lost(10.01, fresh))
        self.assertEqual((brain.cfg.lost_fix_age_s, brain.cfg.lost_sigma_m), (10., 25.))

    def test_report_is_one_snapshot_not_a_control_or_per_frame_history(self):
        est = self.estimator()
        est.advance(.5)
        runner = AutopilotPatrolRunner.__new__(AutopilotPatrolRunner)
        runner.est = est
        runner.auto_report = {}
        runner.localizer = SimpleNamespace(last_query_mask={'candidate': {'quality_passed': False,
            'reason': 'legacy_accepted_unchanged'}}, last_water_diagnostics={'wrong_source': True})
        runner._query_mask_diagnostics = None
        runner.brain = SimpleNamespace(phase='cruise')
        runner.cursor = runner._reanchors = 0
        runner.act = SimpleNamespace(stats={})
        worker = SimpleNamespace(completed=0, dropped=0)
        runner.pipeline = SimpleNamespace(slow=worker, fix=worker)
        runner.recorder = None
        runner._sync_report(est.state())
        snapshot = runner.auto_report['bridge_quality']
        self.assertFalse(snapshot['control_enabled'])
        self.assertEqual(snapshot['localizer_diagnostics'], {'quality_passed': False,
            'reason': 'legacy_accepted_unchanged'})
        runner.localizer = SimpleNamespace()
        est.advance(2.)
        runner._sync_report(est.state())
        self.assertIsNot(snapshot, runner.auto_report['bridge_quality'])
        self.assertIsNone(runner.auto_report['bridge_quality']['localizer_diagnostics'])
        self.assertEqual(runner.auto_report['bridge_quality']['absolute_age_s'], 2.)
        self.assertTrue(runner.auto_report['bridge_quality']['absolute_missing_or_stale'])

    def test_normal_three_rejection_reset_is_preserved(self):
        pos = PositionFilter(EstimatorConfig(units=1.), (0., 0.), 1., 0.)
        results = [pos.observe_position((1000., 0.), 1., t) for t in (.1, .2, .3)]
        self.assertEqual([result[0] for result in results], [False, False, True])
        self.assertEqual(results[-1][2], 'reset')
        self.assertEqual(pos.last_fix_at, .3)


if __name__ == '__main__':
    unittest.main()
