"""审查发现的尺度串源/范围外竞争反例；合成对应不充位置真值。"""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.autopilot.scale_geometry import SimilarityBudget, bounded_similarity
from src.autopilot.scale_profile import ScaleProfile


class FrozenClock:
    def perf_counter(self):
        return 0.


class ScaleReviewRegressions(unittest.TestCase):
    def setUp(self):
        self.center = np.array((83.5, 83.))
        self.position = np.array((210., 300.))
        angles = np.arange(16)*2.*np.pi/16
        self.ring = self.center+55*np.column_stack((np.cos(angles), np.sin(angles)))
        self.grid = np.array([(x, y) for x in (20, 40, 60, 105, 125, 145)
                              for y in (25, 60, 100, 140)], float)

    def geometry(self, q, t, *, budget=SimilarityBudget(), clock=None):
        return bounded_similarity(q, t, self.center, scale_range=(1.07, 1.078),
            rotation_limit_deg=1., prior_px=self.position, search_radius_px=40.,
            budget=budget, clock=FrozenClock() if clock is None else clock)

    def observe(self, profile, q, t, stamp, *, anchor=None):
        # 冻结计时仅隔离10ms机器负载；超时行为另有显式反例，不调生产门。
        with mock.patch('src.autopilot.scale_profile.time.perf_counter', return_value=0.):
            return profile.observe(q, t, stamp, identity='review-a', legacy_accepted=True,
                legacy_position_px=self.position if anchor is None else anchor,
                center=self.center)

    def test_legacy_flag_cannot_calibrate_another_positions_larger_model(self):
        local = np.array([(x, y) for x in (30, 34) for y in (30, 34, 38, 42)], float)
        q = np.vstack((local, self.grid))
        t = np.vstack((local+(200., 300.), self.grid*1.09+(600., 700.)))
        # 复现旧平移8票/第二簇3票可接受，但这不是独立GT。
        votes = t-q+self.center
        distances = np.linalg.norm(votes[:, None]-votes[None], axis=2)
        best = int(np.argmax((distances <= 3.).sum(axis=1)))
        anchor = np.median(votes[distances[best] <= 3.], axis=0)
        inliers = int((np.linalg.norm(votes-anchor, axis=1) <= 3.).sum())
        rest = votes[np.linalg.norm(votes-anchor, axis=1) > 12.]
        second = int((np.linalg.norm(rest[:, None]-rest[None], axis=2) <= 3.).sum(axis=1).max())
        self.assertEqual((inliers, second), (8, 3))
        self.assertGreaterEqual(inliers, 2*second+2)
        profile = ScaleProfile('review-a')
        for stamp in (0., .5, 1.):
            self.assertFalse(self.observe(profile, q, t, stamp, anchor=anchor))
        self.assertIsNone(profile.bounds(1., identity='review-a'))

    def test_strong_model_outside_narrow_profile_is_still_competition(self):
        angles = np.arange(16)*2.*np.pi/16+.09
        other = self.center+40*np.column_stack((np.cos(angles), np.sin(angles)))
        q = np.vstack((self.ring, other))
        t = np.vstack(((self.ring-self.center)*1.074+self.position,
                       (other-self.center)*1.13+self.position+(20., 0.)))
        result = self.geometry(q, t)
        self.assertFalse(result['accepted'], result)
        self.assertEqual(result['reason'], 'competing_model')
        self.assertGreaterEqual(result['second'], 12)
        self.assertIsNone(result['position'])
        self.assertFalse(result['absolute_verified'])

    def test_strong_new_scale_invalidates_previously_available_profile(self):
        profile = ScaleProfile('review-a')
        original = (self.grid-self.center)*1.074+self.position
        for stamp in (0., .5, 1.):
            self.assertTrue(self.observe(profile, self.grid, original, stamp))
        before = profile.bounds(1., identity='review-a')
        self.assertIsNotNone(before)
        self.assertFalse(before['absolute_verified'])
        # 同中心、空间充分且低残差，排除“只是换位置”导致的拒绝。
        changed = (self.grid-self.center)*1.20+self.position
        self.assertFalse(self.observe(profile, self.grid, changed, 2.))
        self.assertIsNone(profile.bounds(2., identity='review-a'))

    def test_profile_expired_observation_does_not_append_calibration(self):
        profile = ScaleProfile('review-a')
        target = (self.grid-self.center)*1.074+self.position
        with mock.patch('src.autopilot.scale_profile.time.perf_counter', side_effect=[0., .011]):
            accepted = profile.observe(self.grid, target, 0., identity='review-a',
                legacy_accepted=True, legacy_position_px=self.position, center=self.center)
        self.assertFalse(accepted)
        for stamp in (.5, 1.):
            self.assertTrue(self.observe(profile, self.grid, target, stamp))
        # 若超时样本被写入，这里已有三个跨1秒样本并错误地可用。
        self.assertIsNone(profile.bounds(1., identity='review-a'))

    def test_geometry_work_budgets_reject_without_published_position(self):
        target = (self.ring-self.center)*1.074+self.position
        q = np.tile(self.ring, (7, 1))
        result = self.geometry(q, np.tile(target, (7, 1)))
        self.assertEqual(result['reason'], 'match_budget')
        self.assertFalse(result['accepted'])
        self.assertIsNone(result['position'])
        result = self.geometry(self.ring, target,
                               budget=replace(SimilarityBudget(), max_models=1))
        self.assertLessEqual(result['models'], 1)
        with self.assertRaises(ValueError):
            self.geometry(self.ring, target, budget=replace(SimilarityBudget(), max_models=0))

        class ExpiredClock:
            def __init__(self):
                self.calls = 0
            def perf_counter(self):
                self.calls += 1
                return 0. if self.calls == 1 else .021

        result = self.geometry(self.ring, target, clock=ExpiredClock())
        self.assertEqual(result['reason'], 'time_budget')
        self.assertFalse(result['accepted'])
        self.assertIsNone(result['position'])

    def test_budget_expiry_at_finish_revokes_even_completed_geometry(self):
        target = (self.ring-self.center)*1.074+self.position
        # 一个假设只需起始/循环/收尾三次计时；精修完成后超时也不能发布。
        clock = mock.Mock()
        clock.perf_counter.side_effect = [0., 0., .021]
        result = self.geometry(self.ring, target, clock=clock,
                               budget=replace(SimilarityBudget(), max_models=1))
        self.assertFalse(result['accepted'], result)
        self.assertEqual(result['reason'], 'time_budget')
        self.assertIsNone(result['position'])


if __name__ == '__main__':
    unittest.main()
