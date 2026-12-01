"""相似几何的已知中心/尺度反例，不把拟合门视为绝对定位真值。"""
from dataclasses import replace
import json
import math
import unittest

import numpy as np

from src.autopilot.scale_geometry import SimilarityBudget, bounded_similarity


class ScaleGeometryTests(unittest.TestCase):
    def setUp(self):
        self.center = np.array((83.5, 83.))
        angles = np.arange(16)*2.*np.pi/16
        self.q = self.center+np.column_stack((np.cos(angles)*55, np.sin(angles)*55))
        self.position = np.array((210., 300.))
        self.budget = replace(SimilarityBudget(), max_seconds=.1)

    def solve(self, q=None, t=None, **options):
        q = self.q if q is None else q
        t = self.position+(q-self.center)*1.074 if t is None else t
        return bounded_similarity(q, t, self.center, scale_range=options.pop('scale_range', (1.05, 1.09)),
            rotation_limit_deg=options.pop('rotation_limit_deg', 1.), prior_px=self.position,
            search_radius_px=30., budget=options.pop('budget', self.budget), **options)

    def test_known_scale_center_and_spatial_validation(self):
        result = self.solve()
        self.assertTrue(result['accepted'], result)
        self.assertFalse(result['absolute_verified'])
        np.testing.assert_allclose(result['position'], self.position, atol=1e-8)
        self.assertAlmostEqual(result['scale'], 1.074)
        self.assertLess(max(result['held_out_rms_px']), 1e-8)
        json.dumps(result, allow_nan=False)

    def test_rotation_uses_scaled_rotated_center(self):
        angle = math.radians(.6)
        matrix = 1.074*np.array(((math.cos(angle), -math.sin(angle)),
                                 (math.sin(angle), math.cos(angle))))
        target = (self.q-self.center)@matrix.T+self.position
        result = self.solve(t=target)
        self.assertTrue(result['accepted'], result)
        np.testing.assert_allclose(result['position'], self.position, atol=1e-8)
        self.assertAlmostEqual(result['rotation_deg'], .6)

    def test_independent_fixed_transform_only_fits_translation_on_held_out_points(self):
        fixed = np.eye(2)*1.074
        result = self.solve(fixed_transform=fixed)
        self.assertTrue(result['accepted'], result)
        np.testing.assert_allclose(result['position'], self.position, atol=1e-8)
        self.assertAlmostEqual(result['scale'], 1.074)
        self.assertFalse(self.solve(fixed_transform=np.eye(2)*1.2)['accepted'])

    def test_wrong_scale_rotation_and_shear_do_not_pass(self):
        for matrix in (np.eye(2)*1.15, np.array(((1.074, .2), (0., 1.074))),
                       1.074*np.array(((.99, -.14), (.14, .99)))):
            with self.subTest(matrix=matrix):
                result = self.solve(t=(self.q-self.center)@matrix.T+self.position)
                self.assertFalse(result['accepted'], result)

    def test_duplicate_both_endpoints_and_collinear_support_fail(self):
        for q in (np.repeat(self.q[:1], 16, axis=0),
                  np.column_stack((np.linspace(15, 150, 16), np.full(16, 60.)))):
            result = self.solve(q=q)
            self.assertFalse(result['accepted'], result)
        self.assertFalse(self.solve(t=np.repeat(self.position[None], 16, axis=0))['accepted'])

    def test_competing_translations_and_scale_models_fail(self):
        t = self.position+(self.q-self.center)*1.074
        t[8:] += (15., 0.)
        self.assertEqual(self.solve(t=t)['reason'], 'competing_model')
        # 相同中心但不同尺度在分离空间上竞争，同样不能只挑票最多者。
        q = np.vstack((self.q[:8], self.q[8:]))
        t = np.vstack((self.position+(q[:8]-self.center)*1.02,
                       self.position+(q[8:]-self.center)*1.11))
        self.assertFalse(self.solve(q=q, t=t, scale_range=(1.02, 1.11))['accepted'])

    def test_outliers_do_not_move_known_center(self):
        t = self.position+(self.q-self.center)*1.074
        t[-2:] += (22., -17.)
        result = self.solve(t=t)
        self.assertTrue(result['accepted'], result)
        np.testing.assert_allclose(result['position'], self.position, atol=1e-8)
        self.assertEqual(result['inliers'], 14)

    def test_bad_geometry_and_budget_are_fail_closed(self):
        self.assertFalse(self.solve(q=np.full_like(self.q, np.nan))['accepted'])
        self.assertEqual(self.solve(q=np.tile(self.q, (7, 1)))['reason'], 'match_budget')
        with self.assertRaises(ValueError):
            self.solve(scale_range=(.8, 1.2))
        with self.assertRaises(ValueError):
            self.solve(budget=replace(self.budget, max_models=0))
        class Clock:
            def __init__(self): self.t = 0.
            def perf_counter(self):
                self.t += .11
                return self.t
        self.assertEqual(self.solve(clock=Clock())['reason'], 'time_budget')


if __name__ == '__main__':
    unittest.main()
