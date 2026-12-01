"""原接受帧的短期尺度约束：隔离来源、时间和未校验候选。"""
import unittest
from unittest import mock

import numpy as np

from src.autopilot.scale_profile import ScaleProfile


class ScaleProfileTests(unittest.TestCase):
    def setUp(self):
        self.profile = ScaleProfile('map-route-roi-a')
        self.q = np.array([(x, y) for x in (20, 40, 60, 105, 125, 145)
                           for y in (25, 60, 100, 140)], float)
        self.t = self.q*1.074+(150., 220.)

    def observe(self, stamp, **kw):
        with mock.patch('src.autopilot.scale_profile.time.perf_counter', return_value=0.):
            return self.profile.observe(self.q, self.t, stamp,
                identity=kw.get('identity', 'map-route-roi-a'), legacy_accepted=kw.get('accepted', True),
                legacy_position_px=kw.get('position', (np.array((83.5, 83.))*1.074+(150., 220.))))

    def bounds(self, stamp):
        return self.profile.bounds(stamp, identity='map-route-roi-a')

    def test_requires_distinct_legacy_sources_and_span(self):
        self.assertFalse(self.observe(0., accepted=False))
        self.assertTrue(self.observe(0.))
        self.assertIsNone(self.bounds(0.))
        self.assertFalse(self.observe(0.))
        self.assertTrue(self.observe(.5))
        self.assertIsNone(self.bounds(.5))
        self.assertTrue(self.observe(1.))
        result = self.bounds(1.)
        self.assertFalse(result['absolute_verified'])
        self.assertAlmostEqual(result['scale_median'], 1.074)
        self.assertLessEqual(result['scale_range'][1]-result['scale_range'][0], .02)
        self.assertEqual(result['sample_count'], 3)

    def test_wrong_identity_stale_and_future_do_not_authorize(self):
        for stamp in (0., .5, 1.): self.observe(stamp)
        self.assertIsNone(self.profile.bounds(1., identity='other-map'))
        self.assertIsNone(self.bounds(.9))
        self.assertIsNone(self.bounds(13.01))
        self.assertFalse(self.observe(2., identity='other-map'))
        self.assertFalse(self.observe(float('nan')))

    def test_spatial_holdout_detects_mixed_scale_and_no_support(self):
        self.t[self.q[:, 0] > 80] += (15., 0.)
        self.assertFalse(self.observe(0.))
        self.q[:] = (20., 20.)
        self.assertFalse(self.observe(1.))

    def test_large_rotation_scale_and_unstable_profile_fail(self):
        self.t = self.q*1.2
        self.assertFalse(self.observe(0.))
        for stamp, scale in ((1., 1.05), (1.5, 1.074), (2., 1.09)):
            self.t = self.q*scale
            self.assertTrue(self.observe(stamp, position=np.array((83.5, 83.))*scale))
        self.assertIsNone(self.bounds(2.))


if __name__ == '__main__':
    unittest.main()
