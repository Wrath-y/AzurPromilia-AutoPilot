"""固定原生锚 → 当前小地图的离线合成测量，无游戏输入。"""

import unittest
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np

from src.autopilot.anchored_terrain import AnchoredTerrainMatcher
from src.autopilot.localizer import Fix


class AnchoredTerrainTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8263)
        raw = rng.integers(40, 190, (420, 420), dtype=np.uint8)
        self.terrain = cv2.GaussianBlur(raw, (0, 0), .75)
        self.matcher = AnchoredTerrainMatcher(.5, 3.2, 32.)

    def roi(self, dx, dy, *, side=167, terrain=None):
        terrain = self.terrain if terrain is None else terrain
        half = side // 2
        x, y = 195 + dx, 195 + dy
        gray = terrain[y-half:y+half+1, x-half:x+half+1]
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.circle(image, (half, half), 12, (255, 255, 255), -1)
        cv2.circle(image, (half - 48, half + 13), 6, (5, 10, 250), -1)
        return image

    @staticmethod
    def source(dx, dy, stamp):
        return Fix((600. + 2. * dx, -900. - 2. * dy), 5., stamp, inliers=9, second=2, accepted=True)

    def seed(self, *, terrain=None, offset=0.):
        self.matcher.remember(self.roi(0, 0, terrain=terrain), self.source(0, 0, 10.))
        self.matcher.remember(self.roi(1, 4, terrain=terrain), self.source(1 + offset, 4, 10.25))

    def test_direct_world_position_from_two_native_frames(self):
        self.seed()
        query = self.roi(3, 15, side=193)
        before = query.copy()
        fix = self.matcher.match(query, 11., (617., -939.), 32.)
        self.assertIsNotNone(fix)
        self.assertEqual(fix.position, (606., -930.))
        self.assertTrue(fix.accepted)
        self.assertEqual(fix.captured_at, 11.)
        self.assertEqual(fix.backend, 'anchored_terrain')
        self.assertGreater(fix.sigma, 5.)
        np.testing.assert_array_equal(query, before)
        self.matcher.remember(query, fix)
        self.assertIsNone(self.matcher.match(self.roi(3, 22), 14.01, (606., -944.), 32.))
        self.matcher.clear()
        self.assertIsNone(self.matcher.match(query, 11.1, fix.position, 32.))

    def test_preparation_does_not_register_or_reprocess_unconfirmed_frames(self):
        self.seed()
        query = self.roi(3, 15)
        expected = self.matcher.match(query, 11., (617., -939.), 32.)
        split = AnchoredTerrainMatcher(.5, 3.2, 32.)
        image = self.roi(0, 0)
        first = split.prepare(image)
        second = split.prepare(self.roi(1, 4))
        image[:] = 0
        self.assertEqual(split.anchor_times, ())
        fix = self.source(0, 0, 10.)
        with patch('src.autopilot.anchored_terrain._layers', side_effect=AssertionError('重复计算')):
            split.remember_prepared(None, fix)
            split.remember_prepared(first, replace(fix, accepted=False))
            self.assertEqual(split.anchor_times, ())
            split.remember_prepared(first, fix)
            split.remember_prepared(first, self.source(1, 4, 10.25))
            self.assertEqual(split.anchor_times, (10.,))
            split.remember_prepared(second, self.source(1, 4, 10.25))
        self.assertEqual(split.anchor_times, (10., 10.25))
        measured = split.match(query, 11., (617., -939.), 32.)
        self.assertEqual(replace(measured, elapsed=0.), replace(expected, elapsed=0.))

    def test_requires_distinct_accepted_source_exposures(self):
        source = self.source(1, 4, 10.25)
        for bad in (replace(source, accepted=False), replace(source, backend='dense_dog_pyramid'),
                    replace(source, reason='scale_profile_retry'), replace(source, inliers=5),
                    replace(source, second=8), replace(source, sigma=float('nan')),
                    replace(source, captured_at=10.), replace(source, captured_at=9.),
                    replace(source, captured_at=12.)):
            with self.subTest(bad=bad):
                self.matcher.clear()
                self.matcher.remember(self.roi(0, 0), self.source(0, 0, 10.))
                self.matcher.remember(self.roi(1, 4), bad)
                self.assertIsNone(self.matcher.match(self.roi(3, 15), 12.5, (606., -930.), 32.))
        self.matcher.clear()
        self.matcher.remember(self.roi(0, 0), self.source(0, 0, 10.))
        self.matcher.remember(self.roi(0, 0), source)
        self.assertIsNone(self.matcher.match(self.roi(3, 15), 11., (606., -930.), 32.))

    def test_rejects_ambiguous_terrain_and_overlays(self):
        y, x = np.indices(self.terrain.shape)
        single_side = self.terrain.copy()
        single_side[:, 188:] = 115
        periodic = (110 + 32*np.sin(x*np.pi/4) + 32*np.cos(y*np.pi/4)).astype(np.uint8)
        for terrain in (np.full_like(self.terrain, 115), single_side, periodic):
            with self.subTest(mean=float(terrain.mean())):
                self.matcher.clear()
                self.seed(terrain=terrain)
                self.assertIsNone(self.matcher.match(self.roi(3, 15, terrain=terrain), 11., (606., -930.), 32.))

    def test_rejects_bad_time_geometry_and_disagreeing_sources(self):
        self.seed()
        query = self.roi(3, 15)
        for stamp, prior, radius in ((10.25, (606., -930.), 32.), (14.1, (606., -930.), 32.),
                                     (11., (640., -899.), 19.), (11., (606., -930.), 600.),
                                     (11., (float('inf'), 0.), 32.)):
            with self.subTest(stamp=stamp, prior=prior, radius=radius):
                self.assertIsNone(self.matcher.match(query, stamp, prior, radius))
        self.assertIsNone(self.matcher.match(self.roi(45, 40), 10.35, (690., -980.), 32.))
        self.matcher.clear()
        self.seed(offset=4.)
        self.assertIsNone(self.matcher.match(query, 11., (606., -930.), 32.))


if __name__ == '__main__':
    unittest.main()
