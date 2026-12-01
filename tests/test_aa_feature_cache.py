"""缓存必须保持完整候选顺序/精度，不能改变BF竞争者或复用Fix。"""
from dataclasses import asdict
import unittest

import cv2
import numpy as np

from src.autopilot.aa_feature_cache import FeatureCachedSiftLocalizer
from src.autopilot.geometry import MinimapRoi
from src.autopilot.localizer import CorridorImage, SiftCorridorLocalizer, _Tile


class FeatureCacheTests(unittest.TestCase):
    def models(self, **options):
        corridor = CorridorImage(np.zeros((768, 768, 3), np.uint8), .5, -100., 300.)
        base = SiftCorridorLocalizer(corridor)
        cached = FeatureCachedSiftLocalizer(corridor, **options)
        for ty in range(2):
            for tx in range(2):
                dtype = np.float32 if (tx, ty) == (0, 0) else np.float64
                pts = np.array([[tx * 384 + 10., ty * 384 + 10.],
                                [tx * 384 + 100., ty * 384 + 100.],
                                [tx * 384 + 383., ty * 384 + 383.]], dtype=dtype)
                desc = np.full((3, 128), tx + ty * 2, np.float32)
                for model in (base, cached):
                    model._tiles[tx, ty] = _Tile(pts.copy(), desc.copy())
        return base, cached

    def assert_arrays_equal(self, base, cached, bounds):
        expected, actual = base._gather(*bounds), cached._gather(*bounds)
        for left, right in zip(expected, actual):
            self.assertEqual(left.dtype, right.dtype)
            self.assertEqual(left.shape, right.shape)
            self.assertEqual(left.tobytes(), right.tobytes())
        return actual

    def test_moving_boundary_and_mixed_dtype_keep_original_candidates(self):
        base, cached = self.models()
        windows = [(-20., -30., 767., 767.), (10., 10., 450., 450.),
                   (10.00001, 9.9, 450., 450.), (100.00001, 100., 450., 450.),
                   (384., 384., 767., 767.), (390., 390., 390., 500.),
                   (390., 390., 392., 392.), (900., 900., 1000., 1000.)]
        for bounds in windows:
            with self.subTest(bounds=bounds):
                self.assert_arrays_equal(base, cached, bounds)
        self.assertGreater(cached.cache_stats().get('hits', 0), 0)

    def test_reuse_cannot_be_modified_through_returned_arrays(self):
        base, cached = self.models()
        bounds = (0., 0., 700., 700.)
        points, desc = self.assert_arrays_equal(base, cached, bounds)
        points[:] = -123.
        desc[:] = -456.
        self.assert_arrays_equal(base, cached, bounds)
        self.assertTrue(cached.last_diagnostics['cache_hit'])
        self.assertFalse(cached._tiles[0, 0].points.flags.writeable)
        self.assertFalse(cached._cache[3].flags.writeable)

    def test_tile_replacement_and_array_replacement_invalidate(self):
        base, cached = self.models()
        bounds = (0., 0., 700., 700.)
        self.assert_arrays_equal(base, cached, bounds)
        for model in (base, cached):
            del model._tiles[0, 0]
            model._tiles[0, 0] = _Tile(np.array([[30., 40.]], np.float64),
                                      np.full((1, 128), 77., np.float32))
        self.assert_arrays_equal(base, cached, bounds)
        self.assertFalse(cached.last_diagnostics['cache_hit'])
        for model in (base, cached):
            model._tiles[0, 0].descriptors = np.full((1, 128), 99., np.float32)
        self.assert_arrays_equal(base, cached, bounds)
        self.assertFalse(cached.last_diagnostics['cache_hit'])

    def test_missing_tile_rebuild_and_explicit_clear_drop_old_cache(self):
        base, cached = self.models()
        bounds = (0., 0., 700., 700.)
        self.assert_arrays_equal(base, cached, bounds)
        for model in (base, cached):
            del model._tiles[0, 0]
        self.assert_arrays_equal(base, cached, bounds)
        self.assertFalse(cached.last_diagnostics['cache_hit'])
        cached.clear_cache()
        self.assertEqual(cached.cache_stats()['bytes'], 0)
        self.assert_arrays_equal(base, cached, bounds)
        self.assertFalse(cached.last_diagnostics['cache_hit'])

    def test_budget_falls_back_without_dropping_candidates(self):
        base, cached = self.models(cache_bytes=1)
        self.assert_arrays_equal(base, cached, (0., 0., 700., 700.))
        self.assertEqual(cached.last_diagnostics['cache_reason'], 'cache_budget_bypass')
        self.assertEqual(cached.cache_stats()['bytes'], 0)
        self.assertEqual(cached.cache_stats()['budget_bypasses'], 1)
        _, disabled = self.models(cache_enabled=False)
        self.assert_arrays_equal(base, disabled, (0., 0., 700., 700.))
        self.assertEqual(disabled.cache_stats()['bytes'], 0)

    def test_instances_and_empty_tiles_do_not_leak_features(self):
        base, cached = self.models()
        self.assert_arrays_equal(base, cached, (0., 0., 700., 700.))
        _, other = self.models()
        self.assertEqual(other.cache_stats()['bytes'], 0)
        for model in (base, cached):
            for key in model._tiles:
                model._tiles[key] = _Tile(np.zeros((0, 2), np.float32),
                                          np.zeros((0, 128), np.float32))
        self.assert_arrays_equal(base, cached, (0., 0., 700., 700.))
        self.assertEqual(cached.cache_stats()['bytes'], 0)

    def test_real_sift_fix_fields_equal_and_source_time_is_not_cached(self):
        cv2.setNumThreads(1)
        image = np.random.default_rng(41).integers(0, 256, (384, 384, 3), dtype=np.uint8)
        corridor = CorridorImage(image, 1., 0., 384.)
        base = SiftCorridorLocalizer(corridor)
        cached = FeatureCachedSiftLocalizer(corridor)
        roi = MinimapRoi(image[90:257, 90:257], (83.5, 83.), 1.)
        for stamp in (10., 11.):
            results = []
            for model in (base, cached):
                row = asdict(model.locate_roi(roi, stamp, prior=(173.5, 211.), search_radius=60.))
                row.pop('elapsed')
                results.append(row)
            self.assertEqual(results[0], results[1])
            self.assertTrue(results[1]['accepted'])
            self.assertEqual(results[1]['captured_at'], stamp)
        self.assertTrue(cached.last_diagnostics['cache_hit'])
        blank = MinimapRoi(np.zeros((167, 167, 3), np.uint8), (83.5, 83.), 1.)
        result = cached.locate_roi(blank, 12., prior=(173.5, 211.), search_radius=60.)
        self.assertFalse(result.accepted)
        self.assertEqual(result.captured_at, 12.)
        self.assertIsNone(cached.last_diagnostics['cache_hit'])
        self.assertEqual(cached.last_diagnostics['cache_reason'], 'gather_not_requested')


if __name__ == '__main__':
    unittest.main()
