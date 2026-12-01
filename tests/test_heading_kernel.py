"""批量二值匹配与旧相关评分对照；原始标签/拒识门不放宽。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import unittest

import cv2
import numpy as np

from src.image.character_heading import SilhouetteHeading
from src.image.detection_assets import read_image
from src.image.heading_kernel import MAX_KERNEL_BYTES, PackedSilhouettes
from tests.test_character_heading import embed, reference

ROOT = Path(__file__).resolve().parents[1]


class PackedHeadingKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = SilhouetteHeading(reference())
        cls.kernel = PackedSilhouettes(cls.matcher._regions((65, 65), 4.))

    def compare_result(self, a, b):
        self.assertEqual(a.heading, b.heading)
        self.assertEqual(a.center, b.center)
        self.assertEqual(a.method, b.method)
        self.assertEqual(a.reason, b.reason)
        self.assertEqual(a.foreground_pixels, b.foreground_pixels)
        self.assertAlmostEqual(a.score, b.score, delta=2e-6)
        self.assertAlmostEqual(a.direction_margin, b.direction_margin, delta=3e-6)

    def test_binary_candidates_match_independent_reference_counts(self):
        rng = np.random.default_rng(4829)
        for probability in (.03, .20, .65):
            foreground = (rng.random((65, 65)) < probability).astype(np.float32)
            values = self.kernel.match(foreground)
            near = cv2.dilate(foreground, np.ones((3, 3), np.uint8))
            for i, (t, s, _, mass, x0, y0, x1, y1, allowed) in enumerate(self.matcher._regions((65, 65), 4.)):
                th, tw = t.shape
                local = foreground[y0:y1+th, x0:x1+tw]
                overlap = cv2.matchTemplate(local, t, cv2.TM_CCORR)
                integral = cv2.integral(local)
                sums = integral[th:, tw:]-integral[:-th, tw:]-integral[th:, :-tw]+integral[:-th, :-tw]
                recall = (.65*overlap+.35*cv2.matchTemplate(near[y0:y1+th, x0:x1+tw], t, cv2.TM_CCORR))/mass
                precision = (.65*overlap+.35*cv2.matchTemplate(local, s, cv2.TM_CCORR))/np.maximum(sums, 1.)
                scores = 2*recall*precision/np.maximum(recall+precision, 1e-6)
                scores[~allowed] = -1.
                self.assertAlmostEqual(float(values.scores[i]), min(1., float(scores.max())), delta=2e-6)

    def test_fixture_outputs_keep_acceptance_angle_center_and_score(self):
        matcher = self.matcher
        for name in ('201_yellow_130', '207_green_110', '201_yellow_removed'):
            crop = read_image(ROOT/f'tests/fixtures/character_heading/{name}.png')
            actual = matcher.match(crop, source='minimap_arrow')
            with patch.object(matcher, '_match_foreground', wraps=matcher._match_foreground_reference):
                expected = matcher.match(crop, source='minimap_arrow')
            self.compare_result(actual, expected)

    def test_binary_random_and_near_threshold_inputs_preserve_gate(self):
        rng = np.random.default_rng(1437)
        matcher = self.matcher
        for _ in range(8):
            foreground = (rng.random((65, 65)) < .1).astype(np.float32)
            expected = matcher._match_foreground_reference(foreground, center_tolerance=4., source='mini', method='test')
            actual = matcher._match_foreground(foreground, center_tolerance=4., source='mini', method='test')
            self.compare_result(actual, expected)
        foreground = (embed(reference()).sum(axis=2) > 0).astype(np.float32)
        original = matcher.min_score
        try:
            matcher.min_score = 1.
            with patch.object(matcher, '_match_foreground_reference', wraps=matcher._match_foreground_reference) as fallback:
                matcher._match_foreground(foreground, center_tolerance=4., source='mini', method='test')
            self.assertEqual(fallback.call_count, 1)
        finally:
            matcher.min_score = original

    def test_fractional_input_keeps_original_correlation_path(self):
        foreground = np.zeros((65, 65), np.float32)
        foreground[20:40, 20:40] = .5
        matcher = self.matcher
        with patch.object(matcher, '_match_foreground_reference', wraps=matcher._match_foreground_reference) as fallback:
            actual = matcher._match_foreground(foreground, center_tolerance=4., source='mini', method='fractional')
        self.assertEqual(fallback.call_count, 1)
        self.assertEqual(actual.diagnostics['backend'], 'reference')
        with self.assertRaises(ValueError):
            self.kernel.match(foreground)

    def test_compiled_cache_is_read_only_and_within_declared_bound(self):
        self.assertLessEqual(self.kernel.nbytes, MAX_KERNEL_BYTES)
        for array in (self.kernel.templates, self.kernel.supports, self.kernel.boxes,
                      self.kernel.centers, self.kernel.masses):
            self.assertFalse(array.flags.writeable)
        with self.assertRaises(ValueError):
            PackedSilhouettes(self.matcher._regions((65, 65), 4.), max_bytes=64)

    def test_diagnostics_report_each_gate_without_promoting_rejected_candidate(self):
        crop = read_image(ROOT/'tests/fixtures/character_heading/201_yellow_removed.png')
        result = self.matcher.match(crop, source='minimap_arrow')
        self.assertIsNone(result.heading)
        self.assertEqual(result.diagnostics['failed_gate'], 'highlight_unconfirmed')
        self.assertEqual(set(result.diagnostics['layers']), {'v220', 'v235', 'full'})
        self.assertEqual(result.diagnostics['layers']['v220']['failed_gate'], 'foreground_pixels')
        self.assertFalse(result.diagnostics['layers']['full']['accepted'])
        self.assertIn('candidate_heading', result.diagnostics['layers']['full'])
        copied = result.to_dict()
        copied['diagnostics']['layers']['full']['failed_gate'] = 'mutated'
        self.assertNotEqual(result.diagnostics['layers']['full']['failed_gate'], 'mutated')

    def test_concurrent_cache_shapes_remain_bounded_and_never_change_templates(self):
        matcher = SilhouetteHeading(reference())
        for template, support, _, _ in matcher.bank:
            self.assertFalse(template.flags.writeable)
            self.assertFalse(support.flags.writeable)
        def match(size):
            crop = embed(reference(), size=size)
            foreground = (crop.sum(axis=2) > 0).astype(np.float32)
            return matcher._match_foreground(foreground, center_tolerance=4., source='mini', method='thread')
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(match, (63, 65, 67, 65, 63, 67)))
        self.assertTrue(all(result.heading == 270. for result in results))
        self.assertLessEqual(len(matcher._packed_regions), 2)
        self.assertLessEqual(len(matcher._search_regions), 4)

    def test_empty_foreground_skips_compilation(self):
        matcher = SilhouetteHeading(reference())
        result = matcher._match_foreground(np.zeros((65, 65), np.float32),
                                           center_tolerance=4., source='mini', method='blank')
        self.assertIsNone(result.heading)
        self.assertFalse(matcher._packed_regions)


if __name__ == '__main__':
    unittest.main()
