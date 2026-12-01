"""水域候选只影子：不触碰游戏、旧接受坐标或固定环/面积门。"""
from dataclasses import replace
import json
import unittest
from unittest import mock

import cv2
import numpy as np

from src.autopilot.geometry import MinimapRoi
from src.autopilot.icon_mask import build_bounded_structural_candidate, build_icon_query_mask
from tests.test_autopilot_icon_mask import (
    CENTER, POINTS, background, blue_terrain_scene, fixed_ring, frame_with_roi, localizer,
)


class BoundedCandidateTests(unittest.TestCase):
    def test_all_blue_unrecognized_is_not_a_safe_ring_retry(self):
        image = blue_terrain_scene()
        image[:] = image[30, 30]
        ring = fixed_ring()
        coarse = build_icon_query_mask(image, ring)
        result, diagnostic = build_bounded_structural_candidate(image, ring, coarse)
        self.assertFalse(diagnostic['eligible'])
        self.assertEqual(diagnostic['reason'], 'no_bounded_blue_terrain')
        np.testing.assert_array_equal(result, coarse)

    def test_limited_reject_and_unresolved_structure_fail_closed(self):
        ring, image = fixed_ring(), blue_terrain_scene()
        coarse = build_icon_query_mask(image, ring)
        for evidence in ({'reject_query': True, 'limited': []},
                         {'reject_query': False, 'limited': ['local_pixel_budget']},
                         {'reject_query': False, 'limited': [],
                          'rejections': [{'reason': 'structure_not_supported'}]}):
            with self.subTest(evidence=evidence), mock.patch(
                    'src.autopilot.aa_icon_mask.build_structural_mask', return_value=(ring, evidence)):
                result, diagnostic = build_bounded_structural_candidate(image, ring, coarse)
                self.assertFalse(diagnostic['eligible'])
                np.testing.assert_array_equal(result, coarse)

    def test_candidate_is_bounded_and_never_relaxes_half_ring(self):
        ring, image = fixed_ring(), blue_terrain_scene()
        from src.autopilot.icon_mask import recover_blue_terrain_query_mask
        coarse = build_icon_query_mask(image, ring)
        legacy, _ = recover_blue_terrain_query_mask(image, ring, coarse)
        original_image, original_legacy = image.copy(), legacy.copy()
        result, diagnostic = build_bounded_structural_candidate(image, ring, legacy)
        yy, xx = np.ogrid[:167, :167]
        beyond = (xx-CENTER[0])**2+(yy-CENTER[1])**2 > 68**2
        self.assertLessEqual(np.count_nonzero((result > 0) & (legacy == 0)), 512)
        np.testing.assert_array_equal(result[beyond], legacy[beyond])
        np.testing.assert_array_equal(result[ring == 0], 0)
        self.assertEqual(result[48, 68], 0)
        self.assertEqual(result[128, 83], 0)
        np.testing.assert_array_equal(image, original_image)
        np.testing.assert_array_equal(legacy, original_legacy)
        if diagnostic['eligible']:
            self.assertGreaterEqual(np.count_nonzero(result), .5*np.count_nonzero(ring))
        result, diagnostic = build_bounded_structural_candidate(image, ring, np.zeros_like(ring))
        self.assertFalse(diagnostic['eligible'])
        self.assertEqual(diagnostic['reason'], 'query_mask_too_small')
        json.dumps(diagnostic, allow_nan=False)


class StructuralShadowTests(unittest.TestCase):
    def test_default_disabled_and_accepted_path_never_calls_new_builder(self):
        frame = frame_with_roi(background())
        with mock.patch('src.autopilot.localizer.build_bounded_structural_candidate',
                        side_effect=AssertionError('原接受不执行结构候选')):
            plain = localizer(icon_mask_enabled=True)
            shadow = localizer(icon_mask_enabled=True, structural_retry_shadow=True)
            a, b = plain.locate(frame, 1.), shadow.locate(frame, 1.)
            self.assertTrue(a.accepted)
            self.assertEqual(replace(a, elapsed=0.), replace(b, elapsed=0.))
            np.testing.assert_array_equal(plain._sift.calls[0][1], shadow._sift.calls[0][1])
            self.assertEqual(shadow.last_query_mask['candidate']['reason'], 'legacy_accepted_unchanged')
        self.assertEqual(plain.last_query_mask['candidate']['reason'], 'disabled')

    def test_reject_without_bounded_prior_does_not_search_or_extract_again(self):
        loc = localizer(icon_mask_enabled=True, structural_retry_shadow=True)
        loc._sift.points = ()
        fix = loc.locate(frame_with_roi(background()), 1.)
        self.assertEqual(fix.reason, 'few_query_keypoints')
        self.assertEqual(loc.last_query_mask['candidate']['reason'], 'bounded_prior_required')
        self.assertEqual(len(loc._sift.calls), 1)
        loc._gather.assert_not_called()

    def probe(self, points=POINTS, offsets=None, *, radius=20.):
        loc = localizer(icon_mask_enabled=True, structural_retry_shadow=True)
        points = np.asarray(points, np.float32)
        if offsets is None:
            offsets = np.zeros_like(points)
        target = points-np.asarray(CENTER)+(128., 128.)+offsets
        keypoints = [cv2.KeyPoint(float(x), float(y), 3.) for x, y in points]
        loc._sift = mock.Mock()
        loc._sift.detectAndCompute.return_value = (keypoints, np.zeros((len(points), 128), np.float32))
        loc._matcher = mock.Mock()
        loc._matcher.knnMatch.return_value = [[cv2.DMatch(i, i, 1.),
                                              cv2.DMatch(i, (i+1) % len(points), 10.)]
                                             for i in range(len(points))]
        diagnostic = {}
        with mock.patch('src.autopilot.localizer.build_bounded_structural_candidate',
                        return_value=(loc._mask.copy(), {'eligible': True})), \
                mock.patch('time.perf_counter', return_value=1.):
            loc._structural_shadow(MinimapRoi(background(), CENTER, 1.), (128., 128.),
                                   radius, loc._mask, [(target, np.zeros((len(points), 128), np.float32))],
                                   diagnostic)
        loc._gather.assert_not_called()
        loc._sift.detectAndCompute.assert_called_once()
        return diagnostic

    def test_spread_unique_translation_passes_quality_but_not_publication(self):
        diagnostic = self.probe()
        self.assertTrue(diagnostic['quality_passed'])
        self.assertEqual(diagnostic['position'], [128., 128.])
        self.assertEqual(diagnostic['reason'], 'shadow_only_unvalidated_accuracy')
        self.assertEqual(diagnostic['matches'], len(POINTS))
        json.dumps(diagnostic, allow_nan=False)

    def test_duplicate_query_or_collinear_support_is_not_independent_evidence(self):
        diagnostic = self.probe(points=[POINTS[0]]*12)
        self.assertEqual(diagnostic['unique_matches'], 1)
        self.assertEqual(diagnostic['reason'], 'few_independent_reachable_matches')
        diagnostic = self.probe(points=[(x, 50) for x in range(20, 141, 10)])
        self.assertEqual(diagnostic['reason'], 'query_support_degenerate')

    def test_original_competing_cluster_gate_is_required(self):
        offsets = np.zeros((12, 2))
        offsets[6:, 0] = 15.
        diagnostic = self.probe(offsets=offsets)
        self.assertEqual(diagnostic['inliers'], 6)
        self.assertEqual(diagnostic['second'], 6)
        self.assertEqual(diagnostic['reason'], 'ambiguous')

    def test_prior_filter_keeps_query_and_target_statistics_in_sync(self):
        points = [(20., y) for y in range(20, 141, 10)]+list(POINTS)
        offsets = np.zeros((len(points), 2))
        offsets[:13, 0] = 100.
        diagnostic = self.probe(points=points, offsets=offsets)
        self.assertEqual(diagnostic['matches'], len(POINTS))
        self.assertEqual(diagnostic['reason'], 'shadow_only_unvalidated_accuracy')
        self.assertGreater(diagnostic['hull_area_px2'], 400.)

    def test_translation_residual_and_prior_reachability_are_required(self):
        offsets = np.zeros((12, 2))
        angles = np.arange(10)*2.*np.pi/10.
        offsets[2:] = 2.*np.column_stack((np.cos(angles), np.sin(angles)))
        self.assertEqual(self.probe(offsets=offsets)['reason'], 'translation_residual')
        offsets[:] = (21., 0.)
        self.assertEqual(self.probe(offsets=offsets)['reason'], 'prior_unreachable')

    def test_candidate_query_and_time_budget_stop_before_reference_match(self):
        loc = localizer(icon_mask_enabled=True, structural_retry_shadow=True)
        roi = MinimapRoi(background(), CENTER, 1.)
        loc._sift = mock.Mock()
        keys = [cv2.KeyPoint(40., 40., 3.)]*257
        loc._sift.detectAndCompute.return_value = (keys, np.zeros((257,128), np.float32))
        with mock.patch('src.autopilot.localizer.build_bounded_structural_candidate',
                        return_value=(loc._mask.copy(), {'eligible': True})), \
                mock.patch('time.perf_counter', return_value=1.):
            diagnostic = {}
            loc._structural_shadow(roi, (128.,128.), 20., loc._mask, [], diagnostic)
        self.assertEqual(diagnostic['reason'], 'query_or_time_budget')
        loc._gather.assert_not_called()
        loc._matcher.knnMatch.assert_not_called()
        loc._sift.reset_mock()
        with mock.patch('src.autopilot.localizer.build_bounded_structural_candidate',
                        return_value=(loc._mask.copy(), {'eligible': True})), \
                mock.patch('time.perf_counter', side_effect=[1.,1.05,1.06]):
            diagnostic = {}
            loc._structural_shadow(roi, (128.,128.), 20., loc._mask, [], diagnostic)
        self.assertEqual(diagnostic['reason'], 'time_budget')
        loc._sift.detectAndCompute.assert_not_called()

    def test_legacy_structure_limit_does_not_retry_candidate(self):
        image = blue_terrain_scene()
        loc = localizer(icon_mask_enabled=True, structural_retry_shadow=True)
        with mock.patch('src.autopilot.aa_icon_mask.build_structural_mask',
                        return_value=(loc._mask.copy(), {'reject_query': False,
                                                        'limited': ['candidate_budget']})), \
                mock.patch('src.autopilot.localizer.build_bounded_structural_candidate') as candidate:
            fix = loc.locate(frame_with_roi(image), 1., prior=(128.,128.), search_radius=20.)
        self.assertEqual(fix.reason, 'query_mask_too_small')
        self.assertEqual(loc.last_query_mask['candidate']['reason'], 'legacy_structure_rejected_or_limited')
        candidate.assert_not_called()
        self.assertEqual(loc._sift.calls, [])

    def test_wrapper_preserves_rejected_fix_even_when_shadow_quality_passes(self):
        loc = localizer(icon_mask_enabled=True, structural_retry_shadow=True)
        from src.autopilot.localizer import Fix
        original = Fix((10., 20.), 3., 1., accepted=False, reason='ambiguous', elapsed=.25)
        def reject(*args, mask_sink, **kwargs):
            loc.last_query_mask = {}
            mask_sink.append(loc._mask)
            return original
        with mock.patch.object(loc, '_locate_legacy_roi', side_effect=reject), \
                mock.patch.object(loc, '_structural_shadow') as candidate:
            result = loc.locate(frame_with_roi(background()), 1., prior=(128., 128.), search_radius=20.)
        self.assertIs(result, original)
        candidate.assert_called_once()
        self.assertFalse(loc.last_query_mask['candidate']['published'])


if __name__ == '__main__':
    unittest.main()
