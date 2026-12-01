"""N3 显式 ROI、SIFT 资格、真实 cv2 合成地形与失败反例；仅离线调用。"""
import importlib.util
import json
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src.autopilot.aa_localizer import AALayeredConfig, AALayeredLocalizer, AAPatchLocalizer
from src.autopilot.geometry import MinimapRoi, crop_minimap
from src.autopilot.localizer import BACKENDS, CorridorImage, Fix, SiftCorridorLocalizer
from test_autopilot_icon_mask import frame_with_roi, localizer as mock_sift
from test_minimap_structure import base


STAMP = 123.456


def scene(image=None):
    return CorridorImage(base() if image is None else image, 1., -256., 256.)


def roi_at(corridor, xy=(256.5, 256.), side=167):
    center = (side/2., (side-1)/2.)
    # 与生产小地图的像素中心约定一致，非整像素平移只在此做一次双线性采样。
    matrix = np.array([[1., 0., xy[0]-center[0]], [0., 1., xy[1]-center[1]]])
    image = cv2.warpAffine(corridor.image, matrix, (side, side),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return MinimapRoi(image, center, 1.)


def qualified(corridor, xy=(256.5, 256.), **options):
    values = dict(position=corridor.to_world(*xy), sigma=3.25, captured_at=STAMP,
                  inliers=12, second=1, matches=15, keypoints=40, accepted=True)
    values.update(options)
    return Fix(**values)


class RoiContractTests(unittest.TestCase):
    def test_base_extraction_keeps_frame_and_roi_results_identical(self):
        image = base()[:167, :167].copy()
        frame = frame_with_roi(image)
        for options in ({}, {"icon_mask_enabled": True}):
            loc = mock_sift(**options)
            with mock.patch("time.perf_counter", return_value=42.):
                a = loc.locate(frame, STAMP)
                b = loc.locate_roi(crop_minimap(frame, 83), STAMP)
                invalid = loc.locate(None, STAMP)
                invalid_roi = loc.locate_roi(None, STAMP)
            self.assertEqual(a.to_dict(), b.to_dict())
            self.assertEqual(invalid.to_dict(), invalid_roi.to_dict())
            self.assertEqual(loc.last_query_mask["valid_pixels"], 0)

    def test_base_extraction_matches_preserved_baseline_when_available(self):
        path = ROOT / "out/offline-modules-20261112/baseline/aa_localizer/localizer.py"
        if not path.is_file():
            self.skipTest("本机恢复副本不随仓库分发")
        name = "src.autopilot._n3_baseline_test"
        spec = importlib.util.spec_from_file_location(name, path)
        baseline = importlib.util.module_from_spec(spec)
        sys.modules[name] = baseline
        try:
            spec.loader.exec_module(baseline)
            image = base()[:167, :167].copy()
            for options in ({}, {"icon_mask_enabled": True}):
                loc = mock_sift(**options)
                with mock.patch("time.perf_counter", return_value=42.):
                    for frame in (frame_with_roi(image), None):
                        a = baseline.SiftCorridorLocalizer.locate(loc, frame, STAMP)
                        b = loc.locate(frame, STAMP)
                        self.assertEqual(a.to_dict(), b.to_dict())
        finally:
            sys.modules.pop(name, None)

    def test_recorder_jpeg_uses_exact_integer_crop_no_black_frame(self):
        corridor = scene()
        recorded = roi_at(corridor, side=193)
        ok, encoded = cv2.imencode(".jpg", recorded.image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.assertTrue(ok)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        decoded.setflags(write=False)
        roi = MinimapRoi(decoded, recorded.center, .75)
        loc = AALayeredLocalizer(corridor)
        with mock.patch.object(loc.sift, "locate_roi", return_value=qualified(corridor)) as sift, \
                mock.patch("src.autopilot.aa_localizer.crop_minimap", side_effect=AssertionError("ROI不可补全帧")):
            result = loc.locate_roi(roi, STAMP, prior=(.5, 0.), search_radius=20.)
        self.assertTrue(result.accepted, loc.last_diagnostics)
        query, stamp = sift.call_args.args
        self.assertEqual(stamp, STAMP)
        self.assertEqual(query.center, (83.5, 83.))
        self.assertEqual(query.scale, .75)
        np.testing.assert_array_equal(query.image, decoded[13:180, 13:180])
        self.assertEqual(result.backend, "aa_layered")
        self.assertEqual(result.captured_at, STAMP)
        self.assertGreaterEqual(result.sigma, 3.25)
        self.assertEqual(loc.last_diagnostics["source_scope"], "minimap_roi")
        self.assertNotIn("absolute_verified", result.to_dict())
        self.assertNotIn("aa_layered", BACKENDS)
        self.assertTrue(all(value is None or type(value) in (float, int, bool, str)
                            for value in loc.last_diagnostics.values()))
        json.dumps(loc.last_diagnostics, allow_nan=False)
        json.dumps(result.to_dict(), allow_nan=False)

    def test_tuple_mask_builder_rejection_and_ring_intersection(self):
        corridor = scene()
        roi = roi_at(corridor)
        builder = mock.Mock(side_effect=lambda image, ring: (np.full_like(ring, 255), {"reject_query": False}))
        loc = AALayeredLocalizer(corridor, mask_builder=builder)
        with mock.patch.object(loc.sift, "locate_roi", return_value=qualified(corridor)), \
                mock.patch.object(loc, "_search", wraps=loc._search) as search:
            fix = loc.locate_roi(roi, STAMP)
        self.assertTrue(fix.accepted, loc.last_diagnostics)
        self.assertEqual(builder.call_count, 1)
        mask = search.call_args.args[1]
        self.assertFalse(np.any(mask[loc._ring == 0]))
        builder.return_value = (loc._ring, {"reject_query": True})
        builder.side_effect = None
        with mock.patch.object(loc.sift, "locate_roi") as sift:
            self.assertEqual(loc.locate_roi(roi, STAMP).reason, "mask_rejected")
            sift.assert_not_called()

    def test_invalid_time_corridor_config_and_mask_callbacks_fail_closed(self):
        corridor = scene()
        roi = roi_at(corridor)
        loc = AALayeredLocalizer(corridor)
        with mock.patch.object(loc.sift, "locate_roi") as sift:
            for stamp in (True, float("nan"), float("inf"), "123", None):
                self.assertEqual(loc.locate_roi(roi, stamp).reason, "captured_at_invalid")
            for prior, radius in ((True, 2.), ((False, 0.), 2.), ((0., 0.), True)):
                self.assertEqual(loc.locate_roi(roi, STAMP, prior=prior, search_radius=radius).reason, "prior_invalid")
            sift.assert_not_called()
        for changes in ({"image": corridor.image[:, :, 0]}, {"image": corridor.image.astype(np.float32)},
                        {"ox": float("inf")}, {"oy": float("nan")}, {"scale": True}):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                AALayeredLocalizer(replace(corridor, **changes))
        for changes in ({"max_candidates": True}, {"refine_radius_px": 4.}, {"max_window_pixels": 1.5},
                        {"min_peak": float("nan")}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                AALayeredLocalizer(corridor, config=replace(AALayeredConfig(), **changes))
        for builder in (mock.Mock(side_effect=RuntimeError("测试错误")),
                        mock.Mock(return_value=(loc._ring, None)),
                        mock.Mock(return_value=(loc._ring, {"reject_query": 1})),
                        mock.Mock(return_value=(loc._ring,)), mock.Mock(return_value=None)):
            loc.mask_builder = builder
            self.assertEqual(loc.locate_roi(roi, STAMP).reason, "mask_invalid")

    def test_explicit_mask_is_cropped_without_mutation_and_invalid_geometry_rejects(self):
        corridor = scene()
        roi = roi_at(corridor, side=193)
        mask = np.full((193, 193), 255, np.uint8)
        mask.setflags(write=False)
        loc = AALayeredLocalizer(corridor)
        with mock.patch.object(loc.sift, "locate_roi", return_value=qualified(corridor)):
            self.assertTrue(loc.locate_roi(roi, STAMP, mask=mask).accepted)
        for bad, reason in ((replace(roi, center=(96., 96.)), "roi_geometry"),
                            (replace(roi, image=roi.image[:190]), "roi_invalid"),
                            (None, "roi_invalid")):
            with self.subTest(reason=reason):
                self.assertEqual(loc.locate_roi(bad, STAMP).reason, reason)
        self.assertEqual(loc.locate_roi(roi, STAMP, mask=mask[:167, :167]).reason, "mask_invalid")
        self.assertTrue(np.all(mask == 255))


class LayeredTerrainTests(unittest.TestCase):
    def test_real_sift_and_subpixel_gradient_preserve_original_sigma(self):
        corridor = scene()
        loc = AALayeredLocalizer(corridor)
        for xy in ((256.5, 256.), (255.85, 256.3)):
            with self.subTest(xy=xy):
                roi = roi_at(corridor, xy)
                original = loc.sift.locate_roi(roi, STAMP, prior=(0., 0.), search_radius=20.)
                self.assertTrue(original.accepted, original.to_dict())
                fix = loc.locate_roi(roi, STAMP, prior=(0., 0.), search_radius=20.)
                self.assertTrue(fix.accepted, loc.last_diagnostics)
                self.assertLess(math.dist(fix.position, corridor.to_world(*xy)), .35)
                self.assertGreaterEqual(fix.sigma, original.sigma)
                self.assertEqual(fix.captured_at, original.captured_at)
                self.assertEqual(fix.inliers, original.inliers)

    def test_pure_and_weak_texture_cannot_reuse_a_qualified_sift_fix(self):
        corridor = scene()
        loc = AALayeredLocalizer(corridor)
        weak = (roi_at(corridor).image.astype(np.float32)/255.+100).astype(np.uint8)
        for image in (np.full((167, 167, 3), (220, 160, 50), np.uint8), weak):
            with mock.patch.object(loc.sift, "locate_roi", return_value=qualified(corridor)):
                fix = loc.locate_roi(MinimapRoi(image, (83.5, 83.), 1.), STAMP)
            self.assertFalse(fix.accepted)
            self.assertEqual(fix.reason, "texture")

    def test_original_competing_sift_clusters_cannot_be_erased_by_narrowing(self):
        corridor = scene()
        loc = AALayeredLocalizer(corridor)
        for reason in ("ambiguous", "competing_cluster", "votes_outside_window", "outside_corridor", ""):
            rejected = qualified(corridor, accepted=False, reason=reason, inliers=12, second=10)
            with mock.patch.object(loc.sift, "locate_roi", return_value=rejected) as sift, \
                    mock.patch.object(loc, "_search") as search:
                fix = loc.locate_roi(roi_at(corridor), STAMP, prior=(.5, 0.), search_radius=20.)
            self.assertFalse(fix.accepted)
            self.assertEqual(fix.reason, reason or "sift_rejected")
            self.assertEqual(fix.second, 10)
            sift.assert_called_once()
            search.assert_not_called()

    def test_template_never_replaces_sift_acceptance(self):
        corridor = scene()
        loc = AALayeredLocalizer(corridor)
        rejected = Fix(None, math.inf, STAMP, reason="few_matches")
        with mock.patch.object(loc.sift, "locate_roi", return_value=rejected) as sift:
            fix = loc.locate_roi(roi_at(corridor), STAMP, prior=(.5, 0.), search_radius=20.)
        self.assertEqual(sift.call_count, 2)
        self.assertFalse(fix.accepted)
        self.assertEqual(fix.reason, "sift_recheck")
        self.assertEqual(fix.backend, "aa_layered")
        self.assertEqual(loc.last_diagnostics["raw_sift"], "few_matches")
        self.assertEqual(fix.captured_at, STAMP)

    def test_successful_two_level_proposal_requires_same_frame_sift_recheck(self):
        corridor = scene()
        loc = AALayeredLocalizer(corridor)
        rejected = Fix(None, math.inf, STAMP, reason="few_matches")
        with mock.patch.object(loc.sift, "locate_roi", side_effect=[rejected, qualified(corridor)]) as sift:
            fix = loc.locate_roi(roi_at(corridor), STAMP, prior=(.5, 0.), search_radius=20.)
        self.assertTrue(fix.accepted, loc.last_diagnostics)
        first, second = sift.call_args_list
        self.assertIs(first.args[0], second.args[0])
        self.assertEqual(first.args[1], second.args[1])
        self.assertLessEqual(math.dist(second.kwargs["prior"], (.5, 0.)), 20.)
        self.assertEqual(second.kwargs["search_radius"], 4.)
        self.assertEqual(fix.inliers, 12)
        self.assertGreaterEqual(fix.sigma, 3.25)

    def test_failed_sift_without_prior_never_searches_templates(self):
        corridor = scene()
        loc = AALayeredLocalizer(corridor)
        with mock.patch.object(loc.sift, "locate_roi", return_value=Fix(None, math.inf, STAMP, reason="few_matches")), \
                mock.patch.object(loc, "_search") as search:
            fix = loc.locate_roi(roi_at(corridor), STAMP)
        self.assertEqual(fix.reason, "no_prior")
        search.assert_not_called()

    def test_repeated_far_peaks_and_wrong_prior_do_not_recover(self):
        tile = base()[:32, :32]
        periodic = np.tile(tile, (16, 16, 1))
        repeated = scene(periodic)
        loc = AALayeredLocalizer(repeated)
        with mock.patch.object(loc.sift, "locate_roi", return_value=Fix(None, math.inf, STAMP, reason="few_matches")):
            fix = loc.locate_roi(roi_at(repeated), STAMP, prior=(.5, 0.), search_radius=60.)
        self.assertFalse(fix.accepted)
        self.assertEqual(fix.reason, "multipeak")
        corridor = scene()
        loc = AALayeredLocalizer(corridor)
        fix = loc.locate_roi(roi_at(corridor, (350.5, 350.)), STAMP,
                             prior=corridor.to_world(160.5, 160.), search_radius=8.)
        self.assertFalse(fix.accepted, loc.last_diagnostics)

    def test_window_edge_and_refinement_disagreement_are_explicit(self):
        corridor = scene()
        for offset, reason in ((4., "window_boundary"), (3., "refine_disagreement")):
            loc = AALayeredLocalizer(corridor)
            with mock.patch.object(loc.sift, "locate_roi", return_value=qualified(corridor, (256.5-offset, 256.))):
                fix = loc.locate_roi(roi_at(corridor), STAMP)
            self.assertFalse(fix.accepted)
            self.assertEqual(fix.reason, reason, loc.last_diagnostics)

    def test_nonunique_fine_peak_and_nonconcave_subpixel_fit_reject(self):
        corridor = scene()
        for reason in ("multipeak", "refine_disagreement"):
            loc = AALayeredLocalizer(corridor)
            # 第二例显式提供非凹二次曲面的邻域，不能因拟合失败直接采用整数峰。
            if reason == "refine_disagreement":
                with mock.patch.object(loc.sift, "locate_roi", return_value=qualified(corridor)), \
                        mock.patch("numpy.linalg.lstsq", return_value=(np.array([1., 1., 0., 0., 0., 0.]), None, None, None)):
                    fix = loc.locate_roi(roi_at(corridor), STAMP)
            else:
                with mock.patch.object(loc.sift, "locate_roi", return_value=qualified(corridor)), \
                        mock.patch("src.autopilot.aa_localizer._masked_ncc", return_value=.9):
                    fix = loc.locate_roi(roi_at(corridor), STAMP)
            self.assertEqual(fix.reason, reason, loc.last_diagnostics)

    def test_budgets_reject_before_expensive_calls_and_prepare_is_bounded(self):
        corridor = scene()
        for changes in ({"max_sift_pixels": 1}, {"max_window_pixels": 1},
                        {"max_response_pixels": 1}, {"max_ncc_pixels": 1}):
            with self.subTest(changes=changes):
                loc = AALayeredLocalizer(corridor, config=replace(AALayeredConfig(), **changes))
                with mock.patch.object(loc.sift, "locate_roi", return_value=qualified(corridor)) as sift, \
                        mock.patch("src.autopilot.aa_localizer._masked_ncc", side_effect=AssertionError("先预算再NCC")):
                    fix = loc.locate_roi(roi_at(corridor), STAMP)
                self.assertEqual(fix.reason, "budget")
                if "max_sift_pixels" in changes:
                    sift.assert_not_called()
        loc = AALayeredLocalizer(corridor)
        with mock.patch.object(loc.sift, "locate_roi") as sift:
            self.assertEqual(loc.locate_roi(roi_at(corridor), STAMP, prior=(0., 0.), search_radius=65.).reason, "budget")
            sift.assert_not_called()
        with mock.patch.object(loc.sift, "prepare", return_value=2) as prepare:
            self.assertEqual(loc.prepare(max_tiles=99), 2)
            prepare.assert_called_once_with(max_tiles=2)
            self.assertEqual(loc.prepare(max_tiles=0), 0)


class PatchConsensusTests(unittest.TestCase):
    def test_fixed_patch_geometry_real_sift_subpixel_and_original_reproducibility(self):
        corridor = scene()
        loc, original = AAPatchLocalizer(corridor), AALayeredLocalizer(corridor)
        self.assertEqual(loc.PATCHES, ((67, 16), (118, 67), (67, 118), (16, 67)))
        coverage = np.zeros((167, 167), np.uint8)
        for x, y in loc.PATCHES:
            coverage[y:y+33, x:x+33] += 1
            self.assertTrue(np.all(loc._ring[y:y+33, x:x+33]))
        self.assertEqual(int(coverage.max()), 1)
        self.assertEqual(loc.config.min_peak, .6)
        self.assertEqual(loc.config.min_peak_gap, .08)
        for xy in ((256.5, 256.), (255.85, 256.3)):
            roi = roi_at(corridor, xy, side=193)
            before = original.locate_roi(roi, STAMP, prior=(0., 0.), search_radius=20.)
            fix = loc.locate_roi(roi, STAMP, prior=(0., 0.), search_radius=20.)
            after = original.locate_roi(roi, STAMP, prior=(0., 0.), search_radius=20.)
            self.assertTrue(fix.accepted, loc.last_diagnostics)
            self.assertEqual(replace(before, elapsed=0.), replace(after, elapsed=0.))
            self.assertLess(math.dist(fix.position, corridor.to_world(*xy)), .35)
            self.assertGreaterEqual(fix.sigma, before.sigma)
            self.assertEqual(fix.inliers, before.inliers)
            self.assertEqual(fix.captured_at, STAMP)
            self.assertEqual(fix.backend, "aa_patch_consensus")
            self.assertGreaterEqual(loc.last_diagnostics["patch_accepted"], 3)
            self.assertLessEqual(loc.last_diagnostics["patch_spread"], 1.)
            for index in range(4):
                self.assertIsInstance(loc.last_diagnostics[f"patch{index}_dx"], float)
                self.assertIsInstance(loc.last_diagnostics[f"patch{index}_dy"], float)
            json.dumps(loc.last_diagnostics, allow_nan=False)
        self.assertNotIn("aa_patch_consensus", BACKENDS)

    def test_three_required_conflicting_qualified_patch_vetoes_and_contracts_fail_closed(self):
        corridor = scene()
        roi = roi_at(corridor)
        loc = AAPatchLocalizer(corridor)
        yy, xx = np.mgrid[:9, :9]
        aligned = .95*np.exp(-((xx-4)**2+(yy-4)**2)/2.)
        conflict = .95*np.exp(-((xx-6)**2+(yy-4)**2)/2.)
        cases = (([aligned]*4, "", 4), ([aligned]*3+[aligned*.2], "", 3),
                 ([aligned]*3+[conflict], "patch_conflict", 4),
                 ([aligned]*2+[aligned*.2]*2, "patch_insufficient", 2),
                 ([np.full((9, 9), .8)]*4, "patch_insufficient", 0))
        for responses, reason, accepted in cases:
            values = np.concatenate([response.ravel() for response in responses])
            with mock.patch.object(loc.sift, "locate_roi", return_value=qualified(corridor)), \
                    mock.patch("src.autopilot.aa_localizer._masked_ncc", side_effect=values):
                fix = loc.locate_roi(roi, STAMP)
            self.assertEqual(fix.reason, reason, loc.last_diagnostics)
            self.assertEqual(fix.accepted, not reason)
            self.assertEqual(loc.last_diagnostics["patch_accepted"], accepted)
            if reason == "patch_conflict":
                self.assertEqual(loc.last_diagnostics["patch3_dx"], 2.)
            if accepted == 2:
                self.assertEqual(loc.last_diagnostics["patch3_reason"], "low_peak")
                self.assertEqual(loc.last_diagnostics["patch3_dx"], 0.)
            self.assertTrue(all(value is None or type(value) in (str, int, float, bool)
                                for value in loc.last_diagnostics.values()))
        loc.mask_builder = lambda image, ring: (ring, {"reject_query": True})
        with mock.patch.object(loc.sift, "locate_roi") as sift:
            self.assertEqual(loc.locate_roi(roi, STAMP).reason, "mask_rejected")
            sift.assert_not_called()
        loc = AAPatchLocalizer(corridor, config=replace(AALayeredConfig(), max_ncc_pixels=1))
        with mock.patch.object(loc.sift, "locate_roi", return_value=qualified(corridor)), \
                mock.patch("src.autopilot.aa_localizer._masked_ncc") as ncc:
            self.assertEqual(loc.locate_roi(roi, STAMP).reason, "budget")
            ncc.assert_not_called()
        loc = AAPatchLocalizer(corridor)
        rejected = Fix(None, math.inf, STAMP, reason="few_matches")
        with mock.patch.object(loc.sift, "locate_roi", return_value=rejected):
            self.assertEqual(loc.locate_roi(roi, STAMP, prior=(.5, 0.), search_radius=20.).reason,
                             "sift_recheck")


if __name__ == "__main__":
    unittest.main()
