"""局部复核的少量合成契约；不读真实帧、模型或运行数据。"""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.perception.icons import baseline  # noqa: E402
from src.perception.icons import local_verify  # noqa: E402
from src.perception.icons.local_verify import verify_candidates  # noqa: E402
from test_icon_baseline import SYNTHETIC_CALIBRATION, place, template_fixture  # noqa: E402


def full_domain_reference(image, specs, centers, radius=3, **kwargs):
    """独立参考：整 ROI 算原响应，再把显式搜索域外设为 -1，原排序/NMS不改。"""
    original = baseline._region_response
    template_index = 0
    region_index = 0

    def restricted(query, template, mask):
        nonlocal template_index, region_index
        spec = specs[template_index]
        scores = original(query, template, mask)
        yy, xx = np.indices(scores.shape)
        allowed = np.zeros(scores.shape, bool)
        for cx, cy in centers:
            allowed |= ((np.abs(xx + spec.anchor[0] - cx) <= radius)
                        & (np.abs(yy + spec.anchor[1] - cy) <= radius))
        scores[~allowed] = -1
        region_index += 1
        if region_index == 3:
            template_index += 1
            region_index = 0
        return scores

    with mock.patch.object(baseline, "_region_response", side_effect=restricted):
        return baseline.match_candidates(image, specs, **kwargs)


class LocalVerifyTests(unittest.TestCase):
    def assert_rows_equivalent(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        scores = {"score", "shell_score", "pattern_score", "composite_score"}
        for row, reference in zip(actual, expected):
            self.assertEqual(set(row), set(reference))
            for key in row:
                if key in scores:
                    # 同一 masked NCC 定义；不同矩阵尺寸的 OpenCV 舍入允许极小误差。
                    self.assertAlmostEqual(row[key], reference[key], delta=2e-4, msg=key)
                else:
                    self.assertEqual(row[key], reference[key], key)

    def test_exact_search_domain_equivalence_and_strict_fractional_anchor(self):
        original, _, _ = template_fixture()
        spec = replace(original, anchor=(21.5, 22.25), template_id="")
        image = place(spec, 36, 25)
        image = np.clip(image.astype(np.int16) + 1, 0, 255).astype(np.uint8)
        centers = [(58.25, 46.5), (59.25, 47.5)]
        report = verify_candidates(image, [spec], centers, visibility="visible", max_candidates=2)
        expected = full_domain_reference(image, [spec], centers, max_candidates=2)
        self.assert_rows_equivalent(report["candidates"], expected)
        self.assertEqual(report["candidates"][0]["bbox"], [36, 25, 44, 40])
        self.assertEqual(report["candidates"][0]["center"], [57.5, 47.25])
        self.assertLess(report["work"]["response_positions"], (100 - 40 + 1) * (120 - 44 + 1))

    def test_boundary_windows_keep_original_coordinates_without_padding(self):
        spec, _, _ = template_fixture()
        for x, y in ((0, 0), (76, 0), (0, 60), (76, 60)):
            with self.subTest(x=x, y=y):
                image = place(spec, x, y)
                centers = [(x + spec.anchor[0], y + spec.anchor[1])]
                report = verify_candidates(image, [spec], centers, visibility="visible",
                                           calibration=SYNTHETIC_CALIBRATION, max_candidates=1)
                expected = full_domain_reference(image, [spec], centers,
                                                 calibration=SYNTHETIC_CALIBRATION, max_candidates=1)
                self.assert_rows_equivalent(report["candidates"], expected)
                self.assertEqual(report["candidates"][0]["bbox"], [x, y, 44, 40])
                self.assertEqual(report["work"]["response_positions"], 16)
        with mock.patch.object(local_verify, "_region_response", side_effect=AssertionError("不应扫描")):
            invalid = verify_candidates(place(spec, 0, 0), [spec], [(0, 0)], visibility="visible")
            self.assertEqual((invalid["status"], invalid["reason"]), ("unknown", "no_supported_window"))
            tiny = verify_candidates(np.full((5, 5, 3), 50, np.uint8), [spec], [(2, 2)], visibility="visible")
            self.assertEqual(tiny["status"], "unknown")

    def test_duplicate_and_overlapping_domains_are_not_recomputed_or_expanded(self):
        spec, _, _ = template_fixture()
        image = place(spec, 25, 25)
        center = (47, 47)
        single = verify_candidates(image, [spec], [center], visibility="visible", max_candidates=1)
        with mock.patch.object(local_verify, "_region_response", wraps=baseline._region_response) as response:
            duplicate = verify_candidates(image, [spec, spec], [center] * 8, visibility="visible", max_candidates=1)
        self.assertEqual(duplicate["candidates"], single["candidates"])
        self.assertEqual(response.call_count, 3)
        self.assertEqual(duplicate["work"]["response_positions"], 49)
        self.assertEqual(duplicate["work"]["window_pixels"], 50 * 46)

        # 两个对角重叠域并非矩形；每个响应左上角只算一次，域外缺口不能补搜。
        centers = [center, (50, 50)]
        windows = local_verify._search_windows(image.shape[:2], spec, centers, 3)
        actual = [(x, y) for x0, y0, x1, y1 in windows for y in range(y0, y1) for x in range(x0, x1)]
        expected = {(x, y) for cx, cy in centers for y in range(cy - 22 - 3, cy - 22 + 4)
                    for x in range(cx - 22 - 3, cx - 22 + 4)}
        self.assertEqual(set(actual), expected)
        self.assertEqual(len(actual), len(expected))
        report = verify_candidates(image, [spec], centers, visibility="visible", max_candidates=2)
        self.assertEqual(report["work"]["response_positions"], 82)
        self.assert_rows_equivalent(report["candidates"],
                                    full_domain_reference(image, [spec], centers, max_candidates=2))

    def test_ties_nms_and_multiple_template_order_match_full_domain_reference(self):
        egg, _, _ = template_fixture()
        puzzle = replace(egg, label="puzzle", template_id="")
        scene = place(egg, 5, 5, (100, 160))
        centers = [(27, 27), (32, 32), (117, 67)]

        def constant(query, template, mask):
            return np.full((query.shape[0] - template.shape[0] + 1,
                            query.shape[1] - template.shape[1] + 1), 0.75, np.float32)

        with mock.patch.object(baseline, "_region_response", side_effect=constant):
            expected = full_domain_reference(scene, [puzzle, egg], centers, max_candidates=8)
        with mock.patch.object(local_verify, "_region_response", side_effect=constant):
            actual = verify_candidates(scene, [puzzle, egg], centers, visibility="visible")
        self.assertEqual(actual["candidates"], expected)
        self.assertEqual(actual["candidates"][0]["label"], "egg")

    def test_read_only_inputs_identity_scale_and_calibration_are_retained(self):
        original, _, _ = template_fixture(scales=(1.0, 0.75))
        scaled = baseline.resize_template(original, 0.75)
        spec = replace(scaled, metadata={"assets": {"template": {"sha256": "source-hash"}},
                                        "calibration": {"calibration_id": "never-implicit"}})
        scene = place(spec, 7, 8)
        image = np.repeat(scene, 2, axis=1)[:, ::2]
        centers = np.array([[7 + spec.anchor[0], 8 + spec.anchor[1]]])
        arrays = [image, centers, spec.template_bgr, spec.mask, spec.white_mask, spec.gold_mask]
        before = [array.copy() for array in arrays]
        metadata = copy.deepcopy(spec.metadata)
        for array in arrays:
            array.setflags(write=False)
        uncalibrated = verify_candidates(image, [spec], centers, visibility="visible", max_candidates=1)
        calibrated = verify_candidates(image, [spec], centers, visibility="visible", max_candidates=1,
                                       calibration=SYNTHETIC_CALIBRATION)
        for report in (uncalibrated, calibrated):
            row = report["candidates"][0]
            self.assertEqual((report["status"], row["status"]), ("candidate", "candidate"))
            self.assertEqual(row["template_id"], spec.template_id)
            self.assertEqual(row["scale"], 0.75)
            self.assertEqual(row["center"], list(centers[0]))
            json.dumps(report, allow_nan=False)
        self.assertIsNone(uncalibrated["candidates"][0]["calibration_id"])
        self.assertEqual(calibrated["candidates"][0]["calibration_id"], SYNTHETIC_CALIBRATION.calibration_id)
        for array, saved in zip(arrays, before):
            np.testing.assert_array_equal(array, saved)
            self.assertFalse(array.flags.writeable)
        self.assertEqual(spec.metadata, metadata)
        changed = scene.copy()
        changed[8:8 + spec.mask.shape[0], 7:7 + spec.mask.shape[1]] = 60
        rejected = verify_candidates(changed, [spec], centers, visibility="visible", calibration=SYNTHETIC_CALIBRATION)
        self.assertEqual(rejected["status"], "no_candidate")
        self.assertEqual(rejected["candidates"], [])

    def test_unknown_empty_or_disabled_never_scans_or_becomes_positive(self):
        spec, _, _ = template_fixture()
        image = place(spec, 5, 5)
        with mock.patch.object(local_verify, "_region_response", side_effect=AssertionError("不应扫描")):
            for options in ({}, {"visibility": "unknown"}, {"visibility": "hidden"},
                            {"visibility": "visible", "max_candidates": 0}):
                result = verify_candidates(image, [spec], [(27, 27)], **options)
                self.assertEqual(result["status"], "unknown")
                self.assertEqual(result["candidates"], [])
                self.assertEqual(result["work"]["region_calls"], 0)
            for specs, centers in (([spec], []), ([], [(27, 27)])):
                self.assertEqual(verify_candidates(image, specs, centers, visibility="visible")["status"], "unknown")

    def test_invalid_inputs_and_hard_budgets_reject_before_matching(self):
        spec, _, _ = template_fixture()
        image = place(spec, 5, 5)
        padded = replace(spec, template_bgr=np.pad(spec.template_bgr, ((0, 25), (0, 0), (0, 0))),
                         mask=np.pad(spec.mask, ((0, 25), (0, 0))),
                         white_mask=np.pad(spec.white_mask, ((0, 25), (0, 0))),
                         gold_mask=np.pad(spec.gold_mask, ((0, 25), (0, 0))), template_id="")
        cases = [([spec], [(27, 27)] * 9, {}), ([spec] * 5, [(27, 27)], {}),
                 ([padded], [(27, 27)], {}), ([spec], [(float("nan"), 27)], {}),
                 ([spec], [(True, 27)], {}), ([spec], [(-1, 27)], {}),
                 ([spec], [(120, 27)], {}), ([spec], [(27, 27)], {"radius_px": 4}),
                 ([spec], [(27, 27)], {"radius_px": True}),
                 ([spec], [(27, 27)], {"max_candidates": 9}),
                 ([spec], [(27, 27)], {"max_candidates": True}),
                 ([spec], [(27, 27)], {"calibration": {}})]
        with mock.patch.object(local_verify, "_region_response", side_effect=AssertionError("预算前不应扫描")):
            for specs, centers, options in cases:
                with self.subTest(options=options, center_count=len(centers), templates=len(specs)):
                    with self.assertRaises((ValueError, TypeError)):
                        verify_candidates(image, specs, centers, visibility="visible", **options)
            # 8 个分离窗口 × 4 份不同模板：9200 输入像素/中心，超过总和65536。
            specs = [replace(spec, template_id=f"synthetic-{i}") for i in range(4)]
            centers = [(30 + i * 60, 30) for i in range(8)]
            with self.assertRaisesRegex(ValueError, "像素总和超出预算"):
                verify_candidates(np.full((100, 512, 3), 60, np.uint8), specs, centers, visibility="visible")


if __name__ == "__main__":
    unittest.main()
