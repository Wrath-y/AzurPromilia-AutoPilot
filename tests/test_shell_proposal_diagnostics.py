"""离线白壳诊断合同；本次仅编写，不代表测试已运行或真实精度已验收。"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.image.minimap_special_icon import _egg_shells  # noqa: E402
from src.perception.icons import proposal_diagnostics as diagnostics  # noqa: E402
from test_aa_icon_mask import egg, fixture_roi, hsv_color, scene  # noqa: E402
from test_icon_baseline import egg_fixture  # noqa: E402


def production_json(image, scale=1., *, world=False):
    """只转换容器类型；不舍入、不排序、不丢掉生产结果的任何字段。"""
    return [[list(center), area, gold_area, list(bbox)]
            for center, area, gold_area, bbox in _egg_shells(image, scale, world=world)]


class ShellProposalDiagnosticsTests(unittest.TestCase):
    def assert_contract(self, report):
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual([row["level"] for row in report["levels"]], [170, 190, 205])
        self.assertEqual(report["component_count"], sum(row["component_count"] for row in report["levels"]))
        self.assertEqual(len(report["proposals"]), sum(row["accepted_count"] for row in report["levels"]))
        self.assertEqual(report["details_count"], len(report["components"]))
        self.assertEqual(report["omitted_components"], report["component_count"] - report["details_count"])
        for level in report["levels"]:
            self.assertEqual(sum(level["first_reject_counts"].values()) + level["accepted_count"],
                             level["component_count"])
            self.assertEqual(level["duplicate_count"], level["first_reject_counts"]["duplicate"])
            if not report["details_truncated"]:
                rows = [row for row in report["components"] if row["level"] == level["level"]]
                self.assertEqual(len(rows), level["component_count"])
                self.assertEqual(sum(row["white_area"] for row in rows), level["white_pixels"])
                for gate, count in level["first_reject_counts"].items():
                    self.assertEqual(sum(row["first_reject_gate"] == gate for row in rows), count)

    def test_synthetic_proposals_match_production_in_both_modes_and_scales(self):
        image = scene()
        egg(image, (45, 50))
        egg(image, (115, 100))
        image[49, 34] = 180  # 暗壳连接点使不同 level 的 bbox 可变化。
        template_image, _ = egg_fixture()
        for source in (image, template_image, scene()):
            for scale in (.5, .75, 1., 1.5, 2.):
                for world in (False, True):
                    with self.subTest(shape=source.shape, scale=scale, world=world):
                        report = diagnostics.diagnose_shell_proposals(source, scale, world=world)
                        self.assertEqual(report["proposals"], production_json(source, scale, world=world))
                        self.assert_contract(report)
        # 正例仅使用结构合同 egg；模板 fixture 仅作等价输入，不预设其通过。
        positive = scene()
        egg(positive)
        report = diagnostics.diagnose_shell_proposals(positive)
        self.assertEqual(len(report["proposals"]), 1)
        self.assertEqual([row["status"] for row in report["components"]],
                         ["accepted", "duplicate", "duplicate"])
        self.assertEqual([row["duplicate_of"] for row in report["components"]], [None, 0, 0])
        for key in ("aspect_ratio", "hull_fill", "bright_ratio", "perimeter_coverage",
                    "gold_count", "gold_area", "gold_ratio", "gold_center", "gold_shape",
                    "gold_fill", "gold_enclosure", "purple_max_component"):
            self.assertIn(key, report["components"][0]["metrics"])

    def test_existing_eight_fixtures_match_without_assuming_positive_labels(self):
        names = ("background_plain", "boss_blue_dragon_1", "boss_blue_dragon_2", "boss_real",
                 "boss_small_under_cursor", "puzzle_on_petals", "user_boss_small_explored",
                 "user_boss_unknown")
        for name in names:
            image = cv2.imread(str(ROOT / 'tests/fixtures/minimap_icons' / f'{name}.png'))
            self.assertIsNotNone(image)
            if max(image.shape[:2]) > 512:
                # 旧大截图不是本工具的有界ROI；保留原图并验证明确拒绝，不裁剪凑通过。
                with self.assertRaises(ValueError):
                    diagnostics.diagnose_shell_proposals(image)
                continue
            for world in (False, True):
                with self.subTest(name=name, world=world):
                    report = diagnostics.diagnose_shell_proposals(image, world=world)
                    self.assertEqual(report["proposals"], production_json(image, world=world))
                    self.assert_contract(report)

    def test_readonly_noncontiguous_input_is_preserved_without_production_delegation(self):
        source = scene()
        egg(source)
        backing = np.repeat(source, 2, axis=1)
        image = backing[:, ::2]
        before = backing.copy()
        expected = production_json(image)
        backing.setflags(write=False)
        image.setflags(write=False)
        with mock.patch("src.image.minimap_special_icon._egg_shells", side_effect=AssertionError("不得代理原函数")), \
                mock.patch.object(cv2, "imread", side_effect=AssertionError("不得读取图片")):
            report = diagnostics.diagnose_shell_proposals(image)
        self.assertEqual(report["proposals"], expected)
        np.testing.assert_array_equal(backing, before)
        self.assertFalse(image.flags.writeable)
        self.assert_contract(report)

    def test_early_reject_does_not_evaluate_later_gates(self):
        tiny = scene()
        tiny[20, 20] = 240
        wide = scene()
        wide[20:23, 20:40] = 240
        stained = scene()
        stained[20:47, 20:41] = hsv_color(25, 60, 240)
        cross = scene()
        cross[20:47, 30] = 240
        cross[33, 20:41] = 240  # 47px，尺寸过门但凸包填充不足。
        dim = scene()
        egg(dim)
        dim[np.all(dim == 240, axis=2)] = 190
        solid = scene()
        egg(solid, pattern=False)
        cases = ((tiny, False, "white_area", "findContours", "aspect_ratio"),
                 (wide, False, "aspect_ratio", "findContours", "hull_area"),
                 (stained, True, "world_neutral", "findContours", "hull_area"),
                 (cross, False, "hull_fill", "erode", "bright_ratio"),
                 (dim, False, "bright_ratio", "erode", "perimeter_coverage"),
                 (solid, False, "gold_components", None, "gold_area"))
        for image, world, gate, forbidden, absent in cases:
            with self.subTest(gate=gate), \
                    mock.patch.object(diagnostics, "_local_purple_area", side_effect=AssertionError("紫门执行过早")):
                if forbidden:
                    with mock.patch.object(cv2, forbidden, side_effect=AssertionError("后续门执行过早")):
                        report = diagnostics.diagnose_shell_proposals(image, world=world)
                else:
                    report = diagnostics.diagnose_shell_proposals(image, world=world)
                self.assertTrue(report["components"])
                for row in report["components"]:
                    self.assertEqual(row["first_reject_gate"], gate)
                    self.assertNotIn(absent, row["metrics"])
                    self.assertNotIn("purple_max_component", row["metrics"])
                self.assert_contract(report)

    def test_purple_one_two_connected_separate_inside_and_outside_local_circle(self):
        # 原圆心是 bbox 中心 (70.5,70.5)，半径13；83列在圆内但已在壳外。
        cases = (([(70, 70)], 1, True), ([(70, 70), (71, 70)], 2, False),
                 ([(70, 68), (70, 72)], 1, True),
                 ([(70, 83), (71, 83)], 2, False),
                 ([(70, 85), (71, 85)], 0, True))
        for pixels, largest, accepted in cases:
            image = scene()
            egg(image)
            for y, x in pixels:
                image[y, x] = hsv_color(140, 180, 230)
            with self.subTest(pixels=pixels):
                report = diagnostics.diagnose_shell_proposals(image)
                self.assertEqual(report["proposals"], production_json(image))
                self.assertEqual(bool(report["proposals"]), accepted)
                self.assertEqual(report["components"][0]["metrics"]["purple_max_component"], largest)
                if not accepted:
                    self.assertEqual(report["components"][0]["first_reject_gate"], "local_purple")
                self.assert_contract(report)

    def test_detail_budget_and_review_anchor_preserve_all_proposals_and_counts(self):
        image = scene(256)
        for y in (45, 115, 185):
            for x in (45, 115, 185):
                egg(image, (x, y))
        full = diagnostics.diagnose_shell_proposals(image, max_components=128)
        near = diagnostics.diagnose_shell_proposals(image, review_anchor=(185, 185), max_components=1)
        first = diagnostics.diagnose_shell_proposals(image, max_components=1)
        self.assertEqual(len(full["proposals"]), 9)
        for report in (full, near, first):
            self.assertEqual(report["proposals"], production_json(image))
            self.assertEqual(report["levels"], full["levels"])
            self.assert_contract(report)
        self.assertTrue(near["details_truncated"])
        self.assertEqual(near["details_count"], 1)
        self.assertEqual(near["components"][0]["center"], [185.5, 185.5])
        self.assertEqual(first["components"][0]["center"], [45.5, 45.5])
        self.assertIn("不生成proposal", near["review_anchor_role"])
        empty = diagnostics.diagnose_shell_proposals(scene(), review_anchor=(70, 70))
        self.assertEqual(empty["proposals"], [])
        self.assertEqual(empty["components"], [])

    def test_world_neutral_gate_and_scaled_shell_match_production(self):
        image = scene()
        egg(image)
        tint = image.copy()
        tint[np.all(tint == 240, axis=2)] = hsv_color(25, 60, 240)
        for source in (image, tint):
            for scale in (.5, 1., 2.):
                scaled = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                for world in (False, True):
                    with self.subTest(tinted=source is tint, scale=scale, world=world):
                        report = diagnostics.diagnose_shell_proposals(scaled, scale, world=world)
                        self.assertEqual(report["proposals"], production_json(scaled, scale, world=world))
                        self.assert_contract(report)
        report = diagnostics.diagnose_shell_proposals(tint, world=True)
        self.assertEqual(report["components"][0]["first_reject_gate"], "world_neutral")
        self.assertNotIn("world_neutral_ratio", diagnostics.diagnose_shell_proposals(tint)["components"][0]["metrics"])

    def test_input_scale_and_detail_budgets_are_validated_before_image_work(self):
        image = scene()
        bad_images = (None, "image.png", image.astype(np.float32), image[:, :, 0],
                      image[:, :, :2], np.zeros((2, 2, 4), np.uint8), image[:0],
                      np.zeros((513, 1, 3), np.uint8), np.zeros((1, 513, 3), np.uint8))
        bad_options = ([{"scale": value} for value in (0, .49, 2.01, True, "1", float("nan"), float("inf"))] +
                       [{"max_components": value} for value in (0, 129, True, 2.5)] +
                       [{"review_anchor": value} for value in ((1,), (1, 2, 3), (float("inf"), 0),
                                                              (0, float("nan")), (True, 0), "12")] +
                       [{"world": "false"}])
        with mock.patch.object(cv2, "cvtColor", side_effect=AssertionError("校验前不得计算图片")):
            for source in bad_images:
                with self.subTest(shape=getattr(source, "shape", None)), self.assertRaises(ValueError):
                    diagnostics.diagnose_shell_proposals(source)
            for options in bad_options:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    diagnostics.diagnose_shell_proposals(image, **options)
        for scale in (.5, 2.):
            report = diagnostics.diagnose_shell_proposals(np.zeros((512, 512, 3), np.uint8),
                                                        scale, max_components=128)
            self.assertEqual(report["proposals"], [])
            self.assert_contract(report)


if __name__ == "__main__":
    unittest.main()
