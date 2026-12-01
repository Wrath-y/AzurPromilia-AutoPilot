"""N6 同帧结构掩膜合同；合成图验证边界，不充当独立精度/实机验收。

复用实机 fixture 只检查局部证据及未越界排地形。background_plain 是历史
拼贴背景，未作已审纯负例；帐篷/栖息地/新白壳等缺样本保持未知。
"""

import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.autopilot import aa_icon_mask as structural  # noqa: E402
from src.autopilot.aa_icon_mask import StructuralMaskBudget, build_structural_mask  # noqa: E402
from src.autopilot.icon_mask import build_icon_query_mask  # noqa: E402

FIXTURES = ROOT / "tests/fixtures/minimap_icons"


def scene(side=169):
    return np.full((side, side, 3), 60, np.uint8)


def hsv_color(h, s, v):
    return tuple(map(int, cv2.cvtColor(np.array([[[h, s, v]]], np.uint8),
                                      cv2.COLOR_HSV2BGR)[0, 0]))


def rabbit(image, x=45, y=45, *, eyes=True):
    """有双耳凹口/两眼孔的契约形状，坐标为左上角。"""
    image[y + 10:y + 25, x:x + 21] = 240
    image[y:y + 11, x + 2:x + 7] = 240
    image[y:y + 11, x + 14:x + 19] = 240
    if eyes:
        image[y + 15:y + 17, x + 5:x + 7] = 60
        image[y + 15:y + 17, x + 14:x + 16] = 60
    return x, y, 21, 25


def egg(image, center=(70, 70), *, pattern=True):
    cv2.ellipse(image, center, (10, 13), 0, 0, 360, (240, 240, 240), -1)
    if pattern:
        cv2.ellipse(image, (center[0], center[1] + 1), (5, 7), 0, 0, 360,
                    hsv_color(25, 190, 230), -1)


def portrait(image, center=(84, 84)):
    cv2.circle(image, center, 29, hsv_color(105, 180, 200), -1)
    cv2.circle(image, center, 20, (210, 210, 210), -1)


def fixture_roi(name):
    image = cv2.imread(str(FIXTURES / f"{name}.png"))
    if image is None:
        raise AssertionError(f"fixture 缺失: {name}")
    # 300x260 左上实机裁图中的小地图 ROI；不会在算法中写屏幕固定位置。
    return image[30:216, 51:237].copy()


class StructuralIconMaskTests(unittest.TestCase):
    def assert_local_support(self, mask, base, diagnostics):
        allowed = np.zeros(base.shape, np.uint8)
        margin = max(1, round(diagnostics["scale"]))
        for item in diagnostics["recognized"]:
            self.assertEqual(item["source"], "same_frame_component")
            x, y, w, h = item["bbox"]
            allowed[max(0, y - margin):min(base.shape[0], y + h + margin),
                    max(0, x - margin):min(base.shape[1], x + w + margin)] = 255
        np.testing.assert_array_equal(mask[allowed == 0], base[allowed == 0])
        np.testing.assert_array_equal(mask[base == 0], 0)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask.shape, base.shape)
        self.assertTrue(np.isin(mask, (0, 255)).all())
        json.dumps(diagnostics, allow_nan=False)

    def test_white_terrain_and_solid_rabbit_remain_while_supported_rabbit_is_local(self):
        image = scene()
        image[8:55, 8:105] = 245  # 连成片的亮地形。
        image[80:84, 10:120] = 240  # 细长亮海岸。
        image[100:125, 10:30] = 235  # 500px，旧粗颜色门会排除，但不是结构证据。
        rabbit(image, 55, 100, eyes=False)
        rabbit(image, 130, 100)
        base = np.full(image.shape[:2], 255, np.uint8)
        mask, diag = build_structural_mask(image, base)
        self.assertFalse(diag["reject_query"], diag)
        self.assertEqual([item["kind"] for item in diag["recognized"]], ["rabbit_eye_structure"])
        np.testing.assert_array_equal(mask[:90], base[:90])
        np.testing.assert_array_equal(mask[90:, :120], base[90:, :120])
        self.assertEqual(mask[115, 135], 0)  # 只填已识别轮廓里的眼孔。
        self.assertEqual(mask[105, 140], 255)  # 双耳之间不填凸包/整 bbox。
        self.assertEqual(mask[110, 129], 0)  # 一像素边界。
        self.assertEqual(mask[110, 128], 255)
        self.assert_local_support(mask, base, diag)
        # 同一输入下可直接比较 coarse/off；不是另造性能或精度 benchmark。
        coarse = build_icon_query_mask(image, base)
        self.assertEqual(coarse[110, 15], 0)
        self.assertEqual(mask[110, 15], 255)

    def test_two_holes_in_solid_white_terrain_do_not_substitute_for_ears(self):
        image = scene()
        image[45:70, 45:66] = 240
        image[60:62, 50:52] = 60
        image[60:62, 59:61] = 60
        mask, diag = build_structural_mask(image)
        np.testing.assert_array_equal(mask, 255)
        self.assertEqual(diag["excluded_pixels"], 0)
        self.assertIn("paired_ears_not_supported", [item["reason"] for item in diag["rejections"]])

    def test_gold_requires_enclosed_shell_and_does_not_erase_colored_terrain(self):
        image = scene()
        egg(image, (45, 50))
        egg(image, (100, 50), pattern=False)
        image[105:145, 10:55] = hsv_color(25, 190, 230)
        image[105:145, 65:110] = hsv_color(105, 180, 220)
        image[105:145, 120:160] = hsv_color(175, 180, 220)
        mask, diag = build_structural_mask(image)
        self.assertFalse(diag["reject_query"], diag)
        self.assertIn("egg_shell_gold", [item["kind"] for item in diag["recognized"]])
        self.assertEqual(mask[50, 45], 0)
        self.assertEqual(mask[50, 100], 255)
        np.testing.assert_array_equal(mask[100:], 255)
        self.assertEqual(mask[37, 35], 255)  # 椭圆 bbox 角落仍是地形。
        self.assert_local_support(mask, np.full(mask.shape, 255, np.uint8), diag)

    def test_boss_portrait_support_is_contour_local_not_a_fixed_square(self):
        image = scene()
        portrait(image)
        image[10:40, 10:40] = 240
        mask, diag = build_structural_mask(image)
        self.assertFalse(diag["reject_query"], diag)
        self.assertEqual([item["kind"] for item in diag["recognized"]], ["boss_portrait"])
        self.assertEqual(mask[84, 84], 0)
        self.assertEqual(mask[84, 114], 0)
        self.assertEqual(mask[84, 116], 255)
        self.assertEqual(mask[55, 55], 255)
        np.testing.assert_array_equal(mask[10:40, 10:40], 255)
        self.assert_local_support(mask, np.full(mask.shape, 255, np.uint8), diag)

    def test_bright_disc_inside_unbounded_blue_terrain_is_not_a_portrait_frame(self):
        image = scene()
        image[:] = hsv_color(105, 180, 200)
        cv2.circle(image, (84, 84), 20, (210, 210, 210), -1)
        mask, diag = build_structural_mask(image)
        np.testing.assert_array_equal(mask, 255)
        self.assertIn("portrait_frame_not_bounded", [item["reason"] for item in diag["rejections"]])

    def test_geometry_cut_cannot_turn_large_white_component_into_an_icon(self):
        image = scene()
        rabbit(image, 55, 45)
        image[45:70, :56] = 240  # 与兔状区域相连的大地形，base 会把大块部分切掉。
        base = np.full(image.shape[:2], 255, np.uint8)
        base[:, :56] = 0
        with mock.patch.object(structural, "_egg_shells", side_effect=AssertionError("不得局部切地形")), \
                mock.patch.object(structural, "_puzzle_rabbits", side_effect=AssertionError("不得局部切地形")):
            mask, diag = build_structural_mask(image, base)
        np.testing.assert_array_equal(mask, base)
        self.assertEqual(diag["candidate_count"], 0)

    def test_mask_is_same_frame_and_inputs_remain_readonly_and_unmodified(self):
        # 非连续视图也需保持输入不变；后续帧不复用上一帧位置。
        backing = np.full((169, 338, 3), 60, np.uint8)
        image = backing[:, ::2]
        rabbit(image, 40, 50)
        base = np.full(image.shape[:2], 255, np.uint8)
        base[:8] = 0
        base[:, :8] = 0
        original_image, original_base = image.copy(), base.copy()
        image.setflags(write=False)
        base.setflags(write=False)
        first, diag = build_structural_mask(image, base)
        self.assertGreater(diag["excluded_pixels"], 0)
        self.assertFalse(np.shares_memory(first, base))
        self.assertFalse(np.shares_memory(first, image))
        np.testing.assert_array_equal(image, original_image)
        np.testing.assert_array_equal(base, original_base)
        # 暗边像素让 170/205 层提案 bbox 不同，但命中同一亮兔轮廓；只输出一个目标。
        two_levels = original_image.copy()
        two_levels[60, 39] = 190
        merged, merged_diag = build_structural_mask(two_levels, base)
        self.assertEqual(merged_diag["candidate_count"], 2)
        self.assertEqual(merged_diag["checked_candidates"], 2)
        self.assertEqual(merged_diag["recognized"], diag["recognized"])
        self.assertEqual(len(merged_diag["recognized"]), 1)
        np.testing.assert_array_equal(merged, first)
        second_frame = scene()
        rabbit(second_frame, 105, 90)
        second, second_diag = build_structural_mask(second_frame, base)
        self.assertEqual(first[65, 45], 0)
        self.assertEqual(second[65, 45], 255)
        self.assertEqual(second[105, 110], 0)
        self.assertGreater(second_diag["excluded_pixels"], 0)
        empty, empty_diag = build_structural_mask(scene(), base)
        np.testing.assert_array_equal(empty, base)
        self.assertEqual(empty_diag["reason"], "no_supported_structure")
        self.assertFalse(np.shares_memory(empty, base))

    def test_outside_geometry_structure_never_grows_into_valid_pixels(self):
        image = scene()
        rabbit(image, 30, 45)
        base = np.full(image.shape[:2], 255, np.uint8)
        base[:, :51] = 0
        mask, diag = build_structural_mask(image, base)
        np.testing.assert_array_equal(mask, base)
        self.assertEqual(diag["candidate_count"], 0)

    def test_candidate_and_local_pixel_budgets_bound_helper_work(self):
        image = scene(256)
        for y in (20, 80, 140):
            for x in (20, 80, 140):
                rabbit(image, x, y)
        for budget, limitation in ((StructuralMaskBudget(max_candidates=2), "candidate_budget"),
                                   (StructuralMaskBudget(max_local_pixels=1), "local_pixel_budget")):
            with self.subTest(limitation=limitation):
                with mock.patch.object(structural, "_egg_shells", wraps=structural._egg_shells) as eggs, \
                        mock.patch.object(structural, "_puzzle_rabbits", wraps=structural._puzzle_rabbits) as rabbits:
                    mask, diag = build_structural_mask(image, budget=budget)
                self.assertIn(limitation, diag["limited"])
                self.assertLessEqual(diag["checked_candidates"], budget.max_candidates)
                self.assertLessEqual(diag["local_pixels"], budget.max_local_pixels)
                self.assertLessEqual(eggs.call_count, budget.max_candidates)
                self.assertEqual(eggs.call_count, rabbits.call_count)
                if limitation == "local_pixel_budget":
                    self.assertEqual(eggs.call_count, 0)
                    np.testing.assert_array_equal(mask, 255)
                else:
                    self.assertEqual(len(diag["recognized"]), 2)

    def test_heavy_occlusion_returns_base_with_explicit_query_reject(self):
        image = scene(96)
        rabbit(image, 10, 10)
        rabbit(image, 60, 10)
        rabbit(image, 10, 60)
        rabbit(image, 60, 60)
        base = np.full(image.shape[:2], 255, np.uint8)
        mask, diag = build_structural_mask(image, base)
        np.testing.assert_array_equal(mask, base)
        self.assertTrue(diag["reject_query"], diag)
        self.assertEqual(diag["status"], "rejected")
        self.assertEqual(diag["reason"], "heavy_occlusion_exclusion_budget")
        self.assertGreater(diag["proposed_excluded_pixels"], diag["exclusion_limit_pixels"])
        self.assertEqual(diag["excluded_pixels"], 0)
        self.assertEqual(diag["valid_pixels"], diag["base_pixels"])
        json.dumps(diag, allow_nan=False)

    def test_absolute_exclusion_budget_and_empty_base_are_explicit_rejections(self):
        image = scene()
        rabbit(image)
        mask, diag = build_structural_mask(image, budget=StructuralMaskBudget(max_excluded_pixels=1))
        np.testing.assert_array_equal(mask, 255)
        self.assertTrue(diag["reject_query"])
        self.assertEqual(diag["exclusion_limit_pixels"], 1)
        empty = np.zeros(image.shape[:2], np.uint8)
        mask, diag = build_structural_mask(image, empty)
        np.testing.assert_array_equal(mask, empty)
        self.assertTrue(diag["reject_query"])
        self.assertEqual(diag["reason"], "empty_base_mask")

    def test_validation_rejects_non_uint8_broadcast_nonbinary_and_full_frames(self):
        image, base = scene(), np.full((169, 169), 255, np.uint8)
        invalid = ((None, base), (image.astype(np.float32), base), (image[:, :, 0], base),
                   (image[:, :, :2], base), (image[:0], base[:0]), (image, base[:1]),
                   (image, base[:, :, None]), (image, base.astype(np.float32)),
                   (image, base.astype(bool)), (image, np.ones_like(base)),
                   (np.zeros((1080, 1920, 3), np.uint8), None))
        for roi, mask in invalid:
            with self.subTest(roi=getattr(roi, "shape", None), mask=getattr(mask, "dtype", None)):
                with self.assertRaises(ValueError):
                    build_structural_mask(roi, mask)
        for scale in (0, -1, 3, True, "1", float("nan"), float("inf")):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                build_structural_mask(image, scale=scale)
        for options in ({"max_candidates": 0}, {"max_candidates": True}, {"max_candidates": 33},
                        {"max_local_pixels": 0}, {"max_excluded_pixels": 0},
                        {"max_excluded_fraction": 0.5}, {"max_excluded_fraction": float("nan")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                StructuralMaskBudget(**options)
        with self.assertRaises(ValueError):
            build_structural_mask(image, budget={})

    def test_real_puzzle_uses_current_pixels_and_preserves_petals_outside_contour(self):
        image = fixture_roi("puzzle_on_petals")
        original = image.copy()
        mask, diag = build_structural_mask(image)
        self.assertFalse(diag["reject_query"], diag)
        rabbits = [item for item in diag["recognized"] if item["kind"] == "rabbit_eye_structure"]
        self.assertTrue(rabbits, diag)
        self.assertEqual(mask[128, 100], 0)
        self.assertEqual(mask[125, 80], 255)  # 头像左方蓝紫花瓣不是整体 bbox。
        np.testing.assert_array_equal(image, original)
        self.assert_local_support(mask, np.full(mask.shape, 255, np.uint8), diag)

    def test_real_boss_support_when_present_never_erases_outside_observed_structure(self):
        # 无覆盖率/准确率断言；强结构失配允许保留，禁止为了通过而放宽颜色阈值。
        for name in ("boss_blue_dragon_1", "boss_blue_dragon_2", "boss_real", "boss_small_under_cursor"):
            with self.subTest(name=name):
                image = fixture_roi(name)
                original = image.copy()
                mask, diag = build_structural_mask(image)
                self.assert_local_support(mask, np.full(mask.shape, 255, np.uint8), diag)
                np.testing.assert_array_equal(image, original)
                self.assertLessEqual(diag["local_pixels"], 24_000)
                if diag["reject_query"]:
                    np.testing.assert_array_equal(mask, 255)


if __name__ == "__main__":
    unittest.main()
