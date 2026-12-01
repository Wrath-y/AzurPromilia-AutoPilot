"""拒后地形候选的合成边界；不使用/改写截图fixture或证明定位准确。"""
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.autopilot.geometry import ring_mask
from src.autopilot.icon_mask import (
    LocalTerrainRetryBudget, build_icon_query_mask, build_local_terrain_retry_mask,
)


def color(h=110, s=220, v=220):
    return tuple(map(int, cv2.cvtColor(np.array([[[h, s, v]]], np.uint8),
                                      cv2.COLOR_HSV2BGR)[0, 0]))


def scene():
    image = np.full((167, 167, 3), 80, np.uint8)
    image[10:100, 1:154] = color()
    return image


def ring():
    return ring_mask(167, (83.5, 83.), 30., 82.8)


def evidence(**changes):
    result = dict(reject_query=False, limited=[], rejections=[], recognized=[])
    result.update(changes)
    return result


class LocalTerrainRetryTests(unittest.TestCase):
    def invoke(self, image, *, diag=None, structural=None, budget=None, legacy=None):
        base = ring()
        old = build_icon_query_mask(image, base) if legacy is None else legacy
        options = {} if budget is None else {"budget": budget}
        if diag is None:
            return old, build_local_terrain_retry_mask(image, base, old, **options)
        with mock.patch('src.autopilot.aa_icon_mask.build_structural_mask',
                        return_value=(base if structural is None else structural, diag)):
            return old, build_local_terrain_retry_mask(image, base, old, **options)

    def test_bounded_terrain_more_than_old_512_but_not_bare_ring_and_readonly(self):
        image, base = scene(), ring()
        old = build_icon_query_mask(image, base)
        originals = [a.copy() for a in (image, base, old)]
        for a in (image, base, old):
            a.setflags(write=False)
        result, diag = build_local_terrain_retry_mask(image, base, old)
        self.assertTrue(diag['eligible'], diag)
        self.assertGreater(diag['added_pixels'], 512)
        self.assertLessEqual(diag['added_pixels'], 10_000)
        self.assertGreaterEqual(np.count_nonzero(result), .5*np.count_nonzero(base))
        self.assertEqual(result[50, 50], 255)
        self.assertEqual(result[12, 60], 0)  # 地形边界仍关闭。
        np.testing.assert_array_equal(result[base == 0], 0)
        self.assertFalse(np.array_equal(result, base))
        self.assertFalse(np.shares_memory(result, old))
        json.dumps(diag, allow_nan=False)
        for a, original in zip((image, base, old), originals):
            np.testing.assert_array_equal(a, original)

    def test_gold_red_white_small_blue_glare_and_center_are_not_reopened(self):
        for hsv in ((25, 220, 240), (3, 220, 220), (175, 220, 220), (0, 0, 240)):
            image = scene()
            image[45:52, 65:72] = color(*hsv)
            image[125:132, 80:87] = color()
            _, (result, diag) = self.invoke(image)
            self.assertTrue(diag['eligible'], diag)
            self.assertEqual(result[48, 68], 0)
            self.assertEqual(result[48, 74], 0)
            self.assertEqual(result[128, 83], 0)
            self.assertEqual(result[128, 89], 0)
            self.assertEqual(result[83, 83], 0)
            self.assertEqual(result[0, 83], 0)

    def test_unknown_is_local_bbox_plus_four_not_global_safe_or_global_reject(self):
        image = scene()
        diag = evidence(rejections=[dict(bbox=[40, 40, 12, 16], reason='structure_not_supported')])
        _, (result, info) = self.invoke(image, diag=diag)
        self.assertTrue(info['eligible'], info)
        np.testing.assert_array_equal(result[36:60, 36:56], 0)
        self.assertEqual(result[50, 65], 255)
        self.assertEqual(info['structure'], diag)
        self.assertEqual(info['unknown_regions'], [[36, 36, 20, 24]])

    def test_real_unknown_structure_is_locally_quarantined(self):
        image = scene()
        image[40:56, 40:52] = 240
        _, (result, info) = self.invoke(image)
        self.assertTrue(info['eligible'], info)
        self.assertTrue(info['structure']['rejections'])
        np.testing.assert_array_equal(result[36:60, 36:56], 0)
        self.assertEqual(result[50, 65], 255)

    def test_unknown_portrait_near_or_stuck_to_blue_terrain_stays_protected(self):
        image = scene()
        # 白脸位于同一大蓝地形中，结构helper拒绝无界蓝框；不得只保白脸。
        cv2.circle(image, (45, 60), 17, (210, 210, 210), -1)
        _, (result, info) = self.invoke(image)
        for box in info['unknown_regions']:
            x, y, w, h = box
            if info['eligible']:
                np.testing.assert_array_equal(result[y:y+h, x:x+w], 0)
        self.assertEqual(result[60, 45], 0)
        self.assertFalse(info['eligible'] and result[60, 20] != 0)

    def test_narrow_blue_bridge_cannot_promote_avatar_lobe_to_terrain(self):
        image = np.full((167, 167, 3), 80, np.uint8)
        image[15:85, 5:100] = color()
        cv2.circle(image, (133, 65), 21, color(), -1)
        image[64:67, 98:115] = color()  # 三像素桥，9px腐蚀后独立小蓝瓣。
        _, (result, info) = self.invoke(image, diag=evidence())
        self.assertTrue(info['eligible'], info)
        self.assertEqual(result[65, 133], 0)
        self.assertEqual(result[65, 105], 0)
        self.assertEqual(result[40, 45], 255)

    def test_known_structure_and_four_pixel_boundary_remain_blocked(self):
        structural = ring()
        structural[45:52, 45:52] = 0
        _, (result, info) = self.invoke(scene(), diag=evidence(), structural=structural)
        self.assertTrue(info['eligible'], info)
        self.assertEqual(result[48, 48], 0)
        self.assertEqual(result[48, 55], 0)
        self.assertEqual(result[48, 59], 255)

    def test_limited_rejected_and_unbounded_unknown_are_failclosed(self):
        cases = [evidence(limited=['candidate_budget']), evidence(reject_query=True),
                 evidence(rejections=[{'reason': 'unknown'}]),
                 evidence(rejections=[{'bbox': [-1, 5, 10, 20]}]),
                 evidence(rejections=[{'bbox': [1, 1, 100, 30]}])]
        for diag in cases:
            with self.subTest(diag=diag):
                old, (result, info) = self.invoke(scene(), diag=diag)
                self.assertFalse(info['eligible'])
                np.testing.assert_array_equal(result, old)
                self.assertIsNot(result, old)

    def test_pure_blue_too_large_cover_repeated_small_components_not_safe(self):
        images = [np.full((167, 167, 3), color(), np.uint8)]
        image = scene()
        image[100:155, 1:154] = color()
        images.append(image)  # 大于半ROI。
        image = np.full((167, 167, 3), 80, np.uint8)
        for y in (10, 55, 110):
            for x in (10, 55, 110):
                image[y:y+20, x:x+20] = color()
        images.append(image)  # 重复小蓝图标不能仅合并面积。
        for image in images:
            old, (result, info) = self.invoke(image, diag=evidence())
            self.assertFalse(info['eligible'], info)
            np.testing.assert_array_equal(result, old)

    def test_half_ring_gate_added_pixels_unknown_and_component_budgets(self):
        image = scene()
        image[80:] = color(3, 220, 220)
        old, (result, info) = self.invoke(image, diag=evidence())
        self.assertFalse(info['eligible'])
        self.assertEqual(info['reason'], 'query_mask_too_small')
        np.testing.assert_array_equal(result, old)
        cases = [LocalTerrainRetryBudget(max_added_pixels=1),
                 LocalTerrainRetryBudget(max_blue_components=1),
                 LocalTerrainRetryBudget(max_unknown_pixels=1)]
        for budget in cases:
            image = scene()
            image[125:132, 80:87] = color()
            diag = evidence(rejections=[dict(bbox=[40, 40, 12, 16], reason='unknown')])
            old, (result, info) = self.invoke(image, diag=diag, budget=budget)
            self.assertFalse(info['eligible'], info)
            self.assertIn(info['reason'], ('added_pixel_budget', 'blue_component_budget',
                                          'unknown_pixel_budget'))
            np.testing.assert_array_equal(result, old)

    def test_region_limits_and_unknown_touching_roi_are_not_silently_truncated(self):
        diag = evidence(rejections=[dict(bbox=[40, 40, 10, 15], reason='unknown'),
                                    dict(bbox=[80, 40, 10, 15], reason='unknown')])
        old, (result, info) = self.invoke(scene(), diag=diag,
                                         budget=LocalTerrainRetryBudget(max_unknown_regions=1))
        self.assertFalse(info['eligible'])
        self.assertEqual(info['reason'], 'unknown_region_budget')
        np.testing.assert_array_equal(result, old)
        diag = evidence(rejections=[dict(bbox=[0, 40, 10, 15], reason='unknown')])
        _, (_, info) = self.invoke(scene(), diag=diag)
        self.assertFalse(info['eligible'])
        self.assertEqual(info['reason'], 'unbounded_unknown_structure')
        image = np.full((167, 167, 3), 80, np.uint8)
        image[10:60, 5:75] = color()
        image[105:155, 90:160] = color()
        old, (result, info) = self.invoke(image, diag=evidence(),
                                         budget=LocalTerrainRetryBudget(max_terrain_regions=1))
        self.assertFalse(info['eligible'])
        self.assertEqual(info['reason'], 'terrain_region_budget')
        np.testing.assert_array_equal(result, old)

    def test_soft_deadline_discards_all_work_and_has_no_cross_frame_cache(self):
        with mock.patch('src.autopilot.icon_mask.time.perf_counter', side_effect=[0., .041]):
            old, (result, info) = self.invoke(scene(), diag=evidence())
        self.assertFalse(info['eligible'])
        self.assertEqual(info['reason'], 'time_budget')
        np.testing.assert_array_equal(result, old)
        _, (_, info) = self.invoke(scene(), diag=evidence())
        self.assertTrue(info['eligible'], info)
        empty = np.full((167, 167, 3), 80, np.uint8)
        old, (result, info) = self.invoke(empty, diag=evidence())
        self.assertFalse(info['eligible'])
        np.testing.assert_array_equal(result, old)

    def test_input_contract_and_budget_validation(self):
        image, base = scene(), ring()
        old = build_icon_query_mask(image, base)
        for roi, a, b in ((image[:-1], base, old), (image, base.astype(bool), old),
                          (image, base, np.full_like(base, 255)),
                          (image.astype(np.float32), base, old)):
            with self.assertRaises(ValueError):
                build_local_terrain_retry_mask(roi, a, b)
        for options in ({'max_added_pixels': 10_001}, {'max_seconds': .05},
                        {'max_terrain_regions': True}, {'max_unknown_pixels': 0}):
            with self.assertRaises(ValueError):
                LocalTerrainRetryBudget(**options)


if __name__ == '__main__':
    unittest.main()
