"""SIFT 图标掩膜的合成契约；不依赖截图、任务框架或真实游戏输入。"""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.autopilot.geometry import MinimapRoi, crop_minimap, ring_mask  # noqa: E402
from src.autopilot.icon_mask import (  # noqa: E402
    WHITE_ICON_MAX_SATURATION, WHITE_ICON_MIN_VALUE, build_icon_query_mask,
    recover_blue_terrain_query_mask,
)
from src.autopilot.localizer import (  # noqa: E402
    QUERY_HALF, QUERY_R_IN, QUERY_R_OUT, CorridorImage, SiftCorridorLocalizer, create_localizer,
)

SIDE = 2 * QUERY_HALF + 1
CENTER = (QUERY_HALF + 0.5, float(QUERY_HALF))
POINTS = ((40, 83), (83, 37), (128, 83), (83, 130), (48, 48), (118, 48),
          (48, 118), (118, 118), (83, 15), (150, 83), (83, 150), (15, 83))
FIX_KEYS = {"position", "sigma", "captured_at", "inliers", "second", "matches", "keypoints",
            "accepted", "backend", "reason", "elapsed_ms"}


def background():
    return np.full((SIDE, SIDE, 3), 80, np.uint8)


def color(h, s, v):
    return cv2.cvtColor(np.array([[[h, s, v]]], np.uint8), cv2.COLOR_HSV2BGR)[0, 0]


def fixed_ring():
    return ring_mask(SIDE, CENTER, QUERY_R_IN, QUERY_R_OUT)


def icon_scene():
    image, seeds = background(), np.zeros((SIDE, SIDE), np.uint8)
    # 白、金、蓝，以及跨 HSV 两端的红色。
    colors = ((0, 0, 240), (25, 220, 240), (110, 220, 220), (3, 220, 220), (175, 220, 220))
    for (x, y), hsv in zip(POINTS, colors):
        image[y - 3:y + 4, x - 3:x + 4] = color(*hsv)
        seeds[y - 3:y + 4, x - 3:x + 4] = 255
    return image, seeds


def expected_mask(seeds, ring):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    blocked = cv2.dilate(cv2.bitwise_and(seeds, ring), kernel)
    return cv2.bitwise_and(ring, cv2.bitwise_not(blocked))


def frame_with_roi(image):
    frame = np.full((1080, 1920, 3), 80, np.uint8)
    frame[123 - QUERY_HALF:124 + QUERY_HALF, 144 - QUERY_HALF:145 + QUERY_HALF] = image
    return frame


class MaskConsumer:
    """在实际 detectAndCompute 调用位置按掩膜选点，避免依赖 OpenCV 特征排序。"""

    def __init__(self, points=POINTS):
        self.points = points
        self.calls = []

    def detectAndCompute(self, gray, mask):
        self.calls.append((gray.copy(), mask))
        kept = [(i, x, y) for i, (x, y) in enumerate(self.points) if mask[y, x]]
        keypoints = [cv2.KeyPoint(float(x), float(y), 3.0) for _, x, y in kept]
        if not kept:
            return keypoints, None
        descriptors = np.zeros((len(kept), 128), np.float32)
        descriptors[:, 0] = [i for i, _, _ in kept]
        return keypoints, descriptors


def localizer(**options):
    corridor = CorridorImage(np.full((256, 256, 3), 80, np.uint8), 1.0, 0.0, 256.0)
    loc = create_localizer("sift", corridor, **options)
    loc._sift = MaskConsumer()
    points = np.array(POINTS, np.float32) - np.array(CENTER, np.float32) + (128.0, 128.0)
    loc._gather = mock.Mock(return_value=(points, np.zeros((len(POINTS), 128), np.float32)))

    def pairs(query, _train, k):
        assert k == 2
        return [[cv2.DMatch(i, int(row[0]), 1.0),
                 cv2.DMatch(i, (int(row[0]) + 1) % len(POINTS), 10.0)]
                for i, row in enumerate(query)]

    loc._matcher = mock.Mock()
    loc._matcher.knnMatch.side_effect = pairs
    return loc


class IconMaskTests(unittest.TestCase):
    def test_ring_is_preserved_without_icons_and_outside_candidates_do_not_bleed_in(self):
        ring, image = fixed_ring(), background()
        np.testing.assert_array_equal(build_icon_query_mask(image, ring), ring)
        image[ring == 0] = color(25, 220, 240)
        np.testing.assert_array_equal(build_icon_query_mask(image, ring), ring)

    def test_only_icon_pixels_and_dilation_change_without_mutating_inputs(self):
        image, seeds = icon_scene()
        ring = fixed_ring()
        original_image, original_ring = image.copy(), ring.copy()
        image.setflags(write=False)
        ring.setflags(write=False)
        mask = build_icon_query_mask(image, ring)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask.shape, ring.shape)
        np.testing.assert_array_equal(mask, expected_mask(seeds, ring))
        np.testing.assert_array_equal(mask[ring == 0], 0)
        for x, y in POINTS[:5]:
            self.assertEqual(mask[y, x], 0)
            self.assertEqual(mask[y, x + 6], 0)  # 覆盖图标外沿抗锯齿/光晕。
        np.testing.assert_array_equal(image, original_image)
        np.testing.assert_array_equal(ring, original_ring)

    def test_white_thresholds_are_inclusive(self):
        for saturation, value, masked in (
            (WHITE_ICON_MAX_SATURATION, WHITE_ICON_MIN_VALUE, True),
            (WHITE_ICON_MAX_SATURATION + 1, 255, False),
            (0, WHITE_ICON_MIN_VALUE - 1, False),
        ):
            with self.subTest(saturation=saturation, value=value):
                image = background()
                image[80:87, 37:44] = color(60, saturation, value)
                mask = build_icon_query_mask(image, fixed_ring())
                self.assertEqual(mask[83, 40] == 0, masked)

    def test_large_or_long_white_terrain_survives_before_ring_clipping(self):
        # 大陆、面积超标但尺寸较小的亮块、面积小但过长的海岸，以及被中心盘切开的地形。
        terrain_regions = ((slice(10, 70), slice(25, 140)),
                           (slice(35, 59), slice(35, 59)),
                           (slice(75, 79), slice(35, 132)),
                           (slice(35, 132), slice(75, 79)),
                           (slice(78, 89), slice(50, 118)))
        for region in terrain_regions:
            with self.subTest(region=region):
                image, ring = background(), fixed_ring()
                image[region] = 230
                # 同帧保留一个独立的白图标，不能靠全关白色掩膜通过测试。
                image[128:135, 125:132] = 240
                seeds = np.zeros_like(ring)
                seeds[128:135, 125:132] = 255
                mask = build_icon_query_mask(image, ring)
                np.testing.assert_array_equal(mask, expected_mask(seeds, ring))
                np.testing.assert_array_equal(mask[region], ring[region])
                self.assertEqual(mask[131, 128], 0)

    def test_invalid_shapes_and_types_are_not_resized_or_broadcast(self):
        image, ring = background(), fixed_ring()
        invalid = ((image[:, :-1], ring), (image[:-1], ring), (image, ring[:1]),
                   (image, ring[:, :, None]), (image, ring.astype(np.float32)),
                   (image[:, :, 0], ring), (image.astype(np.float32), ring),
                   (image[:0], ring[:0]))
        for roi, mask in invalid:
            with self.subTest(image=roi.shape, mask=mask.shape, dtype=mask.dtype):
                with self.assertRaises(ValueError):
                    build_icon_query_mask(roi, mask)


def blue_terrain_scene():
    image = background()
    image[10:100, 1:154] = color(110, 220, 220)
    # 内环的白图标与文字孔、外环UI，以及独立蓝图标，均不能因恢复地形被开放。
    image[45:52, 65:72] = 240
    image[57:64, 107:114] = 80
    image[20:27, 80:87] = 240
    image[125:132, 80:87] = color(110, 220, 220)
    return image


class BlueTerrainRecoveryTests(unittest.TestCase):
    def test_recovery_is_only_eroded_same_frame_core_in_fixed_inner_ring(self):
        image, ring = blue_terrain_scene(), fixed_ring()
        coarse = build_icon_query_mask(image, ring)
        self.assertLess(np.count_nonzero(coarse), .5 * np.count_nonzero(ring))
        originals = [a.copy() for a in (image, ring, coarse)]
        for a in (image, ring, coarse):
            a.setflags(write=False)
        result, diag = recover_blue_terrain_query_mask(image, ring, coarse)
        self.assertTrue(diag['applied'])
        self.assertGreaterEqual(np.count_nonzero(result), .5 * np.count_nonzero(ring))
        self.assertEqual(result[50, 50], 255)
        self.assertEqual(result[48, 68], 0)  # 白图标。
        self.assertEqual(result[48, 74], 0)  # 原9px保护带。
        self.assertEqual(result[60, 110], 0)  # 非蓝文字孔。
        self.assertEqual(result[60, 104], 0)  # 孔周围4px内核边界。
        self.assertEqual(result[23, 83], 0)  # 外环UI。
        self.assertEqual(result[128, 83], 0)  # 独立蓝图标。
        yy, xx = np.ogrid[:SIDE, :SIDE]
        outer = (xx - CENTER[0]) ** 2 + (yy - CENTER[1]) ** 2 > 60 ** 2
        np.testing.assert_array_equal(result[outer], coarse[outer])
        np.testing.assert_array_equal(result[ring == 0], 0)
        self.assertTrue(np.all(result[coarse != 0] == 255))
        for a, before in zip((image, ring, coarse), originals):
            np.testing.assert_array_equal(a, before)

    def test_small_colored_icons_and_uniform_cover_never_trigger_recovery(self):
        ring = fixed_ring()
        images = [icon_scene()[0]]
        for hsv in ((110, 220, 220), (25, 220, 240), (3, 220, 220)):
            image = background()
            image[:] = color(*hsv)
            images.append(image)
        for image in images:
            coarse = build_icon_query_mask(image, ring)
            result, diag = recover_blue_terrain_query_mask(image, ring, coarse)
            np.testing.assert_array_equal(result, coarse)
            self.assertFalse(diag['applied'])

    def test_structure_remains_protected_and_budget_rejection_cannot_retry_unmasked(self):
        image, ring = blue_terrain_scene(), fixed_ring()
        coarse = build_icon_query_mask(image, ring)
        structure = ring.copy()
        structure[44:57, 44:57] = 0
        with mock.patch('src.autopilot.aa_icon_mask.build_structural_mask',
                        return_value=(structure, {'reject_query': False, 'limited': []})):
            result, _ = recover_blue_terrain_query_mask(image, ring, coarse)
        self.assertEqual(result[50, 50], 0)
        for diagnostic in ({'reject_query': True, 'limited': []},
                           {'reject_query': False, 'limited': ['candidate_budget']},
                           {'reject_query': False, 'limited': ['local_pixel_budget']}):
            with self.subTest(diagnostic=diagnostic), \
                    mock.patch('src.autopilot.aa_icon_mask.build_structural_mask',
                               return_value=(ring, diagnostic)):
                loc = localizer(icon_mask_enabled=True)
                fix = loc.locate(frame_with_roi(image), 2.)
            self.assertEqual(fix.reason, 'query_mask_too_small')
            self.assertTrue(loc.last_query_mask['recovery']['reject_query'])
            self.assertEqual(loc._sift.calls, [])

    def test_localizer_uses_recovered_mask_once_and_does_not_cache_it(self):
        loc = localizer(icon_mask_enabled=True)
        image = blue_terrain_scene()
        loc.locate(frame_with_roi(image), 2.)
        self.assertTrue(loc.last_query_mask['recovery']['applied'])
        self.assertEqual(len(loc._sift.calls), 1)
        self.assertIsNot(loc._sift.calls[0][1], loc._mask)
        loc.locate(frame_with_roi(background()), 3.)
        self.assertNotIn('recovery', loc.last_query_mask)
        np.testing.assert_array_equal(loc._sift.calls[-1][1], loc._mask)

    def test_recovery_still_requires_half_ring_and_normal_feature_gate(self):
        image = blue_terrain_scene()
        image[100:] = color(3, 220, 220)
        loc = localizer(icon_mask_enabled=True)
        fix = loc.locate(frame_with_roi(image), 2.)
        self.assertTrue(loc.last_query_mask['recovery']['applied'])
        self.assertEqual(fix.reason, 'query_mask_too_small')
        self.assertEqual(loc._sift.calls, [])
        loc = localizer(icon_mask_enabled=True)
        loc._sift = MaskConsumer(())
        fix = loc.locate(frame_with_roi(blue_terrain_scene()), 2.)
        self.assertEqual(fix.reason, 'few_query_keypoints')
        self.assertEqual(len(loc._sift.calls), 1)
        loc._gather.assert_not_called()
        loc._matcher.knnMatch.assert_not_called()

    def test_other_colors_inside_terrain_keep_original_dilation(self):
        for hsv in ((25, 220, 240), (3, 220, 220), (175, 220, 220)):
            with self.subTest(hsv=hsv):
                image, ring = blue_terrain_scene(), fixed_ring()
                image[45:52, 65:72] = color(*hsv)
                coarse = build_icon_query_mask(image, ring)
                result, diagnostic = recover_blue_terrain_query_mask(image, ring, coarse)
                self.assertTrue(diagnostic['applied'])
                self.assertEqual(result[48, 68], 0)
                self.assertEqual(result[48, 74], 0)

    def test_minimum_bounded_extension_only_when_sixty_pixel_core_is_insufficient(self):
        image, ring = blue_terrain_scene(), fixed_ring()
        core60, _ = recover_blue_terrain_query_mask(image, ring, np.zeros_like(ring))
        yy, xx = np.ogrid[:SIDE, :SIDE]
        squared = (xx-CENTER[0])**2+(yy-CENTER[1])**2
        coarse = core60.copy()
        outer = np.flatnonzero((ring > 0) & (squared > 68**2))
        coarse.flat[outer[:9300-int(np.count_nonzero(coarse))]] = 255
        result, diagnostic = recover_blue_terrain_query_mask(image, ring, coarse)
        self.assertEqual(diagnostic['recovery_radius_px'], 61)
        self.assertLessEqual(diagnostic['additional_core_pixels'], 512)
        self.assertGreaterEqual(np.count_nonzero(result), .5*np.count_nonzero(ring))
        np.testing.assert_array_equal(result[squared > 68**2], coarse[squared > 68**2])
        # 原60px已足门时逐像素保持旧结果，不因可恢复更多纹理而继续扩大。
        stable, stable_diagnostic = recover_blue_terrain_query_mask(image, ring, result)
        np.testing.assert_array_equal(stable, result)
        self.assertEqual(stable_diagnostic['reason'], 'coarse_sufficient')
        too_little, diagnostic = recover_blue_terrain_query_mask(image, ring, np.zeros_like(ring))
        np.testing.assert_array_equal(too_little, core60)
        self.assertEqual(diagnostic['additional_core_pixels'], 0)

    def test_invalid_recovery_geometry_and_types_are_rejected(self):
        image, ring = blue_terrain_scene(), fixed_ring()
        coarse = build_icon_query_mask(image, ring)
        invalid = ((None, ring, coarse), (image.astype(np.float32), ring, coarse),
                   (image[:-1], ring, coarse), (image, ring[:1], coarse),
                   (image, ring.astype(np.float32), coarse), (image, ring, coarse.astype(bool)),
                   (image, ring, np.full_like(coarse, 1)),
                   (image, ring, np.full_like(coarse, 255)))
        for frame, base, mask in invalid:
            with self.assertRaises(ValueError):
                recover_blue_terrain_query_mask(frame, base, mask)

    def test_explicit_mask_still_rejects_without_recovery(self):
        loc = localizer(icon_mask_enabled=True)
        mask = np.zeros_like(loc._mask)
        with mock.patch('src.autopilot.localizer.recover_blue_terrain_query_mask') as recovery:
            fix = loc._locate_roi(MinimapRoi(blue_terrain_scene(), CENTER, 1.), 2., 0., query_mask=mask)
        self.assertEqual(fix.reason, 'query_mask_too_small')
        recovery.assert_not_called()
        self.assertEqual(loc._sift.calls, [])


class SiftIconMaskTests(unittest.TestCase):
    def test_default_and_explicit_off_keep_original_query_and_fix_values(self):
        image, _ = icon_scene()
        frame = frame_with_roi(image)
        original = frame.copy()
        frame.setflags(write=False)
        fixes = []
        with mock.patch("src.autopilot.localizer.build_icon_query_mask",
                        side_effect=AssertionError("关闭时不应调用颜色分割")), \
                mock.patch("time.perf_counter", return_value=42.0):
            for options in ({}, {"icon_mask_enabled": False}):
                loc = localizer(**options)
                self.assertIsInstance(loc, SiftCorridorLocalizer)
                self.assertFalse(loc.icon_mask_enabled)
                fix = loc.locate(frame, 2.0)
                self.assertTrue(fix.accepted, fix.to_dict())
                gray, mask = loc._sift.calls[0]
                self.assertIs(mask, loc._mask)
                np.testing.assert_array_equal(mask, fixed_ring())
                np.testing.assert_array_equal(gray, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
                self.assertEqual(fix.keypoints, len(POINTS))
                fixes.append(fix.to_dict())
        self.assertEqual(fixes[0], fixes[1])
        np.testing.assert_array_equal(frame, original)

    def test_opt_in_changes_the_sift_consumer_and_keeps_report_contract(self):
        image, seeds = icon_scene()
        frame, original = frame_with_roi(image), image.copy()
        off, on = localizer(), localizer(icon_mask_enabled=True)
        a, b = off.locate(frame, 2.0), on.locate(frame, 2.0)
        self.assertTrue(a.accepted and b.accepted)
        self.assertEqual(a.keypoints, len(POINTS))
        self.assertEqual(b.keypoints, len(POINTS) - 5)
        self.assertEqual(b.matches, b.keypoints)
        np.testing.assert_array_equal(on._sift.calls[0][1], expected_mask(seeds, off._mask))
        np.testing.assert_array_equal(on._sift.calls[0][0], off._sift.calls[0][0])
        np.testing.assert_array_equal(on._mask, off._mask)
        np.testing.assert_array_equal(crop_minimap(frame, QUERY_HALF).image, original)
        diagnostic = on.last_query_mask
        self.assertIs(diagnostic["enabled"], True)
        self.assertGreater(diagnostic["excluded_pixels"], 0)
        self.assertEqual(diagnostic["ring_pixels"], diagnostic["valid_pixels"] + diagnostic["excluded_pixels"])
        for key in ("ring_pixels", "valid_pixels", "excluded_pixels"):
            self.assertIs(type(diagnostic[key]), int)
        report = b.to_dict()
        self.assertEqual(set(report), FIX_KEYS)
        for key in ("keypoints", "matches", "inliers", "second"):
            self.assertIs(type(report[key]), int)
        self.assertIs(type(report["accepted"]), bool)
        self.assertTrue(all(type(value) is float for value in report["position"]))
        json.dumps(report, allow_nan=False)
        json.dumps(diagnostic, allow_nan=False)

    def test_mask_is_rebuilt_for_each_frame_and_invalid_frame_clears_counts(self):
        loc = localizer(icon_mask_enabled=True)
        for index, (x, y) in enumerate(POINTS[:2]):
            image = background()
            image[y - 3:y + 4, x - 3:x + 4] = 240
            loc.locate(frame_with_roi(image), float(index))
            mask = loc._sift.calls[-1][1]
            self.assertEqual(mask[y, x], 0)
            other_x, other_y = POINTS[1 - index]
            self.assertEqual(mask[other_y, other_x], 255)
        loc.locate(frame_with_roi(background()), 2.0)
        np.testing.assert_array_equal(loc._sift.calls[-1][1], loc._mask)
        self.assertEqual(loc.last_query_mask["excluded_pixels"], 0)
        fix = loc.locate(None, 3.0)
        self.assertEqual(fix.reason, "frame_invalid")
        self.assertEqual(loc.last_query_mask["valid_pixels"], 0)
        self.assertEqual(loc.last_query_mask["excluded_pixels"], 0)
        self.assertEqual(len(loc._sift.calls), 3)

    def test_resampled_roi_is_the_same_frame_used_for_mask_and_gray(self):
        image, _ = icon_scene()
        frame = frame_with_roi(image)
        for width, height in ((1920, 1080), (1280, 720)):
            with self.subTest(size=(width, height)):
                source = cv2.resize(frame, (width, height))
                original = source.copy()
                loc = localizer(icon_mask_enabled=True, clahe=True)
                with mock.patch("src.autopilot.localizer.build_icon_query_mask",
                                wraps=build_icon_query_mask) as builder:
                    loc.locate(source, 2.0)
                self.assertEqual(builder.call_count, 1)
                roi_image, ring = builder.call_args.args
                self.assertEqual(roi_image.shape, (SIDE, SIDE, 3))
                self.assertEqual(ring.shape, roi_image.shape[:2])
                np.testing.assert_array_equal(roi_image, crop_minimap(source, QUERY_HALF).image)
                gray, mask = loc._sift.calls[0]
                np.testing.assert_array_equal(gray, loc._gray(roi_image))
                np.testing.assert_array_equal(mask, build_icon_query_mask(roi_image, ring))
                np.testing.assert_array_equal(source, original)

    def test_mismatched_crop_is_rejected_before_feature_extraction(self):
        loc = localizer(icon_mask_enabled=True)
        roi = MinimapRoi(background()[:-1], CENTER, 1.0)
        with mock.patch("src.autopilot.localizer.crop_minimap", return_value=roi):
            fix = loc.locate(object(), 2.0)
        self.assertFalse(fix.accepted)
        self.assertEqual(fix.reason, "query_mask_shape_mismatch")
        self.assertEqual(loc._sift.calls, [])
        loc._gather.assert_not_called()

    def test_heavy_occlusion_is_rejected_without_unmasked_retry(self):
        loc = localizer(icon_mask_enabled=True)
        image = background()
        image[:] = color(25, 220, 240)
        fix = loc.locate(frame_with_roi(image), 2.0)
        self.assertFalse(fix.accepted)
        self.assertIsNone(fix.position)
        self.assertEqual(fix.reason, "query_mask_too_small")
        self.assertEqual(loc.last_query_mask["valid_pixels"], 0)
        self.assertEqual(loc._sift.calls, [])
        loc._gather.assert_not_called()
        loc._matcher.knnMatch.assert_not_called()
        self.assertEqual(set(fix.to_dict()), FIX_KEYS)
        json.dumps(fix.to_dict(), allow_nan=False)

    def test_exactly_half_valid_reaches_sift_but_less_than_half_is_rejected(self):
        loc = localizer(icon_mask_enabled=True)
        indices = np.flatnonzero(loc._mask)
        self.assertEqual(len(indices) % 2, 0)
        for keep in (len(indices) // 2 - 1, len(indices) // 2):
            with self.subTest(keep=keep):
                mask = np.zeros_like(loc._mask)
                mask.flat[indices[:keep]] = 255
                loc._sift = mock.Mock()
                loc._sift.detectAndCompute.return_value = ([], None)
                with mock.patch("src.autopilot.localizer.build_icon_query_mask", return_value=mask):
                    fix = loc.locate(frame_with_roi(background()), 2.0)
                self.assertFalse(fix.accepted)
                if keep * 2 < len(indices):
                    self.assertEqual(fix.reason, "query_mask_too_small")
                    loc._sift.detectAndCompute.assert_not_called()
                else:
                    self.assertEqual(fix.reason, "few_query_keypoints")
                    loc._sift.detectAndCompute.assert_called_once()

    def test_masked_keypoint_shortage_uses_normal_rejection_without_retry(self):
        loc = localizer(icon_mask_enabled=True)
        loc._sift = MaskConsumer(POINTS[:6])
        image, _ = icon_scene()
        fix = loc.locate(frame_with_roi(image), 2.0)
        self.assertFalse(fix.accepted)
        self.assertIsNone(fix.position)
        self.assertEqual(fix.reason, "few_query_keypoints")
        self.assertEqual(fix.keypoints, 1)
        self.assertGreater(loc.last_query_mask["valid_pixels"], 0.5 * loc.last_query_mask["ring_pixels"])
        self.assertEqual(len(loc._sift.calls), 1)
        loc._gather.assert_not_called()
        loc._matcher.knnMatch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
