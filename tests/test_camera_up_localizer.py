"""分层合成地形/正立图标/原箭头的实际 SIFT 回归，不接运行时。"""

from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.autopilot.camera_up.contracts import FrameIdentity
from src.autopilot.camera_up.localizer import (BUDGET_SECONDS, CENTER, MAX_CORRIDOR_SIDE,
                                              SiftCameraUpLocalizer)
from src.autopilot.geometry import crop_minimap
from src.autopilot.localizer import QUERY_HALF, CorridorImage

SIDE = 167


class ManualClock:
    def __init__(self, value=10.0, tick=0.0):
        self.value, self.tick = value, tick

    def perf_counter(self):
        result = self.value
        self.value += self.tick
        return result


def identity(frame_id="frame-0", captured_at=10.0, **changes):
    return replace(FrameIdentity(frame_id, captured_at, "run", "route", "test-map", 1), **changes)


def terrain(seed=824, side=640):
    """纹理限制在 640²；亮度低于白色图标门槛，地形与叠加层独立。"""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(25, 190, (side // 8, side // 8), dtype=np.uint8)
    coarse = cv2.resize(coarse, (side, side), interpolation=cv2.INTER_CUBIC)
    fine = rng.integers(20, 195, (side, side), dtype=np.uint8)
    fine = cv2.GaussianBlur(fine, (0, 0), 0.8)
    gray = cv2.addWeighted(coarse, 0.65, fine, 0.35, 0)
    for _ in range(500):
        x, y = rng.integers(8, side - 8, 2)
        radius = int(rng.integers(2, 7))
        cv2.circle(gray, (int(x), int(y)), radius, int(rng.integers(30, 195)), -1, cv2.LINE_AA)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def roi_to_map(pixel_position=(320.0, 320.0), camera_yaw=90.0, scale=1.0):
    theta = math.radians(90.0 - camera_yaw)
    linear = scale * np.array(((math.cos(theta), -math.sin(theta)),
                              (math.sin(theta), math.cos(theta))))
    return np.column_stack((linear, np.asarray(pixel_position) - linear @ CENTER))


def frame_with_roi(roi):
    frame = np.full((1080, 1920, 3), 15, np.uint8)
    frame[40:207, 61:228] = roi
    return frame


def render(source, pixel_position=(320.0, 320.0), camera_yaw=90.0, *, scale=1.0,
           icons=True, arrow_yaw=25.0):
    matrix = roi_to_map(pixel_position, camera_yaw, scale)
    roi = cv2.warpAffine(source, matrix, (SIDE, SIDE),
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    if icons:
        inverse = cv2.invertAffineTransform(matrix)
        # 图标中心随地形投影，图案始终正立，绝非整张截图旋转。
        for world, color in (((275, 275), (240, 240, 240)),
                             ((370, 295), (0, 215, 255)),
                             ((350, 370), (240, 240, 240)),
                             ((280, 345), (235, 90, 20))):
            x, y = np.rint(inverse[:, :2] @ world + inverse[:, 2]).astype(int)
            if 9 <= x < SIDE - 9 and 9 <= y < SIDE - 9:
                cv2.ellipse(roi, (x, y), (4, 6), 0, 0, 360, color, -1, cv2.LINE_AA)
                cv2.line(roi, (x - 4, y + 5), (x + 4, y + 5), color, 2)
    angle = math.radians(arrow_yaw)
    forward = np.array((math.cos(angle), -math.sin(angle)))
    right = np.array((-forward[1], forward[0]))
    polygon = np.rint((CENTER + 11 * forward, CENTER - 7 * forward + 5 * right,
                       CENTER - 4 * forward, CENTER - 7 * forward - 5 * right)).astype(np.int32)
    cv2.fillConvexPoly(roi, polygon, (230, 230, 230), cv2.LINE_AA)
    return frame_with_roi(roi), matrix


def angle_error(actual, expected):
    return abs((actual - expected + 180.0) % 360.0 - 180.0)


class CameraUpLocalizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        cls.image = terrain()
        cls.corridor = CorridorImage(cls.image, 0.5, 100.0, 900.0)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.previous_threads)

    def assert_pose(self, fix, pixel_position, yaw, tolerance=1.8):
        self.assertTrue(fix.accepted, fix.to_dict())
        expected = self.corridor.to_world(*pixel_position)
        self.assertLess(math.dist(fix.position, expected), tolerance)
        self.assertLess(angle_error(fix.camera_yaw, yaw), 1.0)
        self.assertFalse(fix.absolute_verified)
        self.assertIsNone(fix.reference_frame_id)
        self.assertEqual(fix.method, "sift_similarity")
        self.assertGreaterEqual(fix.inliers, 8)
        self.assertLessEqual(fix.inliers, fix.matches)
        self.assertEqual(fix.diagnostics["uncertainty_kind"], "geometry_estimate")
        self.assertTrue(fix.diagnostics["compute_complete"])
        self.assertGreater(fix.position_sigma, 0)
        self.assertGreater(fix.angle_sigma, 0)

    def test_real_sift_cardinal_cross_zero_translation_and_scale(self):
        localizer = SiftCameraUpLocalizer(self.corridor)
        cases = (((320.0, 320.0), 0.0, 1.0), ((341.0, 305.0), 90.0, 1.0),
                 ((299.0, 344.0), -90.0, 1.0), ((320.0, 320.0), 180.0, 1.0),
                 ((326.0, 314.0), 359.0, 1.0), ((326.0, 314.0), 1.0, 1.0),
                 ((310.0, 310.0), 42.0, 0.88), ((334.0, 327.0), 231.0, 1.18))
        corridor_original = self.image.copy()
        for index, (position, yaw, scale) in enumerate(cases):
            with self.subTest(yaw=yaw, position=position, scale=scale):
                frame, _ = render(self.image, position, yaw, scale=scale)
                source = frame.copy()
                frame.setflags(write=False)
                fix = localizer.locate(frame, identity(f"multi-{index}", 10.0 + index))
                self.assert_pose(fix, position, yaw)
                np.testing.assert_array_equal(frame, source)
        np.testing.assert_array_equal(corridor_original, self.corridor.image)

    def test_pivot_keeps_player_position_and_raw_icon_pattern(self):
        localizer = SiftCameraUpLocalizer(self.corridor)
        positions = []
        for index, yaw in enumerate((0.0, 90.0, 180.0, 270.0)):
            frame, _ = render(self.image, camera_yaw=yaw, arrow_yaw=17.0)
            original_roi = crop_minimap(frame, QUERY_HALF).image.copy()
            fix = localizer.locate(frame, identity(f"pivot-{index}"))
            self.assert_pose(fix, (320.0, 320.0), yaw)
            positions.append(fix.position)
            np.testing.assert_array_equal(crop_minimap(frame, QUERY_HALF).image, original_roi)
        self.assertLess(max(math.dist(positions[0], p) for p in positions), 1.4)

    def test_prior_is_checked_at_transformed_center_and_search_expands_bounded(self):
        localizer = SiftCameraUpLocalizer(self.corridor)
        frame, _ = render(self.image, (320, 320), 180)
        near = self.corridor.to_world(325, 318)
        accepted = localizer.locate(frame, identity("near"), prior=near, search_radius=20)
        self.assert_pose(accepted, (320, 320), 180)
        far = self.corridor.to_world(345, 320)
        rejected = localizer.locate(frame, identity("far"), prior=far, search_radius=10)
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.reason, "center_outside_prior")
        expanded = localizer.locate(frame, identity("expand"),
                                    prior=self.corridor.to_world(80, 320), search_radius=540)
        self.assert_pose(expanded, (320, 320), 180)
        self.assertEqual(expanded.diagnostics["searched_windows"], 2)

    def test_blank_single_icon_and_repeated_texture_reject(self):
        blank = np.full_like(self.image, 70)
        icon_map = blank.copy()
        cv2.ellipse(icon_map, (370, 320), (9, 12), 0, 0, 360, (240, 240, 240), -1)
        # 重复地形的相同描述子产生竞争，不能靠八个重复方向计入唯一匹配。
        patch = terrain(seed=991, side=80)
        repeated = np.tile(patch, (8, 8, 1))
        for name, image, masking in (("blank", blank, True), ("icon", icon_map, True),
                                     ("unmasked_icon", icon_map, False), ("repeat", repeated, True)):
            with self.subTest(scene=name):
                corridor = CorridorImage(image, 0.5, 100.0, 900.0)
                frame, _ = render(image, icons=False)
                result = SiftCameraUpLocalizer(corridor, icon_mask_enabled=masking).locate(frame, identity(name))
                self.assertFalse(result.accepted, result.to_dict())
                self.assertIsNone(result.position)

    def test_competing_distributed_terrain_models_reject(self):
        first, _ = render(self.image, (210, 210), 90, icons=False)
        second, _ = render(self.image, (430, 430), 90, icons=False)
        first_roi = crop_minimap(first, QUERY_HALF).image.copy()
        second_roi = crop_minimap(second, QUERY_HALF).image
        ys, xs = np.mgrid[:SIDE, :SIDE]
        sectors = np.floor((np.arctan2(ys - CENTER[1], xs - CENTER[0]) + np.pi) / (np.pi / 4)).astype(int)
        selected = sectors % 2 == 0
        first_roi[selected] = second_roi[selected]
        result = SiftCameraUpLocalizer(self.corridor).locate(frame_with_roi(first_roi), identity("competing"))
        self.assertFalse(result.accepted, result.to_dict())
        self.assertIsNone(result.position)

    def test_scale_outside_candidate_range_rejects(self):
        localizer = SiftCameraUpLocalizer(self.corridor)
        frame, _ = render(self.image, camera_yaw=25, scale=1.5)
        fix = localizer.locate(frame, identity("scale"))
        self.assertFalse(fix.accepted, fix.to_dict())
        self.assertIn(fix.reason, ("scale", "few_unique_matches", "few_inliers"))

    def test_mask_option_reports_effective_pixels_without_mutation(self):
        frame, _ = render(self.image, camera_yaw=35)
        results = [SiftCameraUpLocalizer(self.corridor, icon_mask_enabled=enabled).locate(
                   frame, identity(f"mask-{enabled}")) for enabled in (False, True)]
        for result in results:
            self.assert_pose(result, (320, 320), 35)
        self.assertEqual(results[0].diagnostics["excluded_pixels"], 0)
        self.assertGreater(results[1].diagnostics["excluded_pixels"], 0)
        self.assertGreater(results[1].diagnostics["valid_pixels"], 6000)
        self.assertLessEqual(results[1].diagnostics["query_keypoints"], 600)

    def test_deadline_and_oversize_corridor_never_accept_partial_search(self):
        frame, _ = render(self.image)
        clock = ManualClock(tick=BUDGET_SECONDS + 0.01)
        result = SiftCameraUpLocalizer(self.corridor, clock=clock).locate(frame, identity())
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "incomplete")
        self.assertFalse(result.diagnostics["compute_complete"])
        wide = np.zeros((100, MAX_CORRIDOR_SIDE + 1, 3), np.uint8)
        localizer = SiftCameraUpLocalizer(CorridorImage(wide, 1.0, 0, 100))
        result = localizer.locate(frame, identity())
        self.assertEqual(result.reason, "incomplete")
        self.assertEqual(result.diagnostics["incomplete_reason"], "corridor_budget")
        self.assertIsNone(localizer._base)

    def test_invalid_frame_and_invalid_prior_reject(self):
        localizer = SiftCameraUpLocalizer(self.corridor)
        for frame in (None, np.zeros((10, 10, 3), np.uint8), np.zeros((1080, 1920), np.uint8)):
            with self.subTest(shape=getattr(frame, "shape", None)):
                self.assertFalse(localizer.locate(frame, identity()).accepted)
        frame, _ = render(self.image)
        for prior, radius in (((float("nan"), 2), 30), ((1, 2), -1), (None, 30)):
            result = localizer.locate(frame, identity(), prior=prior, search_radius=radius)
            self.assertFalse(result.accepted)


if __name__ == "__main__":
    unittest.main()
