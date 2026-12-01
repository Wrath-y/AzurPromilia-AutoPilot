"""方案 B 感知层：箭头朝向、小地图视觉里程计、SIFT 走廊定位、方案 C 预留（纯离线，合成数据）。"""
import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.autopilot.arrow import ArrowReader, ROI_HALF  # noqa: E402
from src.autopilot.geometry import world_from_image, wrap180  # noqa: E402
from src.autopilot.localizer import (CorridorImage, LocalizerUnavailable, SiftCorridorLocalizer,  # noqa: E402
                                     create_localizer, loftr_status)
from src.autopilot.odometry import MinimapOdometry  # noqa: E402


def texture(h, w, seed):
    """程序化地形：多尺度噪声 + 随机圆/矩形，给 SIFT 和相位相关足够结构。"""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    for sigma, amp in ((24, 60), (8, 35), (2.5, 18)):
        noise = rng.normal(0, 1, (h, w, 3)).astype(np.float32)
        img += amp * cv2.GaussianBlur(noise, (0, 0), sigma) * (sigma ** 0.5)
    img = img - img.min()
    img = img / img.max() * 150 + 50
    out = img.astype(np.uint8)
    for _ in range(int(h * w / 2500)):
        color = tuple(int(c) for c in rng.integers(30, 230, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.circle(out, (x, y), int(rng.integers(3, 12)), color, -1)
        else:
            cv2.rectangle(out, (x, y), (x + int(rng.integers(4, 18)), y + int(rng.integers(4, 18))), color, -1)
    return out


def frame_with_minimap(patch):
    """把以 ROI 中心为玩家位置的方形图贴进 1080p 帧（与 crop_minimap 的取法一致）。"""
    frame = np.full((1080, 1920, 3), 40, np.uint8)
    half = patch.shape[0] // 2
    frame[123 - half:123 - half + patch.shape[0], 144 - half:144 - half + patch.shape[1]] = patch
    return frame


def sample(corridor_img, u, v, half):
    """从走廊图取以 (u, v) 为玩家（像素中心约定）的小地图块，真圆心落在块内 (half+0.5, half)。"""
    m = np.array([[1.0, 0.0, u - (half + 0.5)], [0.0, 1.0, v - half]], np.float64)
    side = 2 * half + 1
    return cv2.warpAffine(corridor_img, m, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


class ArrowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = ArrowReader()
        cls.background = texture(220, 220, 3)

    def composite(self, heading, rng, dx=0.0, dy=0.0):
        col, al = self.reader.render(heading, 0.46 * rng.uniform(0.95, 1.05), dx=dx, dy=dy, return_alpha=True)
        side = 2 * ROI_HALF + 1
        y0, x0 = int(rng.integers(0, 180)), int(rng.integers(0, 180))
        patch = self.background[y0:y0 + side, x0:x0 + side].astype(np.float32)
        # 背景压成偏绿，避免程序化纹理里的金色块冒充箭头
        patch[..., 2] *= 0.55
        out = col + patch * (1.0 - al[..., None]) + rng.normal(0, 2.0, patch.shape)
        return np.clip(out, 0, 255).astype(np.uint8)

    def test_angle_convention(self):
        self.assertEqual(world_from_image(90.0), 270.0)
        self.assertAlmostEqual(wrap180(350.0), -10.0)

    def test_synthetic_rotations_are_accurate(self):
        rng = np.random.default_rng(1)
        errors, accepted = [], 0
        for _ in range(120):
            truth = float(rng.uniform(0, 360))
            reading = self.reader.read_roi(self.composite(truth, rng, *rng.uniform(-0.5, 0.5, 2)))
            if reading.accepted:
                accepted += 1
                errors.append(abs(wrap180(reading.heading - truth)))
        self.assertGreaterEqual(accepted, 100)
        self.assertLess(float(np.percentile(errors, 95)), 4.0)
        self.assertLess(max(errors), 10.0)

    def test_cardinal_directions_in_full_frame(self):
        rng = np.random.default_rng(2)
        for truth in (0.0, 90.0, 180.0, 270.0):
            roi = self.composite(truth, rng)
            frame = np.full((1080, 1920, 3), 60, np.uint8)
            frame[123 - ROI_HALF:123 + ROI_HALF + 1, 144 - ROI_HALF:144 + ROI_HALF + 1] = roi
            reading = self.reader.read_frame(frame)
            self.assertTrue(reading.accepted, reading.reason)
            self.assertLess(abs(wrap180(reading.heading - truth)), 4.0)

    def test_rejects_frames_without_arrow(self):
        reading = self.reader.read_frame(np.full((1080, 1920, 3), 90, np.uint8))
        self.assertFalse(reading.accepted)
        self.assertIsNone(reading.heading)
        self.assertFalse(self.reader.read_frame(None).accepted)

    def test_non_1080p_frame_is_resampled(self):
        rng = np.random.default_rng(4)
        roi = self.composite(123.0, rng)
        frame = np.full((1080, 1920, 3), 60, np.uint8)
        frame[123 - ROI_HALF:123 + ROI_HALF + 1, 144 - ROI_HALF:144 + ROI_HALF + 1] = roi
        big = cv2.resize(frame, (2560, 1440), interpolation=cv2.INTER_CUBIC)
        a, b = self.reader.read_frame(frame), self.reader.read_frame(big)
        self.assertTrue(a.accepted and b.accepted)
        self.assertLess(abs(wrap180(a.heading - b.heading)), 3.0)


class OdometryTests(unittest.TestCase):
    PPU = 0.472

    def run_pair(self, shift, *, overlay=True, predicted=None, moving=None):
        corridor = texture(700, 700, 9)
        odo = MinimapOdometry(self.PPU, min_interval=0.0)
        frames = []
        for k, t in enumerate((0.0, 0.55)):
            # 玩家从 (350, 350) 出发；地形相对 ROI 的平移 = -玩家像素位移
            u = 350.0 - shift[0] * k
            v = 350.0 - shift[1] * k
            patch = sample(corridor, u, v, 80)
            if overlay:
                # 静态叠加物：中心箭头块 + 一个固定暗扇区，两帧完全相同
                cv2.circle(patch, (80, 80), 9, (40, 190, 250), -1)
                wedge = np.zeros(patch.shape[:2], np.uint8)
                cv2.ellipse(wedge, (80, 80), (70, 70), 0, -120, -60, 255, -1)
                patch[wedge > 0] = (patch[wedge > 0] * 0.8).astype(np.uint8)
            frames.append((frame_with_minimap(patch), t))
        self.assertIsNone(odo.update(frames[0][0], frames[0][1]))
        moving = (predicted is not None) if moving is None else moving
        return odo.update(frames[1][0], frames[1][1], predicted_velocity=predicted, moving_expected=moving)

    def test_recovers_subpixel_shift_and_world_velocity(self):
        reading = self.run_pair((7.3, -4.6), overlay=False)
        self.assertIsNotNone(reading)
        self.assertTrue(reading.accepted, reading.to_dict())
        self.assertAlmostEqual(reading.shift_px[0], 7.3, delta=0.35)
        self.assertAlmostEqual(reading.shift_px[1], -4.6, delta=0.35)
        # 地形右移 → 玩家向西；地形上移 → 玩家向南
        self.assertLess(reading.velocity[0], 0)
        self.assertLess(reading.velocity[1], 0)
        self.assertAlmostEqual(reading.velocity[0], -7.3 / self.PPU / 0.55, delta=1.5)

    def test_static_overlay_needs_motion_hint(self):
        # 无任何运动信息时静态叠加物的零位移峰占优（如实报"没动"）；
        # 只要告诉它"预期在动"，零位移附近就被排除，找到真实平移。
        still = self.run_pair((6.0, 2.0))
        self.assertLess(math.hypot(*still.shift_px), 1.0)
        corridor_moving = self.run_pair((6.0, 2.0), predicted=None, moving=True)
        self.assertTrue(corridor_moving.accepted, corridor_moving.to_dict())
        self.assertAlmostEqual(corridor_moving.shift_px[0], 6.0, delta=0.35)
        self.assertAlmostEqual(corridor_moving.shift_px[1], 2.0, delta=0.35)

    def test_prediction_suppresses_static_overlay_peak(self):
        # 地形平移 (-5, +3) px ↔ 玩家向东、向北：v = (-sx, sy) / ppu / dt
        predicted = (5.0 / self.PPU / 0.55, 3.0 / self.PPU / 0.55)
        reading = self.run_pair((-5.0, 3.0), predicted=predicted)
        self.assertTrue(reading.accepted, reading.to_dict())
        self.assertTrue(reading.zero_excluded)
        self.assertAlmostEqual(reading.shift_px[0], -5.0, delta=0.35)
        self.assertAlmostEqual(reading.shift_px[1], 3.0, delta=0.35)


class LocalizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scale = 0.472
        cls.image = texture(900, 1100, 21)
        cls.corridor = CorridorImage(cls.image, cls.scale, -1000.0, 2000.0)
        cls.loc = SiftCorridorLocalizer(cls.corridor)

    def frame_at(self, world):
        u, v = self.corridor.to_pixel(*world)
        return frame_with_minimap(sample(self.image, u, v, 90))

    def test_affine_round_trip(self):
        w = (-812.5, 1733.25)
        self.assertEqual(tuple(round(c, 6) for c in self.corridor.to_world(*self.corridor.to_pixel(*w))), w)

    def test_local_fix_with_prior(self):
        truth = self.corridor.to_world(520.0, 430.0)
        fix = self.loc.locate(self.frame_at(truth), 1.0, prior=(truth[0] + 40, truth[1] - 25), search_radius=150)
        self.assertTrue(fix.accepted, fix.to_dict())
        self.assertLess(math.dist(fix.position, truth), 2.5)
        self.assertGreaterEqual(fix.inliers, 10)
        self.assertGreater(fix.inliers, 2 * fix.second)

    def test_global_relocalization_without_prior(self):
        truth = self.corridor.to_world(300.0, 610.0)
        fix = self.loc.locate(self.frame_at(truth), 2.0)
        self.assertTrue(fix.accepted, fix.to_dict())
        self.assertLess(math.dist(fix.position, truth), 2.5)

    def test_wrong_window_is_not_accepted(self):
        truth = self.corridor.to_world(300.0, 610.0)
        far = self.corridor.to_world(800.0, 200.0)
        fix = self.loc.locate(self.frame_at(truth), 3.0, prior=far, search_radius=60)
        self.assertFalse(fix.accepted)

    def test_blank_frame_is_rejected(self):
        fix = self.loc.locate(np.full((1080, 1920, 3), 80, np.uint8), 4.0, prior=(0, 0), search_radius=100)
        self.assertFalse(fix.accepted)
        self.assertIsNone(fix.position)

    def test_loftr_backend_refuses_clearly(self):
        status = loftr_status()
        self.assertIn('ready', status)
        if status['ready']:
            self.skipTest('本机具备 LoFTR 条件；占位实现仍应拒绝，见下')
        with self.assertRaises(LocalizerUnavailable) as ctx:
            create_localizer('loftr', self.corridor)
        from src.autopilot import SCHEME_RESERVED, scheme_letter
        self.assertIn(f'方案 {scheme_letter(SCHEME_RESERVED)}', str(ctx.exception))
        with self.assertRaises(LocalizerUnavailable):
            create_localizer('unknown', self.corridor)


class MatcherAffineTests(unittest.TestCase):
    def test_corridor_affine_matches_peak_to_world(self):
        from src.image.minimap_local import MinimapLocalMatcher
        base = texture(1024, 1024, 5)
        matcher = MinimapLocalMatcher(base, [(0, 0), (400, 300)], units_per_meter=3.2768,
                                      radius_m=60., base_world_size=4096.)
        scale, ox, oy = matcher.corridor_crop_affine()
        side = 184
        for px, py in ((0, 0), (37, 91), (120, 15)):
            wx, wy = matcher._peak_to_world(px, py, side)
            u, v = px + side / 2.0 - 0.5, py + side / 2.0 - 0.5
            self.assertAlmostEqual(u / scale + ox, wx, places=6)
            self.assertAlmostEqual(oy - v / scale, wy, places=6)
        corridor = CorridorImage.from_matcher(matcher, base)
        self.assertEqual(corridor.image.shape, matcher.corridor_crop_bgr.shape)


if __name__ == '__main__':
    unittest.main()
