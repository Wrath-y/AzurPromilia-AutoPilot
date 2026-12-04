"""树冠判向的上下对称、独立侧窗与缺证边界。"""
import unittest

import cv2
import numpy as np

from src.autopilot.canopy_clearance import escape_direction


def distant_landscape():
    # 冷色远景中有可辨认的远山轮廓，用缓慢起伏的多层色带生成。
    y, x = np.indices((360, 640))
    ridge = ((y + 3. * np.sin(x / 12.) + 2. * np.cos(x / 29.)) // 5).astype(int) % 3
    colors = np.array(((145, 93, 47), (190, 135, 74), (163, 105, 43)), dtype=np.uint8)
    return colors[ridge]


def add_leaves(frame, top, bottom, start=0, end=640):
    # 交错的深绿色椭圆叶，叶缘同时有正负斜率，间隙透出原世界画面。
    patch = frame[top:bottom, start:end]
    for row, y in enumerate(range(0, len(patch), 10)):
        for col, x in enumerate(range(-8 + row % 2 * 7, patch.shape[1] + 8, 14)):
            angle = 31 if (row + col) % 2 else -38
            cv2.ellipse(patch, (x, y), (8, 3), angle, 0, 360, (10, 35, 11), -1)


def dense_overhead():
    # 上方叶片完全重叠，看不到天空；在其下缘才能独立确认枝叶形状。
    y, x = np.indices((360, 640))
    shade = (((y + x * .4 + 3 * np.sin(x / 9)) // 4).astype(int) % 3)
    frame = np.array(((8, 18, 8), (12, 36, 13), (9, 25, 10)), np.uint8)[shade]
    distant = distant_landscape()
    frame[136:216] = distant[136:216]
    add_leaves(frame, 136, 216)
    opening = np.zeros(frame.shape[:2], np.uint8)
    cv2.ellipse(opening, (155, 281), (68, 33), -6, 0, 360, 1, -1)
    frame[opening != 0] = distant[opening != 0]
    return frame, opening != 0


class CanopyClearanceTest(unittest.TestCase):
    def test_opposite_opening_and_resize(self):
        for top, bottom, expected in ((20, 150, 'down'), (200, 318, 'up')):
            frame = distant_landscape()
            add_leaves(frame, top, bottom)
            for size in ((640, 360), (1280, 720), (1920, 1080)):
                with self.subTest(expected=expected, size=size):
                    self.assertEqual(escape_direction(cv2.resize(frame, size)), expected)

    def test_opening_may_be_on_one_wing(self):
        frame = distant_landscape()
        add_leaves(frame, 20, 150)
        frame[200:318, 340:] = (3, 9, 5)
        self.assertEqual(escape_direction(frame), 'down')
        # 开口碎裂：人物左右各剩一小块，无连续开口。
        frame[200:318, 210:270] = (3, 9, 5)
        frame[200:318, 449:509] = distant_landscape()[200:318, 449:509]
        self.assertIsNone(escape_direction(frame))

    def test_hud_mount_and_single_wing_cannot_supply_canopy(self):
        for left, right in ((0, 148), (265, 385), (510, 640), (135, 270)):
            frame = distant_landscape()
            add_leaves(frame, 20, 150, left, right)
            with self.subTest(left=left):
                self.assertIsNone(escape_direction(frame))

    def test_ambiguous_worlds_and_flat_sky(self):
        open_frame = distant_landscape()
        both = open_frame.copy()
        add_leaves(both, 0, 360)
        flat_sky = np.full_like(open_frame, (197, 137, 84))
        add_leaves(flat_sky, 20, 150)
        grass = np.zeros_like(open_frame)
        grass[:] = (28, 72, 42)
        for x in range(2, 640, 4):
            cv2.line(grass, (x, 80), (x - 5, 50 + x % 30), (15, 37, 20), 2)
        grass[180:] = open_frame[180:]
        wall = open_frame.copy()
        for x in range(0, 640, 18):
            cv2.rectangle(wall, (x, 0), (x + 12, 160), (11, 36, 20), -1)
        night = (open_frame // 5).copy()
        add_leaves(night, 20, 150)
        for name, frame in (('全开阔', open_frame), ('双向树叶', both), ('平坦天空', flat_sky),
                            ('草地', grass), ('直墙', wall), ('夜间缺少开口', night)):
            with self.subTest(scene=name):
                self.assertIsNone(escape_direction(frame))

    def test_unsupported_images_abstain(self):
        for frame in (None, np.zeros((360, 640), np.uint8), np.zeros((193, 193, 3), np.uint8),
                      np.zeros((360, 640, 4), np.uint8), np.zeros((360, 640, 3), np.float32),
                      np.zeros((600, 800, 3), np.uint8)):
            self.assertIsNone(escape_direction(frame))

    def test_blue_brick_facade_behind_realistic_leaves_is_not_an_opening(self):
        frame = np.full((360, 640, 3), (183, 135, 77), np.uint8)
        for row, y in enumerate(range(0, 360, 9)):
            cv2.line(frame, (0, y), (640, y), (117, 72, 32), 2)
            for x in range(-11 + row % 2 * 11, 640, 22):
                cv2.line(frame, (x, y), (x, y + 9), (117, 72, 32), 2)
        add_leaves(frame, 20, 150)
        self.assertIsNone(escape_direction(frame))

    def test_dense_overhead_with_one_connected_detailed_opening(self):
        frame, _ = dense_overhead()
        for test_frame in (frame, cv2.resize(frame, (1920, 1080))):
            self.assertEqual(escape_direction(test_frame), 'down')

    def test_dense_cover_cannot_replace_bilateral_leaf_edges(self):
        frame, _ = dense_overhead()
        for left, right in ((0, 320), (320, 640)):
            one_wing = frame.copy()
            one_wing[136:216, left:right] = (10, 25, 12)
            self.assertIsNone(escape_direction(one_wing))
        flat_wall = frame.copy()
        flat_wall[:136] = (10, 25, 12)
        self.assertIsNone(escape_direction(flat_wall))

    def test_small_gaps_sky_rock_and_blur_in_dense_cover(self):
        frame, opening = dense_overhead()
        slits = frame.copy()
        slits[237:324, 72:262] = distant_landscape()[237:324, 72:262]
        for left in range(72, 262, 12):
            slits[237:324, left:left + 5] = (9, 25, 10)
        sky = frame.copy()
        sky[opening] = (172, 121, 62)
        rock = frame.copy()
        rock[opening] = (113, 109, 104)
        blurred = cv2.GaussianBlur(frame, (0, 0), 4)
        for name, example in (('断开的细缝', slits), ('无纹理天空', sky), ('岩壁', rock), ('模糊', blurred)):
            with self.subTest(scene=name):
                self.assertIsNone(escape_direction(example))
