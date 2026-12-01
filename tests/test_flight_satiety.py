"""飞行饱食度进度条检测契约。

坐标与判据来自实机 14 个 airborne 帧交叉验证（2026-10-26）：

    进度条  x 1115..1208, y 833..839
    绿色填充段恒为 50px，色 RGB(73,209,159)（与翅膀指示器 #49D19F 同色）
    最左侧 x≈1118 恒为绿色

黄色/红色的实际取值**尚未在游戏里采到**，所以本模块只保证"绿=满速"，
遇到未标定的非绿色如实返回 unknown，不猜档位。
"""
import unittest

import numpy as np

from src.image.flight_satiety import (BAR_X0, BAR_X1, GREEN_RGB, SAMPLE_X,
                                      SAMPLE_Y, SPEED_RATIO, classify_satiety,
                                      describe, green_length)


def _frame():
    """1080p 黑帧；黑不在任何色相窗口内。"""
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def _paint(frame, rgb, x0=BAR_X0, x1=BAR_X1, y=SAMPLE_Y):
    b, g, r = rgb[2], rgb[1], rgb[0]
    frame[y, x0:x1 + 1] = (b, g, r)
    return frame


class SatietyTests(unittest.TestCase):
    def test_green_bar_is_full_speed(self):
        f = _paint(_frame(), GREEN_RGB)
        s = classify_satiety(f, airborne=True)
        self.assertEqual(s.level, "green")
        self.assertEqual(s.speed_ratio, 1.00)
        self.assertTrue(s.is_full_speed)
        self.assertEqual(s.rgb, GREEN_RGB)

    def test_sample_pixel_is_the_left_edge(self):
        """用户要求：看最左侧颜色判档位。"""
        f = _frame()
        _paint(f, GREEN_RGB, x0=SAMPLE_X, x1=SAMPLE_X)
        self.assertEqual(classify_satiety(f, airborne=True).level, "green")

    def test_yellow_and_red_map_to_expected_speed(self):
        self.assertEqual(SPEED_RATIO["yellow"], 0.80)
        self.assertEqual(SPEED_RATIO["red"], 0.50)

    def test_ground_frame_never_reads_satiety(self):
        """地面/大地图该坐标是场景像素，必须拒绝读取。"""
        f = _paint(_frame(), GREEN_RGB)
        s = classify_satiety(f, airborne=False)
        self.assertEqual(s.level, "unknown")
        self.assertIsNone(s.speed_ratio)
        self.assertIn("not airborne", s.reason)

    def test_uncalibrated_colour_is_unknown_not_guessed(self):
        """未标定色相不得猜成 yellow/red。"""
        f = _paint(_frame(), (128, 128, 128))   # 灰色，低饱和
        s = classify_satiety(f, airborne=True)
        self.assertEqual(s.level, "unknown")
        self.assertIsNone(s.speed_ratio)

    def test_green_length_counts_leading_run_only(self):
        f = _frame()
        _paint(f, GREEN_RGB, x0=BAR_X0, x1=BAR_X0 + 49)
        self.assertEqual(green_length(f), 50)

    def test_green_length_stops_at_gap(self):
        f = _frame()
        _paint(f, GREEN_RGB, x0=BAR_X0, x1=BAR_X0 + 9)
        self.assertEqual(green_length(f), 10)

    def test_invalid_frame_is_unknown(self):
        for bad in (None, np.zeros((10, 10), dtype=np.uint8)):
            self.assertEqual(classify_satiety(bad, airborne=True).level, "unknown")

    def test_describe_is_human_readable(self):
        f = _paint(_frame(), GREEN_RGB)
        self.assertIn("满速", describe(classify_satiety(f, airborne=True)))
        self.assertIn("未知", describe(classify_satiety(f, airborne=False)))


if __name__ == "__main__":
    unittest.main()
