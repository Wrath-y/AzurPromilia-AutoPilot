"""飞行 HUD 周期监测契约：速度 OCR 慢采样、饱食度像素快采样。

延迟实测（2026-10-26 本机）：

    速度区 OCR   median 19.0 ms   p90 34.1 ms
    饱食度像素   median  0.074 ms

两者相差约 250 倍，因此分别设周期：饱食度 0.5s，速度 10s（用户上限 30s）。
速度读数实测稳定：14 个 airborne 帧读出 894 / 738，置信度 0.997~1.0。
"""
import time
import unittest

import numpy as np

from src.image.flight_hud import (SPEED_BOX, SPEED_INTERVAL, SPEED_INTERVAL_MAX,
                                  FlightHudMonitor, read_speed)
from src.image.flight_satiety import BAR_X0, BAR_X1, GREEN_RGB, SAMPLE_Y


class _Box:
    def __init__(self, name, confidence=1.0):
        self.name = name
        self.confidence = confidence


def _frame():
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def _green_frame():
    f = _frame()
    b, g, r = GREEN_RGB[2], GREEN_RGB[1], GREEN_RGB[0]
    f[SAMPLE_Y, BAR_X0:BAR_X1 + 1] = (b, g, r)
    return f


class SpeedReadTests(unittest.TestCase):
    def test_reads_four_digit_speed(self):
        value, raw = read_speed(lambda _c: [_Box("894", 0.999)], _frame())
        self.assertEqual(value, 894)
        self.assertEqual(raw, "894")

    def test_reads_lower_speed(self):
        value, _ = read_speed(lambda _c: [_Box("738", 0.999)], _frame())
        self.assertEqual(value, 738)

    def test_zero_is_rejected(self):
        """起飞前 HUD 显示 0，不是有效速度。"""
        value, _ = read_speed(lambda _c: [_Box("0", 0.97)], _frame())
        self.assertIsNone(value)

    def test_non_numeric_is_rejected(self):
        for text in ("u/s", "8O4", "", "12.5", "-5"):
            value, _ = read_speed(lambda _c, t=text: [_Box(t, 0.99)], _frame())
            self.assertIsNone(value, text)

    def test_low_confidence_is_rejected(self):
        value, _ = read_speed(lambda _c: [_Box("894", 0.30)], _frame())
        self.assertIsNone(value)

    def test_ocr_exception_is_swallowed(self):
        def boom(_c):
            raise RuntimeError("inference failed")
        self.assertEqual(read_speed(boom, _frame()), (None, ""))


class ThrottleTests(unittest.TestCase):
    def test_never_exceeds_user_limit(self):
        m = FlightHudMonitor(None, speed_interval=999)
        self.assertLessEqual(m.speed_interval, SPEED_INTERVAL_MAX)
        self.assertEqual(SPEED_INTERVAL_MAX, 30.0)

    def test_default_speed_interval_is_ten_seconds(self):
        self.assertEqual(SPEED_INTERVAL, 10.0)

    def test_speed_sampled_sparingly_over_30s(self):
        m = FlightHudMonitor(lambda _c: [_Box("894", 1.0)], speed_interval=10.0,
                             satiety_interval=0.5)
        f = _green_frame()
        t0 = 1000.0
        speed_reads = 0
        for sec in range(31):
            s = m.poll(f, airborne=True, now=t0 + sec)
            if s is not None and s.speed is not None:
                speed_reads += 1
        # 0,10,20,30 -> 4 次
        self.assertEqual(speed_reads, 4)

    def test_satiety_sampled_often(self):
        m = FlightHudMonitor(lambda _c: [_Box("894", 1.0)], speed_interval=10.0,
                             satiety_interval=0.5)
        f = _green_frame()
        t0 = 1000.0
        n = 0
        for i in range(61):                 # 30 秒，0.5s 步进
            s = m.poll(f, airborne=True, now=t0 + i * 0.5)
            if s is not None and s.satiety is not None:
                n += 1
        self.assertGreater(n, 50)

    def test_not_due_returns_none(self):
        m = FlightHudMonitor(None, satiety_interval=5.0, speed_interval=60.0)
        m.poll(_frame(), airborne=True, now=0.0)
        self.assertIsNone(m.poll(_frame(), airborne=True, now=0.1))


class AirborneGateTests(unittest.TestCase):
    def test_speed_not_read_when_grounded(self):
        calls = {"n": 0}

        def ocr(_c):
            calls["n"] += 1
            return [_Box("894", 1.0)]

        m = FlightHudMonitor(ocr, satiety_interval=0.0, speed_interval=0.0)
        m.poll(_frame(), airborne=False, now=0.0)
        self.assertIsNone(m.speed)
        self.assertEqual(calls["n"], 0, "grounded frames must not spend OCR")

    def test_satiety_unknown_when_grounded(self):
        m = FlightHudMonitor(None, satiety_interval=0.0, speed_interval=0.0)
        s = m.poll(_green_frame(), airborne=False, now=0.0)
        self.assertEqual(s.satiety.level, "unknown")


if __name__ == "__main__":
    unittest.main()
