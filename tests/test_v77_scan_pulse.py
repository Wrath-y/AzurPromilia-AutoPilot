"""v77 快速扫描脉冲控制器 + 100m 三维球面解算单元测试。"""
from __future__ import annotations

import math
import unittest

from src.autopilot.scan_pulse import (
    ScanPulseController,
    corridor_half_width,
    effective_sphere_ground_radius,
    parse_party_keys,
    project_3d_distance_to_horizontal,
)


class V77ScanPulseTests(unittest.TestCase):
    def test_sphere_ground_radius_and_corridor_width(self):
        # 离地 35m 时 100m 球面地面半径 = 93.67m，4.5s (40.5m) 步距下走廊半宽 = 91.46m
        rg = effective_sphere_ground_radius(35.0)
        self.assertAlmostEqual(rg, math.sqrt(100.0**2 - 35.0**2), places=3)
        hw = corridor_half_width(35.0, step_m=40.5)
        self.assertGreater(hw, 90.0)
        self.assertEqual(effective_sphere_ground_radius(105.0), 0.0)

    def test_horizontal_only_gating_and_post_vertical_fire(self):
        taps = []
        ctrl = ScanPulseController(enabled=True, interval_s=4.5, party_keys="1,2,3", tap_fn=lambda k: (taps.append(k) or True))
        # t=10.0 纯水平巡航触发首次切人 -> '1'
        self.assertEqual(ctrl.maybe_pulse(10.0, is_horizontal_cruise=True, vertical_active=False), "1")
        self.assertTrue(ctrl.in_loc_grace(10.2))
        self.assertTrue(ctrl.in_hud_debounce(10.7))
        self.assertTrue(ctrl.in_ripple_window(10.6))
        self.assertFalse(ctrl.in_loc_grace(10.5))
        # t=11.0 冷却期内不触发
        self.assertIsNone(ctrl.maybe_pulse(11.0, is_horizontal_cruise=True, vertical_active=False))
        # t=15.0 正在边飞边调 -> 严禁打断升降，静默挂起
        self.assertIsNone(ctrl.maybe_pulse(15.0, is_horizontal_cruise=True, vertical_active=True))
        # t=15.5 升降刚结束回到纯水平巡航 -> 立刻补切 -> '2'
        self.assertEqual(ctrl.maybe_pulse(15.5, is_horizontal_cruise=True, vertical_active=False), "2")
        # t=20.1 下一拍 -> '3'
        self.assertEqual(ctrl.maybe_pulse(20.1, is_horizontal_cruise=True, vertical_active=False), "3")
        self.assertEqual(taps, ["1", "2", "3"])

    def test_project_3d_distance_to_horizontal_with_sloped_terrain(self):
        # 玩家在 (0, 0), Z=180m；目标在正东 (0°)，实际水平距 80m、目标处地表 Z=140m (dz=40m)
        # 真实 3D 欧氏距离 = sqrt(80^2 + 40^2) = 89.4427m
        upm = 3.2768
        d3 = math.hypot(80.0, 40.0)
        def sloped_ground(xy):
            # 玩家脚下 120m，随 x 线性上升，在 80m 处正好 140m
            return 120.0 + 0.25 * (xy[0] / upm)
        dh, (tx, ty) = project_3d_distance_to_horizontal(d3, 180.0, sloped_ground, (0.0, 0.0), 0.0, upm=upm)
        self.assertAlmostEqual(dh, 80.0, delta=0.5)
        self.assertAlmostEqual(tx / upm, 80.0, delta=0.5)
        self.assertAlmostEqual(ty / upm, 0.0, delta=0.5)

    def test_parse_party_keys_validation(self):
        self.assertEqual(parse_party_keys("1, 2, 3"), ("1", "2", "3"))
        self.assertEqual(parse_party_keys("1"), ("1", "2", "3"))


if __name__ == "__main__":
    unittest.main()
