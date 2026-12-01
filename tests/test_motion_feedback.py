"""镜头转向实测反馈：拟合方向、拒绝率、转向后恢复速度。

这些用例把 2026-10-27 离线诊断得到的结论固化下来，防止回退：
- `observe_motion` 曾因「held 增量必须等于 captured 增量」把 32/84 个
  真实样本判成 interrupted_motion（两个时钟不同源，永远对不上）。
- 两点差分把定位噪声（相邻方位角在 195°~242° 跳变）当成转向误差，
  24/84 次判 inconsistent_direction。
- 转向后整窗清空，方向恢复恒需 3 个样本，而真机每批只转 1~2 次。
"""
import math
import unittest

from src.map.camera_steering import CameraSteeringController, wrapped_error
from src.map.geometry import Point

UNITS = 3.275
SPEED = 42.0


def make(trusted_heading=215.0):
    return CameraSteeringController(trusted_heading, pixels_per_degree=15.,
                                    deadzone_deg=3., max_pixels=400)


class MotionFeedbackTests(unittest.TestCase):
    def test_held_and_capture_use_different_clocks(self):
        """held_seconds 与 captured_at 不同源时不得判 interrupted_motion。

        实机：captured_at 是小地图采样时间戳（间隔 1~2 秒且抖动），
        held_seconds 是按下 W 的时长。旧代码要求两者增量一致（±0.05s），
        84 个真实样本里 32 次因此被拒。
        """
        cam = make()
        statuses = []
        for i in range(6):
            # captured_at 步进 1.0s，held_seconds 步进 0.37s（刻意不同步）
            fb = cam.observe_motion(Point(i * 30., i * 12.), i * 1.0, trusted=True,
                                    source='minimap', key='W', held_seconds=1.0 + i * 0.37,
                                    turn_epoch=cam.turn_epoch, speed=SPEED, clearance=1e6)
            statuses.append(fb.status)
        self.assertNotIn('interrupted_motion', statuses)

    def test_held_regression_still_rejects(self):
        """held_seconds 不增（按键松开）仍必须拒绝。"""
        cam = make()
        cam.observe_motion(Point(0., 0.), 0.0, trusted=True, source='minimap', key='W',
                           held_seconds=2.0, turn_epoch=cam.turn_epoch,
                           speed=SPEED, clearance=1e6)
        fb = cam.observe_motion(Point(30., 12.), 1.0, trusted=True, source='minimap', key='W',
                                held_seconds=2.0, turn_epoch=cam.turn_epoch,
                                speed=SPEED, clearance=1e6)
        self.assertEqual(fb.status, 'interrupted_motion')

    def test_fitted_bearing_resists_position_noise(self):
        """定位噪声下，拟合方向应接近真实航向。

        真实日志：相邻两点方位角在 195°~242° 跳变，而真实飞行稳定 217°。
        """
        true_heading = 217.0
        cam = make()
        a = math.radians(true_heading)
        rng = [0., 9., -8., 7., -10., 6.]      # 横向抖动（世界单位）
        last = None
        for i, off in enumerate(rng):
            along = i * 45.0
            # 垂直于航向的横向偏移
            px = along * math.cos(a) - off * math.sin(a)
            py = along * math.sin(a) + off * math.cos(a)
            fb = cam.observe_motion(Point(px, py), i * 1.0, trusted=True,
                                    source='minimap', key='W', held_seconds=1.0 + i,
                                    turn_epoch=cam.turn_epoch, speed=SPEED, clearance=1e6)
            if fb.measured_heading is not None:
                last = fb.measured_heading
        self.assertIsNotNone(last)
        self.assertLess(abs(wrapped_error(true_heading, last)), 12.0,
                        f'fitted bearing {last:.1f} too far from {true_heading}')

    def test_turn_recovers_direction_immediately(self):
        """转向后下一个样本就应恢复方向，而不是等 3 个。

        真机每批转 1~2 次；旧实现每次 commit 都清空窗口，方向恒需
        baseline → awaiting → corrected 三步，长期处于"重建中"。
        """
        true_heading = 217.0
        cam = make()
        a = math.radians(true_heading)
        t = 0.0
        # 先积累几个样本
        for i in range(4):
            t += 1.0
            cam.observe_motion(Point(i * 45 * math.cos(a), i * 45 * math.sin(a)), t,
                               trusted=True, source='minimap', key='W',
                               held_seconds=t, turn_epoch=cam.turn_epoch,
                               speed=SPEED, clearance=1e6)
        cam.commit(-60)                       # 模拟一次转向
        # 转向后第一个样本
        t += 1.0
        fb = cam.observe_motion(Point(4 * 45 * math.cos(a), 4 * 45 * math.sin(a)), t,
                                trusted=True, source='minimap', key='W',
                                held_seconds=t, turn_epoch=cam.turn_epoch,
                                speed=SPEED, clearance=1e6)
        self.assertIn(fb.status, ('corrected', 'measured_watch'),
                      f'转向后未立即恢复方向（status={fb.status}）')
        self.assertIsNotNone(fb.measured_heading)

    def test_watch_tier_also_produces_heading(self):
        """watch 档（弱纹理地图常态）也必须能产出实测方向。"""
        cam = make()
        a = math.radians(217.0)
        last = None
        for i in range(5):
            fb = cam.observe_motion(Point(i * 45 * math.cos(a), i * 45 * math.sin(a)), i * 1.0,
                                    trusted=False, source='minimap', key='W',
                                    held_seconds=1.5 + i, turn_epoch=cam.turn_epoch,
                                    speed=SPEED, clearance=1e6)
            if fb.measured_heading is not None:
                last = fb.measured_heading
        self.assertIsNotNone(last)
        self.assertLess(abs(wrapped_error(217.0, last)), 15.0)


if __name__ == '__main__':
    unittest.main()
