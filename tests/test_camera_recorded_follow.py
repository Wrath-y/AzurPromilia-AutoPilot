"""实测单舵响应的纯证据回放；不把单次模板角/采样速度当物理真值。"""
import unittest

from src.map.camera_navigation import CameraNavConfig, CameraNavigation, PositionFix
from src.map.geometry import Point


class RecordedFollowTimingTests(unittest.TestCase):
    # 2026-11-05右60 / 左60报告，时刻相对yaw开始；实际发包约0.09秒。
    CASES = (
        (275., -60., ((.1783,265.),(.3450,245.),(.5283,230.),(.6949,220.),
                      (.8616,215.),(1.0283,215.),(1.2116,215.),(1.3782,215.))),
        (340., 60., ((.1634,350.),(.3550,15.),(.5300,25.),(.7050,35.),
                    (.8883,40.),(1.0717,45.),(1.2550,45.),(1.3633,45.))),
    )

    def test_single_response_waits_for_observation_tail_without_new_yaw(self):
        for initial, delta, samples in self.CASES:
            with self.subTest(initial=initial, delta=delta):
                nav = CameraNavigation(PositionFix(Point(0.,0.),100.,'tp_cache',2.), initial,
                                       speed=9.07, config=CameraNavConfig(units=1., auto_calibrate=False))
                nav.start_forward(100.)
                nav.observe_character(initial, 100.4, now=100.4)
                nav.observe_character(initial, 100.7, now=100.7)
                # 重建已知一次yaw结束后的预测状态；此处不派发或拆分实际鼠标动作。
                nav.camera_heading = (initial+delta) % 360.
                nav.camera_source = 'mouse_prediction'
                nav.heading_phase = 'following'
                nav._last_yaw_at = 101.09
                nav._confirmed_at = None
                nav._follow_started = 101.09
                nav._follow_wall_started = 101.09
                nav._follow_character_before = initial
                nav._headings.clear()
                confirmations = []
                for relative, heading in samples:
                    captured = 101.+relative
                    now = captured+.1
                    accepted = nav.observe_character(heading, captured, now=now, uncertainty_deg=12.)
                    nav.last_fix = PositionFix(Point(0.,0.), captured, 'minimap', 8., .6)
                    if relative < .8:
                        self.assertFalse(accepted)
                        self.assertFalse(nav.heading_confirmed)
                        action = nav.decide(Point(500.,0.), now=now)
                        self.assertEqual(action.kind, 'forward')
                        self.assertEqual(action.reason, 'waiting_for_character_W_follow')
                    if accepted:
                        confirmations.append(relative)
                self.assertTrue(confirmations)
                self.assertGreaterEqual(confirmations[0], .9)
                self.assertLessEqual(abs((nav.camera_heading-samples[-1][1]+180)%360-180), 5.)
                self.assertEqual(nav.turn_epoch, 0, '观测回放不能伪造新转向')
                self.assertEqual(nav.config.pixels_per_degree, 15.)
                self.assertFalse(nav.sensitivity_calibrated)


if __name__ == '__main__':
    unittest.main()
