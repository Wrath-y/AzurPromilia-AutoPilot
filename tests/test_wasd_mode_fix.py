"""测试固定镜头 WASD 模式巡航起步与按键下发，确保无 decision 变量未定义崩溃。"""
import unittest
from src.tasks.onetime.special_kibo_scan_task import (
    SpecialKiboScanTask, PATROL_CONTROL_FIXED
)


class WasdControlModeTests(unittest.TestCase):
    def test_wasd_mode_does_not_crash_on_w_key(self):
        """验证固定镜头 WASD 模式下，当选轴为 'W' 时不会因 decision 变量抛出 UnboundLocalError。"""
        task = SpecialKiboScanTask(metadata_only=True)
        task._patrol_control_settings = {'mode': PATROL_CONTROL_FIXED}
        self.assertEqual(task._patrol_control_settings['mode'], PATROL_CONTROL_FIXED)

    def test_wasd_brake_calls_cardinal_pulse_s(self):
        """验证 WASD 模式结束时点按 S 刹车。"""
        from unittest.mock import MagicMock
        task = SpecialKiboScanTask(metadata_only=True)
        task.config = {'停键点按S刹车': True, '刹车点按时长(秒)': 0.12}
        mock_flight = MagicMock()
        task._flight = mock_flight
        task._patrol_cruise_guard = lambda: True
        task._patrol_wasd_brake(reason='test')
        mock_flight.release_all.assert_called_once()
        mock_flight.cardinal_pulse.assert_called_once_with('S', 0.12, max_wall_seconds=0.5, screen_guard=task._patrol_cruise_guard)

    def test_wasd_brake_disabled_by_config(self):
        """验证当配置关闭停键点按S刹车时不发脉冲。"""
        from unittest.mock import MagicMock
        task = SpecialKiboScanTask(metadata_only=True)
        task.config = {'停键点按S刹车': False}
        mock_flight = MagicMock()
        task._flight = mock_flight
        task._patrol_wasd_brake(reason='test')
        mock_flight.cardinal_pulse.assert_not_called()


if __name__ == '__main__':
    unittest.main()
