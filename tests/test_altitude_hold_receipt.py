"""升降报告区分真实持键、前后验证和中断；只用内存替身。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.interaction.flight import HoldReceipt
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask


class AltitudeReceiptTests(unittest.TestCase):
    def task(self, after=True):
        self.clock = 100.
        def check(label):
            self.clock += 1. if label.endswith('before') else 2.
            return True if label.endswith('before') else after
        def hold(*args, **kwargs):
            self.clock += 8.5  # 实际键已在7秒释放，调用还要等1.5秒检查。
            return True
        receipt = HoldReceipt('space', 7., 101., 108., True, 'deadline_expired', 7.)
        return SimpleNamespace(_flight=SimpleNamespace(hold=Mock(side_effect=hold),
            release_all=Mock(return_value=True), hold_snapshot=Mock(return_value=receipt),
            ascend_key='space', descend_key='ctrl'), _patrol_budget=Mock(),
            _patrol_flight_state=Mock(side_effect=check), _patrol_world_guard=Mock(),
            _patrol_altitude_done=set(), _patrol_active_route_id='202', _first_report={},
            log_info=Mock(), _special_flush=Mock())

    def test_hold_time_does_not_include_guard_or_after_check(self):
        task = self.task()
        with patch('src.tasks.onetime.special_kibo_scan_task.time.monotonic', side_effect=lambda: self.clock):
            SpecialKiboScanTask._patrol_waypoint_altitude(task,
                {'point_id': 'tp', 'altitude_seconds': 7.}, 0, Point(1., 2.), brake=False)
        action = task._first_report['altitude_actions'][0]
        self.assertEqual(action['actual_hold_seconds'], 7.)
        self.assertEqual(action['timing']['hold_call_seconds'], 8.5)
        self.assertEqual(action['timing']['total_seconds'], 11.5)
        self.assertEqual(action['status'], 'completed')
        self.assertTrue(action['release_confirmed'])
        self.assertEqual(task._patrol_altitude_done, {0})

    def test_stopped_fraction_reaches_hold_and_report_without_rounding(self):
        for seconds, key in ((3.1, 'space'), (-3.1, 'ctrl')):
            with self.subTest(seconds=seconds):
                task = self.task()
                task._flight.hold_snapshot.return_value = HoldReceipt(key, 3.1, 101., 104.12,
                                                                      True, 'deadline_expired', 3.12)
                SpecialKiboScanTask._patrol_waypoint_altitude(task,
                    {'point_id': 'p', 'altitude_seconds': seconds}, 1, Point(1., 2.), brake=False)
                task._flight.hold.assert_called_once_with(key, 3.1, screen_guard=task._patrol_world_guard)
                action, = task._first_report['altitude_actions']
                self.assertEqual((action['altitude_seconds'], action['actual_mode'], action['actual_hold_seconds']),
                                 (seconds, 'stopped', 3.12))

    def test_source_fix_window_is_bounded_and_route_isolated(self):
        from skibo.hud_evidence import remember_source_fix
        task = SimpleNamespace(_patrol_active_route_id='101')
        for index in range(12):
            remember_source_fix(task, [float(index), 2.], 100.+index*.5, source='wasd_sift')
        self.assertEqual(len(task._hud_source_fixes), 8)
        before = task._hud_source_fixes
        remember_source_fix(task, [9., 2.], 105.5, source='wasd_sift')
        remember_source_fix(task, [float('nan'), 2.], 106., source='wasd_sift')
        self.assertIs(task._hud_source_fixes, before)
        task._patrol_active_route_id = '102'
        remember_source_fix(task, [1., 2.], 110., source='autopilot_sift_fused')
        self.assertEqual(len(task._hud_source_fixes), 1)
        self.assertEqual(task._hud_source_fixes[0]['route_id'], '102')

    def test_failed_after_check_retains_receipt_but_never_marks_completed(self):
        task = self.task(after=False)
        with patch('src.tasks.onetime.special_kibo_scan_task.time.monotonic', side_effect=lambda: self.clock):
            with self.assertRaisesRegex(NavigationError, '飞行状态未确认'):
                SpecialKiboScanTask._patrol_waypoint_altitude(task,
                    {'point_id': 'tp', 'altitude_seconds': 7.}, 0, Point(1., 2.), brake=False)
        action = task._first_report['altitude_actions'][0]
        self.assertEqual(action['status'], 'interrupted')
        self.assertEqual(action['actual_hold_seconds'], 7.)
        self.assertFalse(task._patrol_altitude_done)


if __name__ == '__main__':
    unittest.main()
