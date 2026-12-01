"""任务终态/TP reader 接线：全部函数替身，不建立截图或游戏输入通道。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask, PATROL_CONTROL_CAMERA
from src.map.wasd_navigation import NavigationError


class PatrolResultLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.task = task = SpecialKiboScanTask(metadata_only=True)
        task.data_root = Path(self.temp.name)
        task.config = {'地图': 'alpha', '运行模式': '全地图巡航', '小地图朝向算法': 'shadow'}
        task._flight = MagicMock()
        task._flight._held_keys = set()
        task.log_info = MagicMock()
        task._patrol_control_config = MagicMock(return_value={'mode': '固定镜头 WASD'})
        task._wasd_context_now = MagicMock(return_value='synthetic')
        task._special_flush = MagicMock()
        task._patrol_save_stop_frame = MagicMock()
        task._first_failure_close_map = MagicMock()
        task._patrol_ensure_world_screen = MagicMock()
        task.validate_detection_assets = MagicMock(side_effect=NavigationError('合成素材门控失败'))

    def test_failure_finalizes_and_cleanup_failure_preserves_original_reason(self):
        for cleanup_failure in (False, True):
            with self.subTest(cleanup_failure=cleanup_failure):
                self.task._special_flush.side_effect = OSError('合成收尾失败') if cleanup_failure else None
                with self.assertRaises((NavigationError, OSError)):
                    self.task._run_short_patrol(full_map=True)
                report = json.loads((self.task._first_out / 'summary.json').read_text(encoding='utf-8'))
                self.assertTrue(report['finalized'])
                self.assertIn('+00:00', report['finished_at'])
                self.assertEqual(report['status'], 'NavigationError: 合成素材门控失败')
                self.assertEqual(report['map_id'], 'alpha')
                if cleanup_failure:
                    self.assertIn('合成收尾失败', report['cleanup_error'])

    def test_setup_false_and_invalid_budget_also_finalizes(self):
        def during_setup():
            self.assertFalse(self.task._first_report['finalized'])
            self.assertIsNone(self.task._first_report['finished_at'])
            raise NavigationError('合成setup停止')
        self.task.validate_detection_assets.side_effect = during_setup
        with self.assertRaises(NavigationError):
            self.task._run_short_patrol(full_map=True)
        self.task.validate_detection_assets.reset_mock()
        self.task.config['_全图巡航时长上限(秒)'] = -1
        with self.assertRaises(NavigationError):
            self.task._run_short_patrol(full_map=True)
        report = json.loads((self.task._first_out / 'summary.json').read_text(encoding='utf-8'))
        self.assertTrue(report['finalized'])
        self.assertIn('positive finite number', report['status'])
        self.task.validate_detection_assets.assert_not_called()

    def test_reader_shared_by_tp_and_camera_and_isolated_by_run(self):
        self.task._first_out = Path(self.temp.name) / 'first'
        self.task._patrol_control_settings = {'mode': PATROL_CONTROL_CAMERA}
        self.task._patrol_active_route_id = '201'
        fake = MagicMock()
        fake.diagnostics = {'mode': 'shadow', 'reads': 1}
        fake.read.return_value.heading = 42
        fake.read.return_value.to_dict.return_value = {'heading': 42}
        second = MagicMock()
        second.diagnostics = {}
        with patch('src.image.heading_manager.CharacterHeadingFacade', side_effect=[fake, second]) as factory:
            self.assertIs(self.task._patrol_heading_reader(), fake)
            self.assertEqual(self.task._minimap_heading_from_frame('synthetic frame'), 42)
            self.assertIs(self.task._patrol_heading_reader(), fake)
            factory.assert_called_once_with(Path(self.temp.name), mode='shadow',
                                           shadow_output=Path(self.temp.name) / 'first/heading_shadow_compare.jsonl',
                                           rejection_output=Path(self.temp.name) / 'first/heading_rejections')
            fake.read.assert_called_once_with('synthetic frame', source='minimap_arrow')
            self.task._patrol_flush_heading_reader()
            self.assertEqual(self.task._first_report['heading_diagnostics']['mode'], 'shadow')
            self.task._first_out = Path(self.temp.name) / 'second'
            self.assertIs(self.task._patrol_heading_reader(), second)
            self.assertEqual(factory.call_count, 2)
            self.assertEqual(factory.call_args.kwargs['rejection_output'],
                             Path(self.temp.name) / 'second/heading_rejections')
            self.assertGreaterEqual(fake.flush.call_count, 1)
            fake.flush.assert_called_with(timeout=.5)
            fake.close.assert_called_once_with(timeout=.5)

    def test_heading_worker_close_timeout_does_not_change_final_result(self):
        fake = MagicMock()
        fake.close.return_value = False
        fake.diagnostics = {'async': {'completed': 2, 'dropped': 1}}
        self.task._patrol_shared_heading_reader = fake
        self.task._first_report = {'status': 'NavigationError: 原始原因'}
        self.task._patrol_flush_heading_reader(close=True)
        fake.close.assert_called_once_with(timeout=.5)
        fake.flush.assert_not_called()
        self.assertEqual(self.task._first_report['status'], 'NavigationError: 原始原因')
        self.assertEqual(self.task._first_report['heading_diagnostics'], fake.diagnostics)
        fake.close.side_effect = OSError('synthetic worker error')
        self.task._patrol_flush_heading_reader(close=True)
        self.assertEqual(self.task._first_report['status'], 'NavigationError: 原始原因')


if __name__ == '__main__':
    unittest.main()
