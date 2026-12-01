"""起飞前与运行中分辨率硬门；只用替身和临时目录，不发送游戏输入。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask


class StartupFailureTests(unittest.TestCase):
    def task(self):
        return SimpleNamespace(_flight=SimpleNamespace(hold=Mock(return_value=False),release_all=Mock(),
            ascend_key='space',descend_key='ctrl',interruption_reason='屏幕门控拒绝（画面未知/加载中/探测过旧）'),
            _patrol_budget=Mock(),_patrol_flight_state=Mock(return_value=True),
            _patrol_world_guard=Mock(return_value=False),_patrol_altitude_done=set(),
            _patrol_active_route_id='202',_first_report={},log_info=Mock(),_special_flush=Mock())

    def test_altitude_failure_retains_controller_reason_and_guard_evidence(self):
        task=self.task();task._patrol_guard_failure=dict(reason='截图缺失或为空',capture={'active':'WGC'})
        with self.assertRaisesRegex(NavigationError,'航点升降输入被中断：屏幕门控拒绝'):
            SpecialKiboScanTask._patrol_waypoint_altitude(task,{'point_id':'tp','altitude_seconds':7.},0,Point(1.,2.),brake=False)
        action=task._first_report['altitude_actions'][0]
        self.assertEqual(action['status'],'interrupted')
        self.assertEqual(action['interruption_reason'],task._flight.interruption_reason)
        self.assertEqual(action['world_guard_failure'],task._patrol_guard_failure)
        self.assertFalse(task._patrol_altitude_done)
        self.assertEqual(task._flight.release_all.call_count,2)

    def test_resolution_failure_is_not_hidden_by_generic_altitude_error(self):
        task=self.task()
        def interrupted(*args,**kwargs):
            task._patrol_resolution_failure='游戏截图分辨率不符合要求：当前2021×1138，需要1920×1080'
            return False
        task._flight.hold.side_effect=interrupted
        with self.assertRaisesRegex(NavigationError,'当前2021×1138，需要1920×1080'):
            SpecialKiboScanTask._patrol_waypoint_altitude(task,{'point_id':'tp','altitude_seconds':7.},0,Point(1.,2.),brake=False)
        self.assertEqual(task._first_report['altitude_actions'][0]['status'],'interrupted')

    def test_world_guard_missing_frames_keeps_capture_failure_diagnostics(self):
        task=self.task();task.next_frame=Mock(return_value=None)
        task._first_capture=Mock(side_effect=NavigationError('截图缺失或为空; stamp=None'));task.sleep=Mock()
        task._capture=SimpleNamespace(status=Mock(return_value=dict(requested='auto',active='WGC',
            last_error='等待新帧',read_ms=250.,frame_age_ms=1400.)))
        self.assertFalse(SpecialKiboScanTask._patrol_world_guard(task))
        self.assertEqual(task.next_frame.call_count,4)
        failure=task._first_report['last_world_guard_failure']
        self.assertIn('截图缺失',failure['reason'])
        self.assertEqual(failure['capture']['active'],'WGC')
        task.log_info.assert_called_once()

    def test_world_guard_propagates_resolution_and_focus_denial_immediately(self):
        for reason in ('游戏截图分辨率不符合要求：当前2021×1138，需要1920×1080',
                       'capture 期间焦点/输入门控拒绝：游戏失去前台'):
            task=self.task();task.next_frame=Mock(return_value=None)
            task._first_capture=Mock(side_effect=NavigationError(reason));task.sleep=Mock()
            with self.assertRaisesRegex(NavigationError,reason):SpecialKiboScanTask._patrol_world_guard(task)
            task.sleep.assert_not_called()
            self.assertEqual(task.next_frame.call_count,1)

    def test_resolution_failure_is_not_retried_as_map_matching(self):
        task=self.task()
        task._patrol_observe=Mock(side_effect=NavigationError('游戏截图分辨率不符合要求：当前2021×1138，需要1920×1080'))
        task.sleep=Mock()
        with self.assertRaisesRegex(NavigationError,'2021×1138'):
            SpecialKiboScanTask._patrol_observe_with_retry(task,'ground_origin')
        task._patrol_observe.assert_called_once_with('ground_origin',leave_map_open=False)
        task.sleep.assert_not_called()
        self.assertNotIn('reacquisitions',task._first_report)

    def test_one_empty_frame_then_fresh_world_does_not_fail_guard(self):
        task=self.task();frame=np.zeros((10,10,3),np.uint8)
        task.next_frame=Mock(side_effect=[None,frame]);task.sleep=Mock()
        task._first_capture=Mock(side_effect=[NavigationError('截图缺失或为空'),100.])
        task._diagnostic_screen=Mock(return_value='world');task._patrol_remember_failure_frame=Mock()
        with patch('src.tasks.onetime.special_kibo_scan_task.time.perf_counter',return_value=100.1):
            self.assertTrue(SpecialKiboScanTask._patrol_world_guard(task))
        self.assertIs(task._patrol_last_world_frame,frame)
        self.assertIsNone(task._patrol_guard_failure)


class PatrolResolutionTests(unittest.TestCase):
    def make_task(self,root):
        task=SpecialKiboScanTask(metadata_only=True,data_root=root)
        task._flight=Mock();task._flight._held_keys=set()
        task._first_report={};task._patrol_resolution_failure=None
        task.log_info=Mock();task.info_set=Mock()
        return task

    def test_actual_frame_check_is_exact_and_releases_before_recognition(self):
        with TemporaryDirectory() as folder:
            task=self.make_task(Path(folder))
            for width,height in ((2021,1138),(2560,1440),(1918,1078),(1280,720)):
                with self.subTest(width=width,height=height):
                    task._flight.reset_mock()
                    with self.assertRaisesRegex(NavigationError,f'当前{width}×{height}，需要1920×1080'):
                        task._patrol_check_frame_resolution(np.zeros((height,width,3),np.uint8))
                    task._flight.release_all.assert_called_once_with()
                    task._flight.hold.assert_not_called()
                    self.assertEqual(task._first_report['resolution_failure']['actual'],[width,height])
            task._flight.reset_mock()
            task._patrol_check_frame_resolution(np.zeros((1080,1920,3),np.uint8))
            task._flight.release_all.assert_not_called()

    def test_preflight_requires_fresh_supported_capture(self):
        with TemporaryDirectory() as folder:
            task=self.make_task(Path(folder));frame=np.zeros((1080,1920,3),np.uint8)
            task.loop=Mock(return_value=iter((None,frame)))
            task.timestamp_for_frame=Mock(return_value=100.)
            with patch('src.tasks.onetime.special_kibo_scan_task.time.perf_counter',return_value=100.1):
                task._patrol_preflight_resolution()
            self.assertTrue(task._patrol_resolution_checked)
            self.assertTrue(task._first_report['resolution_preflight']['ok'])
            task._flight.hold.assert_not_called()
            for stamp in (None,98.,101.,True):
                task.loop=Mock(return_value=iter((frame,)))
                task.timestamp_for_frame=Mock(return_value=stamp)
                with patch('src.tasks.onetime.special_kibo_scan_task.time.perf_counter',return_value=100.),self.assertRaisesRegex(NavigationError,'没有新鲜截图'):
                    task._patrol_preflight_resolution()

    def test_bad_first_frame_blocks_all_patrol_inputs_including_cleanup(self):
        with TemporaryDirectory() as folder:
            task=self.make_task(Path(folder))
            task.config={'运行模式':'全地图巡航','地图':'felis'}
            task._patrol_control_config=Mock(return_value={'mode':'固定镜头 WASD'})
            task._wasd_context_now=Mock(return_value='synthetic')
            task.validate_detection_assets=Mock()
            task.loop=Mock(return_value=iter((np.zeros((1138,2021,3),np.uint8),)))
            task.timestamp_for_frame=Mock(return_value=100.)
            for name in ('_patrol_ensure_world_screen','_first_failure_close_map','_patrol_teleport',
                         '_patrol_takeoff','_special_flush','_patrol_save_stop_frame','_patrol_flush_heading_reader',
                         '_patrol_close_wasd_b'):
                setattr(task,name,Mock())
            with self.assertRaisesRegex(NavigationError,'当前2021×1138，需要1920×1080'):
                task._run_short_patrol(full_map=True)
            for name in ('_patrol_ensure_world_screen','_first_failure_close_map','_patrol_teleport','_patrol_takeoff'):
                getattr(task,name).assert_not_called()
            task._flight.hold.assert_not_called()
            report=json.loads((task._first_out/'summary.json').read_text(encoding='utf-8'))
            self.assertTrue(report['finalized'])
            self.assertIn('分辨率不符合要求',report['status'])
            self.assertEqual(report['resolution_failure']['actual'],[2021,1138])

    def test_demo_start_skips_private_asset_gate(self):
        """界面演示（executor.simulate=True）不要求私有识别素材，直接继续启动序列。"""
        class Sentinel(Exception):
            pass

        with TemporaryDirectory() as folder:
            task = self.make_task(Path(folder))
            task.executor = SimpleNamespace(simulate=True)
            task.config = {'运行模式': '全地图巡航', '地图': 'felis'}
            task._patrol_control_config = Mock(return_value={'mode': '固定镜头 WASD'})
            task._wasd_context_now = Mock(return_value='synthetic')
            task.validate_detection_assets = Mock()
            task._prepare_perception_trial = Mock()
            task._patrol_budget = Mock(side_effect=Sentinel)
            task.loop = Mock(return_value=iter((np.zeros((1080, 1920, 3), np.uint8),)))
            task.timestamp_for_frame = Mock(return_value=100.)
            task.sleep = Mock()
            for name in ('_patrol_ensure_world_screen', '_first_failure_close_map', '_patrol_teleport',
                         '_patrol_takeoff', '_special_flush', '_patrol_save_stop_frame', '_patrol_flush_heading_reader',
                         '_patrol_close_wasd_b'):
                setattr(task, name, Mock())
            with patch('src.tasks.onetime.special_kibo_scan_task.time.perf_counter', return_value=100.1), \
                 patch('src.interaction.background_runtime.install_background'):
                with self.assertRaises(Sentinel):
                    task._run_short_patrol(full_map=True)
            task.validate_detection_assets.assert_not_called()
            task._prepare_perception_trial.assert_called_once_with()
            task._patrol_budget.assert_called_once_with()

    def test_real_start_still_requires_private_assets(self):
        """真实启动（executor 无 simulate 标记）必须先过私有素材门。"""
        with TemporaryDirectory() as folder:
            task = self.make_task(Path(folder))
            task.executor = SimpleNamespace()
            task.config = {'运行模式': '全地图巡航', '地图': 'felis'}
            task._patrol_control_config = Mock(return_value={'mode': '固定镜头 WASD'})
            task._wasd_context_now = Mock(return_value='synthetic')
            task._prepare_perception_trial = Mock()
            task.loop = Mock(return_value=iter((np.zeros((1080, 1920, 3), np.uint8),)))
            task.timestamp_for_frame = Mock(return_value=100.)
            task.sleep = Mock()
            for name in ('_patrol_ensure_world_screen', '_first_failure_close_map', '_patrol_teleport',
                         '_patrol_takeoff', '_special_flush', '_patrol_save_stop_frame', '_patrol_flush_heading_reader',
                         '_patrol_close_wasd_b'):
                setattr(task, name, Mock())
            with patch('src.tasks.onetime.special_kibo_scan_task.time.perf_counter', return_value=100.1), \
                 patch('src.interaction.background_runtime.install_background'):
                with self.assertRaisesRegex(ValueError, '扫描识别素材不可用'):
                    task._run_short_patrol(full_map=True)
            task._prepare_perception_trial.assert_not_called()

    def test_changed_resolution_preempts_focus_and_budget_retries(self):
        with TemporaryDirectory() as folder:
            task=self.make_task(Path(folder));task._patrol_resolution_required=True
            frame=np.zeros((1138,2021,3),np.uint8)
            with patch.object(SpecialKiboScanTask,'_first_check_input') as input_gate:
                with self.assertRaisesRegex(NavigationError,'2021×1138'):task._first_capture(frame)
            input_gate.assert_not_called()
            with self.assertRaisesRegex(NavigationError,'2021×1138'):task._patrol_budget()
            task._flight.hold.assert_not_called()

    def test_readonly_window_validation_uses_bound_target_and_explicit_error(self):
        with TemporaryDirectory() as folder:
            task=self.make_task(Path(folder));task._interaction=SimpleNamespace(hwnd=42)
            gate=dict(connected=True,resolution_ok=False,width=2021,height=1138)
            with patch('skibo.gates.game_gate',return_value=gate) as probe:
                with self.assertRaisesRegex(NavigationError,'2021×1138'):task.validate_patrol_resolution()
            probe.assert_called_once_with(42)
            task._flight.hold.assert_not_called()


if __name__=='__main__':unittest.main()
