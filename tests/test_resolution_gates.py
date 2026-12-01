"""严格1080P门控合同：只用假窗口/任务，不截图、不激活窗口、不发送输入。"""
from __future__ import annotations

import ctypes
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from skibo import gates
from skibo.engine import EngineRuntime
from skibo.server.api import Api


class NoGameIOTask(SimpleNamespace):
    """访问会创建输入或截图的入口时立即失败，并记录是否被尝试。"""

    def __init__(self):
        super().__init__(metadata_only=False, enabled=False, paused=False, info={},
                         _interaction=None, _capture=None, game_io=Mock())

    @property
    def interaction(self):
        self.game_io('interaction')
        raise AssertionError('门控不得创建输入通道')

    @property
    def frame(self):
        self.game_io('frame')
        raise AssertionError('门控不得读取截图')

    def next_frame(self):
        self.game_io('next_frame')
        raise AssertionError('门控不得触发截图')


class ResolutionGateContracts(unittest.TestCase):
    def test_only_exact_1920_by_1080_is_accepted(self):
        for width, height, expected in ((1920, 1080, True), (2021, 1138, False),
                                        (2560, 1440, False), (1918, 1078, False),
                                        (1920, 1078, False), (1918, 1080, False)):
            with self.subTest(width=width, height=height), patch(
                    'skibo.gates.find_game_window', return_value=(42, '游戏', width, height)):
                result = gates.game_gate()
            self.assertEqual(result['ok'], expected)
            self.assertEqual(result['resolution_ok'], expected)
            self.assertTrue(result['connected'])
            self.assertEqual((result['expected_width'], result['expected_height']), (1920, 1080))
            self.assertEqual(result['current'], f'{width}×{height}')
            if expected:
                self.assertEqual(result['reason'], '')
            else:
                self.assertIn(f'{width}×{height}', result['reason'])
                self.assertIn('1920×1080', result['reason'])
                self.assertIn('游戏设置', result['reason'])

    def test_missing_or_unknown_size_never_passes(self):
        for hwnd, width, height in ((0, 0, 0), (42, 0, 0), (42, 1920, 0), (42, 0, 1080)):
            with self.subTest(hwnd=hwnd, width=width, height=height), patch(
                    'skibo.gates.find_game_window', return_value=(hwnd, '游戏', width, height)):
                result = gates.game_gate()
            self.assertFalse(result['ok'])
            self.assertFalse(result['resolution_ok'])
            self.assertEqual(result['connected'], bool(hwnd))
            self.assertEqual(result['current'], '未知')
            self.assertIn('未知', result['reason'])
            self.assertIn('1920×1080', result['reason'])
            self.assertIn('游戏设置', result['reason'])


class PhysicalWindowContracts(unittest.TestCase):
    def setUp(self):
        self.window = SimpleNamespace(
            IsWindow=Mock(return_value=True), IsWindowVisible=Mock(return_value=True),
            IsIconic=Mock(return_value=False), GetWindowText=Mock(return_value='游戏'),
            GetClientRect=Mock(return_value=(0, 0, 1920, 1080)))
        self.resolver = Mock(return_value=42)
        self.awareness = Mock(return_value=1234)
        self.global_dpi = Mock(side_effect=AssertionError('禁止修改全局DPI'))
        self.activate = Mock(side_effect=AssertionError('禁止激活窗口或发送输入'))
        self.window.SetForegroundWindow = self.activate
        self.window.SetActiveWindow = self.activate
        self.window.ShowWindow = self.activate
        self.window.SetFocus = self.activate
        windll = SimpleNamespace(user32=SimpleNamespace(
            SetThreadDpiAwarenessContext=self.awareness,
            SetProcessDpiAwarenessContext=self.global_dpi, SetProcessDPIAware=self.global_dpi,
            SendInput=self.activate), shcore=SimpleNamespace(SetProcessDpiAwareness=self.global_dpi))
        modules = patch.dict('sys.modules', {
            'win32gui': self.window,
            'src.core.game_window': SimpleNamespace(find_game_hwnd=self.resolver)})
        modules.start()
        self.addCleanup(modules.stop)
        dll = patch.object(gates.ctypes, 'windll', windll, create=True)
        dll.start()
        self.addCleanup(dll.stop)

    def tearDown(self):
        self.global_dpi.assert_not_called()
        self.activate.assert_not_called()

    def test_client_rect_is_read_in_physical_context_and_previous_context_restored(self):
        def client_rect(hwnd):
            self.assertEqual(hwnd, 42)
            self.assertEqual(self.awareness.call_count, 1)
            context = self.awareness.call_args.args[0]
            # 125%缩放下逻辑尺寸可能是1536×864；这里只接受临时物理像素上下文。
            if context.value == ctypes.c_void_p(-4).value:
                return 0, 0, 1920, 1080
            return 0, 0, 1536, 864

        self.window.GetClientRect.side_effect = client_rect
        result = gates.game_gate()
        self.assertTrue(result['resolution_ok'])
        self.resolver.assert_called_once_with(None, timeout=0)
        self.assertEqual(self.awareness.call_count, 2)
        self.assertEqual(self.awareness.call_args, call(1234))

    def test_explicit_target_and_zero_do_not_select_another_window(self):
        self.assertEqual(gates.find_game_window(77), (77, '游戏', 1920, 1080))
        self.window.GetClientRect.assert_called_once_with(77)
        self.assertEqual(gates.find_game_window(0), (0, '', 0, 0))
        self.resolver.assert_not_called()
        self.window.GetClientRect.assert_called_once_with(77)

    def test_minimized_window_is_rejected_even_with_cached_1080p_rect(self):
        self.window.IsIconic.return_value = True
        result = gates.game_gate()
        self.assertTrue(result['connected'])
        self.assertFalse(result['resolution_ok'])
        self.assertEqual(result['current'], '未知')
        self.assertIn('最小化', result['reason'])
        self.window.GetClientRect.assert_not_called()
        self.awareness.assert_not_called()

    def test_minimizing_during_geometry_read_is_rejected_and_context_restored(self):
        self.window.IsIconic.side_effect = [False, True]
        self.assertFalse(gates.game_gate()['resolution_ok'])
        self.assertEqual(self.awareness.call_args, call(1234))

    def test_unknown_window_state_does_not_read_or_accept_cached_rect(self):
        self.window.IsIconic.side_effect = OSError('窗口状态不可读')
        self.assertFalse(gates.game_gate()['resolution_ok'])
        self.window.GetClientRect.assert_not_called()
        self.awareness.assert_not_called()

    def test_failed_dpi_context_does_not_fall_back_to_logical_pixels(self):
        self.awareness.return_value = 0
        self.assertFalse(gates.game_gate()['resolution_ok'])
        self.assertEqual(self.awareness.call_count, 1)
        self.window.GetClientRect.assert_not_called()

    def test_failed_dpi_restore_rejects_otherwise_valid_size(self):
        self.awareness.side_effect = [1234, 0]
        result = gates.game_gate()
        self.assertFalse(result['resolution_ok'])
        self.assertEqual(result['current'], '未知')

    def test_failed_geometry_restores_context_and_rejects_unknown_size(self):
        self.window.GetClientRect.side_effect = OSError('客户区不可读')
        result = gates.game_gate()
        self.assertFalse(result['resolution_ok'])
        self.assertEqual(result['current'], '未知')
        self.assertEqual(self.awareness.call_count, 2)
        self.assertEqual(self.awareness.call_args, call(1234))


class ResolutionApiContracts(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.task = NoGameIOTask()
        self.task.validate_patrol_resolution = Mock(side_effect=AssertionError('GET不得启动任务校验'))
        self.task.validate_detection_assets = Mock(side_effect=AssertionError('GET不得启动任务校验'))
        self.runtime = SimpleNamespace(
            simulate=False, task=self.task, runner=Mock(), start=Mock(),
            snapshot=lambda: {'boot_error': ''})
        self.api = Api(self.runtime, Path(directory.name), readonly=False)
        for stub in (patch('skibo.gates.is_admin', return_value=True),
                     patch('src.image.detection_assets.inspect_detection_assets',
                           return_value=[{'ok': True, 'detail': '合成素材'}])):
            stub.start()
            self.addCleanup(stub.stop)

    def tearDown(self):
        self.task.game_io.assert_not_called()
        self.task.validate_patrol_resolution.assert_not_called()
        self.task.validate_detection_assets.assert_not_called()
        self.runtime.start.assert_not_called()
        self.runtime.runner.start.assert_not_called()
        self.assertIsNone(self.task._interaction)
        self.assertIsNone(self.task._capture)

    def test_resolution_row_shows_exact_size_and_game_settings_remedy(self):
        for width, height in ((2021, 1138), (2560, 1440), (1918, 1078)):
            with self.subTest(width=width, height=height), patch(
                    'skibo.gates.find_game_window', return_value=(42, '游戏', width, height)):
                result = self.api.gates()
            rows = {row['name']: row for row in result['rows']}
            self.assertTrue(rows['游戏窗口已连接']['ok'])
            row = rows['游戏画面 1920×1080']
            self.assertFalse(row['ok'])
            self.assertIn(f'{width}×{height}', row['text'])
            self.assertIn('游戏设置', row['text'])
            self.assertIn('1920×1080', row['text'])

    def test_exact_resolution_has_clear_pass_text_without_starting_task(self):
        with patch('skibo.gates.find_game_window', return_value=(42, '游戏', 1920, 1080)):
            rows = {row['name']: row for row in self.api.gates()['rows']}
        self.assertEqual(rows['游戏画面 1920×1080'], {
            'name': '游戏画面 1920×1080', 'ok': True, 'text': '1920×1080'})

    def test_unknown_resolution_is_explicit_and_rejected(self):
        with patch('skibo.gates.find_game_window', return_value=(42, '游戏', 0, 0)):
            rows = {row['name']: row for row in self.api.gates()['rows']}
        row = rows['游戏画面 1920×1080']
        self.assertFalse(row['ok'])
        self.assertIn('未知', row['text'])
        self.assertIn('游戏设置', row['text'])


class ResolutionEngineContracts(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.runtime = EngineRuntime(Path(directory.name))
        self.task = NoGameIOTask()
        self.runtime.task = self.task
        self.runtime.runner = Mock()
        self.runtime.runner.start.return_value = True
        self.runtime.runner.resume.return_value = True
        self.dimensions = (1920, 1080)
        self.order = []
        self.task.validate_detection_assets = Mock(side_effect=lambda: self.order.append('assets'))

        def validate_resolution():
            self.order.append('resolution')
            result = gates.game_gate(42)
            if not result['resolution_ok']:
                raise ValueError(result['reason'])
            return result

        self.task.validate_patrol_resolution = Mock(side_effect=validate_resolution)
        self.queued = []
        queue = patch.object(self.runtime, '_run_action',
                             side_effect=lambda name, action: self.queued.append(action) or True)
        self.queue = queue.start()
        self.addCleanup(queue.stop)
        geometry = patch('skibo.gates.find_game_window',
                         side_effect=lambda *_: (42, '游戏', *self.dimensions))
        self.geometry = geometry.start()
        self.addCleanup(geometry.stop)

    def tearDown(self):
        self.task.game_io.assert_not_called()
        self.assertIsNone(self.task._interaction)
        self.assertIsNone(self.task._capture)
        self.assertIsNone(self.runtime._action_thread)

    def test_wrong_resolution_rejected_synchronously_before_queue_or_runner(self):
        for dimensions in ((2021, 1138), (2560, 1440), (1918, 1078), (0, 0)):
            with self.subTest(dimensions=dimensions):
                self.dimensions = dimensions
                with self.assertRaisesRegex(ValueError, '游戏设置'):
                    self.runtime.start()
        self.assertEqual(self.order, ['assets', 'resolution'] * 4)
        self.queue.assert_not_called()
        self.runtime.runner.start.assert_not_called()
        self.runtime.runner.resume.assert_not_called()

    def test_start_command_returns_current_size_and_remedy_on_rejection(self):
        self.dimensions = (2021, 1138)
        api = Api(self.runtime, self.runtime.root, readonly=False)
        result = api.command('start')
        self.assertFalse(result['ok'])
        self.assertIn('2021×1138', result['error'])
        self.assertIn('1920×1080', result['error'])
        self.assertIn('游戏设置', result['error'])
        self.queue.assert_not_called()
        self.runtime.runner.start.assert_not_called()

    def test_queued_start_rechecks_and_rejects_resolution_changed_after_submission(self):
        self.assertTrue(self.runtime.start())
        self.runtime.runner.start.assert_not_called()
        self.dimensions = (2560, 1440)
        with self.assertRaisesRegex(ValueError, '2560×1440'):
            self.queued.pop()()
        self.assertEqual(self.task.validate_patrol_resolution.call_count, 2)
        self.runtime.runner.start.assert_not_called()
        self.runtime.runner.resume.assert_not_called()
        self.assertIsNone(self.runtime._running_since)

    def test_queued_start_rechecks_before_resuming_paused_task(self):
        self.task.enabled = self.task.paused = True
        self.assertTrue(self.runtime.start())
        self.dimensions = (2021, 1138)
        with self.assertRaisesRegex(ValueError, '2021×1138'):
            self.queued.pop()()
        self.runtime.runner.resume.assert_not_called()
        self.runtime.runner.start.assert_not_called()

    def test_exact_resolution_starts_only_after_both_checks(self):
        self.assertTrue(self.runtime.start())
        self.assertEqual(self.order, ['assets', 'resolution'])
        self.runtime.runner.start.assert_not_called()
        self.queued.pop()()
        self.assertEqual(self.order, ['assets', 'resolution', 'resolution'])
        self.runtime.runner.start.assert_called_once_with()

    def test_pure_fake_without_validators_keeps_existing_start_contract(self):
        del self.task.validate_patrol_resolution
        del self.task.validate_detection_assets
        self.assertTrue(self.runtime.start())
        self.queued.pop()()
        self.runtime.runner.start.assert_called_once_with()
        self.geometry.assert_not_called()


if __name__ == '__main__':
    unittest.main()
