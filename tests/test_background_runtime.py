"""后台运行时合同：隔离加载原实现，全部输入工厂、截图及 OS API 使用替身。"""
import ast
import importlib.util
import sys
import threading
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call, patch

from src.autopilot import BACKGROUND_CONFIG_KEY
from src.interaction.background import BackgroundInteraction
from src.map.wasd_navigation import NavigationError


_ROOT = Path(__file__).resolve().parents[1]
_BLOCKED_IMPORTS = {name: None for name in (
    'pynput', 'pynput.keyboard', 'pynput.mouse', 'win32api', 'win32con',
    'win32ui', 'win32process', 'src.core.interaction', 'src.interaction.mouse',
)}


class FakeScreenCapture:
    """只保留父类调用接口，不加载 WGC、GDI、几何或窗口工厂。"""

    def __init__(self, hwnd=None, *, backend=None):
        self.hwnd = hwnd
        self.requested_backend = backend
        self.read = Mock()
        self.close = Mock(return_value=True)

    def ensure_hwnd(self):
        raise AssertionError('绑定截图不得调用父类的重找窗口入口')

    def capture_frame(self):
        return self.read()


def _load_isolated(name, relative_path, replacements):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {**_BLOCKED_IMPORTS, **replacements, name: module}):
        spec.loader.exec_module(module)
    return module


_capture_module = ModuleType('src.core.capture')
_capture_module.ScreenCapture = FakeScreenCapture
_runtime = _load_isolated('_background_runtime_contract', 'src/interaction/background_runtime.py',
                          {'src.core.capture': _capture_module})
_flight = _load_isolated('_background_flight_contract', 'src/interaction/flight.py',
                         {'win32gui': SimpleNamespace()})


def _task_methods():
    # 执行原方法节点；不导入完整任务的 UI、识别、pynput 或配置初始化链。
    path = _ROOT / 'src/tasks/onetime/special_kibo_scan_task.py'
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    constants = {'MAP_UI_RECTS_1080P', 'MAP_CLICK_EDGE_MARGIN_PX',
                 'MAP_DRAG_START_CANDIDATES_1080P'}
    nodes = [node for node in tree.body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id in constants for target in node.targets)]
    nodes.append(next(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name == '_map_drag_start_ok'))
    task = next(node for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == 'SpecialKiboScanTask')
    names = {'_patrol_map_input', '_patrol_map_drag', '_cleanup'}
    methods = [node for node in task.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != names:
        raise AssertionError('后台任务入口已变更，需同步合同加载器')
    nodes.append(ast.ClassDef(name='TaskMethods', bases=[], keywords=[], body=methods, decorator_list=[]))
    namespace = {'NavigationError': NavigationError, 'game_input_allowed': _flight.game_input_allowed}
    code = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(code, str(path), 'exec'), namespace)
    return namespace['TaskMethods'], namespace


_TaskMethods, _task_globals = _task_methods()


class RuntimeFixture(unittest.TestCase):
    def setUp(self):
        self.old_input = SimpleNamespace(release_all=Mock(return_value=True))
        self.old_capture = SimpleNamespace(close=Mock(return_value=True))
        self.task = SimpleNamespace(
            config={BACKGROUND_CONFIG_KEY: True}, enabled=True, metadata_only=False,
            exit_event=threading.Event(),
            executor=SimpleNamespace(paused=False, exit_event=threading.Event()),
            get_game_hwnd=Mock(return_value=7), info_set=Mock(), log_info=Mock(),
            _interaction=self.old_input, _capture=self.old_capture,
            _background_interaction=None, _background_capture=None,
            _background_previous=None, _background_requested=None, _first_report={})
        # spec 只模拟真实类型身份；不运行 BackgroundInteraction 构造或 Win32 API。
        self.channel = Mock(spec=BackgroundInteraction)
        self.channel.hwnd = 7
        self.channel.can_input.side_effect = lambda: _runtime.lifecycle_allowed(self.task)
        self.channel.release_all.return_value = True
        self.channel.status.side_effect = lambda: {
            'mode': 'background', 'backend': 'win32_post_message',
            'support': 'unverified_game_consumption', 'hwnd': 7,
            'owned_keys': dict(self.residual), 'residual_keys': dict(self.residual),
            'last_error': None,
        }
        self.residual = {}
        self.capture = SimpleNamespace(close=Mock(return_value=True), capture_frame=Mock())
        self.factory = self.start_patch(patch.object(_runtime, 'BackgroundInteraction', return_value=self.channel))
        self.capture_factory = self.start_patch(patch.object(_runtime, 'BoundBackgroundCapture', return_value=self.capture))
        self.gui = SimpleNamespace(
            GetForegroundWindow=Mock(return_value=999),
            ClientToScreen=Mock(side_effect=AssertionError('不得换算全局光标坐标')),
            SetForegroundWindow=Mock(side_effect=AssertionError('不得激活窗口')))
        self.start_patch(patch.object(_flight, 'win32gui', self.gui))

    def start_patch(self, item):
        result = item.start()
        self.addCleanup(item.stop)
        return result

    def install(self):
        _runtime.install_background(self.task)

    def assert_bound(self):
        self.assertIs(self.task._interaction, self.channel)
        self.assertIs(self.task._capture, self.capture)
        self.assertIs(self.task._background_interaction, self.channel)
        self.assertIs(self.task._background_capture, self.capture)
        self.assertEqual(self.task._background_previous, (self.old_input, self.old_capture))
        self.assertIs(self.task._background_requested, True)

    def assert_restored(self):
        self.assertIs(self.task._interaction, self.old_input)
        self.assertIs(self.task._capture, self.old_capture)
        self.assertIsNone(self.task._background_interaction)
        self.assertIsNone(self.task._background_capture)
        self.assertIsNone(self.task._background_previous)
        self.assertIsNone(self.task._background_requested)


class BackgroundLifecycleTests(RuntimeFixture):
    def test_missing_or_false_option_preserves_original_channels_without_factories(self):
        for config in ({}, {BACKGROUND_CONFIG_KEY: False}):
            with self.subTest(config=config):
                self.task.config = config
                self.install()
                self.assertIs(self.task._background_requested, False)
                self.assertIs(self.task._interaction, self.old_input)
                self.assertIs(self.task._capture, self.old_capture)
        self.factory.assert_not_called()
        self.capture_factory.assert_not_called()
        self.old_input.release_all.assert_not_called()
        self.old_capture.close.assert_not_called()
        self.task.get_game_hwnd.assert_not_called()

    def test_non_boolean_option_never_constructs_or_releases_channels(self):
        for value in (None, 0, 1, '', 'true', [], {}):
            with self.subTest(value=value):
                self.task.config[BACKGROUND_CONFIG_KEY] = value
                with self.assertRaisesRegex(NavigationError, '布尔值'):
                    self.install()
        self.factory.assert_not_called()
        self.capture_factory.assert_not_called()
        self.old_input.release_all.assert_not_called()
        self.old_capture.close.assert_not_called()

    def test_metadata_camera_mode_and_residual_binding_are_rejected_before_switch(self):
        cases = (('metadata_only', True, '离线元数据'),
                 ('camera', '镜头导航', '固定镜头 WASD'),
                 ('_background_interaction', self.channel, '清理未确认'))
        for name, value, reason in cases:
            with self.subTest(case=name):
                if name == 'camera':
                    self.task.config['巡航控制方式'] = value
                else:
                    setattr(self.task, name, value)
                try:
                    with self.assertRaisesRegex(NavigationError, reason):
                        self.install()
                finally:
                    if name == 'camera':
                        self.task.config.pop('巡航控制方式')
                    else:
                        setattr(self.task, name, False if name == 'metadata_only' else None)
        self.factory.assert_not_called()
        self.capture_factory.assert_not_called()
        self.old_input.release_all.assert_not_called()
        self.old_capture.close.assert_not_called()

    def test_install_releases_previous_channels_then_binds_and_reports_unverified_transport(self):
        order = Mock()
        order.attach_mock(self.old_input.release_all, 'old_release')
        order.attach_mock(self.old_capture.close, 'old_close')
        order.attach_mock(self.factory, 'make_input')
        order.attach_mock(self.capture_factory, 'make_capture')
        self.install()
        allowed = self.factory.call_args.args[1]
        self.assertEqual(order.mock_calls[:4], [call.old_release(), call.old_close(),
                         call.make_input(7, allowed), call.make_capture(self.channel)])
        self.channel.status.assert_called_once_with()
        self.assertTrue(callable(allowed))
        self.assertTrue(allowed())
        self.task.executor.paused = True
        self.assertFalse(allowed())
        self.task.executor.paused = False
        self.assertTrue(allowed())
        self.assert_bound()
        self.task.get_game_hwnd.assert_called_once_with()
        self.assertEqual(self.task._first_report['background_input']['support'], 'unverified_game_consumption')
        self.task.info_set.assert_called_once()
        self.gui.GetForegroundWindow.assert_not_called()

    def test_lifecycle_requires_enabled_unpaused_and_both_exit_events(self):
        self.assertTrue(_runtime.lifecycle_allowed(self.task))
        for action, restore in (
            (lambda: setattr(self.task, 'enabled', False), lambda: setattr(self.task, 'enabled', True)),
            (lambda: setattr(self.task.executor, 'paused', True), lambda: setattr(self.task.executor, 'paused', False)),
            (self.task.exit_event.set, self.task.exit_event.clear),
            (self.task.executor.exit_event.set, self.task.executor.exit_event.clear),
        ):
            action()
            self.assertFalse(_runtime.lifecycle_allowed(self.task))
            restore()
            self.assertTrue(_runtime.lifecycle_allowed(self.task))
        for broken in (None, SimpleNamespace(), SimpleNamespace(enabled=True, executor=SimpleNamespace())):
            self.assertFalse(_runtime.lifecycle_allowed(broken))
        self.task.exit_event = SimpleNamespace(is_set=Mock(side_effect=RuntimeError('退出状态不可读')))
        self.assertFalse(_runtime.lifecycle_allowed(self.task))
        self.factory.assert_not_called()
        self.gui.GetForegroundWindow.assert_not_called()

    def test_unconfirmed_previous_release_or_close_never_constructs_background(self):
        self.old_input.release_all.return_value = False
        with self.assertRaisesRegex(NavigationError, '原输入通道释放未确认'):
            self.install()
        self.old_capture.close.assert_not_called()
        self.old_input.release_all.return_value = True
        self.old_capture.close.return_value = False
        with self.assertRaisesRegex(NavigationError, '原截图通道关闭未确认'):
            self.install()
        self.assertIs(self.task._interaction, self.old_input)
        self.assertIs(self.task._capture, self.old_capture)
        self.factory.assert_not_called()
        self.capture_factory.assert_not_called()

    def test_interaction_factory_exception_leaves_original_references_and_no_capture(self):
        self.factory.side_effect = RuntimeError('mock input factory')
        with self.assertRaisesRegex(RuntimeError, 'mock input factory'):
            self.install()
        self.capture_factory.assert_not_called()
        self.assertIs(self.task._interaction, self.old_input)
        self.assertIs(self.task._capture, self.old_capture)
        self.assertIsNone(self.task._background_interaction)
        self.assertFalse(_flight.game_input_allowed(self.task))
        self.gui.GetForegroundWindow.assert_not_called()

    def test_capture_factory_exception_releases_constructed_input_and_preserves_original_refs(self):
        error = RuntimeError('mock capture factory')
        self.capture_factory.side_effect = error
        with self.assertRaisesRegex(RuntimeError, 'mock capture factory') as caught:
            self.install()
        self.assertIs(caught.exception, error)
        self.channel.release_all.assert_called_once_with()
        self.assert_restored()
        self.capture.close.assert_not_called()
        self.assertIs(self.task._first_report['background_input']['cleanup_confirmed'], True)
        self.assertEqual(self.task._first_report['background_input']['cleanup_errors'], [])
        self.assertFalse(_flight.game_input_allowed(self.task))
        self.task.info_set.assert_not_called()
        self.gui.GetForegroundWindow.assert_not_called()

    def test_capture_factory_sees_cleanup_binding_before_active_channel_switch(self):
        def construct(channel):
            self.assertIs(channel, self.channel)
            self.assertIs(self.task._background_interaction, channel)
            self.assertIsNone(self.task._background_capture)
            self.assertEqual(self.task._background_previous, (self.old_input, self.old_capture))
            self.assertIs(self.task._interaction, self.old_input)
            self.assertIs(self.task._capture, self.old_capture)
            self.assertFalse(_flight.game_input_allowed(self.task))
            return self.capture
        self.capture_factory.side_effect = construct
        self.install()
        self.assert_bound()
        self.channel.can_input.assert_not_called()
        self.gui.GetForegroundWindow.assert_not_called()

    def test_failed_capture_rollback_retains_owner_original_cause_and_retry_with_no_capture(self):
        for raises in (False, True):
            with self.subTest(raises=raises):
                error = RuntimeError('mock capture factory')
                self.capture_factory.side_effect = error
                self.residual = {'w': 1}
                self.channel.release_all.reset_mock()
                self.channel.release_all.return_value = False
                self.channel.release_all.side_effect = RuntimeError('mock release') if raises else None
                with self.assertRaisesRegex(NavigationError, '后台截图创建失败，清理未确认') as caught:
                    self.install()
                self.assertIs(caught.exception.__cause__, error)
                self.channel.release_all.assert_called_once_with()
                self.assertIs(self.task._background_interaction, self.channel)
                self.assertIsNone(self.task._background_capture)
                self.assertEqual(self.task._background_previous, (self.old_input, self.old_capture))
                self.assertIs(self.task._interaction, self.old_input)
                self.assertIs(self.task._capture, self.old_capture)
                self.assertIs(self.task._background_requested, True)
                report = self.task._first_report['background_input']
                self.assertIs(report['cleanup_confirmed'], False)
                self.assertEqual(report['residual_keys'], {'w': 1})
                self.assertEqual(report['cleanup_errors'], ['输入释放：mock release'] if raises else [])
                self.assertFalse(_flight.game_input_allowed(self.task))
                self.task.config[BACKGROUND_CONFIG_KEY] = False
                with self.assertRaisesRegex(NavigationError, '上次后台输入或截图清理未确认'):
                    self.install()
                self.assertIs(self.task._background_requested, True)
                self.channel.release_all.side_effect = None
                self.channel.release_all.return_value = True
                self.residual.clear()
                self.assertTrue(_runtime.close_background(self.task))
                self.assert_restored()
                self.assertEqual(self.task._first_report['background_input']['cleanup_errors'], [])
                self.capture.close.assert_not_called()
                self.task.config[BACKGROUND_CONFIG_KEY] = True
        self.task.info_set.assert_not_called()
        self.gui.GetForegroundWindow.assert_not_called()

    def test_disabled_or_missing_option_cannot_bypass_residual_binding(self):
        for config in ({}, {BACKGROUND_CONFIG_KEY: False}):
            with self.subTest(config=config):
                self.task.config = {BACKGROUND_CONFIG_KEY: True}
                self.install()
                self.channel.release_all.return_value = False
                self.assertFalse(_runtime.close_background(self.task))
                self.task.config = config
                before = (self.factory.call_count, self.capture_factory.call_count,
                          self.old_input.release_all.call_count, self.old_capture.close.call_count)
                with self.assertRaisesRegex(NavigationError, '上次后台输入或截图清理未确认'):
                    self.install()
                self.assert_bound()
                self.assertEqual(before, (self.factory.call_count, self.capture_factory.call_count,
                                         self.old_input.release_all.call_count, self.old_capture.close.call_count))
                self.channel.release_all.return_value = True
                self.assertTrue(_runtime.close_background(self.task))
                self.assert_restored()
                self.install()
                self.assertIs(self.task._background_requested, False)

    def test_close_without_background_is_idempotent_and_never_initializes_resources(self):
        self.task._background_requested = True
        self.assertTrue(_runtime.close_background(self.task))
        self.assertTrue(_runtime.close_background(self.task))
        self.assert_restored()
        self.factory.assert_not_called()
        self.capture_factory.assert_not_called()
        self.old_input.release_all.assert_not_called()
        self.old_capture.close.assert_not_called()

    def test_successful_close_restores_previous_channels_only_after_both_confirm(self):
        self.install()
        order = Mock()
        order.attach_mock(self.channel.release_all, 'release')
        order.attach_mock(self.capture.close, 'close')
        self.task.enabled = False
        self.task.executor.paused = True
        self.task.exit_event.set()
        self.task.executor.exit_event.set()
        self.assertTrue(_runtime.close_background(self.task))
        self.assertEqual(order.mock_calls, [call.release(), call.close()])
        self.assert_restored()
        report = self.task._first_report['background_input']
        self.assertIs(report['cleanup_confirmed'], True)
        self.assertEqual(report['cleanup_errors'], [])
        self.assertTrue(_runtime.close_background(self.task))
        self.assertEqual(order.mock_calls, [call.release(), call.close()])

    def test_unconfirmed_close_retains_residual_owner_blocks_restart_and_allows_retry(self):
        for released, closed in ((False, True), (True, False), (False, False)):
            with self.subTest(released=released, closed=closed):
                self.install()
                self.channel.release_all.return_value = released
                self.capture.close.return_value = closed
                self.residual = {'w': 1} if not released else {}
                self.assertFalse(_runtime.close_background(self.task))
                self.assert_bound()
                report = self.task._first_report['background_input']
                self.assertIs(report['cleanup_confirmed'], False)
                self.assertEqual(report['residual_keys'], self.residual)
                with self.assertRaisesRegex(NavigationError, '清理未确认'):
                    self.install()
                self.channel.release_all.return_value = True
                self.capture.close.return_value = True
                self.residual.clear()
                self.assertTrue(_runtime.close_background(self.task))
                self.assert_restored()
                self.assertIs(self.task._first_report['background_input']['cleanup_confirmed'], True)

    def test_cleanup_exceptions_attempt_both_resources_record_errors_and_preserve_binding(self):
        for input_error, capture_error in ((True, False), (False, True), (True, True)):
            with self.subTest(input_error=input_error, capture_error=capture_error):
                self.install()
                self.channel.release_all.reset_mock()
                self.capture.close.reset_mock()
                self.channel.release_all.side_effect = RuntimeError('mock release') if input_error else None
                self.capture.close.side_effect = RuntimeError('mock close') if capture_error else None
                self.assertFalse(_runtime.close_background(self.task))
                self.channel.release_all.assert_called_once_with()
                self.capture.close.assert_called_once_with()
                self.assert_bound()
                report = self.task._first_report['background_input']
                self.assertIs(report['cleanup_confirmed'], False)
                self.assertEqual(report['cleanup_errors'],
                                 (['输入释放：mock release'] if input_error else [])
                                 + (['截图关闭：mock close'] if capture_error else []))
                self.channel.release_all.side_effect = None
                self.capture.close.side_effect = None
                self.assertTrue(_runtime.close_background(self.task))
                self.assert_restored()
                self.assertEqual(self.task._first_report['background_input']['cleanup_errors'], [])

    def test_lifecycle_does_not_require_report_or_preexisting_channels(self):
        self.task._interaction = self.task._capture = None
        self.task._first_report = None
        self.install()
        self.assertEqual(self.task._background_previous, (None, None))
        self.assertTrue(_runtime.close_background(self.task))
        self.assertIsNone(self.task._interaction)
        self.assertIsNone(self.task._capture)
        self.old_input.release_all.assert_not_called()
        self.old_capture.close.assert_not_called()


class BoundBackgroundCaptureTests(unittest.TestCase):
    def setUp(self):
        self.channel = SimpleNamespace(hwnd=7, can_input=Mock(return_value=True))
        self.capture = _runtime.BoundBackgroundCapture(self.channel)
        self.frame = object()
        self.capture.read.return_value = (self.frame, 123.25)

    def test_capture_is_forced_wgc_and_keeps_bound_hwnd_without_window_rediscovery(self):
        self.assertEqual(self.capture.hwnd, 7)
        self.assertEqual(self.capture.requested_backend, 'wgc')
        self.capture.hwnd = 999
        self.assertEqual(self.capture.ensure_hwnd(), 7)
        self.channel.can_input.assert_called_once_with()
        self.capture.read.assert_not_called()

    def test_frame_and_source_timestamp_pass_through_after_two_permission_checks(self):
        frame, stamp = self.capture.capture_frame()
        self.assertIs(frame, self.frame)
        self.assertEqual(stamp, 123.25)
        self.assertEqual(self.channel.can_input.call_count, 2)
        self.capture.read.assert_called_once_with()

    def test_denial_before_capture_never_reads_or_falls_back(self):
        self.channel.can_input.return_value = False
        with self.assertRaisesRegex(NavigationError, '后台截图目标失效'):
            self.capture.capture_frame()
        self.capture.read.assert_not_called()

    def test_denial_after_capture_never_publishes_pre_stop_frame(self):
        self.channel.can_input.side_effect = [True, False]
        with self.assertRaisesRegex(NavigationError, '后台截图目标失效'):
            self.capture.capture_frame()
        self.capture.read.assert_called_once_with()
        self.assertEqual(self.channel.can_input.call_count, 2)

    def test_capture_error_propagates_without_second_backend_or_window_lookup(self):
        self.capture.read.side_effect = RuntimeError('mock WGC read')
        with self.assertRaisesRegex(RuntimeError, 'mock WGC read'):
            self.capture.capture_frame()
        self.capture.read.assert_called_once_with()
        self.channel.can_input.assert_called_once_with()

    def test_empty_source_frame_preserves_timestamp_without_inventing_pixels(self):
        self.capture.read.return_value = (None, 123.5)
        self.assertEqual(self.capture.capture_frame(), (None, 123.5))
        self.assertEqual(self.channel.can_input.call_count, 2)


class BackgroundInputGateTests(RuntimeFixture):
    def test_bound_background_allows_unfocused_input_without_foreground_or_target_lookup(self):
        self.install()
        self.task.get_game_hwnd.reset_mock()
        self.assertTrue(_flight.game_input_allowed(self.task))
        self.channel.can_input.assert_called_once_with()
        self.gui.GetForegroundWindow.assert_not_called()
        self.task.get_game_hwnd.assert_not_called()

    def test_pause_disable_and_executor_exit_deny_before_transport_query(self):
        self.install()
        for action, restore in (
            (lambda: setattr(self.task, 'enabled', False), lambda: setattr(self.task, 'enabled', True)),
            (lambda: setattr(self.task.executor, 'paused', True), lambda: setattr(self.task.executor, 'paused', False)),
            (self.task.executor.exit_event.set, self.task.executor.exit_event.clear),
        ):
            action()
            self.assertFalse(_flight.game_input_allowed(self.task))
            restore()
        self.channel.can_input.assert_not_called()
        self.gui.GetForegroundWindow.assert_not_called()

    def test_task_exit_and_transport_denial_or_exception_never_fall_back(self):
        self.install()
        self.task.exit_event.set()
        self.assertFalse(_flight.game_input_allowed(self.task))
        self.task.exit_event.clear()
        self.channel.can_input.side_effect = None
        self.channel.can_input.return_value = False
        self.assertFalse(_flight.game_input_allowed(self.task))
        self.channel.can_input.side_effect = RuntimeError('mock transport')
        self.assertFalse(_flight.game_input_allowed(self.task))
        self.gui.GetForegroundWindow.assert_not_called()

    def test_missing_wrong_type_or_mismatched_transport_denies_even_when_game_foreground(self):
        self.gui.GetForegroundWindow.return_value = 7
        for transport, active in ((None, self.old_input), (object(), self.old_input),
                                  (self.channel, self.old_input), (self.channel, None)):
            with self.subTest(transport=transport, active=active):
                self.task._background_interaction = transport
                self.task._interaction = active
                self.assertFalse(_flight.game_input_allowed(self.task))
        self.channel.can_input.assert_not_called()
        self.gui.GetForegroundWindow.assert_not_called()
        self.task.get_game_hwnd.assert_not_called()

    def test_default_foreground_path_retains_focus_requirement(self):
        self.task.config = {}
        self.assertFalse(_flight.game_input_allowed(self.task))
        self.gui.GetForegroundWindow.return_value = 7
        self.assertTrue(_flight.game_input_allowed(self.task))
        self.task.executor.paused = True
        self.assertFalse(_flight.game_input_allowed(self.task))
        self.assertEqual(self.gui.GetForegroundWindow.call_count, 2)
        self.channel.can_input.assert_not_called()
        self.factory.assert_not_called()
        self.capture_factory.assert_not_called()


class BackgroundTaskRoutingTests(RuntimeFixture):
    def setUp(self):
        super().setUp()
        self.install()
        self.task._first_report['teleport'] = {}
        self.task._patrol_budget = Mock()
        self.task._patrol_map_frame = Mock()
        self.task.sleep = Mock()
        for name in ('click', 'scroll', 'mouse_down', 'mouse_move', 'mouse_up'):
            getattr(self.channel, name).return_value = True
        self.os_input = SimpleNamespace(
            SetCursorPos=Mock(side_effect=AssertionError('不得移动全局光标')),
            mouse_event=Mock(side_effect=AssertionError('不得派发全局输入')))
        self.click_down = Mock(side_effect=AssertionError('不得走全局 click_down'))
        self.click_up = Mock(side_effect=AssertionError('不得走全局 click_up'))
        self.sleeper = Mock()
        self.hud = Mock(return_value=False)
        regions = ModuleType('src.interaction.input_regions')
        regions.hud_path_blocked = self.hud
        self.start_patch(patch.dict(sys.modules, {
            'win32api': self.os_input, 'win32con': SimpleNamespace(MOUSEEVENTF_WHEEL=0x800),
            'src.interaction.input_regions': regions, 'src.interaction.background_runtime': _runtime,
            'pynput': None, 'pynput.keyboard': None, 'pynput.mouse': None,
        }))
        self.start_patch(patch.dict(_task_globals, {
            'win32gui': self.gui, 'click_down': self.click_down, 'click_up': self.click_up,
            'time': SimpleNamespace(sleep=self.sleeper),
        }))
        self.addCleanup(self.assert_no_global_input)

    def assert_no_global_input(self):
        self.os_input.SetCursorPos.assert_not_called()
        self.os_input.mouse_event.assert_not_called()
        self.click_down.assert_not_called()
        self.click_up.assert_not_called()
        self.gui.ClientToScreen.assert_not_called()
        self.gui.SetForegroundWindow.assert_not_called()
        self.gui.GetForegroundWindow.assert_not_called()

    def test_map_click_and_wheel_route_client_coordinates_only_to_bound_transport(self):
        _TaskMethods._patrol_map_input(self.task, 1285, 570, allow_panel=True)
        self.channel.click.assert_called_once_with(1285, 570, delay=.08)
        self.channel.scroll.assert_not_called()
        _TaskMethods._patrol_map_input(self.task, 960, 540, wheel=True)
        self.channel.scroll.assert_called_once_with(960, 540, -120)
        self.assertEqual(self.task._patrol_map_frame.call_args_list,
                         [call(allow_panel=True, what='输入'), call(allow_panel=False, what='输入')])
        self.sleeper.assert_not_called()

    def test_map_message_denial_raises_without_global_fallback(self):
        for wheel in (False, True):
            with self.subTest(wheel=wheel):
                dispatch = self.channel.scroll if wheel else self.channel.click
                dispatch.return_value = False
                with self.assertRaisesRegex(NavigationError, '后台大地图消息未提交'):
                    _TaskMethods._patrol_map_input(self.task, 960, 540, wheel=wheel)
                dispatch.return_value = True

    def test_missing_transport_blocks_map_click_wheel_and_drag_before_global_input(self):
        self.task._background_interaction = None
        self.task._interaction = self.old_input
        self.gui.GetForegroundWindow.return_value = 7
        for action in (
            lambda: _TaskMethods._patrol_map_input(self.task, 960, 540),
            lambda: _TaskMethods._patrol_map_input(self.task, 960, 540, wheel=True),
            lambda: _TaskMethods._patrol_map_drag(self.task, 90, -60, steps=3),
        ):
            with self.assertRaises(NavigationError):
                action()
        for name in ('click', 'scroll', 'mouse_down', 'mouse_move', 'mouse_up'):
            getattr(self.channel, name).assert_not_called()

    def test_pause_or_hud_obstruction_blocks_map_dispatch(self):
        self.task.executor.paused = True
        with self.assertRaisesRegex(NavigationError, '输入门控拒绝'):
            _TaskMethods._patrol_map_input(self.task, 960, 540)
        self.task.executor.paused = False
        self.hud.return_value = True
        with self.assertRaisesRegex(NavigationError, 'HUD'):
            _TaskMethods._patrol_map_input(self.task, 960, 540, wheel=True)
        with self.assertRaisesRegex(NavigationError, 'HUD'):
            _TaskMethods._patrol_map_drag(self.task, 90, -60, steps=3)
        self.channel.click.assert_not_called()
        self.channel.scroll.assert_not_called()
        self.channel.mouse_down.assert_not_called()

    def test_map_drag_uses_only_virtual_down_moves_and_final_up(self):
        _TaskMethods._patrol_map_drag(self.task, 90, -60, steps=3)
        self.channel.mouse_down.assert_called_once_with(960, 540)
        self.assertEqual(self.channel.mouse_move.call_args_list,
                         [call(990, 520), call(1020, 500), call(1050, 480)])
        self.channel.mouse_up.assert_called_once_with(1050, 480)
        self.assertEqual(self.task._first_report['teleport']['drag_start_pixel'], [960, 540])
        self.assertEqual(self.sleeper.call_args_list, [call(.03)] * 3)
        self.task.sleep.assert_called_once_with(.5)

    def test_drag_down_denial_never_moves_or_releases_unowned_button(self):
        self.channel.mouse_down.return_value = False
        with self.assertRaisesRegex(NavigationError, '按下未提交'):
            _TaskMethods._patrol_map_drag(self.task, 90, -60, steps=3)
        self.channel.mouse_move.assert_not_called()
        self.channel.mouse_up.assert_not_called()
        self.task.sleep.assert_not_called()

    def test_drag_move_denial_or_exception_still_uses_background_cleanup(self):
        for failure in (False, RuntimeError('mock move')):
            with self.subTest(failure=failure):
                self.task._patrol_drag_start_used = 0
                self.channel.mouse_move.reset_mock()
                self.channel.mouse_up.reset_mock()
                self.channel.mouse_move.side_effect = [True, failure]
                expected = RuntimeError if isinstance(failure, Exception) else NavigationError
                with self.assertRaises(expected):
                    _TaskMethods._patrol_map_drag(self.task, 90, -60, steps=3)
                self.channel.mouse_up.assert_called_once_with(1020, 500)
                self.task.sleep.assert_not_called()

    def test_pause_during_drag_releases_last_virtual_point_without_new_movement(self):
        calls = []
        def budget():
            calls.append(None)
            if len(calls) == 3:
                self.task.executor.paused = True
        self.task._patrol_budget.side_effect = budget
        with self.assertRaisesRegex(NavigationError, '输入门控拒绝'):
            _TaskMethods._patrol_map_drag(self.task, 90, -60, steps=3)
        self.channel.mouse_move.assert_called_once_with(990, 520)
        self.channel.mouse_up.assert_called_once_with(990, 520)
        self.task.sleep.assert_not_called()

    def test_hud_obstruction_during_drag_releases_before_blocked_segment(self):
        self.hud.side_effect = [False, False, True]
        with self.assertRaisesRegex(NavigationError, 'HUD 覆盖路径'):
            _TaskMethods._patrol_map_drag(self.task, 90, -60, steps=3)
        self.channel.mouse_move.assert_called_once_with(990, 520)
        self.channel.mouse_up.assert_called_once_with(990, 520)

    def test_drag_up_denial_is_not_reported_as_success(self):
        self.channel.mouse_up.return_value = False
        with self.assertRaisesRegex(NavigationError, '释放未确认'):
            _TaskMethods._patrol_map_drag(self.task, 90, -60, steps=3)
        self.channel.mouse_up.assert_called_once_with(1050, 480)
        self.task.sleep.assert_not_called()

    def test_task_cleanup_keeps_residual_binding_raises_then_retries(self):
        self.task._flight = SimpleNamespace(close=Mock(return_value=True))
        self.task._patrol_close_wasd_b = Mock()
        self.residual = {'space': 1}
        self.channel.release_all.return_value = False
        with self.assertRaisesRegex(NavigationError, '输入或截图资源释放未确认'):
            _TaskMethods._cleanup(self.task)
        self.task._flight.close.assert_called_once_with()
        self.task._patrol_close_wasd_b.assert_called_once_with()
        self.capture.close.assert_called_once_with()
        self.assert_bound()
        self.assertEqual(self.task._first_report['background_input']['residual_keys'], {'space': 1})
        self.channel.release_all.return_value = True
        self.residual.clear()
        _TaskMethods._cleanup(self.task)
        self.assert_restored()
        self.assertIs(self.task._first_report['background_input']['cleanup_confirmed'], True)

    def test_task_cleanup_attempts_background_even_when_flight_or_perception_close_raises(self):
        for stage in ('flight', 'perception'):
            with self.subTest(stage=stage):
                if self.task._background_interaction is None:
                    self.install()
                self.channel.release_all.reset_mock()
                self.capture.close.reset_mock()
                self.task._flight = SimpleNamespace(close=Mock(return_value=True))
                self.task._patrol_close_wasd_b = Mock()
                failing = self.task._flight.close if stage == 'flight' else self.task._patrol_close_wasd_b
                failing.side_effect = RuntimeError('mock close failure')
                with self.assertRaisesRegex(RuntimeError, 'mock close failure'):
                    _TaskMethods._cleanup(self.task)
                self.channel.release_all.assert_called_once_with()
                self.capture.close.assert_called_once_with()
                self.task._patrol_close_wasd_b.assert_called_once_with()
                self.assert_restored()


if __name__ == '__main__':
    unittest.main()
