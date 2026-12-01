"""发现识别任务生命周期：隔离执行生产方法，模型/输入/截图均为替身。"""
from __future__ import annotations

import ast
import builtins
from copy import deepcopy
from functools import wraps
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.autopilot import SCHEME_CONFIG_KEY, SCHEME_DEFAULT, SCHEME_LEGACY
from src.map.wasd_navigation import NavigationError
from src.perception.selection import (
    EGG_TRIAL, EXISTING, SHADOW, MODE_KEY, MODEL_KEY, LABELS, POLICY,
)

ROOT = Path(__file__).resolve().parents[1]


def _identity_hud_decorator(method):
    """生命周期替身只执行方法体，HUD避让由独立合同覆盖。"""
    return method


def load_task_methods():
    """只抽取当前原方法 AST；不加载任务初始化中的 UI/真实输入依赖。"""
    path = ROOT/'src/tasks/onetime/special_kibo_scan_task.py'
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    task = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                and node.name == 'SpecialKiboScanTask')
    names = {'validate_perception_selection', '_prepare_perception_trial', '_perception_reset',
             '_close_perception_trial', '_finish_perception_trial_resources',
             '_special_capture', '_special_flush', '_cleanup',
             '_patrol_teleport', '_first_transition', '_transition_map',
             '_patrol_click_world_map_button', '_patrol_open_target_adventure_map'}
    methods = [node for node in task.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != names:
        raise AssertionError('试验任务入口已改变，必须同步合同加载器')
    node = ast.ClassDef(name='TaskMethods', bases=[], keywords=[], body=methods, decorator_list=[])
    namespace = dict(NavigationError=NavigationError, PERCEPTION_MODE_KEY=MODE_KEY,
                     PERCEPTION_MODEL_KEY=MODEL_KEY, PERCEPTION_EXISTING=EXISTING,
                     PERCEPTION_LABELS=LABELS, SCHEME_CONFIG_KEY=SCHEME_CONFIG_KEY,
                     SCHEME_DEFAULT=SCHEME_DEFAULT, sys=sys,
                     _without_patrol_hud=_identity_hud_decorator)
    code = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(code, str(path), 'exec'), namespace)
    return namespace['TaskMethods']


TaskMethods = load_task_methods()


def selection_snapshot(mode=EGG_TRIAL):
    return dict(mode=mode, model_ref='' if mode == EXISTING else 'fake-egg',
                fingerprint='frozen-'+mode, model_path='fake-local-manifest.json',
                model_identity=None if mode == EXISTING else {'manifest_sha256': 'a'*64}, policy=dict(POLICY))


class FakeProcessor:
    def __init__(self):
        self.ready = True
        self.on_initialize = None
        self.closed = 0
        self.close_error = None
        self.status = {'reason': 'fake-initialization-failure', 'manifest_sha256': 'a'*64}

    def initialize(self):
        if self.on_initialize:
            self.on_initialize()
        return self.ready

    def close(self):
        self.closed += 1
        if self.close_error:
            raise self.close_error
        return True


class FakeProvider:
    def __init__(self, processor):
        self.processor = processor
        self.stopped = True
        self.close_calls = []

    def close(self, timeout=.5):
        self.close_calls.append(timeout)
        if self.stopped:
            self.processor.close()
        return self.stopped


class FakeSession:
    def __init__(self, snapshot, provider, *, run_id):
        self.snapshot, self.provider, self.run_id = deepcopy(snapshot), provider, run_id
        self.mode, self.epoch = snapshot['mode'], 1
        self.closed = False
        self.capture = Mock()
        self.flush = Mock()
        self.reset = Mock(side_effect=self._reset)

    def _reset(self, route_id, **kwargs):
        self.epoch += 1

    def diagnostics(self, *, full=True):
        return dict(status='closed' if self.closed else 'active', mode=self.mode,
                    reason=None, provider={'worker_stopped': self.provider.stopped})

    def close(self, timeout=.5):
        self.closed = True
        return self.provider.close(timeout=timeout)


class HudDecoratorFixtureContracts(unittest.TestCase):
    def test_fixture_uses_identity_decorator_without_removing_production_annotation(self):
        method = Mock()
        self.assertIs(_identity_hud_decorator(method), method)
        tree = ast.parse((ROOT/'src/tasks/onetime/special_kibo_scan_task.py').read_text(encoding='utf-8'))
        task = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                    and node.name == 'SpecialKiboScanTask')
        teleport = next(node for node in task.body if isinstance(node, ast.FunctionDef)
                        and node.name == '_patrol_teleport')
        self.assertIn('_without_patrol_hud', [node.id for node in teleport.decorator_list
                                            if isinstance(node, ast.Name)])
        self.assertIs(TaskMethods._patrol_teleport.__globals__['_without_patrol_hud'],
                      _identity_hud_decorator)

    def test_production_decorator_suspends_enabled_hud_with_mock_host(self):
        from src.autopilot import HUD_CONFIG_KEY
        path = ROOT/'src/tasks/onetime/special_kibo_scan_task.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        decorator = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                         and node.name == '_without_patrol_hud')
        namespace = {'wraps': wraps, 'HUD_CONFIG_KEY': HUD_CONFIG_KEY}
        code = ast.fix_missing_locations(ast.Module(body=[decorator], type_ignores=[]))
        exec(compile(code, str(path), 'exec'), namespace)
        events = []
        context = Mock()
        context.__enter__ = Mock(side_effect=lambda: events.append('hide'))
        context.__exit__ = Mock(side_effect=lambda *args: events.append('restore'))
        host = ModuleType('skibo.patrol_hud')
        host.suspend_for_input = Mock(return_value=context)
        body = Mock(side_effect=lambda task, *args, **kwargs: events.append('body') or 'result')
        decorated = namespace['_without_patrol_hud'](body)
        task = SimpleNamespace(config={HUD_CONFIG_KEY: True}, get_game_hwnd=Mock(return_value=123))
        with patch.dict(sys.modules, {'skibo.patrol_hud': host}):
            self.assertEqual(decorated(task, 7, reason='test'), 'result')
            self.assertEqual(events, ['hide', 'body', 'restore'])
            host.suspend_for_input.assert_called_once_with(123)
            body.assert_called_once_with(task, 7, reason='test')
            host.suspend_for_input.reset_mock()
            task.get_game_hwnd.reset_mock()
            task.config[HUD_CONFIG_KEY] = False
            events.clear()
            self.assertEqual(decorated(task), 'result')
            self.assertEqual(events, ['body'])
            host.suspend_for_input.assert_not_called()
            task.get_game_hwnd.assert_not_called()


class PerceptionTaskLifecycleTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.task = TaskMethods()
        self.task.storage_root = self.root
        self.task.config = {MODE_KEY: EGG_TRIAL, MODEL_KEY: 'fake-egg', SCHEME_CONFIG_KEY: SCHEME_DEFAULT}
        self.task.metadata_only = False
        self.task.enabled = True
        self.task.exit_event = threading.Event()
        self.task.executor = SimpleNamespace(paused=False, exit_event=threading.Event())
        self.task._perception_expected = selection_snapshot()
        self.task._perception_trial = None
        self.task._first_out = self.root/'run-test'
        self.task._first_report = {}
        self.task.info_set = Mock()
        self.task.log_info = Mock()
        self.task._flight = SimpleNamespace(_held_keys=set(), close=Mock(return_value=True), release_all=Mock())
        self.task._patrol_close_wasd_b = Mock(return_value=True)
        self.task._patrol_active_route_id = 'route-a'
        self.task._discoveries = SimpleNamespace(capture=Mock(), flush=Mock(),
            shared_icon_tracking_enabled=False, site_binding_enabled=False,
            reset_shared_icon_tracking=Mock(), register_icon_source=Mock(), shared_icon_epoch=0)
        self.task._special_pose, self.task._special_pose_error = (900., 901.), 30.
        self.task.metadata_for_frame = Mock(return_value=SimpleNamespace(timestamp=100., sequence=7))
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        self.processors, self.providers, self.sessions = [], [], []
        self.processor_hook = None
        self.processor_module = ModuleType('src.perception.egg_trial')
        self.processor_factory = Mock(side_effect=self.make_processor)
        self.provider_factory = Mock(side_effect=self.make_provider)
        self.processor_module.EggTrialProcessor = self.processor_factory
        self.processor_module.EggTrialProvider = self.provider_factory
        self.session_module = ModuleType('src.perception.trial_session')
        self.session_factory = Mock(side_effect=self.make_session)
        self.session_module.EggTrialSession = self.session_factory
        self.models_module = ModuleType('src.inference.local_models')
        self.resolver = Mock(side_effect=lambda root, config: selection_snapshot(config.get(MODE_KEY, EXISTING)))
        self.models_module.resolve_selection = self.resolver
        self.background_module = ModuleType('src.interaction.background_runtime')
        self.background_close = Mock(return_value=True)
        self.background_module.close_background = self.background_close
        replacements = {'src.perception.egg_trial': self.processor_module,
                        'src.perception.trial_session': self.session_module,
                        'src.inference.local_models': self.models_module,
                        'src.interaction.background_runtime': self.background_module}
        item = patch.dict(sys.modules, replacements)
        item.start()
        self.addCleanup(item.stop)

    def make_processor(self, path, *, policy):
        processor = FakeProcessor()
        if self.processor_hook:
            self.processor_hook(processor)
        self.processors.append(processor)
        return processor

    def make_provider(self, processor, *, run_id):
        provider = FakeProvider(processor)
        self.providers.append(provider)
        return provider

    def make_session(self, snapshot, provider, *, run_id):
        session = FakeSession(snapshot, provider, run_id=run_id)
        self.sessions.append(session)
        return session

    def prepare(self):
        self.task._prepare_perception_trial()
        return self.task._perception_trial

    def test_existing_prepare_and_capture_never_import_model_session_or_provider(self):
        self.task.config[MODE_KEY] = EXISTING
        self.task._perception_expected = selection_snapshot(EXISTING)
        original = builtins.__import__
        blocked = {'src.perception.egg_trial', 'src.perception.trial_session', 'openvino'}
        def guarded(name, *args, **kwargs):
            if name in blocked:
                raise AssertionError('existing 路径不应加载试验 '+name)
            return original(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=guarded):
            self.task._prepare_perception_trial()
            self.task._special_capture(self.frame, force=True, pose=None, pose_verified=True, frame_stamp=100.)
        self.processor_factory.assert_not_called()
        self.provider_factory.assert_not_called()
        self.session_factory.assert_not_called()
        self.task.metadata_for_frame.assert_not_called()
        kwargs = self.task._discoveries.capture.call_args.kwargs
        self.assertEqual(kwargs, dict(force=True, pose=(900., 901.), pose_error=30.,
                                      pose_verified=False, frame_stamp=100.))
        self.assertIsNone(self.task._perception_trial)

    def test_validation_rejects_changed_fingerprint_or_wrong_scheme_without_runtime_construction(self):
        with self.assertRaises(NavigationError):
            self.task.validate_perception_selection(expected='changed')
        self.task.config[SCHEME_CONFIG_KEY] = SCHEME_LEGACY
        with self.assertRaises(NavigationError):
            self.task.validate_perception_selection()
        self.task.config[MODE_KEY] = EXISTING
        self.assertEqual(self.task.validate_perception_selection()['mode'], EXISTING)
        self.processor_factory.assert_not_called()
        self.provider_factory.assert_not_called()

    def test_prepare_cancellation_at_each_lifecycle_gate_closes_processor_without_worker(self):
        transitions = (
            (lambda: setattr(self.task, 'enabled', False), lambda: setattr(self.task, 'enabled', True)),
            (lambda: setattr(self.task.executor, 'paused', True), lambda: setattr(self.task.executor, 'paused', False)),
            (self.task.exit_event.set, self.task.exit_event.clear),
            (self.task.executor.exit_event.set, self.task.executor.exit_event.clear),
        )
        for cancel, restore in transitions:
            with self.subTest(cancel=cancel):
                self.processor_hook = lambda processor: setattr(processor, 'on_initialize', cancel)
                try:
                    with self.assertRaises(NavigationError):
                        self.task._prepare_perception_trial()
                finally:
                    restore()
                self.assertEqual(self.processors[-1].closed, 1)
                self.assertFalse(self.task._perception_preparing)
                self.assertIsNone(self.task._perception_trial)
                self.provider_factory.assert_not_called()
                self.session_factory.assert_not_called()

    def test_cancel_during_second_full_validation_prevents_provider_construction(self):
        transitions = (
            (lambda: setattr(self.task, 'enabled', False), lambda: setattr(self.task, 'enabled', True)),
            (lambda: setattr(self.task, 'paused', True), lambda: setattr(self.task, 'paused', False)),
            (lambda: setattr(self.task.executor, 'paused', True), lambda: setattr(self.task.executor, 'paused', False)),
            (self.task.exit_event.set, self.task.exit_event.clear),
            (self.task.executor.exit_event.set, self.task.executor.exit_event.clear),
        )
        for cancel, restore in transitions:
            calls = []
            def resolve(root, config):
                calls.append(True)
                if len(calls) == 2:
                    cancel()
                return selection_snapshot()
            self.resolver.side_effect = resolve
            try:
                with self.subTest(cancel=cancel), self.assertRaisesRegex(NavigationError, '取消'):
                    self.prepare()
            finally:
                restore()
            self.assertEqual(self.processors[-1].closed, 1)
            self.assertIsNone(self.task._perception_trial)
            self.assertFalse(self.task._perception_preparing)
        self.provider_factory.assert_not_called()
        self.session_factory.assert_not_called()

    def test_cancel_in_final_diagnostics_or_info_closes_session_before_mount(self):
        for stage in ('diagnostics', 'info'):
            with self.subTest(stage=stage):
                self.task.exit_event.clear()
                self.task.info_set.side_effect = None
                def construct(snapshot, provider, *, run_id):
                    session = self.make_session(snapshot, provider, run_id=run_id)
                    if stage == 'diagnostics':
                        original = session.diagnostics
                        def diagnostics(**kwargs):
                            self.task.exit_event.set()
                            return original(**kwargs)
                        session.diagnostics = diagnostics
                    return session
                self.session_factory.side_effect = construct
                if stage == 'info':
                    def info(key, value):
                        if 'CPU开发候选' in value:
                            self.task.exit_event.set()
                    self.task.info_set.side_effect = info
                with self.assertRaisesRegex(NavigationError, '取消'):
                    self.prepare()
                self.assertIsNone(self.task._perception_trial)
                self.assertTrue(self.sessions[-1].closed)
                self.assertEqual(self.processors[-1].closed, 1)
                self.assertEqual(self.providers[-1].close_calls, [.5])
                self.assertFalse(self.task._perception_preparing)
                self.assertNotIn('perception_trial', self.task._first_report)

    def test_late_cancel_busy_session_retained_as_residue_and_blocks_reprepare(self):
        def construct(snapshot, provider, *, run_id):
            session = self.make_session(snapshot, provider, run_id=run_id)
            provider.stopped = False
            self.task.exit_event.set()
            return session
        self.session_factory.side_effect = construct
        with self.assertRaisesRegex(NavigationError, '取消'):
            self.prepare()
        residue = self.task._perception_initialization_residue
        self.assertIs(residue, self.sessions[0])
        self.assertIsNone(self.task._perception_trial)
        self.assertEqual(self.processors[0].closed, 0)
        self.task.exit_event.clear()
        with self.assertRaisesRegex(NavigationError, '尚未退出'):
            self.prepare()
        self.assertEqual(len(self.processors), 1)
        self.providers[0].stopped = True
        self.assertTrue(self.task._close_perception_trial())
        self.assertIsNone(self.task._perception_initialization_residue)
        self.assertEqual(self.processors[0].closed, 1)

    def test_trial_epoch_reset_precedes_tp_and_each_map_transition(self):
        session = self.prepare()
        class BeforeNavigation(Exception):
            pass
        def reset(route_id, **kwargs):
            self.assertEqual(route_id, 'route-a')
            session.epoch += 1
            raise BeforeNavigation()
        session.reset.side_effect = reset
        entries = (
            (lambda: self.task._patrol_teleport({}, None, None), 'teleport'),
            (lambda: self.task._first_transition('bigmap'), 'map_transition'),
            (lambda: self.task._transition_map('world', 'bigmap', 'esc', 1), 'map_transition'),
            (self.task._patrol_click_world_map_button, 'map_switch'),
            (self.task._patrol_open_target_adventure_map, 'map_switch'),
        )
        # 入口后的导航依赖均未提供；若先执行导航而非 epoch reset，此用例直接失败。
        for entry, reason in entries:
            previous = session.epoch
            with self.subTest(reason=reason), self.assertRaises(BeforeNavigation):
                entry()
            self.assertEqual(session.epoch, previous + 1)
            session.reset.assert_called_with('route-a', reason=reason)
        self.task._flight.release_all.assert_not_called()

    def test_loaded_model_must_match_frozen_identity_even_if_files_restore(self):
        self.processor_hook = lambda processor: processor.status.update(manifest_sha256='b'*64)
        with self.assertRaisesRegex(NavigationError, '已加载模型.*不一致'):
            self.prepare()
        self.assertEqual(self.processors[0].closed, 1)
        self.assertIsNone(self.task._perception_trial)
        self.provider_factory.assert_not_called()
        self.assertFalse(self.task._perception_preparing)

    def test_prepare_revalidates_then_resume_after_cancel_allocates_only_one_live_provider(self):
        self.processor_hook = lambda processor: setattr(processor, 'on_initialize',
            lambda: setattr(self.task.executor, 'paused', True))
        with self.assertRaises(NavigationError):
            self.prepare()
        self.task.executor.paused = False
        self.processor_hook = None
        session = self.prepare()
        self.assertIs(session, self.sessions[0])
        self.assertEqual([processor.closed for processor in self.processors], [1, 0])
        self.assertEqual(len(self.providers), 1)
        self.assertGreaterEqual(self.resolver.call_count, 3)
        self.task._perception_reset('resume')
        session.reset.assert_called_once_with('route-a', reason='resume')
        with self.assertRaises(NavigationError):
            self.prepare()
        self.assertEqual(len(self.processors), 2)
        self.assertTrue(self.task._close_perception_trial())
        self.assertEqual([processor.closed for processor in self.processors], [1, 1])
        self.assertIsNone(self.task._perception_trial)

    def test_prepare_initialization_degrades_but_identity_change_remains_fail_closed(self):
        self.processor_hook = lambda processor: setattr(processor, 'ready', False)
        session = self.prepare()
        self.assertIsNotNone(session)
        self.assertTrue(any('CNN 未加载' in str(call) for call in self.task.info_set.call_args_list))
        self.assertTrue(self.task._close_perception_trial())
        self.provider_factory.reset_mock()
        self.processor_hook = None
        self.resolver.side_effect = [selection_snapshot(), {**selection_snapshot(), 'fingerprint': 'changed-during-load'}]
        with self.assertRaises(NavigationError):
            self.prepare()
        self.assertEqual(self.processors[-1].closed, 1)
        self.provider_factory.assert_not_called()
        self.assertIsNone(self.task._perception_trial)
        self.assertFalse(self.task._perception_preparing)

    def test_degraded_initialization_keeps_close_failure_visible(self):
        def fail(processor):
            processor.ready = False
            processor.close_error = RuntimeError('secondary-close-failure')
        self.processor_hook = fail
        self.assertIsNotNone(self.prepare())
        self.assertFalse(self.task._close_perception_trial())
        self.assertEqual(self.processors[0].closed, 1)
        self.assertIsNotNone(self.task._perception_trial)
        self.assertIn('secondary-close-failure', str(self.task._first_report))
        self.assertFalse(self.task._perception_preparing)

    def test_trial_missing_pose_never_uses_current_estimate_and_preserves_source_registration(self):
        session = self.prepare()
        self.task._special_capture(self.frame, pose=None, pose_error=None, pose_verified=False)
        kwargs = session.capture.call_args.kwargs
        self.assertIsNone(kwargs['pose'])
        self.assertIsNone(kwargs['pose_error'])
        self.assertFalse(kwargs['pose_verified'])
        self.assertEqual(kwargs['frame_id'], 'run-test:7')
        self.assertEqual(kwargs['frame_stamp'], 100.)
        self.assertEqual(kwargs['route_id'], 'route-a')
        self.task._discoveries.capture.assert_not_called()
        session.capture.reset_mock()
        self.task._special_capture(self.frame, pose=(10., 20.), pose_error=1.,
                                   pose_verified=True, frame_stamp=100.)
        kwargs = session.capture.call_args.kwargs
        self.assertEqual(kwargs['pose'], (10., 20.))
        self.assertEqual(kwargs['pose_error'], 1.)
        self.assertTrue(kwargs['pose_verified'])

    def test_copy_source_context_uses_original_id_and_rejects_old_route_epoch_run_or_stamp(self):
        session = self.prepare()
        source = dict(frame_id='copied-source-id', captured_at=100., run_id='run-test',
                      route_id='route-a', epoch=session.epoch)
        self.task._special_capture(self.frame, frame_stamp=100., source_context=source)
        self.assertEqual(session.capture.call_args.kwargs['frame_id'], 'copied-source-id')
        self.task.metadata_for_frame.assert_not_called()
        for field, value in (('captured_at', 99.), ('run_id', 'old-run'),
                             ('route_id', 'old-route'), ('epoch', 0)):
            with self.subTest(field=field):
                session.capture.reset_mock()
                self.task._special_capture(self.frame, frame_stamp=100., source_context={**source, field: value})
                session.capture.assert_not_called()
        session.capture.reset_mock()
        self.task._special_capture(self.frame, frame_stamp=99.)
        self.assertIsNone(session.capture.call_args.kwargs['frame_id'])

    def test_close_busy_keeps_session_and_held_keys_block_flush_until_retry(self):
        session = self.prepare()
        self.providers[0].stopped = False
        self.task._flight._held_keys = {'w'}
        self.assertFalse(self.task._close_perception_trial())
        self.assertIs(self.task._perception_trial, session)
        self.assertFalse(self.task._first_report['perception_trial']['closed_cleanly'])
        self.assertEqual(self.processors[0].closed, 0)
        session.flush.assert_not_called()
        self.task._flight._held_keys.clear()
        self.providers[0].stopped = True
        self.assertTrue(self.task._close_perception_trial())
        self.assertIsNone(self.task._perception_trial)
        self.assertTrue(self.task._first_report['perception_trial']['closed_cleanly'])
        session.flush.assert_called_once_with(self.task._first_out)
        self.assertEqual(self.processors[0].closed, 1)

    def test_cleanup_attempts_every_resource_preserves_primary_failure_and_retains_busy_session(self):
        session = self.prepare()
        primary = RuntimeError('primary-flight-release-failure')
        self.task._flight.close.side_effect = primary
        self.providers[0].stopped = False
        with self.assertRaises(RuntimeError) as raised:
            self.task._cleanup()
        self.assertIs(raised.exception, primary)
        self.task._patrol_close_wasd_b.assert_called_once()
        self.assertEqual(self.providers[0].close_calls, [.5])
        self.background_close.assert_called_once_with(self.task)
        self.assertIs(self.task._perception_trial, session)
        self.assertEqual(self.processors[0].closed, 0)
        self.task._flight.close.side_effect = None
        self.providers[0].stopped = True
        self.task._cleanup()
        self.assertIsNone(self.task._perception_trial)
        self.assertEqual(self.processors[0].closed, 1)

    def test_busy_close_never_reenters_diagnostics_or_later_flush_without_held_keys(self):
        session = self.prepare()
        self.providers[0].stopped = False
        session.diagnostics = Mock(side_effect=AssertionError('忙碌协调锁不可再等待'))
        self.assertFalse(self.task._close_perception_trial())
        self.task._special_flush()
        session.diagnostics.assert_not_called()
        session.flush.assert_not_called()
        self.task._discoveries.flush.assert_called_once_with()
        self.assertIs(self.task._perception_trial, session)

    def test_residue_failure_still_closes_session_and_keeps_first_error(self):
        session = self.prepare()
        residue = SimpleNamespace(close=Mock(side_effect=RuntimeError('first-residue-error')))
        self.task._perception_initialization_residue = residue
        session.close = Mock(side_effect=RuntimeError('second-session-error'))
        session.diagnostics = Mock(side_effect=AssertionError('关闭失败不应读诊断'))
        self.assertFalse(self.task._close_perception_trial())
        residue.close.assert_called_once_with()
        session.close.assert_called_once_with(timeout=.5)
        self.assertIs(self.task._perception_trial, session)
        self.assertIs(self.task._perception_initialization_residue, residue)
        self.assertEqual(self.task._first_report['perception_cleanup_error'], 'first-residue-error')
        session.diagnostics.assert_not_called()
        session.flush.assert_not_called()

    def test_closed_session_diagnostic_failure_still_detaches_and_attempts_flush(self):
        session = self.prepare()
        session.diagnostics = Mock(side_effect=RuntimeError('diagnostics-failed'))
        self.assertFalse(self.task._close_perception_trial())
        self.assertIsNone(self.task._perception_trial)
        self.assertEqual(self.processors[0].closed, 1)
        session.flush.assert_called_once_with(self.task._first_out)
        self.assertTrue(self.task._first_report['perception_trial']['closed_cleanly'])
        self.assertEqual(self.task._first_report['perception_cleanup_error'], 'diagnostics-failed')

    def test_trial_final_cleanup_attempts_all_safe_resources_and_preserves_first_error(self):
        self.prepare()
        order = []
        primary = RuntimeError('first-wasd-close-error')
        def flight_close():
            order.append('release')
            return True
        def wasd_close():
            order.append('wasd')
            raise primary
        def trial_close():
            order.append('trial')
            raise RuntimeError('secondary-trial-error')
        def heading_close(**kwargs):
            order.append('heading')
            raise RuntimeError('secondary-heading-error')
        self.task._flight.close.side_effect = flight_close
        self.task._patrol_close_wasd_b.side_effect = wasd_close
        self.task._close_perception_trial = Mock(side_effect=trial_close)
        self.task._patrol_flush_heading_reader = Mock(side_effect=heading_close)
        self.background_close.side_effect = lambda task: order.append('background') or True
        self.task._first_report['cleanup_error'] = 'earlier-run-error'
        self.assertIs(self.task._finish_perception_trial_resources(), primary)
        self.assertEqual(order, ['release', 'wasd', 'trial', 'heading', 'background'])
        self.assertEqual(self.task._first_report['cleanup_error'], 'earlier-run-error')

    def test_trial_final_cleanup_never_restores_background_after_unconfirmed_release(self):
        self.prepare()
        for failure in (False, RuntimeError('release-raised')):
            with self.subTest(failure=failure):
                self.task._flight.close.side_effect = failure if isinstance(failure, Exception) else None
                self.task._flight.close.return_value = False
                self.task._patrol_close_wasd_b = Mock(side_effect=RuntimeError('later-wasd-error'))
                self.task._close_perception_trial = Mock(return_value=False)
                self.task._patrol_flush_heading_reader = Mock()
                error = self.task._finish_perception_trial_resources()
                self.assertIn('release-raised' if isinstance(failure, Exception) else '输入释放未确认', str(error))
                self.task._patrol_close_wasd_b.assert_called_once_with()
                self.task._close_perception_trial.assert_called_once_with()
                self.task._patrol_flush_heading_reader.assert_called_once_with(close=True)
                self.background_close.assert_not_called()

    def test_cleanup_false_release_is_first_error_and_keeps_background_binding(self):
        self.prepare()
        self.task._flight.close.return_value = False
        self.task._patrol_close_wasd_b.side_effect = RuntimeError('later-wasd-error')
        self.task._close_perception_trial = Mock(return_value=False)
        with self.assertRaisesRegex(NavigationError, '输入或截图资源释放未确认'):
            self.task._cleanup()
        self.task._close_perception_trial.assert_called_once_with()
        self.background_close.assert_not_called()

    def test_capture_uses_bounded_diagnostics_without_full_event_copy(self):
        session = self.prepare()
        session.diagnostics = Mock(return_value={'status': 'active'})
        self.task._special_capture(self.frame, frame_stamp=100.)
        session.diagnostics.assert_called_once_with(full=False)

    def test_special_flush_is_no_io_while_held_and_records_trial_flush_error_after_release(self):
        session = self.prepare()
        session.flush.side_effect = OSError('fake-summary-write-failure')
        self.task._flight._held_keys = {'w'}
        self.task._special_flush()
        self.task._discoveries.flush.assert_not_called()
        session.flush.assert_not_called()
        self.task._flight._held_keys.clear()
        self.task._special_flush()
        self.task._discoveries.flush.assert_called_once()
        self.assertIn('fake-summary-write-failure', self.task._first_report['perception_trial_write_error'])


if __name__ == '__main__':
    unittest.main()
