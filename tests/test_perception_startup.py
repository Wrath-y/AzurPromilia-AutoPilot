"""Engine/API 启动感知契约：仅内存任务/runner 替身，不初始化模型或游戏通道。"""
from __future__ import annotations

import builtins
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, call, patch

from skibo.engine import EngineRuntime
from skibo.server.api import Api
from src.perception.selection import EGG_TRIAL, EXISTING, MODE_KEY, MODEL_KEY, POLICY


FINGERPRINT = 'a' * 64


def selection_snapshot(root, mode=EGG_TRIAL):
    reference = 'fake-egg-v1' if mode != EXISTING else ''
    return {
        'mode': mode, 'model_ref': reference, 'fingerprint': FINGERPRINT if reference else 'e' * 64,
        'model_path': str(root / 'models' / 'perception' / reference / 'manifest.json') if reference else None,
        'model_identity': {'model_id': 'fake-egg', 'classes': ['egg', 'other_icon', 'background']} if reference else None,
        'policy': deepcopy(POLICY),
    }


class FakeTask:
    def __init__(self, snapshot):
        self.enabled = self.paused = self.metadata_only = self._perception_preparing = False
        self.exit_event = threading.Event()
        self.info = {}
        self.selected = snapshot
        self.config = {'地图': '测试地图', MODE_KEY: snapshot['mode'], MODEL_KEY: snapshot['model_ref']}
        self.default_config = dict(self.config)
        self.validate_detection_assets = Mock()
        self.validate_patrol_resolution = Mock()
        self._patrol_validate_scheme = Mock()
        self.validate_perception_selection = Mock(side_effect=self._validate_perception)
        self._prepare_perception = Mock(side_effect=AssertionError('Engine 不能准备或预热模型'))
        self.run = Mock(side_effect=AssertionError('此测试不能运行任务'))

    def _validate_perception(self, expected=None):
        if expected is not None and (not isinstance(expected, str) or expected != self.selected['fingerprint']):
            raise ValueError('发现识别选择已变化')
        return self.selected


class FakeRunner:
    def __init__(self, task):
        self.task = task
        self._lock = threading.RLock()
        self.current_task = None
        self.stopping = False
        self.exit_event = threading.Event()
        self.started_snapshot = None
        self.start = Mock(side_effect=self._start)
        self.resume = Mock(side_effect=self._resume)
        self.stop = Mock(side_effect=self._stop)

    def _start(self):
        with self._lock:
            self.started_snapshot = deepcopy(getattr(self.task, '_perception_expected', None))
            self.task.enabled = True
            self.current_task = self.task
        return True

    def _resume(self):
        with self._lock:
            self.task.paused = False
        return True

    def _stop(self):
        with self._lock:
            self.task.enabled = self.task.paused = False
            self.task.exit_event.set()
            self.current_task = None
        return True


def api_fixture(runtime):
    # 不构造 API 元数据任务，不执行目录/地图读取或任何预热。
    api = object.__new__(Api)
    api.runtime = runtime
    api.root = runtime.root
    api.readonly = False
    api._lock = threading.RLock()
    api._override = {}
    api._task = Mock(side_effect=lambda: runtime.task)
    api._current_config = Mock(side_effect=lambda task, default: {**default, **task.config})
    api._resolve_task_map = Mock(return_value=('test', None))
    api._exploration_preference = Mock(return_value={'choice': 'low'})
    api.gates = Mock(return_value={'rows': [{'ok': True, 'text': '替身通过'}]})
    return api


class StartupFixture(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.runtime = EngineRuntime(self.root)
        self.task = FakeTask(selection_snapshot(self.root))
        # 起飞方式在替身里视为已确认：感知链路启动测试不经过首次起飞弹窗，弹窗流由前端验收覆盖。
        self.task.config['_起飞方式已确认'] = True
        self.runner = FakeRunner(self.task)
        self.runtime.task, self.runtime.runner = self.task, self.runner
        self.actions = []
        self.runtime._run_action = Mock(side_effect=self.enqueue)

    def enqueue(self, name, callback):
        self.actions.append((name, callback))
        return True

    def drain(self):
        while self.actions:
            _, callback = self.actions.pop(0)
            callback()

    def assert_clean_start(self):
        self.assertFalse(self.runtime._pending_starts)
        self.assertFalse(self.runtime.snapshot()['preparing'])
        self.runner.start.assert_not_called()
        self.runner.resume.assert_not_called()
        self.task._prepare_perception.assert_not_called()
        self.task.run.assert_not_called()


class PerceptionStartupTests(StartupFixture):
    def test_pending_registered_before_validation_and_all_model_checks_outside_locks(self):
        observations = []

        def validate(expected=None):
            observations.append(expected)
            self.assertTrue(self.runtime.snapshot()['preparing'])
            self.assertFalse(self.runner._lock._is_owned())
            self.assertFalse(self.runtime._lock._is_owned())
            self.assertFalse(self.task.enabled)
            return self.task._validate_perception(expected)

        self.task.validate_perception_selection.side_effect = validate
        supplied = deepcopy(self.task.selected)
        self.assertTrue(self.runtime.start(perception_snapshot=supplied))
        self.assertFalse(hasattr(self.task, '_perception_expected'))
        self.assertEqual(observations, [FINGERPRINT])
        self.assertTrue(self.runtime.snapshot()['preparing'])
        self.drain()
        self.assertEqual(observations, [FINGERPRINT, FINGERPRINT])
        self.assertEqual(self.runner.started_snapshot, supplied)
        self.assertEqual(self.task._perception_expected, supplied)
        self.assertIsNot(self.task._perception_expected, supplied)
        self.assertIsNot(self.task._perception_expected, self.task.selected)
        self.assertIsNot(self.task._perception_expected['policy'], self.task.selected['policy'])
        self.assertFalse(self.runtime.snapshot()['preparing'])
        self.assertTrue(self.runtime.snapshot()['running'])
        self.runner.start.assert_called_once_with()
        self.task._prepare_perception.assert_not_called()
        self.task.run.assert_not_called()

    def test_start_without_snapshot_freezes_validated_fingerprint_and_path(self):
        self.assertTrue(self.runtime.start())
        self.task.validate_perception_selection.assert_called_once_with(expected=None)
        self.drain()
        self.assertEqual(self.task.validate_perception_selection.call_args_list,
                         [call(expected=None), call(expected=FINGERPRINT)])
        self.assertEqual(self.runner.started_snapshot['model_path'], self.task.selected['model_path'])

    def test_mutating_caller_snapshot_cannot_change_frozen_selection(self):
        supplied = deepcopy(self.task.selected)
        self.runtime.start(perception_snapshot=supplied)
        supplied['fingerprint'] = 'b' * 64
        supplied['policy']['min_score'] = 0
        supplied['model_path'] = 'caller-changed.json'
        self.drain()
        self.assertEqual(self.runner.started_snapshot, self.task.selected)
        self.assertEqual(self.task.validate_perception_selection.call_args.kwargs, {'expected': FINGERPRINT})

    def test_stale_or_malformed_supplied_snapshot_rejected_and_pending_cleared(self):
        for supplied in ({'fingerprint': 'b' * 64}, {}, {'fingerprint': None},
                         {'fingerprint': 123}, {'fingerprint': ''}, 'not-a-dictionary'):
            with self.subTest(supplied=supplied), self.assertRaises(ValueError):
                self.runtime.start(perception_snapshot=supplied)
            self.assert_clean_start()
        self.assertEqual(self.actions, [])

    def test_invalid_validator_result_or_synchronous_error_never_queues(self):
        for result in (None, {}, {'fingerprint': None}):
            self.task.validate_perception_selection.side_effect = None
            self.task.validate_perception_selection.return_value = result
            with self.subTest(result=result), self.assertRaises(ValueError):
                self.runtime.start()
            self.assert_clean_start()
        self.task.validate_perception_selection.side_effect = ValueError('模型资源哈希不符')
        with self.assertRaisesRegex(ValueError, '哈希不符'):
            self.runtime.start()
        self.assert_clean_start()
        self.runtime._run_action.assert_not_called()

    def test_configuration_or_artifact_fingerprint_change_in_queue_blocks_start(self):
        self.runtime.start()
        self.task.selected['fingerprint'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, '变化'):
            self.drain()
        self.assert_clean_start()
        self.assertFalse(hasattr(self.task, '_perception_expected'))

    def test_engine_rejects_changed_return_even_if_validator_ignores_expected(self):
        self.runtime.start()
        self.task.validate_perception_selection.side_effect = lambda expected=None: {
            **self.task.selected, 'fingerprint': 'b' * 64,
        }
        with self.assertRaisesRegex(ValueError, '变化'):
            self.drain()
        self.assert_clean_start()

    def test_queued_hash_failure_never_falls_back_or_replaces_expected(self):
        previous = {'fingerprint': 'previous-run'}
        self.task._perception_expected = previous
        self.runtime.start()
        self.task.validate_perception_selection.side_effect = ValueError('资源被替换')
        with self.assertRaisesRegex(ValueError, '资源被替换'):
            self.drain()
        self.assert_clean_start()
        self.assertIs(self.task._perception_expected, previous)
        self.assertEqual(self.task.config[MODE_KEY], EGG_TRIAL)

    def test_preparing_rejects_duplicate_start_before_more_validation(self):
        self.runtime.start()
        with self.assertRaisesRegex(RuntimeError, '准备'):
            self.runtime.start()
        self.task.validate_perception_selection.assert_called_once_with(expected=None)
        self.assertEqual(len(self.actions), 1)
        self.drain()
        self.runner.start.assert_called_once_with()
        self.task.enabled = False
        self.task._perception_preparing = True
        with self.assertRaisesRegex(RuntimeError, '准备'):
            self.runtime.start()
        self.assertTrue(self.runtime.snapshot()['preparing'])
        self.task._perception_preparing = False

    def test_reentrant_start_during_validation_is_rejected(self):
        def validate(expected=None):
            with self.assertRaisesRegex(RuntimeError, '准备'):
                self.runtime.start()
            return self.task._validate_perception(expected)
        self.task.validate_perception_selection.side_effect = validate
        self.runtime.start()
        self.drain()
        self.runner.start.assert_called_once_with()
        self.assertFalse(self.runtime.snapshot()['preparing'])

    def test_stop_panic_and_guard_cancel_queued_start_before_revalidation(self):
        for cancel in ('stop', 'panic', 'guard'):
            with self.subTest(cancel=cancel):
                permitted = [True]
                self.task.validate_perception_selection.reset_mock()
                self.runtime.start(guard=lambda: permitted[0])
                if cancel == 'stop':
                    self.runtime.stop()
                elif cancel == 'panic':
                    self.assertTrue(self.runtime.panic_stop('测试急停'))
                else:
                    permitted[0] = False
                self.drain()
                self.assert_clean_start()
                self.task.validate_perception_selection.assert_called_once_with(expected=None)

    def test_stop_during_initial_validation_cancels_before_other_preflight(self):
        def validate(expected=None):
            self.runtime.stop()
            return self.task._validate_perception(expected)
        self.task.validate_perception_selection.side_effect = validate
        self.assertFalse(self.runtime.start())
        self.task.validate_detection_assets.assert_not_called()
        self.task.validate_patrol_resolution.assert_not_called()
        self.drain()
        self.assert_clean_start()

    def test_cancel_during_second_full_validation_prevents_runner_start(self):
        self.runtime.start()
        def validate(expected=None):
            self.assertFalse(self.runner._lock._is_owned())
            self.runtime.panic_stop('复验中急停')
            return self.task._validate_perception(expected)
        self.task.validate_perception_selection.side_effect = validate
        self.drain()
        self.assert_clean_start()
        self.assertFalse(hasattr(self.task, '_perception_expected'))

    def test_final_guard_recheck_after_full_validation_is_preserved(self):
        state = {'validated': False}
        original = self.task._validate_perception
        self.runtime.start(guard=lambda: not state['validated'])
        def validate(expected=None):
            snapshot = original(expected)
            state['validated'] = True
            return snapshot
        self.task.validate_perception_selection.side_effect = validate
        self.drain()
        self.assert_clean_start()

    def test_panic_at_final_runner_lock_cancels_after_full_validation(self):
        self.runtime.start()
        lock = self.runner._lock
        runtime = self.runtime

        class CancelOnEntry:
            fired = False

            def __enter__(self):
                if not self.fired:
                    self.fired = True
                    runtime.panic_stop('最终锁入口急停')
                return lock.__enter__()

            def __exit__(self, *args):
                return lock.__exit__(*args)

        self.runner._lock = CancelOnEntry()
        self.drain()
        self.assert_clean_start()
        self.assertEqual(self.task.validate_perception_selection.call_count, 2)
        self.assertFalse(hasattr(self.task, '_perception_expected'))

    def test_task_and_runner_replacement_invalidates_old_queue(self):
        for replacement in ('task', 'runner'):
            with self.subTest(replacement=replacement):
                self.runtime.task, self.runtime.runner = self.task, self.runner
                self.runtime.start()
                new_task = FakeTask(selection_snapshot(self.root))
                new_runner = FakeRunner(new_task)
                if replacement == 'task':
                    self.runtime.task = new_task
                else:
                    self.runtime.runner = new_runner
                self.drain()
                self.assert_clean_start()
                new_runner.start.assert_not_called()
                new_task.validate_perception_selection.assert_not_called()
        self.runtime.task, self.runtime.runner = self.task, self.runner

    def test_late_cancelled_callback_cannot_start_or_clear_new_request(self):
        self.runtime.start()
        _, old_start = self.actions.pop(0)
        self.runtime.stop()
        self.drain()
        old_start()
        self.assert_clean_start()
        self.runtime.start()
        self.assertTrue(self.runtime.snapshot()['preparing'])
        old_start()
        self.assertTrue(self.runtime.snapshot()['preparing'])
        self.drain()
        self.runner.start.assert_called_once_with()
        self.assertFalse(self.runtime.snapshot()['preparing'])

    def test_shutdown_invalidates_queued_callback(self):
        self.runtime.start()
        _, callback = self.actions.pop(0)
        self.runtime.shutdown()
        callback()
        self.assert_clean_start()

    def test_queue_rejection_and_runner_failure_release_pending(self):
        self.runtime._run_action.return_value = False
        self.runtime._run_action.side_effect = None
        self.assertFalse(self.runtime.start())
        self.assert_clean_start()
        self.runtime._run_action.side_effect = self.enqueue
        self.runtime.start()
        self.runner.start.side_effect = None
        self.runner.start.return_value = False
        with self.assertRaisesRegex(RuntimeError, '启动任务失败'):
            self.drain()
        self.assertFalse(self.runtime.snapshot()['preparing'])
        self.assertFalse(self.task.enabled)
        self.task._prepare_perception.assert_not_called()

    def test_paused_resume_keeps_existing_model_and_does_not_validate_or_prepare(self):
        previous = deepcopy(self.task.selected)
        self.task._perception_expected = previous
        self.task.enabled = self.task.paused = True
        self.runner.current_task = self.task
        self.task.validate_perception_selection.side_effect = AssertionError('恢复不能重建或复验模型')
        self.assertTrue(self.runtime.start(perception_snapshot={'fingerprint': 'stale-caller'}))
        self.drain()
        self.runner.resume.assert_called_once_with()
        self.runner.start.assert_not_called()
        self.task.validate_perception_selection.assert_not_called()
        self.task._prepare_perception.assert_not_called()
        self.assertIs(self.task._perception_expected, previous)
        self.task.validate_detection_assets.assert_called_once_with()
        self.assertEqual(self.task.validate_patrol_resolution.call_count, 2)
        self.assertFalse(self.runtime.snapshot()['preparing'])

    def test_resume_request_cannot_become_new_start_when_task_finishes(self):
        self.task.enabled = self.task.paused = True
        self.runtime.start()
        self.task.enabled = self.task.paused = False
        self.drain()
        self.assert_clean_start()
        self.task.validate_perception_selection.assert_not_called()

    def test_fake_without_perception_method_remains_compatible(self):
        del self.task.validate_perception_selection
        self.runtime.start(perception_snapshot={'unused-fake-caller-data': True})
        self.drain()
        self.runner.start.assert_called_once_with()
        self.assertFalse(hasattr(self.task, '_perception_expected'))
        self.task._prepare_perception.assert_not_called()

    def test_existing_and_missing_mode_never_import_model_or_runtime_modules(self):
        imported = builtins.__import__
        forbidden = ('src.inference', 'openvino', 'numpy', 'cv2', 'src.core', 'src.tasks', 'pynput')
        def guarded(name, *args, **kwargs):
            if any(name == prefix or name.startswith(prefix + '.') for prefix in forbidden):
                raise AssertionError('默认识别不得导入模型或游戏模块：' + name)
            return imported(name, *args, **kwargs)
        for missing in (False, True):
            self.task.selected = selection_snapshot(self.root, EXISTING)
            self.task.config[MODE_KEY] = EXISTING
            if missing:
                self.task.config.pop(MODE_KEY)
            self.task.enabled = False
            with patch('builtins.__import__', side_effect=guarded):
                self.runtime.start()
                self.drain()
            self.assertIsNone(self.task._perception_expected['model_path'])
            self.assertIsNone(self.task._perception_expected['model_identity'])
        self.assertEqual(list(self.root.iterdir()), [])
        self.task._prepare_perception.assert_not_called()

    def test_preparing_snapshot_preserves_existing_running_fields(self):
        idle = self.runtime.snapshot()
        self.assertIs(idle['preparing'], False)
        self.task._perception_preparing = True
        preparing = self.runtime.snapshot()
        self.assertIs(preparing['preparing'], True)
        for key in ('phase', 'running', 'paused', 'enabled', 'info', 'boot_error'):
            self.assertEqual(preparing[key], idle[key])
        self.task.enabled = True
        self.runner.current_task = self.task
        state = self.runtime.snapshot()
        self.assertTrue(state['preparing'])
        self.assertTrue(state['running'])
        self.assertTrue(state['enabled'])
        self.assertEqual(state['phase'], '运行中')
        self.runtime.task = None
        self.assertIs(self.runtime.snapshot()['preparing'], False)
        self.runtime.simulate = True
        self.assertIs(self.runtime.snapshot()['preparing'], False)


class PerceptionApiStartupTests(StartupFixture):
    # API 只用真实 command/guard/config 门控，任务与 runner 仍是上面的纯替身。
    def test_api_frozen_snapshot_handoff_and_full_validations_release_api_lock(self):
        api = api_fixture(self.runtime)
        supplied = deepcopy(self.task.selected)
        def resolve(root, config, *, verify):
            self.assertFalse(api._lock._is_owned())
            self.assertTrue(verify)
            return supplied
        def validate(expected=None):
            self.assertFalse(api._lock._is_owned())
            self.assertFalse(self.runner._lock._is_owned())
            self.assertTrue(self.runtime.snapshot()['preparing'])
            return self.task._validate_perception(expected)
        self.task.validate_perception_selection.side_effect = validate
        with patch('src.inference.local_models.resolve_selection', side_effect=resolve):
            result = api.command('start', expected_perception=FINGERPRINT)
        self.assertTrue(result['ok'], result)
        self.assertTrue(self.runtime.snapshot()['preparing'])
        self.assertIsNotNone(api._config_write_error())
        self.drain()
        self.assertEqual(self.runner.started_snapshot, supplied)
        self.assertEqual(self.task.validate_perception_selection.call_args_list,
                         [call(expected=FINGERPRINT), call(expected=FINGERPRINT)])
        self.task._prepare_perception.assert_not_called()

    def test_api_config_changes_after_queue_cancel_before_revalidation(self):
        api = api_fixture(self.runtime)
        with patch('src.inference.local_models.resolve_selection', return_value=deepcopy(self.task.selected)):
            self.assertTrue(api.command('start', expected_perception=FINGERPRINT)['ok'])
        self.task.config[MODEL_KEY] = 'different-model'
        self.drain()
        self.assert_clean_start()
        self.task.validate_perception_selection.assert_called_once_with(expected=FINGERPRINT)

    def test_api_rejects_duplicate_start_and_config_changes_during_engine_preparing(self):
        api = api_fixture(self.runtime)
        with patch('src.inference.local_models.resolve_selection', return_value=deepcopy(self.task.selected)):
            self.assertTrue(api.command('start')['ok'])
            self.assertFalse(api.command('start')['ok'])
        before = deepcopy(self.task.config)
        self.assertFalse(api.config_set(MODE_KEY, EXISTING)['ok'])
        self.assertFalse(api.config_reset(MODE_KEY)['ok'])
        self.assertEqual(self.task.config, before)
        self.assertEqual(len(self.actions), 1)
        self.drain()
        self.runner.start.assert_called_once_with()

    def test_api_existing_start_does_not_import_local_models(self):
        self.task.selected = selection_snapshot(self.root, EXISTING)
        self.task.config.update({MODE_KEY: EXISTING, MODEL_KEY: ''})
        api = api_fixture(self.runtime)
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.startswith(('src.inference', 'openvino')):
                raise AssertionError('默认启动不能导入模型模块')
            return original(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=guarded):
            result = api.command('start')
            self.assertTrue(result['ok'], result)
            self.drain()
        self.assertEqual(self.runner.started_snapshot['mode'], EXISTING)
        self.assertIsNone(self.runner.started_snapshot['model_path'])
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
