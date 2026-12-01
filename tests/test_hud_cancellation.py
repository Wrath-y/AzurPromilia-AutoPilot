"""启动取消合同：真实命令实现配内存替身，不启动引擎、原生窗口或输入通道。"""
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from skibo.engine import EngineRuntime
from skibo.hud_host import HudHost
from skibo.hud_model import CONFIG_KEY
from skibo.server.api import Api
from skibo.server.mock_runtime import MockRuntime


def command_api(runtime):
    # 不加载元数据、地图或磁盘配置，只执行现有 command 的门控顺序。
    api = object.__new__(Api)
    api.runtime = runtime
    api.readonly = False
    api._lock = threading.RLock()
    task = runtime.task
    api._task = Mock(return_value=task)
    api._current_config = Mock(return_value=task.config)
    api._resolve_task_map = Mock(return_value=('map-id', None))
    api._exploration_preference = Mock(side_effect=AssertionError('启动不读取探索偏好'))
    api.map_exploration = Mock(side_effect=AssertionError('启动不调用探索接口'))
    api.gates = Mock(return_value={'rows': [{'ok': True, 'text': '替身检查通过'}]})
    return api


class FakeRunner:
    def __init__(self, task):
        self.task = task
        self._lock = threading.RLock()
        self.current_task = None
        self.stopping = False
        self.exit_event = threading.Event()
        self.start = Mock(side_effect=self._start)
        self.resume = Mock(side_effect=self._resume)
        self.stop = Mock(side_effect=self._stop)

    def _start(self):
        with self._lock:
            self.task.enabled = True
            self.current_task = self.task
            return True

    def _resume(self):
        with self._lock:
            self.task.paused = False
            return True

    def _stop(self):
        with self._lock:
            self.task.enabled = False
            self.current_task = None
            return True


def runtime_fixture():
    runtime = EngineRuntime(Path.cwd())
    runtime.task = SimpleNamespace(
        enabled=False, paused=False, metadata_only=False, info={}, exit_event=threading.Event(),
        # 起飞方式默认已确认：只有起飞门测试显式撤销，其余启动流不经过弹窗。
        config={CONFIG_KEY: True, '地图': '测试地图', '_起飞方式已确认': True}, default_config={},
        validate_detection_assets=Mock(), validate_patrol_resolution=Mock(),
        _patrol_validate_scheme=Mock(),
    )
    runtime.runner = FakeRunner(runtime.task)
    return runtime


class CancellationTests(unittest.TestCase):
    def setUp(self):
        self.runtime = runtime_fixture()
        self.api = command_api(self.runtime)
        self.host = HudHost(self.runtime, self.api, hud_factory=Mock())
        self.addCleanup(self.host.close)
        self.actions = []

        def enqueue(name, callback):
            self.actions.append((name, callback))
            return True

        self.runtime._run_action = Mock(side_effect=enqueue)

    def drain(self):
        while self.actions:
            _, action = self.actions.pop(0)
            action()

    def test_panic_cancels_queued_start_even_when_task_not_yet_enabled(self):
        self.assertTrue(self.runtime.start())
        self.assertFalse(self.runtime.task.enabled)
        self.assertTrue(self.runtime.panic_stop('替身急停'))
        self.drain()
        self.runtime.runner.start.assert_not_called()
        self.assertFalse(self.runtime.task.enabled)
        self.assertEqual(len(self.runtime._pending_starts), 0)
        # 急停仅撤销旧代次，后续显式启动仍可用。
        self.assertTrue(self.runtime.start())
        self.drain()
        self.runtime.runner.start.assert_called_once_with()

    def test_regular_stop_also_cancels_queued_start(self):
        self.runtime.start()
        self.runtime.stop()
        self.drain()
        self.runtime.runner.start.assert_not_called()

    def test_guard_is_rechecked_inside_queued_resolution_preparation(self):
        allowed = [True]
        self.assertTrue(self.runtime.start(guard=lambda: allowed[0]))
        self.runtime.task.validate_patrol_resolution.side_effect = lambda: allowed.__setitem__(0, False)
        self.drain()
        self.runtime.runner.start.assert_not_called()
        self.runtime.runner.resume.assert_not_called()

    def test_guard_that_triggers_panic_cannot_pass_a_stale_generation(self):
        calls = []

        def guard():
            calls.append(True)
            if len(calls) == 4:
                # 第四次为队列准备之后、runner.start 之前的最终复核。
                self.runtime.panic_stop('复核期间的急停')
            return True

        self.assertTrue(self.runtime.start(guard=guard))
        self.drain()
        self.runtime.runner.start.assert_not_called()

    def test_panic_during_queued_resolution_preparation_prevents_start(self):
        self.runtime.start()
        self.runtime.task.validate_patrol_resolution.side_effect = lambda: self.runtime.panic_stop('替身急停')
        self.drain()
        self.runtime.runner.start.assert_not_called()
        self.assertFalse(self.runtime.task.enabled)

    def test_guard_cancels_queued_resume_too(self):
        self.runtime.task.enabled = self.runtime.task.paused = True
        allowed = [True]
        self.runtime.start(guard=lambda: allowed[0])
        allowed[0] = False
        self.drain()
        self.runtime.runner.resume.assert_not_called()

    def test_panic_during_synchronous_runtime_assets_preparation_prevents_queueing(self):
        entered, release = threading.Event(), threading.Event()
        results = []

        def prepare():
            entered.set()
            release.wait(3)

        self.runtime.task.validate_detection_assets.side_effect = prepare
        worker = threading.Thread(target=lambda: results.append(self.runtime.start()), daemon=True)
        try:
            worker.start()
            self.assertTrue(entered.wait(1))
            self.assertTrue(self.runtime.panic_stop('替身急停'))
        finally:
            release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(results, [False])
        self.assertFalse(any(name == '启动' for name, _ in self.actions))
        self.drain()
        self.runtime.runner.start.assert_not_called()

    def test_api_lock_wait_cannot_delay_hud_stop_or_revive_start(self):
        entered = threading.Event()
        original = self.api.command

        def command(action, **kwargs):
            entered.set()
            return original(action, **kwargs)

        with patch.object(self.api, 'command', side_effect=command):
            try:
                with self.api._lock:
                    self.host.queue_start()
                    self.assertTrue(entered.wait(1))
                    self.host.queue_stop()
                    self.host._workers['stop'].join(1)
                    self.assertFalse(self.host._workers['stop'].is_alive())
                    self.assertTrue(self.host._workers['start'].is_alive())
            finally:
                self.host._workers['start'].join(2)
        self.assertFalse(self.host._workers['start'].is_alive())
        self.runtime.task.validate_detection_assets.assert_not_called()
        self.runtime.runner.start.assert_not_called()
        self.assertEqual(self.actions, [])

    def test_api_preparation_holds_api_lock_but_hud_stop_finishes_independently(self):
        entered, release = threading.Event(), threading.Event()

        def prepare():
            entered.set()
            release.wait(3)

        self.runtime.task.validate_detection_assets.side_effect = prepare
        try:
            self.host.queue_start()
            self.assertTrue(entered.wait(1))
            acquired = self.api._lock.acquire(blocking=False)
            if acquired:
                self.api._lock.release()
            self.assertFalse(acquired)
            self.host.queue_stop()
            self.host._workers['stop'].join(1)
            self.assertFalse(self.host._workers['stop'].is_alive())
            self.assertTrue(self.host._workers['start'].is_alive())
        finally:
            release.set()
            self.host._workers['start'].join(2)
        self.assertFalse(self.host._workers['start'].is_alive())
        self.runtime._run_action.assert_not_called()
        self.runtime.runner.start.assert_not_called()

    def test_external_panic_also_cancels_api_prepare_before_runtime_start(self):
        entered, release = threading.Event(), threading.Event()
        results = []

        def prepare():
            entered.set()
            release.wait(3)

        self.runtime.task.validate_detection_assets.side_effect = prepare
        worker = threading.Thread(target=lambda: results.append(self.api.command('start')), daemon=True)
        try:
            worker.start()
            self.assertTrue(entered.wait(1))
            self.runtime.panic_stop('替身热键')
        finally:
            release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertFalse(results[0]['ok'])
        self.runtime.runner.start.assert_not_called()
        self.runtime._run_action.assert_not_called()

    def test_external_panic_before_hud_worker_begins_revokes_queued_click(self):
        thread = Mock()
        thread.is_alive.return_value = False
        with patch('skibo.hud_host.threading.Thread', return_value=thread) as factory:
            self.host.queue_start()
            dispatch = factory.call_args.kwargs['target']
            self.runtime.panic_stop('替身热键')
            dispatch()
        self.api._current_config.assert_not_called()
        self.api.map_exploration.assert_not_called()
        self.runtime._run_action.assert_not_called()

    def test_external_panic_during_hud_config_read_prevents_api_start(self):
        entered, release = threading.Event(), threading.Event()
        config = self.host.config
        reads = 0

        def read():
            nonlocal reads
            result = config()
            reads += 1
            # 首次读取来自取消 guard；第二次是启动流程自己的读取。
            if reads == 2:
                entered.set()
                release.wait(3)
            return result

        with patch.object(self.host, 'config', side_effect=read):
            try:
                self.host.queue_start()
                self.assertTrue(entered.wait(1))
                self.runtime.panic_stop('替身热键')
            finally:
                release.set()
                self.host._workers['start'].join(2)
        self.assertFalse(self.host._workers['start'].is_alive())
        self.api._current_config.assert_not_called()
        self.api.map_exploration.assert_not_called()
        self.runtime._run_action.assert_not_called()
        self.runtime.task.validate_detection_assets.assert_not_called()

    def test_host_guard_reaches_real_engine_queue_and_close_revokes_it(self):
        self.assertTrue(self.host.start_patrol()['ok'])
        self.assertEqual([name for name, _ in self.actions], ['启动'])
        self.assertTrue(self.host.snapshot()['stop_only'])
        self.assertTrue(self.host.close())
        self.drain()
        self.runtime.runner.start.assert_not_called()

    def test_panic_between_final_api_check_and_runtime_start_cannot_revive_start(self):
        original = self.runtime.start

        def start(*, guard=None):
            self.runtime.panic_stop('检查之后的急停')
            return original(guard=guard)

        self.runtime.start = start
        self.assertFalse(self.api.command('start')['ok'])
        self.runtime._run_action.assert_not_called()
        self.runtime.runner.start.assert_not_called()

    def test_final_runner_lock_recheck_prevents_start_after_concurrent_panic(self):
        entered, release = threading.Event(), threading.Event()
        lock = self.runtime.runner._lock

        class DelayedLock:
            def __enter__(self):
                if threading.current_thread().name == '替身启动':
                    entered.set()
                    release.wait(3)
                return lock.__enter__()

            def __exit__(self, *args):
                return lock.__exit__(*args)

        self.runtime.runner._lock = DelayedLock()
        self.runtime.start()
        _, start = self.actions.pop(0)
        worker = threading.Thread(target=start, name='替身启动', daemon=True)
        try:
            worker.start()
            self.assertTrue(entered.wait(1))
            self.assertTrue(self.runtime.panic_stop('替身急停'))
        finally:
            release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.drain()
        self.runtime.runner.start.assert_not_called()

    def test_cancelled_api_call_does_not_run_any_preflight(self):
        self.assertFalse(self.api.command('start', allowed=lambda: False)['ok'])
        self.runtime.task.validate_detection_assets.assert_not_called()
        self.runtime.task.validate_patrol_resolution.assert_not_called()
        self.api._resolve_task_map.assert_not_called()
        self.runtime._run_action.assert_not_called()

    def test_running_or_enabled_start_rejected_before_scheme_snapshot_mutation(self):
        for running in (True, False):
            with patch.object(self.runtime, 'snapshot', return_value={
                    'running': running, 'paused': False, 'enabled': True}):
                self.assertFalse(self.api.command('start')['ok'])
        self.runtime.task._patrol_validate_scheme.assert_not_called()
        self.assertEqual(self.runtime.task.validate_detection_assets.call_count, 2)
        self.assertEqual(self.runtime.task.validate_patrol_resolution.call_count, 2)
        self.runtime._run_action.assert_not_called()

    def test_paused_start_preserves_resume_path_and_existing_asset_resolution_checks(self):
        self.runtime.task.enabled = self.runtime.task.paused = True
        self.assertTrue(self.api.command('start')['ok'])
        self.drain()
        self.runtime.runner.resume.assert_called_once_with()
        self.runtime.task.validate_detection_assets.assert_called()
        self.runtime.task.validate_patrol_resolution.assert_called()
        self.runtime.task._patrol_validate_scheme.assert_not_called()
        self.api._exploration_preference.assert_not_called()

    def test_existing_start_gates_still_reject_assets_resolution_map_window_and_scheme(self):
        task = self.runtime.task
        for validator in (task.validate_detection_assets, task.validate_patrol_resolution,
                          task._patrol_validate_scheme):
            with self.subTest(validator=validator):
                validator.side_effect = ValueError('原门控拒绝')
                self.assertIn('原门控拒绝', self.api.command('start')['error'])
                self.runtime._run_action.assert_not_called()
                validator.side_effect = None
        with patch.object(self.api, '_resolve_task_map', side_effect=ValueError('任务地图不可用')) as resolve:
            self.assertIn('任务地图不可用', self.api.command('start')['error'])
            resolve.assert_called_once_with(task.config['地图'])
        self.api.gates.return_value = {'rows': [{'ok': False, 'text': '窗口门控拒绝'}]}
        self.assertIn('窗口门控拒绝', self.api.command('start')['error'])
        self.runtime._run_action.assert_not_called()

    def test_hud_first_start_without_preference_reaches_real_api_and_engine_queue(self):
        self.assertTrue(self.host.start_patrol()['ok'])
        self.api._resolve_task_map.assert_called_once_with('测试地图')
        self.api.map_exploration.assert_not_called()
        self.api._exploration_preference.assert_not_called()
        self.assertEqual([name for name, _ in self.actions], ['启动'])
        self.drain()
        self.runtime.runner.start.assert_called_once_with()

    def test_takeoff_setup_gate_accepts_confirmation_and_bypasses_simulation(self):
        self.api.gates.return_value = {'rows': [{'ok': True, 'text': '门控通过'}]}
        # 未确认 → requires_takeoff_setup；确认后放行。
        self.runtime.task.config.pop('_起飞方式已确认', None)
        self.assertTrue(self.api.command('start')['requires_takeoff_setup'])
        self.runtime._run_action.assert_not_called()
        self.runtime.task.config['_起飞方式已确认'] = True
        self.assertTrue(self.api.command('start')['ok'])
        self.drain()
        self.runtime.runner.start.assert_called_once_with()
        # 演示模式（MockRuntime）不触碰游戏输入，未确认也直接放行。
        demo = MockRuntime(Path.cwd())
        demo.task = runtime_fixture().task
        demo.task.config.pop('_起飞方式已确认', None)
        api = command_api(demo)
        with patch('skibo.server.mock_runtime.threading.Thread') as thread:
            self.assertTrue(api.command('start')['ok'])
            thread.return_value.start.assert_called_once_with()

    def test_legacy_mock_runtime_start_signature_remains_compatible(self):
        runtime = MockRuntime(Path.cwd())
        runtime.task = self.runtime.task
        api = command_api(runtime)
        # 保留 MockRuntime.start 原签名和实现，线程对象由替身承接。
        with patch('skibo.server.mock_runtime.threading.Thread') as thread:
            self.assertTrue(api.command('start', allowed=lambda: True)['ok'])
            thread.return_value.start.assert_called_once_with()
        self.assertFalse(api.command('start', allowed=lambda: False)['ok'])


if __name__ == '__main__':
    unittest.main()
