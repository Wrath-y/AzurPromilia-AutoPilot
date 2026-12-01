"""启动可靠性只用临时目录和假Win32/窗口/服务，不连接游戏。"""
from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app_desktop as entry
from skibo import desktop


def args_for(root):
    return SimpleNamespace(smoke_test=False, real=False, browser=False, serve_only=False,
        smoke_case='basic', smoke_result=None, probe_logging=False, probe_task=False,
        probe_ocr=False, preflight_output=None, preflight=False, data_root=root,
        ocr_model_dir=None, dev=False, port=12345, token='secret-test-token', debug=False)


class StartupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='apap-startup-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.before = Path.cwd()
        self.addCleanup(os.chdir, self.before)
        self.stack = self.enterContext(ExitStack())
        self.args = args_for(self.root)
        self.dist = self.root/'dist'
        self.dist.mkdir()
        (self.dist/'index.html').write_text('fixture', encoding='utf-8')
        self.runtime = Mock()
        self.server = SimpleNamespace(should_exit=False, _kibo_thread=Mock())
        self.app = SimpleNamespace(state=SimpleNamespace(api=Mock()))
        self.feedback = Mock()
        self.instance = Mock()
        self.instance.acquire.return_value = True
        self.output = io.StringIO()
        self.stack.enter_context(patch.object(entry, '_parse_args', return_value=self.args))
        self.stack.enter_context(patch.object(entry, 'DIST', self.dist))
        self.stack.enter_context(patch.object(entry, 'StartupFeedback', return_value=self.feedback))
        self.stack.enter_context(patch.object(entry, 'DesktopInstance', return_value=self.instance))
        self.stack.enter_context(patch.object(entry.sys, 'frozen', True, create=True))
        self.stack.enter_context(patch.object(entry.sys, 'stdout', self.output))
        self.stack.enter_context(patch.object(entry, 'webview2_version', return_value='1'))
        self.notify = self.stack.enter_context(patch.object(entry, 'notify_error'))
        self.resources = self.stack.enter_context(patch('skibo.builtin_resources.ensure_builtin_resources'))
        self.prepare = self.stack.enter_context(patch('skibo.desktop_clr.prepare_desktop_clr', return_value={'backend':'mock'}))
        self.make = self.stack.enter_context(patch.object(entry, '_make_runtime', return_value=(self.runtime, True)))
        self.create = self.stack.enter_context(patch('skibo.server.app.create_app', return_value=self.app))
        self.start_server = self.stack.enter_context(patch.object(entry, '_start_server', return_value=self.server))
        self.hud = Mock()
        self.stack.enter_context(patch('skibo.hud_host.HudHost', return_value=Mock(start=Mock(return_value=self.hud))))
        self.window = Mock()
        self.window.events = SimpleNamespace(**{name: Mock(__iadd__=Mock(return_value=Mock()))
            for name in ('shown', 'loaded', 'closing', 'maximized', 'restored')})
        self.webview = SimpleNamespace(create_window=Mock(return_value=self.window), start=Mock())
        self.stack.enter_context(patch.dict(sys.modules, {'webview':self.webview}))

    def records(self):
        files = list((self.root/'logs').glob('startup-*.jsonl'))
        self.assertEqual(len(files), 1)
        return [json.loads(line) for line in files[0].read_text(encoding='utf-8').splitlines()]

    def test_native_feedback_precedes_blocking_startup_and_clr_stays_on_main_thread(self):
        main_thread = threading.get_ident()
        def prepare():
            self.feedback.start.assert_called_once()
            self.assertEqual(threading.get_ident(), main_thread)
            self.assertTrue(any(row['stage']=='desktop_clr' and row['event']=='begin' for row in self.records()))
            return {'backend':'mock'}
        self.prepare.side_effect = prepare
        self.assertEqual(entry.main(), 0, str(self.notify.call_args) + '\n' + json.dumps(self.records()))
        self.runtime.boot_async.assert_called_once()
        self.runtime.start.assert_not_called()
        self.runtime.shutdown.assert_called_once()
        self.hud.close.assert_called_once()
        self.instance.close.assert_called_once()
        self.feedback.close.assert_called()
        self.server._kibo_thread.join.assert_called_once_with(3)
        self.assertTrue(self.server.should_exit)
        self.assertNotIn('secret-test-token', self.output.getvalue())
        text = json.dumps(self.records())
        self.assertNotIn('secret-test-token', text)
        self.assertIn('duration_ms', text)
        self.assertTrue(any(row['stage']=='server_start' and row['event']=='ready' for row in self.records()))
        self.webview.start.assert_called_once()

    def test_duplicate_start_exits_without_runtime_and_closes_feedback(self):
        self.instance.acquire.return_value = False
        self.assertEqual(entry.main(), 0, str(self.notify.call_args) + '\n' + json.dumps(self.records()))
        self.make.assert_not_called()
        self.resources.assert_not_called()
        self.webview.start.assert_not_called()
        self.instance.close.assert_called_once()
        self.feedback.close.assert_called()
        self.assertIn('already_running', json.dumps(self.records()))

    def test_restart_handoff_waits_before_reading_resources(self):
        calls = []
        self.instance.acquire.side_effect = lambda: calls.append('acquired') or True
        self.resources.side_effect = lambda *_: calls.append('resources')
        self.assertEqual(entry.main(), 0, str(self.notify.call_args) + '\n' + json.dumps(self.records()))
        self.assertEqual(calls, ['acquired', 'resources'])

    def test_api_failure_cleans_constructed_runtime_and_redacts_exception(self):
        self.create.side_effect = ValueError('secret-test-token http://localhost/?t=secret-test-token')
        self.assertEqual(entry.main(), 1)
        self.runtime.shutdown.assert_called_once()
        self.runtime.boot_async.assert_not_called()
        self.start_server.assert_not_called()
        self.feedback.close.assert_called()
        self.instance.close.assert_called_once()
        self.assertNotIn('secret-test-token', json.dumps(self.records()))
        self.assertNotIn('secret-test-token', str(self.notify.call_args))

    def test_server_failure_prevents_boot_and_cleans_runtime(self):
        self.start_server.side_effect = RuntimeError('not ready')
        self.assertEqual(entry.main(), 1)
        self.runtime.boot_async.assert_not_called()
        self.runtime.shutdown.assert_called_once()
        self.webview.start.assert_not_called()

    def test_boot_dispatch_failure_cleans_server_and_runtime(self):
        self.runtime.boot_async.side_effect = RuntimeError('failed')
        self.assertEqual(entry.main(), 1)
        self.runtime.shutdown.assert_called_once()
        self.assertTrue(self.server.should_exit)
        self.server._kibo_thread.join.assert_called_once_with(3)

    def test_readonly_preflight_does_not_create_startup_logs(self):
        self.args.preflight = True
        report = {'offline_prerequisites_ok':True, 'checks':[]}
        with patch('skibo.live_setup.inspect_setup', return_value=report):
            self.assertEqual(entry.main(), 0)
        self.assertFalse((self.root/'logs').exists())
        self.instance.acquire.assert_not_called()
        self.make.assert_not_called()


class NativeHelperTests(unittest.TestCase):
    def test_trace_records_only_error_type_and_durations(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = desktop.StartupTrace(directory)
            with self.assertRaises(ValueError):
                with trace.phase('test'):
                    raise ValueError('private token and path')
            trace.close()
            text = next(Path(directory).rglob('*.jsonl')).read_text(encoding='utf-8')
            self.assertNotIn('private', text)
            self.assertIn('ValueError', text)
            self.assertIn('duration_ms', text)

    def test_native_feedback_is_nonactivating_and_destroys_only_own_window(self):
        import ctypes
        feedback = desktop.StartupFeedback(enabled=True)
        user = Mock()
        user.CreateWindowExW.return_value = 123
        user.GetSystemMetrics.return_value = 1000
        def painted(*_):
            feedback.stop.set()
        user.UpdateWindow.side_effect = painted
        with patch.object(ctypes, 'WinDLL', return_value=user, create=True):
            feedback.start()
            feedback.close()
        self.assertFalse(feedback.thread.is_alive())
        arguments = user.CreateWindowExW.call_args.args
        self.assertEqual(arguments[0] & 0x08000000, 0x08000000)
        user.ShowWindow.assert_called_once_with(123, 4)
        user.DestroyWindow.assert_called_once_with(123)
        user.SetForegroundWindow.assert_not_called()
        user.SendInput.assert_not_called()
        user.SetFocus.assert_not_called()

    def test_mutex_timeout_abandonment_and_owned_release(self):
        import ctypes
        with tempfile.TemporaryDirectory() as directory:
            kernel = Mock()
            kernel.CreateMutexW.return_value = 123
            kernel.WaitForSingleObject.side_effect = [0x102, 0x80]
            with patch.object(ctypes, 'WinDLL', return_value=kernel, create=True):
                lock = desktop.DesktopInstance(directory)
                self.assertFalse(lock.acquire(0))
                self.assertTrue(lock.acquire(8000))
                lock.close()
            kernel.ReleaseMutex.assert_called_once_with(123)
            kernel.CloseHandle.assert_called_once_with(123)
            self.assertNotIn(str(directory), kernel.CreateMutexW.call_args.args[2])

    def test_restart_hook_is_idempotent_and_does_not_block_on_close_guard(self):
        guard = SimpleNamespace(_lock=threading.Lock(), allowed=False)
        hook = entry.request_app_restart({'window':Mock(), 'close_guard':guard}, Mock(), Mock())
        with patch.object(entry.threading, 'Thread') as thread:
            hook()
            hook()
        thread.assert_called_once()
        thread.return_value.start.assert_called_once()
        self.assertTrue(guard.allowed)

    def test_failed_restart_thread_restores_close_guard(self):
        guard = SimpleNamespace(_lock=threading.Lock(), allowed=False)
        hook = entry.request_app_restart({'window':Mock(), 'close_guard':guard}, Mock(), Mock())
        with patch.object(entry.threading, 'Thread') as thread:
            thread.return_value.start.side_effect = RuntimeError('mock thread failure')
            with self.assertRaises(RuntimeError):
                hook()
            self.assertFalse(guard.allowed)
            thread.return_value.start.side_effect = None
            hook()
        self.assertTrue(guard.allowed)

    def test_restart_watchdog_starts_before_potentially_blocking_destroy(self):
        window = Mock()
        window.destroy.side_effect = RuntimeError('mock destroy')
        timer = Mock()
        with patch.object(entry.threading, 'Timer', return_value=timer), \
                patch.object(entry.os, '_exit') as exit_, patch.object(entry.time, 'sleep'):
            entry._restart_shutdown(window, Mock(), Mock(), grace_seconds=.1, deadline_seconds=.2)
        timer.start.assert_called_once()
        exit_.assert_called_once_with(0)

    def test_failed_server_thread_does_not_wait_full_startup_budget(self):
        server = SimpleNamespace(started=False, should_exit=False, run=Mock())
        thread = Mock()
        thread.is_alive.return_value = False
        uvicorn = SimpleNamespace(Config=Mock(), Server=Mock(return_value=server))
        with patch.dict(sys.modules, {'uvicorn':uvicorn}), patch.object(entry.threading, 'Thread', return_value=thread), \
                patch.object(entry.time, 'sleep') as sleep:
            with self.assertRaisesRegex(RuntimeError, '失败或超时'):
                entry._start_server(object(), 12345)
        sleep.assert_not_called()
        thread.join.assert_called_once_with(3)
        self.assertTrue(server.should_exit)


if __name__ == '__main__':
    unittest.main()
