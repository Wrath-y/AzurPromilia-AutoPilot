"""重启软件入口契约：仅冻结EXE自动重启；spawn参数、钩子与兜底全部离线模拟，不实际重启。"""
from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime

TOKEN = 'restart-test-token'
HEADERS = {'X-Kibo-Token': TOKEN}
# 重启新实例不得继承的构建/会话环境变量（与 skibo.server.api.RESTART_STRIPPED_ENV 对齐）。
STRIPPED = ('KIBO_TOKEN', 'KIBO_STAGE_ROOT', 'KIBO_BUILD_INFO', 'SKIBO_OCR_MODEL_DIR')


class AppRestartContracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='kibo-app-restart-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.runtime = MockRuntime(self.root)
        self.addCleanup(self.runtime.shutdown)
        self.app = create_app(self.runtime, self.root, token=TOKEN, readonly=True)
        self.api = self.app.state.api
        self.api.warmup_async = lambda: None

    def frozen(self):
        return patch.object(sys, 'frozen', True, create=True)

    def test_route_requires_token_and_allowed_host(self):
        with TestClient(self.app, base_url='http://127.0.0.1') as client:
            self.assertEqual(client.post('/api/app/restart').status_code, 401)
            self.assertEqual(client.post('/api/app/restart', headers={**HEADERS, 'Host': 'evil.example'}).status_code, 403)
            result = client.post('/api/app/restart', headers=HEADERS)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.headers['cache-control'], 'no-store')
            body = result.json()
            self.assertFalse(body['ok'])
            self.assertIn('手动重启', body['error'])

    def test_readonly_source_session_only_hints_manual_restart(self):
        # 只读会话不放宽限制：源码模式一律拒绝且不启动进程。
        with patch('skibo.server.api.subprocess.Popen') as popen, \
                TestClient(self.app, base_url='http://127.0.0.1') as client:
            result = client.post('/api/app/restart', headers=HEADERS)
        self.assertEqual(result.status_code, 200)
        body = result.json()
        self.assertFalse(body['ok'])
        self.assertIn('手动重启', body['error'])
        self.assertIn('源码', body['error'])
        popen.assert_not_called()

    def test_api_source_mode_rejected_without_spawn(self):
        with patch('skibo.server.api.subprocess.Popen') as popen:
            result = self.api.restart_app()
        self.assertFalse(result['ok'])
        self.assertIn('手动重启', result['error'])
        popen.assert_not_called()

    def test_frozen_spawn_parameters_strip_session_env(self):
        hook = Mock()
        self.api.on_restart = hook
        env = {'KIBO_TOKEN': 'session-token', 'KIBO_STAGE_ROOT': 'stage', 'KIBO_BUILD_INFO': 'info',
               'SKIBO_OCR_MODEL_DIR': 'models', 'PATH': 'kept-path', 'SYSTEMROOT': 'kept-system'}
        with self.frozen(), patch.dict(os.environ, env, clear=True), \
                patch('skibo.server.api.subprocess.Popen') as popen:
            result = self.api.restart_app()
        self.assertTrue(result['ok'])
        self.assertTrue(result['restarting'])
        popen.assert_called_once()
        command, kwargs = popen.call_args[0][0], popen.call_args[1]
        self.assertEqual(command[0], str(Path(sys.executable).resolve()))
        self.assertEqual(command[1:], ['--data-root', str(self.api.root)])
        for key in STRIPPED:
            self.assertNotIn(key, kwargs['env'])
        self.assertEqual(kwargs['env']['PATH'], 'kept-path')
        self.assertEqual(Path(kwargs['cwd']), Path(sys.executable).resolve().parent)
        if os.name == 'nt':
            self.assertTrue(kwargs['creationflags'] & subprocess.DETACHED_PROCESS)
        else:
            self.assertTrue(kwargs['start_new_session'])
        hook.assert_called_once_with()

    def test_frozen_without_hook_refuses_and_never_spawns(self):
        # 无桌面层宿主不启动新实例：选择固定为返回明确错误，由本测试固化。
        self.api.on_restart = None
        with self.frozen(), patch('skibo.server.api.subprocess.Popen') as popen:
            result = self.api.restart_app()
        self.assertFalse(result['ok'])
        self.assertIn('手动', result['error'])
        popen.assert_not_called()

    def test_spawn_failure_keeps_current_process_and_skips_hook(self):
        hook = Mock()
        self.api.on_restart = hook
        with self.frozen(), patch('skibo.server.api.subprocess.Popen', side_effect=OSError('拒绝访问')):
            result = self.api.restart_app()
        self.assertFalse(result['ok'])
        self.assertIn('重启进程启动失败', result['error'])
        hook.assert_not_called()

    def test_hook_failure_reports_manual_close(self):
        self.api.on_restart = Mock(side_effect=RuntimeError('钩子失败'))
        with self.frozen(), patch('skibo.server.api.subprocess.Popen'):
            result = self.api.restart_app()
        self.assertFalse(result['ok'])
        self.assertIn('手动退出', result['error'])

    def test_restart_refused_while_resource_job_running(self):
        self.api.on_restart = Mock()
        self.api._resource_setup = SimpleNamespace(status=lambda: {'status': 'running'})
        with self.frozen(), patch('skibo.server.api.subprocess.Popen') as popen:
            result = self.api.restart_app()
        self.assertFalse(result['ok'])
        self.assertIn('运行资源', result['error'])
        popen.assert_not_called()
        self.api.on_restart.assert_not_called()

    def test_route_delivers_restart_result_when_frozen(self):
        hook = Mock()
        self.api.on_restart = hook
        with self.frozen(), patch('skibo.server.api.subprocess.Popen'), \
                TestClient(self.app, base_url='http://127.0.0.1') as client:
            result = client.post('/api/app/restart', headers=HEADERS)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.headers['cache-control'], 'no-store')
        self.assertTrue(result.json()['ok'])
        hook.assert_called_once_with()

    def test_desktop_hook_destroys_window_and_patched_exit_fallback(self):
        import app_desktop as entry
        window, runtime, server = Mock(), Mock(), SimpleNamespace(should_exit=False)
        with patch.object(entry.os, '_exit') as exit_:
            entry._restart_shutdown(window, runtime, server, grace_seconds=0, deadline_seconds=0)
        window.destroy.assert_called_once_with()
        runtime.shutdown.assert_not_called()  # 窗口路径交给 main() 的 finally 自然停机。
        exit_.assert_called_once_with(0)

    def test_desktop_hook_without_window_stops_runtime_and_server(self):
        import app_desktop as entry
        runtime, server = Mock(), SimpleNamespace(should_exit=False)
        with patch.object(entry.os, '_exit') as exit_:
            entry._restart_shutdown(None, runtime, server, grace_seconds=0, deadline_seconds=0)
        runtime.shutdown.assert_called_once_with()
        self.assertTrue(server.should_exit)
        exit_.assert_called_once_with(0)

    def test_request_app_restart_hook_runs_shutdown_in_background(self):
        import app_desktop as entry
        window = Mock()
        hook = entry.request_app_restart({'window': window}, Mock(), SimpleNamespace(should_exit=False))
        requested = []

        def immediate_thread(target=None, args=(), kwargs=None, name=None, daemon=None):
            requested.append((target, args, name))
            return Mock()

        with patch.object(entry.threading, 'Thread', immediate_thread), \
                patch.object(entry, '_restart_shutdown') as shutdown:
            hook()
        self.assertEqual(len(requested), 1)
        self.assertIs(requested[0][1][0], window)
        self.assertEqual(requested[0][2], 'kibo-app-restart')
        shutdown.assert_not_called()  # 关闭在后台线程执行，钩子本身不阻塞响应。


if __name__ == '__main__':
    unittest.main()
