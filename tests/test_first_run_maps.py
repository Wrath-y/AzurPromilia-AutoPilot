"""首次地图准备：合成底图、Mock任务/窗口/通道，不运行真实输入或捕获。"""
import ast
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from skibo.engine import EngineRuntime
from skibo.live_setup import MapDownloadRequired, navigation_map
from tools.desktop_fixture import snapshot_tree


class FirstRunMapTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.before_cwd = Path.cwd()
        self.addCleanup(os.chdir, self.before_cwd)
        self.runtime = EngineRuntime(self.root)
        self.addCleanup(self.runtime.shutdown)

    def world(self, mid, *, name=None, image=False, corrupt=False):
        directory = self.root/'assets/map'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory/(mid + '.json')
        path.write_text(json.dumps({'name': name or mid, 'base_image': mid + '.png',
            'boundary': [[0, 0], [20, 0], [20, 20], [0, 20]]}), encoding='utf-8')
        if corrupt:
            path.with_suffix('.png').write_bytes(b'not an image')
        elif image:
            from PIL import Image
            Image.new('RGB', (16, 12), (3, 72, 129)).save(path.with_suffix('.png'))
        return path

    def config(self, value):
        path = self.root/'configs/SpecialKiboScanTask.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def boot(self):
        task = SimpleNamespace(default_config={}, config={}, info={},
            after_init=Mock(), ocr_engine=SimpleNamespace(initialize=Mock(return_value=True)),
            enabled=False, paused=False, exit_event=Mock())

        def construct(*, navigation_map_name, **_kwargs):
            task.default_config['地图'] = navigation_map_name
            return task

        factory = Mock(side_effect=construct)
        runner = Mock(return_value=SimpleNamespace(current_task=None, exit_event=Mock(), stop=Mock(return_value=True)))
        with patch('src.tasks.onetime.special_kibo_scan_task.SpecialKiboScanTask', factory), \
             patch('src.core.task_engine.TaskRunner', runner), \
             patch('skibo.engine._co_init_thread'), patch.object(self.runtime, 'apply_panic_hotkey') as panic:
            self.runtime.boot_async()
            self.runtime._boot_thread.join(10)
            self.assertFalse(self.runtime._boot_thread.is_alive())
        return factory, runner, panic, task

    def test_no_map_boot_waits_without_task_runner_ocr_or_hotkey(self):
        self.world('A')
        self.world('B', corrupt=True)
        before = snapshot_tree(self.root)
        factory, runner, panic, task = self.boot()
        factory.assert_not_called()
        runner.assert_not_called()
        panic.assert_not_called()
        task.ocr_engine.initialize.assert_not_called()
        self.assertIsNone(self.runtime.task)
        self.assertIsNone(self.runtime.runner)
        for _ in range(2):
            snapshot = self.runtime.snapshot()
            self.assertIn('待下载地图', snapshot['phase'])
            self.assertIn('重启', snapshot['phase'])
            self.assertFalse(snapshot['boot_error'])
            self.assertFalse(any(snapshot[key] for key in ('running', 'enabled', 'preparing', 'paused')))
        with self.assertRaisesRegex(RuntimeError, '有效底图'):
            self.runtime.start()
        self.runtime.stop()
        self.assertFalse(self.runtime.panic_stop())
        self.assertEqual(snapshot_tree(self.root), before)
        # 下载完成不热启动；本进程第二次boot也不构造任务。
        self.world('B', image=True)
        self.runtime.boot_async()
        self.assertIsNone(self.runtime.task)
        self.assertIn('待下载地图', self.runtime.snapshot()['phase'])

    def test_fresh_boot_prefers_sprout_by_id_without_writing_config(self):
        self.world('felis', name='A', image=True)
        self.world('sprout_valley', name='Z', image=True)
        before = snapshot_tree(self.root)
        factory, runner, _panic, task = self.boot()
        factory.assert_called_once_with(data_root=self.root, ui_icons=False, navigation_map_name='Z')
        task.after_init.assert_called_once()
        task.ocr_engine.initialize.assert_called_once()
        self.assertEqual(task.default_config['地图'], 'Z')
        runner.assert_called_once_with(task)
        self.assertIs(self.runtime.task, task)
        self.assertFalse(self.runtime.snapshot()['boot_error'])
        self.assertEqual(snapshot_tree(self.root), before)

    def test_felis_is_used_when_sprout_has_no_decodable_image(self):
        self.world('felis', name='A', image=True)
        sprout = self.world('sprout_valley', name='Z')
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt):
                if corrupt:
                    sprout.with_suffix('.png').write_bytes(b'not an image')
                world, shape = navigation_map(self.root)
                self.assertEqual(world.source_path.stem, 'felis')
                self.assertEqual(shape, (12, 16, 3))
        factory, _, _, _ = self.boot()
        factory.assert_called_once_with(data_root=self.root, ui_icons=False, navigation_map_name='A')

    def test_other_maps_keep_existing_name_order(self):
        self.world('first_id', name='Z', image=True)
        self.world('last_id', name='A', image=True)
        self.assertEqual(navigation_map(self.root)[0].name, 'A')

    def test_saved_felis_overrides_preferred_sprout_without_rewriting(self):
        self.world('felis', name='弗利斯城邦', image=True)
        self.world('sprout_valley', name='新芽山谷', image=True)
        path = self.config({'地图': '弗利斯', '其他': 23})
        before = snapshot_tree(self.root)
        self.assertEqual(navigation_map(self.root)[0].name, '弗利斯城邦')
        factory, _, _, _ = self.boot()
        factory.assert_called_once_with(data_root=self.root, ui_icons=False, navigation_map_name='弗利斯城邦')
        self.assertTrue(path.is_file())
        self.assertEqual(snapshot_tree(self.root), before)

    def test_explicit_available_map_does_not_require_other_base_image(self):
        self.world('A', corrupt=True)
        self.world('B', image=True)
        self.config({'地图': 'B'})
        factory, runner, _panic, task = self.boot()
        factory.assert_called_once()
        runner.assert_called_once_with(task)
        self.assertEqual(task.default_config['地图'], 'B')

    def test_explicit_missing_map_is_not_replaced_by_installed_map(self):
        self.world('A', image=True)
        self.world('B')
        path = self.config({'地图': 'B'})
        before = path.read_bytes()
        factory, runner, _panic, _task = self.boot()
        factory.assert_not_called()
        runner.assert_not_called()
        self.assertIn('B', self.runtime.snapshot()['phase'])
        self.assertIn('下载', self.runtime.snapshot()['phase'])
        self.assertEqual(path.read_bytes(), before)

    def test_unknown_saved_map_is_reported_instead_of_fallback(self):
        self.world('A', image=True)
        self.config({'地图': '未安装地图'})
        with self.assertRaisesRegex(MapDownloadRequired, '未安装地图'):
            navigation_map(self.root)

    def test_invalid_configuration_fails_truthfully_without_task(self):
        self.world('A', image=True)
        path = self.config({})
        path.write_bytes(b'{broken')
        factory, runner, _panic, _task = self.boot()
        factory.assert_not_called()
        runner.assert_not_called()
        self.assertEqual(self.runtime.snapshot()['phase'], '启动失败')
        self.assertIn('JSONDecodeError', self.runtime.snapshot()['boot_error'])
        self.assertEqual(path.read_bytes(), b'{broken')

    def test_map_decode_preserves_chinese_path_and_is_readonly(self):
        self.world('中文底图', image=True)
        before = snapshot_tree(self.root)
        world, shape = navigation_map(self.root)
        self.assertEqual(world.name, '中文底图')
        self.assertEqual(shape, (12, 16, 3))
        self.assertEqual(snapshot_tree(self.root), before)

    def test_pending_real_runtime_health_is_writable_and_resource_routes_protected(self):
        from fastapi.testclient import TestClient
        from skibo.server.app import create_app
        self.boot()
        app = create_app(self.runtime, self.root, token='fixture', readonly=False,
                         allow_resource_install=True)
        app.state.api.warmup_async = lambda: None
        service = SimpleNamespace(status=Mock(return_value={'status': 'idle', 'readonly': False}),
            start=Mock(return_value={'status': 'running'}), cancel=Mock(return_value={'status': 'idle'}),
            close=lambda **kwargs: True)
        app.state.api._resource_setup = service
        headers = {'X-Kibo-Token': 'fixture'}
        with TestClient(app, base_url='http://127.0.0.1') as client:
            health = client.get('/api/health').json()
            self.assertFalse(health['simulate'])
            self.assertFalse(health['readonly'])
            self.assertEqual(client.get('/api/setup/resources', headers=headers).status_code, 200)
            self.assertEqual(client.post('/api/setup/resources/start', json={'package_ids': ['map-felis']}).status_code, 401)
            self.assertEqual(client.post('/api/setup/resources/start', headers={**headers, 'Host': 'evil.example'}, json={'package_ids': ['map-felis']}).status_code, 403)
            service.start.assert_not_called()
            self.assertEqual(client.post('/api/setup/resources/start', headers=headers, json={'package_ids': ['map-felis']}).status_code, 200)
            self.assertTrue(app.state.api.command('stop')['ok'])
        self.assertIsNone(self.runtime.task)


class LauncherFirstRunTests(unittest.TestCase):
    def test_builtin_deployment_is_only_frozen_startup_not_preflight_or_prepare(self):
        import app_desktop as entry
        tree = ast.parse(Path(entry.__file__).read_text(encoding='utf-8'))
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
        builtin_guard = next(node for node in main.body if isinstance(node, ast.If) and any(
            isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'ensure_builtin_resources'
            for call in ast.walk(node)))
        prepare_guard = next(node for node in main.body if isinstance(node, ast.If) and any(
            isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'prepare_local_resources'
            for call in ast.walk(node)))
        self.assertLess(prepare_guard.lineno, builtin_guard.lineno)
        self.assertTrue(any(isinstance(node, ast.Return) for node in prepare_guard.body))
        condition = compile(ast.Expression(builtin_guard.test), '<内置资源部署条件>', 'eval')
        for frozen, preflight, expected in ((True, False, True), (True, True, False), (False, False, False)):
            self.assertEqual(eval(condition, {'sys': SimpleNamespace(frozen=frozen),
                'args': SimpleNamespace(preflight=preflight)}), expected)

    def test_real_entry_without_maps_opens_mocked_window_without_preflight(self):
        import app_desktop as entry
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            dist = root/'dist'
            dist.mkdir()
            (dist/'index.html').write_text('synthetic', encoding='utf-8')
            args = SimpleNamespace(data_root=root, real=True, browser=False, serve_only=False,
                smoke_test=False, smoke_case='basic', smoke_result=None, preflight=False,
                probe_logging=False, probe_task=False, probe_ocr=False, preflight_output=None,
                prepare_local_resources=False, setup_result=None, ocr_model_dir=None,
                dev=False, debug=False, port=12345, token='fixture')
            runtime, server = Mock(), SimpleNamespace(should_exit=False, _kibo_thread=Mock())
            app = SimpleNamespace(state=SimpleNamespace(api=SimpleNamespace(desktop_chrome=None)))
            window = SimpleNamespace(events=SimpleNamespace(shown=MagicMock(), loaded=MagicMock(), closing=MagicMock()))
            webview = SimpleNamespace(create_window=Mock(return_value=window), start=Mock())
            before = Path.cwd()
            try:
                with patch.object(entry, '_parse_args', return_value=args), \
                     patch.object(entry, 'DIST', dist), patch.object(entry, 'is_admin', return_value=True), \
                     patch.object(entry, 'webview2_version', return_value='fixture'), \
                     patch.object(entry, '_make_runtime', return_value=(runtime, False)) as make, \
                     patch.object(entry, '_start_server', return_value=server), \
                     patch.object(entry, 'notify_error') as notify, \
                     patch('skibo.live_setup.inspect_setup', side_effect=AssertionError('窗口前不得运行缺图preflight')), \
                     patch('skibo.desktop_network.configure_loopback_proxy_bypass'), \
                     patch('skibo.desktop_clr.prepare_desktop_clr', return_value={'backend': 'mock'}), \
                     patch('skibo.server.app.create_app', return_value=app) as create, \
                     patch('src.core.logger.configure_session_log', return_value=(None, 'mock.log')), \
                     patch('skibo.hud_host.HudHost'), patch('skibo.desktop_chrome.DesktopChrome'), \
                     patch('skibo.desktop_close.DesktopCloseGuard'), patch.dict(sys.modules, {'webview': webview}):
                    self.assertEqual(entry.main(), 0)
                make.assert_called_once_with(True, root)
                self.assertFalse(create.call_args.kwargs['readonly'])
                self.assertTrue(create.call_args.kwargs['allow_resource_install'])
                webview.create_window.assert_called_once()
                webview.start.assert_called_once()
                runtime.boot_async.assert_called_once()
                runtime.start.assert_not_called()
                notify.assert_not_called()
            finally:
                os.chdir(before)


if __name__ == '__main__':
    unittest.main()
