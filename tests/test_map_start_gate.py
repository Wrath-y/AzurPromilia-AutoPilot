"""真实启动底图门：只用合成地图和 API/运行时替身，不连接游戏。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime
from src.map.map_data import MapRegistry


class FakeRuntime:
    simulate = False

    def __init__(self, root):
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask

        self.task = SimpleNamespace(
            default_config={'地图': '执行地图'},
            config={'_起飞方式已确认': True},
            _registry=MapRegistry(root / 'assets/map'),
            _patrol_load_base_image=SpecialKiboScanTask._patrol_load_base_image,
        )
        self.paused = False
        self.generation = 0
        self.dispatched = Mock(return_value=True)
        self.entered_start = Mock()

    def snapshot(self):
        return {'paused': self.paused, 'running': False, 'enabled': self.paused}

    def start_guard(self, allowed=None):
        generation = self.generation
        return lambda: self.generation == generation and (allowed is None or allowed())

    def start(self, *, guard=None):
        self.entered_start()
        return self.dispatched() if guard is None or guard() else False

    def stop(self):
        self.generation += 1


class MapStartGateTests(unittest.TestCase):
    headers = {'X-Kibo-Token': 'fixture'}

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        maps = self.root / 'assets/map'
        maps.mkdir(parents=True)
        for mid, name in (('selected', '执行地图'), ('browsed', '浏览地图')):
            (maps / f'{mid}.json').write_text(json.dumps({
                'name': name, 'base_image': f'{mid}.png',
                'boundary': [[0, 0], [20, 0], [20, 20], [0, 20]],
            }), encoding='utf-8')
        self.base = maps / 'selected.png'
        self.write_image(maps / 'browsed.png')
        self.runtime = FakeRuntime(self.root)
        self.client = self.client_for(self.runtime)

    @staticmethod
    def write_image(path):
        Image.new('RGB', (16, 12), (3, 72, 129)).save(path)

    def client_for(self, runtime):
        app = create_app(runtime, self.root, token='fixture')
        app.state.api._meta_task = self.runtime.task
        app.state.api._meta_ready.set()
        app.state.api.gates = Mock(return_value={'rows': [{'ok': True, 'text': '替身门控通过'}]})
        # TestClient 不进入 lifespan：没有元数据预热线程或实际监听。
        client = TestClient(app, base_url='http://127.0.0.1')
        self.addCleanup(client.close)
        return client

    def start(self, client=None):
        return (client or self.client).post('/api/engine/start', headers=self.headers)

    def test_missing_or_corrupt_execution_map_does_not_dispatch_even_with_valid_browse_map(self):
        browse = self.client.get('/api/maps/browsed/geometry').json()
        self.assertTrue(browse['map']['image_available'])
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt):
                if corrupt:
                    self.base.write_bytes(b'not an image')
                response = self.start()
                self.assertEqual(response.status_code, 400)
                self.assertIn('执行地图', response.json()['error'])
                self.assertIn('底图缺失或无法解码', response.json()['error'])
                self.runtime.entered_start.assert_not_called()
                self.runtime.dispatched.assert_not_called()

    def test_valid_image_dispatches_cached_and_invalid_replacement_does_not(self):
        from src.image.detection_assets import read_image

        self.write_image(self.base)
        with patch('src.image.detection_assets.read_image', wraps=read_image) as decode:
            for _ in range(2):
                self.assertEqual(self.start().status_code, 200)
            decode.assert_called_once()
            self.assertEqual(self.runtime.dispatched.call_count, 2)
            self.base.write_bytes(b'invalid replacement')
            self.assertEqual(self.start().status_code, 400)
            self.assertEqual(self.runtime.dispatched.call_count, 2)

    def test_queries_config_and_paused_start_do_not_decode_the_image(self):
        self.base.write_bytes(b'not an image')
        with patch.object(self.runtime.task, '_patrol_load_base_image',
                          side_effect=AssertionError('不应解码底图')):
            for url in ('/api/maps', '/api/maps/selected/geometry', '/api/config/schema'):
                with self.subTest(url=url):
                    self.assertTrue(self.client.get(url).json().get('ok', True))
            result = self.client.post('/api/config', headers=self.headers,
                                      json={'key': '地图', 'value': '执行地图'})
            self.assertTrue(result.json()['ok'])
            self.runtime.paused = True
            self.assertEqual(self.start().status_code, 200)
        self.runtime.dispatched.assert_called_once()

    def test_mock_runtime_can_start_with_map_metadata_only(self):
        runtime = MockRuntime(self.root)
        client = self.client_for(runtime)
        with patch.object(self.runtime.task, '_patrol_load_base_image',
                          side_effect=AssertionError('演示不应解码底图')), \
             patch('skibo.server.mock_runtime.threading.Thread') as thread:
            self.assertEqual(self.start(client).status_code, 200)
            thread.return_value.start.assert_called_once_with()
        self.assertFalse(self.base.exists())
        self.runtime.dispatched.assert_not_called()

    def test_stop_generation_and_config_changes_cancel_decoding_start(self):
        self.write_image(self.base)
        api = self.client.app.state.api
        loader = self.runtime.task._patrol_load_base_image

        def test_decode(world):
            self.assertFalse(api._lock._is_owned(), '解码不能阻塞 HTTP 停止或其他配置操作')
            self.assertTrue(api.command('stop')['ok'])
            return loader(world)

        with patch.object(self.runtime.task, '_patrol_load_base_image', side_effect=test_decode):
            response = self.start()
        self.assertEqual(response.status_code, 400)
        self.assertIn('取消', response.json()['error'])

        def switch_during_decode(world):
            self.assertTrue(api.config_set('地图', '浏览地图')['ok'])
            return loader(world)

        with patch.object(self.runtime.task, '_patrol_load_base_image', side_effect=switch_during_decode):
            response = self.start()
        self.assertEqual(response.status_code, 400)
        self.assertIn('取消', response.json()['error'])
        self.runtime.entered_start.assert_not_called()
        self.runtime.dispatched.assert_not_called()
