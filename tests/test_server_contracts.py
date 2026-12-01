"""B2 后端契约：仅进程内 TestClient、MockRuntime 和临时数据，不连接游戏。"""
from __future__ import annotations

import base64
import copy
import json
import io
import os
from pathlib import Path
import shutil
import socket
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime
from src.core.config import Config
from src.autopilot import MAP_EXPLORATION_CONFIG_KEY, MINIMAP_MASK_CONFIG_KEY


# 合法的 1×1 PNG，仅用于验证文件响应，不读取仓库底图或瓦片。
PNG = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC')
TOKEN = 'server-contract-test-token'
HEADERS = {'X-Kibo-Token': TOKEN}
DEFAULTS = {'地图': '契约测试地图', '飞行速度(单位)': 12.0, '输出坐标清单': True,
            '截图后端': 'bitblt', '起飞方式': '双击空格', '_起飞方式已确认': False,
            MAP_EXPLORATION_CONFIG_KEY: {'felis': {'choice': 'high', 'mask': False}},
            MINIMAP_MASK_CONFIG_KEY: False}


class FirstRunSchemaContracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='kibo-first-map-schema-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.maps = self.root / 'assets/map'
        self.maps.mkdir(parents=True)
        for mid, name in (('felis', '弗利斯城邦'), ('sprout_valley', '新芽山谷')):
            (self.maps / f'{mid}.json').write_text(json.dumps({
                'name': name, 'world_size': [8192, 8192], 'base_image': f'{mid}.png',
                'boundary': [[-4096, -4096], [4096, -4096], [4096, 4096], [-4096, 4096]],
            }), encoding='utf-8')
        relative = Path('special_kibo_outputs/patrol_routes_baseline.json')
        (self.root / relative).parent.mkdir()
        shutil.copyfile(Path(__file__).resolve().parents[1] / relative, self.root / relative)
        self.runtime = MockRuntime(self.root)
        self.addCleanup(self.runtime.shutdown)
        self.enterContext(patch('src.image.detection_assets.read_image',
                                side_effect=AssertionError('Mock schema 不解码底图')))

    def snapshot(self):
        return {p.relative_to(self.root): (p.read_bytes(), p.stat().st_mtime_ns)
                for p in self.root.rglob('*') if p.is_file()}

    def assert_schema(self, client, mid, name, start, *, default=None):
        response = client.get('/api/config/schema')
        self.assertEqual(response.status_code, 200, response.text)
        schema = response.json()
        self.assertTrue(schema['ready'], schema)
        self.assertEqual(schema['map_id'], mid, schema.get('route_options_error'))
        self.assertEqual(schema['route_options_error'], '')
        items = {item['key']: item for cat in schema['categories'] for item in cat['items']}
        self.assertEqual(items['地图']['value'], name)
        self.assertEqual(items['地图']['default'], default or name)
        self.assertEqual(set(items['巡航航线']['options']), {str(n) for n in range(start, start + 12)})
        self.assertEqual(items['巡航航线']['value'], [])

    def open_client(self):
        app = create_app(self.runtime, self.root, token=TOKEN, readonly=False)
        client = self.enterContext(TestClient(app, base_url='http://127.0.0.1'))
        self.assertTrue(app.state.api._meta_ready.wait(10), app.state.api._meta_error)
        return client

    def test_both_originals_or_pure_definitions_select_sprout_and_101_series(self):
        with_images = (False, True)
        for present in with_images:
            with self.subTest(images=present):
                if present:
                    for mid in ('felis', 'sprout_valley'):
                        (self.maps / f'{mid}.png').write_bytes(PNG)
                before = self.snapshot()
                self.assert_schema(self.open_client(), 'sprout_valley', '新芽山谷', 101)
                self.assertEqual(self.snapshot(), before)

    def test_only_felis_original_keeps_browsing_sprout(self):
        (self.maps / 'felis.png').write_bytes(PNG)
        before = self.snapshot()
        client = self.open_client()
        self.assert_schema(client, 'felis', '弗利斯城邦', 201)
        self.assertTrue(client.get('/api/maps/sprout_valley/geometry').json()['ok'])
        self.assertEqual(client.get('/api/ui-preferences').json()['preferences']['last_map_id'], 'sprout_valley')
        self.assertEqual(self.snapshot(), before)

    def test_explicit_saved_map_and_browse_preferences_do_not_override_each_other(self):
        from skibo.ui_preferences import UiPreferences

        config = self.root / 'configs/SpecialKiboScanTask.json'
        config.parent.mkdir()
        config.write_text('{"地图": "弗利斯"}', encoding='utf-8')
        for mid in ('felis', 'sprout_valley'):
            (self.maps / f'{mid}.png').write_bytes(PNG)
        UiPreferences(self.root).patch({'last_map_id': 'sprout_valley'})
        before = self.snapshot()
        client = self.open_client()
        self.assert_schema(client, 'felis', '弗利斯城邦', 201, default='新芽山谷')
        self.assertEqual(client.get('/api/ui-preferences').json()['preferences']['last_map_id'], 'sprout_valley')
        self.assertEqual(self.snapshot(), before)


class ServerContracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='kibo-server-contract-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        for mid, name in (('felis', '契约测试地图'), ('other', '无瓦片地图')):
            self.write_json(f'assets/map/{mid}.json', {
                'name': name, 'world_size': [4096, 4096], 'base_image': f'{mid}.png',
                'boundary': [[-2000, -2000], [2000, -2000], [2000, 2000], [-2000, 2000]],
                'teleports': [{'name': '测试传送点', 'x': 10, 'y': 20}],
            })
            (self.root / f'assets/map/{mid}.png').write_bytes(PNG)
        self.write_json('assets/map/patrol_species.json', {
            'types': {'1': {'markTypeName': '测试刷新点', 'type': '测试分类'}}})
        self.write_json('assets/map/patrol_points_felis.json', {
            'units_per_meter': 1, 'points': [{'id': 'one', 'markType': 1, 'x': 30, 'y': 40}]})
        self.write_json('cache/map_tiles/felis/meta.json', {
            'tile': 256, 'min_z': 0, 'max_z': 0, 'ext': 'png',
            'source_size': (self.root / 'assets/map/felis.png').stat().st_size,
            'source_mtime': round((self.root / 'assets/map/felis.png').stat().st_mtime, 3)})
        tile = self.root / 'cache/map_tiles/felis/0/0_0.png'
        tile.parent.mkdir(parents=True)
        tile.write_bytes(PNG)
        self.write_json('configs/server-contract.json', DEFAULTS)
        self.client, self.app, self.runtime = self.open_client()

    def write_json(self, relative, value):
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
        return target

    def open_client(self, readonly=True):
        runtime = MockRuntime(self.root)
        self.addCleanup(runtime.shutdown)
        app = create_app(runtime, self.root, token=TOKEN, readonly=readonly)
        api = app.state.api
        # 路由测试注入最小配置元数据，禁止预热导入真实任务、OCR 或输入通道。
        api._meta_task = SimpleNamespace(
            name='契约测试任务', description='仅测试配置接口',
            default_config=dict(DEFAULTS), config_description={}, config_type={},
            config=Config(str(self.root / 'configs/server-contract.json'), DEFAULTS))
        api._meta_ready.set()
        warmup = self.enterContext(patch.object(api, 'warmup_async'))
        client = self.enterContext(TestClient(app, base_url='http://127.0.0.1'))
        warmup.assert_called_once_with()
        return client, app, runtime

    def disk_snapshot(self):
        return {p.relative_to(self.root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
                for p in self.root.rglob('*') if p.is_file()}

    def config_values(self, client=None):
        response = (client or self.client).get('/api/config/schema')
        self.assertEqual(response.status_code, 200)
        schema = response.json()
        self.assertTrue(schema['ready'])
        return {item['key']: item['value']
                for category in schema['categories'] for item in category['items']}

    def route(self, rid='302', shift=0):
        return {'id': rid, 'name': f'测试航线 {rid}', 'waypoints': [
            {'id': f'{rid}_a', 'x': 10 + shift, 'y': 20, 'name': '起点',
             'must_reach': True, 'altitude_seconds': 1.5, 'ground_arrival': False, 'landing_seconds': 0.0},
            {'id': f'{rid}_b', 'x': 30 + shift, 'y': 40, 'name': '终点',
             'must_reach': False, 'altitude_seconds': -0.25, 'ground_arrival': True, 'landing_seconds': 2.5}]}

    def seed_routes(self, baseline=True):
        defaults = {rid: self.route(rid, shift) for rid, shift in (('201', -200), ('202', 0))}
        store = {'schema_version': 1, 'maps': {
            'felis': {'active_route_id': '201', 'routes': {**defaults, '301': self.route('301', 200)}},
            'other': {'active_route_id': '401', 'routes': {'401': self.route('401', 400)}}}}
        self.write_json('special_kibo_outputs/patrol_routes.json', store)
        if baseline:
            self.write_json('special_kibo_outputs/patrol_routes_baseline.json',
                            {'schema_version': 1, 'maps': {'felis': {'routes': defaults}}})
        return store

    def read_route_store(self):
        return json.loads((self.root / 'special_kibo_outputs/patrol_routes.json').read_text(encoding='utf-8'))

    def route_request(self, client, method, path, body=None):
        kwargs = {'headers': HEADERS}
        if body is not None:
            kwargs['json'] = body
        response = client.request(method, '/api/maps/felis/routes' + path, **kwargs)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()['ok'])
        return response.json()

    def test_health_and_initial_snapshot(self):
        health = self.client.get('/api/health')
        self.assertEqual(health.status_code, 200)
        self.assertEqual(self.app.version, '0.1.0 alpha')
        payload = health.json()
        identity = payload.pop('build')
        self.assertEqual(payload, {'ok': True, 'readonly': True, 'simulate': True, 'clients': 0, 'native_window': False})
        self.assertEqual(set(identity), {'kind', 'metadata_status', 'app_version', 'build_id', 'built_at', 'inputs_digest', 'frontend_digest'})
        self.assertEqual(identity['kind'], 'source')
        self.assertEqual(identity['metadata_status'], 'source')
        self.assertIsNone(identity['build_id'])
        self.assertNotIn(str(self.root), json.dumps(identity))
        snapshot = self.client.get('/api/snapshot')
        self.assertEqual(snapshot.status_code, 200)
        self.assertEqual(snapshot.json(), {'ok': True, 'snapshot': self.runtime.snapshot()})
        self.assertFalse(snapshot.json()['snapshot']['running'])

    def test_maps_use_temporary_geometry_and_counts(self):
        response = self.client.get('/api/maps')
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['ok'])
        maps = {m['id']: m for m in response.json()['maps']}
        self.assertEqual(set(maps), {'felis', 'other'})
        self.assertEqual(maps['felis'], {
            'id': 'felis', 'name': '契约测试地图', 'revision': str(self.app.state.api.map_revision), 'world_size': [4096, 4096],
            'units_per_meter': 1, 'spawns': 1, 'teleports': 1})

    def test_geometry_removes_local_paths_from_real_payload(self):
        raw = self.app.state.api.map_geometry('felis')['map']
        # 先证明底层数据确实含路径，避免空值使脱敏断言虚假通过。
        self.assertIn(str(self.root), raw['image_path'])
        self.assertTrue(raw['image'].startswith('file://'))
        self.assertIn(str(self.root), raw['image_version'][0])
        response = self.client.get('/api/maps/felis/geometry')
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body['ok'])
        self.assertEqual(body['map']['spawns'][0]['name'], '测试刷新点')
        for key in ('image', 'image_path', 'image_version'):
            self.assertNotIn(key, body['map'])
        # 对路径使用相同 JSON 转义，避免反斜杠差异掩盖 Windows 路径。
        serialized_root = json.dumps(str(self.root), ensure_ascii=False)[1:-1]
        self.assertNotIn(serialized_root, json.dumps(body, ensure_ascii=False))
        self.assertNotIn('file://', response.text)

    def ready_tiles(self, client=None, mid='felis'):
        client = client or self.client
        for _ in range(300):
            response = client.get(f'/api/maps/{mid}/tiles')
            self.assertEqual(response.status_code, 200)
            meta = response.json()
            if meta.get('state') != 'preparing':
                self.assertEqual(meta['state'], 'ready', meta)
                return meta
            time.sleep(.01)
        self.fail('显示准备超时')

    def test_tiles_metadata_reports_native_levels(self):
        before = self.disk_snapshot()
        meta = self.ready_tiles()
        self.assertTrue(meta['available'])
        self.assertEqual((meta['tile'], meta['min_z'], meta['max_z']), (512, 0, 0))
        self.assertEqual(meta['world_size'], [4096,4096])
        self.assertEqual(meta['revision'], str(self.app.state.api.map_revision))
        self.assertIn('display_revision', meta)
        self.assertEqual(self.disk_snapshot(), before)  # readonly不改旧256缓存。

    def test_tile_response_contains_bytes_type_and_cache_header(self):
        meta = self.ready_tiles()
        response = self.client.get('/api/maps/felis/tiles/0/0/0?v='+meta['display_revision'])
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content.startswith(b'\xff\xd8'))
        self.assertEqual(response.headers['content-type'], 'image/jpeg')
        self.assertEqual(response.headers['cache-control'], 'public, max-age=86400')
        self.assertEqual(self.client.get('/api/maps/felis/tiles/0/0/0?v=stale:0').status_code,404)

    def test_missing_tiles_and_unknown_maps_return_404(self):
        for url in ('/api/maps/felis/tiles/0/1/1', '/api/maps/felis/tiles/9/0/0',
                    '/api/maps/felis/tiles/-1/0/0', '/api/maps/unknown/tiles/0/0/0'):
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 404)
                self.assertIn('detail', response.json())
        for mid in ('other', 'unknown'):
            with self.subTest(mid=mid):
                response = self.client.get(f'/api/maps/{mid}/tiles')
                self.assertEqual(response.status_code, 200)
                meta = response.json()
                self.assertTrue(meta['ok'])
                self.assertEqual(meta['mid'], mid)
                if mid == 'unknown':
                    self.assertFalse(meta['available'])
                    self.assertEqual(meta['state'], 'unavailable')
                else:
                    self.assertIn(meta['state'], ('preparing','ready'))
        # 缺旧cache的合法本地图现在自动准备，而不是永久不可用。
        self.assertTrue(self.ready_tiles(mid='other')['available'])

    def test_writes_require_valid_header_token(self):
        before = self.disk_snapshot()
        requests = [('/api/native/window/close', {}), ('/api/engine/start', {}), ('/api/config', {'key': '地图', 'value': '改写'}),
                    ('/api/config/reset', {}), ('/api/appearance', {'theme': 'light'}),
                    ('/api/maps/felis/dismiss', {'refs': []})]
        for path, body in requests:
            for headers in ({}, {'X-Kibo-Token': ''}, {'X-Kibo-Token': 'wrong-token'}):
                with self.subTest(path=path, headers=headers):
                    response = self.client.post(path, json=body, headers=headers)
                    self.assertEqual(response.status_code, 401)
                    self.assertEqual(response.json(), {'ok': False, 'error': 'missing or invalid token'})
        # URL 中的令牌只供 WebSocket 使用，不能绕过 HTTP 写请求的请求头校验。
        self.assertEqual(self.client.post(f'/api/engine/start?t={TOKEN}').status_code, 401)
        self.assertFalse(self.runtime.snapshot()['enabled'])
        self.assertEqual(self.config_values(), DEFAULTS)
        self.assertEqual(self.disk_snapshot(), before)

    def test_forged_host_is_rejected_even_with_valid_token(self):
        for host in ('attacker.example:8765', '127.0.0.1.attacker.example', 'testserver'):
            for method, path in (('GET', '/api/health'), ('POST', '/api/engine/start')):
                with self.subTest(host=host, method=method):
                    response = self.client.request(method, path, headers={**HEADERS, 'Host': host})
                    self.assertEqual(response.status_code, 403)
                    self.assertEqual(response.json(), {'ok': False, 'error': 'forbidden host'})
        self.assertFalse(self.runtime.snapshot()['enabled'])

    def test_loopback_hosts_with_ports_are_accepted(self):
        for host in ('127.0.0.1:8765', 'localhost:8765'):
            with self.subTest(host=host):
                self.assertEqual(self.client.get('/api/health', headers={'Host': host}).status_code, 200)

    def test_engine_start_pause_resume_stop_uses_mock_only(self):
        for action, running, paused in (('start', True, False), ('pause', False, True),
                                        ('resume', True, False), ('stop', False, False)):
            with self.subTest(action=action):
                response = self.client.post(f'/api/engine/{action}', headers=HEADERS)
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertTrue(body['ok'])
                self.assertEqual(body['action'], action)
                self.assertEqual(body['snapshot']['running'], running)
                self.assertEqual(body['snapshot']['paused'], paused)
        self.assertIsNone(self.runtime._thread)
        self.assertIsNone(self.runtime.task)

    def test_unknown_engine_action_is_rejected(self):
        response = self.client.post('/api/engine/unknown', headers=HEADERS)
        self.assertEqual(response.status_code, 400)
        self.assertIn('unknown action', response.json()['detail'])
        self.assertFalse(self.runtime.snapshot()['enabled'])

    def test_config_schema_exposes_metadata_and_defaults(self):
        response = self.client.get('/api/config/schema')
        schema = response.json()
        self.assertTrue(schema['readonly'])
        self.assertEqual(schema['task_name'], '契约测试任务')
        self.assertEqual(self.config_values(), DEFAULTS)
        items = {i['key']: i for c in schema['categories'] for i in c['items']}
        self.assertEqual(items['飞行速度(单位)']['type'], 'float')
        self.assertEqual(items['飞行速度(单位)']['default'], 12.0)
        self.assertTrue(all(item['applicability']['basis'] == 'configuration' and
                            item['applicability']['runtime_verified'] is False for item in items.values()))
        self.assertEqual(items['输出坐标清单']['applicability']['status'], 'compatibility')

    def test_config_applicability_tracks_consumers_without_changing_values(self):
        from skibo.server.api import Api
        from src import experiment_registry as registry
        from src.autopilot import SCHEME_AA, SCHEME_DEFAULT, SCHEME_CONFIG_KEY
        camera = {SCHEME_CONFIG_KEY: SCHEME_AA, '巡航控制方式': '转镜头 + W（实验）',
                  '发现识别方式': 'existing'}
        wasd = {**camera, SCHEME_CONFIG_KEY: SCHEME_DEFAULT, '巡航控制方式': '固定镜头 WASD'}
        before = copy.deepcopy(camera)
        project = Api._config_applicability
        self.assertTrue(project('镜头灵敏度在线标定', camera)['effective'])
        self.assertFalse(project('镜头灵敏度在线标定', wasd)['effective'])
        self.assertTrue(project('巡航测试按键时长(秒)', wasd)['effective'])
        self.assertFalse(project('_速度增益(实测)', camera)['effective'])
        self.assertTrue(project('小地图朝向算法', camera)['effective'])
        self.assertFalse(project('小地图朝向算法', wasd)['effective'])
        for key in ('小地图可信分数', '小地图警戒分数', '冲刺加速', 'B转身点按时长倍率'):
            self.assertEqual(project(key, camera)['status'], 'compatibility')
            self.assertFalse(project(key, camera)['effective'])
        self.assertFalse(project(registry.INTAKE_KEY, camera)['effective'])
        model = {**camera, '发现识别方式': 'shadow', registry.ICON_TRACKING_KEY: 'legacy',
                 registry.SITE_BINDING_KEY: 'legacy'}
        self.assertTrue(project(registry.INTAKE_KEY, model)['effective'])
        self.assertFalse(project(registry.LOCALIZER_KEY, camera)['effective'])
        self.assertTrue(project(registry.LOCALIZER_KEY, {**camera, registry.LOCALIZER_KEY: 'patch'})['effective'])
        self.assertTrue(project('起飞方式', {**camera, '起飞方式': '长按空格'})['effective'])
        unknown = project('未来未知参数', camera)
        self.assertEqual(unknown['status'], 'unknown')
        self.assertIsNone(unknown['effective'])
        blocked = project('起飞方式', {**camera, '后台运行（实验）': True})
        self.assertFalse(blocked['effective'])
        self.assertTrue(blocked['context_reason'])
        self.assertEqual(camera, before)

        # 固定到真实分派源码：SIFT不采用旧NCC阈值，TP门面有独立消费者。
        import ast
        source = (Path(__file__).resolve().parents[1] / 'src/tasks/onetime/special_kibo_scan_task.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        task = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'SpecialKiboScanTask')
        methods = {node.name: node for node in task.body if isinstance(node, ast.FunctionDef)}
        policy = ast.get_source_segment(source, methods['_patrol_strategy_config'])
        self.assertIn('trusted = watch = None', policy)
        self.assertIn('_patrol_wasd_b_selected', policy)
        heading = ast.get_source_segment(source, methods['_minimap_heading_from_frame'])
        self.assertIn('_patrol_wasd_b_arrow', heading)
        self.assertIn('_patrol_heading_reader', heading)
        runner = (Path(__file__).resolve().parents[1] / 'src/autopilot/runner.py').read_text(encoding='utf-8')
        self.assertNotIn('小地图可信分数', runner)
        self.assertNotIn('小地图警戒分数', runner)
        self.assertIn('self.settled_course_enabled = False', runner)

    def test_dict_config_is_json_typed_and_rejects_non_objects(self):
        task = self.app.state.api._meta_task
        task.default_config['TP落地朝向覆盖'] = {}
        items = {i['key']: i for c in self.client.get('/api/config/schema').json()['categories'] for i in c['items']}
        self.assertEqual(items['TP落地朝向覆盖']['type'], 'json')
        self.assertEqual(items['TP落地朝向覆盖']['value'], {})
        # 旧文本框会把 {} 写成 "[object Object]"；字符串/数组都必须拒绝。
        for bad in ('[object Object]', [], None):
            response = self.client.post('/api/config', headers=HEADERS, json={'key': 'TP落地朝向覆盖', 'value': bad})
            self.assertFalse(response.json()['ok'], bad)
            self.assertIn('JSON对象', response.json()['error'])
        table = {'felis': {'160.3,-83.2': 260.0}}
        response = self.client.post('/api/config', headers=HEADERS, json={'key': 'TP落地朝向覆盖', 'value': table})
        self.assertEqual(response.json()['value'], table)
        self.assertEqual(self.config_values()['TP落地朝向覆盖'], table)

    def test_readonly_config_set_and_reset_never_write_disk(self):
        before = self.disk_snapshot()
        response = self.client.post('/api/config', headers=HEADERS,
                                    json={'key': '飞行速度(单位)', 'value': 25.0})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            'ok': True, 'readonly': True, 'key': '飞行速度(单位)', 'value': 25.0})
        self.assertEqual(self.config_values()['飞行速度(单位)'], 25.0)
        response = self.client.post('/api/config/reset', headers=HEADERS, json={'key': '飞行速度(单位)'})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['ok'])
        self.assertEqual(self.config_values(), DEFAULTS)
        changed = self.client.post('/api/config', headers=HEADERS, json={'key': '地图', 'value': '无瓦片地图'})
        self.assertEqual(changed.status_code, 200)
        self.assertTrue(changed.json()['ok'])
        self.assertEqual(self.config_values()['地图'], '无瓦片地图')
        response = self.client.post('/api/config/reset', headers=HEADERS, json={})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['ok'])
        self.assertEqual(self.config_values(), DEFAULTS)
        self.assertEqual(dict(self.app.state.api._meta_task.config), DEFAULTS)
        self.assertEqual(self.disk_snapshot(), before)

    def test_capture_backend_accepts_only_exact_strings_and_persists_raw_values(self):
        for readonly in (True, False):
            client, app, _runtime = self.open_client(readonly=readonly)
            before = self.disk_snapshot()
            original = dict(app.state.api._meta_task.config)
            for invalid in (None, True, False, 0, 1, [], {}, '', 'WGC', 'BitBlt', ' wgc', 'wgc ', 'auto', 'gdi'):
                with self.subTest(readonly=readonly, value=invalid):
                    response = client.post('/api/config', headers=HEADERS,
                                           json={'key': '截图后端', 'value': invalid})
                    self.assertFalse(response.json()['ok'])
                    self.assertIn('bitblt或wgc', response.json()['error'])
                    self.assertEqual(dict(app.state.api._meta_task.config), original)
                    self.assertEqual(self.disk_snapshot(), before)
            for value in ('wgc', 'bitblt'):
                result = client.post('/api/config', headers=HEADERS,
                                     json={'key': '截图后端', 'value': value}).json()
                self.assertTrue(result['ok'], result)
                self.assertEqual(result['value'], value)
                self.assertEqual(self.config_values(client)['截图后端'], value)
                if readonly:
                    self.assertEqual(self.disk_snapshot(), before)
                else:
                    saved = json.loads((self.root / 'configs/server-contract.json').read_text(encoding='utf-8'))
                    self.assertEqual(saved['截图后端'], value)

    def test_readonly_capture_reset_overrides_saved_wgc_for_single_and_all(self):
        self.write_json('configs/server-contract.json', {**DEFAULTS, '截图后端': 'wgc'})
        client, app, _runtime = self.open_client(readonly=True)
        before = self.disk_snapshot()
        self.assertEqual(self.config_values(client)['截图后端'], 'wgc')
        for body in ({'key': '截图后端'}, {}):
            self.assertTrue(client.post('/api/config', headers=HEADERS,
                json={'key': '截图后端', 'value': 'wgc'}).json()['ok'])
            result = client.post('/api/config/reset', headers=HEADERS, json=body).json()
            self.assertTrue(result['ok'], result)
            self.assertEqual(self.config_values(client)['截图后端'], 'bitblt')
            self.assertEqual(app.state.api._meta_task.config['截图后端'], 'wgc')
            self.assertEqual(self.disk_snapshot(), before)

    def test_capture_change_and_reset_recheck_state_inside_write_lock(self):
        for readonly in (True, False):
            client, app, runtime = self.open_client(readonly=readonly)
            for active in ('enabled', 'running', 'paused', 'preparing'):
                for path, body in (('/api/config', {'key': '截图后端', 'value': 'wgc'}),
                                   ('/api/config/reset', {'key': '截图后端'}),
                                   ('/api/config/reset', {})):
                    before = self.disk_snapshot()
                    original = dict(app.state.api._meta_task.config)
                    overrides = dict(app.state.api._override)
                    with self.subTest(readonly=readonly, active=active, path=path), \
                         patch.object(runtime, 'snapshot', side_effect=[{}, {active: True}]):
                        result = client.post(path, headers=HEADERS, json=body).json()
                        self.assertFalse(result['ok'], result)
                        self.assertIn('停止后', result['error'])
                    self.assertEqual(dict(app.state.api._meta_task.config), original)
                    self.assertEqual(app.state.api._override, overrides)
                    self.assertEqual(self.disk_snapshot(), before)

    def test_writable_config_set_and_reset_persist_only_in_temp_root(self):
        client, _app, runtime = self.open_client(readonly=False)
        config_path = self.root / 'configs/server-contract.json'
        self.assertFalse(client.get('/api/health').json()['readonly'])
        response = client.post('/api/config', headers=HEADERS,
                               json={'key': '飞行速度(单位)', 'value': 25.0})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            'ok': True, 'readonly': False, 'key': '飞行速度(单位)', 'value': 25.0})
        self.assertEqual(json.loads(config_path.read_text(encoding='utf-8'))['飞行速度(单位)'], 25.0)
        response = client.post('/api/config/reset', headers=HEADERS, json={'key': '飞行速度(单位)'})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['ok'])
        self.assertEqual(json.loads(config_path.read_text(encoding='utf-8')), DEFAULTS)
        for key, value in (('地图', '无瓦片地图'), ('输出坐标清单', False)):
            changed = client.post('/api/config', headers=HEADERS, json={'key': key, 'value': value})
            self.assertEqual(changed.status_code, 200)
            self.assertTrue(changed.json()['ok'])
        self.assertEqual(self.config_values(client), {**DEFAULTS, '地图': '无瓦片地图', '输出坐标清单': False})
        response = client.post('/api/config/reset', headers=HEADERS, json={})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['ok'])
        self.assertEqual(self.config_values(client), DEFAULTS)
        self.assertEqual(json.loads(config_path.read_text(encoding='utf-8')), DEFAULTS)
        self.assertIsNone(runtime.task)

    def test_active_runtime_rejects_config_set_and_reset_without_writes(self):
        for readonly in (True, False):
            client, app, runtime = self.open_client(readonly=readonly)
            before = self.disk_snapshot()
            original = self.config_values(client)
            for key in ('enabled', 'running', 'paused', 'preparing'):
                state = {'enabled': False, 'running': False, 'paused': False, 'preparing': False, key: True}
                with self.subTest(readonly=readonly, state=key), patch.object(runtime, 'snapshot', return_value=state):
                    for path, body in (('/api/config', {'key': '地图', 'value': '不应写入'}),
                                       ('/api/config/reset', {'key': '地图'}), ('/api/config/reset', {})):
                        response = client.post(path, headers=HEADERS, json=body)
                        self.assertEqual(response.status_code, 200)
                        self.assertFalse(response.json()['ok'])
                        self.assertIn('停止后', response.json()['error'])
                    self.assertEqual(self.config_values(client), original)
                    self.assertEqual(app.state.api._override, {})
                    self.assertEqual(self.disk_snapshot(), before)

    def test_unknown_runtime_state_rejects_config_change_without_writes(self):
        before = self.disk_snapshot()
        with patch.object(self.runtime, 'snapshot', side_effect=RuntimeError('状态不可用')):
            response = self.client.post('/api/config', headers=HEADERS, json={'key': '地图', 'value': '不应写入'})
        self.assertFalse(response.json()['ok'])
        self.assertIn('无法确认任务状态', response.json()['error'])
        self.assertEqual(self.disk_snapshot(), before)

    def enable_route_config(self, app):
        task = app.state.api._meta_task
        task.default_config['巡航航线'] = []
        task.config_type['巡航航线'] = {'type': 'multi_selection', 'options': ['旧的静态选项']}
        return task

    def route_config(self, client):
        schema = client.get('/api/config/schema').json()
        item = next(i for c in schema['categories'] for i in c['items'] if i['key'] == '巡航航线')
        return schema, item

    def test_route_options_follow_current_map_and_saved_routes(self):
        self.seed_routes()
        client, app, _ = self.open_client(readonly=False)
        task = self.enable_route_config(app)
        schema, item = self.route_config(client)
        self.assertEqual(schema['map_id'], 'felis')
        self.assertEqual(set(item['options']), {'201', '202', '301'})
        self.assertEqual(task.config_type['巡航航线']['options'], ['旧的静态选项'])
        self.route_request(client, 'POST', '', {'route': self.route('custom-new')})
        self.assertIn('custom-new', self.route_config(client)[1]['options'])
        chosen = client.post('/api/config', headers=HEADERS, json={'key': '巡航航线', 'value': ['custom-new']})
        self.assertTrue(chosen.json()['ok'])
        self.route_request(client, 'DELETE', '/custom-new')
        schema, item = self.route_config(client)
        self.assertNotIn('custom-new', item['options'])
        self.assertEqual(item['value'], ['custom-new'])  # 不静默丢弃用户选择，界面提示重新选择。
        self.assertTrue(client.post('/api/config', headers=HEADERS, json={'key': '巡航航线', 'value': []}).json()['ok'])

    def test_map_switch_keeps_selections_per_map_in_readonly_session(self):
        self.seed_routes()
        self.enable_route_config(self.app)
        before = self.disk_snapshot()
        for key, value in [('巡航航线', ['201']), ('地图', 'other'), ('巡航航线', ['401']), ('地图', 'felis')]:
            result = self.client.post('/api/config', headers=HEADERS, json={'key': key, 'value': value}).json()
            self.assertTrue(result['ok'], result)
            if key == '地图':
                self.assertEqual(result['schema']['map_id'], value)
        self.assertEqual(self.route_config(self.client)[1]['value'], ['201'])
        result = self.client.post('/api/config', headers=HEADERS, json={'key': '地图', 'value': 'other'}).json()
        self.assertEqual(result['schema']['map_id'], 'other')
        self.assertEqual(set(self.route_config(self.client)[1]['options']), {'401'})
        self.assertEqual(self.route_config(self.client)[1]['value'], ['401'])
        self.assertEqual(self.disk_snapshot(), before)

    def test_map_switch_save_failure_rolls_back_context_and_selection(self):
        self.seed_routes()
        client, app, _ = self.open_client(readonly=False)
        task = self.enable_route_config(app)
        client.post('/api/config', headers=HEADERS, json={'key': '巡航航线', 'value': ['201']})
        before = self.disk_snapshot()
        with patch.object(task.config, 'save', side_effect=OSError('模拟写入失败')):
            result = client.post('/api/config', headers=HEADERS, json={'key': '地图', 'value': 'other'}).json()
        self.assertFalse(result['ok'])
        schema, item = self.route_config(client)
        self.assertEqual(schema['map_id'], 'felis')
        self.assertEqual(item['value'], ['201'])
        self.assertEqual(app.state.api._route_selections, {})
        self.assertEqual(self.disk_snapshot(), before)

    def test_map_and_route_config_reject_unknown_context_without_writes(self):
        self.seed_routes()
        self.enable_route_config(self.app)
        before = self.disk_snapshot()
        for key, value in [('地图', '不存在'), ('地图', {}), ('巡航航线', ['401']), ('巡航航线', '201')]:
            result = self.client.post('/api/config', headers=HEADERS, json={'key': key, 'value': value}).json()
            self.assertFalse(result['ok'], result)
        self.assertEqual(self.disk_snapshot(), before)

    def test_invalid_config_bodies_return_422(self):
        for path, body in (('/api/config', {'value': 3}), ('/api/config/reset', {'key': {}})):
            with self.subTest(path=path):
                response = self.client.post(path, headers=HEADERS, json=body)
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.config_values(), DEFAULTS)

    def test_websocket_first_frame_is_state_and_subscription_is_released(self):
        with self.client.websocket_connect(f'ws://127.0.0.1/api/ws?t={TOKEN}') as ws:
            self.assertEqual(ws.receive_json(), {'type': 'state', 'data': self.runtime.snapshot()})
            self.assertEqual(self.client.get('/api/health').json()['clients'], 1)
        self.assertEqual(self.client.get('/api/health').json()['clients'], 0)

    def test_websocket_requires_valid_query_token(self):
        for suffix in ('', '?t=', '?t=wrong-token'):
            with self.subTest(suffix=suffix):
                with self.assertRaises(WebSocketDisconnect) as error:
                    with self.client.websocket_connect('ws://127.0.0.1/api/ws' + suffix, headers=HEADERS):
                        self.fail('无效令牌不应建立连接')
                self.assertEqual(error.exception.code, 4401)
        self.assertEqual(self.app.state.hub.clients, 0)

    def test_websocket_rejects_forged_host(self):
        with self.assertRaises(WebSocketDisconnect) as error:
            with self.client.websocket_connect(f'ws://127.0.0.1/api/ws?t={TOKEN}', headers={'Host': 'attacker.example'}):
                self.fail('伪造 Host 不应建立连接')
        self.assertEqual(error.exception.code, 4401)
        self.assertEqual(self.app.state.hub.clients, 0)

    def test_websocket_receives_engine_state_change(self):
        with self.client.websocket_connect(f'ws://127.0.0.1/api/ws?t={TOKEN}') as ws:
            self.assertEqual(ws.receive_json()['type'], 'state')
            response = self.client.post('/api/engine/start', headers=HEADERS)
            self.assertEqual(response.status_code, 200)
            event = ws.receive_json()
            self.assertEqual(event['type'], 'state')
            self.assertTrue(event['data']['running'])
            self.assertEqual(self.client.post('/api/engine/stop', headers=HEADERS).status_code, 200)

    def test_routes_save_update_activate_delete_and_reload(self):
        initial = self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        route = self.route()
        result = self.route_request(client, 'POST', '', {'route': route})
        self.assertFalse(result['readonly'])
        self.assertEqual(result['route_store']['active_route_id'], '201')
        saved = next(r for r in result['route_store']['routes'] if r['id'] == route['id'])
        self.assertEqual(saved, {**route, 'is_default': False})
        self.assertNotIn('corridor', result['route_store'])
        self.assertNotIn(str(self.root), json.dumps(result, ensure_ascii=False))
        route['name'] = '修改后的自定义航线'
        route['waypoints'][0]['x'] = 50
        self.route_request(client, 'POST', '', {'route': route})
        self.assertEqual(self.read_route_store()['maps']['felis']['routes'][route['id']], route)
        active = self.route_request(client, 'POST', f"/{route['id']}/activate")
        self.assertEqual(active['route_store']['active_route_id'], route['id'])
        # 新建独立 Api / ViewerData 后仍可读回，证明不是只改内存。
        reloaded, _app, _runtime = self.open_client(readonly=False)
        self.assertEqual(reloaded.get('/api/maps/felis/routes').json()['route_store'], active['route_store'])
        deleted = self.route_request(client, 'DELETE', f"/{route['id']}")
        self.assertIsNone(deleted['route_store']['active_route_id'])
        self.assertNotIn(route['id'], self.read_route_store()['maps']['felis']['routes'])
        self.assertEqual(self.read_route_store()['maps']['other'], initial['maps']['other'])

    def test_routes_bare_save_can_explicitly_activate(self):
        self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        route = self.route()
        result = self.route_request(client, 'POST', '', {**route, 'activate': True})
        self.assertEqual(result['route_store']['active_route_id'], route['id'])
        self.assertEqual(self.read_route_store()['maps']['felis']['routes'][route['id']], route)

    def test_routes_reset_one_and_all_preserves_customs_and_other_maps(self):
        initial = self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        for rid in ('201', '202'):
            changed = {**initial['maps']['felis']['routes'][rid], 'name': '已编辑默认航线'}
            self.route_request(client, 'POST', '', {'route': changed})
        self.route_request(client, 'POST', '/reset', {'route_id': '201'})
        current = self.read_route_store()['maps']['felis']['routes']
        self.assertEqual(current['201'], initial['maps']['felis']['routes']['201'])
        self.assertEqual(current['202']['name'], '已编辑默认航线')
        self.route_request(client, 'POST', '/301/activate')
        result = self.route_request(client, 'POST', '/reset', {'route_id': None})
        self.assertEqual(result['route_store']['active_route_id'], '301')
        self.assertEqual(self.read_route_store()['maps'], {
            **initial['maps'], 'felis': {**initial['maps']['felis'], 'active_route_id': '301'}})
        # JSON null 也表示恢复本图的全部默认航线。
        response = client.post('/api/maps/felis/routes/reset', content='null', headers={**HEADERS, 'Content-Type': 'application/json'})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['ok'])

    def test_routes_protect_defaults_and_reject_missing_route_ids(self):
        self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        before = self.disk_snapshot()
        for method, path, body in (
                ('DELETE', '/201', None), ('DELETE', '/missing', None),
                ('POST', '/missing/activate', None), ('POST', '/reset', {'route_id': '301'})):
            with self.subTest(method=method, path=path):
                kwargs = {'json': body} if body is not None else {}
                response = client.request(method, '/api/maps/felis/routes' + path, headers=HEADERS, **kwargs)
                self.assertEqual(response.status_code, 400)
                self.assertIn('detail', response.json())
        self.assertEqual(self.disk_snapshot(), before)

    def seed_generation_points(self):
        self.write_json('assets/map/patrol_points_felis.json', {
            'schema_version': 1, 'map_id': 'felis', 'coordinate_units': 'map',
            'category_names': {'1': '奇波-完全体'},
            'points': [{'id':'one','markType':1,'x':400,'y':0}, {'id':'two','markType':1,'x':700,'y':0}],
            'excluded': []})

    def test_generated_candidates_are_readonly_tp_rooted_and_do_not_replace_library(self):
        self.seed_routes();self.seed_generation_points()
        self.client.post('/api/config', headers=HEADERS, json={'key':'米↔单位换算','value':1})
        before=self.disk_snapshot()
        response=self.client.post('/api/maps/felis/routes/generate', headers=HEADERS, json={'scope':'all'})
        self.assertEqual(response.status_code,200,response.text)
        result=response.json()
        self.assertTrue(result['routes'])
        self.assertTrue(result['readonly'])
        self.assertEqual(result['units_per_meter'],1)
        self.assertEqual(result['requested_count'],2)
        for route in result['routes']:
            self.assertTrue(route['id'].startswith('custom-'))
            self.assertEqual((route['waypoints'][0]['x'],route['waypoints'][0]['y']),(10,20))
            self.assertNotIn(route['id'],self.read_route_store()['maps']['felis']['routes'])
        self.assertEqual(self.disk_snapshot(),before)

    def test_pending_generator_uses_current_map_visits_and_invalid_scope_fails(self):
        self.seed_routes();self.seed_generation_points()
        viewer=self.app.state.api._vd()
        with patch.object(viewer,'state',return_value={'visited':{'1:one':True}}):
            result=self.client.post('/api/maps/felis/routes/generate',headers=HEADERS,json={'scope':'pending'}).json()
        self.assertEqual(result['requested_count'],1)
        self.assertEqual(self.client.post('/api/maps/felis/routes/generate',headers=HEADERS,json={'scope':'invalid'}).status_code,400)
        self.assertEqual(self.client.post('/api/maps/felis/routes/generate',json={}).status_code,401)

    def test_report_plan_copy_uses_snapshot_preserves_flags_and_never_writes(self):
        self.seed_routes()
        self.write_json('checkpoints/short_full_patrol/snapshot/summary.json',{'map_id':'felis','planned_routes':[
            {'route_id':'201','name':'原计划','waypoints':[[100,200],{'x':300,'y':400,'must_reach':True,'ground_arrival':True,'altitude_seconds':1.5}]}]})
        before=self.disk_snapshot()
        result=self.client.post('/api/maps/felis/routes/from-report',headers=HEADERS,json={'run_id':'snapshot','route_id':'201'})
        self.assertEqual(result.status_code,200,result.text)
        route=result.json()['route']
        self.assertNotEqual(route['id'],'201')
        self.assertEqual(route['waypoints'][0]['x'],100)
        self.assertTrue(route['waypoints'][1]['ground_arrival'])
        self.assertTrue(route['waypoints'][1]['must_reach'])
        self.assertEqual(route['waypoints'][1]['altitude_seconds'],1.5)
        self.assertEqual(self.disk_snapshot(),before)

    def test_report_copy_rejects_fallback_cross_map_and_corrupt_coordinates(self):
        self.seed_routes()
        cases={'fallback':{'map_id':'felis','planned_route':[{'route_id':'201','waypoints':2}]},
               'foreign':{'map_id':'other','planned_routes':[self.route('201')]},
               'conflicting-map':{'map_id':'other','planned_routes':[self.route('201')],'observations':[{'measurement':{'context':{'map_id':'felis'}}}]},
               'broken-direct':{'map_id':'felis','task_config':{'selected_routes':['201']},'planned_route':[[1,2],None,[3,4]]},
               'broken':{'map_id':'felis','planned_routes':[{'route_id':'201','waypoints':[[1,2],{'x':'bad','y':4},[3,4]]}]}}
        for run,report in cases.items():self.write_json(f'checkpoints/short_full_patrol/{run}/summary.json',report)
        before=self.disk_snapshot()
        for run in [*cases,'../foreign']:
            response=self.client.post('/api/maps/felis/routes/from-report',headers=HEADERS,json={'run_id':run,'route_id':'201'})
            self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(self.disk_snapshot(),before)

    def test_generation_without_catalog_or_tp_never_fakes_a_saved_route(self):
        self.seed_routes()
        (self.root/'assets/map/patrol_points_felis.json').unlink()
        self.assertEqual(self.client.post('/api/maps/felis/routes/generate',headers=HEADERS,json={}).status_code,400)
        self.seed_generation_points()
        path=self.root/'assets/map/felis.json';data=json.loads(path.read_text(encoding='utf-8'));data['teleports']=[];self.write_json('assets/map/felis.json',data)
        self.app.state.api._vd().reload_maps()
        before=self.disk_snapshot()
        result=self.client.post('/api/maps/felis/routes/generate',headers=HEADERS,json={}).json()
        self.assertEqual(result['routes'],[])
        self.assertEqual(len(result['deferred_ids']),2)
        self.assertEqual(self.disk_snapshot(),before)

    def map_files(self, name='new-map', color=(20, 30, 180)):
        from PIL import Image
        buffer = io.BytesIO()
        Image.new('RGB', (8, 8), color).save(buffer, 'PNG')
        document = {'name': '新导入地图', 'world_size': [100, 100], 'base_image': f'{name}.png',
                    'boundary': [[-40, -40], [40, -40], [40, 40], [-40, 40]]}
        return [{'name': f'{name}.json', 'content': base64.b64encode(json.dumps(document).encode()).decode()},
                {'name': f'{name}.png', 'content': base64.b64encode(buffer.getvalue()).decode()}]

    def test_map_import_preview_readonly_and_commit_never_write(self):
        before = self.disk_snapshot()
        files = self.map_files()
        preview = self.client.post('/api/maps/import', headers=HEADERS, json={'files': files}).json()
        self.assertTrue(preview['ok'], preview)
        self.assertTrue(preview['readonly'])
        self.assertEqual(preview['planned_maps'][0]['id'], 'new-map')
        with patch.object(self.app.state.api, '_vd', side_effect=AssertionError('只读提交不能构造数据层')):
            result = self.client.post('/api/maps/import', headers=HEADERS, json={'files': files, 'preview': False}).json()
        self.assertTrue(result['readonly'])
        self.assertEqual(result['copied'], [])
        self.assertEqual(self.disk_snapshot(), before)

    def test_map_import_commits_then_reloads_schema_and_geometry(self):
        client, _app, _runtime = self.open_client(readonly=False)
        registry = SimpleNamespace(directory=self.root / 'assets/map', reload=Mock())
        _app.state.api._meta_task._registry = registry
        files = self.map_files()
        preview = client.post('/api/maps/import', headers=HEADERS, json={'files': files}).json()
        result = client.post('/api/maps/import', headers=HEADERS,
                             json={'files': files, 'preview': False, 'revision': preview['plan_revision']}).json()
        self.assertTrue(result['ok'], result)
        self.assertEqual(set(result['copied']), {'new-map.json', 'new-map.png'})
        registry.reload.assert_called_once_with()
        self.assertIn('new-map', [m['id'] for m in result['maps']])
        schema = client.get('/api/config/schema').json()
        item = next(i for c in schema['categories'] for i in c['items'] if i['key'] == '地图')
        self.assertIn('新导入地图', item['options'])
        geometry = client.get('/api/maps/new-map/geometry').json()['map']
        self.assertEqual(geometry['world_size'], [100, 100])
        self.assertTrue(geometry['image_available'])
        self.assertNotIn('image_path', geometry)
        self.assertEqual(self.config_values(client)['地图'], DEFAULTS['地图'])

    def test_map_reload_is_readonly_and_exposes_invalid_definitions(self):
        self.write_json('assets/map/third.json', {'name': '重扫新地图', 'world_size': [200, 200],
                       'boundary': [[-50,-50],[50,-50],[50,50],[-50,50]]})
        (self.root / 'assets/map/bad.json').write_text('{bad', encoding='utf-8')
        before = self.disk_snapshot()
        old_revision = self.client.get('/api/maps/felis/geometry').json()['map']['revision']
        result = self.client.post('/api/maps/reload', headers=HEADERS).json()
        self.assertTrue(result['ok'], result)
        self.assertIn('third', [m['id'] for m in result['maps']])
        self.assertIn('bad.json', [item['file'] for item in result['issues']])
        self.assertNotEqual(result['map_revision'], old_revision)
        self.assertEqual(self.disk_snapshot(), before)

    def test_map_image_readonly_never_creates_cache(self):
        before = self.disk_snapshot()
        response = self.client.get('/api/maps/felis/image?w=400')
        self.assertEqual(response.status_code, 200, response.text[:100] if response.status_code != 200 else '')
        self.assertEqual(response.headers['content-type'], 'image/jpeg')
        self.assertEqual(self.disk_snapshot(), before)
        self.assertFalse((self.root / 'cache/webui').exists())

    def test_map_replace_bypasses_stale_tiles_and_thumbnail(self):
        client, _app, _runtime = self.open_client(readonly=False)
        old_tiles = self.ready_tiles(client)
        self.assertTrue(old_tiles['available'])
        old_image = client.get('/api/maps/felis/image').content
        cache = self.root / 'cache/map_tiles/felis/meta.json'
        old_cache = cache.read_bytes()
        files = [self.map_files(name='felis')[1]]
        preview = client.post('/api/maps/import', headers=HEADERS, json={'files': files}).json()
        self.assertTrue(preview['ok'], preview)
        self.assertIn('felis.png', preview['conflicts'])
        result = client.post('/api/maps/import', headers=HEADERS,
                             json={'files': files, 'preview': False, 'replace': True, 'revision': preview['plan_revision']}).json()
        self.assertTrue(result['ok'], result)
        new_tiles = self.ready_tiles(client)
        self.assertNotEqual(new_tiles['fingerprint'], old_tiles['fingerprint'])
        self.assertEqual(client.get('/api/maps/felis/tiles/0/0/0?v='+old_tiles['display_revision']).status_code,404)
        self.assertNotEqual(client.get('/api/maps/felis/image').content, old_image)
        self.assertEqual(cache.read_bytes(), old_cache)

    def test_map_import_auth_limits_and_active_guard(self):
        files = self.map_files()
        self.assertEqual(self.client.post('/api/maps/import', json={'files': files}).status_code, 401)
        self.assertEqual(self.client.post('/api/maps/reload').status_code, 401)
        self.assertEqual(self.client.post('/api/maps/import', headers={**HEADERS,'Host':'evil.example'}, json={}).status_code, 403)
        with patch('skibo.server.app.MAX_MAP_REQUEST', 10):
            self.assertEqual(self.client.post('/api/maps/import', headers=HEADERS, content=b'x'*20).status_code, 413)
        client, _app, runtime = self.open_client(readonly=False)
        before = self.disk_snapshot()
        with patch.object(runtime, 'snapshot', return_value={'enabled': True}):
            self.assertFalse(client.post('/api/maps/reload', headers=HEADERS).json()['ok'])
            self.assertFalse(client.post('/api/maps/import', headers=HEADERS, json={'files': files, 'preview': False}).json()['ok'])
        self.assertEqual(self.disk_snapshot(), before)

    def test_open_output_is_fixed_authenticated_and_readonly_safe(self):
        with patch('skibo.server.api.os.startfile', create=True) as opener:
            self.assertEqual(self.client.post('/api/native/open-output').status_code, 401)
            readonly = self.client.post('/api/native/open-output', headers=HEADERS)
            self.assertTrue(readonly.json()['readonly'])
            opener.assert_not_called()
            client, _app, _runtime = self.open_client(readonly=False)
            target = self.root / 'special_kibo_outputs'
            target.mkdir(exist_ok=True)
            result = client.post('/api/native/open-output', headers=HEADERS, json={'path': 'C:/should-not-open'})
            self.assertTrue(result.json()['ok'])
            opener.assert_called_once_with(str(target.resolve()))
            self.assertEqual(client.get('/api/native/open-output').status_code, 405)

    def test_discovery_batch_hide_restore_preserves_raw_and_other_map(self):
        for mid in ('felis', 'other'):
            self.write_json(f'checkpoints/short_full_patrol/discovery-{mid}/summary.json', {'map_id': mid, 'status': 'test'})
            self.write_json(f'checkpoints/short_full_patrol/discovery-{mid}/special_icons/sightings.json', {
                'map_id': mid, 'sightings': [{'id': 'one', 'first_seen': 1, 'last_seen': 2}]})
        client, _app, _runtime = self.open_client(readonly=False)
        raw = self.root / 'checkpoints/short_full_patrol/discovery-felis/special_icons/sightings.json'
        original = raw.read_bytes()
        refs = [record['ref'] for record in client.get('/api/maps/felis/sightings').json()['data']['sightings']]
        for action, active in (('dismiss', 0), ('restore', 1)):
            response = client.post('/api/maps/felis/dismiss', headers=HEADERS,
                                   json={'kind': 'sightings', 'action': action, 'refs': refs})
            self.assertTrue(response.json()['ok'])
            self.assertEqual(client.get('/api/maps/felis/sightings').json()['data']['active_count'], active)
            self.assertEqual(client.get('/api/maps/other/sightings').json()['data']['active_count'], 1)
            self.assertEqual(raw.read_bytes(), original)
        foreign = client.post('/api/maps/other/dismiss', headers=HEADERS,
                              json={'kind': 'sightings', 'action': 'restore', 'refs': refs})
        self.assertFalse(foreign.json()['ok'])

    def test_recording_route_can_be_deactivated_without_deleting_library(self):
        self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        result = self.route_request(client, 'POST', '/active', {'route_id': None})
        self.assertIsNone(result['route_store']['active_route_id'])
        self.assertEqual(len(result['route_store']['routes']), 3)
        self.assertIsNone(self.read_route_store()['maps']['felis']['active_route_id'])
        self.route_request(client, 'POST', '/active', {'route_id': '301'})
        self.assertEqual(self.read_route_store()['maps']['felis']['active_route_id'], '301')
        response = client.post('/api/maps/felis/routes/active', json={'route_id': None})
        self.assertEqual(response.status_code, 401)

    def test_routes_readonly_mutations_never_initialize_viewer_or_write(self):
        self.seed_routes(baseline=False)
        before = self.disk_snapshot()
        with patch.object(self.app.state.api, '_vd', side_effect=AssertionError('只读写请求不应构造数据层')):
            for method, path, body in (
                    ('POST', '', {'route': self.route(), 'activate': True}),
                    ('POST', '/301/activate', None), ('POST', '/active', {'route_id': None}), ('POST', '/reset', {'route_id': '201'}),
                    ('POST', '/reset', {'route_id': None}), ('DELETE', '/301', None)):
                with self.subTest(method=method, path=path):
                    result = self.route_request(self.client, method, path, body)
                    self.assertEqual(result, {'ok': True, 'readonly': True})
        self.assertEqual(self.disk_snapshot(), before)

    def test_routes_readonly_reads_export_and_import_do_not_create_baseline(self):
        self.seed_routes(baseline=False)
        before = self.disk_snapshot()
        response = self.client.get('/api/maps/felis/routes')
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['readonly'])
        self.assertEqual(len(response.json()['route_store']['routes']), 3)
        self.assertEqual(self.client.get('/api/maps/felis/routes/201/export').status_code, 200)
        imported = self.route_request(self.client, 'POST', '/import', {
            'schema_version': 1, 'map_id': 'felis', 'route': self.route()})
        self.assertTrue(imported['readonly'])
        self.assertEqual(imported['route'], self.route())
        self.assertEqual(self.disk_snapshot(), before)
        self.assertFalse((self.root / 'special_kibo_outputs/patrol_routes_baseline.json').exists())

    def test_routes_export_round_trip_and_import_is_only_a_draft(self):
        initial = self.seed_routes(baseline=False)
        client, _app, _runtime = self.open_client(readonly=False)
        before = self.disk_snapshot()
        response = client.get('/api/maps/felis/routes/201/export')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['cache-control'], 'no-store')
        self.assertIn('patrol-route-201.json', response.headers['content-disposition'])
        document = response.json()
        self.assertEqual(document, {'schema_version': 1, 'map_id': 'felis',
                                    'route': initial['maps']['felis']['routes']['201']})
        self.assertNotIn('is_default', document['route'])
        result = self.route_request(client, 'POST', '/import', document)
        self.assertEqual(result['route'], document['route'])
        self.assertFalse(result['readonly'])
        custom = self.route()
        result = self.route_request(client, 'POST', '/import', custom)
        self.assertEqual(result['route'], custom)
        self.assertEqual(self.disk_snapshot(), before)
        self.route_request(client, 'POST', '', {'route': result['route']})
        self.assertEqual(self.read_route_store()['maps']['felis']['routes'][custom['id']], custom)

    def test_routes_first_edit_creates_pristine_baseline_only_on_save(self):
        initial = self.seed_routes(baseline=False)
        client, _app, _runtime = self.open_client(readonly=False)
        baseline = self.root / 'special_kibo_outputs/patrol_routes_baseline.json'
        self.assertEqual(client.get('/api/maps/felis/routes').status_code, 200)
        self.assertFalse(baseline.exists())
        changed = {**initial['maps']['felis']['routes']['201'], 'name': '首次编辑'}
        self.route_request(client, 'POST', '', {'route': changed})
        stored_baseline = json.loads(baseline.read_text(encoding='utf-8'))
        factory = stored_baseline['maps']['felis']['routes']['201']
        # 沿用旧基线的命名规则：按 ID / TP 规范名称，保留首次编辑前的坐标与动作。
        self.assertEqual(factory['name'], '201')
        self.assertEqual(factory['waypoints'], initial['maps']['felis']['routes']['201']['waypoints'])
        self.route_request(client, 'POST', '/reset', {'route_id': '201'})
        self.assertEqual(self.read_route_store()['maps']['felis']['routes']['201'], factory)

    def test_routes_first_reset_builds_baseline_on_explicit_write(self):
        initial = self.seed_routes(baseline=False)
        client, _app, _runtime = self.open_client(readonly=False)
        result = self.route_request(client, 'POST', '/reset', {'route_id': '201'})
        self.assertFalse(result['readonly'])
        baseline = self.root / 'special_kibo_outputs/patrol_routes_baseline.json'
        self.assertTrue(baseline.is_file())
        self.assertEqual(self.read_route_store()['maps']['felis']['routes']['201']['waypoints'],
                         initial['maps']['felis']['routes']['201']['waypoints'])
        self.assertEqual(self.read_route_store()['maps']['other'], initial['maps']['other'])

    def test_routes_reset_without_defaults_fails_without_creating_files(self):
        initial = self.seed_routes(baseline=False)
        initial['maps']['felis'] = {'active_route_id': '301', 'routes': {'301': self.route('301')}}
        self.write_json('special_kibo_outputs/patrol_routes.json', initial)
        client, _app, _runtime = self.open_client(readonly=False)
        before = self.disk_snapshot()
        for route_id in ('301', None):
            with self.subTest(route_id=route_id):
                response = client.post('/api/maps/felis/routes/reset', headers=HEADERS,
                                       json={'route_id': route_id})
                self.assertEqual(response.status_code, 400)
        self.assertEqual(self.disk_snapshot(), before)

    def test_routes_all_new_writes_require_token_and_valid_host(self):
        self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        before = self.disk_snapshot()
        writes = [('POST', '', {'route': self.route()}), ('POST', '/301/activate', None),
                  ('POST', '/reset', {'route_id': '201'}), ('DELETE', '/301', None),
                  ('POST', '/import', self.route()), ('POST', '/confirm-ground-space', {'route': self.route()})]
        for method, path, body in writes:
            for headers, status in (({}, 401), ({'X-Kibo-Token': 'wrong'}, 401),
                                     ({**HEADERS, 'Host': 'attacker.example'}, 403)):
                with self.subTest(method=method, path=path, status=status):
                    response = client.request(method, '/api/maps/felis/routes' + path,
                                              headers=headers, json=body)
                    self.assertEqual(response.status_code, status)
        self.assertEqual(self.disk_snapshot(), before)

    def test_routes_unknown_maps_and_exports_return_404(self):
        self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        before = self.disk_snapshot()
        for method, path, body in (
                ('GET', '', None), ('POST', '', {'route': self.route()}),
                ('POST', '/201/activate', None), ('POST', '/reset', {'route_id': None}),
                ('DELETE', '/301', None), ('POST', '/import', self.route()),
                ('GET', '/201/export', None)):
            with self.subTest(method=method, path=path):
                response = client.request(method, '/api/maps/unknown/routes' + path,
                                          headers=HEADERS, json=body)
                self.assertEqual(response.status_code, 404)
        self.assertEqual(client.get('/api/maps/felis/routes/missing/export').status_code, 404)
        self.assertEqual(self.disk_snapshot(), before)

    def test_routes_invalid_shapes_and_activate_values_return_422(self):
        self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        before = self.disk_snapshot()
        for path, body in (('', {'route': []}), ('', {'route': self.route(), 'activate': 'false'}),
                           ('', {'route': self.route(), 'activate': 1}), ('/reset', {'route_id': []})):
            with self.subTest(path=path, body=body):
                response = client.post('/api/maps/felis/routes' + path, headers=HEADERS, json=body)
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.disk_snapshot(), before)

    def test_routes_invalid_geometry_and_waypoint_fields_never_write(self):
        self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        invalid = []
        for key, value in (('id', '../escape'), ('name', '名' * 161), ('waypoints', [self.route()['waypoints'][0]])):
            invalid.append({**self.route(), key: value})
        for key, value in (('x', True), ('x', 10 ** 400), ('x', 3000), ('y', None),
                           ('must_reach', 1), ('altitude_seconds', True), ('altitude_seconds', 16),
                           ('altitude_seconds', 10 ** 400), ('ground_arrival', 'yes'), ('name', {}),
                           ('landing_seconds', True), ('landing_seconds', -0.5), ('landing_seconds', 10.5),
                           ('id', '不支持的标识符')):
            route = self.route()
            route['waypoints'][0][key] = value
            invalid.append(route)
        duplicate = self.route()
        duplicate['waypoints'][1]['id'] = duplicate['waypoints'][0]['id']
        invalid.append(duplicate)
        invalid.append({**self.route(), 'waypoints': self.route()['waypoints'] * 1025})
        before = self.disk_snapshot()
        for index, route in enumerate(invalid):
            for path in ('', '/import'):
                with self.subTest(index=index, path=path):
                    body = {'route': route} if not path else route
                    response = client.post('/api/maps/felis/routes' + path, headers=HEADERS, json=body)
                    self.assertEqual(response.status_code, 400)
        self.assertEqual(self.disk_snapshot(), before)

    def test_routes_nonfinite_coordinates_and_altitudes_are_rejected(self):
        self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        before = self.disk_snapshot()
        for field in ('x', 'y', 'altitude_seconds', 'landing_seconds'):
            for value in (float('inf'), float('-inf'), float('nan')):
                for path in ('', '/import'):
                    with self.subTest(field=field, value=value, path=path):
                        route = self.route()
                        route['waypoints'][0][field] = value
                        payload = {'route': route} if not path else route
                        response = client.post('/api/maps/felis/routes' + path,
                                               headers={**HEADERS, 'Content-Type': 'application/json'},
                                               content=json.dumps(payload).encode('utf-8'))
                        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.disk_snapshot(), before)

    def test_routes_import_rejects_wrong_schema_map_and_invalid_documents(self):
        self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        document = {'schema_version': 1, 'map_id': 'felis', 'route': self.route()}
        invalid = [[], None, '不是对象', {}, {**document, 'map_id': 'other'},
                   {**document, 'route': None}, {'schema_version': 1, 'route': self.route()}]
        invalid += [{**document, 'schema_version': version} for version in (3, True, 1.0, '1')]
        bad_route = copy.deepcopy(document)
        bad_route['route']['waypoints'][1]['id'] = bad_route['route']['waypoints'][0]['id']
        invalid.append(bad_route)
        before = self.disk_snapshot()
        for index, value in enumerate(invalid):
            with self.subTest(index=index):
                response = client.post('/api/maps/felis/routes/import', headers=HEADERS,
                                       content=json.dumps(value, ensure_ascii=False).encode('utf-8'))
                self.assertEqual(response.status_code, 400)
        self.assertEqual(self.disk_snapshot(), before)

    def test_routes_import_normalizes_legacy_optional_nulls(self):
        self.seed_routes()
        route = self.route()
        route['name'] = None
        for point in route['waypoints']:
            for key in ('name', 'must_reach', 'altitude_seconds', 'ground_arrival', 'landing_seconds'):
                point[key] = None
        result = self.route_request(self.client, 'POST', '/import', route)
        self.assertEqual(result['route']['name'], '')
        for point in result['route']['waypoints']:
            self.assertEqual(point['name'], '')
            self.assertFalse(point['must_reach'])
            self.assertEqual(point['altitude_seconds'], 0)
            self.assertFalse(point['ground_arrival'])
            self.assertEqual(point['landing_seconds'], 0)

    def test_routes_import_enforces_utf8_json_and_512_kib_limit(self):
        from src.map.patrol_routes import MAX_ROUTE_DOCUMENT_BYTES
        before = self.disk_snapshot()
        for content in (b'{broken', b'\xff', b'', b'[' * 2000 + b']' * 2000):
            with self.subTest(content=content):
                response = self.client.post('/api/maps/felis/routes/import', headers=HEADERS, content=content)
                self.assertEqual(response.status_code, 400)
        content = json.dumps(self.route(), ensure_ascii=False).encode('utf-8')
        padded = content + b' ' * (MAX_ROUTE_DOCUMENT_BYTES - len(content))
        response = self.client.post('/api/maps/felis/routes/import', headers=HEADERS, content=padded)
        self.assertEqual(response.status_code, 200)
        with patch.object(self.app.state.api, 'import_route', side_effect=AssertionError('超限内容不应进入业务层')):
            response = self.client.post('/api/maps/felis/routes/import', headers=HEADERS, content=padded + b' ')
            self.assertEqual(response.status_code, 413)
        self.assertEqual(self.disk_snapshot(), before)

    def test_routes_corrupt_store_is_protected(self):
        self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        for content in ('{broken', '{"schema_version": 2, "maps": {}}'):
            with self.subTest(content=content):
                (self.root / 'special_kibo_outputs/patrol_routes.json').write_text(content, encoding='utf-8')
                before = self.disk_snapshot()
                response = client.post('/api/maps/felis/routes', headers=HEADERS, json={'route': self.route()})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(self.disk_snapshot(), before)

    def test_routes_disk_errors_return_500_without_leaking_paths(self):
        self.seed_routes()
        client, _app, _runtime = self.open_client(readonly=False)
        before = self.disk_snapshot()
        with patch('src.map.patrol_routes._write', side_effect=OSError(str(self.root / 'private-file.json'))):
            response = client.post('/api/maps/felis/routes', headers=HEADERS, json={'route': self.route()})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(str(self.root), response.json()['detail'])
        self.assertEqual(self.disk_snapshot(), before)

    def test_takeoff_confirmation_atomic_persistence_and_schema(self):
        client, app, _ = self.open_client(readonly=False)
        config = app.state.api._meta_task.config
        with patch.object(config, 'save', wraps=config.save) as save:
            response = client.post('/api/config/takeoff/confirm', headers=HEADERS, json={'mode': '长按空格'})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertTrue(result['ok'])
        self.assertFalse(result['readonly'])
        self.assertEqual(result['mode'], '长按空格')
        self.assertIs(result['confirmed'], True)
        save.assert_called_once_with()
        values = {item['key']: item['value'] for category in result['schema']['categories'] for item in category['items']}
        self.assertEqual(values['起飞方式'], '长按空格')
        self.assertIs(values['_起飞方式已确认'], True)
        saved = json.loads(Path(config.file_path).read_text(encoding='utf-8'))
        self.assertEqual(saved['起飞方式'], '长按空格')
        self.assertIs(saved['_起飞方式已确认'], True)
        self.assertEqual(self.config_values(self.open_client(readonly=False)[0]), values)

    def test_takeoff_confirmation_readonly_and_failures_do_not_partially_write(self):
        before = self.disk_snapshot()
        result = self.client.post('/api/config/takeoff/confirm', headers=HEADERS, json={'mode': '长按空格'}).json()
        self.assertTrue(result['ok'])
        self.assertTrue(result['readonly'])
        self.assertEqual(self.config_values()['起飞方式'], '长按空格')
        self.assertIs(self.config_values()['_起飞方式已确认'], True)
        self.assertEqual(self.disk_snapshot(), before)
        client, app, runtime = self.open_client(readonly=False)
        config = app.state.api._meta_task.config
        with patch.object(config, 'save', side_effect=OSError('合成写盘失败')):
            result = client.post('/api/config/takeoff/confirm', headers=HEADERS, json={'mode': '长按空格'}).json()
        self.assertFalse(result['ok'])
        self.assertEqual(config['起飞方式'], '双击空格')
        self.assertIs(config['_起飞方式已确认'], False)
        self.assertEqual(self.disk_snapshot(), before)
        self.assertEqual(client.post('/api/config/takeoff/confirm', json={'mode': '长按空格'}).status_code, 401)
        for mode in (None, True, 1, {}, '未知方式', ''):
            response = client.post('/api/config/takeoff/confirm', headers=HEADERS, json={'mode': mode})
            self.assertTrue(response.status_code == 422 or response.json()['ok'] is False)
        for flag in ('enabled', 'running', 'paused', 'preparing'):
            with patch.object(runtime, 'snapshot', return_value={flag: True}):
                self.assertFalse(client.post('/api/config/takeoff/confirm', headers=HEADERS,
                                            json={'mode': '长按空格'}).json()['ok'])
        with patch.object(app.state.api, '_task', return_value=None):
            self.assertFalse(client.post('/api/config/takeoff/confirm', headers=HEADERS,
                                        json={'mode': '长按空格'}).json()['ok'])
        self.assertEqual(self.disk_snapshot(), before)

    def test_appearance_defaults_and_readonly_updates_never_write_disk(self):
        before = self.disk_snapshot()
        response = self.client.get('/api/appearance')
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['readonly'])
        self.assertEqual(response.json()['settings']['theme'], 'light')
        self.assertEqual(response.json()['settings']['palette'], 'sprout')
        patch_value = {'theme': 'auto', 'palette': 'neutral', 'reduced_motion': True}
        response = self.client.post('/api/appearance', headers=HEADERS, json=patch_value)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['ok'])
        self.assertTrue(response.json()['readonly'])
        for key, value in patch_value.items():
            self.assertEqual(self.client.get('/api/appearance').json()['settings'][key], value)
        self.assertEqual(self.disk_snapshot(), before)

    def test_appearance_persists_and_reopens_with_legacy_web_values(self):
        client, _app, _runtime = self.open_client(readonly=False)
        patch_value = {'theme': 'auto', 'palette': 'neutral', 'reduced_motion': True, 'corner': 'square'}
        response = client.post('/api/appearance', headers=HEADERS, json=patch_value)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()['ok'])
        self.assertFalse(response.json()['readonly'])
        target = self.root / 'configs/webui-appearance.json'
        saved = json.loads(target.read_text(encoding='utf-8'))
        self.assertEqual(saved, response.json()['settings'])
        reopened, _app, _runtime = self.open_client(readonly=False)
        self.assertEqual(reopened.get('/api/appearance').json()['settings'], saved)
        self.assertEqual(list(target.parent.glob('*.tmp')), [])

    def test_appearance_rejects_invalid_values_without_writing(self):
        client, _app, _runtime = self.open_client(readonly=False)
        before = self.disk_snapshot()
        for value in ({'theme': 'invented'}, {'palette': []}, {'reduced_motion': 1},
                      {'reduced_motion': 'true'}, {'unknown': True}, {'corner': 'invalid'}):
            with self.subTest(value=value):
                response = client.post('/api/appearance', headers=HEADERS, json=value)
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.json()['ok'])
        self.assertEqual(self.disk_snapshot(), before)

    def test_appearance_corrupt_files_are_not_overwritten(self):
        client, _app, _runtime = self.open_client(readonly=False)
        target = self.root / 'configs/webui-appearance.json'
        for content in ('{broken', '[]', '{"theme":"invented"}'):
            with self.subTest(content=content):
                target.write_text(content, encoding='utf-8')
                before = self.disk_snapshot()
                self.assertFalse(client.get('/api/appearance').json()['ok'])
                response = client.post('/api/appearance', headers=HEADERS, json={'theme': 'light'})
                self.assertFalse(response.json()['ok'])
                self.assertEqual(self.disk_snapshot(), before)

    def test_appearance_atomic_failure_preserves_previous_settings(self):
        client, _app, _runtime = self.open_client(readonly=False)
        client.post('/api/appearance', headers=HEADERS, json={'theme': 'dark'})
        before = self.disk_snapshot()
        with patch('src.core.file_util.atomic_write_json', side_effect=OSError('模拟磁盘故障')):
            response = client.post('/api/appearance', headers=HEADERS, json={'theme': 'light'})
        self.assertFalse(response.json()['ok'])
        self.assertEqual(client.get('/api/appearance').json()['settings']['theme'], 'dark')
        self.assertEqual(self.disk_snapshot(), before)

    def test_appearance_readonly_override_does_not_change_existing_file(self):
        self.write_json('configs/webui-appearance.json', {'theme': 'light', 'palette': 'sprout'})
        before = self.disk_snapshot()
        response = self.client.post('/api/appearance', headers=HEADERS, json={'theme': 'dark'})
        self.assertTrue(response.json()['readonly'])
        self.assertEqual(self.client.get('/api/appearance').json()['settings']['theme'], 'dark')
        reopened, _app, _runtime = self.open_client()
        self.assertEqual(reopened.get('/api/appearance').json()['settings']['theme'], 'light')
        self.assertEqual(self.disk_snapshot(), before)

    @unittest.skipUnless(os.environ.get('SKIBO_OFFLINE_CHECK') == '1', '仅验证离线运行器的网络防护')
    def test_offline_guard_still_denies_application_sockets(self):
        # 即使处于 TestClient 事件循环线程，应用也不能创建网络套接字。
        for factory in (socket.socket, socket.socketpair):
            with self.subTest(factory=factory.__name__):
                with self.assertRaises(PermissionError):
                    factory()
                with self.assertRaises(PermissionError):
                    self.client.portal.call(factory)


    def test_desktop_coordinate_layer_catalog_is_readonly_and_explicit(self):
        before=self.disk_snapshot()
        response=self.client.get('/api/layers')
        self.assertEqual(response.status_code,200)
        layers={layer['key']:layer for layer in response.json()['layers']}
        self.assertFalse(layers['grid']['default'])
        self.assertTrue(layers['origin']['default'])
        self.assertIn('非米',layers['grid']['label'])
        self.assertEqual(self.disk_snapshot(),before)

    def test_legacy_catalog_does_not_gain_unimplemented_origin_toggle(self):
        from skibo.server.api import LAYERS,DESKTOP_LAYERS
        self.assertNotIn('grid',{item[0] for item in LAYERS})
        self.assertNotIn('origin',{item[0] for item in LAYERS})
        self.assertEqual([item for item in DESKTOP_LAYERS if item[0] not in ('grid','origin')],LAYERS)


if __name__ == '__main__':
    unittest.main()
