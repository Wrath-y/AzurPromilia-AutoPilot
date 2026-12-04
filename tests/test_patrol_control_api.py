"""本机 Agent 巡航接口契约，只使用 MockRuntime 和临时数据目录。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from skibo.server.app import create_app
from skibo.server.mock_runtime import MockRuntime
from src.autopilot import SCHEME_CONFIG_KEY, SCHEME_DEFAULT


class PatrolControlApiTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        maps = root / 'assets/map'
        maps.mkdir(parents=True)
        store = root / 'special_kibo_outputs/patrol_routes.json'
        store.parent.mkdir()
        route_maps = {}
        for mid, name in [('first', '第一张图'), ('second', '第二张图')]:
            (maps / f'{mid}.json').write_text(
                json.dumps(dict(name=name, boundary=[[-100, -100], [100, -100], [100, 100], [-100, 100]])),
                encoding='utf-8',
            )
            rid = f'{mid}-route'
            route_maps[mid] = dict(active_route_id=rid, routes={rid: dict(
                id=rid, name=rid, waypoints=[dict(id='a', x=0, y=0), dict(id='b', x=10, y=0)],
            )})
        store.write_text(json.dumps(dict(schema_version=1, maps=route_maps)), encoding='utf-8')
        self.config = {'地图': '第一张图', '巡航航线': ['first-route'], '运行模式': '全地图巡航',
                       '扫描方式': '航点位巡航', '校准策略': '仅小地图', SCHEME_CONFIG_KEY: SCHEME_DEFAULT}
        self.runtime = MockRuntime(root)
        self.addCleanup(self.runtime.shutdown)
        self.app = create_app(self.runtime, root, token='test')
        self.api = self.app.state.api
        self.api._meta_task = SimpleNamespace(default_config=self.config.copy(), config=self.config)
        self.client = TestClient(self.app, base_url='http://127.0.0.1')
        self.addCleanup(self.client.close)

    def post(self, action, route_ids, mid='second', *, authenticated=True):
        headers = {'X-Kibo-Token': 'test'} if authenticated else {}
        return self.client.post(f'/api/maps/{mid}/patrol/{action}', json={'route_ids': route_ids}, headers=headers)

    def test_select_map_and_start_exact_routes(self):
        self.assertEqual(self.post('start', ['second-route']).status_code, 400)
        with patch.object(self.app.state.hub, 'publish') as publish:
            selected = self.post('selection', ['second-route'])
            self.assertEqual(selected.status_code, 200, selected.text)
            publish.assert_called_once_with({'type': 'config_changed'})
        self.assertEqual(selected.json()['schema']['map_id'], 'second')
        self.assertEqual(self.api._override['巡航航线'], ['second-route'])
        self.assertEqual(self.post('start', ['first-route']).status_code, 400)
        started = self.post('start', ['second-route'])
        self.assertEqual(started.status_code, 200, started.text)
        self.assertTrue(started.json()['snapshot']['running'])
        self.assertEqual(self.api._override['校准策略'], '大地图+小地图')
        self.runtime.pause()
        self.assertEqual(self.post('start', ['second-route']).status_code, 400)
        self.assertEqual(self.post('selection', ['first-route'], mid='first').status_code, 400)
        self.assertTrue(self.runtime.snapshot()['paused'])

    def test_invalid_selection_does_not_switch_map(self):
        for action in ('selection', 'start'):
            self.assertEqual(self.post(action, ['second-route'], authenticated=False).status_code, 401)
            self.assertEqual(self.post(action, []).status_code, 422)
        self.assertEqual(self.post('selection', ['first-route']).status_code, 400)
        self.assertEqual(self.api.config_schema()['map_id'], 'first')
        self.assertEqual(self.api._override, {})

    def test_writable_selection_updates_config_and_is_discoverable(self):
        self.api.readonly = False
        routes = self.client.get('/api/maps/second/routes').json()['route_store']['routes']
        selected = [routes[0]['id']]
        response = self.post('selection', selected)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual((self.config['地图'], self.config['巡航航线']), ('第二张图', selected))
        self.assertEqual(self.api._override, {})
        schema = self.client.get('/openapi.json').json()
        self.assertEqual(schema['components']['securitySchemes']['KiboToken']['name'], 'x-kibo-token')
        for action, name in [('selection', 'select_patrol_routes'), ('start', 'start_patrol_routes')]:
            operation = schema['paths'][f'/api/maps/{{mid}}/patrol/{action}']['post']
            self.assertEqual(operation['operationId'], name)
            self.assertEqual(operation['security'], [{'KiboToken': []}])
