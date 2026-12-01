"""list_routes 校验结果缓存与 JsonFileCache 只读读取：实时地图每秒轮询不得重复整套校验，也不能泄漏共享对象。"""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from src.map import patrol_routes
from src.map.map_data import _parse_map
from viewer.cache import JsonFileCache

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'out/live-test-v2-20261026/special_kibo_outputs/patrol_routes.json'


class RouteListCacheTests(unittest.TestCase):
    def setUp(self):
        self.map = _parse_map(dict(name='缓存测试图', boundary=[[-100, -100], [100, -100], [100, 100], [-100, 100]],
            minimap={}, teleports=[], bosses=[]), Path('cache-test.json'))
        keep = {rid: dict(id=rid, name=f'线路{rid}', waypoints=[dict(id='a', x=0., y=0.),
            dict(id='b', x=10., y=float(i))]) for i, rid in enumerate(('212', '208'))}
        data = {'schema_version': 1, 'maps': {patrol_routes.map_identity(self.map):
                {'active_route_id': '212', 'routes': keep}}}
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'patrol_routes.json'
        self.path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        patrol_routes._LISTED.clear()

    def tearDown(self):
        patrol_routes._LISTED.clear()
        self.tmp.cleanup()

    def count_validations(self, calls):
        real = patrol_routes.validate_route
        seen = []
        with mock.patch.object(patrol_routes, 'validate_route',
                               side_effect=lambda *a, **k: seen.append(1) or real(*a, **k)):
            results = [patrol_routes.list_routes(self.map, self.path) for _ in range(calls)]
        return results, len(seen)

    def test_repeated_polls_validate_once(self):
        _, single = self.count_validations(1)
        patrol_routes._LISTED.clear()
        results, validations = self.count_validations(5)
        self.assertEqual(validations, single)  # 后 4 次轮询零校验
        self.assertEqual(len({json.dumps(r, sort_keys=True) for r in results}), 1)

    def test_callers_get_independent_copies(self):
        first = patrol_routes.list_routes(self.map, self.path)
        first['routes'][0]['waypoints'].clear()
        first['active_route_id'] = 'tampered'
        second = patrol_routes.list_routes(self.map, self.path)
        self.assertEqual(second['active_route_id'], '212')
        self.assertTrue(second['routes'][0]['waypoints'])

    def test_external_edit_invalidates(self):
        patrol_routes.list_routes(self.map, self.path)
        data = json.loads(self.path.read_text(encoding='utf-8'))
        data['maps'][patrol_routes.map_identity(self.map)]['active_route_id'] = '208'
        self.path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        later = time.time() + 2
        os.utime(self.path, (later, later))
        self.assertEqual(patrol_routes.list_routes(self.map, self.path)['active_route_id'], '208')

    def test_in_process_write_invalidates(self):
        patrol_routes.list_routes(self.map, self.path)
        patrol_routes.set_active_route(self.map, '208', path=self.path)
        self.assertEqual(patrol_routes.list_routes(self.map, self.path)['active_route_id'], '208')


class JsonCacheCopyTests(unittest.TestCase):
    def test_copy_false_shares_cached_object_and_default_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'a.json'
            path.write_text('{"k": [1]}', encoding='utf-8')
            cache = JsonFileCache()
            shared = cache.read(path, copy=False)
            self.assertIs(cache.read(path, copy=False), shared)
            private = cache.read(path)
            private['k'].append(2)
            self.assertEqual(cache.read(path, copy=False), {'k': [1]})


if __name__ == '__main__':
    unittest.main()
