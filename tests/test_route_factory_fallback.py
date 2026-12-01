"""全新数据目录只读展示随包航线，首次保存保留默认库。"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.map import patrol_routes as routes


class FactoryRouteFallbackTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.path = self.root / 'data/special_kibo_outputs/patrol_routes.json'
        self.resources = self.root / 'resources'
        self.bundled = self.resources / 'special_kibo_outputs/patrol_routes_baseline.json'
        self.world = SimpleNamespace(source_path=Path('felis.json'))
        self.enterContext(patch.object(routes.sys, 'frozen', True, create=True))
        self.enterContext(patch.object(routes.sys, '_MEIPASS', str(self.resources), create=True))
        self.enterContext(patch.object(routes, 'segment_allowed', return_value=True))
        routes._LISTED.clear()
        self.addCleanup(routes._LISTED.clear)
        self.write(self.bundled, {
            'schema_version': 1, 'maps': {
                mid: {'routes': {str(i): self.route(str(i)) for i in range(start, start + 12)}}
                for mid, start in (('felis', 201), ('sprout_valley', 101))}})

    def route(self, identity, name='默认'):
        return {'id': identity, 'name': name, 'waypoints': [
            {'id': 'a', 'x': 0, 'y': 0}, {'id': 'b', 'x': 10, 'y': 10}]}

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')

    def test_empty_data_root_lists_both_maps_without_writes(self):
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        for mid, start in (('felis', 201), ('sprout_valley', 101)):
            world = SimpleNamespace(source_path=Path(mid + '.json'))
            result = routes.list_routes(world, self.path)
            self.assertEqual({r['id'] for r in result['routes']}, {str(i) for i in range(start, start + 12)})
            self.assertTrue(all(r['is_default'] for r in result['routes']))
        self.assertEqual(before, {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        self.assertFalse(self.path.parent.exists())

    def test_first_save_keeps_all_factory_routes_and_original_baseline(self):
        original = self.bundled.read_bytes()
        routes.save_route(self.world, self.route('301', '自定义'), path=self.path)
        stored = json.loads(self.path.read_text(encoding='utf-8'))
        self.assertEqual(len(stored['maps']['felis']['routes']), 13)
        self.assertEqual(len(stored['maps']['sprout_valley']['routes']), 12)
        self.assertEqual(stored['maps']['felis']['active_route_id'], '301')
        self.assertEqual(self.bundled.read_bytes(), original)

    def test_existing_user_store_wins_and_invalid_store_is_not_hidden(self):
        self.write(self.path, {'schema_version': 1, 'maps': {'felis': {
            'routes': {'201': self.route('201', '用户编辑')}}}})
        result = routes.list_routes(self.world, self.path)
        self.assertEqual([r['name'] for r in result['routes']], ['用户编辑'])
        self.path.write_text('{broken', encoding='utf-8')
        with self.assertRaises(routes.RouteError):
            routes.list_routes(self.world, self.path)
        self.assertEqual(self.path.read_text(encoding='utf-8'), '{broken')

    def test_local_baseline_wins_and_user_store_creation_invalidates_cache(self):
        local = self.path.with_name('patrol_routes_baseline.json')
        self.write(local, {'schema_version': 1, 'maps': {'felis': {
            'routes': {'201': self.route('201', '本地基线')}}}})
        self.assertEqual(routes.list_routes(self.world, self.path)['routes'][0]['name'], '本地基线')
        self.write(self.path, {'schema_version': 1, 'maps': {'felis': {
            'routes': {'301': self.route('301', '用户库')}}}})
        self.assertEqual(routes.list_routes(self.world, self.path)['routes'][0]['id'], '301')

    def test_missing_baseline_remains_empty_without_writes(self):
        self.bundled.unlink()
        self.assertEqual(routes.list_routes(self.world, self.path)['routes'], [])
        self.assertFalse(self.path.exists())


if __name__ == '__main__':
    unittest.main()
