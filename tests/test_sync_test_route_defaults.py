from copy import deepcopy
import unittest

from src.map.map_data import WorldMap
from src.map.patrol_routes import RouteError
from tools.sync_test_route_defaults import merge


class DefaultRouteSyncTests(unittest.TestCase):
    def setUp(self):
        self.worlds = {'sprout_valley': WorldMap('新芽山谷', [(0, 0), (100, 0), (100, 100), (0, 100)])}
        self.routes = {rid: {'id': rid, 'name': rid, 'waypoints': [
            {'id': 'a', 'x': 10, 'y': 10}, {'id': 'b', 'x': 25, 'y': 25}]}
            for rid in ('101', '102')}
        self.base = {'schema_version': 1, 'maps': {'sprout_valley': {
            'routes': self.routes, 'active_route_id': '101'}}}

    def test_updates_defaults_only_and_leaves_active_selection_and_user_data_untouched(self):
        saved = deepcopy(self.base)
        state = saved['maps']['sprout_valley']
        state['active_route_id'] = 'custom'
        state['routes']['custom'] = state['routes'].pop('102') | {'id': 'custom'}
        state['routes']['101']['waypoints'][1].update(altitude_seconds=-2, altitude_mode='stop')
        old_saved = deepcopy(saved)
        updated, changes = merge(self.base, saved, self.worlds)
        self.assertEqual(changes, {'sprout_valley': ['101']})
        dest = updated['maps']['sprout_valley']
        self.assertEqual(dest['active_route_id'], '101')
        self.assertEqual(set(dest['routes']), {'101', '102'})
        self.assertEqual(dest['routes']['102'], self.routes['102'])
        self.assertEqual(dest['routes']['101']['waypoints'][1]['altitude_mode'], 'stop')
        self.assertNotIn('altitude_mode', self.routes['101']['waypoints'][1])
        self.assertEqual(saved, old_saved)
        self.assertEqual(merge(updated, saved, self.worlds), (updated, {}))

    def test_invalid_geometry_is_not_promoted(self):
        saved = deepcopy(self.base)
        saved['maps']['sprout_valley']['routes']['101']['waypoints'][1]['x'] = 300
        with self.assertRaises(RouteError):
            merge(self.base, saved, self.worlds)
        self.assertEqual(self.routes['101']['waypoints'][1]['x'], 25)
