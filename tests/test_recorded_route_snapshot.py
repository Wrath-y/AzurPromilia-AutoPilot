"""手飞草稿复制后仍用录制跟线；旧普通航线不按名字切换控制方案。"""
from types import SimpleNamespace
import unittest

from src.map.map_data import WorldMap
from src.map.patrol_routes import validate_route
from viewer.data import ViewerData, read_planned_routes


class RecordedSnapshotTests(unittest.TestCase):
    def test_history_copy_keeps_recording_mode_point_identity_and_gap(self):
        world=WorldMap('test',[(-30.,-30.),(30.,-30.),(30.,30.),(-30.,30.)])
        points=[{'id':'w1','x':0.,'y':0.,'altitude_seconds':1.},
                {'id':'w5','x':10.,'y':5.,'recording_gap_before':True}]
        for rid, attrs in [('rec-123456789abc-all',{}), ('custom-renamed',{'follow_mode':'recorded_path'}), ('101',{})]:
            with self.subTest(rid=rid):
                route = dict(id=rid, name='手动录制104', waypoints=points, **attrs)
                grp = read_planned_routes({'planned_routes':[route]}, [], 'test')['planned_routes'][0]
                new = ViewerData._fresh_route_draft(SimpleNamespace(maps={'test':world}), 'test', grp, '新名字')
                self.assertNotEqual(new['id'], rid)
                self.assertTrue(new['waypoints'][1]['recording_gap_before'])
                if rid=='101':
                    self.assertNotIn('follow_mode',new)
                    self.assertNotEqual(new['waypoints'][0]['id'],'w1')
                else:
                    self.assertTrue(validate_route(new,world).recorded_path)
                    self.assertEqual([w['id'] for w in new['waypoints']],['w1','w5'])
