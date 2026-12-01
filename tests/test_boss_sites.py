"""G53：固定 boss 点位黑名单（识别阶段屏蔽、目录去重、坐标锚判定）。只测本次改动。"""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.map.boss_sites import (MINOR_BOSSES, boss_rejection, boss_sites, near_boss_site,  # noqa: E402
                                spawns_without_bosses)

U = 3.2768
RADIUS_M, PIXEL_RADIUS = 60., 84.8
MPP = RADIUS_M / PIXEL_RADIUS
OWL = (-433.5, -875.2)


def at(origin, east_m, north_m):
    return (origin[0] + east_m * U, origin[1] + north_m * U)


def offset(east_m, north_m):
    """玩家看到的图标偏移（小地图像素，北上，y 向下）。"""
    return (east_m / MPP, -north_m / MPP)


def reject(pixel_offset, pose, *, edge=False, error_m=3., sites=None):
    return boss_rejection(pixel_offset, edge_clamped=edge, pixel_radius=PIXEL_RADIUS, radius_m=RADIUS_M,
                          units_per_meter=U, pose=pose, pose_error=error_m * U,
                          sites=boss_sites('felis') if sites is None else sites)


class BossSiteListTests(unittest.TestCase):
    def test_minor_bosses_plus_teleport_bosses_are_deduped(self):
        world = SimpleNamespace(bosses=[{'name': '炎鬃霸主', 'x': -158.3, 'y': -1588.9},
                                        {'name': '重复', 'x': OWL[0] + .5, 'y': OWL[1]}])
        sites = boss_sites('felis', world)
        self.assertEqual(len(sites), len(MINOR_BOSSES['felis']) + 1)
        self.assertEqual(sites[-1], {'name': '炎鬃霸主', 'x': -158.3, 'y': -1588.9, 'kind': 'teleport'})
        self.assertEqual({s['kind'] for s in sites[:-1]}, {'minor'})
        self.assertEqual(boss_sites('unknown'), [])

    def test_user_duplicates_collapse_to_eight_sprout_valley_minor_bosses(self):
        positions = {(s['x'], s['y']) for s in boss_sites('sprout_valley')}
        self.assertEqual(len(positions), 8)
        self.assertIn((1735.5, -1655.6), positions)

    def test_catalogue_entries_on_a_boss_are_dropped(self):
        kept = spawns_without_bosses([('boss', OWL), ('near', at(OWL, 2, 0)), ('spawn', at(OWL, -13.7, 0))],
                                     boss_sites('felis'), U)
        self.assertEqual([pid for pid, _ in kept], ['spawn'])


class RecognitionBlockTests(unittest.TestCase):
    def test_interior_icon_on_the_boss_or_its_chest_is_blocked(self):
        pose = at(OWL, -30, 0)
        for north_m in (0., 20.):
            with self.subTest(north_m=north_m):
                hit = reject(offset(30, north_m), pose)
                self.assertEqual((hit['name'], hit['kind'], hit['how']), ('夜猫鸮', 'minor', 'projected'))
        self.assertIsNone(reject(offset(30, -30), pose))

    def test_large_or_missing_pose_error_does_not_block(self):
        pose = at(OWL, -30, 0)
        self.assertIsNotNone(reject(offset(30, 0), pose, error_m=15.))
        self.assertIsNone(reject(offset(30, 0), pose, error_m=15.5))
        self.assertIsNone(reject(offset(30, 0), None))
        self.assertIsNone(reject(offset(30, 0), (float('nan'), 0.)))
        self.assertIsNone(reject(offset(30, 0), pose, sites=[]))

    def test_edge_icon_blocks_by_bearing_only(self):
        pose = at(OWL, -100, 0)
        hit = reject(offset(47.3, 0), pose, edge=True)
        self.assertEqual((hit['how'], hit['name']), ('edge_bearing', '夜猫鸮'))
        self.assertIsNone(reject(offset(0, 47.3), pose, edge=True))
        # 贴边说明真实距离 >= 40m：贴在身边 20m 的 boss 不算。
        self.assertIsNone(reject(offset(47.3, 0), at(OWL, -20, -40), edge=True,
                                 sites=[{'name': 'x', 'x': at(OWL, -20, -40)[0] + 20 * U,
                                         'y': at(OWL, -20, -40)[1], 'kind': 'minor'}]))

    def test_spawns_inside_the_block_zone_are_reported(self):
        neighbour = at(OWL, -13.7, 0)
        far = at(OWL, 60, 0)
        catalogue = [('n1', neighbour), ('n2', neighbour), ('far', far)]
        hit = boss_rejection(offset(30, 0), edge_clamped=False, pixel_radius=PIXEL_RADIUS, radius_m=RADIUS_M,
                             units_per_meter=U, pose=at(OWL, -30, 0), pose_error=3 * U,
                             sites=boss_sites('felis'), spawns=catalogue)
        self.assertEqual(hit['spawns'], [{'point_ids': ['n1', 'n2'], 'position': [round(neighbour[0], 1),
                                                                                  round(neighbour[1], 1)]}])
        edge = boss_rejection(offset(47.3, 0), edge_clamped=True, pixel_radius=PIXEL_RADIUS, radius_m=RADIUS_M,
                              units_per_meter=U, pose=at(OWL, -100, 0), pose_error=3 * U,
                              sites=boss_sites('felis'), spawns=catalogue)
        self.assertEqual([s['point_ids'] for s in edge['spawns']], [['n1', 'n2'], ['far']])
        self.assertEqual(reject(offset(30, 0), at(OWL, -30, 0)).get('spawns'), None)
        self.assertEqual(near_boss_site(OWL, boss_sites('felis'), U, spawns=[('far', far)])['spawns'], [])

    def test_coordinate_anchor_near_boss(self):
        sites = boss_sites('felis')
        self.assertEqual(near_boss_site(at(OWL, 5, 10), sites, U)['how'], 'coordinate_anchor')
        self.assertIsNone(near_boss_site(at(OWL, -13.7, 0), sites, U))
        self.assertIsNotNone(near_boss_site(at(OWL, -13.7, 0), sites, U, uncertainty_units=3 * U))
        self.assertIsNone(near_boss_site((math.nan, 0.), sites, U))


class ViewerBossVerdictTests(unittest.TestCase):
    NEIGHBOUR = [-471.3, -899.5]

    def view(self, extra, index=0):
        from viewer.data import apply_boss_verdict, sighting_view
        record = {'id': f'icon_{index}', 'first_seen': 1000. + index, 'last_seen': 1000. + index,
                  'icon': {'center': [214.5, 123]}, 'coordinate_anchor': None, **extra}
        view = sighting_view(record, 'run', index, 'felis', U)
        view['excluded_from_special'] = False
        apply_boss_verdict(view, record)
        return view

    def suspect(self):
        return {'boss_suspect': {'name': '夜猫鸮', 'kind': 'minor', 'site': list(OWL),
                                 'spawns': [{'point_ids': ['p1'], 'position': self.NEIGHBOUR}]}}

    def test_suspect_without_coordinate_is_shown_at_the_spawn(self):
        view = self.view(self.suspect())
        self.assertEqual((view['position'], view['position_allowed'], view['coordinate_status']),
                         (self.NEIGHBOUR, True, 'boss_suspect_spawn'))
        self.assertEqual(view['boss_suspect']['name'], '夜猫鸮')
        self.assertIn('not a measured position', view['position_provenance']['note'])

    def test_definite_boss_is_excluded_not_shown(self):
        view = self.view({'boss_site': {'name': '夜猫鸮', 'kind': 'minor', 'site': list(OWL), 'how': 'bearing_snap'}})
        self.assertTrue(view['excluded_from_special'])
        self.assertIsNone(view['position'])
        self.assertEqual(view['boss_site']['name'], '夜猫鸮')

    def test_group_is_suspect_only_when_every_member_is(self):
        from viewer.data import group_sightings
        both = group_sightings([self.view(self.suspect(), 0), self.view(self.suspect(), 1)])
        self.assertEqual([g['boss_suspect']['name'] for g in both], ['夜猫鸮'])
        plain = self.view(self.suspect(), 2)
        plain['boss_suspect'] = None  # 同一刷新点、但这条观测不靠近 boss
        mixed = group_sightings([self.view(self.suspect(), 0), plain])
        self.assertEqual([(g['member_count'], g['boss_suspect']) for g in mixed], [(2, None)])


if __name__ == '__main__':
    unittest.main()
