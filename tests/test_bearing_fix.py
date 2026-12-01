"""G52/G53：多帧方位线交会 + 吸附固定奇波刷新点 + boss 点位作为吸附竞争者。只测本次改动。"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))

import src.image.minimap_special_icon as msi  # noqa: E402
from src.map.bearing_fix import bearing_lines, estimate_bearing_fix, triangulate  # noqa: E402
from src.map.boss_sites import boss_sites  # noqa: E402
from src.map.discovery_journal import DiscoveryJournal  # noqa: E402
from test_special_minimap_regressions import FakeSightings, icon, special_frame  # noqa: E402

U = 3.2768
S = (1000., 500.)
#: 弗利斯小 boss 夜猫鸮，目录里 13.7m 外（西南）就有一个普通刷新点。
OWL = (-433.5, -875.2)
OWL_NEIGHBOUR = (-471.3, -899.5)


def at(origin, east_m, north_m):
    return (origin[0] + east_m * U, origin[1] + north_m * U)


def entry(pose, target, *, edge=True, error_m=2., noise_deg=0., verified=True, t=0.):
    dx, dy = target[0] - pose[0], target[1] - pose[1]
    return {'t': t, 'bearing_deg': (math.degrees(math.atan2(dx, dy)) + noise_deg) % 360,
            'edge_clamped': edge, 'apparent_m': 50. if edge else math.hypot(dx, dy) / U,
            'player_pose': list(pose), 'player_pose_uncertainty_units': error_m * U,
            'player_pose_verified': verified}


def spawns(*points):
    return [(f'p{i}', p) for i, p in enumerate(points)]


class TriangulationTests(unittest.TestCase):
    def test_two_edge_bearings_triangulate_and_snap_to_the_true_spawn(self):
        decoy_east, decoy_north = at(S, 25, 0), at(S, 0, 30)
        history = [entry(at(S, -120, 0), S, noise_deg=1.5, t=1.),
                   entry(at(S, 0, -100), S, noise_deg=-1.5, t=9.)]
        out = estimate_bearing_fix(history, spawns(decoy_east, S, decoy_north), U)
        self.assertEqual(out['fix']['status'], 'fixed')
        self.assertLess(math.dist(out['fix']['position'], S) / U, 8.)
        self.assertEqual(out['snap']['status'], 'unique')
        self.assertEqual(out['snap']['best']['position'], list(S))
        json.dumps(out, allow_nan=False)

    def test_single_bearing_snaps_only_when_one_spawn_lies_on_the_ray(self):
        pose = at(S, -100, 0)
        history = [entry(pose, S)]
        off_ray = at(pose, 100 * math.sin(math.radians(130)), 100 * math.cos(math.radians(130)))
        out = estimate_bearing_fix(history, spawns(S, off_ray), U)
        self.assertEqual(out['fix']['status'], 'single_bearing')
        self.assertEqual((out['snap']['status'], out['snap']['best']['position']), ('unique', list(S)))
        out = estimate_bearing_fix(history, spawns(S, at(pose, 150, 0)), U)
        self.assertEqual(out['snap']['status'], 'ambiguous')

    def test_edge_line_rules_out_spawns_inside_40m(self):
        pose = at(S, -90, 0)
        out = estimate_bearing_fix([entry(pose, S)], spawns(at(pose, 20, 0), S), U)
        self.assertEqual((out['snap']['status'], out['snap']['best']['position']), ('unique', list(S)))

    def test_interior_range_picks_the_spawn_at_that_distance(self):
        pose = at(S, -30, 0)
        out = estimate_bearing_fix([entry(pose, S, edge=False)], spawns(S, at(pose, 70, 0)), U)
        self.assertEqual((out['snap']['status'], out['snap']['best']['position']), ('unique', list(S)))

    def test_parallel_and_opposite_lines_are_not_a_fix(self):
        for poses in ((at(S, -100, 0), at(S, -130, 0)), (at(S, -100, 0), at(S, 100, 0))):
            with self.subTest(poses=poses):
                lines = bearing_lines([entry(p, S, t=i) for i, p in enumerate(poses)], U)
                self.assertEqual(len(lines), 2)
                result = triangulate(lines)
                self.assertEqual(result['status'], 'insufficient_spread')
                self.assertLess(result['spread_deg'], 1.)  # 对看 180° 也算同一条直线

    def test_intersection_behind_an_observer_is_rejected(self):
        a = {'origin': (0., 0.), 'bearing': 90., 'pose_m': 3., 'range_m': None, 'frames': 1, 't': 0}
        b = {'origin': (50., 50.), 'bearing': 0., 'pose_m': 3., 'range_m': None, 'frames': 1, 't': 1}
        self.assertEqual(triangulate([a, b])['status'], 'behind_observer')

    def test_unverified_or_uncertain_poses_are_ignored(self):
        pose = at(S, -100, 0)
        history = [entry(pose, S, verified=False), entry(pose, S, error_m=12.),
                   {**entry(pose, S), 'player_pose': [float('nan'), 0.]}]
        out = estimate_bearing_fix(history, spawns(S), U)
        self.assertEqual((out['lines'], out['snap']['status']), (0, 'no_lines'))

    def test_repeated_frames_from_one_pose_merge_into_one_line(self):
        pose = at(S, -100, 0)
        lines = bearing_lines([entry(pose, S, t=i, noise_deg=(-1) ** i) for i in range(6)], U)
        self.assertEqual([(len(lines), lines[0]['frames'])], [(1, 6)])

    def test_boss_icon_is_not_snapped_to_the_neighbouring_spawn(self):
        history = [entry(at(OWL, -100, 0), OWL)]
        # 没有 boss 竞争者时，指向 boss 的方位线会被“唯一”吸到 13.7m 外的普通刷新点上。
        self.assertEqual(estimate_bearing_fix(history, spawns(OWL_NEIGHBOUR), U)['snap']['status'], 'unique')
        out = estimate_bearing_fix(history, spawns(OWL, OWL_NEIGHBOUR), U, bosses=boss_sites('felis'))
        self.assertEqual(out['snap']['status'], 'boss')
        self.assertEqual((out['snap']['best']['name'], out['snap']['best']['part']), ('夜猫鸮', 'boss'))
        # 目录里与 boss 同坐标的条目被剔除，不会以“普通刷新点”身份再参赛。
        self.assertNotIn(list(OWL), [c['position'] for c in out['snap']['alternatives'] if c['kind'] == 'spawn'])
        json.dumps(out, allow_nan=False)

    def test_spawn_next_to_a_boss_is_ambiguous_not_unique(self):
        out = estimate_bearing_fix([entry(at(OWL, -100, 0), OWL_NEIGHBOUR)], spawns(OWL_NEIGHBOUR), U,
                                   bosses=boss_sites('felis'))
        self.assertEqual(out['snap']['status'], 'ambiguous')
        self.assertEqual(out['snap']['best']['position'], list(OWL_NEIGHBOUR))
        self.assertEqual(out['snap']['near_boss']['name'], '夜猫鸮')

    def test_reward_chest_north_of_the_boss_also_counts_as_the_boss(self):
        chest = at(OWL, 0, 24)
        out = estimate_bearing_fix([entry(at(OWL, -100, 24), chest), entry(at(OWL, 0, 124), chest, t=5.)],
                                   spawns(at(OWL, 60, 60)), U, bosses=boss_sites('felis'))
        self.assertEqual((out['snap']['status'], out['snap']['best']['part']), ('boss', 'chest'))


class JournalBearingFixTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.now = [100.]
        clock = SimpleNamespace(perf_counter=lambda: self.now[0], time=lambda: 1000. + self.now[0])
        self.log = Mock()
        self.journal = DiscoveryJournal(
            detector=SimpleNamespace(detect=lambda *_a, **_kw: []),
            sightings=FakeSightings(root / 'special_icons/sightings.json'),
            egg_path=root / 'eggs.json', map_id='felis', units_per_meter=U, radius_m=60.,
            report={}, log=self.log, ocr=Mock(return_value=[]), show_count=Mock(), clock=clock)
        self.frame = special_frame()

    def see_east(self, pose, spawn_points, frames=2):
        """玩家在 pose，目标在正东贴边：小地图 3 点钟方向圈边。"""
        self.journal.sightings.candidates = spawn_points
        cx, cy = msi.CENTER
        for _ in range(frames):
            self.now[0] += .35
            with patch('src.image.minimap_special_icon.detect_special_minimap',
                       return_value=[icon((cx + 70., cy), 'clear')]), \
                 patch('src.image.minimap_special_icon.detect_egg_minimap', return_value=[]), \
                 patch('src.image.minimap_special_icon.detect_world_marker', return_value=[]), \
                 patch('src.image.minimap_special_icon.detect_egg_world', return_value=[]):
                self.journal.capture(self.frame, force=True, pose=pose, pose_error=2. * U,
                                     pose_verified=True, frame_stamp=self.now[0])
        self.journal.flush()
        records = self.journal.sightings.records
        return records[0] if records else None

    def notifications(self):
        return [c.args[0] for c in self.log.call_args_list if c.kwargs.get('notify')]

    def test_edge_sighting_reports_the_snapped_spawn(self):
        pose = at(S, -100, 0)
        record = self.see_east(pose, spawns(S, at(pose, 0, 100)))
        self.assertEqual(record['bearing_track'][0]['edge_clamped'], True)
        self.assertEqual(record['bearing_fix']['snap']['status'], 'unique')
        self.assertEqual(record['bearing_fix']['snap']['best']['position'], list(S))
        self.assertNotIn('boss_site', record)
        self.assertNotIn('boss_site_blocks', self.journal.report)
        self.assertTrue(any('方位交会推测刷新点 x 1000.0 · y 500.0' in n for n in self.notifications()))
        json.dumps(record, allow_nan=False)

    def test_icon_on_a_boss_site_is_rejected_at_recognition(self):
        # 屏蔽区里没有普通刷新点（目录里只有 boss 本身）：直接丢弃。
        record = self.see_east(at(OWL, -100, 0), spawns(OWL))
        self.assertIsNone(record)
        self.assertEqual(self.journal.report['boss_site_blocks'], {'夜猫鸮': 2})
        self.assertEqual(self.journal.report['candidate_tracks']['rejected'], {'known_boss': 2})
        self.assertEqual(self.notifications(), [])

    def test_spawn_inside_the_boss_zone_is_kept_as_suspect(self):
        """夜猫鸮 13.7m 外有普通刷新点：分不清是 boss 还是真奇波，记为疑似、不通知、不丢。"""
        record = self.see_east(at(OWL, -100, 0), spawns(OWL, OWL_NEIGHBOUR))
        self.assertNotIn('boss_site', record)
        suspect = record['boss_suspect']
        self.assertEqual((suspect['name'], suspect['kind'], suspect['site']), ('夜猫鸮', 'minor', list(OWL)))
        self.assertEqual([s['position'] for s in suspect['spawns']], [list(OWL_NEIGHBOUR)])
        self.assertEqual(self.journal.report['boss_site_suspects'], {'夜猫鸮': 2})
        self.assertNotIn('boss_site_blocks', self.journal.report)
        self.assertEqual(self.notifications(), [])
        self.assertTrue(any('疑似特殊奇波' in c.args[0] and 'x -471.3 · y -899.5' in c.args[0]
                            for c in self.log.call_args_list))
        json.dumps(record, allow_nan=False)

    def test_unblocked_boss_icon_snaps_to_the_boss_and_is_not_notified(self):
        """识别阶段漏屏蔽（如当帧位姿误差大）时，吸附阶段仍认出是 boss，不报到别的刷新点。"""
        far = at(OWL, 0, -60)
        with patch('src.map.boss_sites.boss_rejection', return_value=None):
            record = self.see_east(at(OWL, -100, 0), spawns(far))
        self.assertEqual(record['bearing_fix']['snap']['status'], 'boss')
        self.assertEqual(record['boss_site'], {'name': '夜猫鸮', 'kind': 'minor', 'site': list(OWL),
                                               'how': 'bearing_snap'})
        self.assertNotIn('boss_suspect', record)
        self.assertEqual(self.notifications(), [])
        self.assertTrue(any('已知 boss 点位 夜猫鸮' in c.args[0] for c in self.log.call_args_list))

    def test_unblocked_boss_icon_next_to_a_spawn_becomes_suspect(self):
        with patch('src.map.boss_sites.boss_rejection', return_value=None):
            record = self.see_east(at(OWL, -100, 0), spawns(OWL_NEIGHBOUR))
        self.assertEqual(record['boss_suspect']['how'], 'bearing_snap')
        self.assertEqual(record['boss_suspect']['spawns'][0]['position'], list(OWL_NEIGHBOUR))
        self.assertEqual(self.notifications(), [])


if __name__ == '__main__':
    unittest.main()
