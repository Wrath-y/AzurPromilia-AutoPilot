"""蛋共用记录入口的固定Boss坐标审查；只用假帧、假时钟和临时目录。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.map.boss_sites import egg_boss_verdict
from src.map.discovery_journal import DiscoveryJournal


class EggBossCoordinatesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.now = 100.
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        self.sites = [dict(name='固定小Boss', x=30., y=0., kind='minor')]
        self.center = (144.5+30.*84.8/60., 123.)
        self.detect = [SimpleNamespace(center=self.center, edge_clamped=False)]
        self.journal = DiscoveryJournal(detector=SimpleNamespace(detect=Mock(return_value=[])),
            sightings=None, egg_path=self.root/'eggs.json', map_id='synthetic',
            units_per_meter=1., radius_m=60., report={'run_id': 'run'}, log=Mock(),
            ocr=Mock(), show_count=Mock(), boss_sites=self.sites,
            snapshot_dir=self.root/'candidates',
            clock=SimpleNamespace(perf_counter=lambda: self.now, time=lambda: 1000.+self.now))
        for name, value in (('src.image.minimap_special_icon.classify_minimap_candidate', 'unknown'),
                            ('src.perception.egg_structure.egg_candidate_evidence', {'shell': False})):
            context = patch(name, return_value=value)
            self.enterContext(context)

    def record(self, **changes):
        values = dict(pose=(0., 0.), pose_error=1., pose_verified=True,
                      timestamp=1000.+self.now, capture_timestamp=self.now,
                      run_id='run', route_id='202')
        values.update(changes)
        self.journal.record_eggs(self.detect, self.frame, **values)

    def verdict(self, **changes):
        options = dict(edge_clamped=False, pixel_radius=84.8, radius_m=60., units_per_meter=1.,
                       pose=(0., 0.), pose_error=1., pose_verified=True, sites=self.sites)
        options.update(changes)
        return egg_boss_verdict((self.center[0]-144.5, 0.), **options)

    def test_precise_fixed_point_is_excluded_at_shared_record_entry(self):
        self.record()
        self.assertEqual(self.journal.eggs, [])
        self.assertEqual(self.journal.report['egg_boss_checks']['excluded'], 1)
        self.assertEqual(self.journal.report['egg_boss_checks']['recent'][0]['verdict']['name'], '固定小Boss')
        self.journal._log.assert_not_called()

    def test_unverified_missing_or_stale_pose_cannot_hard_exclude(self):
        for changes in ({'pose_verified': False}, {'pose': None}, {'pose_error': 20.},
                        {'capture_timestamp': self.now-1.}):
            with self.subTest(changes=changes):
                self.journal.eggs.clear()
                self.record(**changes)
                self.assertEqual(len(self.journal.eggs), 1)
        self.assertEqual(self.journal.report['egg_boss_checks']['excluded'], 0)

    def test_edge_bearing_never_excludes_a_same_direction_egg(self):
        self.assertEqual(self.verdict(edge_clamped=True, pose=(-70., 0.))['status'], 'suspect')

    def test_nearby_egg_is_not_removed_by_wide_boss_capsule(self):
        verdict = self.verdict(pose=(9., 0.))
        self.assertEqual(verdict['status'], 'suspect')
        self.assertEqual(verdict['reason'], 'near_boss_but_not_same_point')
        self.record(pose=(9., 0.))
        self.assertEqual(len(self.journal.eggs), 1)
        self.assertEqual(self.journal.eggs[0]['boss_coordinate_check']['status'], 'suspect')

    def test_clear_egg_shell_is_a_conflict_not_an_automatic_boss_deletion(self):
        self.assertEqual(self.verdict(shell_evidence=True)['reason'], 'egg_shell_conflicts_with_boss_site')
        with patch('src.perception.egg_structure.egg_candidate_evidence', return_value={'shell': True}):
            self.record()
        self.assertEqual(len(self.journal.eggs), 1)
        self.assertEqual(self.journal.eggs[0]['boss_coordinate_check']['reason'], 'egg_shell_conflicts_with_boss_site')
        self.journal._log.assert_not_called()

    def test_world_source_is_not_projected_into_boss_coordinates(self):
        self.record(world=True)
        self.assertEqual(len(self.journal.eggs), 1)
        self.assertEqual(self.journal.eggs[0]['source'], 'world_marker')
        self.assertNotIn('egg_boss_checks', self.journal.report)
        self.assertNotIn('boss_coordinate_check', self.journal.eggs[0])

    def test_red_blue_teleport_sites_use_the_same_geometry_contract(self):
        for kind in ('minor', 'teleport'):
            with self.subTest(kind=kind):
                self.assertEqual(self.verdict(sites=[dict(self.sites[0], kind=kind)])['status'], 'excluded')


if __name__ == '__main__':
    unittest.main()
