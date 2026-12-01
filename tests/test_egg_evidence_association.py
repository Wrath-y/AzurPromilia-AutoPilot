"""蛋证据来源隔离、时间单调、通知和只读地图投影；仅合成帧与临时目录。"""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from src.map.discovery_journal import DiscoveryJournal
from src.map.special_kibo_sightings import (
    observe_egg_sightings, project_egg_record, qualified_egg_triangulation,
)
from viewer.data import ViewerData, coordinate_view, sighting_view


class EggEvidenceAssociationTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        self.records = []

    def observe(self, centers, **kwargs):
        detections = [SimpleNamespace(center=c, edge_clamped=False) for c in centers]
        options = dict(units_per_meter=1., radius_m=60., pose=(10., 20.),
                       pose_verified=True, pose_error=1., timestamp=100.)
        options.update(kwargs)
        return observe_egg_sightings(self.records, detections, self.frame, **options)

    def test_world_marker_does_not_confirm_or_overwrite_minimap(self):
        self.observe([(164.5, 123.)], run_id='run-a', route_id='206', capture_timestamp=10.)
        minimap = deepcopy(self.records[0])
        new = self.observe([(900., 500.)], timestamp=101., world=True, pose=(30., 40.),
                           run_id='run-a', route_id='206', capture_timestamp=11.)
        self.assertEqual(len(new), 1)
        self.assertEqual(len(self.records), 2)
        self.assertEqual(self.records[0], minimap)
        world = self.records[1]
        self.assertEqual(world['source'], 'world_marker')
        self.assertTrue(world['world_confirmed'])
        self.assertIsNone(world['coordinate_anchor'])
        self.assertIsNone(world['world_estimate'])
        self.assertIsNone(world['icon']['bearing_deg'])
        self.assertEqual(world['first_observation']['player_pose'], (30., 40.))
        self.assertEqual(world['first_observation']['capture_timestamp'], 11.)
        self.assertNotEqual(world['image'], minimap['image'])
        self.assertEqual(minimap['coordinate_anchor']['route_id'], '206')

    def test_world_marker_cannot_attach_to_future_minimap(self):
        self.observe([(164.5, 123.)], timestamp=200.)
        before = deepcopy(self.records[0])
        self.observe([(800., 500.)], timestamp=100., world=True)
        self.assertEqual(self.records[0], before)
        self.assertEqual(self.records[1]['last_seen'], 100.)

    def test_same_source_unique_world_track_continues(self):
        self.observe([(800., 500.)], world=True)
        observed = []
        new = self.observe([(802., 501.)], world=True, timestamp=101., observed=observed)
        self.assertEqual(new, [])
        self.assertEqual(observed, self.records)
        self.assertEqual(self.records[0]['observations'], 2)
        self.assertEqual(self.records[0]['first_screen_xy'], [800., 500.])

    def test_ambiguous_world_tracks_do_not_choose_first(self):
        self.observe([(800., 500.), (820., 500.)], world=True)
        new = self.observe([(810., 500.)], world=True, timestamp=101.)
        self.assertEqual(len(new), 1)
        self.assertEqual([r['observations'] for r in self.records], [1, 1, 1])

    def test_older_or_repeated_source_frame_cannot_count_as_new_evidence(self):
        self.observe([(164.5, 123.)], capture_timestamp=10.)
        before = deepcopy(self.records)
        for timestamp, capture in ((99., 9.), (100., 10.), (101., 10.), (102., 9.)):
            with self.subTest(timestamp=timestamp, capture=capture):
                observed = []
                self.assertEqual(self.observe([(164.5, 123.)], timestamp=timestamp,
                                 capture_timestamp=capture, observed=observed), [])
                self.assertEqual(observed, [])
                self.assertEqual(self.records, before)

    def test_anchor_owns_original_metadata_and_route_changes_split_records(self):
        self.observe([(164.5, 123.)], run_id='a', route_id='206', capture_timestamp=10.)
        anchor = deepcopy(self.records[0]['coordinate_anchor'])
        self.observe([(166., 123.)], timestamp=101., pose_error=2., run_id='a',
                     route_id='206', capture_timestamp=11.)
        self.assertEqual(self.records[0]['coordinate_anchor'], anchor)
        self.assertEqual(self.records[0]['capture_timestamp'], 11.)
        self.observe([(166., 123.)], timestamp=102., run_id='a', route_id='207', capture_timestamp=12.)
        self.assertEqual(len(self.records), 2)
        self.assertEqual(self.records[0]['route_id'], '206')
        self.assertEqual(self.records[1]['route_id'], '207')

    def test_no_player_pose_fallback_for_unlocated_egg(self):
        self.observe([(800., 500.)], world=True)
        view = sighting_view(self.records[0], 'run', 0, 'felis', 1., egg=True)
        self.assertIsNone(view['position'])
        self.assertIsNone(view['player_pose'])
        self.assertFalse(view['position_allowed'])
        self.assertEqual(view['raw_record']['player_pose'], (10., 20.))
        self.assertEqual(view['projection_reason'], 'screen_marker_only')

    def test_legacy_mixed_fields_are_projected_without_touching_history(self):
        self.observe([(164.5, 123.)])
        mixed = deepcopy(self.records[0])
        mixed.update(coordinate_anchor=None, world_confirmed=True, world_marker_seen_at=101.,
                     scale_assumption=None, player_pose=[999., 888.], coordinate_status='screen_marker_only')
        before = deepcopy(mixed)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'eggs.json'
            path.write_text(json.dumps({'eggs': [mixed]}), encoding='utf-8')
            raw_bytes = path.read_bytes()
            projected = project_egg_record(mixed)
            view = sighting_view(mixed, 'run', 0, 'felis', 1., egg=True)
            self.assertIsNone(projected['player_pose'])
            self.assertFalse(projected['world_confirmed'])
            self.assertIsNone(view['position'])
            self.assertIsNone(view['player_pose'])
            self.assertEqual(view['raw_record'], before)
            self.assertEqual(path.read_bytes(), raw_bytes)
        self.assertEqual(mixed, before)

    def test_independent_qualified_anchor_survives_legacy_mixed_top_level(self):
        self.observe([(164.5, 123.)])
        mixed = deepcopy(self.records[0])
        expected = mixed['coordinate_anchor']['position']
        mixed.update(world_confirmed=True, world_marker_seen_at=101., player_pose=[999., 888.],
                     scale_assumption=None, coordinate_status='screen_marker_only')
        view = coordinate_view(mixed, 1., egg=True)
        self.assertTrue(view['position_allowed'])
        self.assertEqual(view['position'], list(expected))
        self.assertEqual(view['position_source'], 'coordinate_anchor')

    def test_legacy_world_estimate_requires_verified_source_pose_and_matching_pixels(self):
        self.observe([(164.5, 123.)])
        legacy = deepcopy(self.records[0])
        legacy.pop('coordinate_anchor')
        valid = coordinate_view(legacy, 1., egg=True)
        self.assertTrue(valid['position_allowed'])
        self.assertEqual(valid['position_source'], 'world_estimate')
        for bad in ({'player_pose_verified': False}, {'player_pose_uncertainty_units': 11.},
                    {'world_estimate': [999., 999.]}):
            with self.subTest(bad=bad):
                self.assertFalse(coordinate_view({**legacy, **bad}, 1., egg=True)['position_allowed'])

    def test_triangulation_requires_replayable_geometry(self):
        from src.map.bearing_fix import estimate_egg_triangulation
        target = (0., 60.)
        history = []
        for t, origin in enumerate(((-30., 0.), (0., 0.), (30., 0.)), 100):
            history.append(dict(t=float(t), source='minimap', player_pose=list(origin),
                player_pose_verified=True, player_pose_uncertainty_units=1., apparent_m=50.,
                edge_clamped=True, bearing_deg=math.degrees(math.atan2(
                    target[0] - origin[0], target[1] - origin[1])) % 360))
        fix = estimate_egg_triangulation(history, 1.)
        record = dict(source='minimap', coordinate_anchor=None, last_seen=102.,
                      bearing_track=history, triangulated_position=fix)
        self.assertEqual(fix['status'], 'fixed')
        self.assertIsNotNone(qualified_egg_triangulation(record, 1.))
        self.assertEqual(coordinate_view(record, 1., egg=True)['position'], fix['position'])
        for bad in ({'bearing_track': []}, {'source': 'world_marker'},
                    {'triangulated_position': {**fix, 'position': [100., 100.]}},
                    {'triangulated_position': {**fix, 'status': 'insufficient_geometry'}}):
            with self.subTest(bad=bad):
                self.assertFalse(coordinate_view({**record, **bad}, 1., egg=True)['position_allowed'])

    def test_viewer_egg_endpoint_preserves_files_and_blocks_reclassified_pose_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            map_path = root / 'assets/map/felis.json'
            map_path.parent.mkdir(parents=True)
            map_path.write_text(json.dumps({'name': '弗利斯城邦', 'world_size': [4096, 4096],
                'boundary': [[-2000, -2000], [2000, -2000], [2000, 2000], [-2000, 2000]]}), encoding='utf-8')
            run = root / 'checkpoints/short_full_patrol/run'
            (run / 'special_icons').mkdir(parents=True)
            raw = {'id': 'unlocated', 'source': 'minimap', 'first_seen': 100., 'last_seen': 101.,
                   'observations': 2, 'player_pose': [246., 2387.], 'world_confirmed': True,
                   'coordinate_anchor': None, 'coordinate_status': 'screen_marker_only'}
            (run / 'eggs.json').write_text(json.dumps({'map_id': 'felis', 'eggs': [raw]}), encoding='utf-8')
            (run / 'special_icons/sightings.json').write_text(json.dumps({'map_id': 'felis',
                'sightings': [{'id': 'reclassified', 'classification': 'egg', 'first_seen': 100.,
                               'last_seen': 101., 'player_pose': [300., 2400.]}]}), encoding='utf-8')
            before = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            viewer = ViewerData(root=root, create_baseline=False)
            result = viewer.all_eggs('felis')
            self.assertEqual(result['located_count'], 0)
            self.assertEqual(result['unlocated_count'], 2)
            for view in result['records']:
                self.assertIsNone(view['position'])
                self.assertIsNone(view['world_estimate'])
                self.assertIsNone(view['player_pose'])
                self.assertFalse(view['position_allowed'])
                self.assertIsNotNone(view['raw_record']['player_pose'])
            after = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            self.assertEqual(before, after)

    def test_reclassified_nonzero_anchor_uses_its_own_pose_and_capture_time(self):
        self.observe([(164.5, 123.)], run_id='run', route_id='206', capture_timestamp=10.)
        original = deepcopy(self.records[0])
        expected = list(original['coordinate_anchor']['position'])
        self.assertNotEqual(expected, list(original['coordinate_anchor']['player_pose']))
        original.update(classification='special_kibo_candidate', last_seen=101.,
                        estimated_world=[999., 999.], player_pose=[300., 2400.],
                        player_pose_verified=False, icon={'pixel_offset': [70., 0.]})
        original.pop('world_estimate')
        variants = [original]
        for identity, invalid in (('anchor-no-time', {'timestamp': None}),
                                  ('anchor-unverified', {'player_pose_verified': False})):
            record = deepcopy(original)
            record['id'] = identity
            record['coordinate_anchor'].update(invalid)
            variants.append(record)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            map_path = root / 'assets/map/felis.json'
            map_path.parent.mkdir(parents=True)
            map_path.write_text(json.dumps({'name': '弗利斯城邦', 'world_size': [4096, 4096],
                'boundary': [[-2000, -2000], [2000, -2000], [2000, 2000], [-2000, 2000]]}), encoding='utf-8')
            directory = root / 'checkpoints/short_full_patrol/run/special_icons'
            directory.mkdir(parents=True)
            (directory / 'sightings.json').write_text(json.dumps({
                'map_id': 'felis', 'units_per_meter': 1., 'sightings': variants}), encoding='utf-8')
            (directory / 'classifications.json').write_text(json.dumps({'schema': 1,
                'records': {r['id']: {'classification': 'egg'} for r in variants}}), encoding='utf-8')
            before = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            viewer = ViewerData(root=root, create_baseline=False)
            sightings = {r['id']: r for r in viewer.all_sightings('felis')['sightings']}
            result = viewer.all_eggs('felis')
            eggs = {r['id']: r for r in result['records']}
            egg = eggs[original['id']]
            self.assertEqual(result['located_count'], 1)
            self.assertEqual(result['unlocated_count'], 2)
            self.assertTrue(egg['position_allowed'])
            self.assertEqual(egg['position'], expected)
            self.assertEqual(egg['world_estimate'], expected)
            self.assertEqual(egg['position_source'], 'coordinate_anchor')
            self.assertEqual(egg['position_timestamp'], 100.)
            self.assertEqual(egg['position_provenance']['player_pose'], [10., 20.])
            self.assertEqual(egg['raw_record']['coordinate_anchor']['capture_timestamp'], 10.)
            self.assertEqual(egg['latest_observation_gate']['reason'], 'outside_trusted_radius')
            self.assertIsNone(egg['player_pose'])
            for key in ('position', 'position_gate', 'position_provenance', 'ref', 'raw_record',
                        'source_provenance', 'classification_provenance'):
                self.assertEqual(egg[key], sightings[original['id']][key], key)
            for identity, reason in (('anchor-no-time', 'missing_coordinate_timestamp'),
                                     ('anchor-unverified', 'pose_unverified')):
                self.assertFalse(eggs[identity]['position_allowed'])
                self.assertIsNone(eggs[identity]['position'])
                self.assertEqual(eggs[identity]['projection_reason'], reason)
            self.assertEqual({p.relative_to(root): p.read_bytes()
                              for p in root.rglob('*') if p.is_file()}, before)

    def journal(self):
        journal = DiscoveryJournal.__new__(DiscoveryJournal)
        journal.eggs = self.records
        journal.units = 1.
        journal.radius_m = 60.
        journal._clock = SimpleNamespace(time=lambda: 100.)
        journal._log = Mock()
        journal._egg_dirty = False
        journal._egg_pending_evidence = []
        journal._egg_notify_last = 0.
        journal._egg_notified_ids = set()
        journal.report = {'run_id': 'run', 'current_route': {'route_id': '206'}}
        return journal

    def test_only_current_world_record_notifies(self):
        self.observe([(164.5, 123.)])
        old_id = self.records[0]['id']
        journal = self.journal()
        journal.record_eggs([((900., 500.), 1., 1.)], self.frame, world=True, timestamp=101.)
        self.assertEqual(journal._log.call_count, 1)
        self.assertNotIn(old_id, journal._egg_notified_ids)
        self.assertEqual(journal._egg_notified_ids, {self.records[-1]['id']})
        self.assertIn('世界浮标', journal._log.call_args.args[0])
        self.assertFalse(self.records[0].get('world_confirmed', False))
        journal.record_eggs([], self.frame, world=True, timestamp=120.)
        self.assertEqual(journal._log.call_count, 1)

    def test_throttled_record_remains_eligible_for_notification_on_next_hit(self):
        journal = self.journal()
        detections = [((164.5, 123.), 1., 1.)]
        journal._egg_notify_last = 95.
        journal.record_eggs(detections, self.frame, pose=(10., 20.), pose_verified=True, timestamp=100.)
        self.assertEqual(journal._egg_notified_ids, set())
        journal.record_eggs(detections, self.frame, pose=(10., 20.), pose_verified=True, timestamp=106.)
        self.assertEqual(journal._log.call_count, 1)
        self.assertFalse(self.records[0]['unconfirmed'])


if __name__ == '__main__':
    unittest.main()
