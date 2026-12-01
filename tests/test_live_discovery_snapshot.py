"""实时发现仅在内存发布；全部数据根为临时目录，不触碰用户文件或游戏输入。"""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from skibo.server.api import Api
from src.autopilot.localizer import Fix
from src.map.discovery_journal import DiscoveryJournal, LIVE_RECORD_LIMIT, LIVE_KIND_BYTES
from src.map.special_kibo_sightings import SpecialKiboSightings
from tests.test_icon_tracking import _frame, _special
from tests.test_site_binding_viewer import binding_record
from viewer.data import ViewerData


class LiveDiscoverySnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.run = self.root / 'checkpoints/short_full_patrol/run'
        self.clock = SimpleNamespace(now=10.)
        self.clock.perf_counter = lambda: self.clock.now
        self.clock.time = lambda: 1_800_000_000. + self.clock.now
        self.journal = DiscoveryJournal(detector=SimpleNamespace(detect=lambda *a, **k: []),
            sightings=SimpleNamespace(path=self.run / 'special_icons/sightings.json', records=[]),
            egg_path=self.run / 'eggs.json', map_id='fixture', units_per_meter=1., radius_m=60.,
            report={}, log=Mock(), ocr=Mock(), show_count=Mock(), clock=self.clock, boss_sites=[],
            fixed_catalog=dict(status='ok', map_id='fixture', fingerprint='a'*64, eggs=[],
                habitats=[dict(site_id='habitat1', kind='habitat', position=[29., 0.])]))
        self.viewer = ViewerData(self.root, create_baseline=False,
            live_snapshot_provider=lambda: self.journal.live_snapshot)
        self.viewer.maps['fixture'] = SimpleNamespace(name='fixture')
        self.viewer._map_names['fixture'] = ('fixture',)

    def write(self, run, kind, rows, **extra):
        relative = 'special_icons/sightings.json' if kind == 'sightings' else 'eggs.json'
        path = self.root / 'checkpoints/short_full_patrol' / run / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(map_id='fixture', units_per_meter=1., **{kind: rows}, **extra)), encoding='utf-8')
        return path

    def publish(self, *, route='r'):
        self.journal._live_context = ('run', route)
        self.journal._publish_live_snapshot()
        return self.journal.live_snapshot

    def tree(self):
        return {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}

    def test_current_run_replaced_old_run_preserved_both_kinds_and_no_writes(self):
        special = binding_record(label='special', route='r')
        special.update(candidate_spawns=[], player_pose_verified=False, candidate_status='sensed_only')
        egg = binding_record(route='r')
        egg.update(unconfirmed=False)
        self.journal.sightings.records = [special]
        self.journal.eggs = [egg]
        for kind, row in (('sightings', special), ('eggs', egg)):
            saved = deepcopy(row)
            saved['observations'] = 1
            self.write('run', kind, [saved, dict(saved, id='disk-only')])
            self.write('old', kind, [dict(row, id='old')])
        before = self.tree()
        self.publish()
        for kind, method, key in (('sightings', self.viewer.all_sightings, 'sightings'),
                                   ('eggs', self.viewer.all_eggs, 'records')):
            data = method('fixture')
            self.assertEqual(len(data[key]), 2, kind)
            live = next(row for row in data[key] if row['run_id'] == 'run')
            old = next(row for row in data[key] if row['run_id'] == 'old')
            self.assertEqual(live['observations'], 2)
            self.assertEqual(live['source_provenance']['storage'], 'live')
            self.assertFalse(live['source_provenance']['persisted'])
            self.assertEqual(live['source_provenance']['json_pointer'], f'/{kind}/0')
            self.assertNotIn('storage', old['source_provenance'])
            self.assertEqual(data['live_snapshot']['record_count'], 1)
        self.assertEqual(self.viewer._sighting_records('fixture', 'old')[0]['id'], 'old')
        self.assertEqual(self.tree(), before)

    def test_no_snapshot_and_disabled_use_unchanged_disk_behavior(self):
        self.write('run', 'sightings', [dict(id='disk')])
        expected = self.viewer.all_sightings('fixture')
        self.journal.sightings.records = [dict(id='memory')]
        self.journal.live_snapshot_enabled = False
        self.publish()
        self.assertIsNone(self.journal.live_snapshot)
        self.assertEqual(self.viewer.all_sightings('fixture'), expected)
        plain = ViewerData(self.root, create_baseline=False)
        plain.maps['fixture'] = SimpleNamespace(name='fixture')
        self.assertEqual(plain.all_sightings('fixture'), expected)

    def test_snapshot_detached_immutable_and_viewer_result_not_shared(self):
        self.journal.sightings.records = [dict(id='live', icon={'center': [10, 20]})]
        snapshot = self.publish()
        with self.assertRaises(FrozenInstanceError):
            snapshot.run_id = 'other'
        self.journal.sightings.records[0]['icon']['center'][0] = 99
        self.assertEqual(json.loads(snapshot.sightings[0][1])['icon']['center'], [10, 20])
        first = self.viewer.all_sightings('fixture')
        first['sightings'][0]['raw_record']['icon']['center'][0] = 500
        self.assertEqual(self.viewer.all_sightings('fixture')['sightings'][0]['raw_record']['icon']['center'], [10, 20])

    def test_record_and_byte_bounds_keep_original_indexes_and_report_empty_truncation(self):
        self.journal.eggs = [dict(id=str(i), first_seen=i, last_seen=i, observations=1,
                                 classification='egg', map_id='fixture') for i in range(300)]
        snapshot = self.publish()
        self.assertEqual(len(snapshot.eggs), LIVE_RECORD_LIMIT)
        self.assertEqual(snapshot.eggs[0][0], 44)
        data = self.viewer.all_eggs('fixture')
        self.assertTrue(data['live_snapshot']['truncated'])
        self.assertEqual(data['live_snapshot']['omitted_count'], 44)
        self.assertEqual(data['records'][0]['record_index'], 44)
        self.assertEqual(data['records'][0]['ref'], 'run:egg:44')
        self.assertEqual(data['records'][0]['source_provenance']['json_pointer'], '/eggs/44')
        self.write('run', 'eggs', [dict(id='stale_disk')])
        self.journal.eggs = [dict(id='oversize', payload='x'*(LIVE_KIND_BYTES+1))]
        snapshot = self.publish()
        self.assertEqual(snapshot.eggs, ())
        truncated = self.viewer.all_eggs('fixture')
        self.assertEqual(truncated['live_snapshot']['omitted_count'], 1)
        self.assertEqual(truncated['records'], [])

    def test_capture_and_later_same_frame_fix_publish_without_flush(self):
        store = SpecialKiboSightings(self.run / 'special_icons', map_id='fixture', units_per_meter=1.)
        self.journal.sightings = store
        self.journal.configure_shared_icon_tracking(True, variant='multitracked')
        self.journal.configure_site_binding(True, variant='catalog_site')
        frame, center = _frame([(186.9, 123.)]), (186.9, 123.)
        before = self.tree()
        with patch('src.image.minimap_special_icon.detect_special_minimap', return_value=[_special(center)]), \
                patch('src.image.minimap_special_icon.can_exclude_special_minimap', return_value=False), \
                patch('src.image.minimap_special_icon.detect_egg_minimap', return_value=[]), \
                patch.object(self.journal, 'flush', side_effect=AssertionError('不应落盘')), \
                patch.object(store, 'flush', side_effect=AssertionError('不应落盘')):
            for i in range(2):
                self.clock.now = 10. + i*.4
                source = dict(frame_id=f'f{i}', captured_at=self.clock.now, run_id='run', route_id='r',
                              map_id='fixture', icon_epoch=self.journal.shared_icon_epoch)
                self.journal.register_icon_source(source)
                self.journal.capture(frame, force=True, frame_id=f'f{i}', frame_stamp=self.clock.now,
                                     run_id='run', route_id='r', pose=(0., 0.), pose_verified=False)
                if i == 1:
                    unlocated = self.viewer.all_sightings('fixture')
                    self.assertEqual(unlocated['located_count'], 0)
                    self.assertIsNone(unlocated['sightings'][0]['position'])
                    self.assertEqual(unlocated['sightings'][0]['coordinate_status'], 'sensed_only')
                    awaiting = self.journal.live_snapshot
                self.journal.accept_binding_fix(Fix((0., 0.), 1., self.clock.now, accepted=True))
                self.journal.drain_binding_fixes()
        self.assertIsNot(self.journal.live_snapshot, awaiting)
        data = self.viewer.all_sightings('fixture')
        self.assertEqual(data['located_count'], 1)
        row = data['sightings'][0]
        self.assertEqual(row['raw_record']['candidate_spawns'], [])
        self.assertFalse(row['raw_record']['player_pose_verified'])
        self.assertFalse(row['excluded_from_special'])
        self.assertEqual(row['position'], [29., 0.])
        self.assertEqual(row['coordinate_status'], 'catalog_associated')
        self.assertFalse(row['position_provenance']['measurement'])
        self.assertFalse(row['position_provenance']['human_confirmed'])
        self.assertEqual(self.tree(), before)
        stats = self.journal.report['recognition_timing']
        self.assertEqual(stats['strict_special_candidates'], 2)
        self.assertEqual(stats['confirmed_special'], 1)
        self.assertEqual(stats['strict_egg_candidates'], 0)
        self.assertEqual(stats['last_source']['frame_id'], 'f1')

    def test_pending_egg_not_counted_as_located_and_bearing_remains_unlocated(self):
        pending = binding_record(route='r')
        pending.update(observations=1, unconfirmed=True)
        bearing = dict(id='bearing', classification='egg', source='minimap', first_seen=1000.,
                       last_seen=1001., observations=2, coordinate_anchor=None, map_id='fixture')
        self.journal.eggs = [pending, bearing]
        self.publish()
        data = self.viewer.all_eggs('fixture')
        self.assertEqual(data['pending_count'], 1)
        self.assertEqual(data['located_count'], 0)
        self.assertEqual(data['unlocated_count'], 1)
        self.assertEqual(data['pending'][0]['discovery_state'], 'pending')
        self.assertTrue(all(group['position'] is None for group in data['groups']))

    def test_catalog_empty_candidates_exception_preserves_all_other_gates(self):
        original = binding_record(label='special', route='r')
        original.update(candidate_spawns=[], player_pose_verified=False)
        for case in ('valid', 'tampered', 'boss', 'classification', 'cross_refresh'):
            row = deepcopy(original)
            if case == 'tampered':
                row['fixed_site_binding']['position'] = [99., 99.]
            elif case == 'boss':
                row['boss_site'] = dict(name='boss', site=[29., 0.])
            elif case == 'classification':
                self.write('run', 'sightings', [])
                (self.run / 'special_icons/classifications.json').write_text(json.dumps(
                    dict(schema=1, records={'run': {'classification': 'background'}})), encoding='utf-8')
            elif case == 'cross_refresh':
                row['last_seen'] += 86400.
            self.journal.sightings.records = [row]
            self.publish()
            data = self.viewer.all_sightings('fixture')
            if case == 'valid':
                self.assertEqual(data['located_count'], 1)
            else:
                self.assertEqual(data['located_count'], 0, case)
            if case == 'classification':
                (self.run / 'special_icons/classifications.json').unlink()

    def test_wrong_root_map_and_traversal_snapshot_never_replace_disk(self):
        self.write('run', 'sightings', [dict(id='disk')])
        self.journal.sightings.records = [dict(id='memory')]
        snapshot = self.publish()
        for changes in (dict(map_id='other'), dict(run_id='../run'),
                        dict(sightings_path=str(self.root / 'elsewhere/sightings.json'))):
            self.journal._live_snapshot = replace(snapshot, **changes)
            self.assertEqual(self.viewer.all_sightings('fixture')['sightings'][0]['id'], 'disk')

    def test_api_only_current_live_run_route_and_enabled_task_and_finalization(self):
        self.journal.sightings.records = [dict(id='live')]
        snapshot = self.publish()
        task = SimpleNamespace(enabled=True, _discoveries=self.journal, _first_out=self.run,
                               _first_report={}, _patrol_active_route_id='r')
        api = Api.__new__(Api)
        api.runtime = SimpleNamespace(task=task)
        api.root, api._lock, api._viewer = self.root, threading.RLock(), None
        self.assertIs(api._live_discovery_snapshot(), snapshot)
        self.assertIsNotNone(api._vd()._live_snapshot_provider)
        api._viewer.maps['fixture'] = SimpleNamespace(name='fixture')
        api._viewer._map_names['fixture'] = ('fixture',)
        self.assertEqual(api.sightings('fixture')['data']['sightings'][0]['id'], 'live')
        for field, value in (('enabled', False), ('_first_out', self.run.with_name('next')),
                             ('_patrol_active_route_id', 'next'), ('_first_report', {'finalized': True})):
            old = getattr(task, field)
            setattr(task, field, value)
            self.assertIsNone(api._live_discovery_snapshot(), field)
            setattr(task, field, old)
        api.runtime.task = None
        self.assertIsNone(api._live_discovery_snapshot())
        api.runtime.task = task
        self.journal.reset_shared_icon_tracking('route_or_map_changed')
        self.assertIsNone(api._live_discovery_snapshot())

    def test_invalid_json_revokes_previous_snapshot_without_interrupting(self):
        self.journal.sightings.records = [dict(id='valid')]
        self.publish()
        self.assertIsNotNone(self.journal.live_snapshot)
        for invalid in (float('nan'), float('inf'), object()):
            self.journal.sightings.records[0]['invalid'] = invalid
            self.publish()
            self.assertIsNone(self.journal.live_snapshot)
            self.assertEqual(self.journal.report['live_discovery_snapshot']['status'], 'unavailable')
        self.journal.sightings.records[0].pop('invalid')
        self.publish()
        self.assertEqual(self.journal.report['live_discovery_snapshot']['status'], 'ready')

    def test_reader_does_not_wait_for_recognition_lock(self):
        snapshot = self.publish()
        entered, release = threading.Event(), threading.Event()
        def hold():
            with self.journal._shared_runtime.lock:
                entered.set()
                release.wait(3.)
        thread = threading.Thread(target=hold)
        thread.start()
        self.assertTrue(entered.wait(2.))
        try:
            self.assertIs(self.journal.live_snapshot, snapshot)
            self.journal.drain_binding_fixes()
            self.assertIs(self.journal.live_snapshot, snapshot)
            self.assertEqual(self.viewer.all_sightings('fixture')['count'], 0)
        finally:
            release.set()
            thread.join(3.)


if __name__ == '__main__':
    unittest.main()
