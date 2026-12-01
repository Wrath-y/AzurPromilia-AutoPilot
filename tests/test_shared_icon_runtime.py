"""共享图标生产接线合同；仅内存帧/目录，不发送游戏输入。"""
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.map.discovery_journal import DiscoveryJournal
from src.perception.icon_tracking import SharedIconTracker


class SharedIconRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.clock = SimpleNamespace(now=10.)
        self.clock.perf_counter = lambda: self.clock.now
        self.clock.time = lambda: 1_800_000_000. + self.clock.now
        self.journal = DiscoveryJournal(detector=SimpleNamespace(detect=lambda *a, **k: []),
            sightings=SimpleNamespace(records=[], candidates=[]), egg_path=None,
            map_id='island', units_per_meter=1., radius_m=60., report={}, log=Mock(),
            ocr=Mock(), show_count=Mock(), clock=self.clock, boss_sites=[], snapshot_dir=Path('unused-snapshots'),
            fixed_catalog=dict(status='ok', map_id='island', fingerprint='a'*64,
                eggs=[dict(site_id='egg1', kind='egg', position=[20., 0.])], habitats=[]))
        self.journal.configure_shared_icon_tracking(True)
        self.journal.configure_site_binding(True)
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        self.center = [144.5 + 20./60.*84.8, 123.]

    def source(self, stamp=10., fid='run:1'):
        source = dict(frame_id=fid, captured_at=stamp, run_id='run', route_id='r1',
            map_id='island', icon_epoch=self.journal.shared_icon_epoch)
        self.journal.register_icon_source(source)
        return source

    def fix(self, stamp=10.):
        return SimpleNamespace(accepted=True, captured_at=stamp, position=(0., 0.), sigma=1.)

    def observation(self, record, stamp=10., fid='run:1'):
        self.journal._queue_binding('egg', record, frame_id=fid, captured_at=stamp,
            run_id='run', route_id='r1', frame_size=[1920, 1080], center=self.center,
            observation_time=1_800_000_000.+stamp)

    def source_ok(self, stamp=10., fid='run:1'):
        return self.journal._shared_source(self.frame, frame_id=fid, captured_at=stamp,
            run_id='run', route_id='r1')

    def test_fix_before_detection_pairs_original_frame(self):
        self.source()
        self.journal.accept_binding_fix(self.fix())
        self.journal.drain_binding_fixes()
        record = {}
        self.observation(record)
        self.assertEqual(record['fixed_site_binding']['status'], 'pending')
        self.assertEqual(record['fixed_site_binding_source']['frame_id'], 'run:1')
        self.assertFalse(record['fixed_site_binding_source']['pose']['absolute_verified'])

    def test_detection_before_fix_is_consumed_without_new_image(self):
        self.source()
        record = {}
        self.observation(record)
        self.assertNotIn('fixed_site_binding', record)
        self.journal.accept_binding_fix(self.fix())
        self.journal.drain_binding_fixes()
        self.assertEqual(record['fixed_site_binding_source']['captured_at'], 10.)
        self.assertEqual(len(self.journal._shared_runtime.pending), 0)

    def test_two_original_frames_bind_catalog_without_claiming_measurement(self):
        record = {}
        for stamp, fid in ((10., 'run:1'), (10.2, 'run:2')):
            self.clock.now = stamp
            self.source(stamp, fid)
            self.observation(record, stamp, fid)
            self.journal.accept_binding_fix(self.fix(stamp))
            self.journal.drain_binding_fixes()
        binding = record['fixed_site_binding']
        self.assertEqual(binding['status'], 'catalog_associated')
        self.assertEqual(binding['position_source'], 'fixed_site_catalog')
        self.assertFalse(binding['measurement'])

    def test_pooled_binding_retains_confirmed_site_on_later_edge_frame(self):
        from copy import deepcopy
        self.journal.configure_site_binding(True, variant='catalog_site')
        record = {}
        for stamp, fid in ((10., 'run:1'), (10.2, 'run:2')):
            self.clock.now = stamp
            self.source(stamp, fid)
            self.observation(record, stamp, fid)
            self.journal.accept_binding_fix(self.fix(stamp))
            self.journal.drain_binding_fixes()
        binding = deepcopy(record['fixed_site_binding'])
        retained = deepcopy(record['fixed_site_binding_source'])
        self.clock.now = 10.4
        source = self.source(10.4, 'run:3')
        record.update(frame_id='run:3', capture_timestamp=10.4)
        self.journal._bind_record(label='egg', record=record, source=source,
            frame_size=[1920, 1080], center=[213., 123.],
            observation_time=1_800_000_010.4, track_id=None,
            pose_evidence=dict(position=[-80., 0.], stamp=10.4, frame_id='run:3',
                source='minimap_sift', uncertainty_units=3., absolute_verified=False, north_up=True))
        self.assertEqual(record['fixed_site_binding'], binding)
        self.assertEqual(record['fixed_site_binding_source'], retained)
        self.assertEqual(self.journal.report['fixed_site_binding']['diagnostics']['status'], 'catalog_associated')
        self.assertEqual(record['fixed_site_binding']['reason'], 'two_unique_near_center_frames')

    def test_old_fix_does_not_attach_to_new_record_image(self):
        self.source()
        record = {}
        self.observation(record)
        record.update(frame_id='run:2', capture_timestamp=10.2)
        self.journal.accept_binding_fix(self.fix())
        self.journal.drain_binding_fixes()
        self.assertNotIn('fixed_site_binding', record)

    def test_busy_capture_never_blocks_fix_offer_and_keeps_source(self):
        self.source()
        entered, release, offered = threading.Event(), threading.Event(), threading.Event()
        def hold():
            with self.journal._shared_runtime.lock:
                entered.set()
                release.wait(2.)
        worker = threading.Thread(target=hold)
        worker.start()
        self.assertTrue(entered.wait(1.))
        sender = threading.Thread(target=lambda: (self.journal.accept_binding_fix(self.fix()), offered.set()))
        sender.start()
        try:
            self.assertTrue(offered.wait(.2))
            self.assertEqual(len(self.journal._shared_runtime.incoming), 1)
        finally:
            release.set()
            worker.join(2.)
            sender.join(2.)
        self.journal.drain_binding_fixes()
        self.assertEqual(self.journal._shared_runtime.fixes[10.]['frame_id'], 'run:1')

    def test_reset_revokes_all_frozen_sources(self):
        self.source()
        self.journal.accept_binding_fix(self.fix())
        self.journal.reset_shared_icon_tracking('teleport')
        self.journal.drain_binding_fixes()
        self.assertFalse(self.journal._shared_runtime.sources)
        self.assertFalse(self.journal._shared_runtime.fixes)
        self.assertFalse(self.source_ok())

    def test_missing_duplicate_stale_sources_cannot_vote(self):
        self.assertFalse(self.source_ok(fid=None))
        self.assertEqual(self.journal.report['shared_icon_tracking']['diagnostics']['status'], 'missing_source_identity')
        self.assertTrue(self.source_ok())
        self.assertFalse(self.source_ok())
        self.clock.now = 11.
        self.assertFalse(self.source_ok(stamp=10.1, fid='run:2'))

    def test_pending_and_confirmed_tracking_reach_real_journal_sinks(self):
        icon = SimpleNamespace(center=tuple(self.center), mode='clear', edge_clamped=False)
        evidence = dict(track_id=1, label='special', frame_id='run:2', captured_at=10.2,
            center=self.center, source_history=[])
        pending = SimpleNamespace(specials=[], eggs=[], evidence={'special': [], 'egg': []},
            diagnostics={'pending': [dict(evidence, frame_id='run:1', captured_at=10.)]})
        confirmed = SimpleNamespace(specials=[icon], eggs=[(tuple(self.center), 12., .4)],
            evidence={'special': [evidence], 'egg': [dict(evidence, label='egg')]}, diagnostics={})
        sightings = self.journal.sightings
        def observe(icons, frame, **kwargs):
            sightings.records.append(dict(id='s1', last_seen=kwargs['timestamp'],
                icon={'center': list(icons[0].center)}))
            return ['s1']
        sightings.observe = Mock(side_effect=observe)
        self.journal.record_eggs = Mock()
        self.journal._attach_bearing_tracks = Mock()
        with patch('src.perception.icon_tracking.SharedIconTracker') as tracker, \
             patch('src.image.minimap_special_icon.detect_special_minimap', return_value=[icon]), \
             patch('src.image.minimap_special_icon.detect_egg_minimap', return_value=[(tuple(self.center), 12., .4)]), \
             patch('src.image.minimap_special_icon.minimap_icon_rejection', return_value=None), \
             patch('src.image.minimap_special_icon.can_exclude_special_minimap', return_value=False), \
             patch('src.image.minimap_special_icon.detect_world_marker', side_effect=AssertionError('world detection disabled')), \
             patch('src.image.minimap_special_icon.detect_egg_world', side_effect=AssertionError('world detection disabled')), \
             patch.object(self.journal, '_track', side_effect=AssertionError('legacy tracker invoked')):
            tracker.return_value.update.side_effect = [pending, confirmed]
            self.journal.capture(self.frame, force=True, frame_id='run:1', frame_stamp=10., run_id='run', route_id='r1')
            self.assertTrue(self.journal.snapshots._pending)
            self.journal.record_eggs.assert_not_called()
            sightings.observe.assert_not_called()
            self.clock.now = 10.2
            self.journal.capture(self.frame, force=True, frame_id='run:2', frame_stamp=10.2, run_id='run', route_id='r1')
        self.journal.record_eggs.assert_called_once()
        sightings.observe.assert_called_once()
        self.assertEqual(len(self.journal.report['shared_icon_tracking']['evidence']), 2)
        self.assertEqual(len(self.journal._shared_runtime.bearings[1].history), 2)

    def test_real_tracker_missing_identity_has_no_confirmed_outputs(self):
        result = SharedIconTracker().update(self.frame, frame_id=None, captured_at=10.,
            context=('run', 'r1', 'island'), specials=[], eggs=[(tuple(self.center), 12., .4)])
        self.assertEqual(result.eggs, [])
        self.assertEqual(result.specials, [])

    def test_buffers_are_bounded_and_stale_fix_does_not_bind(self):
        for index in range(20):
            self.source(10.+index/1000., 'run:'+str(index))
            self.journal.accept_binding_fix(self.fix(10.+index/1000.))
        self.assertLessEqual(len(self.journal._shared_runtime.sources), 8)
        self.assertLessEqual(len(self.journal._shared_runtime.incoming), 8)
        self.clock.now = 12.
        self.journal.drain_binding_fixes()
        self.assertFalse(self.journal._shared_runtime.fixes)


if __name__ == '__main__':
    unittest.main()
