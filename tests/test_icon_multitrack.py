"""多目标候选需分离、轨迹需一对一；受控内存帧不是实机召回率。"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_icon_tracking import _frame, _special
from src.perception.icon_tracking import SharedIconTracker
from src.perception.icon_multitrack import MultiIconTracker, TrackedEggObservation
from src.map.special_kibo_sightings import observe_egg_sightings


class MultiIconTrackingTests(unittest.TestCase):
    def update(self, tracker, frame, index, centers=(), special=False):
        return tracker.update(frame, frame_id=f'f{index}', captured_at=index*.4,
            context=('run', 'route', 'felis'), specials=[_special(c) for c in centers] if special else [],
            eggs=[] if special else [(c, 90., 20.) for c in centers])

    def test_separable_close_eggs_are_not_blanket_rejected(self):
        centers = [(110., 90.), (126., 90.)]
        frame = _frame(centers)
        old = self.update(SharedIconTracker(), frame, 0, centers)
        self.assertEqual(old.diagnostics['ambiguous_candidates'], 2)
        tracker = MultiIconTracker()
        first = self.update(tracker, frame, 0, centers)
        ids = [e['track_id'] for e in first.diagnostics['pending']]
        self.assertEqual(len(ids), 2)
        second = self.update(tracker, frame, 1, centers)
        self.assertEqual(len(second.eggs), 2)
        self.assertEqual([e['track_id'] for e in second.evidence['egg']], ids)
        self.assertTrue(all(isinstance(d, TrackedEggObservation) for d in second.eggs))

    def test_three_separable_specials_keep_independent_tracks(self):
        centers = [(105., 90.), (121., 90.), (137., 90.)]
        tracker = MultiIconTracker()
        frame = _frame(centers)
        self.update(tracker, frame, 0, centers, special=True)
        second = self.update(tracker, frame, 1, centers, special=True)
        self.assertEqual(len(second.specials), 3)
        self.assertEqual(len({e['track_id'] for e in second.evidence['special']}), 3)

    def test_overlap_and_opposite_classes_stay_ambiguous(self):
        points = [(110., 90.), (117., 90.)]
        result = self.update(MultiIconTracker(), _frame(points), 0, points)
        self.assertEqual(result.diagnostics['active_tracks'], 0)
        tracker = MultiIconTracker()
        frame = _frame([(110., 90.), (126., 90.)])
        result = tracker.update(frame, frame_id='conflict', captured_at=1., context=('r',),
            specials=[_special((110., 90.))], eggs=[((126., 90.), 90., 20.)])
        self.assertEqual(result.diagnostics['ambiguous_candidates'], 2)
        self.assertFalse(result.eggs)
        self.assertFalse(result.specials)

    def test_current_midpoint_does_not_claim_either_close_track(self):
        centers = [(110., 90.), (126., 90.)]
        tracker = MultiIconTracker()
        self.update(tracker, _frame(centers), 0, centers)
        with patch.object(tracker, '_flow', return_value=None), \
                patch.object(tracker, '_patch_flow', return_value=(None, {'reason': 'controlled_no_support'})):
            second = self.update(tracker, _frame([(118., 90.)]), 1, [(118., 90.)])
        self.assertFalse(second.eggs)
        self.assertTrue(all(e['measurement_frame_id'] == 'f0' for e in second.diagnostics['dormant']))

    def test_records_follow_identity_when_candidate_order_changes(self):
        centers = [(110., 90.), (126., 90.)]
        frame = _frame(centers)
        tracker = MultiIconTracker()
        records = []
        self.update(tracker, frame, 0, centers)
        for index, ordered in ((1, centers), (2, list(reversed(centers)))):
            result = self.update(tracker, frame, index, ordered)
            observe_egg_sightings(records, result.eggs, frame, units_per_meter=3.2768,
                timestamp=100.+index, capture_timestamp=index*.4, run_id='run', route_id='route', map_id='felis')
        self.assertEqual(len(records), 2)
        self.assertEqual([r['observations'] for r in records], [2, 2])
        self.assertEqual(len({tuple(r['shared_track_identity']) for r in records}), 2)
        self.assertEqual({tuple(r['screen_xy']) for r in records}, set(centers))

    def test_special_record_identity_survives_candidate_order_change(self):
        from tempfile import TemporaryDirectory
        from src.map.special_kibo_sightings import SpecialKiboSightings
        centers = [(110., 90.), (126., 90.)]
        frame = _frame(centers)
        tracker = MultiIconTracker()
        context = ('run', 'felis', 'route', 1, (1080, 1920, 3))
        with TemporaryDirectory() as directory:
            store = SpecialKiboSightings(directory, map_id='felis')
            for index, ordered in ((0, centers), (1, centers), (2, list(reversed(centers)))):
                result = tracker.update(frame, frame_id=f'f{index}', captured_at=index*.4,
                    context=context, specials=[_special(center) for center in ordered], eggs=[])
                store.observe(result.specials, frame, timestamp=100.+index, world_visible=True, persist=False)
            self.assertEqual(len(store.records), 2)
            self.assertEqual([row['observations'] for row in store.records], [2, 2])
            self.assertNotEqual(store.records[0]['shared_track_identity'], store.records[1]['shared_track_identity'])

    def test_real_journal_keeps_two_close_egg_records(self):
        from pathlib import Path
        from src.map.discovery_journal import DiscoveryJournal
        clock = SimpleNamespace(now=10.)
        clock.perf_counter = lambda: clock.now
        clock.time = lambda: 1_800_000_000.+clock.now
        journal = DiscoveryJournal(detector=SimpleNamespace(detect=lambda *a, **k: []),
            sightings=None, egg_path=None, map_id='felis', units_per_meter=3.2768,
            radius_m=60., report={}, log=lambda *a, **k: None, ocr=lambda *a: [],
            show_count=lambda *a: None, clock=clock, boss_sites=[], snapshot_dir=Path('unused'))
        journal.configure_shared_icon_tracking(True, variant='multitracked')
        centers = [(110., 90.), (126., 90.)]
        frame = _frame(centers)
        with patch('src.image.minimap_special_icon.detect_special_minimap', return_value=[]), \
                patch('src.image.minimap_special_icon.detect_egg_world', return_value=[]), \
                patch('src.image.minimap_special_icon.detect_egg_minimap') as detect:
            for index, ordered in ((0, centers), (1, centers), (2, list(reversed(centers)))):
                clock.now = 10.+index*.4
                detect.return_value = [(center, 90., 20.) for center in ordered]
                journal.capture(frame, frame_id=f'f{index}', frame_stamp=clock.now,
                    run_id='run', route_id='route')
        self.assertEqual(len(journal.eggs), 2)
        self.assertEqual([row['observations'] for row in journal.eggs], [2, 2])
        self.assertTrue(all(row['coordinate_anchor'] is None for row in journal.eggs))
        self.assertTrue(all('shared_icon_tracking' in row for row in journal.eggs))
        self.assertEqual(journal.report['shared_icon_tracking']['version'], MultiIconTracker.VERSION)

    def test_invalid_identity_cannot_shortcut_old_record_matching(self):
        frame = _frame([(110., 90.)])
        bad = TrackedEggObservation((110., 90.), 90., 20., dict(label='egg', class_confirmed=True,
            captured_at=.4, center=[110.,90.], track_id=1, source_history=[]))
        records = []
        observe_egg_sightings(records, [bad], frame, units_per_meter=1., timestamp=100., capture_timestamp=.4)
        self.assertEqual(len(records), 1)
        self.assertNotIn('shared_track_identity', records[0])


if __name__ == '__main__':
    unittest.main()
