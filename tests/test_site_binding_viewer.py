"""Viewer仅接收可重放的目录关联；不读运行数据、不发游戏输入。"""
from copy import deepcopy
import unittest

from src.map.site_binding import SiteBinder, _hash, qualified_site_binding
from viewer.data import coordinate_view, group_sightings, sighting_view


def binding_record(*, label='egg', run='run', route='202', time=1000., site='egg:1'):
    kind, group = ('egg', 'eggs') if label == 'egg' else ('habitat', 'habitats')
    catalog = dict(status='ok', map_id='fixture', fingerprint='a' * 64,
        **{group: [dict(site_id=site, kind=kind, position=[29., 0.])]})
    binder = SiteBinder(catalog, (), map_id='fixture', units_per_meter=1.)
    binding = None
    for index in range(2):
        capture = 100. + index * .25
        binding = binder.observe(label, center=[186.9, 123.], frame_size=[1920, 1080],
            frame_id=index, captured_at=capture, observation_time=time + index * .25,
            context=(run, route, 'fixture'), pose_evidence=dict(position=[0., 0.], stamp=capture,
                frame_id=index, source='minimap_sift', uncertainty_units=1., absolute_verified=False,
                north_up=True), now=capture + .1, track_id='track')
    return dict(id=run, source='minimap', classification='egg' if label == 'egg' else 'special_kibo_candidate',
        run_id=run, route_id=route, map_id='fixture', first_seen=time, last_seen=time + .25,
        capture_timestamp=100.25, frame_size=[1920, 1080], icon=dict(center=[186.9, 123.]),
        coordinate_anchor=None, fixed_site_binding=binding, observations=2, suspected=False)


class SiteBindingViewerTests(unittest.TestCase):
    def test_catalog_display_has_explicit_inferred_provenance_for_both_classes(self):
        for label in ('egg', 'special'):
            record = binding_record(label=label)
            view = coordinate_view(record, 1., egg=label == 'egg')
            self.assertEqual(view['position'], [29., 0.])
            self.assertEqual(view['position_source'], 'fixed_site_catalog')
            self.assertEqual(view['coordinate_status'], 'catalog_associated')
            self.assertTrue(view['position_allowed'])
            self.assertFalse(view['position_provenance']['measurement'])
            self.assertEqual(len(view['position_provenance']['binding']['source_evidence']), 2)
            self.assertIsNone(record['coordinate_anchor'])

    def test_bare_position_and_tampered_or_single_frame_binding_rejected(self):
        original = binding_record()
        changes = [dict(position=[123., 456.]), dict(source_evidence=[]),
            dict(catalog_fingerprint='bad'), dict(candidate_pool_fingerprint='a' * 64),
            dict(candidate_pool_complete=False), dict(measurement=True), dict(label='special'),
            dict(schema=True), dict(position_source='world_estimate')]
        for change in changes:
            with self.subTest(change=change):
                record = deepcopy(original)
                record['fixed_site_binding'].update(change)
                self.assertIsNone(qualified_site_binding(record, 1.))
                self.assertFalse(coordinate_view(record, 1., egg=True)['position_allowed'])
        self.assertFalse(coordinate_view(dict(source='minimap', fixed_site_binding=dict(
            status='catalog_associated', position=[29., 0.])), 1., egg=True)['position_allowed'])

    def test_replay_rejects_ambiguous_pool_even_with_consistent_pool_hash(self):
        record = binding_record()
        binding = record['fixed_site_binding']
        binding['candidate_pool'].append(dict(site_id='rival', kind='egg', position=[35., 0.]))
        binding['candidate_pool_fingerprint'] = _hash(binding['candidate_pool'])
        self.assertIsNone(qualified_site_binding(record, 1.))

    def test_evidence_geometry_and_pose_source_are_revalidated(self):
        for change in ('duplicate', 'stale', 'outside', 'cursor', 'fused', 'rotating', 'pose_frame', 'nonfinite'):
            with self.subTest(change=change):
                record = binding_record()
                sources = record['fixed_site_binding']['source_evidence']
                if change == 'duplicate':
                    sources[1] = deepcopy(sources[0])
                elif change == 'stale':
                    sources[0]['now'] = sources[0]['captured_at'] + 1.
                elif change == 'outside':
                    sources[0]['center'][0] = 220.
                elif change == 'cursor':
                    sources[0]['center'] = [145., 123.]
                elif change == 'fused':
                    sources[0]['pose']['source'] = 'fused'
                elif change == 'rotating':
                    sources[0]['pose']['north_up'] = False
                elif change == 'pose_frame':
                    sources[0]['pose']['frame_id'] = 'wrong'
                else:
                    sources[0]['pose']['position'][0] = float('nan')
                self.assertIsNone(qualified_site_binding(record, 1.))

    def test_wrong_run_route_map_units_and_mixed_sources_never_revive_binding(self):
        for changes in (dict(run_id='other'), dict(route_id='303'), dict(map_id='other'),
                dict(source='world_marker'), dict(world_confirmed=True), dict(world_marker_seen_at=1001.),
                dict(source_projection={'reason': 'legacy_mixed_sources'})):
            with self.subTest(changes=changes):
                record = binding_record()
                record.update(changes)
                self.assertIsNone(qualified_site_binding(record, 1.))
                self.assertFalse(coordinate_view(record, 1., egg=True)['position_allowed'])
        self.assertIsNone(qualified_site_binding(binding_record(), 3.2768))

    def test_current_geometry_or_explicit_retained_source_required(self):
        record = binding_record()
        record.update(capture_timestamp=101., last_seen=1001., icon=dict(center=[210., 123.]))
        self.assertIsNone(qualified_site_binding(record, 1.))
        record['fixed_site_binding_source'] = deepcopy(record['fixed_site_binding']['source_evidence'][-1])
        self.assertIsNotNone(qualified_site_binding(record, 1.))
        record['last_seen'] += 86400.
        self.assertIsNone(qualified_site_binding(record, 1.))

    def test_support_cannot_cross_refresh_boundary(self):
        record = binding_record(time=72000. - .1)
        self.assertNotEqual(record['fixed_site_binding']['status'], 'catalog_associated')
        self.assertIsNone(qualified_site_binding(record, 1.))

    def test_exact_site_same_cycle_deduplicates_across_runs_and_keeps_evidence(self):
        records = [binding_record(run='one'), binding_record(run='two', route='303')]
        views = [sighting_view(row, row['run_id'], index, 'fixture', 1., egg=True)
                 for index, row in enumerate(records)]
        groups = group_sightings(views, persistent=True)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]['member_count'], 2)
        self.assertEqual(groups[0]['position_source'], 'fixed_site_catalog')
        self.assertEqual(groups[0]['coordinate_status'], 'catalog_associated')
        self.assertEqual(groups[0]['fixed_site_id'], 'egg:1')
        self.assertEqual(groups[0]['fixed_site_label'], 'egg')
        self.assertEqual(len(groups[0]['catalog_fingerprint']), 64)
        self.assertEqual({member['run_id'] for member in groups[0]['members']}, {'one', 'two'})
        self.assertTrue(all(len(member['position_provenance']['binding']['source_evidence']) == 2
                            for member in groups[0]['members']))

    def test_distinct_site_class_map_or_cycle_never_distance_merge(self):
        first = binding_record(run='one')
        others = [binding_record(run='two', site='egg:2'),
            binding_record(run='two', label='special'), binding_record(run='two', time=87400.)]
        for other in others:
            views = [sighting_view(row, row['run_id'], i, 'fixture', 1., egg=row['classification'] == 'egg')
                     for i, row in enumerate((first, other))]
            self.assertEqual(len(group_sightings(views, persistent=True)), 2)
        views = [sighting_view(first, 'one', 0, 'fixture', 1., egg=True),
                 sighting_view(binding_record(run='two'), 'two', 1, 'other', 1., egg=True)]
        self.assertEqual(len(group_sightings(views, persistent=True)), 2)


if __name__ == '__main__':
    unittest.main()
