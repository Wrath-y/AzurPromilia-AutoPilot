"""目录关联纯接口反例；仅构造内存数据，不运行识别或读用户目录。"""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from src.map.site_binding import MAX_HISTORY, MAX_TRACKS, VERSION, SiteBinder, qualified_site_binding


def catalog(*eggs, habitats=(), bosses=(), puzzles=()):
    def row(identity, position, kind):
        return dict(site_id=identity, position=list(position), kind=kind)
    return dict(status='ok', map_id='fixture', fingerprint='a' * 64,
        eggs=tuple(row(identity, position, 'egg') for identity, position in eggs),
        habitats=tuple(row(identity, position, 'habitat') for identity, position in habitats),
        bosses=tuple(row(identity, position, 'boss_minor') for identity, position in bosses),
        puzzles=tuple(row(identity, position, 'kibo_puzzle') for identity, position in puzzles))


def observation(index=0, *, distance=30., label='egg', **changes):
    captured = 100. + index * .25
    values = dict(center=[144.5 + distance * 84.8 / 60., 123.], frame_size=[1920, 1080],
        frame_id=index, captured_at=captured, observation_time=1000. + index * .25,
        context=('run', '202', 'fixture'), pose_evidence=dict(position=[0., 0.], stamp=captured,
            frame_id=index, source='minimap_sift', uncertainty_units=1., absolute_verified=False,
            north_up=True), now=captured + .1, track_id='track')
    values.update(changes)
    return label, values


def associated(label='egg'):
    cat = catalog(('egg:1', (29., 0.)), habitats=(('habitat:1', (29., 0.)),))
    binder = SiteBinder(cat, (), map_id='fixture', units_per_meter=1.)
    kind, values = observation(0, label=label)
    binder.observe(kind, **values)
    kind, values = observation(1, label=label)
    binding = binder.observe(kind, **values)
    return binder, binding


def record_for(binding):
    source = binding['source_evidence'][-1]
    return dict(id='test', classification='egg' if binding['label'] == 'egg' else 'special_kibo_candidate',
        source='minimap', run_id='run', route_id='202', map_id='fixture',
        first_seen=1000., last_seen=source['observation_time'], capture_timestamp=source['captured_at'],
        icon=dict(center=deepcopy(source['center'])), frame_size=deepcopy(source['frame_size']),
        fixed_site_binding=deepcopy(binding), coordinate_anchor=None, observations=2, suspected=False)


class SiteBindingTests(unittest.TestCase):
    def binder(self, cat=None, special=()):
        return SiteBinder(cat or catalog(('egg:1', (29., 0.))), special,
                          map_id='fixture', units_per_meter=1.)

    def test_two_distinct_original_frames_use_catalog_position_not_projection(self):
        binder = self.binder()
        label, values = observation()
        self.assertEqual(binder.observe(label, **values)['status'], 'pending')
        label, values = observation(1)
        result = binder.observe(label, **values)
        self.assertEqual(result['status'], 'catalog_associated')
        self.assertEqual(result['position'], [29., 0.])
        self.assertAlmostEqual(result['projection']['position'][0], 30.)
        self.assertFalse(result['source_evidence'][0]['pose']['absolute_verified'])
        self.assertFalse(result['measurement'])
        self.assertFalse(result['human_confirmed'])
        self.assertEqual(result['version'], VERSION)
        self.assertEqual(SiteBinder.version, VERSION)
        self.assertNotIn('coordinate_anchor', result)
        self.assertIsNotNone(qualified_site_binding(record_for(result), 1.))

    def test_egg_site_pool_bridges_short_tracks_but_not_specials(self):
        cat = catalog(('egg:1', (29., 0.)), habitats=(('habitat:1', (29., 0.)),))
        for label in ('egg', 'special'):
            binder = SiteBinder(cat, (), map_id='fixture', units_per_meter=1., pool_egg_sites=True)
            for index in range(2):
                _, values = observation(index, label=label, track_id=f'short-{index}')
                result = binder.observe(label, **values)
            self.assertEqual(result['status'], 'catalog_associated' if label == 'egg' else 'pending')
            if label == 'egg':
                self.assertIsNotNone(qualified_site_binding(record_for(result), 1.))

    def test_egg_site_pool_does_not_bridge_rival_sites_or_duplicate_sources(self):
        cat = catalog(('egg:1', (30., 0.)), ('egg:2', (-30., 0.)))
        binder = SiteBinder(cat, (), map_id='fixture', units_per_meter=1., pool_egg_sites=True)
        label, values = observation(0, track_id='first')
        binder.observe(label, **values)
        label, values = observation(1, distance=-30., track_id='other')
        self.assertEqual(binder.observe(label, **values)['status'], 'pending')
        values['track_id'] = 'duplicate'
        self.assertNotEqual(binder.observe(label, **values)['status'], 'catalog_associated')
        binder.reset()
        label, values = observation(2, track_id='after-reset')
        self.assertEqual(binder.observe(label, **values)['status'], 'pending')

    def test_competing_sites_never_bind_nearest(self):
        binder = self.binder(catalog(('egg:1', (29., 0.)), ('egg:2', (40., 0.))))
        for index in range(2):
            label, values = observation(index)
            result = binder.observe(label, **values)
            self.assertEqual(result['status'], 'ambiguous')
            self.assertIsNone(result['position'])
            self.assertEqual(result['total_candidates'], 2)

    def test_far_and_edge_unique_catalog_match_is_not_measured_range(self):
        for distance in (46., 49.):
            binder = self.binder(catalog(('egg:1', (100., 0.))))
            for index in range(2):
                label, values = observation(index, distance=distance)
                result = binder.observe(label, **values)
                self.assertEqual(result['status'], 'catalog_associated')
                self.assertEqual(result['method'], 'same_frame_bearing_catalog')
                self.assertFalse(result['measurement'])
                self.assertEqual(result['position'], [100., 0.])
                self.assertIsNone(result['projection']['position'])
                self.assertIsNone(result['projection']['apparent_distance_m'])

    def test_invalid_same_frame_pose_freshness_orientation_and_uncertainty(self):
        changes = [dict(now=101.), dict(now=99.), dict(captured_at=float('nan'))]
        for pose_change in (dict(stamp=99.), dict(frame_id='other'), dict(source='fused'),
                dict(north_up=False), dict(uncertainty_units=15.01), dict(uncertainty_units=float('inf'))):
            _, values = observation()
            changes.append(dict(pose_evidence={**values['pose_evidence'], **pose_change}))
        for change in changes:
            with self.subTest(change=change):
                label, values = observation(**change)
                result = self.binder().observe(label, **values)
                self.assertEqual(result['status'], 'unlocated')
                self.assertIsNone(result['position'])

    def test_player_cursor_cannot_be_bound_to_site(self):
        binder = self.binder(catalog(('egg:cursor', (0., 0.))))
        for index in range(2):
            label, values = observation(index, center=[145., 123.])
            result = binder.observe(label, **values)
            self.assertEqual(result['status'], 'unlocated')
            self.assertEqual(result['reason'], 'player_cursor')
            self.assertIsNone(result['position'])

    def test_verified_marker_explicit_source_is_supported(self):
        binder = self.binder()
        for index in range(2):
            label, values = observation(index)
            values['pose_evidence'].update(source='verified_marker', absolute_verified=True)
            result = binder.observe(label, **values)
        self.assertEqual(result['status'], 'catalog_associated')

    def test_duplicate_or_reversed_source_cannot_supply_second_support(self):
        binder = self.binder()
        label, values = observation()
        binder.observe(label, **values)
        self.assertEqual(binder.observe(label, **values)['reason'], 'nonmonotonic_source')
        label, values = observation(-1, track_id='new')
        values['frame_id'] = values['pose_evidence']['frame_id'] = 'older-valid-frame'
        self.assertEqual(binder.observe(label, **values)['reason'], 'nonmonotonic_source')

    def test_context_gap_and_reset_do_not_reuse_old_support(self):
        for changes in (dict(context=('run', '303', 'fixture')), dict(context=('other', '202', 'fixture'))):
            binder = self.binder()
            label, values = observation()
            binder.observe(label, **values)
            label, values = observation(1, **changes)
            self.assertEqual(binder.observe(label, **values)['status'], 'pending')
        binder, _ = associated()
        label, values = observation(20)
        self.assertEqual(binder.observe(label, **values)['status'], 'pending')
        binder.reset()
        label, values = observation(21)
        self.assertEqual(binder.observe(label, **values)['status'], 'pending')

    def test_conflicting_source_frames_stay_ambiguous(self):
        binder = self.binder(catalog(('egg:1', (30., 0.)), ('egg:2', (-30., 0.))))
        label, values = observation(0, distance=30.)
        binder.observe(label, **values)
        label, values = observation(1, distance=-30.)
        result = binder.observe(label, **values)
        self.assertEqual(result['status'], 'ambiguous')
        self.assertEqual(result['reason'], 'conflicting_source_frames')

    def test_special_uses_habitats_and_old_points_without_boss_or_puzzles(self):
        cat = catalog(('egg:1', (500., 0.)), habitats=(('habitat:1', (29., 0.)),),
            bosses=(('boss:1', (100., 0.)),), puzzles=(('puzzle:1', (30., 0.)),))
        binder = self.binder(cat, special=[('same', (29., 0.)), ('boss', (100., 0.)),
            dict(point_id='puzzle', position=[30., 0.], kind='kibo_puzzle'),
            SimpleNamespace(point_id='old', position=(300., 0.), category='spawn')])
        self.assertEqual({row['site_id'] for row in binder.sites['special']}, {'habitat:1', 'legacy:old'})
        for index in range(2):
            label, values = observation(index, label='special')
            result = binder.observe(label, **values)
        self.assertEqual(result['status'], 'catalog_associated')
        self.assertEqual(result['site_id'], 'habitat:1')

    def test_state_and_evidence_bounds(self):
        binder = self.binder()
        for index in range(50):
            label, values = observation(index)
            binder.observe(label, **values)
        self.assertTrue(all(len(rows) <= MAX_HISTORY for rows in binder._tracks.values()))
        for index in range(50, 70):
            label, values = observation(index, track_id=str(index))
            binder.observe(label, **values)
        self.assertLessEqual(len(binder._tracks), MAX_TRACKS)

    def test_output_snapshots_do_not_alias_runtime_inputs(self):
        _, binding = associated()
        record = record_for(binding)
        binding['source_evidence'][-1]['pose']['position'][0] = 999.
        self.assertIsNotNone(qualified_site_binding(record, 1.))


if __name__ == '__main__':
    unittest.main()
