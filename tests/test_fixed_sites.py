"""固定点表专项：临时 JSON、合成同帧记录，无真实模型、服务或用户数据。"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.map import fixed_sites as fixed


def source_site(source_id=1, kind='egg', position=(30., 0.), **changes):
    x, y = position
    row = dict(site_id=f'site-{source_id}', source_id=source_id, kind=kind, name=f'来源点{source_id}',
               position=[x, y], source_pixel=[x + 4096., 4096. - y],
               source_world=[x * 100., 123456., y * 100.], icon=None, category=[5, 3])
    row.update(changes)
    return row


def source_document(*sites, map_id='synthetic'):
    return dict(schema=1, map_id=map_id,
                source=dict(url='https://ap-map.csxylic.com/', sha256='a' * 64,
                            version='0.3.0', acquired_at='2026-11-10T00:00:00Z'),
                projection=dict(fixed.PROJECTION), coverage=fixed.COVERAGE, sites=list(sites))


def fake_record(*, offset=(42.4, 0.), units=1., pose=(0., 0.), error_m=1.,
                edge=False, radius_m=60., size=(1920, 1080)):
    """用既有投影生成假原帧元数据；没有图像识别或真实帧采集。"""
    from src.image.minimap_special_icon import minimap_icon_geometry, minimap_icon_edge_clamped
    from src.map.tracker import project_minimap_icon
    center, radius = minimap_icon_geometry(*size)
    edge = edge or minimap_icon_edge_clamped(offset, scale=size[1] / 1080.)
    projection = project_minimap_icon(offset, pixel_radius=radius, radius_m=radius_m,
        units_per_meter=units, pose=pose, pose_error=error_m * units, pose_verified=True, edge_clamped=edge)
    return dict(source='minimap', map_id='synthetic', capture_timestamp=100.,
                run_id='fake-run', route_id='fake-route', frame_size=list(size),
                icon=dict(center=[center[0] + offset[0], center[1] + offset[1]],
                          pixel_offset=list(offset), edge_clamped=edge,
                          bearing_deg=math.degrees(math.atan2(offset[0], -offset[1])) % 360.),
                scale_assumption=dict(radius_m=radius_m, effective_radius_px=radius,
                                      north_up=True, calibrated=False),
                player_pose=list(pose), player_pose_verified=True,
                player_pose_uncertainty_units=error_m * units, edge_clamped=edge,
                world_estimate=projection.position,
                world_estimate_uncertainty_units=projection.uncertainty_units)


class CatalogFixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / 'assets' / 'map' / 'fixed_sites' / 'synthetic.json'

    def write(self, document=None, *, raw=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if raw is None:
            raw = json.dumps(document if document is not None else source_document(source_site()),
                             ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.path.write_bytes(raw)
        return raw

    def catalog(self, *sites):
        self.write(source_document(*sites))
        result = fixed.load_fixed_sites(self.root, 'synthetic')
        self.assertEqual(result['status'], 'ok', result)
        return result

    def assert_empty(self, result, status='invalid'):
        self.assertEqual(result['status'], status, result)
        for group in ('sites', 'eggs', 'bosses', 'habitats', 'puzzles'):
            self.assertEqual(result[group], ())
        self.assertIsNone(result['fingerprint'])
        self.assertLessEqual(len(result['reason']), 40)
        self.assertNotIn(str(self.root), json.dumps(result))


class LoadFixedSitesTests(CatalogFixture):
    def test_missing_root_or_file_returns_empty_without_writes(self):
        self.assert_empty(fixed.load_fixed_sites(self.root / 'missing', 'synthetic'), 'missing')
        self.assertEqual(list(self.root.iterdir()), [])
        self.path.parent.mkdir(parents=True)
        self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'), 'missing')
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_groups_projection_provenance_and_actual_byte_fingerprint(self):
        kinds = ('egg', 'habitat', 'boss_world', 'boss_elite', 'boss_minor',
                 'exploration_challenge', 'kibo_puzzle')
        document = source_document(*(source_site(i, kind) for i, kind in enumerate(kinds)))
        raw = self.write(document)
        result = fixed.load_fixed_sites(self.root, 'synthetic')
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['fingerprint'], hashlib.sha256(raw).hexdigest())
        self.assertNotEqual(result['fingerprint'], document['source']['sha256'])
        self.assertEqual(result['source'], document['source'])
        self.assertEqual(result['projection'], document['projection'])
        self.assertEqual(result['coverage'], fixed.COVERAGE)
        self.assertEqual([len(result[g]) for g in ('sites', 'eggs', 'bosses', 'habitats', 'puzzles')],
                         [7, 1, 3, 1, 2])
        self.assertTrue(all(isinstance(result[g], tuple) for g in ('sites', 'eggs', 'bosses', 'habitats', 'puzzles')))
        self.write(raw=raw + b'\n')
        self.assertNotEqual(fixed.load_fixed_sites(self.root, 'synthetic')['fingerprint'], result['fingerprint'])

    def test_empty_snapshot_is_valid_and_distinct_from_missing(self):
        result = self.catalog()
        self.assertEqual(result['sites'], ())
        self.assertEqual(len(result['fingerprint']), 64)

    def test_content_is_opened_and_read_once_and_never_written(self):
        self.write()
        original = os.fdopen
        reads = []
        class CountedStream:
            def __init__(self, fd, mode):
                self.stream = original(fd, mode)
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.stream.close()
            def fileno(self):
                return self.stream.fileno()
            def read(self, count):
                reads.append(count)
                return self.stream.read(count)
        with patch.object(fixed.os, 'open', wraps=os.open) as opened, \
                patch.object(fixed.os, 'fdopen', side_effect=CountedStream):
            self.assertEqual(fixed.load_fixed_sites(self.root, 'synthetic')['status'], 'ok')
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(reads, [fixed.MAX_FILE_BYTES + 1])
        self.assertEqual(opened.call_args.args[1] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC), 0)

    def test_file_limit_accepts_exactly_2_mib_and_refuses_larger_before_open(self):
        raw = json.dumps(source_document()).encode()
        self.write(raw=raw + b' ' * (fixed.MAX_FILE_BYTES - len(raw)))
        self.assertEqual(fixed.load_fixed_sites(self.root, 'synthetic')['status'], 'ok')
        self.write(raw=raw + b' ' * (fixed.MAX_FILE_BYTES + 1 - len(raw)))
        with patch.object(fixed.os, 'open', side_effect=AssertionError('不应读取超限文件')):
            result = fixed.load_fixed_sites(self.root, 'synthetic')
        self.assert_empty(result)
        self.assertEqual(result['reason'], 'file_too_large')

    def test_total_site_limit_applies_across_all_kinds(self):
        rows = [source_site(i, 'egg' if i % 2 else 'habitat') for i in range(fixed.MAX_SITES)]
        self.assertEqual(len(self.catalog(*rows)['sites']), fixed.MAX_SITES)
        self.write(source_document(*rows, source_site(fixed.MAX_SITES)))
        self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))

    def test_invalid_identifiers_never_reach_filesystem(self):
        for name in ('../synthetic', '/synthetic', 'a/b', 'a\\b', 'a:b', 'a.json', '..', '',
                     ' a', 'a ', 'NUL', 'COM1', 'LPT9', 'a' * 65, True, None, ['synthetic']):
            with self.subTest(name=name), patch.object(Path, 'lstat', side_effect=AssertionError('非法路径')):
                self.assert_empty(fixed.load_fixed_sites(self.root, name))

    def test_root_parent_traversal_unc_and_device_paths_are_invalid(self):
        for root in (self.root / '..' / self.root.name, '//server/share', '\\\\server\\share',
                     '\\\\?\\C:\\catalog', self.root / 'file:stream', None):
            with self.subTest(root=root):
                self.assert_empty(fixed.load_fixed_sites(root, 'synthetic'))

    def test_map_mismatch_schema_bool_and_other_versions_are_invalid(self):
        for change in ({'schema': True}, {'schema': 2}, {'schema': 1.}, {'map_id': 'other'},
                       {'map_id': '../synthetic'}, {'coverage': 'complete'}, {'sites': {}}):
            with self.subTest(change=change):
                document = source_document(source_site())
                document.update(change)
                self.write(document)
                self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))

    def test_source_metadata_and_fixed_projection_are_required(self):
        changes = [('source', 'url', 'file:///C:/private'), ('source', 'url', 'https://user:pass@example.com/'),
                   ('source', 'sha256', 'not-a-digest'), ('source', 'version', '0.4.0'),
                   ('source', 'acquired_at', ''), ('projection', 'width', 4096),
                   ('projection', 'height', True), ('projection', 'formula', 'x=pixel_x;y=pixel_y'),
                   ('projection', 'id', 'uncalibrated')]
        for group, key, value in changes:
            with self.subTest(group=group, key=key):
                document = source_document(source_site())
                document[group][key] = value
                self.write(document)
                self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))

    def test_schema_missing_fields_and_nonobjects_fail_closed(self):
        documents = [None, [], 'not-a-document', 1]
        for key in source_document():
            document = source_document(source_site())
            del document[key]
            documents.append(document)
        for document in documents:
            with self.subTest(document=document):
                self.write(raw=json.dumps(document).encode())
                self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))

    def test_duplicate_source_id_or_site_id_rejects_whole_snapshot(self):
        for duplicate in (source_site(1, site_id='different'), source_site(2, site_id='site-1')):
            with self.subTest(duplicate=duplicate):
                self.write(source_document(source_site(1), duplicate))
                self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))

    def test_unknown_site_kind_bad_ids_names_icons_categories_are_invalid(self):
        changes = ({'kind': 'teleport'}, {'kind': []}, {'source_id': True}, {'source_id': -1},
                   {'source_id': '1'}, {'site_id': ''}, {'site_id': 1}, {'name': ''},
                   {'name': 'x\x00y'}, {'icon': False}, {'icon': ''}, {'category': [1]},
                   {'category': [1, True]}, {'category': [-1, 2]}, {'category': [1, None]})
        for change in changes:
            with self.subTest(change=change):
                self.write(source_document(source_site(**change)))
                self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))
        result = self.catalog(source_site(category=['解谜挑战', '奇波解谜'], icon='白色兔头'))
        self.assertEqual(result['sites'][0]['category'], ['解谜挑战', '奇波解谜'])

    def test_nonfinite_and_boolean_coordinates_in_all_source_fields_are_invalid(self):
        for field, length in (('position', 2), ('source_pixel', 2), ('source_world', 3)):
            for value in (True, False, '1', None, float('nan'), float('inf'), -float('inf')):
                with self.subTest(field=field, value=value):
                    row = source_site()
                    row[field] = [value] + [0.] * (length - 1)
                    self.write(raw=json.dumps(source_document(row), allow_nan=True).encode())
                    self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))
        self.write(raw=json.dumps(source_document(source_site())).replace('123456.0', '1e999').encode())
        self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))

    def test_coordinates_have_required_dimensions_and_bounded_map_units(self):
        for changes in ({'position': [1]}, {'source_pixel': [1, 2, 3]}, {'source_world': [1, 2]},
                        {'position': [32768.01, 0]}, {'source_pixel': [-32768.01, 0]},
                        {'source_world': [2**54, 0, 0]}):
            with self.subTest(changes=changes):
                row = source_site()
                row.update(changes)
                self.write(source_document(row))
                self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))
        # 画布外点仍保留，原 source_world 的单位不等于地图单位。
        result = self.catalog(source_site(position=(-15000., 20000.), source_world=[1e8, -1e8, 123456.]))
        self.assertEqual(result['eggs'][0]['position'], [-15000., 20000.])

    def test_fixed_formula_tolerates_rounding_but_not_axis_flip(self):
        row = source_site(position=(-20., 30.))
        row['position'] = [-19.89, 29.89]
        self.assertEqual(len(self.catalog(row)['sites']), 1)
        for change in ([20., 30.], [-20., -30.], [-19.889, 30.]):
            with self.subTest(change=change):
                row['position'] = change
                self.write(source_document(row))
                self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))

    def test_malformed_duplicate_nonfinite_extra_and_deep_json_are_invalid(self):
        raws = [b'not-json', b'{', b'\xff', b'{"schema":1,"schema":1}',
                json.dumps(source_document()).replace('"sites": []', '"sites": [], "extra": NaN').encode(),
                json.dumps(source_document()).replace('"sites": []', '"sites": [], "extra": 1e999').encode(),
                b'[' * 2000 + b']' * 2000]
        document = source_document()
        deep = {}
        document['extra'] = deep
        for _ in range(18):
            deep['child'] = {}
            deep = deep['child']
        raws.append(json.dumps(document).encode())
        for raw in raws:
            with self.subTest(raw=raw[:80]):
                self.write(raw=raw)
                self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))

    def test_directory_fifo_symlink_and_reparse_are_rejected_before_open(self):
        self.path.mkdir(parents=True)
        self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))
        self.path.rmdir()
        self.write()
        actual = Path.lstat
        for component in (self.root, self.path.parent, self.path):
            for mode, attributes in ((stat.S_IFLNK | 0o777, 0), (stat.S_IFDIR | 0o777, 0x400),
                                     (stat.S_IFIFO | 0o600, 0)):
                with self.subTest(component=component, mode=mode, attributes=attributes):
                    def altered(path, *args, **kwargs):
                        if path == component:
                            return SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
                        return actual(path, *args, **kwargs)
                    with patch.object(Path, 'lstat', altered), \
                            patch.object(fixed.os, 'open', side_effect=AssertionError('不能跟随链接或设备')):
                        self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))

    def test_file_changes_after_open_or_during_read_fail_closed(self):
        self.write()
        actual = os.fstat
        calls = []
        def changed(fd):
            info = actual(fd)
            calls.append(fd)
            if len(calls) == 2:
                return SimpleNamespace(st_dev=info.st_dev, st_ino=info.st_ino, st_mode=info.st_mode,
                                       st_size=info.st_size, st_mtime_ns=info.st_mtime_ns + 1)
            return info
        with patch.object(fixed.os, 'fstat', side_effect=changed):
            result = fixed.load_fixed_sites(self.root, 'synthetic')
        self.assert_empty(result)
        self.assertEqual(result['reason'], 'file_changed')
        info = self.path.stat()
        swapped = SimpleNamespace(st_dev=info.st_dev, st_ino=info.st_ino + 1, st_mode=info.st_mode,
                                  st_size=info.st_size, st_mtime_ns=info.st_mtime_ns)
        with patch.object(fixed.os, 'fstat', return_value=swapped):
            self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))

    def test_unreadable_or_disappearing_files_do_not_escape_into_caller(self):
        self.write()
        for error in (PermissionError('private path'), OSError('device error'), FileNotFoundError('raced')):
            with self.subTest(error=error), patch.object(fixed.os, 'open', side_effect=error):
                self.assert_empty(fixed.load_fixed_sites(self.root, 'synthetic'))


class MergeBossSitesTests(CatalogFixture):
    def test_old_names_coordinates_kinds_and_extra_fields_are_preserved(self):
        catalog = self.catalog(source_site(1, 'boss_world', (10.6, 20.8)))
        old = [dict(name='用户旧名', x=10., y=20., kind='minor', details={'manual': True}),
               dict(name='旧传送Boss', x=-200., y=-300., kind='teleport')]
        before = deepcopy(old)
        result = fixed.merge_boss_sites(old, catalog)
        self.assertEqual(old, before)
        self.assertEqual(len(result), 2)
        self.assertEqual({k: result[0][k] for k in old[0]}, old[0])
        self.assertEqual(result[0]['catalog_site_id'], 'site-1')
        self.assertEqual(result[0]['catalog_kind'], 'boss_world')
        self.assertEqual(result[1], old[1])
        result[0]['details']['manual'] = False
        self.assertEqual(old, before)

    def test_one_map_unit_boundary_deduplicates_without_meter_scale(self):
        old = [dict(name='旧', x=0., y=0., kind='teleport')]
        result = fixed.merge_boss_sites(old, self.catalog(source_site(1, 'boss_minor', (1., 0.))))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['kind'], 'teleport')
        result = fixed.merge_boss_sites(old, self.catalog(source_site(1, 'boss_minor', (1.001, 0.))))
        self.assertEqual(len(result), 2)

    def test_only_three_boss_kinds_are_added_with_legacy_kind_mapping(self):
        kinds = ('boss_world', 'boss_elite', 'boss_minor', 'egg', 'habitat',
                 'exploration_challenge', 'kibo_puzzle')
        catalog = self.catalog(*(source_site(i, kind, (i * 10., 0.)) for i, kind in enumerate(kinds)))
        # 即使误将其他分组塞进 bosses，helper 仍按 kind 过滤。
        catalog['bosses'] = catalog['sites'] + (dict(site_id='tp', name='普通TP', position=[999, 0], kind='teleport'),)
        result = fixed.merge_boss_sites([], catalog)
        self.assertEqual([row['kind'] for row in result], ['teleport', 'teleport', 'minor'])
        self.assertEqual([row['catalog_kind'] for row in result], list(kinds[:3]))

    def test_existing_metadata_duplicates_and_missing_catalog_are_preserved(self):
        old = [dict(name='a', x=0., y=0., kind='minor', catalog_site_id='manual', catalog_kind='old'),
               dict(name='b', x=0., y=0., kind='teleport')]
        cat = self.catalog(source_site(1, 'boss_world', (0., 0.)), source_site(2, 'boss_elite', (.1, 0.)))
        result = fixed.merge_boss_sites(old, cat)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], old[0])
        self.assertEqual(result[1]['name'], 'b')
        self.assertEqual(result[1]['catalog_site_id'], 'site-1')
        for catalog in (None, {}, {'status': 'missing'}, {'status': 'invalid'}):
            with self.subTest(catalog=catalog):
                self.assertEqual(fixed.merge_boss_sites(old, catalog), old)

    def test_repeated_merge_is_idempotent(self):
        cat = self.catalog(source_site(1, 'boss_world'), source_site(2, 'boss_minor', (70., 0.)))
        result = fixed.merge_boss_sites([], cat)
        self.assertEqual(fixed.merge_boss_sites(result, cat), result)


class AssociateEggSiteTests(CatalogFixture):
    def associate(self, record=None, catalog=None, **kwargs):
        options = dict(units_per_meter=1., source_fresh=True)
        options.update(kwargs)
        return fixed.associate_egg_site(fake_record() if record is None else record,
                                       self.catalog(source_site()) if catalog is None else catalog, **options)

    def assert_not_measurement(self, result):
        self.assertEqual(result['kind'], 'catalog_association')
        self.assertIs(result['measurement'], False)
        self.assertIs(result['human_confirmed'], False)
        self.assertNotIn('position', result)
        self.assertNotIn('coordinate_anchor', result)
        self.assertNotIn('confirmed', result)
        for candidate in result['candidates']:
            self.assertNotIn('position', candidate)
            self.assertNotIn('catalog_position', candidate)
            self.assertNotIn('coordinate_anchor', candidate)

    def test_single_near_center_match_has_catalog_position_and_original_provenance(self):
        record, catalog = fake_record(), self.catalog(source_site())
        before_record, before_catalog = deepcopy(record), deepcopy(catalog)
        result = self.associate(record, catalog)
        self.assertEqual(result['status'], 'associated')
        self.assertEqual(result['site_id'], 'site-1')
        self.assertEqual(result['catalog_position'], [30., 0.])
        self.assertNotIn('catalog_site_id', result)
        self.assertEqual(result['total_candidates'], 1)
        self.assertEqual(result['source'], 'minimap')
        self.assertEqual(result['evidence']['capture_timestamp'], 100.)
        self.assertEqual(result['evidence']['map_id'], 'synthetic')
        self.assertEqual(result['evidence']['catalog_fingerprint'], catalog['fingerprint'])
        self.assertEqual(result['evidence']['catalog_source'], catalog['source'])
        self.assertEqual(result['evidence']['mode'], 'near_center')
        self.assertNotIn(str(self.root), json.dumps(result))
        self.assert_not_measurement(result)
        self.assertEqual(record, before_record)
        self.assertEqual(catalog, before_catalog)

    def test_default_freshness_is_false_and_timestamp_cannot_be_substituted(self):
        record, catalog = fake_record(), self.catalog(source_site())
        result = fixed.associate_egg_site(record, catalog, units_per_meter=1.)
        self.assertEqual(result['status'], 'unlocated')
        self.assertEqual(result['reason'], 'source_not_fresh')
        for stamp in (None, True, '100', float('nan'), float('inf')):
            with self.subTest(stamp=stamp):
                record['capture_timestamp'] = stamp
                record['timestamp'] = record['last_seen'] = 100.
                result = self.associate(record, catalog)
                self.assertEqual(result['status'], 'unlocated')
                self.assertNotIn('catalog_position', result)
        for fresh in (False, 1, 'yes', None):
            with self.subTest(fresh=fresh):
                result = self.associate(source_fresh=fresh)
                self.assertEqual(result['status'], 'unlocated')

    def test_world_marker_and_mixed_source_records_are_never_associated(self):
        for changes in ({'source': 'world_marker'}, {'source': None}, {'world_confirmed': True},
                        {'world_marker_seen_at': 10.}, {'coordinate_status': 'screen_marker_only'},
                        {'projection_reason': 'world_marker_no_range'}):
            with self.subTest(changes=changes):
                row = fake_record()
                row.update(changes)
                result = self.associate(row)
                self.assertEqual(result['status'], 'unlocated')
                self.assertEqual(result['candidates'], [])
                self.assertNotIn('catalog_position', result)

    def test_map_match_valid_catalog_fingerprint_and_positive_units_are_required(self):
        for change in ({'map_id': 'different'}, {'map_id': None}):
            row = fake_record()
            row.update(change)
            self.assertEqual(self.associate(row)['status'], 'unlocated')
        for units in (True, False, 0., -1., float('nan'), float('inf'), '1', None):
            with self.subTest(units=units):
                self.assertEqual(self.associate(units_per_meter=units)['status'], 'unlocated')
        for catalog in ({'status': 'missing'}, {'status': 'invalid'},
                        {'status': 'ok', 'map_id': 'synthetic', 'fingerprint': 'fake'}):
            self.assertEqual(self.associate(catalog=catalog)['status'], 'unlocated')

    def test_pose_must_be_verified_finite_and_at_most_10_meters(self):
        changes = ({'player_pose_verified': False}, {'player_pose_verified': 1}, {'player_pose': None},
                   {'player_pose': [True, 0.]}, {'player_pose': [float('inf'), 0.]},
                   {'player_pose_uncertainty_units': None}, {'player_pose_uncertainty_units': True},
                   {'player_pose_uncertainty_units': float('nan')}, {'player_pose_uncertainty_units': -1.},
                   {'player_pose_uncertainty_units': 10.001})
        for change in changes:
            with self.subTest(change=change):
                row = fake_record()
                row.update(change)
                result = self.associate(row)
                self.assertEqual(result['status'], 'unlocated')
                self.assertNotIn('catalog_position', result)
        self.assertEqual(self.associate(fake_record(error_m=10.))['status'], 'associated')

    def test_stored_world_estimate_and_uncertainty_are_recomputed(self):
        changes = ({'world_estimate': [30., 500.]}, {'world_estimate': [True, 0.]},
                   {'world_estimate': [float('nan'), 0.]}, {'world_estimate': None},
                   {'world_estimate_uncertainty_units': None}, {'world_estimate_uncertainty_units': True},
                   {'world_estimate_uncertainty_units': 9999.}, {'world_estimate_uncertainty_units': 0.},
                   {'world_estimate_uncertainty_units': -1.})
        for change in changes:
            with self.subTest(change=change):
                row = fake_record()
                row.update(change)
                result = self.associate(row)
                self.assertEqual(result['status'], 'unlocated')
                self.assertNotIn('catalog_position', result)

    def test_old_coordinate_anchor_or_latest_pose_does_not_repair_current_record(self):
        row = fake_record()
        row['coordinate_anchor'] = dict(position=[30., 0.], player_pose=[0., 0.], player_pose_verified=True,
                                        uncertainty_units=1., capture_timestamp=99.)
        row['world_estimate'] = None
        self.assertEqual(self.associate(row)['status'], 'unlocated')
        row = fake_record()
        row['player_pose'] = [1000., 1000.]
        self.assertEqual(self.associate(row)['reason'], 'world_estimate_mismatch')

    def test_icon_center_offset_geometry_and_scale_must_agree(self):
        def change_icon(key, value):
            row = fake_record()
            row['icon'][key] = value
            return row
        rows = [change_icon('center', [0., 0.]), change_icon('pixel_offset', [True, 0.]),
                change_icon('pixel_offset', [0., 0.]), change_icon('edge_clamped', 0)]
        for field, value in (('frame_size', [True, 1080]), ('frame_size', None),
                             ('icon', {}), ('edge_clamped', None), ('scale_assumption', None)):
            row = fake_record()
            row[field] = value
            rows.append(row)
        for key, value in (('north_up', False), ('radius_m', True), ('radius_m', -60.),
                           ('effective_radius_px', 100.), ('effective_radius_px', float('nan'))):
            row = fake_record()
            row['scale_assumption'][key] = value
            rows.append(row)
        for row in rows:
            with self.subTest(row=row):
                self.assertEqual(self.associate(row)['status'], 'unlocated')

    def test_small_match_gate_and_runtime_units_are_used_without_navigation_changes(self):
        units = 3.2768
        record = fake_record(units=units, error_m=2.)
        expected = 30. * units
        catalog = self.catalog(source_site(position=(expected + 11.9 * units, 0.)))
        result = self.associate(record, catalog, units_per_meter=units)
        self.assertEqual(result['status'], 'associated')
        self.assertAlmostEqual(result['evidence']['association_gate_m'], 12.)
        catalog = self.catalog(source_site(position=(expected + 12.1 * units, 0.)))
        self.assertEqual(self.associate(record, catalog, units_per_meter=units)['status'], 'unmatched')
        # 该记录投影不确定度约27.5m，不能直接拿它扩大为宽邻近吸附。
        catalog = self.catalog(source_site(position=(expected + 25. * units, 0.)))
        self.assertEqual(self.associate(record, catalog, units_per_meter=units)['status'], 'unmatched')

    def test_multiple_nearby_sites_are_ambiguous_even_if_one_is_closer(self):
        catalog = self.catalog(source_site(1), source_site(2, position=(31., 0.)))
        result = self.associate(catalog=catalog)
        self.assertEqual(result['status'], 'ambiguous')
        self.assertEqual(result['total_candidates'], 2)
        self.assertNotIn('catalog_position', result)
        self.assertNotIn('site_id', result)
        self.assert_not_measurement(result)

    def test_candidates_are_bounded_but_total_count_preserves_ambiguity(self):
        catalog = self.catalog(*(source_site(i) for i in range(30)))
        result = self.associate(catalog=catalog)
        self.assertEqual(result['status'], 'ambiguous')
        self.assertEqual(result['total_candidates'], 30)
        self.assertEqual(len(result['candidates']), 16)
        self.assert_not_measurement(result)

    def test_catalog_absence_and_non_egg_sites_do_not_exclude_the_observation(self):
        row = fake_record()
        before = deepcopy(row)
        kinds = ('habitat', 'boss_minor', 'boss_world', 'boss_elite', 'exploration_challenge', 'kibo_puzzle')
        catalog = self.catalog(*(source_site(i, kind) for i, kind in enumerate(kinds)))
        catalog['eggs'] = catalog['sites']
        for cat in (catalog, self.catalog(), self.catalog(source_site(position=(500., 0.)))):
            result = self.associate(row, cat)
            self.assertEqual(result['status'], 'unmatched')
            self.assertEqual(result['total_candidates'], 0)
            self.assertNotIn('excluded', result)
            self.assertEqual(row, before)

    def test_45m_boundary_projects_and_outer_ring_has_bearing_candidates_only(self):
        record = fake_record(offset=(84.8 * 45 / 60, 0.))
        result = self.associate(record, self.catalog(source_site(position=(45., 0.))))
        self.assertEqual(result['status'], 'associated')
        record = fake_record(offset=(84.8 * 45.001 / 60, 0.))
        result = self.associate(record, self.catalog(source_site(position=(90., 0.))))
        self.assertEqual(result['status'], 'bearing_candidates')
        self.assertEqual(result['evidence']['mode'], 'bearing')
        self.assertNotIn('catalog_position', result)
        self.assert_not_measurement(result)

    def test_edge_ignores_forged_world_estimate_and_bearing_and_has_no_exact_position(self):
        record = fake_record(offset=(69., 0.))
        record['world_estimate'] = [90., 0.]
        record['world_estimate_uncertainty_units'] = .1
        record['icon']['bearing_deg'] = 270.
        catalog = self.catalog(source_site(1, position=(90., 0.)), source_site(2, position=(-90., 0.)))
        result = self.associate(record, catalog)
        self.assertEqual(result['status'], 'bearing_candidates')
        self.assertEqual(result['candidates'][0]['site_id'], 'site-1')
        self.assertEqual(result['evidence']['bearing_deg'], 90.)
        self.assertNotIn('catalog_position', result)
        self.assertNotIn('site_id', result)
        self.assert_not_measurement(result)

    def test_derived_edge_cannot_be_hidden_by_false_flags_or_fake_near_center_field(self):
        record = fake_record(offset=(69., 0.))
        record['edge_clamped'] = record['icon']['edge_clamped'] = False
        record['apparent_distance_m'] = 30.
        record['coordinate_eligible'] = True
        result = self.associate(record, self.catalog(source_site(position=(90., 0.))))
        self.assertEqual(result['status'], 'bearing_candidates')
        self.assertIs(result['evidence']['edge_clamped'], True)
        self.assertNotIn('catalog_position', result)

    def test_edge_multiple_candidates_stay_ambiguous_and_outputs_stay_bounded(self):
        record = fake_record(offset=(69., 0.))
        catalog = self.catalog(*(source_site(i, position=(60. + i * 2., 0.)) for i in range(20)))
        result = self.associate(record, catalog)
        self.assertEqual(result['status'], 'ambiguous')
        self.assertEqual(result['total_candidates'], 20)
        self.assertEqual(len(result['candidates']), 16)
        self.assertNotIn('catalog_position', result)
        self.assert_not_measurement(result)

    def test_edge_invalid_pose_or_stale_frame_is_unlocated(self):
        record = fake_record(offset=(69., 0.))
        catalog = self.catalog(source_site(position=(90., 0.)))
        self.assertEqual(self.associate(record, catalog, source_fresh=False)['status'], 'unlocated')
        record['player_pose_verified'] = False
        self.assertEqual(self.associate(record, catalog)['status'], 'unlocated')

    def test_bearing_cone_range_prior_and_zero_direction_do_not_invent_candidates(self):
        record = fake_record(offset=(69., 0.))
        catalog = self.catalog(source_site(1, position=(30., 0.)), source_site(2, position=(196., 0.)),
                               source_site(3, position=(0., 90.)), source_site(4, position=(-90., 0.)))
        result = self.associate(record, catalog)
        self.assertEqual(result['status'], 'unmatched')
        zero = fake_record(offset=(0., 0.), edge=True)
        self.assertEqual(self.associate(zero, catalog)['reason'], 'invalid_bearing')

    def test_nondefault_frame_geometry_is_verified_using_the_same_projection(self):
        record = fake_record(offset=(21.2, 0.), size=(960, 540))
        result = self.associate(record)
        self.assertEqual(result['status'], 'associated')
        self.assertEqual(result['catalog_position'], [30., 0.])

    def test_loaded_snapshot_helpers_have_no_per_frame_filesystem_or_network_access(self):
        row = fake_record()
        catalog = self.catalog(source_site(), source_site(2, 'boss_minor', (100., 0.)))
        # 导入已完成后，纯 helper 不得触发文件访问；源文件可已不存在。
        self.path.unlink()
        with patch.object(fixed.os, 'open', side_effect=AssertionError('逐帧不能读盘')), \
                patch.object(Path, 'open', side_effect=AssertionError('逐帧不能读盘')), \
                patch('socket.socket', side_effect=AssertionError('禁止网络')):
            for _ in range(3):
                self.assertEqual(self.associate(row, catalog)['status'], 'associated')
                self.assertEqual(len(fixed.merge_boss_sites([], catalog)), 1)


if __name__ == '__main__':
    unittest.main()
