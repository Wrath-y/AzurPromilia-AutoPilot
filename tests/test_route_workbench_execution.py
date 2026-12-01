"""工作台新格式与净升降；纯Mock、不建立游戏输入通道。"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from src.map.patrol_routes import RouteError, parse_route_document, validate_route
from src.map.recorded_route_edit import preview_edit, project, source_digest
from src.map.route_actions import legacy_projection
from src.map.patrol_motion import TPObservationStore
from src.tasks.recorded_feedback import LegClock
from src.tasks.route_action_execution import execute


def recorded():
    samples = [dict(t=float(t), x=float(t * 10), y=float(20 if t in (2, 3) else 0),
                    phase='air', segment=1, heading=0.) for t in range(7)]
    raw = dict(version=1, reference_speed=907., duration=6., samples=samples,
        intervals=[dict(id='a', key='Space', start=1., end=3., phase='air', segment=1),
                   dict(id='b', key='Ctrl', start=3., end=4., phase='air', segment=1),
                   dict(id='c', key='Space', start=4., end=5., phase='air', segment=1)],
        turns=[], turn_source='raw_relative', issues=[])
    return dict(id='r-test', name='测试', follow_mode='recorded_path', input_track=raw,
        waypoints=[dict(id=f'w{t}', x=p['x'], y=p['y'], track_t=p['t']) for t, p in enumerate(samples)])


def edited(route, start=1, end=4):
    candidate = deepcopy(route)
    candidate['waypoints'] = [p for i, p in enumerate(route['waypoints']) if i <= start or i >= end]
    candidate['recorded_edit'] = dict(version=1, source_digest='', spans=[dict(id='edit-1',
        start_t=float(start), end_t=float(end), start_id=f'w{start}', end_id=f'w{end}')])
    return preview_edit(route, candidate)['route']


class RecordedEditTests(unittest.TestCase):
    def test_delete_changes_execution_chord_and_preserves_source(self):
        route = recorded()
        source = deepcopy(route)
        result = edited(route)
        self.assertEqual(route, source)
        self.assertEqual(result['input_track'], source['input_track'])
        self.assertEqual(result['recorded_edit']['spans'][0]['net_vertical_seconds'], 1.)
        legs = project(result)
        selected = [leg for leg in legs if leg.edited]
        self.assertEqual(len(selected), 1)
        self.assertEqual((selected[0].start, selected[0].end), ((10., 0.), (40., 0.)))
        self.assertEqual(selected[0].vertical_due(.5, 0.), {'Space': .5, 'Ctrl': 0.})
        self.assertEqual(sum(l.vertical_due(1., 999.)['Space'] for l in legs if not l.edited), 1.)
        self.assertEqual(result['recorded_edit']['source_digest'], source_digest(source['input_track']))

    def test_forged_source_or_net_and_missing_span_are_rejected(self):
        result = edited(recorded())
        for key, value in (('source_digest', '0' * 64), ('version', 2)):
            row = deepcopy(result)
            row['recorded_edit'][key] = value
            with self.assertRaises(RouteError):
                validate_route(row)
        row = deepcopy(result)
        row['recorded_edit']['spans'][0]['net_vertical_seconds'] = 99.
        with self.assertRaises(RouteError):
            validate_route(row)
        candidate = deepcopy(recorded())
        candidate['waypoints'][2]['x'] += 20
        candidate['recorded_edit'] = dict(version=1, source_digest='', spans=[dict(id='e', start_t=4., end_t=5., start_id='w4', end_id='w5')])
        with self.assertRaisesRegex(RouteError, '相邻执行区间'):
            preview_edit(recorded(), candidate)

    def test_unselected_overlaps_peaks_and_zero_length_keep_local_clock(self):
        route = recorded()
        route['input_track']['intervals'].append(dict(id='overlap', key='Ctrl', start=4., end=5., phase='air', segment=1))
        route['input_track']['intervals'].sort(key=lambda a: a['start'])
        for p in route['waypoints'][4:]:
            p['x'], p['y'] = 40., 0.
        result = edited(route)
        zero = next(l for l in project(result) if l.start_t == 4.)
        self.assertEqual(zero.length, 0.)
        self.assertEqual(zero.vertical_due(0., .5), {'Space': .5, 'Ctrl': .5})
        clock = LegClock(zero, 10.)
        self.assertEqual(clock.deficits(10.5), {'Space': .5, 'Ctrl': .5})
        self.assertFalse(clock.complete(12.))
        clock.credit('Space', 1.)
        clock.credit('Ctrl', 1.)
        self.assertTrue(clock.complete(12.))

    def test_phase_and_gesture_boundaries_are_retained(self):
        route = recorded()
        for p in route['input_track']['samples'][3:]:
            p['phase'] = 'ground'
        route['input_track']['intervals'][1]['phase'] = 'landing'
        route['input_track']['intervals'][2]['phase'] = 'ground'
        result = edited(route, 1, 5)
        legs = project(result)
        self.assertTrue(any(l.boundary for l in legs))
        self.assertTrue(any(l.phase == 'ground' for l in legs))
        self.assertTrue(all(l.net_seconds is None for l in legs if l.boundary or l.phase == 'ground'))

    def test_v2_round_trip_and_v1_rejection(self):
        result = edited(recorded())
        self.assertEqual(parse_route_document(dict(schema_version=2, map_id='m', route=result), 'm'), result)
        with self.assertRaises(RouteError):
            parse_route_document(dict(schema_version=1, map_id='m', route=result), 'm')
        bare = validate_route(recorded()).to_dict()
        self.assertNotIn('recorded_edit', bare)
        self.assertTrue(validate_route(bare).recorded_path)

    def test_progress_cannot_jump_back_or_consume_another_leg(self):
        leg = next(l for l in project(edited(recorded())) if l.edited)
        clock = LegClock(leg, 0.)
        self.assertAlmostEqual(clock.observe((25., 0.)), .5)
        self.assertEqual(clock.observe((10., 0.)), .5)
        self.assertEqual(clock.deficits(1.), {'Space': .5, 'Ctrl': 0.})
        clock.credit('Space', .25)
        self.assertEqual(clock.deficits(2.), {'Space': .25, 'Ctrl': 0.})


class RouteActionsTests(unittest.TestCase):
    def route(self):
        return dict(id='custom', name='', actions_version=1, waypoints=[
            dict(id='a', x=0, y=0, actions=[dict(id='t', kind='takeoff'), dict(id='u', kind='ascend', seconds=2.)]),
            dict(id='b', x=100, y=0, actions=[dict(id='l', kind='land', seconds=1.)])])

    def test_actions_roundtrip_order_and_no_legacy_duplication(self):
        row = self.route()
        self.assertEqual([a['id'] for a in validate_route(row).to_dict()['waypoints'][0]['actions']], ['t', 'u'])
        row['waypoints'][0]['altitude_seconds'] = 2
        with self.assertRaises(RouteError):
            validate_route(row)
        row = self.route()
        row['waypoints'][1]['actions'][0]['id'] = 't'
        with self.assertRaises(RouteError):
            validate_route(row)

    def test_legacy_projection_preserves_takeoff_vertical_land_order(self):
        entries = [dict(altitude_seconds=2.), dict(ground_arrival=True, landing_seconds=1., altitude_seconds=3.),
                   dict(ground_arrival=False)]
        result = legacy_projection(entries)
        self.assertEqual([a['kind'] for a in result[0]['actions']], ['ascend'])
        self.assertEqual([a['kind'] for a in result[1]['actions']], ['takeoff', 'ascend'])
        self.assertNotIn('actions', entries[0])

    def test_action_ledger_blocks_unknown_and_completed_replay(self):
        calls = []
        task = SimpleNamespace(_patrol_action_done=set(), _patrol_action_unknown=set(),
            _patrol_altitude_done=set(), _patrol_active_route_id='custom', _first_report={},
            _patrol_budget=lambda: None, _flight=SimpleNamespace(release_all=lambda: True),
            _patrol_takeoff=lambda: calls.append('takeoff'),
            _patrol_ensure_grounded=lambda *a, **k: calls.append('land'))
        entry = dict(point_id='a', actions=[dict(id='t', kind='takeoff')])
        execute(task, entry, 0, SimpleNamespace())
        execute(task, entry, 0, SimpleNamespace())
        self.assertEqual(calls, ['takeoff'])
        task._patrol_action_done.clear()
        task._patrol_action_unknown.add('t')
        execute(task, entry, 0, SimpleNamespace())
        self.assertEqual(calls, ['takeoff'])


class BaselineTests(unittest.TestCase):
    def test_baseline_is_historical_and_tuple_invalidate_persists_tombstone(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'tp.json'
            store = TPObservationStore(path)
            row = store.lookup('sprout_valley', dict(x=1407.2, y=239.1), camera_id='manual-fixed-camera', max_landing_distance=300.)
            self.assertIsNotNone(row)
            self.assertFalse(path.exists())
            self.assertEqual(row['timestamp'], 1795266504.96103)
            self.assertFalse(row['baseline']['consistent'])
            self.assertEqual(len(row['baseline']['source_sha256']), 64)
            store.invalidate('sprout_valley', (1407.2, 239.1))
            self.assertIsNone(TPObservationStore(path).lookup('sprout_valley', dict(x=1407.2, y=239.1),
                camera_id='manual-fixed-camera', max_landing_distance=300.))
