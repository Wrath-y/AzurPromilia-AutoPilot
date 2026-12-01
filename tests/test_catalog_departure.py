"""目录身份、实测落点与录制首样本分开取证；不创建真实控制器。"""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from src.autopilot.runner import AutopilotPatrolRunner
from src.map.geometry import Point
from src.map.map_data import WorldMap, load_map
from src.map.patrol_routes import (RouteError, consume_departure, is_recorded_path, load_active_route,
                                   parse_route_document, plan_authored_departure, save_route, validate_route)
from src.map.wasd_navigation import Context, Measurement, NavigationError


MID = 'sprout_valley'
RID = 'rec-99a6c519b849-all'
UUID = 'wp-9a49fb9f-39b1-4913-9540-2a3d1f79b188'
ICON = dict(x=1407.2, y=239.1)
LANDING = Point(1423.4822616304282, 208.71098778681335)
U = 3.2768
ERROR = 13.998911059134699
CTX = Context('新芽山谷', 'manual-fixed-camera', 'speed', 'this-run')
ORIGIN = Measurement(LANDING, 100., 'landing-frame', CTX, True)


def served(entries, target, recorded=True, origin=ORIGIN):
    task = SimpleNamespace(_first_report={'teleport': dict(target=target, arrival_visual_verified=True,
                                                          landing_frame_id=origin.frame_id)},
        _patrol_budget=Mock(), _patrol_waypoint_altitude=Mock(), _patrol_units=U,
        _patrol_map_id=MID, _wasd_context=CTX, _patrol_recorded_path=recorded)
    passed = []
    runner = SimpleNamespace(task=task, units=U, route=entries, origin=origin, origin_error=ERROR,
                             leading_ground=0, cursor=0, _record_pass=passed.append)
    return task, runner, passed


class CatalogDeparture(unittest.TestCase):
    def setUp(self):
        self.world = WorldMap(MID, [(0,0), (3000,0), (3000,3000), (0,3000)],
                              teleports=[dict(ICON, name='简易星脉')], bosses=[dict(x=700., y=500., name='Boss')])
        self.raw = dict(id=RID, name='手动录制104', waypoints=[
            dict(ICON, id=UUID, name='TP · 风障山坞', must_reach=True),
            dict(id='w1', x=1423.5005254054367, y=208.64411269305037, altitude_seconds=1.),
            dict(id='w25', x=1434.3569381394252, y=239.20001878878963)])
        self.ref = dict(ICON, map_id=MID, kind='teleport')

    def projected(self, raw=None):
        return plan_authored_departure(validate_route(raw or self.raw, self.world), self.world, U)

    def test_schema_import_save_export_keeps_exact_reference_and_optional_fields(self):
        for kind, xy in [('teleport', ICON), ('boss', dict(x=700., y=500.))]:
            raw = deepcopy(self.raw)
            raw.update(id='custom-1', follow_mode='recorded_path')
            raw['waypoints'][0] = dict(id='anchor', **xy, departure_ref=dict(xy, map_id=MID, kind=kind))
            raw['waypoints'][2]['recording_gap_before'] = True
            doc = dict(schema_version=1, map_id=MID, route=raw)
            checked = parse_route_document(doc, MID, self.world)
            with TemporaryDirectory() as d:
                path = Path(d)/'routes.json'
                save_route(self.world, checked, path=path)
                loaded = load_active_route(self.world, path)
                self.assertEqual(checked, loaded.to_dict())
                self.assertEqual(checked, parse_route_document(dict(doc, route=loaded.to_dict()), MID, self.world))
                entries, tp = plan_authored_departure(loaded, self.world, U)
                self.assertEqual(tp['catalog_kind'], kind)
                self.assertTrue(entries[2]['recording_gap_before'])
                self.assertNotIn('recording_gap_before', entries[0])
        old = validate_route(self.raw, self.world).to_dict()
        self.assertNotIn('follow_mode', old)
        self.assertTrue(old['waypoints'][0]['must_reach'])
        self.assertNotIn('departure_ref', old['waypoints'][0])

    def test_invalid_conflicting_ambiguous_or_wrong_catalog_rejected(self):
        def check(change, world=None):
            r = deepcopy(self.raw)
            r['waypoints'][0].update(must_reach=False, departure_ref=self.ref.copy())
            change(r)
            with self.assertRaises(RouteError): validate_route(r, world or self.world)
        for patch in [dict(kind='spawn'), dict(map_id='felis'), dict(kind='boss'), dict(x=1407.20001), dict(x=True), dict(id='extra')]:
            check(lambda r: r['waypoints'][0]['departure_ref'].update(patch))
        check(lambda r: r['waypoints'][0].update(must_reach=True))
        check(lambda r: r['waypoints'].reverse())
        check(lambda r: r.update(follow_mode='yes'))
        check(lambda r: r['waypoints'][1].update(recording_gap_before=1))
        check(lambda r: None, replace(self.world, teleports=self.world.teleports*2))
        for rid, ok in [('rec-0123456789ab-1', True), ('rec-0123456789ab-0', False),
                        ('rec-0123456789ab-other', False), ('手动录制104', False)]:
            self.assertEqual(is_recorded_path(rid), ok)

    def test_required_points_and_arbitrary_nearby_points_never_inferred_as_origin(self):
        for change in [lambda r: r.update(id='not-recorded'), lambda r: r['waypoints'][0].update(id='must'),
                       lambda r: r['waypoints'][0].update(x=1407.3), lambda r: r['waypoints'][0].update(name='普通航点'),
                       lambda r: r['waypoints'][0].update(altitude_seconds=1.), lambda r: r['waypoints'][1].update(id='nearby')]:
            r = deepcopy(self.raw); change(r)
            entries, tp = self.projected(r)
            task, runner, passed = served(entries, tp)
            AutopilotPatrolRunner._depart(runner)
            self.assertFalse(passed)
            task._patrol_waypoint_altitude.assert_not_called()
        for patch in [dict(id='nearby'), dict(must_reach=True), dict(recording_gap_before=True), dict(x=1460.)]:
            r = deepcopy(self.raw)
            r['waypoints'][0].update(must_reach=False, departure_ref=self.ref)
            r['waypoints'][1].update(patch)
            entries, tp = self.projected(r)
            _, runner, passed = served(entries, tp)
            AutopilotPatrolRunner._depart(runner)
            self.assertEqual([p['point_id'] for p in passed], [UUID])

    def test_no_stale_cached_uncertain_cross_context_or_wrong_selection_credit(self):
        entries, tp = self.projected()
        for origin, error, target in [(replace(ORIGIN, verified=False, source='tp_observation_cache'), ERROR, tp),
                (replace(ORIGIN, context=replace(CTX, calibration_id='old-run')), ERROR, tp),
                (ORIGIN, ERROR, dict(tp, catalog_kind='boss')), (ORIGIN, ERROR, dict(tp, catalog_map_id='felis')),
                (ORIGIN, ERROR, dict(tp, x=1407.3)), (ORIGIN, float('nan'), tp), (ORIGIN, 6.1*U, tp)]:
            task, _, passed = served(entries, target)
            with self.assertRaises(NavigationError): consume_departure(task, entries, origin, error, passed.append)
            self.assertFalse(passed)
            task._patrol_waypoint_altitude.assert_not_called()
        task, _, passed = served(entries, tp)
        with self.assertRaises(NavigationError): consume_departure(task, entries, replace(ORIGIN, frame_id='previous'), ERROR, passed.append)
        self.assertFalse(passed)

    def test_action_interruption_or_cancel_never_advances_w1(self):
        entries, tp = self.projected()
        for budget, altitude in [([NavigationError('cancel')], None), (None, [None, NavigationError('action')]),
                                 ([None, None, None, NavigationError('cancel')], None)]:
            task, runner, passed = served(entries, tp)
            task._patrol_budget.side_effect = budget
            task._patrol_waypoint_altitude.side_effect = altitude
            with self.assertRaises(NavigationError): AutopilotPatrolRunner._depart(runner)
            self.assertNotIn('w1', [p['point_id'] for p in passed])

    def test_old_nonmandatory_near_catalog_cache_keeps_2_world_units_not_meters(self):
        entries = [dict(ICON, point_id='default', altitude_seconds=7.)]
        for x, count in [(1408.7,1), (1409.21,0), (True,0), (float('nan'),0)]:
            task, _, passed = served(entries, dict(ICON, x=x))
            cached = replace(ORIGIN, source='tp_observation_cache', verified=False)
            self.assertEqual(consume_departure(task, entries, cached, ERROR, passed.append), count)
            self.assertEqual(len(passed), count)

    def assert_departed(self, entries, tp, origin, error):
        task, runner, passed = served(entries, tp, origin=origin)
        runner.origin_error = error
        start, _, departure = AutopilotPatrolRunner._depart(runner)
        self.assertEqual(start, departure)
        self.assertEqual(departure, origin.position.as_tuple())
        self.assertEqual([p['point_id'] for p in passed], [UUID, 'w1'])
        self.assertEqual([p['kind'] for p in passed], ['tp_departure','recorded_departure_action'])
        self.assertEqual(entries[runner.cursor]['point_id'], 'w25')
        actions = [(args[0]['point_id'], args[0]['altitude_seconds'], args[2])
                   for args, _ in task._patrol_waypoint_altitude.call_args_list if args[0]['altitude_seconds']]
        self.assertEqual(actions, [('w1', 1., origin.position)])

    def test_13_signature_and_new_reference_identical_departure(self):
        for explicit in (False,True):
            r = deepcopy(self.raw)
            if explicit:
                r.update(id='custom-fresh', follow_mode='recorded_path')
                r['waypoints'][0].update(must_reach=False, departure_ref=self.ref)
            entries, tp = self.projected(r)
            self.assert_departed(entries, tp, ORIGIN, ERROR)

    def test_exact_local_13_route_and_independent_run_evidence_if_present(self):
        root = Path(__file__).resolve().parents[1]/'out/smooth-route-13-local-20261119/ready/data'
        files = {'special_kibo_outputs/patrol_routes.json': 'b141211c52e411c5ee3d815241ac9f8ed177e3e84d45a60c3305c4bbc47990fa',
                 'checkpoints/short_full_patrol/080065eeeff94764b66283d82018c00e/summary.json': 'cd93b546270ffd412c22c620ca7fbff93d3ca1aafc1fdb5a24d1c2fa1e150403',
                 'assets/map/sprout_valley.json': '26de08f4250916414e1f381f5e0e7a5208f9dc1882d3b1a684bc5e8d7116861e'}
        payload = []
        for path, digest in files.items():
            if not (root/path).is_file(): self.skipTest('无原版13资料；另有固定回归样例')
            data = (root/path).read_bytes()
            if sha256(data).hexdigest() != digest: self.skipTest('版本13资料已变化，不以用户数据代替固定回放')
            payload.append(data)
        raw = json.loads(payload[0])['maps'][MID]['routes'][RID]
        report = json.loads(payload[1])
        obs = next(o for o in report['observations'] if o['label']=='teleport_arrival')
        evidence = obs['measurement']
        origin = Measurement(Point(**evidence['position']), evidence['captured_at'], evidence['frame_id'],
                             Context(**evidence['context']), evidence['verified'], evidence['source'])
        self.assertEqual(origin.position, LANDING)
        self.assertEqual(report['teleport']['target'], dict(ICON, name='简易星脉'))
        world = load_map(root/'assets/map/sprout_valley.json')
        entries, tp = plan_authored_departure(validate_route(raw, world), world, U)
        self.assertEqual([e['point_id'] for e in entries], [p['id'] for p in raw['waypoints']])
        self.assertEqual(len(entries[2:]),109)
        self.assertEqual(tp['name'], report['teleport']['target']['name'])
        task, runner, passed = served(entries, tp, origin=origin)
        task._wasd_context = origin.context
        runner.origin_error = obs['uncertainty_world']
        self.assertEqual(AutopilotPatrolRunner._depart(runner)[2], LANDING.as_tuple())
        self.assertEqual([(p['point_id'], p['kind']) for p in passed], [(UUID,'tp_departure'), ('w1','recorded_departure_action')])
        self.assertEqual(entries[runner.cursor]['point_id'], 'w25')
        self.assertEqual([args[0]['altitude_seconds'] for args, _ in task._patrol_waypoint_altitude.call_args_list], [0., 1.])
