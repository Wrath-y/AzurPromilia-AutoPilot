"""G34仅合成地图/临时目录/进程内HTTP，诊断不创建输入或捕获通道。"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from fastapi.testclient import TestClient
from src.map.patrol_recovery import route_fingerprint
from src.map.patrol_routes import RouteError, effective_altitude_mode, validate_route
from tools.frontend_ui_fixture import seed_ui_fixture, create_ui_app
from tools.desktop_fixture import snapshot_tree

class RouteDiagnostics(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name);seed_ui_fixture(self.root)
    def client(self,readonly=True):
        app,runtime=create_ui_app(self.root,token='check',readonly=readonly,static_dir=self.root/'none')
        self.addCleanup(runtime.shutdown)
        return self.enterContext(TestClient(app,base_url='http://127.0.0.1'))
    def route(self):
        return {'id':'sample','name':'诊断航线','waypoints':[{'id':'a','x':0,'y':0},{'id':'b','x':30,'y':20}]}
    def test_point_errors_have_stable_id_field_and_zero_based_index(self):
        for field,value in [('altitude_seconds',16),('x',10**100),('must_reach','yes'),('ground_arrival','yes'),('name',{})]:
            route=self.route();route['waypoints'][1][field]=value
            with self.subTest(field=field),self.assertRaises(RouteError) as caught:validate_route(route)
            issue=caught.exception.issues[0]
            self.assertEqual(issue['waypoint_id'],'b');self.assertEqual(issue['waypoint_index'],1)
            self.assertEqual(issue['field'],field);self.assertIn('第2',issue['message'])
    def test_duplicate_id_identifies_second_point(self):
        route=self.route();route['waypoints'][1]['id']='a'
        with self.assertRaises(RouteError) as caught:validate_route(route)
        self.assertEqual(caught.exception.issues[0]['code'],'duplicate_waypoint_id')
        self.assertEqual(caught.exception.issues[0]['waypoint_index'],1)
    def test_readonly_check_reports_valid_and_invalid_without_writing(self):
        before=snapshot_tree(self.root);client=self.client()
        good=client.post('/api/maps/island/routes/validate',json={'route':self.route()},headers={'X-Kibo-Token':'check'}).json()
        self.assertTrue(good['ok']);self.assertTrue(good['valid']);self.assertTrue(good['readonly']);self.assertEqual(good['issues'],[])
        route=self.route();route['waypoints'][1]['x']=9999
        bad=client.post('/api/maps/island/routes/validate',json={'route':route},headers={'X-Kibo-Token':'check'}).json()
        self.assertTrue(bad['ok']);self.assertFalse(bad['valid'])
        issue=bad['issues'][0]
        self.assertEqual(issue['segment_index'],0);self.assertEqual(issue['waypoint_id'],'b')
        self.assertEqual(issue['start_waypoint_id'],'a');self.assertEqual(issue['end_waypoint_id'],'b')
        self.assertIsInstance(bad['map_revision'],str);self.assertEqual(snapshot_tree(self.root),before)
    def test_writable_check_is_still_read_only(self):
        before=snapshot_tree(self.root);client=self.client(False)
        for _ in range(2):
            result=client.post('/api/maps/island/routes/validate',json={'route':self.route()},headers={'X-Kibo-Token':'check'}).json()
            self.assertTrue(result['valid']);self.assertFalse(result['readonly'])
        self.assertEqual(snapshot_tree(self.root),before)
    def test_http400_preserves_detail_and_adds_issues_without_saving(self):
        before=snapshot_tree(self.root);client=self.client(False)
        route=self.route();route['waypoints'][1]['x']=9999
        for path,payload in [('',{'route':route}),('/import',route)]:
            response=client.post('/api/maps/island/routes'+path,json=payload,headers={'X-Kibo-Token':'check'})
            self.assertEqual(response.status_code,400)
            body=response.json();self.assertIn('航线操作失败',body['detail']);self.assertIn('第1段',body['detail'])
            self.assertEqual(body['issues'][0]['segment_index'],0)
        self.assertEqual(snapshot_tree(self.root),before)
    def test_check_keeps_token_host_unknown_map_and_body_gates(self):
        client=self.client();before=snapshot_tree(self.root)
        url='/api/maps/island/routes/validate';payload={'route':self.route()}
        self.assertEqual(client.post(url,json=payload).status_code,401)
        self.assertEqual(client.post(url,json=payload,headers={'X-Kibo-Token':'check','Host':'evil.example'}).status_code,403)
        self.assertEqual(client.post('/api/maps/missing/routes/validate',json=payload,headers={'X-Kibo-Token':'check'}).status_code,404)
        self.assertEqual(client.post(url,json={'route':[]},headers={'X-Kibo-Token':'check'}).status_code,422)
        self.assertEqual(snapshot_tree(self.root),before)
    def test_route_count_and_invalid_ids_have_no_invented_point_coordinates(self):
        for route,code in [({'id':'sample','name':'x','waypoints':[]},'waypoint_count'),({'id':'../bad','waypoints':[]},'route_id')]:
            with self.subTest(code=code),self.assertRaises(RouteError) as caught:validate_route(route)
            issue=caught.exception.issues[0];self.assertEqual(issue['code'],code)
            self.assertNotIn('x',issue);self.assertNotIn('y',issue)

    def test_legacy_route_fingerprint_and_auto_mode_are_stable(self):
        route = self.route()
        # schema 1 旧版规范化输出；不能给旧航线写入推导值或空模式。
        legacy = {**route, 'waypoints': [dict(p, x=float(p['x']), y=float(p['y']), name='',
            must_reach=False, altitude_seconds=0., ground_arrival=False, landing_seconds=0.) for p in route['waypoints']]}
        digest = hashlib.sha256(json.dumps(legacy, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
        self.assertEqual(validate_route(route).to_dict(), legacy)
        self.assertEqual(route_fingerprint(validate_route(route)), digest)
        for seconds in (0, .01, -.01, 3, -3, 3.01, -3.01, 15, -15):
            self.assertEqual(effective_altitude_mode(seconds), 'smooth' if 0 < abs(seconds) <= 3 else 'stop')
            for mode in ('stop', 'smooth'):
                self.assertEqual(effective_altitude_mode(seconds, mode), mode)
        for bad in (None, False, 0, 'auto', 'SMOOTH', [], {}):
            route['waypoints'][1]['altitude_mode'] = bad
            with self.subTest(bad=bad), self.assertRaises(RouteError) as error:
                validate_route(route)
            self.assertEqual(error.exception.issues[0]['field'], 'altitude_mode')

    def test_altitude_mode_round_trip_through_import_save_export_and_report_draft(self):
        client = self.client(False)
        url = '/api/maps/island/routes'
        headers = {'X-Kibo-Token': 'check'}
        route = self.route()
        route['waypoints'][0]['altitude_seconds'] = 3.0
        route['waypoints'][1].update(altitude_seconds=-3.1, altitude_mode='stop')
        route['waypoints'].append(dict(id='c', x=40, y=20, altitude_seconds=3.01, altitude_mode='smooth'))
        route['waypoints'].append(dict(id='d', x=50, y=20, altitude_seconds=0.1))
        shift = [{'offset_seconds': .125, 'duration_seconds': .875, 'keys': ['W', 'Space']},
                 {'offset_seconds': 1., 'duration_seconds': 2., 'keys': ['W']}]
        route['waypoints'][1]['sprint_intervals'] = shift
        def modes(points):
            self.assertNotIn('sprint_intervals', points[0])
            self.assertEqual(points[1]['sprint_intervals'], shift)
            self.assertNotIn('altitude_mode', points[0])
            self.assertEqual([(p['altitude_seconds'], p.get('altitude_mode')) for p in points],
                             [(3.0, None), (-3.1, 'stop'), (3.01, 'smooth'), (0.1, None)])
        document = dict(schema_version=1, map_id='island', route=route)
        before = snapshot_tree(self.root)
        draft = client.post(url+'/import', json=document, headers=headers).json()['route']
        modes(draft['waypoints'])
        self.assertEqual(snapshot_tree(self.root), before)
        self.assertTrue(client.post(url, json={'route':draft}, headers=headers).json()['ok'])
        saved = next(r for r in client.get(url).json()['route_store']['routes'] if r['id']=='sample')
        modes(saved['waypoints'])
        exported = client.get(url+'/sample/export').json()
        self.assertEqual(exported, {**document, 'route':draft})
        self.assertEqual(client.post(url+'/import', json=exported, headers=headers).json()['route'], draft)
        run = 'g11-island-0'
        path = self.root/'checkpoints/short_full_patrol'/run/'summary.json'
        report = json.loads(path.read_text(encoding='utf-8'))
        report['planned_routes'] = [route]
        path.write_text(json.dumps(report), encoding='utf-8')
        before = snapshot_tree(self.root)
        historical = client.post(url+'/from-report', json={'run_id':run,'route_id':'sample'}, headers=headers).json()['route']
        modes(historical['waypoints'])
        self.assertNotEqual(historical['id'], route['id'])
        self.assertEqual(snapshot_tree(self.root), before)
