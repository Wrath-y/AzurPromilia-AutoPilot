"""航线编辑 HTTP 门控与只读派生预览；不连接引擎输入，不访问用户目录。"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from skibo.server.app import create_app
from src.map.patrol_routes import parse_route_document, validate_route


def recorded():
    samples=[dict(t=i*.25,x=i*2.,y=0.,phase='air',segment=1,heading=0.) for i in range(9)]
    track=dict(version=1,duration=2.,samples=samples,turns=[],turn_source='raw_relative',reference_speed=900,
               intervals=[dict(id='w',key='W',start=.25,end=2.,segment=1,phase='air'),
                          dict(id='up',key='Space',start=.5,end=1.,segment=1,phase='air'),
                          dict(id='down',key='Ctrl',start=1.25,end=1.5,segment=1,phase='air')],issues=[])
    return validate_route(dict(id='r-12345678',name='测试录制',follow_mode='recorded_path',input_track=track,
        waypoints=[dict(id=f'w{i}',x=p['x'],y=p['y'],track_t=p['t']) for i,p in enumerate(samples)])).to_dict()


class RouteEditApiTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.runtime=NS(simulate=True,recording_active=False,snapshot=Mock(return_value={}))
        self.app=create_app(self.runtime,self.root,token='test',readonly=False)
        self.api=self.app.state.api; self.api.warmup_async=lambda:None
        self.world=NS(name='地图',source_path=Path('map.json'),boundary=[(-100,-100),(100,-100),(100,100),(-100,100)],
                      holes=[],teleports=[],bosses=[])
        self.viewer=NS(maps={'map':self.world})
        for method in ('save_routes','set_active','reset_routes','delete_route'):
            setattr(self.viewer,method,Mock(return_value={'active_route_id':None,'routes':[]}))
        self.api._viewer=self.viewer
        self.client=self.enterContext(TestClient(self.app,base_url='http://127.0.0.1'))
        self.headers={'X-Kibo-Token':'test'}
        self.url='/api/maps/map/routes'

    def writes(self):
        return [self.client.post(self.url,headers=self.headers,json={'route':{'id':'r','waypoints':[]}}),
                self.client.post(self.url+'/active',headers=self.headers,json={'route_id':'r'}),
                self.client.post(self.url+'/reset',headers=self.headers,json={}),
                self.client.delete(self.url+'/r',headers=self.headers)]

    def test_save_active_reset_delete_share_all_lifecycle_write_guards(self):
        for flag in ('enabled','running','paused','preparing'):
            self.runtime.snapshot.return_value={flag:True}
            self.assertTrue(all(response.status_code==400 for response in self.writes()),flag)
        self.runtime.snapshot.return_value={}; self.runtime.recording_active=True
        self.assertTrue(all(response.status_code==400 for response in self.writes()))
        for method in ('save_routes','set_active','reset_routes','delete_route'):
            getattr(self.viewer,method).assert_not_called()
        self.runtime.recording_active=False
        self.assertTrue(all(response.json()['ok'] for response in self.writes()))
        for method in ('save_routes','set_active','reset_routes','delete_route'):
            getattr(self.viewer,method).assert_called_once()

    def test_readonly_idle_noop_preserved_and_busy_refuses_mutations(self):
        self.api.readonly=True
        self.assertTrue(all(response.json()=={'ok':True,'readonly':True} for response in self.writes()))
        self.runtime.snapshot.return_value={'running':True}
        self.assertTrue(all(response.status_code==400 for response in self.writes()))
        for method in ('save_routes','set_active','reset_routes','delete_route'):
            getattr(self.viewer,method).assert_not_called()
        self.assertEqual(list(self.root.iterdir()),[])

    def test_derived_preview_is_authenticated_readonly_even_while_busy_and_exports_v2(self):
        route=recorded(); before=deepcopy(route)
        candidate=deepcopy(route)
        candidate['waypoints']=candidate['waypoints'][:2]+candidate['waypoints'][6:]
        a,b=candidate['waypoints'][1:3]
        candidate['recorded_edit']=dict(version=1,source_digest='',spans=[dict(id='span',start_id=a['id'],end_id=b['id'],
            start_t=a['track_t'],end_t=b['track_t'],net_vertical_seconds=999.)])
        body={'route':route,'candidate':candidate}; url=self.url+'/recorded-edit-preview'
        self.assertEqual(self.client.post(url,json=body).status_code,401)
        self.api.readonly=True; self.runtime.recording_active=True
        self.runtime.snapshot.return_value={'running':True,'preparing':True}
        response=self.client.post(url,headers=self.headers,json=body)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.headers['cache-control'],'no-store')
        result=response.json();self.assertTrue(result['ok'])
        self.assertEqual(result['execution']['mode'],'derived_feedback')
        self.assertAlmostEqual(result['route']['recorded_edit']['spans'][0]['net_vertical_seconds'],.25)
        self.assertEqual(result['route']['input_track'],route['input_track']);self.assertEqual(route,before)
        self.assertEqual(list(self.root.iterdir()),[])
        self.viewer.route_store_state=Mock(return_value={'routes':[result['route']], 'active_route_id':None})
        document=self.client.get(self.url+'/'+route['id']+'/export').json()
        self.assertEqual(document['schema_version'],2)
        self.assertEqual(parse_route_document(document,'map',self.world)['recorded_edit'],result['route']['recorded_edit'])
        malformed=deepcopy(body);malformed['candidate']['input_track']['samples'][0]['x']=5
        response=self.client.post(url,headers=self.headers,json=malformed)
        self.assertEqual(response.status_code,400)
        self.assertTrue(response.json()['issues']); self.assertIn('detail',response.json())
        self.assertEqual(self.client.post(url,headers=self.headers,json={**body,'extra':0}).status_code,422)

    def test_old_route_exports_v1_and_new_actions_require_v2(self):
        route=dict(id='old',waypoints=[dict(id='a',x=0,y=0),dict(id='b',x=5,y=5)])
        self.viewer.route_store_state=Mock(return_value={'routes':[route], 'active_route_id':None})
        self.assertEqual(self.api.export_route('map','old')['schema_version'],1)
        route['actions_version']=1
        document=self.api.export_route('map','old')
        self.assertEqual(document['schema_version'],2)
        document['schema_version']=1
        with self.assertRaises(ValueError):parse_route_document(document,'map',self.world)
