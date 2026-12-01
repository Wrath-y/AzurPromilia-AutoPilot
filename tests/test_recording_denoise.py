"""离线形状验收。可设置 SKIBO_TEST104_JSON 指向只读的 v19 航线库，绝不写回。"""
import json
import math
import os
import unittest
from bisect import bisect_left
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from skibo.recording_denoise import denoise_shape
from skibo.recording_shape_preview import saved_shape_preview
from src.map.patrol_routes import validate_route


def fixture():
    samples=[dict(t=i/5,x=float(i*4),y=9. if i in (9,15,26,32) else 0.,phase='air',segment=1,heading=0.) for i in range(42)]
    track=dict(version=1,samples=samples,intervals=[dict(id='w',key='W',start=0.,end=8.2,segment=1,phase='air')],
               turns=[],turn_source='raw_relative',issues=[],duration=8.2,reference_speed=900)
    return dict(id='rec-000000000000-all', name='形状验收', follow_mode='recorded_path', input_track=track,
                waypoints=[dict(id=f'w{i+1}',track_t=p['t'],x=p['x'],y=p['y']) for i,p in enumerate(samples)])


def xy(p):
    return p['x'],p['y']


def at(line,t):
    k=bisect_left([p['track_t'] for p in line],t)
    a,b=line[max(0,k-1)],line[min(len(line)-1,k)]
    f=(t-a['track_t'])/(b['track_t']-a['track_t']) if a!=b else 0
    return tuple(a[d]+f*(b[d]-a[d]) for d in ('x','y'))


class DenoiseTests(unittest.TestCase):
    def test_same_count_position_change_is_local_and_does_not_edit_inputs(self):
        r=fixture(); old=deepcopy(r); p=saved_shape_preview(r,3,23,21,3)
        self.assertEqual(r,old); self.assertEqual(p['removed'],0);self.assertGreaterEqual(p['moved'],2)
        self.assertEqual(p['points'][:4],r['waypoints'][:4]);self.assertEqual(p['points'][23:],r['waypoints'][23:])
        self.assertEqual(p['points'][9]['y'],0.)
        self.assertEqual(validate_route({**r,'waypoints':p['points']}).input_track,r['input_track'])
        self.assertEqual(saved_shape_preview({**r,'waypoints':p['points']},3,23,21,3)['moved'],0)

    def test_evidence_vetoes_side_input_turns_missing_heading_phase_gap_and_strong_noise(self):
        for mode in ('side','mouse','no_source','heading','segment','gap','phase','noise','real_uturn','pin'):
            with self.subTest(mode=mode):
                tr=fixture()['input_track']; s=tr['samples']; j=15; pins=[]
                if mode=='side': tr['intervals'].append(dict(id='s',key='A',start=1.,end=4.,phase='air',segment=1))
                if mode=='mouse': tr['turns']=[dict(t=2.9,segment=1,dx=60,dy=0),dict(t=3.0,segment=1,dx=-60,dy=0)]
                if mode=='no_source': tr['turn_source']='unavailable'
                if mode=='heading':
                    for p in s: del p['heading']
                if mode=='segment': s[j]['segment']=2
                if mode=='gap': s[j]['t']+=1.3
                if mode=='phase': s[j]['phase']='ground'
                if mode=='noise': s[j]['y']=45.
                if mode=='real_uturn':
                    for k,p in enumerate(s[j:]): p.update(x=s[j-1]['x']-k*4,heading=180.)
                if mode=='pin': pins=[s[j]['t']]
                old=deepcopy(tr);out=denoise_shape(s,tr,protected_times=pins)
                self.assertEqual(out[j],s[j]);self.assertEqual(old,tr)

    def test_saved_authored_locks_unknown_xy_gaps_and_hover(self):
        for field,value in [('name','我的点'),('must_reach',True),('x',61.234),('recording_gap_before',True),('ground_arrival',True)]:
            with self.subTest(field=field):
                r=fixture();p=r['waypoints'][15];p[field]=value
                out=saved_shape_preview(r,0,41,2,8)['points'];self.assertIn(p,out)
        r=fixture();r['input_track']['intervals']=[dict(id='up',key='Space',start=2.97,end=3.24,phase='air',segment=1)]
        out=saved_shape_preview(r,0,41,2,8)['points'];self.assertTrue(all(r['waypoints'][i] in out for i in (14,15,16,17)))
        for change in ('legacy','normal'):
            r=fixture();del r['input_track']
            for p in r['waypoints']: del p['track_t']
            if change=='normal': r['id']='normal';del r['follow_mode']
            with self.assertRaises(ValueError): saved_shape_preview(r,0,41,2,8)

    def test_readonly_http_preview_never_writes_or_creates_recording(self):
        from fastapi.testclient import TestClient
        from tools.frontend_ui_fixture import create_ui_app, seed_ui_fixture
        with TemporaryDirectory() as tmp:
            root=Path(tmp);seed_ui_fixture(root);app,runtime=create_ui_app(root,token='shape',readonly=True,static_dir=root/'none')
            self.addCleanup(runtime.shutdown); store=root/'special_kibo_outputs/patrol_routes.json';original=store.read_bytes()
            with TestClient(app,base_url='http://127.0.0.1') as client:
                body=dict(route=fixture(),low=3,high=23,wanted=21,tolerance=3)
                url='/api/recording/saved-shape';headers={'X-Kibo-Token':'shape'}
                self.assertEqual(client.post(url,json=body).status_code,401)
                res=client.post(url,json=body,headers=headers);self.assertEqual(res.status_code,200,res.text[:200]);self.assertGreater(res.json()['moved'],0)
                self.assertNotEqual(client.post(url,json={**body,'high':999},headers=headers).status_code,200)
                self.assertIsNone(app.state.api._recording.session);self.assertEqual(store.read_bytes(),original)

    @unittest.skipUnless(os.getenv('SKIBO_TEST104_JSON'),'指定只读 v19 航线库后运行实录指标')
    def test_test104_metrics(self):
        path=Path(os.environ['SKIBO_TEST104_JSON']); blob=path.read_bytes();r=json.loads(blob)['maps']['sprout_valley']['routes']['rec-05843aad51af-all'];old=deepcopy(r)
        tr=r['input_track'];s=tr['samples'];self.assertEqual(tuple(map(len,(s,tr['intervals'],tr['turns']))),(414,13,2641))
        preview=saved_shape_preview(r,0,len(r['waypoints'])-1,4,3);pts=preview['points'];cut=preview['source_start']
        self.assertEqual(pts[0],r['waypoints'][0]);self.assertEqual(cut,s[3]['t']);self.assertEqual(xy(pts[1]),xy(s[3])); self.assertEqual(pts[1]['track_t'],cut)
        self.assertEqual(validate_route({**r,'waypoints':pts}).input_track,tr)
        metrics=[]
        for route_points in (r['waypoints'],pts):
            line=[p for p in route_points if 'track_t' in p];deviations=sorted(math.dist(at(line,q['t']),xy(q)) for q in s if q['t']>=cut)
            vals=[deviations[math.ceil(.95*len(deviations))-1]]
            for a,b in ((15,20),(25,27),(42,44),(49,58)):
                points=[at(line,a),*[xy(q) for q in line if a<q['track_t']<b],at(line,b)]
                length=sum(map(math.dist,points,points[1:]));vals.extend([length,length-math.dist(points[0],points[-1])])
            metrics.append(vals)
        before,after=metrics
        for i in (2,4,6):self.assertLess(after[i],before[i]*.5)
        self.assertLess(abs(after[7]-before[7]),3.);self.assertLess(abs(after[8]-before[8]),2.);self.assertLess(after[0],13.)
        self.assertEqual(r,old);self.assertEqual(path.read_bytes(),blob)
        print('test104: points',len(r['waypoints']),len(pts),'moved',preview['moved'],'P95, [length,excess] per window:',[[round(v,2) for v in m] for m in metrics])
