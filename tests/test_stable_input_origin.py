"""v20 静止原点/时钟/首键交接。全为内存证据；不访问用户库、窗口或原生输入。"""
import math
import time
import unittest
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from skibo.recording_trace import Trace
from src.map.input_origin import ORIGIN_ISSUE, POLICY, departure_digest, resolve_origin, track_origin
from src.map.input_timeline import ReplayDenied, compile_timeline
from src.map.input_track import input_track_replay_issues
from src.map.patrol_routes import validate_route
from src.tasks import input_track_replay as rt

WORLD = NS(boundary=[(-2000,-2000),(2000,-2000),(2000,2000),(-2000,2000)], holes=[], teleports=[], bosses=[])
REF = dict(map_id='sprout_valley',kind='teleport',x=1407.2,y=239.1)
XY = (1416.286890677528,201.80711792086868)


def example():
    # 收敛首帧与落点取历史量级；时间缩短便于 Mock 时钟，不冒充原场飞行结果。
    times = (0.,.04,.08,.12,.16,.20,.30,.45,.65,.80)
    raw = dict(version=1,origin_policy=POLICY,turn_source='raw_relative',issues=[], reference_speed=907,
               duration=times[-1],samples=[],intervals=[],turns=[dict(t=.30,dx=2,dy=1,segment=1)])
    for i,t in enumerate(times):
        p=dict(t=t,x=XY[0] if i else XY[0]+27,y=XY[1] if i else XY[1]+41,phase='air',segment=1)
        if i: p['heading']=73.455
        raw['samples'].append(p)
    raw['intervals']=[dict(id='s',key='Space',phase='air',segment=1,start=.18,end=.72),
                      dict(id='w',key='W',phase='air',segment=1,start=.65,end=.76)]
    w=[dict(id='tp',x=REF['x'],y=REF['y'],departure_ref=REF.copy())]
    w += [dict(id=f'w{i+1}', x=p['x'],y=p['y'],track_t=p['t']) for i,p in enumerate(raw['samples'])]
    return dict(id='test-origin',follow_mode='recorded_path',waypoints=w,input_track=raw)


def compile_(r):
    return compile_timeline(r['input_track'],r['waypoints'],air_speed=907)


class StableOriginTests(unittest.TestCase):
    def test_cut_all_clocks_not_only_heading_or_duration(self):
        r=example(); original=deepcopy(r); raw=r['input_track']; p=compile_(r)
        self.assertEqual(p.source_start,.04); self.assertEqual(p.expected(0.),(XY,'air'))
        self.assertEqual(p.times,tuple(q['t']-.04 for q in raw['samples'][1:]))
        self.assertEqual(p.duration,.80-.04)
        self.assertEqual([(e.at,e.kind,e.value) for e in p.edges],[(t-.04,k,v) for t,k,v in
                         ((.18,'down','Space'),(.30,'turn',(2,1)),(.65,'down','W'),(.72,'up','Space'),(.76,'up','W'))])
        for i,pid,xy in p.shape:
            w=next(w for w in r['waypoints'] if w['id']==pid)
            self.assertEqual(p.times[i],w['track_t']-p.source_start)
            self.assertEqual(p.samples[i]['t'],w['track_t'])
        self.assertEqual(original,r)
        r['waypoints'][1]['must_reach']=True
        with self.assertRaisesRegex(ReplayDenied,'必达'):compile_(r)

    def test_no_snapshot_borrow_same_time_or_after_input_and_noise_resets(self):
        r=example(); raw=r['input_track']; samples=raw['samples']
        for t in (.04,.08,.12):
            for legacy in (False,True):
                self.assertIsNone(resolve_origin(samples,t,legacy_snapshot=legacy))
        for t in (.08,.12):
            raw['turns'][0]['t']=t
            self.assertIn(ORIGIN_ISSUE,input_track_replay_issues(raw))
            with self.assertRaisesRegex(ReplayDenied,'原点朝向'):compile_(r)
        samples[0]=dict(samples[1],t=0.); self.assertEqual(resolve_origin(samples,0.,legacy_snapshot=True).source_start,0.)
        self.assertIsNone(resolve_origin(samples,0.)); samples[1]['heading']=123.
        self.assertIsNone(resolve_origin(samples,.08,legacy_snapshot=True))
        for key,value in [('x',XY[0]+10),('phase','ground'),('heading',200)]:
            trial=deepcopy(example()['input_track']);trial['samples'][4][key]=value
            self.assertIsNone(track_origin(trial))
        for p,h in zip(samples,[359.,1.,0.]): p['heading']=h
        self.assertIsNotNone(resolve_origin(samples,.081))

    def test_live_stage_draft_and_shared_shape_do_not_relabel_raw(self):
        def record(early=None):
            tr=Trace('m','长按空格',1.,reference_speed=907); stages=[]
            for i in range(11):
                t=1.+i*.1; tr.frame(t,(22 if not i else max(0,i-6),0.),None if not i else 10.,'airborne')
                tr.keys(t,{'W'} if i==2 and early=='key' or 6<=i<=8 else set()); tr.turns([(t,4,1)] if early=='turn' and i==2 else [])
                stages.append(tr.stage)
            tr.finish(2.1);return tr,stages
        tr,stages=record();self.assertIn('等待稳定',stages[2]);self.assertIn('原点已就绪',stages[3])
        with patch('skibo.recording_denoise.denoise_shape',wraps=__import__('skibo.recording_denoise',fromlist=['denoise_shape']).denoise_shape) as denoise:
            route=tr.full_draft(WORLD)['route'];denoise.assert_called_once()
        raw=route['input_track']; o=track_origin(raw); self.assertEqual(raw['issues'],[])
        self.assertEqual(raw['samples'][0]['x'],22); self.assertEqual(raw['origin_policy'],POLICY)
        self.assertEqual(route['waypoints'][0]['track_t'],o.source_start);self.assertEqual(o.x,0.)
        self.assertEqual(compile_(route).expected(0.),((0.,0.),'air'))
        for kind in ('key','turn'):
            tr,stages=record(kind);self.assertIn('输入早于',stages[-1]);r=tr.full_draft(WORLD)['route']
            self.assertIn(ORIGIN_ISSUE,r['input_track']['issues']);self.assertIn(ORIGIN_ISSUE,tr.issues)
            with self.assertRaises(ReplayDenied):compile_(r)

    def test_declaration_does_not_transfer_to_other_track_tp_or_route(self):
        r=validate_route(example()).to_dict(); raw=deepcopy(r['input_track']); d=departure_digest(r)
        r.update(departure_input='ground_space_confirmed',departure_input_digest=d)
        self.assertEqual(validate_route(r).to_dict(),r);self.assertEqual(r['input_track'],raw)
        for field in ('id','turn','tp','digest','duration','hand'):
            trial=deepcopy(r)
            if field=='id':trial['id']='other'
            if field=='turn':trial['input_track']['turns'][0]['dx']+=1
            if field=='tp':trial['waypoints'][0]['departure_ref']['map_id']='other'
            if field=='digest':trial.pop('departure_input_digest')
            if field=='duration':trial['input_track']['intervals'][0]['end']-=.01
            if field=='hand':trial['input_track']['intervals'][1]['start']=.20
            with self.subTest(field=field),self.assertRaises(ValueError):validate_route(trial)
        r=example();r['input_track']['turns'][0]['t']=.17
        with self.assertRaises(ValueError):departure_digest(r)

    def test_prepare_revalidates_declaration_and_refuses_recovery(self):
        r=validate_route(example()).to_dict(); d=departure_digest(r)
        task=NS(_patrol_active_route_id=r['id'],config={'飞行速度(单位)':907},_patrol_deadline=time.perf_counter()+30.)
        def prepare(digest,report):
            return rt.prepare(task,r['input_track'],r['waypoints'],WORLD,report,
                departure_input='ground_space_confirmed',departure_input_digest=digest)
        report={}; self.assertTrue(prepare(d,report).ground_space_confirmed)
        self.assertEqual(report['source_start'],.04)
        with self.assertRaisesRegex(ReplayDenied,'确认已失效'):prepare('0'*64,{})
        task._patrol_recovery_launch=object()
        with self.assertRaisesRegex(ReplayDenied,'恢复'):prepare(d,{})

    def test_tp_coarse_only_permits_no_input_refinement_at_historical_error(self):
        r=example();p=compile_(r); target=dict(x=REF['x'],y=REF['y'],catalog_kind='teleport',catalog_map_id=REF['map_id'])
        tp=dict(target=target,arrival_visual_verified=True,landing_frame_id='now')
        task=Mock(_patrol_units=3.2768,_wasd_context='ctx',_patrol_map_id=REF['map_id'],_first_report={'teleport':tp},
                  _patrol_arrival_heading=None,_patrol_deadline=time.perf_counter()+10.)
        task._flight.release_all.return_value=True
        origin=NS(verified=True,context='ctx',source='bigmap_player_marker',frame_id='now',position=Mock())
        origin.position.as_tuple.return_value=(1423.482254,208.710986)
        sigma=13.998; self.assertGreater(math.dist(XY,origin.position.as_tuple())+sigma,6*task._patrol_units)
        def fix(**kw):
            time.sleep(.045)
            return rt.Observation(time.perf_counter(),XY,1.,'air',73.455)
        obs=Mock();obs.observe.side_effect=fix;io=Mock();io.idle.return_value=True
        with patch.object(rt,'ForegroundIO',return_value=io),patch.object(rt,'TaskObserver',return_value=obs),patch.object(rt,'play') as play:
            rt.run(task,p,origin,sigma,None,{});self.assertEqual(obs.observe.call_count,3);play.assert_called_once()
            for field in ('map','distant','error','cache','frame','focus','duplicate','precision'):
                pos=origin.position.as_tuple.return_value; obs.observe.reset_mock(); play.reset_mock();stamp=time.perf_counter()
                if field=='map':target['catalog_map_id']='other'
                if field=='distant':origin.position.as_tuple.return_value=(XY[0]+30,XY[1])
                if field=='cache':origin.source='tp_observation_cache'
                if field=='frame':origin.frame_id='stale'
                if field=='focus':io.idle.return_value=False
                if field=='duplicate':obs.observe.side_effect=lambda **_:rt.Observation(stamp,XY,1.,'air',73.455)
                if field=='precision':
                    task._patrol_deadline=time.perf_counter()+p.duration+rt.FRESH+.03
                    obs.observe.side_effect=lambda **_:rt.Observation(time.perf_counter(),XY,6*task._patrol_units+.1,'air',73.455)
                with self.subTest(field=field),self.assertRaises(ReplayDenied):rt.run(task,p,origin,20 if field=='error' else sigma,None,{})
                play.assert_not_called();io.down.assert_not_called();task._patrol_takeoff.assert_not_called()
                target['catalog_map_id']=REF['map_id'];origin.position.as_tuple.return_value=pos;origin.source='bigmap_player_marker'
                origin.frame_id='now';io.idle.return_value=True;obs.observe.side_effect=fix

    def test_confirmed_first_space_only_once_with_bounded_ground_turns_no_w_before_air(self):
        p=replace(compile_(example()),ground_space_confirmed=True)
        for expected_air in (True,False):
            io=Mock();events=[]
            def down(key,permission):
                self.assertTrue(permission());events.append(('down',key));return True
            io.down.side_effect=down;io.up.side_effect=lambda key:events.append(('up',key)) or True
            io.turn.side_effect=lambda dx,dy,permission:permission() and not events.append(('turn',(dx,dy)))
            start=time.perf_counter(); report={}
            def observe(**kw):
                time.sleep(.009)
                return rt.Observation(time.perf_counter(),XY,.1,'air' if expected_air and time.perf_counter()-start>.40 else 'ground',73.455)
            observer=NS(observe=observe,publish=Mock());owner=rt.Owner(io,lambda:True,start+4)
            first=rt.Observation(start,XY,.1,'ground',73.455)
            if expected_air:
                rt.play(p,owner,observer,first,units=1.,report=report)
                self.assertEqual(events,[('down','Space'),('turn',(2,1)),('down','W'),('up','Space'),('up','W')]);self.assertLess(report['confirmed_air_at'],.61)
            else:
                with self.assertRaises(ReplayDenied):rt.play(p,owner,observer,first,units=1.,report=report)
                self.assertEqual(events,[('down','Space'),('turn',(2,1)),('up','Space')])
            self.assertEqual(owner.held,{})
        io.reset_mock(); owner=rt.Owner(io,lambda:True,time.perf_counter()+4.)
        with self.assertRaisesRegex(ReplayDenied,'未确认'):rt.play(replace(p,ground_space_confirmed=False),owner,observer,
            rt.Observation(time.perf_counter(),XY,.1,'ground',73.455),units=1.,report={})
        io.down.assert_not_called()


if __name__=='__main__':
    unittest.main()
