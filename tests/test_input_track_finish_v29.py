"""录制末段一次S刹车；设备与窗口许可均为Mock，原数据只读。"""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace as NS
import unittest

from src.map.input_timeline import compile_timeline,ReplayDenied
from src.tasks import input_track_replay as rt
from src.tasks.input_track_finish import finish_plan
from src.tasks.input_track_policy import RECORDED_V32
from tests.test_input_timeline_replay import IO,action,track

ROOT=Path(__file__).resolve().parents[1]


def sample_plan(tail_s=True,*,ground=False,long_s=False):
    actions=[action('W',.04,.25),action('Ctrl',.27,.42)]
    if tail_s:actions.append(action('S',.78,1.18 if long_s else .90))
    raw=track(*actions,times=(0.,.25,.5,.75,1.2),xs=(0.,0.,0.,0.,0.),turns=[(.36,2,-1)])
    if ground:
        raw['samples']=[dict(p,phase='ground') for p in raw['samples']]
        raw['intervals']=[dict(a,phase='ground') for a in raw['intervals'] if a['key']!='Ctrl']
        raw['ground_reference_speed']=907
    return compile_timeline(raw,[],air_speed=907,ground_speed=907),raw


class FinishPlanTests(unittest.TestCase):
    def test_short_recorded_terminal_s_is_consumed_once_without_changing_original_track_or_edges(self):
        p,raw=sample_plan();before=json.dumps(raw,sort_keys=True);edges=p.edges
        f=finish_plan(p,RECORDED_V32)
        self.assertTrue(f.enabled);self.assertEqual(f.source_brake,p.edges[-2:])
        self.assertEqual(f.prefix,p.edges[:-2]);self.assertAlmostEqual(f.brake_seconds,.12)
        self.assertEqual(p.edges,edges);self.assertEqual(json.dumps(raw,sort_keys=True),before)
        self.assertEqual(f.begin_at,.42)

    def test_no_terminal_s_uses_normal_short_brake_and_ground_or_long_reverse_preserve_raw(self):
        p,_=sample_plan(False);f=finish_plan(p,RECORDED_V32)
        self.assertTrue(f.enabled);self.assertEqual(f.brake_seconds,.12);self.assertEqual(f.prefix,p.edges)
        self.assertFalse(finish_plan(sample_plan(ground=True)[0],RECORDED_V32).enabled)
        self.assertFalse(finish_plan(sample_plan(long_s=True)[0],RECORDED_V32).enabled)
        self.assertFalse(finish_plan(p,replace(RECORDED_V32,terminal_brake_seconds=0.)).enabled)

    def test_reverse_interleaved_with_turn_or_followed_by_a_turn_does_not_get_second_brake(self):
        p,_=sample_plan()
        from src.map.input_timeline import Edge
        for tail in ((Edge(.7,'down','S',until=1.1),Edge(.9,'turn',(1,0)),Edge(1.1,'up','S')),
                     (Edge(.7,'down','S',until=.82),Edge(.82,'up','S'),Edge(.9,'turn',(1,0)))):
            variant=replace(p,edges=p.edges[:-2]+tail)
            self.assertFalse(finish_plan(variant,RECORDED_V32).enabled)

    def test_latest_real_route_finishes_after_last_ctrl_up_not_earlier_w_up_or_late_s(self):
        data=ROOT/'out/recorded-tolerant-28-local-20261121/ready/data'
        path=data/'special_kibo_outputs/patrol_routes.json';blob=path.read_bytes()
        route=json.loads(blob)['maps']['sprout_valley']['routes']['rec-05843aad51af-all']
        p=compile_timeline(route['input_track'],route['waypoints'],air_speed=907)
        f=finish_plan(p,RECORDED_V32)
        self.assertEqual(len(f.prefix),2665)
        self.assertAlmostEqual(f.begin_at,66.51046979997773)
        self.assertAlmostEqual(f.brake_seconds,.122960699970834)
        self.assertAlmostEqual(f.source_brake[0].at,69.03296500002034)
        self.assertEqual(path.read_bytes(),blob)


class FinishLoopTests(unittest.TestCase):
    def run_loop(self,mode='normal',tail_s=True):
        p,_=sample_plan(tail_s);baseio=IO();events=[];state={'cancel':False}
        start=time.perf_counter();seq=[0]
        class Device:
            def down(self,key,permit):
                ok=baseio.down(key,permit)
                if ok:events.append(('down',key,time.perf_counter()-start))
                return ok
            def up(self,key):
                ok=baseio.up(key);events.append(('up',key,time.perf_counter()-start));return ok
            def turn(self,x,y,permit):return baseio.turn(x,y,permit)
        def observe(**_):
            time.sleep(.012);now=time.perf_counter();elapsed=now-start;seq[0]+=1
            if mode=='cancel' and elapsed>.39:state['cancel']=True
            if mode=='missing' and elapsed>.39:return None
            x=30. if mode=='far' and elapsed>.39 else 0.
            return rt.Observation(now,(x,0.),.1,'air',0.,now,source='input_track_sift',
                frame_seq=seq[0],frame_id=seq[0],token=('finish',))
        owner=rt.Owner(Device(),lambda:not state['cancel'],start+4.,policy=RECORDED_V32)
        first=rt.Observation(start,(0.,0.),.1,'air',0.,start,source='input_track_sift',frame_seq=0,frame_id=0,token=('finish',))
        report={}
        if mode in ('cancel','missing','far'):
            with self.assertRaises(ReplayDenied):
                rt.play(p,owner,NS(observe=observe,publish=lambda *_:None),first,units=1.,report=report)
        else:
            result=rt.play(p,owner,NS(observe=observe,publish=lambda *_:None),first,units=1.,report=report)
            self.assertEqual(result['status'],'complete')
        self.assertFalse(baseio.held)
        return p,events,report,baseio.events

    def test_original_non_brake_prefix_stays_ordered_and_tail_s_runs_early_exactly_once(self):
        p,events,r,all_events=self.run_loop()
        self.assertEqual([e[:2] for e in events if e[1]=='S'],[('down','S'),('up','S')])
        sent=next(e[2] for e in events if e[:2]==('down','S'))
        self.assertGreater(sent,.42);self.assertLess(sent,.78)
        self.assertEqual(all_events,[(e.kind,e.value) for e in p.edges[:-2]]+[('down','S'),('up','S')])
        self.assertEqual(r['terminal_brake']['consumed_source_events'],2)
        self.assertEqual(r['dispatched'],len(p.edges))
        self.assertEqual(r['terminal_brake']['status'],'sent')
        self.assertGreaterEqual(r['endpoint_check']['frames'],3)

    def test_no_recorded_tail_s_gets_one_default_short_brake(self):
        p,events,r,all_events=self.run_loop(tail_s=False)
        self.assertEqual(sum(k=='down' and v=='S' for k,v,_ in events),1)
        self.assertEqual(r['terminal_brake']['consumed_source_events'],0)
        self.assertEqual(r['dispatched'],len(p.edges))

    def test_current_fresh_endpoint_check_is_rechecked_after_ready_before_device_commit(self):
        p,_=sample_plan();io=IO();state={'blocked':False};report={}
        start=time.perf_counter();seq=[0]
        def observe(**_):
            time.sleep(.012);now=time.perf_counter();seq[0]+=1
            x=11. if state['blocked'] else 0.
            return rt.Observation(now,(x,0.),.1,'air',0.,now,source='input_track_sift',
                frame_seq=seq[0],frame_id=seq[0],token=('latest',))
        class Device:
            def down(self,key,permit):
                if key=='S':
                    state['blocked']=True
                    time.sleep(.03)  # 新不合格端点帧先于最终commit送达。
                return io.down(key,permit)
            def up(self,key):return io.up(key)
            def turn(self,x,y,permit):return io.turn(x,y,permit)
        owner=rt.Owner(Device(),lambda:True,start+4.,policy=RECORDED_V32)
        first=rt.Observation(start,(0.,0.),.1,'air',0.,start,source='input_track_sift',frame_seq=0,frame_id=0,token=('latest',))
        with self.assertRaises(ReplayDenied):
            rt.play(p,owner,NS(observe=observe,publish=lambda *_:None),first,units=1.,report=report)
        self.assertFalse(any(e==('down','S') for e in io.events))
        self.assertFalse(io.held)

    def test_cancel_missing_or_far_endpoint_never_start_a_new_brake(self):
        for mode in ('cancel','missing','far'):
            with self.subTest(mode=mode):
                _,events,r,_=self.run_loop(mode)
                self.assertFalse(any(k=='down' and v=='S' for k,v,_ in events))


if __name__=='__main__':unittest.main()
