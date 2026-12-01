"""多轮实录位置前缀与实际键鼠输入；不生成不存在的未来实机证据。"""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

from src.map.input_timeline import ReplayDenied,compile_timeline
from src.tasks import input_track_replay as rt
from src.tasks.input_track_monitor import PoseMonitor
from src.tasks.input_track_policy import RECORDED_V32,STRICT
from tests.test_input_track_jitter_v28 import Clock

ROOT=Path(__file__).resolve().parents[1]
RID='rec-05843aad51af-all'
RUNS=(('flight-observe-24-local-20261120','a06e811bdc6e4222af49609cab6b1a41'),
      ('recorded-reference-25-local-20261120','6e5102c01d344f9781b4852ed841011a'),
      ('recorded-geometry-26-local-20261121','99320116a8c04d6bb104efd1560df3bd'),
      ('recorded-steady-27-local-20261121','231e4838e9104a7295ce6b44332e800a'))


class MemoryIO:
    def __init__(self):self.events=[];self.held=set()
    def down(self,key,permission):
        if not permission():return False
        self.held.add(key);self.events.append(('down',key));return True
    def up(self,key):
        self.held.remove(key);self.events.append(('up',key));return True
    def turn(self,dx,dy,permission):
        if not permission():return False
        self.events.append(('turn',(dx,dy)));return True


class HistoricalToleranceTests(unittest.TestCase):
    def test_all_four_real_prefixes_and_both_real_pose_rejections_use_default_monitor(self):
        for edition,rid in RUNS:
            data=ROOT/'out'/edition/'ready/data'
            sp=data/'checkpoints/short_full_patrol'/rid/'summary.json'
            before=sp.read_bytes();s=json.loads(before);replay=s['input_track_runs'][0]
            route=json.loads((data/'special_kibo_outputs/patrol_routes.json').read_bytes())['maps']['sprout_valley']['routes'][RID]
            plan=compile_timeline(route['input_track'],route['waypoints'],air_speed=907)
            report={};monitor=PoseMonitor(plan,3.2768,RECORDED_V32,report)
            count=0
            for row in s['trajectory']:
                if row['kind']!='input_track_fix':continue
                stamp=row['capture_timestamp'];elapsed=max(0.,stamp-replay['replay_start'])
                fix=rt.Observation(stamp,(row['x'],row['y']),row['uncertainty_world'],row.get('phase','air'),
                    world_stamp=stamp,source='input_track_sift',frame_seq=row.get('frame_seq'),token=(rid,))
                monitor.update(fix,elapsed,stamp+.01);count+=1
            failure=replay.get('pose_gate',{}).get('first_rejection')
            if failure:
                native=failure['measured']
                fix=rt.Observation(native['stamp'],tuple(native['xy']),native['sigma'],native['phase'],
                    world_stamp=native['world_stamp'],source=native['source'],frame_seq=native['frame_seq'],
                    frame_id=native['frame_id'],token=(rid,))
                outcome=monitor.update(fix,failure['elapsed'],failure['evaluated_at'])
                self.assertTrue(outcome.strict_eligible)
            self.assertGreater(count,0)
            self.assertEqual(sp.read_bytes(),before)
            # 原生坐标前缀只测位置政策；没有逐帧图像或真实失败后续，不能称完整现场恢复。

    def test_latest_exact_62ms_jitter_keeps_all_2667_original_events_while_strict_stops(self):
        data=ROOT/'out/recorded-steady-27-local-20261121/ready/data'
        sp=data/'checkpoints/short_full_patrol/231e4838e9104a7295ce6b44332e800a/summary.json'
        before=sp.read_bytes();summary=json.loads(before);real=summary['input_track_runs'][0]['dispatch_diagnostics']['first_failure']
        route=json.loads((data/'special_kibo_outputs/patrol_routes.json').read_bytes())['maps']['sprout_valley']['routes'][RID]
        plan=compile_timeline(route['input_track'],route['waypoints'],air_speed=907)
        self.assertEqual((real['seq'],real['kind'],real['value']),(719,'turn',[1,0]))
        for policy,complete in ((STRICT,False),(RECORDED_V32,True)):
            clock=Clock();io=MemoryIO();owner=rt.Owner(io,lambda:True,100.,clock=clock,policy=policy)
            owner.valid_until=99.;diagnostic=rt.dispatch_diagnostics();injected=[False]
            due=real['due_at']
            def wait(delay):
                clock.wait(delay)
                if not injected[0] and clock()+1e-9>=due:
                    clock.now=max(clock(),due)+real['late_ms']/1000
                    injected[0]=True
            if complete:
                rt.dispatch_edges(plan,owner,0.,lambda _:True,wait,diagnostic,clock)
                self.assertEqual(diagnostic['processed'],2667)
                self.assertEqual(io.events,[(e.kind,e.value) for e in plan.edges])
                self.assertGreater(diagnostic['late_warnings'],0)
            else:
                with self.assertRaisesRegex(ReplayDenied,'不追发'):
                    rt.dispatch_edges(plan,owner,0.,lambda _:True,wait,diagnostic,clock)
                self.assertEqual(diagnostic['processed'],718)
            owner.close();self.assertFalse(io.held)
        self.assertEqual(sp.read_bytes(),before)
        # 同一真实迟到量置于完整原轨Mock时钟，后续输入没有实机成功声明。


if __name__=='__main__':unittest.main()
