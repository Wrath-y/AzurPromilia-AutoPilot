"""录制默认容错：短波动、持续异常、源身份与绝对截止；所有输入均为内存替身。"""
from dataclasses import replace
import math
import time
from types import SimpleNamespace as NS
import unittest

from src.map.input_timeline import ReplayDenied, compile_timeline
from src.tasks import input_track_replay as rt
from src.tasks.input_track_monitor import PhaseMonitor, PoseMonitor, control_expiry
from src.tasks.input_track_policy import RECORDED_V32
from tests.test_input_timeline_replay import IO, action, track


def plan():
    return compile_timeline(track(action('W',0,2),times=(0.,1.,2.),xs=(0.,0.,0.)),[],air_speed=907)


def fix(stamp,x=0.,phase='air',seq=None):
    seq=round(stamp*1000)+1 if seq is None else seq
    return rt.Observation(stamp,(x,0.),3.,phase,0.,stamp,source='input_track_sift',
        frame_seq=seq,frame_id=seq,token=('memory',))


class MonitorTests(unittest.TestCase):
    def test_uncalibrated_sigma_is_diagnostic_and_center_inside_eight_does_not_stop(self):
        m=PoseMonitor(plan(),1.,RECORDED_V32,{})
        row=m.update(fix(1.,7.9),1.,1.01)
        self.assertTrue(row.strict_eligible)
        self.assertIsNone(m.pending)

    def test_isolated_pose_warning_recovers_with_independent_frames_and_fixed_deadline(self):
        report={};m=PoseMonitor(plan(),1.,RECORDED_V32,report)
        self.assertFalse(m.update(fix(1.,9.),1.,1.01).strict_eligible)
        deadline=m.pending
        self.assertFalse(m.update(fix(1.04,0.),1.04,1.05).strict_eligible)
        self.assertEqual(m.pending,deadline)
        self.assertTrue(m.update(fix(1.14,0.),1.14,1.15).strict_eligible)
        self.assertIsNone(m.pending);self.assertEqual(report['pose_monitor']['recovered'],1)

    def test_stable_seven_meter_recovery_does_not_require_tight_six_meter_target(self):
        m=PoseMonitor(plan(),1.,RECORDED_V32,{})
        m.update(fix(1.,9.),1.,1.01)
        for t in (1.04,1.17):self.assertFalse(m.update(fix(t,7.),t,t+.01).strict_eligible)
        self.assertTrue(m.update(fix(1.3,7.),1.3,1.31).strict_eligible)

    def test_sustained_drift_hard_distance_repeat_frame_and_timeout_are_distinct(self):
        m=PoseMonitor(plan(),1.,RECORDED_V32,{})
        for t in (1.,1.13):m.update(fix(t,9.),t,t+.01)
        with self.assertRaisesRegex(ReplayDenied,'连续多帧'):m.update(fix(1.26,9.),1.26,1.27)
        with self.assertRaisesRegex(ReplayDenied,'明显远离'):PoseMonitor(plan(),1.,RECORDED_V32,{}).update(fix(1.,20.1),1.,1.01)
        m=PoseMonitor(plan(),1.,RECORDED_V32,{})
        first=fix(1.,9.);m.update(first,1.,1.01)
        with self.assertRaisesRegex(ReplayDenied,'同一原生'):m.update(replace(fix(1.13,9.),frame_id=first.frame_id),1.13,1.14)
        m=PoseMonitor(plan(),1.,RECORDED_V32,{})
        m.update(fix(1.,9.),1.,1.01)
        with self.assertRaisesRegex(ReplayDenied,'确认期限'):m.update(fix(1.81,7.),1.81,1.82)

    def test_phase_alternation_does_not_count_isolated_conflicts_as_sustained_evidence(self):
        m=PhaseMonitor(RECORDED_V32,{})
        for stamp,label in ((1.,'ground'),(1.04,'air'),(1.12,'ground'),(1.16,'air'),(1.26,'ground')):
            m.update(fix(stamp,phase=label),'air',stamp+.01)
        self.assertAlmostEqual(m.pending,1.8)
        m.update(fix(1.3),'air',1.31)
        from src.map.input_timeline import Edge
        self.assertFalse(m.permits(Edge(1.31,'down','Space',until=2.)))
        result=m.update(fix(1.4),'air',1.41)
        self.assertTrue(result.strict_eligible)

    def test_continuous_phase_conflict_stops_but_true_source_transition_does_not_mix_votes(self):
        m=PhaseMonitor(RECORDED_V32,{})
        for t in (1.,1.13):m.update(fix(t,phase='ground'),'air',t+.01)
        with self.assertRaisesRegex(ReplayDenied,'连续多帧'):m.update(fix(1.26,phase='ground'),'air',1.27)
        m=PhaseMonitor(RECORDED_V32,{})
        m.update(fix(1.,phase='ground'),'air',1.01)
        self.assertTrue(m.update(fix(1.13,phase='ground'),'ground',1.14).strict_eligible)

    def test_origin_uses_multiple_real_frames_without_sigma_sum_or_fixed_one_world_unit_stability(self):
        from unittest.mock import patch
        p=plan();ticks=[0.];seq=[0]
        def read(**_):
            ticks[0]+=.05;seq[0]+=1
            return fix(ticks[0],x=1.5*(seq[0]%2),seq=seq[0])
        observer=NS(observe=read,policy=RECORDED_V32)
        gate={}
        with patch.object(rt,'CLOCK',side_effect=lambda:ticks[0]):
            first=rt.origin_frame(observer,NS(idle=lambda:True),3.,plan=p,units=1.,diagnostics=gate)
        self.assertGreaterEqual(gate['stable'],3)
        self.assertGreaterEqual(first.stamp,.15)

    def test_task_observer_treats_quality_unknown_as_soft_miss_but_clear_nonworld_as_hard(self):
        from unittest.mock import patch
        from tests.test_input_track_guard_v24 import ObserverTests
        fixture=ObserverTests();ob,clock,frame=fixture.make_observer()
        ob.policy=RECORDED_V32
        with fixture.context(ob,clock):
            first=ob.observe()
            self.assertIsNotNone(first)
            world=first.world_stamp;clock[0]+=.21
            ob.task._classify_screen=lambda *a,**kw:NS(kind='unknown',source='ocr')
            self.assertIsNone(ob.observe());self.assertEqual(ob.world_stamp,world)
            self.assertEqual(ob.diagnostics['last']['soft_miss'],'world_quality_unknown')
            clock[0]+=.02
            ob.task._classify_screen=lambda *a,**kw:NS(kind='bigmap',source='ocr')
            with self.assertRaisesRegex(ReplayDenied,'非世界'):ob.observe()
        fixture.doCleanups()

    def test_control_age_and_display_deadline_are_separate(self):
        f=fix(10.)
        self.assertAlmostEqual(f.expires,10.45)
        self.assertAlmostEqual(control_expiry(f,RECORDED_V32),10.8)
        self.assertAlmostEqual(control_expiry(f,RECORDED_V32,world_stamp=10.3),10.8)


class TolerantLoopTests(unittest.TestCase):
    def run_loop(self,mode,*,end=0.):
        raw=track(action('W',.02,.7),times=(0.,.4,.8),xs=(0.,0.,0.),turns=[(.35,1,0)])
        p=compile_timeline(raw,[],air_speed=907)
        io,report=IO(),{}
        start=time.perf_counter();seq=[0]
        def observe(**_):
            time.sleep(.012);now=time.perf_counter();t=now-start;seq[0]+=1
            if mode=='short_missing' and .15<t<.38:return None
            if mode=='missing' and t>.15:return None
            x=0.
            if mode=='spike' and .15<t<.18:x=9.
            if mode=='drift' and t>.15:x=9.
            if mode=='endpoint' and t>=.8:x=end
            phase='ground' if mode=='phase' and .15<t<.18 else 'air'
            return fix(now,x,phase,seq[0])
        owner=rt.Owner(io,lambda:True,start+4.,policy=RECORDED_V32)
        first=fix(start,seq=0)
        if mode in ('drift','missing'):
            with self.assertRaises(ReplayDenied):rt.play(p,owner,NS(observe=observe,publish=lambda *_:None),first,units=1.,report=report)
        else:
            result=rt.play(p,owner,NS(observe=observe,publish=lambda *_:None),first,units=1.,report=report)
            self.assertEqual(result['status'],'complete')
            self.assertEqual(io.events,[(e.kind,e.value) for e in p.edges]+[('down','S'),('up','S')])
        self.assertFalse(io.held)
        return report

    def test_isolated_pose_phase_and_short_visual_missing_do_not_cancel_macro(self):
        for mode in ('normal','spike','phase','short_missing'):
            with self.subTest(mode=mode):self.run_loop(mode)

    def test_continuous_deviation_and_long_missing_still_stop(self):
        for mode in ('drift','missing'):
            with self.subTest(mode=mode):self.run_loop(mode)

    def test_ground_launch_uses_original_overlap_but_does_not_invent_second_space(self):
        from tests.test_input_track_launch_v21 import recorded,Keys
        p=recorded();io=Keys();report={};start=time.perf_counter();seq=[0]
        def observe(**_):
            time.sleep(.012);now=time.perf_counter();seq[0]+=1
            return rt.Observation(now,(io.x(),0.),.03,'ground' if now-start<.65 else 'air',9.,now,
                source='input_track_sift',frame_seq=seq[0],frame_id=seq[0],token=('launch',))
        owner=rt.Owner(io,lambda:True,start+5.,policy=RECORDED_V32)
        first=rt.Observation(start,(0.,0.),.03,'ground',9.,start,source='input_track_sift',frame_seq=0,frame_id=0,token=('launch',))
        result=rt.play(p,owner,NS(observe=observe,publish=lambda *_:None),first,units=1.,report=report)
        self.assertEqual(result['status'],'complete')
        self.assertEqual(io.events,[(e.kind,e.value) for e in p.edges]+[('down','S'),('up','S')])
        self.assertEqual(io.events.count(('down','Space')),1)

    def test_confirmed_ground_space_without_w_keeps_original_compatible_path(self):
        raw=track(action('Space',.1,.65),times=(0.,.4,.8),xs=(0.,0.,0.))
        p=replace(compile_timeline(raw,[],air_speed=907),ground_space_confirmed=True)
        io,report=IO(),{};start=time.perf_counter();seq=[0]
        def observe(**_):
            time.sleep(.012);now=time.perf_counter();seq[0]+=1
            return rt.Observation(now,(0.,0.),.1,'ground' if now-start<.35 else 'air',0.,now,
                source='input_track_sift',frame_seq=seq[0],frame_id=seq[0],token=('launch',))
        owner=rt.Owner(io,lambda:True,start+4.,policy=RECORDED_V32)
        first=rt.Observation(start,(0.,0.),.1,'ground',0.,start,source='input_track_sift',frame_seq=0,frame_id=0,token=('launch',))
        self.assertEqual(rt.play(p,owner,NS(observe=observe,publish=lambda *_:None),first,units=1.,report=report)['status'],'complete')
        self.assertEqual(io.events,[('down','Space'),('up','Space')])

    def test_endpoint_ten_meter_window_is_not_shadowed_by_eight_meter_cruise_monitor(self):
        report=self.run_loop('endpoint',end=9.)
        self.assertGreaterEqual(report['endpoint_check']['frames'],3)
        self.assertEqual(report['endpoint_check']['distance_m'],9.)


if __name__=='__main__':unittest.main()
