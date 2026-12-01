"""v19 时间线独立回归。全部适配器为内存替身，不打开窗口、采集或发送输入。"""
import threading
import time
import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from src.map.input_timeline import Edge, ReplayDenied, compile_timeline
from src.tasks import input_track_replay as rt


def action(key,a,b,phase='air'):
    return dict(id=f'{key}-{int(a*10000)}', key=key,start=a,end=b,phase=phase,segment=1)


def track(*actions, phase='air', times=(0.,1.,2.), xs=(0.,10.,20.), turns=()):
    return dict(version=1, reference_speed=907, duration=times[-1], turn_source='raw_relative', issues=[],
                samples=[dict(t=t,x=x,y=0.,phase=phase,heading=0.,segment=1) for t,x in zip(times,xs)],
                intervals=sorted(actions,key=lambda r:r['start']),turns=[dict(t=t,dx=x,dy=y,segment=1) for t,x,y in turns])


def plan(raw, air=907, ground=None, shape=()):
    return compile_timeline(raw,shape,air_speed=air,ground_speed=ground)


def edges(p,k):
    return [(e.at,e.kind) for e in p.edges if e.value==k]


class CompilerTests(unittest.TestCase):
    def test_907_identity_simultaneous_raw_turn_all_keys_and_shape_reduction(self):
        raw = track(action('Space',0,.4),action('W',.6,1),action('D',.6,1),action('Shift',.62,.9),
                    action('S',1.2,1.8),action('A',1.2,1.8),action('Ctrl',1.3,1.9),turns=[(.7,-12,19),(.7,8,-7)])
        original=deepcopy(raw)
        shape=[dict(id=f'w{i}',x=i*10,y=0,track_t=i) for i in range(3)]
        a,b=plan(raw,shape=shape),plan(raw,shape=shape[::2])
        self.assertEqual(a.edges,b.edges); self.assertEqual(raw,original)
        self.assertEqual(a.times,(0,1,2)); self.assertEqual(a.duration,2); self.assertEqual(a.scaled_seconds,0)
        for row in raw['intervals']:
            self.assertEqual(edges(a,row['key']),[(row['start'],'down'),(row['end'],'up')])
        self.assertEqual([e.value for e in a.edges if e.kind=='turn'],[(-12,19),(8,-7)])

    def test_speed_changes_only_horizontal_span_and_vertical_is_fixed(self):
        raw=track(action('Space',0,.5),action('W',1,2),action('Ctrl',1.25,1.5))
        p=plan(raw,air=453.5)
        self.assertEqual(p.duration,3); self.assertEqual(edges(p,'Space'),[(0.,'down'),(.5,'up')])
        self.assertEqual(edges(p,'W'),[(1.,'down'),(3.,'up')]); self.assertEqual(edges(p,'Ctrl'),[(1.5,'down'),(1.75,'up')])
        with self.assertRaisesRegex(ReplayDenied,'截止冲突'): plan(raw,air=1814)

    def test_unreliable_scaling_never_assumes_sprint_turn_or_stationary_speed(self):
        for raw in (track(action('W',0,1),action('Shift',0,.5)),track(action('W',0,1),turns=[(.6,1,2)]),
                    track(action('W',0,1),xs=(0,0,1)),track(action('W',0,2),xs=(0,10,1))):
            with self.subTest(raw=raw), self.assertRaisesRegex(ReplayDenied,'可靠直线'): plan(raw,air=800)

    def test_ground_speed_separate_from_flight(self):
        raw=track(action('W',0,1,'ground'),phase='ground'); raw['reference_speed']=None
        with self.assertRaisesRegex(ReplayDenied,'地面'): plan(raw,ground=450)
        raw['ground_reference_speed']=450
        with self.assertRaisesRegex(ReplayDenied,'当前'): plan(raw,ground=0)
        self.assertEqual(plan(raw,air=None,ground=225).duration,3.)

    def test_hold_takeoff_into_stationary_climb_has_one_physical_edge(self):
        raw=track(action('Space',0,1,'takeoff'),action('Space',1,1.75),action('W',1.75,2))
        raw['samples'][0]['phase']='ground'
        self.assertEqual(edges(plan(raw),'Space'),[(0.,'down'),(1.75,'up')])

    def test_double_tap_gesture_preserved_not_synthesized(self):
        raw=track(action('Space',.15,.24,'takeoff'),action('Space',.48,.58,'takeoff'),action('Space',.7,1),
                  times=(0.,.7,1.),xs=(0.,0.,0.)); raw['samples'][0]['phase']='ground'
        self.assertEqual(len(edges(plan(raw),'Space')),6)

    def test_invalid_track_does_not_fall_back_to_shape(self):
        valid=track(action('W',0,1))
        variants=[dict(turn_source='unavailable'),dict(issues=['被截断']),dict(reference_speed=None)]
        for changes in variants:
            with self.subTest(changes=changes), self.assertRaises(ReplayDenied): plan(dict(valid,**changes))
        for changes in (dict(segment=2),dict(phase='ground'),dict(phase='unknown')):
            raw=deepcopy(valid); raw['samples'][-1].update(changes)
            with self.assertRaises(ReplayDenied): plan(raw)
        with self.assertRaisesRegex(ReplayDenied,'边界'): compile_timeline(valid,[],air_speed=907,allowed=lambda a,b:False)
        with self.assertRaisesRegex(ReplayDenied,'相反方向'): plan(track(action('A',0,1),action('D',.5,2)))
        with self.assertRaisesRegex(ReplayDenied,'形状点时间'): plan(valid,shape=[dict(id='p',x=0,y=0,track_t=.1)])


class IO:
    def __init__(self):
        self.events=[]; self.held=set(); self.released=threading.Event()
    def down(self,key,permission):
        if key in self.held or not permission(): return False
        self.events.append(('down',key)); self.held.add(key); return True
    def up(self,key):
        assert key in self.held
        self.events.append(('up',key)); self.held.remove(key); self.released.set(); return True
    def turn(self,dx,dy,permission):
        if not permission(): return False
        self.events.append(('turn',(dx,dy))); return True


def obs(x=0., phase='air', heading=0.):
    return rt.Observation(time.perf_counter(),(x,0.),.1,phase,heading)


class RuntimeTests(unittest.TestCase):
    def test_real_scheduler_mock_io_and_same_frame_endpoint(self):
        raw=track(action('W',.035,.15),action('Shift',.06,.1),times=(0.,.2),xs=(0,2),turns=[(.08,2,-4)])
        p=plan(raw,shape=[dict(id='end',track_t=.2,x=2.,y=0.)]); io=IO(); report={}
        start=time.perf_counter()
        def read():
            time.sleep(.009); return obs(min(2,10*(time.perf_counter()-start)))
        result=rt.play(p,rt.Owner(io,lambda: True,start+2),NS(observe=read,publish=lambda *args: None),obs(),units=1,report=report)
        self.assertEqual(result['status'],'complete'); self.assertEqual(report['observed_endpoint'],[2,0])
        self.assertEqual(report['passed'][0]['point_id'],'end'); self.assertEqual(io.held,set())
        self.assertEqual(io.events,[('down','W'),('down','Shift'),('turn',(2,-4)),('up','Shift'),('up','W')])

    def test_blocked_observer_independent_keyup_and_no_foreign_release(self):
        p=plan(track(action('W',.02,.1),times=(0.,.16),xs=(0,0))); io=IO(); io.held.add('A')
        did=[]
        def read():
            # 视觉线程仍阻塞时，独立时钟必须已松 W，不得松其他所有者的 A。
            did.append(io.released.wait(.35)); time.sleep(.075); return obs()
        rt.play(p,rt.Owner(io,lambda:True,time.perf_counter()+2),NS(observe=read,publish=lambda *args:None),obs(),units=1,report={})
        self.assertEqual(did,[True]); self.assertEqual(io.held,{'A'})

    def test_observer_failure_after_down_cancels_later_inputs(self):
        for bad in (lambda: obs(999),lambda: obs(phase='ground'),lambda: rt.Observation(-1,(0,0),0,'air',0)):
            io=IO(); raw=track(action('W',0,.3),action('Shift',.2,.25),times=(0.,.4),xs=(0,0))
            def read():
                time.sleep(.04); return bad()
            with self.subTest(bad=bad), self.assertRaises(ReplayDenied):
                rt.play(plan(raw),rt.Owner(io,lambda:True,time.perf_counter()+2),NS(observe=read,publish=Mock()),obs(),units=1,report={})
            self.assertEqual(io.events,[('down','W'),('up','W')])

    def test_focus_and_hard_deadline_leave_only_owned_release(self):
        for reason in ('focus','budget','freshness'):
            clock=[0.]; allowed=[True]; io=IO(); io.held.add('A')
            own=rt.Owner(io,lambda:allowed[0],1.,clock=lambda:clock[0]); own.valid_until=.8
            own.apply(Edge(0.,'down','W','air',.5),0.)
            if reason=='focus': allowed[0]=False
            else: clock[0]=1. if reason=='budget' else .81
            with self.assertRaises(ReplayDenied): own.check()
            allowed[0]=True; clock[0]=.02
            with self.assertRaises(ReplayDenied): own.apply(Edge(.02,'turn',(9,7)),0.)
            own.close(); self.assertEqual(io.held,{'A'}); self.assertEqual(io.events,[('down','W'),('up','W')])

    def test_input_not_caught_up_at_missed_start_or_without_budget(self):
        io=IO(); own=rt.Owner(io,lambda:True,3.,clock=lambda:.1); own.valid_until=1.
        with self.assertRaisesRegex(ReplayDenied,'不追发'): own.apply(Edge(0,'down','W','air',1),0.)
        with self.assertRaisesRegex(ReplayDenied,'剩余巡航预算'):
            rt.play(plan(track(action('W',0,1))),rt.Owner(io,lambda:True,time.perf_counter()+1),Mock(),obs(),units=1,report={})
        self.assertEqual(io.events,[])

    def test_origin_pose_needs_heading_measurement_not_time(self):
        p=plan(track(action('W',0,1)))
        for fix in (obs(50),obs(heading=None),obs(heading=60)):
            with self.assertRaises(ReplayDenied): rt.check_pose(p,fix,0.,units=1,now=time.perf_counter(),origin=True)

    def test_production_handoff_once_for_air_none_for_ground_no_real_inputs(self):
        for start_air in (True,False):
            raw=track(action('Space',0,1,'air' if start_air else 'takeoff'),action('Space',1,1.2))
            if not start_air: raw['samples'][0]['phase']='ground'
            p=plan(raw); io=Mock(); observer=Mock(); observer.observe.side_effect=lambda **_:(time.sleep(.03) or obs(phase='ground'))
            task=Mock(_patrol_units=1.,_wasd_context='map',_patrol_arrival_heading=0.,_patrol_deadline=time.perf_counter()+5,
                      _first_report={'teleport':dict(landing_frame_id='f',arrival_visual_verified=True)})
            task._flight.release_all.return_value=True; origin=NS(verified=True,frame_id='f',context='map',source='bigmap_player_marker',position=Mock())
            origin.position.as_tuple.return_value=(0.,0.); report={}
            with patch.object(rt,'ForegroundIO',return_value=io),patch.object(rt,'TaskObserver',return_value=observer),patch.object(rt,'play') as play:
                if start_air:
                    with self.assertRaisesRegex(ReplayDenied,'不会额外起飞'): rt.run(task,p,origin,0.,None,report)
                    play.assert_not_called()
                else:
                    rt.run(task,p,origin,0.,None,report); play.assert_called_once()
            task._patrol_takeoff.assert_not_called()
            origin.verified=False
            with self.assertRaisesRegex(ReplayDenied,'TP 落点'): rt.run(task,p,origin,0.,None,{})

    def test_landing_tail_on_both_sides_and_early_ground_down_rejected(self):
        for end in (.8,1.,1.34,1.36):
            raw=track(action('Ctrl',.2,end,'landing')); raw['samples'][1]['phase']=raw['samples'][2]['phase']='ground'
            if end>1.35:
                with self.assertRaisesRegex(ReplayDenied,'着陆'): plan(raw)
            else: self.assertEqual(edges(plan(raw),'Ctrl'),[(.2,'down'),(end,'up')])
        raw['intervals']=[action('Ctrl',1.,1.2,'landing')]
        with self.assertRaises(ReplayDenied): plan(raw)

    def test_terminal_time_and_must_reach_alone_cannot_pass(self):
        raw=track(action('W',.02,.065),times=(0.,.10),xs=(0.,0.))
        for shape, reason in (([], '终点'),([dict(id='p',x=0,y=0,track_t=.10,must_reach=True)], '必达点')):
            io=IO()
            def read():
                time.sleep(.012); return obs(7.)
            with self.assertRaisesRegex(ReplayDenied,reason):
                rt.play(plan(raw,shape=shape),rt.Owner(io,lambda:True,time.perf_counter()+2),
                        NS(observe=read,publish=Mock()),obs(),units=1,report={})
            self.assertEqual(io.held,set())

    def test_temporal_handoff_handles_one_missing_fix_and_late_landing_hud(self):
        raw=track(action('Ctrl',.03,.19,'landing'),action('W',.23,.29,'ground'),times=(0.,.14,.32),xs=(0,0,0))
        raw['samples'][1]['phase']=raw['samples'][2]['phase']='ground'; raw['ground_reference_speed']=450
        p=plan(raw,ground=450); io=IO(); report={}; start=time.perf_counter(); first=[True]
        def read():
            time.sleep(.012)
            if first.pop() if first else False: return None
            return obs(phase='air' if time.perf_counter()-start<.17 else 'ground')
        rt.play(p,rt.Owner(io,lambda:True,start+2),NS(observe=read,publish=Mock()),obs(),units=1,report=report)
        self.assertEqual(report['missed_fixes'],1)
        self.assertEqual(io.events,[('down','Ctrl'),('up','Ctrl'),('down','W'),('up','W')])

    def test_original_heading_waits_at_same_recorded_origin_only(self):
        raw=track(action('W',1.2,2.),times=(0.,.2,.4,.6,1.,2.),xs=(0,0,0,0,0,2))
        raw['samples'][0].pop('heading')
        for s in raw['samples'][1:]: s['heading']=27
        p=plan(raw); self.assertEqual(p.origin_heading,27)
        raw['turns']=[dict(t=.5,dx=1,dy=0,segment=1)]
        with self.assertRaisesRegex(ReplayDenied,'原点朝向'): plan(raw)
        observer=Mock(); observer.observe.side_effect=[None,obs(heading=None),*(obs(heading=27) for _ in range(3))]
        first=rt.origin_frame(observer,NS(idle=lambda:True),time.perf_counter()+1,plan=p,units=1.)
        self.assertEqual(first.heading,27)

    def test_stalled_key_admission_does_not_block_other_expiry(self):
        io=IO(); start=time.perf_counter(); owner=rt.Owner(io,lambda:True,start+2); owner.valid_until=start+1
        old=io.down
        def down(k,permission):
            if k=='D':
                self.assertTrue(io.released.wait(.25))
            return old(k,permission)
        io.down=down
        owner.watcher.start()
        try:
            owner.apply(Edge(0.,'down','W','air',.085),start)
            with self.assertRaises(ReplayDenied): owner.apply(Edge(.001,'down','D','air',.2),start)
            self.assertEqual(io.events,[('down','W'),('up','W')])
        finally: owner.close()

    def test_preflight_recovery_and_background_denied_before_io(self):
        raw=track(action('W',0,1))
        for recovery,bg in ((object(),False),(None,True)):
            task=NS(_patrol_recovery_launch=recovery,config={'后台运行（实验）':bg},_patrol_active_route_id='r')
            report={}
            with self.assertRaises(ReplayDenied): rt.prepare(task,raw,[],None,report)
            self.assertEqual(report['status'],'rejected')
