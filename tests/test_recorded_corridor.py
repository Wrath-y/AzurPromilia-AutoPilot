"""录制 AA 普通形状点：净空与强制端点、实测有序横截面的负例。无真实输入。"""
from dataclasses import replace
import json
import math
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from src.autopilot.aa_brain import AABrain
from src.autopilot.aa_continuity import shape_corner, shape_proof, shape_window, transit_corner
from src.autopilot.arrow import ArrowReading
from src.autopilot.brain import Waypoint
from src.autopilot.guidance import plan_corner
from src.map.patrol_recovery import FailureCode, RouteExecutionFailure
from src.map.wasd_navigation import NavigationError
from tests import test_aa_continuity as mock


class RecordedCorridorTests(unittest.TestCase):
    def setUp(self):
        self.f = mock.AAContinuityTests(); self.f.setUp()
        self.r = r = self.f.runner
        # 短腿+约20°转弯。最后一个原圈是强制终点，不允许向后延长。
        pts = [(0,0),(5,0),(9.7,-1.71),(15,-4),(24,-8),(35,-12)]
        route = [Waypoint(x,y,6,point_id=str(i),final=i==len(pts)-1) for i,(x,y) in enumerate(pts)]
        r.route = [dict(point_id=w.point_id) for w in route]
        r.brain = self.brain = AABrain(route,r.bcfg,r.gcfg,departure=pts[0],start_cursor=1)
        self.brain.phase = 'cruise'; self.brain.recorded_context = r.controller,r.route
        self.st = self.f.sample(1.,position=(6.5,-.5),position_sigma=.3,speed=8.,last_fix_at=.95)
        self.brain.recorded_clear = self.st.t
        self.window = self.win(); self.assertIsNotNone(self.window)
        self.wp = self.brain.target

    def win(self, st=None):
        return shape_window(self.brain,1,st or self.st,8.)

    def fix(self, t, s, **changes):
        a,b,_ = self.window.paths[0 if s<0 else 1]
        n = math.dist(a,b)
        xy = self.wp.x+s*(b[0]-a[0])/n,self.wp.y+s*(b[1]-a[1])/n
        return dict(captured_at=t,position=xy,source='sift',sigma=.3)|changes

    def proof(self, rows, **changes):
        st = replace(self.st,**changes)
        return shape_proof(self.window,self.wp,st,rows,0.,self.r.bcfg)

    def test_only_motion_past_measured_cross_section_publishes_capture_time(self):
        rows = [self.fix(.70,-.8),self.fix(.95,1.3)]
        self.assertEqual(self.proof(rows),.95)
        cmd = self.brain.tick(1.,self.st,rows)
        self.assertTrue(cmd.hold); self.assertFalse(cmd.brake)
        row, = self.brain.passed
        self.assertEqual((row['cursor'],row['captured_at'],row['arrival_evidence']),
                         (1,.95,'native_sift_ordered_cross_section'))
        self.brain.recorded_clear = 1.1
        self.brain.tick(1.1,replace(self.st,t=1.1),rows)
        self.assertEqual(len(self.brain.passed),1)  # 重叠原圈不得复用前点观测

    def test_no_progress_no_crossing_and_reversed_or_jumping_traces(self):
        cases = {'顶点前':[(.70,-3.),(.95,-.01)], '静止':[(.70,1.),(.95,1.)],
                 '逆行':[(.70,3.),(.95,.6)], '末帧逆行':[(.46,-2.),(.71,2.),(.95,1.8)],
                 '噪声':[(.70,.9),(.95,1.1)], '单帧跳变':[(.70,-4.8),(.95,4.8)],
                 '帧间断':[(.30,-2.),(.95,1.)], '间隔不足':[(.85,-.2),(.95,1.)],
                 '重复帧':[(.95,-1.),(.95,1.)], '陈旧历史':[(.1,-1.),(.35,1.)]}
        for key,pairs in cases.items():
            with self.subTest(key=key):
                self.assertIsNone(self.proof([self.fix(t,s) for t,s in pairs]))
        self.assertIsNone(self.proof([self.fix(.70,-.8),self.fix(.95,1.3)],holding=False))
        self.assertIsNone(self.proof([self.fix(.70,-.8),self.fix(.95,1.3)],hold_seconds=.2))
        self.assertIsNone(self.proof([self.fix(.70,-.8),self.fix(.95,1.3)],t=1.8))

    def test_non_native_reset_uncertainty_outside_or_one_fix_does_not_advance(self):
        first,last = self.fix(.70,-.8),self.fix(.95,1.3)
        for mid in (dict(source='sift_scale_guarded'),dict(source='bigmap'),dict(reset=True),
                    dict(sigma=50.),dict(sigma=float('nan')),dict(position=(5,5)),dict(position=(20,0))):
            with self.subTest(mid=mid):
                self.assertIsNone(self.proof([first,self.fix(.83,.2,**mid),last]))
        self.assertIsNone(self.proof([first])); self.assertIsNone(self.proof([last]))
        self.assertIsNone(shape_proof(self.window,self.wp,self.st,[first,last],.70,self.r.bcfg))
        self.assertIsNone(self.proof([first,last],last_fix_at=.98))

    def test_latched_corridor_loses_authority_even_with_two_old_inside_fixes(self):
        self.brain.tick(1.,self.st,[self.fix(.95,-1.)])
        self.assertEqual(self.brain._plan.reason,'recorded_shape_corridor')
        self.assertEqual(len(self.brain.passed),0)
        # 旧计划不可跨帧授权。原来圈内两点即使满足旧到点判据也不能作为越点发布。
        cmd = self.brain.tick(1.1,replace(self.st,t=1.1,last_fix_at=1.05),[self.fix(.8,-1.),self.fix(1.05,1.)])
        self.assertNotEqual(self.brain._plan.reason,'recorded_shape_corridor')
        self.assertFalse(cmd.hold); self.assertFalse(self.brain.passed)

    def test_barriers_reversal_and_map_hole_or_margin_disable_plan(self):
        b = self.brain
        plan = plan_corner(b.g,*b.leg(),b.route[2].xy,speed=8.,turn_rate=40.,arrival_radius=self.wp.radius)
        self.assertEqual(plan.reason,'legs_too_short'); self.assertEqual(shape_corner(plan,self.window,self.wp,b.g).mode,'straight')
        for flag in ('has_action','final','must_reach'):
            b.route[1] = replace(self.wp,**{flag:True}); self.assertIsNone(self.win()); b.route[1] = self.wp
            # 下一动作/终点仅可作为最后一个端点，不能借用它的出段。
            nxt = b.route[2]; b.route[2] = replace(nxt,**{flag:True})
            self.assertEqual(self.win().paths[-1][1],nxt.xy); b.route[2] = nxt
        for i in (1,2):
            for flag in ('recording_gap_before','ground_arrival'):
                self.r.route[i][flag]=True; self.assertIsNone(self.win()); del self.r.route[i][flag]
        nxt = b.route[2]; b.route[2] = replace(nxt,x=.1,y=0.)
        self.assertIsNone(self.win()); b.route[2] = nxt
        self.r.controller.clearance.side_effect=lambda pt: .1 if 10.<pt.x<15. else 100.
        self.assertIsNone(self.win()); self.assertFalse(transit_corner(b,1,self.st)); self.r.controller.clearance.side_effect=None
        self.r.controller.safe_leg.return_value=False; self.assertIsNone(self.win())
        self.r.controller.safe_leg.return_value=True; self.assertIsNone(self.win(replace(self.st,position=(20.,15.))))
        self.assertIsNone(self.win(replace(self.st,position_sigma=5.)))
        b.cfg.arc_enabled=False; self.assertIsNone(self.win()); b.cfg.arc_enabled=True
        b.recorded_context=None; self.assertIsNone(self.win()); self.assertFalse(transit_corner(b,1,self.st))

    def test_runner_rejected_frame_cannot_enable_a_window_or_future_room(self):
        f,r,b = self.f,self.r,self.brain
        r._recorded_since,r._recorded_epoch = 0.,None
        r.auto_report['recorded_planning']=dict(last_sift_m_s=None,captured_at=None,windows=0)
        f.fix(.95,xy=self.st.position)
        r._recorded_planning(1.,self.st); self.assertIsNotNone(self.win())
        r._tick_arrow=ArrowReading(None,score=.44,reason='score')
        r._recorded_planning(1.,self.st); self.assertIsNone(self.win()); self.assertFalse(transit_corner(b,1,self.st))
        f.sample(1.); r.est.recent_fixes[-1]['source']='sift_scale_guarded'
        r._recorded_planning(1.,self.st); self.assertIsNone(self.win())
        r.est.recent_fixes[-1].update(source='sift',reset=True)
        r._recorded_planning(1.,self.st); self.assertIsNone(self.win())

    def paused_tick(self, *, raw=-12., interval=.083, epoch=1, deny=False, clearance=1000.):
        r,b = self.r,self.brain
        # 先有一帧真的普通短弯决策且无鼠移。被拒帧保留旧箭头时间但不当成当前读数。
        loc=(self.wp.x,self.wp.y)
        base=replace(self.st,position=loc,last_fix_at=.99)
        direction=self.win(base).course
        old=replace(base,camera_yaw=direction,arrow_heading=direction)
        r.auto_report['recorded_planning']=dict(last_sift_m_s=None,captured_at=None,windows=0)
        r._recorded_since,r._recorded_epoch=0.,1
        self.f.fix(.99,xy=loc); r.est.recent_fixes[-1]['sigma']=.3
        dx,dy=math.cos(math.radians(direction)),math.sin(math.radians(direction))
        old=replace(old,velocity=(8*dx,8*dy))
        r._decide(1.,old); self.assertIsNotNone(r._shape_previous)
        now=1.+interval
        current=self.f.sample(now,position=old.position,position_sigma=.3,velocity=old.velocity,
                              camera_yaw=old.camera_yaw,arrow_heading=old.arrow_heading,last_fix_at=.99)
        current=replace(current,arrow_captured_at=old.arrow_captured_at)
        r._tick_arrow=ArrowReading(None,score=.7718,margin=.05,raw_heading=None if raw is None else old.arrow_heading+raw,reason='score')
        r.act.stats['holds']=epoch; r.controller.clearance.return_value=clearance
        r.flight.limit_forward_hold_until.return_value=not deny
        return current,r._decide(now,current)

    def test_pause_is_noop_and_second_reject_stops_without_extending_wall(self):
        r,b=self.r,self.brain
        st,cmd=self.paused_tick(); self.assertEqual(cmd.reason,'shape_arrow_pause')
        self.assertTrue(cmd.hold and cmd.continue_only); self.assertEqual((cmd.yaw_pixels,cmd.request,cmd.brake),(0,None,False))
        self.assertFalse(b.passed); self.assertIsNone(b.recorded_clear)
        r.act.hold=Mock(side_effect=AssertionError('拒绝帧不能续期或按键'))
        r._actuate(st.t,st,cmd); r.act.hold.assert_not_called(); r.flight.clear_forward_hold_limit.assert_not_called()
        limit=r.flight.limit_forward_hold_until.call_args.args[0]; self.assertAlmostEqual(limit,10.99+.24)
        t=st.t+.083; r.clock.t=t; r._control_frame_stamp=t-.01; r.guard.update(t-.01,'world','airborne')
        second=r._decide(t,replace(st,t=t)); self.assertFalse(second.hold); self.assertFalse(b.passed)
        self.assertEqual(b._stop_reason,'shape_arrow_pause_ended'); self.assertEqual(r.flight.limit_forward_hold_until.call_count,1)
        r.flight.clear_forward_hold_limit.assert_not_called()

    def test_pause_rejects_conflict_unknown_epoch_timeout_obstacle_and_physical_denial(self):
        for case in (dict(raw=None),dict(raw=90.),dict(interval=.20),dict(epoch=2),dict(clearance=1.),dict(deny=True)):
            with self.subTest(case=case):
                self.setUp(); st,cmd=self.paused_tick(**case)
                self.assertFalse(cmd.hold); self.assertFalse(self.brain.passed); self.assertIsNone(self.r._shape_pause)
                self.r.flight.clear_forward_hold_limit.assert_not_called()

    def test_ordinary_long_straight_rejected_reading_matches_nonrecorded_control(self):
        def decide(recorded):
            self.setUp(); r,b=self.r,self.brain
            for i,w in enumerate(b.route): b.route[i]=replace(w,x=100.*i,y=0.)
            if not recorded: b.recorded_context=None
            r._recorded_since,r._recorded_epoch=0.,1
            r.auto_report['recorded_planning']=dict(last_sift_m_s=None,captured_at=None,windows=0)
            st=self.f.sample(1.,position=(32.,0.),last_fix_at=.99); self.f.fix(.99,xy=st.position)
            r._decide(1.,st); self.assertIsNone(b._shape_cursor)
            st=self.f.sample(1.08,position=(32.6,0.),last_fix_at=.99)
            r._tick_arrow=ArrowReading(None,reason='score',raw_heading=0.,score=.77,margin=.05)
            cmd=r._decide(st.t,st); self.assertTrue(cmd.hold); self.assertIsNone(r._shape_recover)
            self.assertIsNone(r._shape_pause); return cmd,b.phase,b.cursor,list(b.passed)
        self.assertEqual(decide(True),decide(False))

    def test_short_tail_limited_to_cursor_epoch_radius_and_time(self):
        b,r=self.brain,self.r; b.cursor=2; b._shape_cursor=1; r._shape_tail=(2,1,.25)
        self.assertTrue(r._shape_scope(1.,self.st)); self.assertFalse(r._shape_scope(1.26,self.st))
        self.assertFalse(r._shape_scope(1.,replace(self.st,position=(30.,0.))))
        r.act.stats['holds']=2; self.assertFalse(r._shape_scope(1.,self.st))
        r.act.stats['holds']=1; b.cursor=3; self.assertFalse(r._shape_scope(1.,self.st))

    def test_shape_reconfirm_timeout_uses_existing_typed_recovery_and_cleanup_gates(self):
        def timeout(*,held=False,fast=False,keys=True,cancel=False,pure=True,queue=False,no_fix=False):
            self.setUp(); r,b=self.r,self.brain
            r.auto_report['recorded_planning']=dict(last_sift_m_s=None,captured_at=None,windows=0)
            r._recorded_since,r._recorded_epoch=0.,1
            r._stop_shape_reading(1.,'shape_arrow_pause_ended',evidence_only=pure)
            b.phase='align'; r.act.keys_released=Mock(return_value=keys); r.act.cancelled.return_value=cancel
            r.act.holding=held; st=self.f.sample(3.51,holding=held,speed=6. if fast else .1,last_fix_at=3.49)
            if not no_fix: self.f.fix(3.49)
            r._tick_arrow=ArrowReading(None,reason='score')
            if queue: r._vertical_queue.append({'cursor':0})
            return r._decide(st.t,st)
        for fault in (dict(held=True),dict(fast=True),dict(keys=False),dict(cancel=True),dict(pure=False),dict(queue=True),dict(no_fix=True)):
            with self.subTest(fault=fault),self.assertRaises(NavigationError) as caught: timeout(**fault)
            self.assertNotIsInstance(caught.exception,RouteExecutionFailure)
        cmd=timeout(); r=self.r
        self.assertEqual((cmd.request,cmd.route_failure),('fail',FailureCode.RECONFIRM_TIMEOUT))
        r.counter=4; r.passed=[dict(point_id='shape',kind='minimap_navigation_arrival')]
        r.scheme_label='Mock AA'; r.auto_report['pipeline_stopped']=True
        with patch('src.autopilot.runner.game_input_allowed',return_value=False),self.assertRaises(NavigationError) as lost:
            r._request(cmd)
        self.assertNotIsInstance(lost.exception,RouteExecutionFailure)
        with patch('src.autopilot.runner.game_input_allowed',return_value=True),self.assertRaises(RouteExecutionFailure) as ready:
            r._request(cmd)
        self.assertTrue(ready.exception.cleanup_confirmed()); self.assertFalse(ready.exception.confirmed)
        r.auto_report['aa_cleanup_error']='not released'; self.assertFalse(ready.exception.cleanup_confirmed())

    def test_real_long_rejection_tail_stops_before_next_point_and_never_restarts(self):
        # 不在 w235 成功时截断：延长到 w252 才会覆盖原实录 5.08s 后的连续拒绝。
        from tests.test_recorded_bend_replay import BEND, ENTRIES, replay
        folder=Path(__file__).resolve().parents[1]/'out/parallel-flight-16-local-20261119/ready/data/checkpoints/short_full_patrol/f6301e3ef0f0425a9dbabb46eaba8715'
        trace=folder/'autopilot/route_rec-99a6c519b849-all_1/trace.jsonl'
        if not trace.is_file(): self.skipTest('本机未附 v16 实录')
        ticks=[v for s in trace.read_text(encoding='utf-8').splitlines() if (v:=json.loads(s)).get('type')=='tick']
        start=next(v['t'] for v in ticks if v['cursor']==20)
        tail=[v for v in ticks if v['t']-start>=5.08]; self.assertEqual(len(tail),133)
        self.assertTrue(all(v['arrow']['heading'] is None for v in tail))
        original=ENTRIES['post_dropout']['reader']
        def reader(world,clock):
            device=original(world,clock); read=device.read_frame; begin=clock.t
            def frame(image):
                elapsed=clock.t-begin
                if elapsed >= 5.08:
                    i=max((j for j,v in enumerate(tail) if v['t']-start<=elapsed),default=0)
                    return ArrowReading(**tail[i]['arrow'])  # 真实被拒候选不替代模拟世界航向
                return read(image)
            device.read_frame=frame; return device
        result=replay(route_rows=BEND,dense=False,recorded=True,segment=ENTRIES['post_dropout']|dict(until='w252',reader=reader))
        self.assertFalse(result['horizon_completed']); self.assertIn('已停键',result['error'])
        self.assertEqual([r['point_id'] for r in result['published_passes']],['w223','w230','w235'])
        edges=[e for e in result['edges'] if e['value']=='w']; self.assertEqual([e['kind'] for e in edges],['down','up'])
        self.assertAlmostEqual(edges[-1]['at'],135.08333,places=3)
        self.assertEqual(sum(e['event']=='aa_shape_arrow_pause' for e in result['events']),1)

    def test_v16_original_decision_latest_fix_outside_is_not_crossing_evidence(self):
        folder=Path(__file__).resolve().parents[1]/'out/parallel-flight-16-local-20261119/ready/data/checkpoints/short_full_patrol/f6301e3ef0f0425a9dbabb46eaba8715'
        trace=folder/'autopilot/route_rec-99a6c519b849-all_1/trace.jsonl'
        if not trace.is_file(): self.skipTest('本机未附 v16 实录')
        rows=[json.loads(s) for s in trace.read_text(encoding='utf-8').splitlines()]
        passed=next(v for v in rows if v.get('event')=='waypoint_passed' and v.get('point_id')=='w223')
        after=next(v for v in rows if v.get('type')=='tick' and v['t']==passed['at'])
        self.assertTrue(after['brake']); self.assertEqual(after['phase'],'stopping')
        wp=Waypoint(**rows[0]['waypoints'][passed['cursor']]); seen=[]
        for row in rows:
            if row.get('type')=='tick' and row['cursor']==passed['cursor'] and row['t']<=passed['at']:
                fix=row.get('fix')
                if fix and fix['accepted']:
                    seen.append(dict(source=fix['backend'],captured_at=fix['captured_at'],sigma=fix['sigma'],position=fix['position']))
        self.assertGreater(math.dist(seen[-1]['position'],wp.xy),wp.radius)
        self.assertGreaterEqual(sum(math.dist(f['position'],wp.xy)<=wp.radius for f in seen if passed['at']-f['captured_at']<=1.5),2)
        a=rows[0]['waypoints'][passed['cursor']-1]; c=rows[0]['waypoints'][passed['cursor']+1]
        a,c=(a['x'],a['y']),(c['x'],c['y']); w=replace(self.window,paths=((a,wp.xy,-math.dist(a,wp.xy)),(wp.xy,c,0.)),width=9*3.2768)
        st=replace(self.st,t=after['t'],last_fix_at=seen[-1]['captured_at'],position_sigma=after['sigma'],speed=after['speed'])
        self.assertIsNone(shape_proof(w,wp,st,seen,0.,replace(self.r.bcfg,units=3.2768,cruise_speed=29.72)))
