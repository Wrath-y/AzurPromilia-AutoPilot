"""普通巡航接回使用原 Flight/Actuator 与内存设备；不读取用户路线、不发真实输入。"""
from dataclasses import replace
import math
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch, create_autospec

from src import experiment_registry
from src.autopilot.aa_rejoin import NativeObservation, perform, source_token
from src.autopilot.actuator import Actuator
from src.autopilot.arrow import ArrowReading
from src.autopilot.brain import Command
from src.autopilot.estimator import EstimatorConfig, NavEstimator
from src.autopilot.geometry import unit
from src.autopilot.localizer import Fix, SiftCorridorLocalizer
from src.autopilot.pipeline import GuardState
from src.interaction import flight
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError
from tests import test_aa_continuity as nav
from tests.test_recorded_follow_rejoin import RejoinRig
from src.autopilot.stopped_rejoin import rejoin_route
from src.tasks.input_track_replay import Owner


class OrdinaryRig:
    def __init__(self, test, *, heading=0., offset=0.):
        self.test = test
        f = nav.AAContinuityTests(); f.setUp()
        self.fixture, self.r = f,f.runner
        r = self.r
        r._terrain_alt = r._deferred_takeoff_climb = None
        r.strategy = '仅小地图'
        r._reanchors = 0
        r.report['calibration_strategy'] = dict(bigmap_midroute_fixes=0)
        r.auto_report['stats']['anchors'] = 0
        self.xy, self.heading = [10.,offset],heading
        self.now = 20.
        self.focused = True
        self.held = set()
        self.edges = []
        self.seq = 1
        self.miss = lambda seq: False
        self.no_heading = lambda seq: False
        self.unknown = None
        self.on_frame = lambda:None
        r.clock = NS(perf_counter=lambda:self.now,monotonic=lambda:self.now+1000.,sleep=self.advance)
        for p in (patch.object(flight.time,'monotonic',r.clock.monotonic),
                  patch.object(flight.time,'sleep',self.advance),
                  patch.object(flight,'game_input_allowed',lambda _:self.focused)):
            p.start();test.addCleanup(p.stop)
        r.task.enabled = True
        r.task.loop = self.loop
        r.task.executor = NS(paused=False,exit_event=threading.Event(),interaction=NS(
            send_key_down=self.down,send_key_up=self.up))
        r.task.active_and_send_mouse_delta = self.turn
        r.flight = flight.FlightController(r.task)
        r.flight._watcher = Mock()
        test.addCleanup(r.flight.close)
        r.guard = GuardState(clock=r.clock)
        r.guard.update(self.now,'world','airborne')
        r.act = Actuator(r.task,r.flight,guard=r.guard.lenient,strict=r.guard.fresh_positive,
            clock=r.clock,input_allowed=lambda _:self.focused,pointer_io=(lambda:[0,0,0],lambda _:True))
        r.est = NavEstimator(EstimatorConfig(units=1.,speed=8.,pixels_per_degree=15.),
                            self.xy,.1,self.now,camera_yaw=heading)
        r._context = r.task._wasd_context = ('run','map',1)
        r.task._first_report = r.report
        r._resumed_at = self.now-.1
        r.experiment_selection = experiment_registry.selection({})
        r.task.info_set = Mock()
        r.task._patrol_budget = Mock()
        r.task._diagnostic_screen = lambda _: 'world'
        r._flight_status = lambda _: 'airborne'
        r._check_experiments = Mock()
        r._drain = Mock()
        r._snapshot_query_mask = Mock()
        r._vertical_interrupted = False
        r._rejoin_ready = r._rejoin_pending = None
        r._frame_stamp = 0.
        self.metadata = {}
        r._capture = self.capture
        r.task.metadata_for_frame = lambda frame:self.metadata.get(id(frame))
        r.task._patrol_position_reanchor_pair = Mock(side_effect=self.map_pair)
        # 所有接回测试先经过生产类的真实方法签名，替身不能掩盖错误关键字。
        r.localizer = create_autospec(SiftCorridorLocalizer,instance=True,spec_set=True)
        r.localizer.locate.side_effect = self.locate
        r.reader = NS(read_frame=self.arrow)
        r._halt = Mock(side_effect=self.halt)
        r._resume = Mock(side_effect=self.resume)
        self.test.assertTrue(r.act.hold(self.now))
        r.est.on_hold(True,self.now)
        self.base = NativeObservation(self.now,tuple(self.xy),.1,'air',heading,self.now,
                                      self.seq,self.seq,source_token(r),1.)
        r._rejoin_base = self.base
        r._control_frame_stamp = self.now
        r._tick_arrow = ArrowReading(heading,sigma_deg=1.)

    def loop(self,**kwargs):
        end = self.now+kwargs['time_out']
        while self.now < end-1e-10:
            yield None
            self.advance(min(.01,end-self.now))

    def down(self,key,**kwargs):
        self.edges.append(('down',key,self.now,tuple(self.xy)))
        self.held.add(key)
        return self.unknown != ('down',key)

    def up(self,key):
        self.edges.append(('up',key,self.now,tuple(self.xy)))
        self.held.discard(key)
        return self.unknown != ('up',key)

    def turn(self,dx,dy,**kwargs):
        self.edges.append(('turn',dx,self.now,tuple(self.xy)))
        self.heading = (self.heading-dx/15.)%360.
        return self.unknown != ('turn',None)

    def advance(self,seconds):
        end = self.now+seconds
        while self.now < end-1e-10:
            limit = self.r.flight._forward_hold_limit
            wall = limit[1]-1000. if limit else math.inf
            until = max(self.now,min(end,wall))
            if 'w' in self.held:
                for i,d in enumerate(unit(self.heading)):
                    self.xy[i] += (until-self.now)*8.*d
            self.now = until
            with self.r.flight._lock:
                self.r.flight._verify_locked()
            if until == self.now and limit and self.r.flight._forward_hold_limit == limit and until < end:
                raise AssertionError('截止没有释放临时 W')

    def capture(self,now):
        self.advance(.05)
        self.on_frame()
        self.seq += 1
        frame = object()
        self.metadata[id(frame)] = NS(timestamp=self.now,sequence=self.seq)
        return frame,self.now

    def locate(self,frame,captured_at,*,prior=None,search_radius=None):
        self.searches.append(search_radius == 60.*self.r.units)
        return Fix(tuple(self.xy),.1,captured_at,accepted=not self.miss(self.seq))

    def arrow(self,frame):
        return ArrowReading(None,reason='score',raw_heading=250.) if self.no_heading(self.seq) else ArrowReading(self.heading,sigma_deg=1.)

    def halt(self):
        self.r.act.release()
        self.r.est.on_hold(False,self.now)

    def map_pair(self, label, deadline, checkpoint):
        points = []
        for _ in range(2):
            self.advance(.25)
            checkpoint()
            points.append(NS(verified=True, context=self.r._context, source='bigmap_player_marker',
                             frame_id=str(self.now), captured_at=self.now, position=Point(*self.xy)))
        return points[0], .1, points[1], .1

    def resume(self):
        self.r.guard.reset()
        self.r._resumed_at = self.now
        self.r._rejoin_base = None

    def run(self):
        self.searches = []
        perform(self.r,self.base,'current_arrow_missing')
        return self.r.auto_report['stopped_recovery']['attempts'][-1]

    def forward_starts(self):
        """从物理 W 记录中扣除有成对回执的 0.12 秒刹车，返回实际前飞次数。"""
        downs = [edge[2] for edge in self.edges if edge[:2] == ('down','w')]
        ups = [edge[2] for edge in self.edges if edge[:2] == ('up','w')]
        for attempt in self.r.auto_report.get('stopped_recovery', {}).get('attempts', []):
            for brake in attempt.get('brakes', []):
                self.test.assertEqual((brake['key'], brake['state']), ('W', 'released'))
                self.test.assertIn(brake['send_at'], downs)
                downs.remove(brake['send_at'])
                self.test.assertTrue(any(abs(t-brake['release_receipt_at']) < 1e-6 for t in ups))
                self.test.assertAlmostEqual(brake['release_receipt_at']-brake['send_at'], .12)
        return len(downs)


class OrdinaryRejoinTests(unittest.TestCase):
    def cruise_tick(self,rig,seconds,*,accepted,position=True):
        r=rig.r
        rig.advance(seconds)
        rig.seq+=1
        r.guard.update(rig.now,'world','airborne')
        r._control_frame_stamp=rig.now
        r._tick_arrow=(ArrowReading(rig.heading,sigma_deg=1.) if accepted else
                       ArrowReading(None,reason='score',score=.2714,raw_heading=337.48))
        if accepted:
            r.est.observe_arrow(r._tick_arrow,rig.now)
        if position:
            r.est.observe_fix(Fix(tuple(rig.xy),.1,rig.now,accepted=True),source='sift')
            r._raw_fixes.append((rig.now,tuple(rig.xy)))
            r._rejoin_base=replace(rig.base,stamp=rig.now,xy=tuple(rig.xy),world_stamp=rig.now,
                frame_id=rig.seq,frame_seq=rig.seq,token=source_token(r),
                heading=rig.heading if accepted else None,heading_sigma=1. if accepted else None)
        st=r.est.state(rig.now)
        if not accepted:
            # 原导航会根据镜头估计提出纠偏；拒读帧必须抑制这次新鼠移。
            st=replace(st,camera_yaw=20.)
        cmd=r._safety(rig.now,st,r._decide(rig.now,st))
        r._actuate(rig.now,st,cmd)
        return cmd

    def test_isolated_arrow_rejections_preserve_existing_w_without_rejoin_or_yaw(self):
        rig=OrdinaryRig(self);r=rig.r
        r._request_stopped_rejoin=Mock(wraps=r._request_stopped_rejoin)
        for _ in range(3):
            self.cruise_tick(rig,.1,accepted=True)
            arrow_at=r.est.state(rig.now).arrow_captured_at
            before=len(rig.edges)
            cmd=self.cruise_tick(rig,.1,accepted=False)
            self.assertTrue(cmd.hold and cmd.continue_only)
            self.assertFalse(cmd.brake or cmd.request or cmd.yaw_pixels)
            self.assertEqual(rig.edges[before:],[])
            self.assertEqual(r.est.state(rig.now).arrow_captured_at,arrow_at)
            self.cruise_tick(rig,.1,accepted=True)
        r._request_stopped_rejoin.assert_not_called()
        self.assertEqual(rig.held,{'w'})
        self.assertEqual(sum(e[:2]==('down','w') for e in rig.edges),1)
        self.assertFalse(any(e[:2]==('down','s') for e in rig.edges))
        self.assertNotIn('stopped_recovery',r.auto_report)

    def test_arrow_and_position_expiry_rejoins_once_then_tolerates_one_miss(self):
        rig=OrdinaryRig(self);r=rig.r;rig.searches=[]
        r._request_stopped_rejoin=Mock(wraps=r._request_stopped_rejoin)
        self.cruise_tick(rig,.05,accepted=True)
        arrow_at=r.est.state(rig.now).arrow_captured_at
        until=max(arrow_at+r.brain.ARROW_MAX_AGE,r.est.state(rig.now).last_fix_at+2.5)
        while rig.now+.1 < until:
            cmd=self.cruise_tick(rig,.1,accepted=False,position=False)
            self.assertFalse(cmd.request or cmd.brake)
        cmd=self.cruise_tick(rig,until-rig.now+.001,accepted=False,position=False)
        self.assertEqual(cmd.request,'stopped_rejoin')
        self.assertFalse(rig.held)
        r._request_stopped_rejoin.assert_called_once()
        r._request(cmd)
        self.assertEqual(len(r.auto_report['stopped_recovery']['attempts']),1)
        self.cruise_tick(rig,.05,accepted=True)
        self.assertTrue(r.act.holding)
        cmd=self.cruise_tick(rig,.1,accepted=False)
        self.assertFalse(cmd.request or cmd.brake or cmd.yaw_pixels)
        self.cruise_tick(rig,.1,accepted=True)
        self.assertTrue(r.act.holding)
        r._request_stopped_rejoin.assert_called_once()
        self.assertEqual(rig.forward_starts(),2)
        self.assertEqual(len(r.auto_report['stopped_recovery']['attempts']),1)

    def test_auto_stops_before_dispatch_but_explicit_smooth_and_recorded_are_preserved(self):
        for seconds in (2.,-2.):
            f=nav.AAContinuityTests();f.setUp();r=f.runner
            r._terrain_alt = r._deferred_takeoff_climb = None
            r.experiment_selection=experiment_registry.selection({})
            r.route[1]['altitude_seconds']=seconds
            f.fix(.77);f.fix(.97)
            cmd=r._decide(1.,f.sample(1.))
            self.assertFalse(cmd.hold)
            self.assertEqual(r.brain.cursor,1)
            self.assertIsNone(r._vertical_offer)
            self.assertEqual(r._vertical_fallback,(1,'ordinary_auto_stopped'))
            record=f.stopped_action(seconds=seconds,after=1.+abs(seconds))
            self.assertEqual((record['requested_mode'],record['actual_mode']),('smooth','stopped'))
            self.assertEqual(record['actual_hold_seconds'],abs(seconds))
            r.act.start_vertical.assert_not_called()
        for mode in ('explicit','recorded','off'):
            f=nav.AAContinuityTests();f.setUp();r=f.runner
            r.experiment_selection=experiment_registry.selection({})
            if mode=='explicit':r.route[1]['altitude_mode']='smooth'
            if mode=='recorded':r.task._patrol_recorded_path=True
            if mode=='off':r.experiment_selection['ordinary_altitude']='legacy'
            self.assertIsNone(r._stationary_reason(1))

    def test_native_owner_returns_ready_with_original_cursor_and_zero_velocity(self):
        rig=OrdinaryRig(self)
        r=rig.r;legs=dict(r.brain._leg_start);cursor=r.brain.cursor
        r.brain._endpoint_deadline=rig.now+100.
        row=rig.run()
        self.assertEqual(r.brain._endpoint_deadline,120.)
        self.assertEqual(row['state'],'ready')
        self.assertFalse(rig.held or r.act.holding or r.act.cancelled())
        self.assertEqual((r.brain.cursor,r.brain._leg_start),(cursor,legs))
        self.assertEqual(r.brain.passed,[])
        self.assertEqual(r.task._patrol_altitude_done,set())
        self.assertEqual([x[:2] for x in rig.edges],[('down','w'),('up','w'),('down','w'),('up','w')])
        self.assertEqual(rig.forward_starts(),1)
        self.assertLess(r._rejoin_ready['until'],rig.now+8.)
        self.assertEqual(r.est.state(rig.now).velocity,(0.,0.))
        r._halt.assert_called_once();r._resume.assert_called_once()
        self.assertFalse(r._decide(rig.now,r.est.state(rig.now)).hold)
        # 新 epoch 的当前箭头/原生位置才启动；旧 ready 不代表已 resumed。
        rig.advance(.05)
        r.guard.update(rig.now,'world','airborne');r._control_frame_stamp=rig.now
        r._tick_arrow=ArrowReading(0.,sigma_deg=1.)
        r._rejoin_base=replace(rig.base,stamp=rig.now,world_stamp=rig.now,frame_id=20,frame_seq=20,token=source_token(r))
        r.est.observe_arrow(r._tick_arrow,rig.now)
        st=r.est.state(rig.now)
        cmd=r._decide(rig.now,st)
        self.assertEqual(cmd.reason,'rejoin_fresh_start')
        r._actuate(rig.now,st,cmd)
        self.assertTrue(r.act.holding)
        self.assertEqual(rig.forward_starts(),2)
        self.assertIsNone(r._rejoin_ready)
        self.assertEqual(row['state'],'ready')  # 不能以派发回执冒充实测运动成功。

    def test_heading_only_waits_locally_and_moderate_offset_uses_original_flight(self):
        rig=OrdinaryRig(self,heading=36.,offset=11.)
        rig.no_heading=lambda seq: seq<8
        row=rig.run()
        self.assertTrue(any(e[0]=='turn' for e in rig.edges))
        self.assertFalse(any(rig.searches))
        self.assertTrue(any(e[:2]==('down','w') for e in rig.edges[1:]))
        self.assertFalse(rig.held)
        self.assertEqual(rig.forward_starts(),2)
        self.assertEqual(len(row['brakes']),2)
        self.assertGreaterEqual(row['frame_seq'],row['brakes'][-1]['frame_seq']+2)
        self.assertGreater(row['ready_at'],row['brakes'][-1]['release_receipt_at'])
        self.assertLessEqual(abs(rig.xy[1])+.1,8.)
        self.assertEqual(row['state'],'ready')
        self.assertEqual(rig.r.brain.cursor,1)
        self.assertFalse(rig.r.brain.passed)

    def test_position_misses_expand_and_heading_misses_do_not(self):
        rig=OrdinaryRig(self)
        rig.miss=lambda seq:seq<=4
        row=rig.run()
        self.assertEqual(rig.searches[:4],[False,False,False,True])
        self.assertEqual(row['state'],'ready')

    def test_rejoin_localizer_obeys_production_signature_and_bounded_frozen_search(self):
        rig=OrdinaryRig(self)
        rig.miss=lambda seq:seq<=4
        row=rig.run()
        calls=rig.r.localizer.locate.call_args_list
        self.assertEqual(row['state'],'ready')
        self.assertEqual([call.kwargs['search_radius'] for call in calls[:4]],[30.,30.,30.,60.])
        self.assertTrue(all(call.kwargs['prior']==rig.base.xy for call in calls))
        self.assertTrue(all(call.kwargs['search_radius'] in (30.,60.) for call in calls))
        self.assertTrue(all(len(call.args)==2 for call in calls))
        # 这是生产类的 autospec，恢复旧错误关键字会在整个夹具中立即失败。
        with self.assertRaises(TypeError):
            rig.r.localizer.locate(object(),rig.now,prior=rig.base.xy,radius=30.)

    def test_cancelled_or_unknown_release_cannot_reacquire(self):
        for cause in ('cancelled','up'):
            with self.subTest(cause=cause):
                rig=OrdinaryRig(self)
                if cause=='cancelled':rig.r.flight._cancel.set()
                else:rig.unknown=('up','w')
                with self.assertRaises(Exception):rig.run()
                self.assertFalse(any(e[:2] in (('down','s'),('turn',0)) for e in rig.edges))
                self.assertEqual(sum(e[:2]==('down','w') for e in rig.edges),1)
                self.assertTrue(rig.r.act.cancelled())
                rig.unknown=None

    def test_temporary_w_expiry_releases_without_resubmission_or_cancel_reset(self):
        rig=OrdinaryRig(self,offset=11.)
        blocked=[]
        def delay():
            if 'w' in rig.held:
                wall=rig.r.flight._forward_hold_limit[1]-1000.
                rig.advance(wall-rig.now+.01)
                blocked.append(wall)
        rig.on_frame=delay
        with self.assertRaises(NavigationError):rig.run()
        self.assertTrue(blocked)
        self.assertFalse(rig.held)
        self.assertEqual(rig.forward_starts(),2)
        self.assertAlmostEqual([e[2] for e in rig.edges if e[:2]==('up','w')][-1],blocked[0])
        self.assertFalse(rig.r.act.cancelled())
        self.assertEqual(rig.r.auto_report['stopped_recovery']['attempts'][0]['state'],'failed')

    def test_one_frame_duplicate_context_and_unknown_turn_never_restart(self):
        for cause in ('one','duplicate','context','turn'):
            with self.subTest(cause=cause):
                rig=OrdinaryRig(self,heading=36.,offset=11. if cause=='turn' else 0.)
                if cause != 'one':
                    rig.r.strategy = '大地图+小地图'
                if cause=='one':rig.miss=lambda seq:seq>2
                if cause=='duplicate':rig.on_frame=lambda:setattr(rig,'seq',1)
                if cause=='context':rig.on_frame=lambda:setattr(rig.r.task,'_wasd_context',('other',))
                if cause=='turn':rig.unknown=('turn',None)
                with self.assertRaises(Exception):rig.run()
                self.assertEqual(rig.forward_starts(),1)
                self.assertFalse(rig.held)
                if cause != 'one':
                    rig.r.task._patrol_position_reanchor_pair.assert_not_called()

    def test_missing_evidence_can_reanchor_without_guessing_heading_or_walking(self):
        for missing in ('position','heading'):
            with self.subTest(missing=missing):
                rig = OrdinaryRig(self)
                rig.r.strategy = '大地图+小地图'
                rig.r.flight.hold = Mock(side_effect=AssertionError('缺证据时不能盲飞'))
                if missing == 'position':
                    rig.miss = lambda seq: True
                else:
                    rig.no_heading = lambda seq: True
                row = rig.run()
                self.assertEqual(row['state'],'bigmap_anchored')
                rig.r.task._patrol_position_reanchor_pair.assert_called_once()
                rig.r.flight.hold.assert_not_called()
                self.assertEqual(rig.forward_starts(), 1)
                self.assertIsNone(rig.r.est.state(rig.now).arrow_heading)
                self.assertEqual(rig.r.auto_report['stopped_recovery']['last_resume'], (1,10.))
                self.assertTrue(rig.r._rejoin_ready['needs_align'])
                self.assertFalse(rig.r._decide(rig.now,rig.r.est.state(rig.now)).hold)
                self.assertFalse(rig.r.brain.passed)

    def test_late_reanchor_does_not_resume(self):
        rig = OrdinaryRig(self)
        rig.r.strategy = '大地图+小地图'
        rig.no_heading = lambda seq: True
        def late_pair(*args):
            result = rig.map_pair(*args)
            rig.advance(8.)
            return result
        rig.r.task._patrol_position_reanchor_pair.side_effect = late_pair
        rig.r.est.observe_anchor = Mock(wraps=rig.r.est.observe_anchor)
        with self.assertRaisesRegex(NavigationError,'原截止'):
            rig.run()
        self.assertEqual(rig.forward_starts(),1)
        self.assertIsNone(rig.r._rejoin_ready)
        rig.r.est.observe_anchor.assert_not_called()
        rig.r._resume.assert_not_called()
        self.assertEqual(rig.r.auto_report['stopped_recovery']['attempts'][-1]['state'],'failed')

    def test_brake_cannot_use_a_replacement_w_release(self):
        rig = OrdinaryRig(self)
        r = rig.r
        def replace_brake(seconds):
            if seconds > .1 and r.act.holding:
                rig.advance(.05)
                r.act.release()
                self.assertTrue(r.act.hold(rig.now))
                rig.advance(seconds-.05)
                r.act.release()
            else:
                rig.advance(seconds)
        r.clock.sleep = replace_brake
        with self.assertRaisesRegex(NavigationError,'松键缺少原执行器确认'):
            rig.run()
        self.assertFalse(rig.held)
        self.assertFalse(r.brain.passed)
        r.task._patrol_position_reanchor_pair.assert_not_called()

    def test_global_and_endpoint_cutoffs_bound_search_without_new_w(self):
        for kind in ('global','endpoint'):
            with self.subTest(kind=kind):
                rig=OrdinaryRig(self)
                until=rig.now+.4
                if kind=='global':rig.r.task._patrol_deadline=until
                else:rig.r.brain._endpoint_deadline=until
                rig.miss=lambda seq:True
                with self.assertRaises(NavigationError):rig.run()
                row=rig.r.auto_report['stopped_recovery']['attempts'][0]
                self.assertEqual(row['until'],until)
                self.assertFalse(rig.held)
                self.assertEqual(rig.forward_starts(),1)
                self.assertLessEqual(rig.now,until+.1)

    def test_request_and_report_delay_spend_original_recovery_budget(self):
        rig=OrdinaryRig(self);r=rig.r
        cmd=r._request_stopped_rejoin(rig.now,'current_arrow_missing')
        self.assertEqual(cmd.request,'stopped_rejoin')
        rig.halt()
        rig.advance(8.01)
        with self.assertRaises(NavigationError):r._request(cmd)
        self.assertEqual(sum(e[:2]==('down','w') for e in rig.edges),1)
        self.assertFalse(any(e[:2]==('down','s') for e in rig.edges))
        self.assertIsNone(r._rejoin_ready)

    def test_partial_vertical_is_never_replayed_or_completed(self):
        rig=OrdinaryRig(self)
        rig.r._vertical_interrupted=True
        with self.assertRaises(Exception):rig.run()
        self.assertFalse(rig.r.task._patrol_altitude_done or rig.r.brain.passed)
        self.assertEqual([e[:2] for e in rig.edges],[('down','w')])

    def test_ready_does_not_extend_budget_or_admit_stale_source_during_dispatch(self):
        rig=OrdinaryRig(self);r=rig.r
        rig.run()
        ready=r._rejoin_ready
        rig.advance(.05)
        r.guard.update(rig.now,'world','airborne');r._control_frame_stamp=rig.now
        r._tick_arrow=ArrowReading(0.,sigma_deg=1.)
        r.est.observe_arrow(r._tick_arrow,rig.now)
        r._rejoin_base=replace(rig.base,stamp=rig.now,world_stamp=rig.now,token=source_token(r))
        st=r.est.state(rig.now)
        cmd=r._decide(rig.now,st)
        self.assertTrue(cmd.hold)
        r._rejoin_base=replace(r._rejoin_base,token=('old',))
        r._actuate(rig.now,st,cmd)
        self.assertFalse(r.act.holding)
        self.assertIs(r._rejoin_ready,ready)
        rig.advance(ready['until']-rig.now)
        with self.assertRaises(NavigationError):r._decide(rig.now,r.est.state(rig.now))
        self.assertEqual(rig.forward_starts(),1)

    def test_same_capture_identity_is_required_for_recovery_prior(self):
        from src.autopilot.runner import AutopilotPatrolRunner
        rig=OrdinaryRig(self);r=rig.r
        r._shadow=None
        r._rejoin_sources={rig.now:(rig.seq,ArrowReading(0.,sigma_deg=1.),rig.now,source_token(r))}
        r._rejoin_base=None
        fix=Fix(tuple(rig.xy),.1,rig.now,accepted=True)
        with patch.object(AutopilotPatrolRunner,'_on_fix',return_value=True):
            r._on_fix(replace(fix,captured_at=rig.now-.01))
            self.assertIsNone(r._rejoin_base)
            r._on_fix(replace(fix,backend='sift_scale_guarded'))
            self.assertIsNone(r._rejoin_base)
            r._on_fix(fix)
        self.assertEqual(r._rejoin_base.frame_id,rig.seq)
        self.assertEqual(r._rejoin_base.stamp,fix.captured_at)
        r._tick_arrow=ArrowReading(None,reason='score',raw_heading=210.)
        # 定位线程保留了近期原生样本，控制帧的融合定位和箭头均已失效。
        cmd=r._decide(rig.now,replace(r.est.state(rig.now),last_fix_at=None))
        self.assertEqual(cmd.request,'stopped_rejoin')
        self.assertFalse(cmd.hold)
        self.assertEqual(r.brain.cursor,1)

    def test_shared_ready_only_ground_never_sends_s_or_final_w(self):
        rig=RejoinRig(phase='ground');self.addCleanup(rig.close)
        result=rejoin_route(rig.plan,rig.progress,rig.old_owner,rig,rig.base,rig.latest,
            phase='ground',next_action=0,cutoff=rig.cutoff,units=1.,record=rig.record,
            clock=rig.clock,wait=rig.advance,watch=False,owner_factory=Owner,ready_without_w=True)
        self.assertIsNone(result.owner)
        self.assertEqual(rig.record['state'],'ready')
        self.assertEqual(rig.device.events,[('down','W'),('up','W')])


if __name__=='__main__':
    unittest.main()
