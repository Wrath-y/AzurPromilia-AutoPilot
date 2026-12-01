"""升降与短窗续航，用假时钟、现有 AA Brain 和合成证据，不发输入。"""
from collections import deque
from base64 import b64decode
from dataclasses import replace
import json
import math
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.autopilot.aa_brain import AABrain
from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.actuator import Actuator
from src.autopilot.arrow import ArrowReading
from src.autopilot.brain import BrainConfig, Command, Waypoint
from src.autopilot.estimator import NavState
from src.autopilot.guidance import GuidanceConfig
from src.autopilot.pipeline import GuardState
from src.autopilot.runner import AutopilotPatrolRunner
from src.interaction.flight import VerticalHoldReceipt
from src.map.wasd_navigation import NavigationError


class Clock:
    t = 0.

    def perf_counter(self):
        return self.t

    def monotonic(self):
        return self.t+10.


class AAContinuityTests(unittest.TestCase):
    def setUp(self):
        r = self.runner = AAPatrolRunner.__new__(AAPatrolRunner)
        r.clock = Clock()
        r.units = 1.
        r.bcfg = BrainConfig(units=1., cruise_speed=8.)
        r.gcfg = GuidanceConfig(units=1.)
        self.route = [Waypoint(0, 0, 3, point_id='tp'), Waypoint(40, 0, 5, point_id='climb', has_action=True),
                      Waypoint(110, 0, 5, point_id='next'), Waypoint(170, 0, 5, point_id='final', final=True)]
        r.brain = AABrain(self.route, r.bcfg, r.gcfg, start_cursor=1)
        r.brain.phase = 'cruise'
        r.route = [dict(point_id=w.point_id, altitude_seconds=2. if w.has_action else 0) for w in self.route]
        r.leading_ground = 0
        r._unstick = None
        r._vertical_queue = deque()
        r._deferred_passes = deque()
        r._raw_fixes = []
        r.recovery_enabled = r.settled_course_enabled = False
        r.speed = 8.
        r._vertical = r._vertical_offer = r._blind = r._blind_anchor = r._altitude_resume = None
        r._vertical_fallback = r._altitude_resume_diagnostics = None
        r._vertical_attempted = set()
        r._vertical_sequence = 0
        r._check_context = Mock()
        r._event = Mock()
        r.task = SimpleNamespace(_patrol_altitude_done=set())
        r.controller = SimpleNamespace(safe_leg=Mock(return_value=True), clearance=Mock(return_value=1000.))
        r.guard = GuardState(clock=r.clock)
        r.flight = SimpleNamespace(forward_key='w', MAX_VERTICAL_HOLD_SECONDS=3., MAX_ROUTE_VERTICAL_HOLD_SECONDS=15.,
                                   release_all=Mock(), vertical_hold_snapshot=Mock(return_value=None),
                                   limit_forward_hold_until=Mock(return_value=True), clear_forward_hold_limit=Mock(return_value=True))
        r.act = SimpleNamespace(holding=True, start_vertical=Mock(), cancelled=Mock(return_value=False), stats={'holds': 1})
        r.auto_report = dict(route_id='test', stats=dict(actions=0))
        r.report = {}
        r.est = SimpleNamespace(recent_fixes=[], bridge_quality=Mock(), heading=SimpleNamespace(hold_since=None))
        self.state = NavState(t=1., position=(39., 0.), velocity=(8., 0.), position_sigma=1., speed=8.,
            camera_yaw=0., camera_sigma=2., character_heading=0., character_sigma=2., turn_rate=40.,
            speed_gain=1., pixels_per_degree=12., holding=True, last_fix_at=.97, steady=True,
            hold_seconds=1., arrow_heading=0., arrow_sigma=3., arrow_captured_at=.98)

    def fix(self, t, *, xy=(39., 0.), source='sift', **extra):
        self.runner.est.recent_fixes.append(dict(source=source, captured_at=t, position=xy, sigma=1., **extra))

    def sample(self, now, **changes):
        r = self.runner
        r.clock.t = now
        r._control_frame_stamp = now-.01
        r.guard.update(now-.01, 'world', 'airborne')
        r._tick_arrow = ArrowReading(changes.get('arrow_heading', 0.), score=.98, margin=.1)
        return replace(self.state, t=now, arrow_captured_at=r._control_frame_stamp, **changes)

    def receipt(self, **overrides):
        fields = dict(action_token=1, direction_epoch=2, direction='ascend', key='space',
            requested_seconds=2., registered_at=10., admission_deadline=10.1, dispatch_started_at=10.,
            pressed_at=10.01, deadline=12.01, status='active', down_confirmed=True, vertical_owned=True,
            sampled_at=10.02)
        return VerticalHoldReceipt(**(fields | overrides))

    def control(self, t, st):
        r = self.runner
        cmd = r._safety(t, st, r._decide(t, st))
        if r._vertical_queue and r._vertical is None:
            r._start_vertical(t, st, cmd)
        return cmd

    def start(self):
        r = self.runner
        self.fix(.77); self.fix(.97)
        st = self.sample(1., steady=False, camera_yaw=4.)
        r.act.start_vertical.return_value = self.receipt()
        cmd = self.control(1., st)
        self.assertTrue(cmd.hold and cmd.continue_only and cmd.yaw_pixels)
        self.assertEqual((r.brain.cursor,r.brain.passed,r.task._patrol_altitude_done),(2,[],set()))
        self.assertEqual(r._vertical['proof'], .97)
        return r

    def test_vertical_start_only_with_two_native_fixes_and_safe_outgoing_leg(self):
        r = self.runner
        self.fix(.77, source='sift_scale_guarded'); self.fix(.97)
        st = self.sample(1.)
        self.assertEqual(r._can_start_vertical(1., st)[1], 'arrival_not_verified')
        self.fix(.76, reset=True)
        self.assertEqual(r._can_start_vertical(1., st)[1], 'arrival_not_verified')
        self.fix(.78)
        r.controller.safe_leg.return_value = False
        self.assertEqual(r._can_start_vertical(1., st)[1], 'no_stopping_room')
        r.controller.safe_leg.return_value = True
        self.assertIsNotNone(r._can_start_vertical(1., st)[0])
        r.route[1]['altitude_seconds'] = 3.01
        self.assertEqual(r._can_start_vertical(1., st)[1], 'duration_not_eligible')

    def test_auto_three_seconds_dispatches_in_motion_in_both_directions(self):
        for seconds, direction in ((3., 'ascend'), (-3., 'descend')):
            with self.subTest(seconds=seconds):
                self.setUp(); r=self.runner
                r.route[1]['altitude_seconds'] = seconds
                self.fix(.77); self.fix(.97)
                r.act.start_vertical.return_value = self.receipt(direction=direction,key='space' if seconds>0 else 'ctrl',
                    requested_seconds=3.,deadline=14.)
                self.control(1., self.sample(1.,steady=False))
                self.assertEqual(r.act.start_vertical.call_args.args[:2], (direction, 3.))
                self.assertEqual(r.report['altitude_actions'][0]['actual_mode'],'smooth')

    def test_after_its_actual_release_world_frame_finishes_once_without_stopping_w(self):
        r = self.start()
        for i in range(1,13):
            t=1.+i*.2;pos=(39.+8.*(t-1.),0.)
            self.fix(t-.03,xy=pos)
            receipt = self.receipt(deadline=13.,sampled_at=t+10.)
            if t>=3.:
                receipt=replace(receipt,status='ended',vertical_owned=False,reason='deadline_expired',
                    released_at=13.01,held_seconds=2.01,late_seconds=.01,release_confirmed=True)
            r.flight.vertical_hold_snapshot.return_value=receipt
            self.control(t,self.sample(t,position=pos,last_fix_at=t-.03))
            if t<=3.:self.assertFalse(r.brain.passed)
        self.assertEqual(r.task._patrol_altitude_done,{1});self.assertEqual(r.brain.cursor,2)
        self.assertEqual([p['captured_at'] for p in r.brain.passed],[.97])
        self.assertEqual([e['cursor'] for e in r.brain.events if e['event']=='waypoint_passed'],[1])
        self.assertEqual(r.report['altitude_actions'][0]['actual_hold_seconds'],2.01)
        r.flight.release_all.assert_not_called();r.act.start_vertical.assert_called_once()

    def test_pending_overlapping_action_cannot_publish_or_replay_on_interruption(self):
        r=self.runner;r.brain.route[2]=replace(r.brain.route[2],x=41.,has_action=True)
        r.route[2].update(altitude_seconds=-.3,altitude_mode='smooth')
        self.start();r.flight.vertical_hold_snapshot.return_value=self.receipt()
        self.fix(1.01,xy=(40.,0.));self.control(1.1,self.sample(1.1,last_fix_at=1.01))
        self.assertEqual(r.brain.cursor,2)
        self.fix(1.19,xy=(40.5,0.));self.control(1.2,self.sample(1.2,last_fix_at=1.19))
        self.assertEqual(r.brain.cursor,3);self.assertFalse(r.brain.passed)
        self.assertEqual([e['cursor'] for e in r.brain.events if e['event']=='waypoint_position_verified'],[1,2])
        self.assertFalse(any(e['event']=='waypoint_passed' for e in r.brain.events))
        self.assertEqual([a['status'] for a in r.report['altitude_actions']],['started','queued'])
        r.flight.vertical_hold_snapshot.return_value=self.receipt(status='ended',reason='stopped',vertical_owned=False,
            released_at=11.22,held_seconds=.21,release_confirmed=True)
        with self.assertRaises(NavigationError):self.control(1.25,self.sample(1.25,last_fix_at=1.19))
        self.assertEqual([a['status'] for a in r.report['altitude_actions']],['interrupted','not_dispatched'])
        self.assertFalse(r.task._patrol_altitude_done);self.assertFalse(r.brain.passed)
        r.act.start_vertical.assert_called_once()

    def test_partial_action_hard_stop_no_pass_or_reschedule(self):
        r=self.start()
        r.flight.vertical_hold_snapshot.return_value=self.receipt(status='ended',reason='stopped',
            vertical_owned=False,released_at=10.5,held_seconds=.49,release_confirmed=True)
        with self.assertRaisesRegex(NavigationError,'不重复执行'):self.control(1.1,self.sample(1.1))
        self.assertFalse(r.brain.passed);self.assertFalse(r.task._patrol_altitude_done)
        self.assertEqual(r.report['altitude_actions'][0]['status'],'interrupted')
        r.act.start_vertical.assert_called_once();r.flight.release_all.assert_called_once()

    def test_unissued_stops_and_disabled_keeps_old_stop(self):
        r=self.runner;self.fix(.77);self.fix(.97)
        r.act.start_vertical.return_value=None
        with self.assertRaisesRegex(NavigationError,'未派发'):self.control(1., self.sample(1.))
        self.assertFalse(r.brain.passed);self.assertFalse(r.task._patrol_altitude_done)
        self.setUp();r=self.runner;r.route[1]['altitude_mode']='stop'
        self.assertFalse(r._decide(1.,self.sample(1.)).hold);r.act.start_vertical.assert_not_called()

    def stopped_action(self, *, seconds, after=10.):
        r = self.runner
        r.route[1]['altitude_seconds'] = seconds
        r._halt = r._resume = Mock()
        r.est.state = Mock(return_value=self.state)
        r.est.hold_in_place = Mock()

        def altitude(entry, index, _position):
            self.assertEqual(entry['altitude_seconds'], seconds)
            r.clock.t = after
            r.report.setdefault('altitude_actions', []).append(dict(
                waypoint_index=index, altitude_seconds=seconds, status='completed',
                actual_hold_seconds=abs(seconds), hold_receipt=dict(pressed_at=20., release_confirmed=True)))

        r.task._patrol_waypoint_altitude = Mock(side_effect=altitude)
        r._action()
        return r.report['altitude_actions'][-1]

    def test_long_actions_keep_stopped_mode_and_original_duration_in_report(self):
        for seconds in (3.1, -3.1, 5., 10.):
            with self.subTest(seconds=seconds):
                self.setUp()
                r = self.runner
                self.fix(.77); self.fix(.97)
                r.route[1]['altitude_seconds'] = seconds
                self.assertFalse(r._decide(1., self.sample(1.)).hold)
                record = self.stopped_action(seconds=seconds, after=1.+abs(seconds))
                self.assertEqual((record['altitude_seconds'], record['actual_mode']), (seconds, 'stopped'))
                self.assertEqual(record['fallback_reason'], 'duration_not_eligible')
                self.assertEqual(record['smooth_max_seconds'], 15.)
                self.assertEqual(record['actual_hold_seconds'], abs(seconds))
                self.assertIn('保留原停车动作时长', record['mode_reason'])
                r.act.start_vertical.assert_not_called()
                r.est.hold_in_place.assert_called_once_with(1., 1.+abs(seconds))

    def test_failed_resume_collects_bounded_lossless_original_rois_without_renewal(self):
        r = self.runner
        self.stopped_action(seconds=10.)
        r.task._patrol_failure_evidence = object()
        r.task._patrol_freeze_failure = Mock()
        r.cursor = r.brain.cursor
        r._shadow = None
        r.task.metadata_for_frame = Mock()
        frame = np.arange(1080*1920*3, dtype=np.uint8).reshape(1080, 1920, 3)
        rejected = ArrowReading(None, score=.7321, margin=.06, raw_heading=14., reason='score')
        r.reader = Mock()

        def recognize(_runner, original, _stamp):
            self.assertIs(original, frame)
            r._tick_arrow = rejected

        with patch.object(AutopilotPatrolRunner, '_perceive', autospec=True, side_effect=recognize) as normal:
            for number, stamp in enumerate((9.99, 10., 10.01, 10.01, 10.3, 10.5, 11.9, 12., 12.2, 19.9)):
                r.task.metadata_for_frame.return_value = SimpleNamespace(timestamp=stamp, sequence=number)
                r._perceive(frame, stamp)
        self.assertEqual(normal.call_count, 10)
        r.reader.read_frame.assert_not_called()
        self.assertEqual(r.task.metadata_for_frame.call_count, 3)
        self.assertNotIn('altitude_resume_failure', r.auto_report)
        last_real = replace(self.state, arrow_captured_at=9.99, holding=False)
        self.assertIsNone(r.brain._raw_heading(10.03, last_real))
        self.assertEqual(last_real.arrow_captured_at, 9.99)
        r._note_altitude_resume(19.91, 'waiting_fresh_arrow')
        original = frame.copy()
        frame.fill(0)  # 模拟捕获缓冲已复用；已采小片必须独立保存。
        r._freeze('NavigationError: 游戏失去前台')
        saved = r.auto_report['altitude_resume_failure']
        self.assertEqual(saved['termination'], 'foreground_lost')
        self.assertEqual(saved['rejections'], {'score': 7})
        self.assertEqual(saved['accepted'], 0)
        self.assertEqual(saved['last_read']['score'], .7321)
        self.assertEqual(saved['stage'], 'waiting_fresh_arrow')
        self.assertEqual([s['captured_at'] for s in saved['samples']], [10.01, 10.5, 12.])
        self.assertEqual([s['frame_sequence'] for s in saved['samples']], [2, 5, 7])
        for sample in saved['samples']:
            roi = sample['roi']
            x0, y0, x1, y1 = roi['bbox_xyxy']
            self.assertLessEqual(max(x1-x0, y1-y0), 64)
            self.assertEqual(roi['encoding'], 'base64_raw_bgr8')
            self.assertEqual(b64decode(roi['data']), original[y0:y1, x0:x1].tobytes())
        json.dumps(saved, allow_nan=False)
        r.task._patrol_freeze_failure.assert_called_once_with('NavigationError: 游戏失去前台', cursor=r.cursor)
        r._freeze('later failure must not overwrite the first diagnostic')
        self.assertIs(r.auto_report['altitude_resume_failure'], saved)

    def test_transit_acquires_pair_without_prebrake_or_aux_owned_w(self):
        r=self.runner;r.brain.route[1]=replace(r.brain.route[1],radius=3.)
        for t,x in [(1.,35.1),(1.2,36.7),(1.4,38.3),(1.6,39.9)]:
            self.fix(t-.02,xy=(x,0.));st=self.sample(t,position=(x,0.),last_fix_at=t-.02,steady=False)
            cmd=r._decide(t,st)
            self.assertTrue(cmd.hold and not cmd.brake);self.assertFalse(r.brain.passed)
            if t<1.6:self.assertIsNone(r._vertical_offer)
        self.assertEqual(r._vertical_offer['proof'],1.58)
        r.flight.limit_forward_hold_until.assert_not_called();r.act.start_vertical.assert_not_called()

    def test_stale_fix_cannot_extend_approach_or_dispatch(self):
        r=self.runner;self.fix(.98)
        r._decide(1.,self.sample(1.,last_fix_at=.98))
        self.assertFalse(r._decide(2.21,self.sample(2.21,last_fix_at=.98)).hold)
        self.assertIsNone(r._vertical_offer);self.assertEqual(r.brain.phase,'stopping')

    def adapter_ticks(self, perceive):
        # 只替换输入端点、采帧/状态来源与持久化；决定、安全包络、执行器和截止回执都是真实现。
        from src.interaction import flight
        r = self.runner; edges = []
        adapter = SimpleNamespace(send_key_down=lambda k, **kw: edges.append(('down',k,r.clock.t)) is None,
                                  send_key_up=lambda k: edges.append(('up',k,r.clock.t)) is None)
        r.task.executor = SimpleNamespace(interaction=adapter,paused=False,exit_event=threading.Event())
        r.task.enabled = True
        r.task.active_and_send_mouse_delta = Mock(return_value=True)
        for p in (patch.object(flight.time,'monotonic',r.clock.monotonic),patch.object(flight,'game_input_allowed',lambda _:True)):
            p.start(); self.addCleanup(p.stop)
        r.flight = flight.FlightController(r.task); self.addCleanup(r.flight.close)
        r.act = Actuator(r.task,r.flight,guard=r.guard.fresh_positive,strict=r.guard.fresh_positive,
                         clock=r.clock,input_allowed=lambda _:True,pointer_io=(lambda:[0,0,0],lambda _:True))
        r.est.heading=SimpleNamespace(holding=False,hold_since=None)
        def on_hold(owned,at):
            r.est.heading.holding=owned;r.est.heading.hold_since=at if owned else None
        r.est.on_hold=on_hold;r.est.on_mouse=r.est.advance=r.est.sync_camera_course=Mock()
        r._check=r._budget_cap=r._drain=r._collect=r._guard_check=r._sync_brain=r._publish=r._record=Mock(return_value=None)
        r._refresh_endpoint=Mock();r._raw_fixes=[];r._tick_index=0
        r.recovery_enabled=r.settled_course_enabled=False
        r._timed=lambda name,fn,*args:fn(*args);r._capture=lambda t:(object(),t-.01)
        r._perceive=perceive;r.auto_report.update(events=[],event_counts={});r.recorder=None
        del r._event
        return edges

    def test_post_altitude_proven_frame_requests_w_through_safety_and_real_adapter(self):
        r = self.runner
        self.stopped_action(seconds=.9)
        def perceive(_,stamp):
            r._tick_arrow=ArrowReading(0.,sigma_deg=3.)
            r.guard.update(stamp,'world','airborne')
            r.est.state=lambda now:replace(self.state,t=now,position=(40.,0.),arrow_captured_at=stamp,
                last_fix_at=stamp,holding=r.est.heading.holding,speed=0.,velocity=(0.,0.))
        edges=self.adapter_ticks(perceive)
        for t in [10.05,10.22]:
            r.clock.t=t;r._tick_control(t)
        self.assertEqual(r.brain.phase,'cruise');self.assertEqual(edges,[('down','w',10.22)])
        self.assertTrue(r.act.holding);self.assertEqual(r.auto_report['altitude_resume']['reason'],'forward_dispatched')
        r.clock.t=10.28;r._tick_control(r.clock.t)
        self.assertEqual(r.auto_report['altitude_resume']['reason'],'waiting_forward_motion')

    def test_post_altitude_misaligned_current_arrow_uses_bounded_pivot_not_cruise(self):
        r=self.runner;self.stopped_action(seconds=.9)
        def perceive(_,stamp):
            r._tick_arrow=ArrowReading(54.,sigma_deg=8.)
            r.guard.update(stamp,'world','airborne')
            r.est.state=lambda now:replace(self.state,t=now,position=(40.,0.),holding=r.est.heading.holding,
                arrow_heading=54.,arrow_sigma=8.,arrow_captured_at=stamp,last_fix_at=stamp,hold_seconds=0.,speed=0.)
        edges=self.adapter_ticks(perceive)
        r.clock.t=10.05;r._tick_control(10.05);self.assertFalse(edges)
        r.clock.t=10.22;r._tick_control(10.22)
        self.assertEqual(r.brain.phase,'pivot');self.assertIsNotNone(r.brain._alignment_deadline)
        self.assertEqual(edges,[('down','w',10.22)]);self.assertFalse(r.brain.passed)
        self.assertEqual(r.auto_report['altitude_resume']['reason'],'forward_dispatched')

    def test_post_altitude_real_envelope_denial_does_not_press_w(self):
        r=self.runner;self.stopped_action(seconds=.9)
        def perceive(_,stamp):
            r._tick_arrow=ArrowReading(0.,sigma_deg=3.);r.guard.update(stamp,'world','airborne')
            r.est.state=lambda now:replace(self.state,t=now,position=(40.,0.),holding=False,arrow_captured_at=stamp)
        edges=self.adapter_ticks(perceive)
        r.auto_report['stats']['envelope']=0;r.scheme_label='AA';r._skippable=lambda:False
        r.controller.safe_leg.return_value=False
        r.clock.t=10.05;r._tick_control(10.05)
        r.clock.t=10.22
        with self.assertRaisesRegex(NavigationError,'安全包络'):r._tick_control(10.22)
        self.assertEqual(edges,[]);self.assertFalse(r.act.holding)

    def test_missing_current_arrow_at_arrival_cannot_authorize_or_use_previous_heading(self):
        r=self.runner;self.fix(.77);self.fix(.97);st=self.sample(1.)
        r._tick_arrow=ArrowReading(None, reason='score')
        cmd=r._decide(1.,st)
        self.assertFalse(cmd.hold);self.assertEqual(r.brain.phase,'stopping')
        self.assertIsNone(r._vertical_offer);r.act.start_vertical.assert_not_called()

    def test_aux_watchdog_releases_on_stalled_arrow_evidence_despite_fresh_screen(self):
        import time
        r=self.runner;r.route[1]['altitude_seconds']=1.1
        edges=self.adapter_ticks(lambda *_:None)
        r.guard.update(0.,'world','airborne');self.assertTrue(r.act.hold(0.));r.est.on_hold(True,0.)
        self.fix(.74);self.fix(.98)
        st=self.sample(1.,last_fix_at=.98)
        cmd=r._decide(1.,st);r._actuate(1.,st,r._safety(1.,st,cmd))
        self.assertTrue(r._vertical['record']['hold_receipt']['down_confirmed'])
        r.clock.t=1.31;r.guard.update(1.30,'world','airborne')
        for _ in range(100):
            if not r.act.holding:break
            time.sleep(.005)
        receipt=r.flight.vertical_hold_snapshot()
        self.assertEqual(receipt.reason,'active_guard_denied');self.assertTrue(receipt.release_confirmed)
        self.assertEqual({e[1] for e in edges if e[0]=='up'},{'w','space'})
        self.assertFalse(r.task._patrol_altitude_done);self.assertFalse(r.brain.passed)

    def test_route_101_point_11_control_ticks_with_real_actuator_and_guarded_receipts(self):
        # 固定默认101的第10/11/12点，不读用户数据。仅捕获、感知、地图边界和输入适配器为替身。
        from src.interaction import flight
        from src.autopilot.geometry import bearing, unit
        r = self.runner
        r.units, r.speed = 3.2768, 29.72
        r.bcfg, r.gcfg = BrainConfig(), GuidanceConfig()
        a=(685.3418613966414,-658.4286111855763)
        b=(565.4556045451893,-766.1338804093398)
        c=(353.0032004629111,-957.0001563267733)
        angle=bearing(b[0]-a[0], b[1]-a[1]); ux,uy=unit(angle)
        route = [Waypoint(*a,12*r.units,point_id='101-10'),
                 Waypoint(*b,12*r.units,point_id='101-11',has_action=True),
                 Waypoint(*c,12*r.units,point_id='101-12',has_action=True)]
        r.brain=AABrain(route,r.bcfg,r.gcfg,start_cursor=1,departure=a)
        r.brain.phase='cruise'
        r.route=[dict(point_id=p.point_id,altitude_seconds=s) for p,s in zip(route,(0.,-2.,-5.))]
        self.assertAlmostEqual(math.dist(b,c)/r.units,87.2,places=1)
        edges=[]
        adapter=SimpleNamespace(send_key_down=lambda key,**kw: edges.append(('down',key,r.clock.t)) is None,
                                send_key_up=lambda key: edges.append(('up',key,r.clock.t)) is None)
        r.task.executor=SimpleNamespace(interaction=adapter,paused=False,exit_event=threading.Event())
        r.task.enabled=True
        r.recovery_enabled=r.settled_course_enabled=False
        r.est.heading=SimpleNamespace(holding=True,hold_since=-1.)
        r.est.sync_camera_course=r.est.advance=Mock()
        r.est.on_mouse=Mock()
        r._raw_fixes=[]
        r._tick_index=0
        r._timed=lambda name,fn,*args: fn(*args)
        r._capture=lambda now:(object(),now-.01)
        r._check=r._budget_cap=r._drain=r._collect=r._sync_hold=r._guard_check=r._sync_brain=r._publish=r._record=Mock(return_value=None)
        latest=None
        def perceive(frame,stamp):
            nonlocal latest
            now=r.clock.t
            distance=-23.+r.speed*(now-1.)
            pos=(b[0]+ux*distance,b[1]+uy*distance)
            # 模拟0.2秒定位节拍，第一张在停车线前，第二张在圈内；不伪造旧时刻。
            if latest is None or stamp-latest >= .195:
                self.fix(stamp,xy=pos)
                latest=stamp
                r._raw_fixes.append((stamp,pos))
            r._tick_arrow=ArrowReading(angle,score=.96,margin=.14)
            r.guard.update(stamp,'world','airborne')
            r.est.state=lambda t:replace(self.state,t=t,position=pos,velocity=(ux*r.speed,uy*r.speed),
                speed=r.speed,camera_yaw=angle,character_heading=angle,arrow_heading=angle,
                arrow_captured_at=stamp,last_fix_at=latest,position_sigma=r.units)
        r._perceive=perceive
        with patch.object(flight.time,'monotonic',r.clock.monotonic), patch.object(flight,'game_input_allowed',lambda _:True):
            r.clock.t=.5
            r.flight=flight.FlightController(r.task); r.flight._watcher=Mock()
            try:
                r.act=Actuator(r.task,r.flight,guard=lambda:True,strict=lambda:True,clock=r.clock,input_allowed=lambda _:True,
                               pointer_io=(lambda:[0,0,0],lambda _:True))
                r.task.active_and_send_mouse_delta=Mock(return_value=True)
                self.assertTrue(r.act.hold(.5))
                for tick in range(40):
                    r.clock.t=1.+tick*.1
                    r._tick_control(r.clock.t)
                    if 1 in r.task._patrol_altitude_done: break
                self.assertEqual(r.brain.cursor,2)
                self.assertEqual(r.brain.phase,'cruise')
                self.assertEqual(r.task._patrol_altitude_done,{1})
                self.assertEqual([e[:2] for e in edges],[('down','w'),('down','ctrl'),('up','ctrl')])
                self.assertAlmostEqual(edges[-1][2]-edges[1][2],2.)
                self.assertTrue(r.act.holding)
                self.assertEqual(r.act.stats['holds'],1)
                self.assertEqual(r.report['altitude_actions'][0]['hold_receipt']['reason'],'deadline_expired')
            finally:
                r.flight.close()

    def test_manual_full_duration_rechecks_and_does_not_consume_neighbor(self):
        r = self.runner
        r.brain.route[2] = replace(r.brain.route[2], x=240., has_action=True)
        r.brain.route[3] = replace(r.brain.route[3], x=330.)
        r.route[2]['altitude_seconds'] = 1.
        r.route[1].update(altitude_mode='smooth', altitude_seconds=-15.)
        self.fix(.76); self.fix(.97)
        st = self.sample(1.)
        down = self.receipt(direction='descend', key='ctrl', requested_seconds=15., pressed_at=11., deadline=26.)
        r.act.start_vertical.return_value = down
        self.control(1., st)
        self.assertEqual(r.act.start_vertical.call_args.args, ('descend',15.,1))
        for tick in range(1,155):
            t = 1.+tick/10.
            pos = (39.+8.*(t-1.), 0.)
            self.fix(t-.02, xy=pos)
            r.flight.vertical_hold_snapshot.return_value = (replace(down, sampled_at=t+10.) if t < 16. else
                replace(down, status='ended', vertical_owned=False, release_confirmed=True, reason='deadline_expired',
                    released_at=26., sampled_at=t+10., held_seconds=15.))
            cmd = self.control(t, self.sample(t, position=pos, last_fix_at=t-.02))
            self.assertTrue(cmd.hold)
            if 1 in r.task._patrol_altitude_done:
                break
        self.assertEqual(r.task._patrol_altitude_done, {1})
        self.assertEqual(r.report['altitude_actions'][0]['actual_hold_seconds'], 15.)
        self.assertEqual(r.brain.phase, 'cruise')
        self.fix(26.74, xy=(239.,0.)); self.fix(26.97, xy=(239.,0.))
        self.assertIsNotNone(r._can_start_vertical(27., self.sample(27., position=(239.,0.), last_fix_at=26.97))[0])
        r.flight.release_all.assert_not_called()

    def test_normal_turn_uses_navigation_yaw_not_auxiliary_straight_lock(self):
        r=self.runner;r.brain.route[2]=replace(r.brain.route[2],y=25.)
        self.fix(.76);self.fix(.97);r.act.start_vertical.return_value=self.receipt()
        cmd=self.control(1.,self.sample(1.,turn_rate_samples=3,steady=False))
        self.assertLess(cmd.yaw_pixels,0)
        r.flight.vertical_hold_snapshot.return_value=self.receipt()
        st=self.sample(1.1,position=(40.,0.),turn_rate_samples=3)
        self.assertLess(self.control(1.1,st).yaw_pixels,0)
        r._tick_arrow=ArrowReading(None,score=.64,reason='score')
        with self.assertRaisesRegex(NavigationError,'当前帧没有合格箭头'):r._decide(1.12,st)
        self.assertEqual(r.report['altitude_actions'][0]['interruption_reason'],'current_arrow_missing')
        self.assertFalse(r.brain.passed);r.flight.release_all.assert_called_once()

    def test_smooth_points_are_not_hard_boundaries_but_ground_stop_final_and_mandatory_are(self):
        r=self.runner;self.fix(.76);self.fix(.97);st=self.sample(1.)
        nxt=replace(r.brain.route[2],has_action=True,x=50.);r.brain.route[2]=nxt
        r.route[2].update(altitude_seconds=-1.,altitude_mode='smooth')
        self.assertIsNotNone(r._can_start_vertical(1.,st)[0])
        for key in ('must_reach','final'):
            r.brain.route[2]=replace(nxt,**{key:True})
            self.assertEqual(r._can_start_vertical(1.,st)[1],'no_stopping_room')
        r.brain.route[2]=nxt;r.route[2]['altitude_mode']='stop'
        self.assertEqual(r._can_start_vertical(1.,st)[1],'no_stopping_room')
        r.route[2]['ground_arrival']=True
        self.assertEqual(r._can_start_vertical(1.,st)[1],'next_action_or_ground')
        r.route[2]['ground_arrival']=False;r.brain.route[2]=replace(nxt,x=0.,y=0.)
        self.assertEqual(r._can_start_vertical(1.,st)[1],'not_straight')

    def test_zero_new_arrows_keeps_existing_reconfirm_timeout_and_never_resumes_w(self):
        r = self.runner
        self.stopped_action(seconds=10.)
        r.cursor = r.brain.cursor
        r.brain._yaw_burst = r.brain.ALIGN_BURST_DEGREES
        r._tick_arrow = ArrowReading(None, score=.65, reason='score')
        first = 10.05
        reconfirm = first + r.bcfg.pivot_max_s + .01
        terminal = reconfirm + r.brain.RECONFIRM_MAX_S + .01
        for now in (first, reconfirm, reconfirm + .01, terminal):
            state = replace(self.sample(now, camera_yaw=135., speed=0., holding=False), arrow_captured_at=9.99)
            r._tick_arrow = ArrowReading(None, score=.65, reason='score')
            r._sample_altitude_arrow(None, r._control_frame_stamp)
            command = r._decide(now, state)
            self.assertFalse(command.hold)
        self.assertEqual(command.request, 'fail')
        self.assertEqual(r.brain.phase, 'failed')
        self.assertEqual(state.arrow_captured_at, 9.99)
        r._freeze(command.reason)
        failure = r.auto_report['altitude_resume_failure']
        self.assertEqual(failure['rejections'], {'score': 4})
        self.assertEqual(failure['accepted'], 0)
        self.assertEqual(failure['stage'], 'waiting_fresh_arrow')
        self.assertEqual(failure['status'], command.reason)
        r.act.start_vertical.assert_not_called()

    def test_no_images_and_bad_source_still_retain_arrow_scores(self):
        r = self.runner
        self.stopped_action(seconds=5.)
        r.cursor = r.brain.cursor
        r.task.metadata_for_frame = Mock(return_value=SimpleNamespace(timestamp=9., sequence=42))
        r._tick_arrow = ArrowReading(None, score=.65, reason='margin')
        r._sample_altitude_arrow(None, 10.01)
        r.task.metadata_for_frame.assert_not_called()
        r.task._patrol_failure_evidence = object()
        r._sample_altitude_arrow(None, 10.5)
        r.task.metadata_for_frame.assert_called_once()
        r._freeze('test')
        samples = r.auto_report['altitude_resume_failure']['samples']
        self.assertEqual([row['roi_status'] for row in samples], ['failure_images_disabled', 'source_identity_unavailable'])
        self.assertTrue(all('roi' not in row and row['score'] == .65 and row['reason'] == 'margin' for row in samples))

    def test_dispatch_alone_cannot_discard_diagnostics_or_claim_motion(self):
        r = self.runner
        self.stopped_action(seconds=5.)
        r.cursor = r.brain.cursor
        r._tick_arrow = ArrowReading(0., score=.9, margin=.1)
        r._sample_altitude_arrow(None, 10.01)
        del r._event
        r.auto_report.update(events=[], event_counts={})
        r.recorder = None
        r.brain.phase = 'cruise'
        r._event(dict(event='W_started', at=10.36, cursor=r.brain.cursor))
        self.assertNotIn('forward_at', r._altitude_resume_diagnostics)
        r._event(dict(event='W_started', at=10.37, cursor=r.brain.cursor, input=dict(owned_keys=['w'])))
        self.assertEqual(r.auto_report['altitude_resume']['reason'], 'forward_dispatched')
        self.fix(10.5); self.fix(10.85)
        r._decide(10.9, self.sample(10.9, last_fix_at=10.85))
        self.assertEqual(r.auto_report['altitude_resume']['reason'], 'waiting_forward_motion')
        self.fix(11.2, xy=(45., 0.))
        r._decide(11.25, self.sample(11.25, last_fix_at=11.2))
        self.assertEqual(r.auto_report['altitude_resume']['reason'], 'forward_continues')
        self.assertIsNone(r._altitude_resume_diagnostics)

    def arm_repress(self):
        r = self.runner
        self.stopped_action(seconds=5.)
        r.brain.phase = 'cruise'
        r.auto_report.update(events=[], event_counts={})
        r.recorder = None
        del r._event
        r._context = r.task._wasd_context = object()
        r.act.strict = Mock(return_value=True)
        r.act.release = Mock()
        r.flight.repress_owned_forward = Mock(side_effect=lambda *, guard, deadline: guard() and deadline > r.clock.monotonic())
        r._envelope = Mock(return_value='ok')
        r._event(dict(event='W_started', at=10.4, cursor=r.brain.cursor, input=dict(owned_keys=['w'])))
        return r

    def test_repress_only_after_commanded_start_with_independent_stall_per_attempt(self):
        r = self.arm_repress()
        cmd = Command(hold=True)
        self.fix(10.5); self.fix(10.8)
        st = self.sample(10.91, speed=0., last_fix_at=10.8)
        self.assertTrue(r._repress_after_altitude(10.91, st, cmd))
        self.assertEqual(r.act.stats['holds'],2)
        for t in (11.,11.42):
            st = self.sample(t,speed=0.,last_fix_at=10.8)
            self.assertFalse(r._repress_after_altitude(t, st, cmd))
        self.fix(11.05); self.fix(11.4)
        st = self.sample(11.45,speed=0.,last_fix_at=11.4)
        self.assertTrue(r._repress_after_altitude(11.45, st, cmd))
        self.fix(11.6); self.fix(11.9)
        st = self.sample(12.,speed=0.,last_fix_at=11.9)
        self.assertFalse(r._repress_after_altitude(12., st, cmd))
        self.assertEqual(r.flight.repress_owned_forward.call_count,2)
        self.assertEqual(r.auto_report['event_counts']['aa_post_altitude_W_repressed'],2)

    def test_half_meter_progress_during_cooldown_permanently_disarms(self):
        r = self.arm_repress()
        self.fix(10.5); self.fix(10.8)
        self.assertTrue(r._repress_after_altitude(10.91,self.sample(10.91,last_fix_at=10.8),Command(hold=True)))
        self.fix(11.,xy=(39.51,0.))
        self.assertFalse(r._repress_after_altitude(11.02,self.sample(11.02,last_fix_at=11.),Command(hold=True)))
        self.assertIsNone(r._unstick)
        self.fix(11.2); self.fix(11.61)
        self.assertFalse(r._repress_after_altitude(11.62,self.sample(11.62,last_fix_at=11.61),Command(hold=True)))
        r.flight.repress_owned_forward.assert_called_once()

    def test_repress_denials_do_not_turn_into_new_start(self):
        for gate in ('no_command','not_owned','not_started','stale','duplicate','reset','scale','moved','arrow','uncertain','expired'):
            with self.subTest(gate=gate):
                self.setUp()
                r = self.arm_repress()
                t = 12.5 if gate=='expired' else 11.
                stamp = 10.65 if gate=='stale' else t-.02
                self.fix(stamp if gate=='duplicate' else t-.5)
                self.fix(stamp, source='sift_scale_guarded' if gate=='scale' else 'sift',
                         reset=gate=='reset', xy=(50.,0.) if gate=='moved' else (39.,0.))
                st = self.sample(t,speed=0.,last_fix_at=stamp)
                if gate=='not_owned': r.act.holding = False
                if gate=='not_started': r._unstick['started'] = None
                if gate=='arrow': r._tick_arrow = ArrowReading(None, score=.67, reason='score')
                if gate=='uncertain': r._envelope.return_value = 'uncertainty'
                self.assertFalse(r._repress_after_altitude(t,st,Command(hold=gate!='no_command')))
                r.flight.repress_owned_forward.assert_not_called()

    def make_blind(self):
        r = self.runner
        r.brain.cursor = 2
        self.fix(.1, xy=(45., 0.))
        r.est.bridge_quality.return_value = dict(vo_continuous=True, last_trusted_absolute_at=.1,
            vo_gap_s=.2, motion_envelope_m=8., last_odometry={'fused': True, 'provenance_valid': True,
                                                             'velocity': [8., 0.]})
        return r

    def test_blind_only_keeps_existing_w_does_not_plan_or_pass_and_expiry_stops(self):
        r = self.make_blind()
        st = self.sample(1., position=(51., 0.), last_fix_at=.1)
        self.assertEqual(r._decide_blind(1., st), Command(hold=True, continue_only=True))
        r.flight.limit_forward_hold_until.assert_called_once_with(12.)  # 两个时钟有独立原点。
        self.assertEqual(r.brain.passed, [])
        self.assertFalse(r._decide_blind(2.02, self.sample(2.02, position=(59., 0.), last_fix_at=.1)).hold)
        self.assertEqual(r.brain.phase, 'stopping')
        self.assertEqual(r._blind_anchor, .1)
        self.assertEqual(st.last_fix_at, .1)

    def test_blind_does_not_enter_on_conflicting_arrow_or_pivot_or_shifted_fix(self):
        r = self.make_blind()
        st = self.sample(1., position=(51., 0.), last_fix_at=.1, camera_yaw=32.)
        self.assertIsNone(r._decide_blind(1., st))
        r.brain.phase = 'pivot'
        self.assertIsNone(r._decide_blind(1., replace(st, camera_yaw=0.)))
        r.brain.phase = 'cruise'
        r.brain._switched = True
        self.assertIsNone(r._decide_blind(1., replace(st, camera_yaw=0.)))
        r.brain._switched = False
        r.est.recent_fixes[0]['reset'] = True
        self.assertIsNone(r._decide_blind(1., replace(st, camera_yaw=0.)))

    def test_blind_hands_back_only_a_new_fresh_native_fix(self):
        r = self.make_blind()
        self.assertTrue(r._decide_blind(1., self.sample(1., position=(51., 0.), last_fix_at=.1)).hold)
        self.fix(1.08, xy=(52., 0.))
        self.assertIsNone(r._decide_blind(1.12, self.sample(1.12, position=(52., 0.), last_fix_at=1.08)))
        self.assertIsNone(r._blind)
        self.assertEqual(r.brain.phase, 'cruise')

    def test_released_w_is_not_restarted_by_a_continuation_command(self):
        from threading import RLock
        flight = SimpleNamespace(direction_held=None, interruption_reason=None, _lock=RLock(),
                                 _held_keys=set(), start_direction=Mock())
        act = Actuator(object(), flight, guard=lambda: True, input_allowed=lambda _: True)
        self.assertFalse(act.hold(1., allow_start=False))
        flight.start_direction.assert_not_called()

    def test_completed_down_up_cannot_be_reused_after_new_forward_epoch(self):
        r = self.start()
        r.flight.vertical_hold_snapshot.return_value = self.receipt(status='ended', reason='deadline_expired',
            vertical_owned=False, released_at=12.02, sampled_at=12.04, held_seconds=2.01,
            late_seconds=.01, release_confirmed=True)
        r.act.stats['holds'] += 1
        self.fix(2.97, xy=(55., 0.))
        with self.assertRaisesRegex(NavigationError, '不重复执行'):
            r._decide(3., self.sample(3., position=(55., 0.), last_fix_at=2.97))
        self.assertFalse(r.brain.passed)
        self.assertFalse(r.task._patrol_altitude_done)

    def test_started_altitude_safety_fault_releases_without_recording_skip(self):
        r = self.start()
        r._envelope = Mock(return_value='geometry')
        r._stuck = Mock(return_value=False)
        with self.assertRaisesRegex(NavigationError, '安全包络'):
            r._safety(1.1, self.sample(1.1), Command(hold=True, continue_only=True))
        r.flight.release_all.assert_called_once()
        self.assertFalse(r.brain.passed)
        self.assertEqual(r.brain.cursor, 2)
        self.assertEqual(r.report['altitude_actions'][0]['status'], 'interrupted')
        r._exit_brake()  # 异常清理不得补 S。
        r.flight.release_all.assert_called_once()

    def test_native_fix_after_window_cannot_revoke_expired_hold_limit(self):
        r = self.make_blind()
        self.assertTrue(r._decide_blind(1., self.sample(1., position=(51., 0.), last_fix_at=.1)).hold)
        self.fix(2.01, xy=(59., 0.))
        cmd = r._decide_blind(2.02, self.sample(2.02, position=(59., 0.), last_fix_at=2.01))
        self.assertFalse(cmd.hold)
        self.assertEqual(r.brain.phase, 'stopping')
        r.flight.clear_forward_hold_limit.assert_not_called()

    def test_short_window_does_not_start_before_a_turn(self):
        r = self.make_blind()
        r.brain.route[-1] = Waypoint(110, 60, 5, final=True)
        self.assertIsNone(r._decide_blind(1., self.sample(1., position=(51., 0.), last_fix_at=.1)))
        self.assertIsNone(r._blind)

    def test_post_altitude_reference_not_fresh_even_if_within_time_threshold(self):
        r = self.runner
        r.brain.on_action_done(1.)
        st = self.sample(1.1)
        self.assertIsNone(r.brain._raw_heading(1.1, replace(st, arrow_captured_at=.99)))
        self.assertEqual(r.brain._raw_heading(1.1, st), 0.)
        r.brain._yaw_burst = r.brain.ALIGN_BURST_DEGREES
        stale = replace(st, camera_yaw=135., arrow_captured_at=.99, holding=False)
        cmd = r.brain.tick(1.1, stale, [])
        self.assertFalse(cmd.hold)
        self.assertEqual(r.brain.phase, 'align')


if __name__ == '__main__':
    unittest.main()
