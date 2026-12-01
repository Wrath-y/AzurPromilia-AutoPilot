"""真实跟飞逻辑走完整内存设备；不构造真实窗口或输入。"""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

from dataclasses import replace

from src.map.input_timeline import Edge, ReplayDenied
from src.map.map_data import load_map
from src.tasks.input_track_policy import RECORDED_DEFAULT
from src.tasks.input_track_replay import Observation, Owner
from src.tasks.recorded_follow import FollowPlan, Progress, _YawResponse, follow, prepare_route
from tests.test_input_track_history_v28 import MemoryIO
from tests.test_input_track_jitter_v28 import Clock


ROOT = Path(__file__).resolve().parents[1]


class Device(MemoryIO):
    def __init__(self, clock, *, unknown=False):
        super().__init__()
        self.clock = clock
        self.unknown = unknown
        self.stamps = []
        self.heading = 0.

    def down(self, key, permission):
        result = super().down(key, permission)
        if result:
            self.stamps.append(('down',key,self.clock()))
        return result

    def up(self, key):
        result = super().up(key)
        self.stamps.append(('up',key,self.clock()))
        return False if self.unknown and key == 'Space' else result

    def turn(self, dx, dy, permission):
        result = super().turn(dx,dy,permission)
        if result:
            self.heading -= dx/15.
            self.stamps.append(('yaw', (dx,dy), self.clock()))
        return result


def make_plan():
    w = Edge(0., 'down', 'W', until=4.)
    actions = (Edge(.5, 'down', 'Space', until=1.25), Edge(2., 'down', 'Ctrl', until=2.5))
    brake = Edge(4.1, 'down', 'S', until=4.2)
    world = SimpleNamespace(boundary=((-20.,-20.),(60.,-20.),(60.,20.),(-20.,20.)),holes=())
    timeline = SimpleNamespace(times=(0.,1.,2.,3.,4.,5.),duration=5.,origin_heading=0.)
    return FollowPlan(timeline,tuple((i*6.,0.) for i in range(6)),tuple(i*6. for i in range(6)),w,
                      actions,brake,world,SimpleNamespace(clearance=lambda _:20.),15.,False)


class FollowRuntimeTests(unittest.TestCase):
    def test_extra_yaw_requires_fresh_same_direction_bend_evidence_and_keeps_pixel_limit(self):
        response = _YawResponse()
        previous = dict(receipt_at=10., heading=359., heading_sigma=1.5,
                        confident=True, bend=65., error=35., nominal=6.)
        fix = Observation(10.16, (0., 0.), .1, 'air', 3., heading_sigma=1.5)
        response.last = previous
        self.assertEqual(response.cap(fix, 10.19, 28., 55.), 15.)
        for candidate, now, error, bend in (
            (replace(fix, stamp=9.99), 10.19, 28., 55.),
            (fix, 10.31, 28., 55.), (fix, 10.19, 28., 0.),
            (replace(fix, heading_sigma=None), 10.19, 28., 55.),
            (replace(fix, heading=355.), 10.19, 28., 55.),
            (fix, 10.19, -28., 55.),
        ):
            with self.subTest(candidate=candidate, error=error, bend=bend):
                self.assertEqual(response.cap(candidate, now, error, bend), 6.)
        response.clear()
        self.assertEqual(response.cap(fix, 10.19, 28., 55.), 6.)
        progress = Progress(replace(make_plan(), yaw_max_pixels=42, invert=True), 1.)
        self.assertEqual(progress.bend(25.), 0.)
        self.assertEqual(progress.steering(fix, 50., 15.), 42)

    def test_straight_damping_only_reduces_the_current_measured_error(self):
        response = _YawResponse()
        previous = Observation(10., (0.,0.), .1, 'air', 355., heading_sigma=1.5)
        fix = replace(previous, stamp=10.16, heading=4.)
        response.receipt_at = 10.05
        response.remember(previous, 10.02)
        error, rate, reason = response.straight_error(fix, 10.18, 8.)
        self.assertEqual((error, reason), (0., 'already_turning'))
        self.assertAlmostEqual(rate, 56.25)
        self.assertEqual(response.straight_error(fix, 10.18, -8.)[0], -8.)
        self.assertEqual(response.straight_error(fix, 10.32, 8.), (8., None, None))
        self.assertEqual(response.straight_error(replace(fix, heading_sigma=None), 10.18, 8.), (8., None, None))
        response.clear()
        self.assertEqual(response.straight_error(fix, 10.18, 8.), (8., None, None))
        self.assertEqual(response.straight_error(previous, 10.18, 8.), (0., None, 'before_receipt'))

    def test_optional_yaw_crossing_release_window_is_not_submitted_or_replayed(self):
        run, report, device = self.exercise('turn_commit')
        self.assertEqual(run()['status'], 'complete')
        self.assertEqual(report.get('deferred_turns'), 1)
        self.assertEqual([key for edge, key, _ in device.stamps if edge == 'down'], ['W', 'Space', 'Ctrl', 'S'])
        space_up = next(at for edge, key, at in device.stamps if (edge, key) == ('up', 'Space'))
        self.assertFalse(any(space_up - .04 <= at < space_up for edge, _, at in device.stamps if edge == 'yaw'))
        self.assertFalse(device.held)

    def exercise(self, fault=None, *, clock=None):
        clock = Clock() if clock is None else clock
        device = Device(clock,unknown=fault=='release')
        if fault == 'turn_commit':
            submit = device.turn
            def delayed_turn(dx, dy, permission):
                if 'Space' in device.held:
                    clock.now += .02
                return submit(dx, dy, permission)
            device.turn = delayed_turn
        base = clock.now
        def allowed():
            if fault == 'leave_track_focus':
                return ('up','W') not in device.events
            return fault!='focus' or clock()-base<1.1

        owner = Owner(device,allowed,base+50.,clock=clock,policy=RECORDED_DEFAULT)
        plan = make_plan()
        report = {}
        p = [0.,0.]
        dt = .05
        frame = 0
        pushed = False

        class Observer:
            def observe(self):
                nonlocal frame, pushed
                old = clock()
                clock.now = round(old+dt,8)
                if 'W' in device.held and not (fault == 'no_progress' and old >= .9):
                    h = math.radians(device.heading)
                    p[0] += dt*6*math.cos(h)
                    p[1] += dt*(6*math.sin(h) + (13. if fault in ('leave_track','leave_track_stale','leave_track_focus') and old > 1. else 0.))
                elif p[0] >= 22. and 'S' not in device.held:
                    p[0] = min(30.,p[0]+.6)
                if not pushed and p[0] >= 7.:
                    p[1] += 5. if fault == 'lateral_drift' else 1.4
                    pushed = True
                frame += 1
                if ((fault == 'stale' and clock() >= 1.) or 1.39 <= clock() <= 1.45
                        or fault == 'leave_track_stale' and p[1] > 9.5
                        or fault == 'short_position' and 1.05 <= clock() <= 1.2):
                    return None
                stamp = old if fault == 'duplicate' and clock() >= 1. else clock()
                heading = None if (fault == 'heading' and clock() >= 1.
                                   or fault == 'short_heading' and 1.05 <= clock() <= 1.2) else device.heading
                if fault == 'wrong_course' and clock() >= 1.:
                    heading += 180.
                phase = 'unknown' if fault == 'phase' and clock() >= 1. else 'air'
                world = min(stamp,1.) if fault=='world_ocr_stalled' else stamp
                return Observation(stamp,tuple(p),.05,phase,heading,world,
                                   source='input_track_sift',frame_seq=frame,frame_id=frame,token=('mock',))

            def accept(self, fix):
                pass

            def publish(self, fix, elapsed):
                pass

        stamp = clock()
        first = Observation(stamp,(0.,0.),.05,'air',0.,stamp,source='input_track_sift',frame_id=0,token=('mock',))
        run = lambda: follow(plan,owner,Observer(),first,units=1.,report=report,clock=clock,wait=clock.wait,watch=False)
        return run, report, device

    def test_complete_has_correction_one_w_and_two_continuous_holds(self):
        run, report, device = self.exercise()
        result = run()
        self.assertEqual(result['status'],'complete')
        self.assertEqual([key for kind,key,_ in device.stamps if kind=='down'], ['W','Space','Ctrl','S'])
        self.assertEqual([key for kind,key,_ in device.stamps if kind=='up'], ['Space','Ctrl','W','S'])
        self.assertTrue(report['corrections'])
        self.assertTrue(report['brake_confirmed'])
        self.assertFalse(device.held)
        for action, duration in zip(report['vertical_actions'],(.75,.5)):
            self.assertTrue(action['released'])
            self.assertAlmostEqual(action['held_seconds'],duration,delta=.05)
            self.assertLessEqual(abs(action['post_release_offset_m']),1.)

    def test_lateral_drift_merges_back_without_a_sharp_turn_or_w_restart(self):
        run, report, device = self.exercise('lateral_drift')
        self.assertEqual(run()['status'], 'complete')
        yaw = report['corrections']
        self.assertTrue(any(row['cross_track_m'] >= 4. for row in yaw))
        self.assertTrue(all(abs(row['pixels']) <= 90 for row in yaw))
        aligned = [row for row in yaw if row['straight_course'] is not None]
        self.assertTrue(any(abs(row['chord_heading']-row['aim']) > 1. for row in aligned))
        self.assertTrue(all(abs(((row['aim']-row['straight_course']+180.) % 360.)-180.) <= 25. for row in aligned))
        self.assertEqual(device.events.count(('down','W')),1)
        self.assertFalse(device.held)

    def test_off_route_with_fresh_position_brakes_but_blackout_does_not(self):
        for fault in ('leave_track','leave_track_stale','leave_track_focus'):
            run,report,device = self.exercise(fault)
            with self.subTest(fault=fault), self.assertRaises(ReplayDenied):
                run()
            if fault=='leave_track':
                self.assertEqual(report['failure_brake']['status'],'released')
                _,up = next((key,t) for edge,key,t in device.stamps if (edge,key)==('up','W'))
                _,sdown = next((key,t) for edge,key,t in device.stamps if (edge,key)==('down','S'))
                self.assertLessEqual(up,sdown)
                self.assertAlmostEqual(report['failure_brake']['held_seconds'],.12)
                self.assertEqual(device.events.count(('down','S')),1)
            else:
                self.assertNotIn(('down','S'),device.events)
                if fault=='leave_track_focus':
                    self.assertIn('失焦',report['failure_brake']['detail'])
                    self.assertIn('W',report['failure_brake']['before_brake'])
                else:
                    self.assertNotIn('failure_brake',report)
            self.assertFalse(device.held)

    def test_independent_routes_keep_vertical_deadlines_with_lost_arrows(self):
        from tempfile import TemporaryDirectory
        from src.autopilot.geometry import unit
        from src.tasks.recorded_follow import _vertical_start_allowed

        # 长动作按起点 +6m 截止，短动作按动作终点排除，不能把错过的窗口补发。
        for start,end,inside,outside in ((20.,35.,26.,26.001),(20.,23.,22.999,23.)):
            self.assertTrue(_vertical_start_allowed(inside,start,end,1.))
            self.assertFalse(_vertical_start_allowed(outside,start,end,1.))

        def compile_recording(folder, *, key, start, end, bend, route_id):
            # 只保留录制的路径和动作；运动替身不能从路径直接读取下一位置或朝向。
            a,b,c = (unit(angle) for angle in (bend,0.,-bend))
            def point(m):
                x,y = 0.,0.
                for lo,hi,(dx,dy) in ((0.,12.,a),(12.,62.,b),(62.,90.,c)):
                    span = max(0.,min(m,hi)-lo)
                    x,y = x+span*dx,y+span*dy
                return x,y
            samples = []
            for i in range(201):
                t = i*.0625
                m = 8.*max(0.,min(12.25,t)-1.)
                x,y = point(m)
                angle = bend if m < 12. else 0. if m < 62. else -bend
                samples.append(dict(t=t,x=x,y=y,phase='air',segment=1,heading=angle%360.))
            intervals = [dict(id=k, key=k, start=u, end=v, segment=1, phase='air')
                         for k,u,v in [('W',1.,12.25),(key,start,end),('S',12.375,12.5)]]
            route = dict(id=route_id,name='合成异形录制',follow_mode='recorded_path',input_track=dict(
                version=1,origin_policy='stable_v1',duration=12.5,reference_speed=700,samples=samples,
                intervals=intervals,turns=[],issues=[],turn_source='raw_relative'),waypoints=[
                dict(id=f'w{i}',x=samples[i]['x'],y=samples[i]['y'],track_t=samples[i]['t'])
                for i in (0,40,100,140,196,200)])
            route['waypoints'][0].pop('track_t')
            route['waypoints'][0]['departure_ref'] = dict(map_id='synth',kind='teleport',x=0,y=0)
            path = Path(folder)/'synth.json'
            path.write_text(json.dumps(dict(name='合成地图',boundary=[[-100,-100],[150,-100],[150,100],[-100,100]],
                teleports=[dict(name='合成出发点',x=0,y=0)])),encoding='utf-8')
            return prepare_route(route,load_map(path),{'飞行速度(单位)':700,'米↔单位换算':1.})

        class Flight:
            def __init__(self, plan, cadence, fault):
                self.plan,self.cadence,self.fault = plan,cadence,fault
                self.clock = Clock()
                self.io = Device(self.clock)
                self.io.heading = plan.timeline.origin_heading
                self.xy,self.frame,self.focused = list(plan.geometry[0]),0,True
                self.owner = Owner(self.io,lambda:self.focused,35.,clock=self.clock,policy=RECORDED_DEFAULT)
                self.action = plan.vertical[0]
                self.accepted,self.report = [],{}
                self.gap,self.steps,self.hold_marks,self.blackout = None,[],[],None

            def advance(self, end):
                while self.clock() < end-1e-9:
                    now = self.clock()
                    armed = self.report.get('startup_evidence',{}).get('state') != 'waiting'
                    at = min(end,now+.01,self.owner.deadline)
                    if armed:
                        at = min(at,self.owner.valid_until,*self.owner.held.values())
                    brake = ('down','S') in self.io.events
                    speed = 11.2 if self.fault=='faster' and self.action.value in self.io.held else 8.
                    move = (speed if 'W' in self.io.held else 4. if ('up','W') in self.io.events and not brake else 0.)*(at-now)
                    for i,u in enumerate(unit(self.io.heading)):
                        self.xy[i] += move*u
                    self.clock.now = at
                    if armed:
                        self.owner.check()

            def observe_follow(self, set_world):
                fix = self.observe()
                if fix is not None:
                    set_world(fix.stamp,fix.frame_seq)
                return fix

            def observe(self):
                if self.fault=='origin_gap' and self.frame==0:
                    self.advance(self.clock()+.61)
                    self.frame += 1
                    return None
                dt = self.cadence[self.frame%len(self.cadence)]
                self.advance(self.clock()+dt)
                self.frame += 1
                return self.measure()

            def measure(self):
                stamp = self.clock()
                pressed = next((t for e,k,t in self.io.stamps if (e,k)==('down',self.action.value)),None)
                if pressed is not None and self.gap is None:
                    self.gap = pressed+.35
                h = self.io.heading
                xy = self.xy.copy()
                world = stamp
                if (self.fault!='faster' and self.gap is not None and self.gap <= stamp
                        and (self.fault=='no_arrow' or stamp < self.gap+.78)):
                    self.steps.append(self.frame)
                    h = None
                    if self.fault=='outside':
                        xy[1] += 4.
                    if self.fault=='focus' and stamp >= self.gap+.66:
                        self.focused = False
                    if self.fault=='pose' and stamp >= self.gap+.20:
                        if self.blackout is None:
                            self.blackout = stamp,self.owner.valid_until
                        return None
                return Observation(stamp,tuple(xy),.25,'air',h,world,source='input_track_sift',frame_seq=self.frame,
                                   frame_id=self.frame,token=('synth',),heading_sigma=2. if h is not None else None)

            def accept(self, fix):
                self.accepted.append(fix)

            def note_follow_vertical_motion(self, fix, course, *, before):
                self.hold_marks.append(fix.stamp)  # 终点的有界事件环可能已覆盖中段记录。

            def publish(self, fix, elapsed):
                pass

            def run(self):
                return follow(self.plan,self.owner,self,self.measure(),units=1.,report=self.report,clock=self.clock,
                              wait=lambda dt:self.advance(self.clock()+dt),watch=False)

        class MixedFlight(Flight):
            def __init__(self, plan, late):
                super().__init__(plan,(.04,.07,.05,.06),'mixed')
                self.late = late
                self.injections = []
                self.published = []
                self.old_deadline = self.late_frame = None

            def measure(self):
                t = self.clock()
                return Observation(t,tuple(self.xy),.25,'air',self.io.heading,t,source='input_track_sift',
                                   frame_seq=self.frame,frame_id=self.frame,token=('synth',),heading_sigma=2.)

            def observe_follow(self, fresh_world):
                fix = super().observe_follow(fresh_world)
                held_end = self.owner.held.get(self.action.value)
                if not self.injections and (held_end is None or held_end-self.clock() > .23):
                    return fix
                n = len(self.injections)
                if n >= 7 and not self.late:
                    return fix
                self.injections.append((fix.stamp,fix.frame_seq))
                if n==0:
                    self.old_deadline = self.owner.valid_until
                    return None
                if n==1:
                    return replace(fix,heading=None)
                if n==2 or self.late and n>=5:
                    if self.late and self.old_deadline-self.clock() < .08:
                        self.late_frame = fix
                        self.advance(self.old_deadline+.01)  # 看门狗先于这张合格帧返回。
                        return fix
                    return replace(fix,phase='unknown')
                if n==3:
                    return replace(fix,xy=(fix.xy[0],fix.xy[1]+12.))
                if n==4:
                    return replace(fix,heading=(fix.heading+180.)%360.)
                return fix

            def publish(self, fix, elapsed):
                self.published.append(fix.frame_seq)

        with TemporaryDirectory() as folder:
            for key,start,end,bend,case in (('Space',4.,7.,18.,'good'),('Ctrl',4.5,7.75,-24.,'origin_gap'),
                                            ('Space',4.,7.,18.,'faster'),('Ctrl',4.5,7.75,-24.,'faster'),
                                            ('Space',4.,7.,18.,'outside'),('Ctrl',4.5,7.75,-24.,'pose'),
                                            ('Ctrl',4.5,7.75,-24.,'focus'),('Space',4.,4.95,18.,'ends'),
                                            ('Space',8.,10.75,24.,'curved'),('Space',4.,7.,18.,'no_arrow')):
                with self.subTest(key=key,bend=bend,case=case):
                    plan = compile_recording(folder,key=key,start=start,end=end,bend=bend,route_id=f'case-{key}-{case}')
                    flight = Flight(plan,(.04,.07,.05,.06),case)
                    if case in ('good','origin_gap','faster'):
                        self.assertEqual(flight.run()['status'],'complete')
                        self.assertEqual([k for e,k,_ in flight.io.stamps if e=='down'],['W',key,'S'])
                        receipt, = flight.report['vertical_actions']
                        self.assertAlmostEqual(receipt['held_seconds'],end-start)
                        self.assertTrue(flight.report['brake_confirmed'])
                        if case=='origin_gap':
                            self.assertTrue(flight.report['startup_evidence']['recovered'])
                        elif case=='faster':
                            self.assertGreater(receipt['post_release_offset_m'],6.)
                    else:
                        with self.assertRaises(ReplayDenied):
                            flight.run()
                        self.assertEqual([k for e,k,_ in flight.io.stamps if e=='down'],['W',key])
                    self.assertFalse(flight.owner.held or flight.io.held)
                    if case=='pose':
                        before,limit = flight.blackout
                        self.assertTrue(all(t < before for t in flight.hold_marks))
                        w_up = next(t for kind,k,t in flight.io.stamps if (kind,k)==('up','W'))
                        self.assertAlmostEqual(w_up,limit)
                    else:
                        self.assertEqual(bool(flight.hold_marks),case in ('good','origin_gap','focus','no_arrow','ends'))
                    if case=='ends':
                        release_at = flight.report['vertical_actions'][0]['release_due_at']
                        self.assertTrue(all(t < release_at-.04 for t in flight.hold_marks))
                        key_up, = (t for e,k,t in flight.io.stamps if (e,k)==('up',key))
                        self.assertLessEqual(key_up,release_at+1e-9)
                    if case=='no_arrow':
                        end = flight.accepted[-1].stamp+1.15
                        ups = {k:t for e,k,t in flight.io.stamps if e=='up'}
                        self.assertEqual(set(ups),{'W',key})
                        self.assertTrue(all(t <= end+1e-9 for t in ups.values()))
                    self.assertTrue(all(row['frame_seq'] not in flight.steps for row in flight.report['corrections']))
            for key, start, end, bend in (('Space',4.,7.,18.),('Ctrl',4.5,7.75,-24.)):
                plan = compile_recording(folder,key=key,start=start,end=end,bend=bend,route_id=f'mixed-{key}')
                for late in (False,True):
                    with self.subTest(key=key,late=late):
                        flight = MixedFlight(plan,late)
                        if late:
                            with self.assertRaises(ReplayDenied):
                                flight.run()
                            self.assertIsNotNone(flight.late_frame)
                            self.assertNotIn(flight.late_frame.frame_seq,flight.published)
                            w_up, = (t for e,k,t in flight.io.stamps if (e,k)==('up','W'))
                            self.assertAlmostEqual(w_up,flight.old_deadline)
                        else:
                            self.assertEqual(flight.run()['status'],'complete')
                            self.assertEqual(flight.report['observations']['recovered'],1)
                            self.assertEqual(flight.report['observations']['last_recovery']['frame_seq'],flight.injections[6][1])
                        self.assertFalse(flight.owner.held or flight.io.held)
                        obs = flight.report['observations']
                        self.assertEqual(set(obs['skipped']),{'position','heading','phase','projection','course'})
                        self.assertEqual(obs['episodes'],1)
                        self.assertFalse({seq for _,seq in flight.injections[:6]} & set(flight.published))
                        start_at = flight.injections[0][0]
                        resume = math.inf if late else flight.injections[-1][0]
                        self.assertFalse(any(start_at <= t < resume and e in ('down','yaw') for e,_,t in flight.io.stamps))
                        self.assertEqual([k for e,k,_ in flight.io.stamps if e=='down'],['W',key]+([] if late else ['S']))
                        action, = flight.report['vertical_actions']
                        self.assertTrue(action['released'])
                        self.assertAlmostEqual(action['release_at'],action['release_due_at'])
                        self.assertAlmostEqual(action['held_seconds'],end-start)

    def test_follow_starts_w_with_advancing_high_uptime_clock(self):
        class TickingClock(Clock):
            def __call__(self):
                self.now += .000002
                return self.now

        clock = TickingClock()
        clock.now = 715104.
        run, report, device = self.exercise(clock=clock)
        self.assertEqual(run()['status'], 'complete')
        self.assertEqual(device.events.count(('down','W')), 1)
        self.assertTrue(report['vertical_actions'])
        self.assertFalse(device.held)

    def test_wait_before_first_key_requires_two_new_votes_and_does_not_retry_a_commit(self):
        for case in ('recover','one_vote','world_stale','duplicate','wrong_run','lost_focus','unconfirmed'):
            with self.subTest(case=case):
                clock = Clock()
                device = Device(clock)
                report, attempts = {}, []
                allowed = True
                owner = Owner(device,lambda:allowed,20.,clock=clock,policy=RECORDED_DEFAULT)
                first = Observation(0.,(0.,0.),.05,'air',0.,0.,source='input_track_sift',frame_id=0,token=('route',))
                original_down = device.down

                def down(key, permission):
                    attempts.append((key,clock()))
                    if case=='unconfirmed':
                        self.assertTrue(permission())
                        return False
                    return original_down(key,permission)
                device.down = down

                class Observer:
                    frame = 0

                    def observe(observer):
                        nonlocal allowed
                        observer.frame += 1
                        i = observer.frame
                        clock.wait(.54 if i==1 else .06)
                        if 'W' in device.held or case=='lost_focus' and i==3:
                            allowed = False
                        if i==1 or case=='one_vote' and i>2:
                            return None
                        frame_id = 2 if case=='duplicate' and i==3 else i
                        token = ('other',) if case=='wrong_run' and i==3 else first.token
                        return replace(first,stamp=clock(),frame_id=frame_id,frame_seq=i,token=token,
                                       world_stamp=0. if case=='world_stale' else clock())

                    def accept(observer, fix):
                        pass

                    def publish(observer, fix, elapsed):
                        pass

                with self.assertRaises(ReplayDenied):
                    follow(make_plan(),owner,Observer(),first,units=1.,report=report,
                           clock=clock,wait=clock.wait,watch=False)
                status = report['startup_evidence']
                if case in ('recover','unconfirmed'):
                    self.assertTrue(status['recovered'])
                    self.assertEqual(status['state'],'armed')
                    self.assertEqual([key for key,_ in attempts],['W'])
                    self.assertGreater(attempts[0][1],first.expires)
                    self.assertEqual(status['frame_seq'],3)
                    self.assertEqual(device.events,[('down','W'),('up','W')] if case=='recover' else [])
                else:
                    self.assertEqual(status['state'],'stopped_without_input')
                    self.assertEqual((attempts,device.events),([],[]))
                self.assertFalse(device.held or owner.held)

    def test_airborne_original_space_before_w_is_not_reversed_after_a_startup_gap(self):
        clock = Clock()
        device = Device(clock)
        owner = Owner(device,lambda:'W' not in device.held or clock()<1.,20.,clock=clock,policy=RECORDED_DEFAULT)
        middle = make_plan()
        action = Edge(.0,'down','Space',until=.75)
        plan = replace(middle,walk=replace(middle.walk,at=.2),vertical=(action,*middle.vertical[1:]))
        first = Observation(0.,(0.,0.),.1,'air',0.,0.,source='input_track_sift',token=('test',))
        report = {}

        class Observer:
            def observe(self):
                clock.wait(.55 if not clock() else .05)
                if clock()==.55:
                    return None
                return replace(first,stamp=clock(),world_stamp=clock())

            def accept(self, fix):
                pass

            def publish(self, fix, elapsed):
                pass

        with self.assertRaisesRegex(ReplayDenied,'失焦'):
            follow(plan,owner,Observer(),first,units=1.,report=report,clock=clock,wait=clock.wait,watch=False)
        downs = [(key,at) for edge,key,at in device.stamps if edge=='down']
        self.assertEqual([key for key,_ in downs],['Space','W'])
        self.assertGreaterEqual(downs[1][1]-downs[0][1]+1e-9,plan.walk.at-action.at)
        self.assertTrue(report['startup_evidence']['recovered'])
        self.assertFalse(device.held or owner.held)

    def test_focus_stale_duplicate_and_unknown_release_stop(self):
        for fault in ('focus','stale','duplicate','release'):
            with self.subTest(fault=fault):
                run, report, device = self.exercise(fault)
                with self.assertRaises(ReplayDenied):
                    run()
                self.assertEqual(report['status'],'rejected')
                self.assertEqual(device.events.count(('down','W')),1)
                self.assertNotIn(('down','S'),device.events)
                if fault == 'release':
                    self.assertFalse(report['vertical_actions'][0].get('released',False))

    def test_short_position_and_heading_gaps_use_two_fresh_fixes_without_new_input(self):
        for fault, kind in (('short_position','position'), ('short_heading','heading')):
            with self.subTest(fault=fault):
                run, report, device = self.exercise(fault)
                self.assertEqual(run()['status'],'complete')
                self.assertGreaterEqual(report['observations']['skipped'][kind], 3)
                self.assertGreaterEqual(report['observations']['recovered'], 2)
                self.assertEqual([key for edge,key,_ in device.stamps if edge=='down'],['W','Space','Ctrl','S'])
                self.assertFalse(any(1.05 <= at < 1.25 and edge in ('yaw','down')
                                     for edge,_,at in device.stamps))
                self.assertFalse(device.held)

    def test_expired_position_heading_phase_course_and_progress_have_specific_reasons(self):
        cases = [('stale','定位'), ('heading','朝向连续缺失'), ('phase','空地阶段'),
                 ('wrong_course','不能确认继续沿当前航段'), ('no_progress','实测前进进度')]
        for fault, reason in cases:
            with self.subTest(fault=fault):
                run, report, device = self.exercise(fault)
                with self.assertRaisesRegex(ReplayDenied, reason):
                    run()
                self.assertIn(reason, report['reason'])
                self.assertFalse(device.held)
                if fault=='no_progress':
                    self.assertEqual(report['failure_brake']['status'],'released')
                else:
                    self.assertNotIn(('down','S'), device.events)

    def test_no_world_ocr_confirmation_expires_even_with_fresh_heading_and_position(self):
        run, report, device = self.exercise('world_ocr_stalled')
        with self.assertRaises(ReplayDenied):
            run()
        self.assertIn('位置心跳或起步证据租期过期',report['owner_error'])
        self.assertEqual(device.events.count(('down','W')),1)
        self.assertEqual(device.events.count(('up','W')),1)
        self.assertNotIn(('down','S'),device.events)
        self.assertLessEqual(report['observations']['lease_events'][-1]['world_until'],1.65+1e-9)
        self.assertFalse(device.held)

    def test_real_source_ground_bridge_keeps_original_overlap(self):
        self.ground_bridge()

    def test_ground_bridge_stops_on_late_air_or_observer_pause(self):
        for case in ('late_air', 'blocked_observer', 'air_before_space'):
            with self.subTest(case=case):
                self.ground_bridge(case)

    def ground_bridge(self, case=None):
        folder = ROOT/'out/recorded-tolerant-35-local-20261123'
        if not (folder/'selected-routes.json').is_file():
            self.skipTest('需要本机 v35 只读路线夹具')
        routes = json.loads((folder/'selected-routes.json').read_bytes())['maps']['sprout_valley']['routes']
        world = load_map(folder/'ready/data/assets/map/sprout_valley.json')
        units = 3.2768
        plan = prepare_route(routes['r-efed79f5'],world,{'飞行速度(单位)':907.,'米↔单位换算':units})
        clock = Clock()
        device = Device(clock)
        heading = plan.timeline.origin_heading
        device.heading = heading
        owner = Owner(device, lambda: case is not None or clock() < 3., 130., clock=clock, policy=RECORDED_DEFAULT)
        plan = replace(plan,room=SimpleNamespace(clearance=lambda _:100.))
        accepted = []
        test = self
        first = Observation(0.,plan.geometry[0],.1,'ground',heading,0.,source='input_track_sift',token=('mock',))

        class Observer:
            def observe(self):
                test.fail('跟飞应请求控制用航向')

            def observe_control(self):
                expiry = owner.hold_until
                if case == 'blocked_observer' and clock() >= expiry-.06:
                    clock.now = expiry
                    # 执行与看门狗相同的检查，即使观察调用还没返回。
                    with test.assertRaisesRegex(ReplayDenied,'确认离地'):
                        owner.check()
                    test.assertFalse(device.held)
                    return None
                clock.now = round(clock()+.04,8)
                pressing = 'Space' in device.held
                air = (case is None and pressing or case == 'late_air' and clock() >= expiry
                       or case == 'air_before_space' and 'W' in device.held)
                xy = plan.timeline.raw_expected(clock())[0] if air and pressing else plan.geometry[0]
                return Observation(clock(),xy,.1,'air' if air else 'ground',heading,clock(),
                                   source='input_track_sift',token=('mock',))

            def accept(self, fix):
                accepted.append(fix.phase)

            def publish(self, fix, elapsed):
                pass

        expected = '失焦' if case is None else '空地阶段' if case == 'air_before_space' else '确认离地'
        with self.assertRaisesRegex(ReplayDenied,expected):
            follow(plan,owner,Observer(),first,units=units,report={},clock=clock,wait=clock.wait,watch=False)
        downs = [(key, at) for kind,key,at in device.stamps if kind=='down']
        if case == 'air_before_space':
            self.assertNotIn(('down','Space'), device.events)
        else:
            self.assertEqual([key for key,_ in downs], ['W','Space'])
            self.assertAlmostEqual(downs[1][1]-downs[0][1], plan.vertical[0].at-plan.walk.at, delta=.04)
        self.assertIn('ground', accepted)
        self.assertEqual('air' in accepted, case is None)
        self.assertFalse(device.held)

    def test_wider_lateral_envelope_keeps_uncertainty_and_ordered_progress(self):
        progress = Progress(make_plan(),1.)
        progress.observe(Observation(0.,(0.,9.),.5,'air'))
        self.assertAlmostEqual(progress.observe(Observation(.1,(1.,9.),.5,'air')),9.)
        self.assertAlmostEqual(progress.distance,1.)
        with self.assertRaisesRegex(ReplayDenied,'纠偏范围'):
            progress.observe(Observation(.2,(2.,9.6),.5,'air'))
        self.assertAlmostEqual(progress.distance,1.)

    def test_observed_course_prevents_reverse_pass(self):
        plan = make_plan()
        progress = Progress(plan,1.)
        progress.observe(Observation(0.,(4.,0.),.1,'air'))
        progress.observe(Observation(.1,(4.6,0.),.1,'air'))
        with self.assertRaisesRegex(ReplayDenied,'可信前进'):
            progress.observe(Observation(.2,(3.6,0.),.1,'air'))

    def test_unchanged_saved_route_passes_preflight_unlike_invalid_track(self):
        folder = ROOT/'out/recorded-tolerant-35-local-20261123'
        seed = folder/'selected-routes.json'
        if not seed.is_file():
            self.skipTest('需要本机 v35 只读路线夹具')
        original = seed.read_bytes()
        routes = json.loads(original)['maps']['sprout_valley']['routes']
        world = load_map(folder/'ready/data/assets/map/sprout_valley.json')
        config = {'飞行速度(单位)':907., '米↔单位换算':3.2768}
        plan = prepare_route(routes['r-efed79f5'],world,config)
        self.assertEqual(len(plan.vertical),6)
        self.assertEqual(seed.read_bytes(),original)
        self.assertTrue(any(a != (b['x'],b['y']) for a,b in zip(plan.geometry,plan.timeline.samples)))
        with self.assertRaisesRegex(ReplayDenied,'起步方向'):
            prepare_route(routes['r-d7306aea'], world, config)
        with self.assertRaises(ReplayDenied):
            prepare_route(routes['r-14bf9768'], world, config)
