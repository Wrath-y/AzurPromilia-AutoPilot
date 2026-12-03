"""v16 离线飞行：只替换窗口、物理世界、观测来源和时钟；不伪造命令、回执或到点。"""
from contextlib import ExitStack
from dataclasses import asdict
import math
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.autopilot import CAMERA_COURSE_CONFIG_KEY, SCHEME_AA, SCHEME_CONFIG_KEY
from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.actuator import ActuatorError
from src.autopilot.pipeline import Pipeline, InlineWorker
from src.interaction import flight
from src.map.wasd_navigation import CruiseTestController, NavigationError
from src.map.geometry import Point
from src.tasks.onetime import special_kibo_scan_task as scan
from tests import test_autopilot_runtime as sim
from viewer.data import _confirmed_w_overlap


# d168... 的 trace.meta 与 summary.planned_routes。起飞后入口是 w25，不从动作圈内造持键。
PREFIX = (
    ('wp-9a49fb9f-39b1-4913-9540-2a3d1f79b188', 1407.2, 239.1, 0.),
    ('w1', 1423.5005254054367, 208.64411269305037, 1.),
    ('w25', 1434.3569381394252, 239.20001878878963, 0.),
    ('w26', 1436.211678950091, 244.8835337470905, .9),
    ('w39', 1448.5919074864237, 322.35718095422817, 1.1),
    ('w66', 1483.2498399768547, 503.0001660971966, 0.),
    ('w67', 1489.2464794907983, 524.25, 1.2),
    ('w74', 1498.330615562163, 552.7573950398642, 1.5),
    ('w82', 1500.7113134001274, 586.6497920079132, .5),
    ('w85', 1501.5933231018898, 601.5148402787481, .6),
    ('w89', 1505.1756852857511, 622.4575252133436, .8),
    ('w99', 1491.069094259116, 677.6862070080165, .5),
    ('w102', 1484.2382509455006, 704.0244891924053, 0.),
    ('w108', 1480.388184098825, 750.9108474451286, 0.),
    ('w117', 1490.287415418879, 805.9038998229205, 0.),
    ('w125', 1511.6496473440125, 842.61961678445, 0.),
    ('w131', 1548.9144301945953, 863.2696597915857, 0.))
DEPARTURE = (1423.4820804032843, 208.71065774280305)
DEPARTURE_SIGMA = 13.99875455690034  # summary.observations.teleport_arrival
IDS = ('w26', 'w39', 'w67', 'w74', 'w82', 'w85', 'w89')


class Scheduler(sim.FakeClock):
    """用虚拟 10ms 独立轮询生产 watchdog；即使不再 tick 导航，仍会实际发送 up。"""
    def __init__(self, world):
        super().__init__(world)
        self.next_watch = self.t + .01
        self.poll = None

    def monotonic(self):
        return self.t + 30.  # 不允许把控制时钟和回执时钟直接相减。

    def sleep(self, seconds):
        end = self.t + seconds
        while self.next_watch <= end:
            super().sleep(self.next_watch - self.t)
            self.t = self.next_watch
            self.next_watch += .01
            if self.poll:
                self.poll()
        if end>self.t:
            super().sleep(end - self.t)
            self.t = end


class SimTask(sim.FakeTask):
    _patrol_waypoint_altitude = scan.SpecialKiboScanTask._patrol_waypoint_altitude

    def loop(self, *, time_out, **kwargs):
        end = self.clock.t + time_out
        while self.clock.t < end:
            self.clock.sleep(min(.001, end-self.clock.t))
            yield None

    def _patrol_world_guard(self):
        return self.screen == 'world'

    def _diagnostic_screen(self, *args, **kwargs):
        return self.screen

    def _patrol_flight_state(self, label):
        return self.screen == 'world'

    def _special_flush(self):
        pass

    def get_game_hwnd(self):
        return 17

    def active_and_send_mouse_delta(self, dx, dy, **kwargs):
        assert not kwargs['activate']
        self.adapter.event('yaw', dx)
        return super().active_and_send_mouse_delta(dx, dy, **kwargs)


class PairedInput:
    def __init__(self, task):
        self.task = task
        self._input_lock = threading.RLock()
        self._pressed_keys = {}
        self.edges = []

    def event(self, kind, value):
        self.edges.append(dict(at=self.task.clock.monotonic(), kind=kind, value=value,
                               keys=sorted(self._pressed_keys), xy=self.task.world.position))

    @staticmethod
    def _key_identity(key):
        return key.lower()

    def send_key_down(self, key, *, activate):
        assert activate is False and key not in self._pressed_keys, key
        self._pressed_keys[key] = 1
        self.event('down', key)
        if key == 'w':
            self.task.world.holding = True
        if key == 's':
            self.task.world.brake_left = .12
        return True

    def send_key_up(self, key):
        if getattr(self, 'late_key', None)==key:
            # 模拟底层 up 确认阻塞，单个控制器锁内不可让同一 watchdog 重入。
            self.late_key=None
            clock=self.task.clock
            old=clock.poll; clock.poll=None
            try: clock.sleep(.40)  # 超过本版 .35s 的原松键确认上限。
            finally: clock.poll=old
        assert self._pressed_keys.pop(key, None), key
        self.event('up', key)
        if key == 'w':
            self.task.world.holding = False
        return True


def metrics(edges, record):
    """只按键边沿积分（不以报告中的 actual_mode 或计划时长冒充同持）。"""
    receipt = record.get('hold_receipt', {})
    start, end = receipt.get('pressed_at'), receipt.get('released_at')
    signed = record['altitude_seconds']
    key = 'space' if signed > 0 else 'ctrl'
    pair = [(i,e) for i,e in enumerate(edges) if e['value'] == key and
            ((e['kind'], e['at']) == ('down', start) or (e['kind'], e['at']) == ('up', end))]
    overlap = 0.; yaw = 0; breaks = 0; moved = None; kept = False
    if len(pair) == 2:
        (i,down),(j,up) = pair
        for a,b in zip(edges[i:j], edges[i+1:j+1]):
            if {'w', key} <= set(a['keys']):
                overlap += b['at']-a['at']
        yaw = sum(e['kind']=='yaw' and {'w',key} <= set(e['keys']) for e in edges[i:j])
        breaks = sum(e['kind']=='up' and e['value']=='w' for e in edges[i:j+1])
        moved = math.dist(down['xy'], up['xy']); kept = 'w' in up['keys']
    return dict(id=record['waypoint_id'], seconds=signed, status=record['status'], mode=record.get('actual_mode'),
                fallback=record.get('fallback_reason'), overlap_s=round(overlap, 6), yaw_while_both=yaw,
                w_releases=breaks, w_at_aux_up=kept, moved_world=moved, edge_pair=len(pair)==2,
                interruption_reason=record.get('interruption_reason'),hold_receipt=receipt)


def replay(*, panel=907, sign=1, fault=None, route_rows=PREFIX, dense=True, trace_prefix=None, map_rings=None,
           segment=None, recorded=True, setup=None, before_tick=None, after_tick=None,
           historical_state=None):
    route = [dict(point_id=k, x=x, y=y, altitude_seconds=s*(sign if i>1 or not dense else 1),
                  must_reach=(dense and i==0), **({'altitude_mode':'smooth'} if s and (i>1 or not dense) else {}))
             for i,(k,x,y,s) in enumerate(route_rows)]
    origin = DEPARTURE if dense else (route[0]['x'],route[0]['y'])
    heading = 70. if dense else 0.
    if segment:
        origin, heading = segment['origin'], segment['heading']
    world = sim.World(*origin, heading, camera=segment.get('camera', heading) if segment else heading,
                      speed=panel*.01*sim.U)
    clock = Scheduler(world)
    t = SimTask(world, clock, config={SCHEME_CONFIG_KEY:SCHEME_AA, CAMERA_COURSE_CONFIG_KEY:True,
                                      '飞行速度(单位)':panel})
    t.screen='world'; t.focus=17; t.enabled=True
    t.adapter = io = PairedInput(t)
    t.executor = SimpleNamespace(paused=False, exit_event=threading.Event(), interaction=io)
    t._patrol_recorded_path=recorded
    t._patrol_active_route_id='rec-99a6c519b849-all' if dense else 'calibration'
    boundary, holes = map_rings or ([(-500,-500),(3000,-500),(3000,3000),(-500,3000)], ())
    controller = CruiseTestController(boundary=boundary, holes=holes)
    sigma=(segment or {}).get('sigma', DEPARTURE_SIGMA if dense else 2*sim.U)
    controller.heading=world.camera
    error=None; fault_at=None; waiting=None; history=[]
    horizon=11 if dense else 1  # w89 完成时 w99 可能已经启动，不截断其回执。
    reached=False
    with ExitStack() as stack:
        stack.enter_context(patch.object(flight, 'time', clock))
        stack.enter_context(patch.object(scan, 'time', clock))
        stack.enter_context(patch.object(flight, 'win32gui', SimpleNamespace(GetForegroundWindow=lambda:t.focus)))
        f=t._flight=flight.FlightController(t)
        stack.callback(f.close)
        # 取代线程调度，不取代截止、权限检查、配对释放或回执的实现。
        f._watcher=SimpleNamespace(join=lambda **_:None)
        def poll():
            steps=iter((False,True))
            old=f._done
            try:
                f._done=SimpleNamespace(wait=lambda _:next(steps))
                f._watch_input()
            finally:
                f._done=old
        clock.poll=poll
        reader=sim.FakeReader(world)
        if segment and segment.get('reader'):
            reader=segment['reader'](world,clock)
        r=AAPatrolRunner(t,controller,route,SimpleNamespace(position=Point(*origin)),sigma,
            start_counter=0, clock=clock, reader=reader, localizer=sim.FakeLocalizer(world),
            odometry=sim.FakeOdometry(world,clock),pipeline_factory=lambda:Pipeline(InlineWorker),
            flight_status=lambda _:'airborne',pointer_io=(lambda:[0,0,0],lambda _:True))
        # 从真实 trace.meta 的起飞后入口开始；w1 是单独的原停车动作，不伪造已完成集合。
        r.cursor=segment['cursor'] if segment else (2 if dense else 1)
        if not segment and dense and trace_prefix is None:
            t._patrol_waypoint_altitude(route[1],1,Point(*origin),brake=False)
        r._start(origin,sigma,origin)
        r._resume()
        if setup:
            setup(r, t, clock, io)
        segment_track=[]
        divergence=None; trace_ticks=0; command={}
        if trace_prefix is not None:
            record=r._record
            def observe_command(now, st, cmd, frame, stamp):
                command.update(hold=cmd.hold, brake=cmd.brake, request=cmd.request, yaw=cmd.yaw_pixels)
                return record(now, st, cmd, frame, stamp)
            r._record=observe_command
        if trace_prefix is not None:
            # 只喂当帧已返回的原始读取；不借用未来定位或旧估计/决策。v15 没有保存原 VO。
            trace_meta,rows=trace_prefix
            offset=clock.t-trace_meta['started_at']
            current={}; last_guard=None
            def observe(frame, stamp):
                nonlocal last_guard
                reading=sim.ArrowReading(**current['arrow'])
                r._tick_arrow=reading
                if reading.accepted: r.est.observe_arrow(reading,stamp)
                fix=current['fix']
                if fix is not None:
                    params=dict(fix); params['elapsed']=params.pop('elapsed_ms',0)/1000
                    params['captured_at']+=offset
                    r._on_fix(sim.Fix(**params))
                guard=current['guard']
                if guard['stamp'] is not None and guard['stamp']!=last_guard:
                    r.guard.update(guard['stamp']+offset,guard['screen'],guard['flight'])
                    last_guard=guard['stamp']
            r._perceive=observe
            if historical_state:
                # 独立的控制输入重放（不是从箭头重新估计时的轨迹）。状态输入只限该 tick 实录字段；
                # 不能从同一行取派发结果、目标键或决定作为输入。
                estimate=r.est.state
                r.est.state=lambda now:historical_state(estimate(now),current)
            t._first_capture=lambda frame,previous:current['stamp']+offset
        try:
            for step in range(1800):
                if trace_prefix is not None:
                    if step>=len(rows): break
                    current=rows[step]; delta=current['t']+offset-clock.t
                    if delta<-.00001:
                        divergence=dict(t=current['t'],reason='control_elapsed_past_next_record')
                        break
                    clock.sleep(max(0.,delta)); trace_ticks+=1
                records=r.report.get('altitude_actions',())
                if segment and any(p['point_id']==segment['until'] for p in r.passed):
                    reached=True
                    break
                if (not segment and r.brain.cursor > horizon and horizon in t._patrol_altitude_done
                    and any(a['waypoint_index']==horizon and a['status']=='completed'
                            and a.get('hold_receipt',{}).get('release_confirmed') for a in records)):
                    reached=True
                    break
                before=clock.t
                pending_other=(fault!='queued_focus' or any(a['status']=='queued' for a in records))
                if r._vertical and fault and fault_at is None and pending_other:
                    fault_at=clock.monotonic()
                    if fault in ('focus','queued_focus'): t.focus=23
                    elif fault=='guard': t.screen='map'
                    elif fault=='late_up': io.late_key=f.vertical_hold_snapshot().key
                    elif fault=='deadline':
                        # 导航挂起，不提供新屏幕/箭头/定位；只调独立 watcher。
                        clock.sleep(max(0., r._vertical['evidence_until'] - clock.perf_counter()) + .05)
                        waiting=dict(at=clock.monotonic(),keys=sorted(io._pressed_keys))
                    else: raise ValueError(fault)
                if before_tick:
                    before_tick(r, t, clock, io)
                    before=clock.t
                edge_start=len(io.edges)
                holding_before='w' in io._pressed_keys
                try:
                    finished=r._tick(before) is not None
                finally:
                    if after_tick:
                        after_tick(r, t, clock, io)
                if finished: break
                history.append((round(clock.t,4),r.brain.cursor,r.brain.phase,r._vertical_fallback))
                if segment:
                    segment_track.append((clock.monotonic(),r.brain.cursor,*world.position,world.camera,world.holding))
                if trace_prefix is None:
                    clock.sleep(max(0.,r.TICK-(clock.t-before)))
                else:
                    if current.get('failure_boundary'):
                        divergence=dict(t=current['t'],reason='historical_fault_boundary',offline=dict(
                            **command,cursor=r.brain.cursor,keys=sorted(io._pressed_keys)))
                        break
                    expected=dict(cursor=current['cursor'],phase=current['phase'],keys=sorted(current['input']['owned_keys']),
                                  **{k:current[k] for k in ('hold','brake','request','yaw')})
                    actual=dict(cursor=r.brain.cursor,phase=r.brain.phase,keys=sorted(io._pressed_keys),**command)
                    if 'holding' in current:
                        expected['holding_before']=current['holding']
                        actual['holding_before']=holding_before
                    # 轨迹存的是命令 yaw；假后端的实际鼠标边沿也独立核查。
                    if 'yaw_dispatched' in current:
                        expected['yaw_dispatched']=current['yaw_dispatched']
                        actual['yaw_dispatched']=[e['value'] for e in io.edges[edge_start:] if e['kind']=='yaw']
                    if expected!=actual or current['request']:
                        divergence=dict(t=current['t'],reason='command_or_phase_boundary' if expected!=actual else 'blocking_request',
                                        original=expected,offline=actual)
                        break
            else: raise AssertionError('回放未在有界 tick 内退出')
        except (NavigationError,ActuatorError) as exc:
            error=str(exc)
        finally:
            r._shutdown()
        records=r.report.get('altitude_actions',[])
        assert not io._pressed_keys, io._pressed_keys
        return dict(panel=panel,sign=sign,fault=fault,fault_at=fault_at,watchdog_only=waiting,horizon_completed=reached,
                    published_passes=list(r.passed),segment_track=segment_track,
                    error=error,trace_ticks=trace_ticks,divergence=divergence,
                    actions=[metrics(io.edges,a) for a in records],passed=list(r.brain.passed),
                    done=sorted(t._patrol_altitude_done),edges=io.edges,history=history,
                    events=r.auto_report['events'],ui_overlap=_confirmed_w_overlap(records,r.auto_report['events']),
                    last_receipt=asdict(f.vertical_hold_snapshot()) if f.vertical_hold_snapshot() else None)


CALIBRATION=(('start',0.,0.,0.),('aux',150.,0.,1.1),('next',350.,9.,0.),('end',450.,15.,0.))


class ParallelReplayTests(unittest.TestCase):
    def assert_overlap(self, action):
        self.assertEqual((action['status'],action['mode'],action['edge_pair']),('completed','smooth',True),action)
        self.assertAlmostEqual(action['overlap_s'],abs(action['seconds']),delta=.03)
        self.assertEqual(action['w_releases'],0)
        self.assertTrue(action['w_at_aux_up'])
        self.assertGreater(action['moved_world'],0.)
        self.assertEqual(action['hold_receipt']['reason'],'deadline_expired')

    def test_both_signs_and_mount_speeds(self):
        for panel,sign in ((700,1),(907,-1)):
            with self.subTest(panel=panel,sign=sign):
                result=replay(panel=panel,sign=sign,route_rows=CALIBRATION,dense=False)
                self.assertIsNone(result['error']); self.assertEqual(result['done'],[1])
                self.assert_overlap(result['actions'][0])
                self.assertGreater(result['actions'][0]['yaw_while_both'],0)

    def test_guard_focus_and_stalled_navigation(self):
        for fault in ('focus','guard','deadline','late_up'):
            with self.subTest(fault=fault):
                rr=replay(fault=fault,route_rows=CALIBRATION,dense=False)
                self.assertIsNotNone(rr['fault_at']); self.assertTrue(rr['error'])
                self.assertFalse(rr['done']); self.assertFalse(rr['passed']); self.assertFalse(rr['published_passes'])
                self.assertEqual(rr['ui_overlap'],dict(ascend=0,descend=0,unproven=1))
                self.assertEqual(len(rr['actions']),1)
                self.assertTrue(rr['last_receipt']['release_confirmed'])
                self.assertEqual(rr['actions'][0]['status'],'interrupted')
                self.assertFalse(any(e['event']=='waypoint_passed' for e in rr['events']))
                if fault=='late_up': self.assertGreater(rr['last_receipt']['late_seconds'],.15)
                else: self.assertNotEqual(rr['last_receipt']['reason'],'deadline_expired')
                if fault=='deadline': self.assertEqual(rr['watchdog_only']['keys'],[])
                self.assertFalse(any(e['kind']=='down' and e['at']>=rr['fault_at'] for e in rr['edges']))

    def test_focus_loss_drops_proven_but_undispatched_queue(self):
        rr=replay(fault='queued_focus'); self.assertIsNotNone(rr['fault_at']); self.assertTrue(rr['error'])
        partial=[a for a in rr['actions'] if a['status']!='completed']
        self.assertEqual(partial[0]['status'],'interrupted'); self.assertTrue(partial[0]['edge_pair'])
        self.assertGreaterEqual(len(partial),2)
        self.assertTrue(all(a['status']=='not_dispatched' and not a['edge_pair'] for a in partial[1:]))
        denied={a['id'] for a in partial}
        self.assertFalse(denied & {p['point_id'] for p in rr['published_passes']})
        self.assertFalse(any(e['event']=='waypoint_passed' and e['point_id'] in denied for e in rr['events']))
        self.assertFalse(any(e['kind']=='down' and e['at']>=rr['fault_at'] for e in rr['edges']))

    def test_v15_geometry_ordered_parallel_actions(self):
        for panel,sign in ((907,1),(700,-1)):
            with self.subTest(panel=panel,sign=sign):
                rr=replay(panel=panel,sign=sign)
                self.assertIsNone(rr['error']); self.assertTrue(rr['horizon_completed'])
                actions=rr['actions']; self.assertEqual([a['id'] for a in actions],['w1',*IDS,'w99'])
                self.assertEqual((actions[0]['overlap_s'],actions[0]['mode']),(0.,'stopped'))
                ordered=['w25','w26','w39','w66',*IDS[2:],'w99']
                self.assertEqual([p['point_id'] for p in rr['passed']],ordered)
                self.assertEqual([p['point_id'] for p in rr['published_passes']],ordered)
                self.assertEqual(rr['ui_overlap'],dict(ascend=8 if sign>0 else 0,descend=8 if sign<0 else 0,unproven=0))
                prev=-math.inf; tokens=set(); proofs=[]
                for a in actions[1:]:
                    with self.subTest(id=a['id']): self.assert_overlap(a)
                    receipt=a['hold_receipt']
                    self.assertGreaterEqual(receipt['pressed_at'],prev)
                    self.assertNotIn(receipt['action_token'],tokens)
                    tokens.add(receipt['action_token']); prev=receipt['released_at']
                    proofs.append(next(p['captured_at'] for p in rr['passed'] if p['point_id']==a['id']))
                self.assertTrue(all(a<b for a,b in zip(proofs,proofs[1:])))
                done_events={e['cursor']:e['at'] for e in rr['events'] if e['event']=='aa_smooth_altitude_done'}
                published=[e for e in rr['events'] if e['event']=='waypoint_passed']
                self.assertEqual([e['point_id'] for e in published],ordered)
                for e in published:
                    if e['point_id'] in (*IDS,'w99'):
                        self.assertGreaterEqual(e['at'],done_events[e['cursor']])


if __name__=='__main__':
    unittest.main()
