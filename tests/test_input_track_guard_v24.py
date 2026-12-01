"""v24 录制控制专项；设备/前台/截图均为替身。实录前缀和合成未来分别验证。"""
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from src.map.input_timeline import Edge, ReplayDenied, Timeline, compile_timeline
from src.tasks import input_track_replay as rt
from src.tasks.input_track_guard import HOLD_SECONDS, NativeFixHold, ReplayRoom, source_reading

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/'out/live-replay-23-local-20261120'
RUN = 'f5e3699c23624d4cb48c62b3f5fb89df'
RID = 'rec-05843aad51af-all'
SUMMARY = EVIDENCE/f'ready/data/checkpoints/short_full_patrol/{RUN}/summary.json'
START_BOUNDS = (447906.3893531, 447906.3896085)
FAILED_XY = (1854.2967093354023, 986.3154253943626)
FAILED_SIGMA = 6.297571932524908
TOKEN = (RUN, 'sprout_valley', RID)


def observation(t, x, y=0., *, sigma=.04, seq=None, token=TOKEN, world=None, heading=None):
    return rt.Observation(t, (x, y), sigma, 'air', heading, t if world is None else world,
        source='input_track_sift', frame_seq=round(t*100)+1 if seq is None else seq,
        frame_id=round(t*100)+101 if seq is None else seq+100,
        run_id=RUN, map_id='sprout_valley', route_id=RID, token=token)


def line_plan(*, duration=1.2, yaw=.9):
    times = tuple(i/50 for i in range(round(duration*50)+1))
    samples = tuple(dict(t=t+5., x=10.*t, y=0., phase='air') for t in times)
    edges = (Edge(0., 'down', 'W', until=1.1), Edge(.2, 'down', 'Ctrl', until=1.),
             Edge(yaw, 'turn', (3, -2)), Edge(1., 'up', 'Ctrl'), Edge(1.1, 'up', 'W'))
    return Timeline(times, samples, edges, (), duration, 0., 0., frozenset(), 5.)


def room(*, boundary=None, holes=()):
    boundary = boundary or [(-100., -100.), (100., -100.), (100., 100.), (-100., 100.)]
    return ReplayRoom.freeze(NS(boundary=boundary, holes=holes), 907., 1.)


class IO:
    def __init__(self):
        self.events, self.held = [], set()

    def down(self, key, permit):
        if key in self.held or not permit():
            return False
        self.events.append(('down', key)); self.held.add(key)
        return True

    def up(self, key):
        self.events.append(('up', key)); self.held.remove(key)
        return True

    def turn(self, dx, dy, permit):
        if not permit():
            return False
        self.events.append(('turn', (dx, dy)))
        return True


class GuardRig:
    def __init__(self, *, local_room=None, yaw=.9):
        self.plan = line_plan(yaw=yaw)
        self.io = IO(); self.clock = [.714]
        self.owner = rt.Owner(self.io, lambda: True, 4., clock=lambda: self.clock[0])
        self.owner.valid_until = 1.14
        self.owner.held = {'W': 1.1, 'Ctrl': 1.}
        self.io.held = {'W', 'Ctrl'}
        self.report = {}
        first = observation(0., 0.)
        self.guard = NativeFixHold(self.plan, first, start=0., units=1.,
                                    room=local_room or room(), report=self.report)
        for i in range(1, 36):
            self.guard.accept(observation(i*.02, i*.2), self.owner)
        self.last = self.guard.history[-1]
        self.bad = observation(.71, 15.1, seq=80)

    def reject(self, bad=None, *, eligible=True):
        fix = bad or self.bad
        self.guard.rejection(fix, fix.stamp, now=self.clock[0], reason='原始轨道')
        return self.guard.begin(fix, fix.stamp, now=self.clock[0], owner=self.owner,
                                 processed=2, eligible=eligible)


class HoldTests(unittest.TestCase):
    def test_single_jump_keeps_old_lease_and_exact_key_ends_no_yaw_then_next_native_recovers(self):
        r = GuardRig(); ends = dict(r.owner.held); lease = r.owner.valid_until
        self.assertTrue(r.reject())
        self.assertEqual(r.owner.valid_until, lease); self.assertEqual(r.owner.held, ends)
        self.assertAlmostEqual(r.owner.hold_until, .83)
        self.assertEqual(r.guard.report['first_rejection']['source_t'], 5.71)
        # 独立调用设备提交也不能绕过冻结；原 up 仍可安全执行。
        with self.assertRaisesRegex(ReplayDenied, '不发新输入'):
            r.owner.apply(Edge(.714, 'turn', (7, 2)), 0.)
        self.assertEqual(r.io.events, [])
        r.owner.apply(Edge(.714, 'up', 'Ctrl'), 0.)
        self.assertEqual(r.io.events, [('up', 'Ctrl')]); self.assertEqual(r.owner.held, {'W': 1.1})
        recovery = observation(.74, 7.4, seq=81)
        rt.check_pose(r.plan, recovery, .74, units=1., now=.744)
        r.guard.verify_recovery(recovery, now=.744)
        r.guard.accept(recovery, r.owner)
        self.assertFalse(r.owner.suspended); self.assertEqual(r.owner.hold_until, math.inf)
        self.assertEqual(r.owner.valid_until, lease)
        self.assertEqual((r.guard.report['held'], r.guard.report['recovered']), (1, 1))
        self.assertNotIn(r.bad, r.guard.history)
        r.owner.close(); self.assertEqual(r.io.events, [('up', 'Ctrl'), ('up', 'W')])

    def test_continuous_drift_reverse_large_jump_and_missing_motion_stop(self):
        for case in ('second', 'continuous', 'reverse', 'large', 'source', 'short_history', 'scaled'):
            r = GuardRig()
            if case == 'second':
                self.assertTrue(r.reject()); r.clock[0] = .734
                bad = observation(.73, 15.3, seq=81)
            elif case == 'continuous':
                # 慢偏移刚越原门，不符合突跳，不能等下一帧。
                r.guard.history[-1] = replace(r.last, xy=(14.8, 0.))
                bad = r.bad
            elif case == 'reverse':
                bad = replace(r.bad, xy=(-1., 0.))
            elif case == 'large':
                bad = replace(r.bad, xy=(99., 0.))
            elif case == 'source':
                bad = replace(r.bad, source='relative')
            elif case == 'short_history':
                r.guard.history.clear(); r.guard.history.append(r.last); bad = r.bad
            else:
                r.guard.plan = replace(r.plan, scaled_seconds=.4); bad = r.bad
            self.assertFalse(r.reject(bad), case)
            r.owner.abort(case); r.owner.close(); self.assertFalse(r.io.held)
            self.assertFalse(any(kind in ('down', 'turn') for kind, _ in r.io.events))

    def test_boundary_hole_original_tube_and_next_input_are_independent_hard_walls(self):
        near = room(boundary=[(-100., -.2), (100., -.2), (100., 100.), (-100., 100.)])
        hole = room(holes=[[(7., -.1), (7.2, -.1), (7.2, .1), (7., .1)]])
        for local in (near, hole):
            r = GuardRig(local_room=local); self.assertFalse(r.reject())
            self.assertIn('余量', r.guard.report['first_rejection']['hold_rejection'])
            r.owner.close()
        r = GuardRig(); r.guard.history[-1] = replace(r.last, xy=(13.5, 0.))
        self.assertFalse(r.reject(replace(r.bad, xy=(15.1, 1.)))); r.owner.close()
        r = GuardRig(yaw=.75); self.assertTrue(r.reject())
        self.assertEqual(r.owner.hold_until, .75)
        r.clock[0] = .75
        with self.assertRaisesRegex(ReplayDenied, '绝对截止'):
            r.owner.check()
        self.assertEqual(r.io.events, [('up', 'W'), ('up', 'Ctrl')]); r.owner.close()

        r = GuardRig(yaw=.73); self.assertTrue(r.reject())
        self.assertEqual(r.owner.hold_until, .73)
        recovery = observation(.72, 7.2, seq=81)
        r.guard.verify_recovery(recovery, now=.724); r.guard.accept(recovery, r.owner)
        r.clock[0] = .73
        r.owner.apply(Edge(.73, 'turn', (3, -2)), 0.)
        self.assertEqual(r.io.events, [('turn', (3, -2))]); r.owner.close()

    def test_identity_duplicate_world_expiry_cancel_deadline_and_no_rolling_extension(self):
        for case in ('token', 'seq', 'phase', 'old_world', 'lease', 'cancel', 'deadline', 'timeout'):
            r = GuardRig()
            if case in ('token', 'seq', 'phase', 'old_world', 'lease'):
                bad = r.bad
                if case == 'token': bad = replace(bad, token=('other',))
                if case == 'seq': bad = replace(bad, frame_seq=r.last.frame_seq)
                if case == 'phase': bad = replace(bad, phase='ground')
                if case == 'old_world': bad = replace(bad, world_stamp=.1)
                if case == 'lease': r.owner.valid_until = r.clock[0]
                self.assertFalse(r.reject(bad)); r.owner.abort(case)
            else:
                self.assertTrue(r.reject())
                if case == 'cancel': r.owner.allowed = lambda: False
                elif case == 'deadline': r.owner.deadline = r.clock[0]
                else: r.clock[0] = r.owner.hold_until
                with self.assertRaises(ReplayDenied): r.owner.check()
            r.owner.close(); self.assertFalse(r.io.held)
            self.assertFalse(any(kind in ('down', 'turn') for kind, _ in r.io.events))
        r = GuardRig(); self.assertTrue(r.reject())
        until = r.owner.hold_until
        for bad in (r.bad, replace(r.bad, stamp=.72, frame_seq=81)):
            r.guard.rejection(bad, bad.stamp, now=.725, reason='连续偏轨')
            self.assertFalse(r.guard.begin(bad, bad.stamp, now=.725, owner=r.owner,
                                           processed=2, eligible=True))
            self.assertEqual(r.owner.hold_until, until)
        recovery = observation(.74, 7.4, seq=82)
        r.guard.verify_recovery(recovery, now=.745); r.guard.accept(recovery, r.owner)
        self.assertFalse(r.reject(observation(.76, 15.6, seq=83)))
        self.assertIn('滚动', r.guard.report['last_rejection']['hold_rejection']); r.owner.close()

    def test_scheduled_raw_yaw_during_hold_stops_at_original_due_without_delay_or_resend(self):
        r = GuardRig(yaw=.75); self.assertTrue(r.reject())
        diagnostics = rt.dispatch_diagnostics()
        def wait(seconds):
            r.clock[0] += seconds
        with self.assertRaisesRegex(ReplayDenied, '绝对截止'):
            rt.dispatch_edges(NS(edges=r.plan.edges[2:]), r.owner, 0.,
                              lambda edge: not r.owner.suspended, wait, diagnostics,
                              lambda: r.clock[0])
        self.assertAlmostEqual(r.clock[0], .75)
        failure = diagnostics['first_failure']
        self.assertEqual((failure['kind'], failure['state'], failure['due_at'], failure['send_at']),
                         ('turn', 'not_sent', .75, None))
        self.assertEqual(r.io.events, [('up', 'W'), ('up', 'Ctrl')]); r.owner.close()

    def test_freeze_refuses_an_inflight_device_submission_and_late_native_result(self):
        r = GuardRig(); r.owner.submitting = True
        self.assertFalse(r.reject()); self.assertFalse(r.owner.suspended)
        r.owner.close()
        r = GuardRig(); self.assertTrue(r.reject())
        deadline = r.owner.hold_until
        future = observation(.74, 7.4, seq=81)
        with self.assertRaisesRegex(ReplayDenied, '绝对截止'):
            r.guard.verify_recovery(future, now=deadline)
        self.assertEqual(r.owner.valid_until, 1.14); self.assertEqual(r.owner.hold_until, deadline)
        r.owner.close()

    def test_next_frame_must_be_native_independent_and_not_reanchor_wrong_way(self):
        for change in (dict(frame_seq=80), dict(frame_id=180), dict(source='prior'), dict(token=('other',)),
                       dict(stamp=.71), dict(xy=(-3., 0.)), dict(xy=(18., 0.))):
            r = GuardRig(); self.assertTrue(r.reject())
            fix = replace(observation(.74, 7.4, seq=81), **change)
            with self.assertRaises(ReplayDenied): r.guard.verify_recovery(fix, now=.744)
            self.assertEqual(r.guard.history[-1], r.last)
            r.owner.close()


class PlayTests(unittest.TestCase):
    def run_mock(self, mode):
        plan = line_plan(); io = IO(); report = {}; published = []; candidates = []
        start = time.perf_counter()
        state = dict(seen=False, sent_bad=False, recovered=False, cancelled=False, waiting=[])
        owner = rt.Owner(io, lambda: not state['cancelled'], start+4.)

        class Observer:
            room = room()
            def observe(self):
                time.sleep(.012)
                now = time.perf_counter(); elapsed = now-start
                seq = len(candidates)+1
                bad = False
                if elapsed >= .73 and not state['sent_bad'] and mode != 'normal':
                    state['sent_bad'] = bad = True
                elif state['sent_bad'] and not state['recovered']:
                    state['waiting'].append((owner.valid_until, dict(owner.held), owner.suspended))
                    if mode == 'cancel': state['cancelled'] = True
                    if mode == 'stale': return None
                    if mode == 'continuous': bad = True
                    else: state['recovered'] = True
                fix = observation(now, 10.*min(elapsed, 1.2)+(8. if bad else 0.), seq=seq)
                candidates.append(fix)
                return fix
            def accept(self, fix):
                state['prior'] = fix
            def reject(self, fix):
                state['prior_at_rejection'] = state['prior']
                state['lease_at_rejection'] = owner.valid_until
                state['ends_at_rejection'] = dict(owner.held)
            def publish(self, fix, elapsed):
                published.append(fix)

        observer = Observer()
        initial = observation(start, 0., seq=0, heading=0.)
        if mode in ('continuous', 'stale', 'cancel', 'late_commit'):
            with self.assertRaises(ReplayDenied):
                rt.play(plan, owner, observer, initial, units=1., report=report)
        else:
            self.assertEqual(rt.play(plan, owner, observer, initial, units=1., report=report)['status'], 'complete')
        self.assertFalse(io.held)
        return plan, io, report, published, candidates, state

    def test_production_loop_normal_keeps_every_original_edge_and_arrow_is_optional(self):
        p, io, r, published, candidates, _ = self.run_mock('normal')
        self.assertEqual(io.events, [(e.kind, e.value) for e in p.edges])
        self.assertIsNone(r['pose_gate']['first_rejection']); self.assertTrue(published)
        self.assertTrue(all(fix.heading is None for fix in candidates))

    def test_production_loop_single_jump_recovers_without_bad_trace_arrival_prior_or_lease(self):
        p, io, r, pub, candidates, state = self.run_mock('single')
        self.assertEqual(io.events, [(e.kind, e.value) for e in p.edges])
        self.assertEqual((r['pose_gate']['held'], r['pose_gate']['recovered']), (1, 1))
        bad = r['pose_gate']['first_rejection']['measured']
        self.assertNotIn(bad['stamp'], [f.stamp for f in pub])
        self.assertNotEqual(state['prior_at_rejection'].stamp, bad['stamp'])
        lease, ends, suspended = state['waiting'][0]
        self.assertEqual(lease, state['lease_at_rejection']); self.assertEqual(ends, state['ends_at_rejection'])
        self.assertTrue(suspended)

    def test_final_commit_cannot_revive_a_lease_expired_during_recovery_review(self):
        original = NativeFixHold.verify_recovery
        def cross_deadline(guard, fix, *, now):
            original(guard, fix, now=now)
            if guard.pending is not None:
                # 模拟已核过下一原生帧后线程被调出，恢复时已越过原hold_until。
                time.sleep(.13)
        with patch.object(NativeFixHold, 'verify_recovery', cross_deadline):
            _, io, report, published, _, _ = self.run_mock('late_commit')
        self.assertEqual(report['pose_gate']['recovered'], 0)
        self.assertFalse(io.held)
        self.assertFalse(any(kind == 'turn' for kind, _ in io.events))

    def test_production_loop_continuous_cancel_and_missing_next_fix_release_once_and_no_future_yaw(self):
        for mode in ('continuous', 'cancel', 'stale'):
            _, io, r, pub, _, _ = self.run_mock(mode)
            self.assertEqual(r['pose_gate']['held'], 1)
            self.assertEqual(r['pose_gate']['recovered'], 0)
            self.assertEqual(io.events.count(('down', 'W')), 1); self.assertEqual(io.events.count(('up', 'W')), 1)
            self.assertEqual(io.events.count(('down', 'Ctrl')), 1); self.assertEqual(io.events.count(('up', 'Ctrl')), 1)
            self.assertFalse(any(kind == 'turn' for kind, _ in io.events))
            self.assertNotIn(r['pose_gate']['first_rejection']['measured']['stamp'], [f.stamp for f in pub])


class ObserverTests(unittest.TestCase):
    def make_observer(self):
        import numpy as np
        frame = np.zeros((1080, 1920, 3), np.uint8)
        clock = [10.]
        task = NS(_patrol_budget=lambda: None, _first_fresh_frames=lambda **_: iter([(frame, clock[0])]),
                  _classify_screen=lambda *a, **kw: NS(kind='world', source='ocr'),
                  ocr_engine=NS(status={'last_call': 'ok'}))
        ob = object.__new__(rt.TaskObserver)
        ob.task, ob.prior, ob.world_stamp, ob.stamp = task, (1., 2.), -math.inf, 0.
        ob.frame_seq, ob.display_fix = 0, None
        ob.hud = ob.bbox = None
        ob.display = NS(latest=None, map_id='sprout_valley', route_id=RID)
        ob.matcher = Mock(); ob.arrow = Mock(); ob.diagnostics = dict(max_ms={}, samples=0)
        ob.matcher.locate.side_effect = lambda f, t, **kw: NS(accepted=True, position=(3., 4.),
            sigma=.1, captured_at=t, backend='sift', to_dict=lambda: {})
        ob.arrow.read_frame.return_value = NS(accepted=True, heading=31., raw_heading=31., reason='')
        return ob, clock, frame

    def context(self, ob, clock):
        stack = ExitStack()
        stack.enter_context(patch.object(rt, 'CLOCK', side_effect=lambda: clock[0]))
        stack.enter_context(patch('src.image.world_frame_guard.check_world_hud',
            return_value=NS(accepted=True, reason='', to_dict=lambda: {})))
        stack.enter_context(patch('src.map.patrol_motion.fast_bigmap', return_value=False))
        stack.enter_context(patch('src.image.flight_pixel_detector.detect_flight_pixels', return_value=NS(status='airborne')))
        self.addCleanup(stack.close)
        return stack

    def test_live_default_reads_same_frame_heading_but_prior_changes_only_on_accept(self):
        ob, clock, frame = self.make_observer(); self.context(ob, clock)
        fix = ob.observe()
        self.assertEqual(fix.heading, 31.); self.assertIs(ob.arrow.read_frame.call_args.args[0], frame)
        self.assertEqual(ob.prior, (1., 2.)); ob.reject(fix)
        self.assertIsNone(ob.display_fix); self.assertEqual(ob.prior, (1., 2.))
        clock[0] += .02; next_fix = ob.observe()
        self.assertEqual(ob.matcher.locate.call_args.kwargs['prior'], (1., 2.))
        ob.accept(next_fix); self.assertEqual(ob.prior, next_fix.xy)
        with self.assertRaises(ReplayDenied): ob.accept(fix)

    def test_arrow_reject_error_and_slow_read_clear_heading_without_replacing_world_stamp(self):
        for mode in ('reject', 'error', 'slow'):
            ob, clock, frame = self.make_observer(); self.context(ob, clock)
            first = ob.observe(); first_world = first.world_stamp
            clock[0] += .03
            if mode == 'reject':
                ob.arrow.read_frame.return_value = NS(accepted=False, heading=None, raw_heading=256., reason='score')
            elif mode == 'error':
                ob.arrow.read_frame.side_effect = ValueError('test')
            else:
                def slow(frame):
                    clock[0] += .020
                    return NS(accepted=True, heading=31., raw_heading=31., reason='')
                ob.arrow.read_frame.side_effect = slow
            fix = ob.observe()
            self.assertEqual(fix.world_stamp, first_world); self.assertEqual(fix.expires, first.expires)
            self.assertIsNone(fix.heading); self.assertEqual(fix.xy, (3., 4.))
            self.assertEqual(ob.prior, (1., 2.))
            if mode == 'slow':
                self.assertEqual(ob.diagnostics['last']['heading_reason'], 'display_budget_exceeded')
                calls = ob.arrow.read_frame.call_count; clock[0] += .01
                again = ob.observe(); self.assertIsNone(again.heading)
                self.assertEqual(ob.arrow.read_frame.call_count, calls)

    def test_slow_arrow_display_work_cannot_extend_the_watchdog_key_deadline(self):
        ob, clock, frame = self.make_observer(); self.context(ob, clock)
        io = IO(); start = time.perf_counter()
        owner = rt.Owner(io, lambda: True, start+2.)
        owner.valid_until = start+1.
        owner.apply(Edge(0., 'down', 'W', until=.06), start)
        released, entered = threading.Event(), threading.Event()
        old_up = io.up
        def up(key):
            result = old_up(key); released.set(); return result
        io.up = up
        def slow(frame):
            entered.set()
            self.assertTrue(released.wait(.3))
            return NS(accepted=False, heading=None, raw_heading=231., reason='score')
        ob.arrow.read_frame.side_effect = slow
        # 观察者的离线时钟与持键时钟刻意分开；只用独立watchdog的真实deadline验收。
        owner.watcher.start()
        try:
            fix = ob.observe()
            self.assertTrue(entered.is_set()); self.assertTrue(released.is_set())
            self.assertIsNone(fix.heading); self.assertFalse(owner.held)
            self.assertEqual(io.events, [('down', 'W'), ('up', 'W')])
        finally:
            owner.close()

    def test_runtime_context_change_is_rejected_before_reading_or_accepting_a_candidate(self):
        ob, clock, frame = self.make_observer(); self.context(ob, clock)
        ob.task._input_track_display = ob.display
        ob.task._first_report = {}
        ob.task._first_out = Path('/mock-run')
        ob.task._patrol_map_id = 'sprout_valley'; ob.task._patrol_active_route_id = RID
        ob.task._paused_total = 0.; ob._token = ob._context()
        ob.task.metadata_for_frame = lambda f: NS(timestamp=clock[0], sequence=401)
        # 真实任务在类上提供元数据入口，这个替身也保留独立帧ID。
        type_task = type('FrameTask', (), {'metadata_for_frame': lambda t, f: NS(timestamp=clock[0], sequence=401)})
        changed = type_task(); changed.__dict__.update(vars(ob.task)); ob.task = changed
        fix = ob.observe(); self.assertEqual(fix.frame_id, 401)
        ob.task._paused_total = .01
        with self.assertRaisesRegex(ReplayDenied, '改变'): ob.accept(fix)
        clock[0] += .02
        with self.assertRaisesRegex(ReplayDenied, '改变'): ob.observe()
        self.assertEqual(ob.prior, (1., 2.))

    def test_source_time_interpolation_is_not_elapsed_plus_origin_under_scaling(self):
        p = replace(line_plan(), times=(0., 2.), samples=(dict(t=5., x=0., y=0., phase='air'),
                                                        dict(t=6., x=10., y=0., phase='air')))
        self.assertEqual(source_reading(p, 1.)['source_t'], 5.5)


def actual_prefix(start):
    summary = json.loads(SUMMARY.read_bytes())
    route = json.loads((EVIDENCE/'selected-routes.json').read_bytes())['maps']['sprout_valley']['routes'][RID]
    world = json.loads((EVIDENCE/'ready/data/assets/map/sprout_valley.json').read_bytes())
    plan = compile_timeline(route['input_track'], route['waypoints'], air_speed=907)
    rows = [r for r in summary['trajectory'] if r['kind'] == 'input_track_fix']
    observations = [observation(r['capture_timestamp'], r['x'], r['y'], sigma=r['uncertainty_world'],
                    seq=r['frame_seq'], world=min(447941.2386748, r['capture_timestamp'])) for r in rows]
    last = observations[-1]
    report = {}
    guard = NativeFixHold(plan, observations[0], start=start, units=summary['units_per_meter'],
        room=ReplayRoom.freeze(NS(boundary=world['boundary'], holes=world.get('holes', [])), 907., summary['units_per_meter']),
        report=report)
    owner = NS(held={'W': start+64.73907770001097, 'Ctrl': start+43.44828840001719},
               valid_until=last.expires, deadline=start+3600., suspended=False, hold_until=math.inf)
    for fix in observations[1:]:
        rt.check_pose(plan, fix, max(0., fix.stamp-start), units=summary['units_per_meter'], now=fix.stamp+.01,
                      check_phase=False)
        guard.accept(fix, owner)
    bad = observation(447941.3022594, *FAILED_XY, sigma=FAILED_SIGMA, seq=1326,
                      world=447941.2386748)
    bad = replace(bad, frame_id=1587)
    return summary, plan, guard, owner, observations, bad


@unittest.skipUnless(SUMMARY.is_file(), '本机未保留指定v23实录；独立Mock仍单独运行')
class ActualPrefixTests(unittest.TestCase):
    def test_frozen_actual_prefix_gate_bounds_only_no_claim_of_observed_recovery(self):
        self.assertEqual(hashlib.sha256(SUMMARY.read_bytes()).hexdigest(),
                         '7c96707f887c19ba82b4d5ab73c0da2225f05f837943fe4572d78fce64ad5f3d')
        for start in START_BOUNDS:
            summary, plan, guard, owner, rows, bad = actual_prefix(start)
            self.assertEqual(len(rows), 1321)
            with self.assertRaises(rt.PoseDeviation):
                rt.check_pose(plan, bad, bad.stamp-start, units=3.2768, now=bad.stamp+.0144, check_phase=False)
            row = guard.rejection(bad, bad.stamp-start, now=bad.stamp+.0144, reason='偏离原始轨道')
            self.assertTrue(guard.begin(bad, bad.stamp-start, now=bad.stamp+.0144,
                                       owner=owner, processed=1139, eligible=True))
            self.assertAlmostEqual(row['limit_world'], 26.2144)
            self.assertTrue(-.405 < row['margin_world'] < -.39)
            self.assertEqual(row['source_indices'], [200, 201]); self.assertEqual(row['measured']['frame_id'], 1587)
            self.assertLess(row['original_track_bound'], row['limit_world'])
            self.assertAlmostEqual(owner.hold_until, bad.stamp+HOLD_SECONDS)
            self.assertEqual(owner.valid_until, 447941.68867480004)
            self.assertEqual((guard.report['held'], guard.report['recovered']), (1, 0))
            self.assertEqual(rows[-1].stamp, 447941.2891203)
            # 实录 .105110 的一次跳峰在 .140098 独立帧回归；两张都是原有门内帧。
            jump = next(p for p in rows if p.stamp == 447941.1051103)
            back = next(p for p in rows if p.stamp == 447941.1400983)
            self.assertGreater(math.dist(jump.xy, back.xy), 14.)
            self.assertLess(summary['input_track_runs'][0]['dispatch_diagnostics']['recent'][-2]['late_ms'], 1.)

    def test_png_only_reproduction_is_separate_from_future_simulation(self):
        import cv2
        from src.autopilot.geometry import MINIMAP_RADIUS_PX
        from src.autopilot.localizer import CorridorImage, SiftCorridorLocalizer
        png = SUMMARY.parent/'failure_debug/5d2975df2a3d4377b6c4084dee0f07e9/latest_capture.png'
        self.assertEqual(hashlib.sha256(png.read_bytes()).hexdigest(),
                         'afea4728fab90ebe2ee105c4d5b29dc301df5dc62d784278faf3a69040bc2531')
        cv2.setNumThreads(1)
        base = cv2.imread(str(EVIDENCE/'ready/data/assets/map/sprout_valley.png'))
        frame = cv2.imread(str(png))
        self.assertEqual(hashlib.sha256(frame.tobytes()).hexdigest(),
                         '1fc0292c6afa59c345fbc77c7a4f8fc5b9a08d2df9625fdcc57ca9c4c411acb9')
        matcher = SiftCorridorLocalizer(CorridorImage.recording_grid(base, MINIMAP_RADIUS_PX/(60.*3.2768)),
                                        icon_mask_enabled=False)
        del base
        fix = matcher.locate(frame, 447941.3022594,
            prior=(1840.3855298034655, 994.767713990173), search_radius=180.)
        self.assertTrue(fix.accepted)
        self.assertAlmostEqual(fix.position[0], FAILED_XY[0], places=7)
        self.assertAlmostEqual(fix.position[1], FAILED_XY[1], places=7)
        self.assertAlmostEqual(fix.sigma, FAILED_SIGMA, places=7)
        self.assertEqual((fix.inliers, fix.second, fix.matches, fix.keypoints), (10, 1, 38, 118))

    def test_synthetic_future_after_actual_prefix_is_explicitly_not_observed_data(self):
        summary, plan, guard, owner, rows, bad = actual_prefix(sum(START_BOUNDS)/2.)
        guard.rejection(bad, bad.stamp-guard.start, now=bad.stamp+.0144, reason='合成未来的固定实录前缀')
        self.assertTrue(guard.begin(bad, bad.stamp-guard.start, now=bad.stamp+.0144,
                                   owner=owner, processed=1139, eligible=True))
        # 此帧只为边界合成，不来源于实录或PNG；原实录止于bad。
        future = replace(bad, stamp=bad.stamp+.035, xy=(1841., 995.), frame_seq=1327, frame_id=1588)
        rt.check_pose(plan, future, future.stamp-guard.start, units=3.2768, now=future.stamp+.01, check_phase=False)
        guard.verify_recovery(future, now=future.stamp+.01)
        guard.accept(future, owner)
        self.assertEqual(guard.report['recovered'], 1)
        self.assertNotIn(bad, guard.history)
        self.assertEqual(rows[-1].stamp, 447941.2891203)
