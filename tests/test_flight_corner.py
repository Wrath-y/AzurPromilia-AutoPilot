"""真实路线的局部离线弯道；不验证整条路线，也不发送设备输入。"""
from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path
import unittest

from src.autopilot.flight_nodes import FlightPilot, Observation
from src.autopilot.geometry import angle_diff, bearing, unit
from src.autopilot.guidance import project
from src.map.flight_corner import compile_corner
from src.map.flight_nodes import FlightNode, FlightPlan, VerticalAction, compile_nodes


FIXTURE = (Path(__file__).resolve().parents[1]
           / 'out/recorded-tolerant-35-local-20261123/selected-routes.json')
DT = .025
UNITS, SPEED, DELAY, RATE = 3.2768, 6., .15, 65.
START = 10.


def compile_bend(plan, index):
    return compile_corner(plan, index, speed=SPEED, delay=DELAY, rate=RATE, units=UNITS)


def translated(xy, direction, distance):
    return tuple(x+d*distance for x, d in zip(xy, direction))


def longitudinal(xy, origin, direction):
    return sum((x-x0)*d for x, x0, d in zip(xy, origin, direction))


def distance_to(xy, a, b):
    return math.dist(xy, project(xy, a, b)[1])


def local_plan(source, index):
    # 保留 a/b/c 与松键后的一个源节点；W 起点到 a 仅用等里程的切线引入，
    # 不把更早的转向假装成已仿真。保留原升降起止锚点、时长与来源 ID。
    a, b, c = source.nodes[index-1:index+2]
    begin = next(i for i, n in enumerate(source.nodes) if n.t == source.forward_start)
    last = index+2
    t0, t1 = source.nodes[begin].t, source.nodes[last].t
    along_source = source.progress
    incoming = unit(bearing(b.xy[0]-a.xy[0], b.xy[1]-a.xy[1]))
    nodes = tuple(replace(n, t=n.t-t0, xy=(
        translated(a.xy, incoming, along_source[i]-along_source[index-1]) if i < index-1 else n.xy
    )) for i, n in enumerate(source.nodes[begin:last+1], begin))
    actions = tuple(replace(action, start_t=action.start_t-t0, end_t=action.end_t-t0)
                    for action in source.actions if action.start_t < t1 and t0 < action.end_t)
    return replace(source, nodes=nodes, actions=actions, until=t1-t0, forward_start=0.,
                   forward_end=source.forward_end-t0,
                   gaps=tuple((max(lo, t0)-t0, min(hi, t1)-t0) for lo, hi in source.gaps
                              if lo < t1 and t0 < hi)), index-begin


class Motion:
    """固定步长 Mock：延迟执行有界角位移；course 只来自相邻位置之差。"""

    def __init__(self, xy, heading, *, delay=DELAY):
        ticks = round(delay/DT)
        assert ticks > 0 and math.isclose(ticks*DT, delay)
        self.queue = deque([0.]*ticks)
        self.xy, self.heading = xy, heading
        self.course = None
        self.frame = 0

    @property
    def now(self):
        return START + self.frame*DT

    def observe(self):
        return Observation(self.now, self.frame, self.xy, 'air', .1, self.heading, self.course)

    def advance(self, intent):
        self.queue.append(intent.yaw)
        delta = max(-RATE*DT, min(RATE*DT, self.queue.popleft()))
        previous = self.xy
        if intent.forward:
            self.xy = translated(previous, unit(self.heading+delta/2), SPEED*UNITS*DT)
        self.course = None if self.xy == previous else bearing(self.xy[0]-previous[0], self.xy[1]-previous[1])
        self.heading = (self.heading+delta) % 360.
        self.frame += 1


class HistoricalFlightCornerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not FIXTURE.is_file():
            raise unittest.SkipTest(f'需要本机只读路线夹具：{FIXTURE}')
        route = json.loads(FIXTURE.read_bytes())['maps']['sprout_valley']['routes']['r-efed79f5']
        cls.source = compile_nodes(route['input_track'], route['waypoints'], until=20.)
        source_index = next(i for i, n in enumerate(cls.source.nodes) if 4.87 < n.t < 4.88)
        cls.source_index = source_index
        cls.plan, index = local_plan(cls.source, source_index)
        cls.corner = compile_bend(cls.plan, index)
        cls.action, = cls.plan.actions

    def rig(self, *, enable=True, delay=DELAY):
        kwargs = {'corner': self.corner} if enable else {}
        pilot = FlightPilot(self.plan, start=START, units=UNITS, **kwargs)
        return pilot, Motion(self.plan.nodes[0].xy, self.corner.incoming, delay=delay)

    def test_crop_keeps_original_corner_and_space_interval(self):
        corner, plan = self.corner, self.plan
        t0 = self.source.forward_start
        original = self.source.nodes[self.source_index-1:self.source_index+2]
        self.assertEqual(plan.nodes[corner.index-1:corner.index+2],
                         tuple(replace(n, t=n.t-t0) for n in original))
        action = self.source.actions[0]
        self.assertEqual((action.source_id, action.key, action.status), ('k2', 'Space', 'ready'))
        self.assertEqual(self.action, replace(action, start_t=action.start_t-t0, end_t=action.end_t-t0))
        self.assertLess(0., self.action.start_t)
        self.assertLess(self.action.start_t, plan.nodes[corner.index-1].t)
        self.assertEqual(self.action.end_t, plan.nodes[corner.index+1].t)
        self.assertLess(self.action.end_t, plan.until)
        self.assertLess(plan.until, self.source.until)
        self.assertAlmostEqual(corner.turn, 55.51, places=2)

    def test_default_pilot_rejects_the_same_bend_without_arc(self):
        pilot, motion = self.rig(enable=False)
        for _ in range(math.ceil(self.plan.until/DT)):
            intent = pilot.step(motion.observe(), motion.now)
            if not intent.forward:
                break
            motion.advance(intent)
        self.assertFalse(intent.forward)
        self.assertEqual(intent.reason, 'unverified_turn')
        self.assertEqual(intent.yaw, 0.)
        self.assertFalse(pilot.corner_passed)
        self.assertLess(intent.progress, self.plan.progress[self.corner.index])
        self.assertEqual(pilot.credited, [])

    def run_local(self, *, delay=DELAY, fault=None):
        pilot, motion = self.rig(delay=delay)
        corner = self.corner
        action = self.action
        outgoing = unit(corner.incoming+corner.turn)
        trace, presses, releases = [], [], []
        injected = False
        for _ in range(math.ceil(self.plan.until/DT)):
            fix = motion.observe()
            turn_in_progress = (fix.course is not None and
                                10. < angle_diff(fix.course, corner.incoming) < corner.turn-10.)
            if not injected and turn_in_progress and fault in ('stale', 'conflicting', 'spoofed_course'):
                self.assertFalse(pilot.corner_passed)
                if fault == 'stale':
                    fix = trace[-1][0]
                elif fault == 'conflicting':
                    fix = replace(fix, heading=(fix.heading+80.) % 360.)
                else:
                    # 同向镜头与航迹读数也不能覆盖真实位移方向。
                    wrong = (fix.course+80.) % 360.
                    fix = replace(fix, heading=wrong, course=wrong)
                injected = True
            previous_progress = pilot.progress
            intent = pilot.step(fix, motion.now)
            trace.append((fix, intent, pilot.corner_passed))
            if injected and fault != 'unknown_receipt':
                self.assertFalse(intent.forward, intent.reason)
                self.assertEqual((intent.yaw, intent.progress), (0., previous_progress))
                break
            if not intent.forward:
                break
            if intent.vertical is not None and not presses:
                presses.append(motion.now)
            if presses:
                expected_key = 'Space' if motion.now < presses[0]+action.seconds else None
                self.assertEqual(intent.vertical, expected_key, 'Space 必须连续保持到原时长后松开')
            if presses and not releases and motion.now >= presses[0]+action.seconds:
                self.assertEqual(intent.reason, 'await_release')
                # Mock 时钟独立于采样步长记录实际 up；在下一采样时回执。
                up_at = presses[0]+action.seconds
                self.assertLess(motion.now-up_at, DT)
                seconds = up_at-presses[0]
                releases.append((action.source_id, up_at, seconds))
                if fault != 'missing_receipt':
                    confirmed = fault != 'unknown_receipt'
                    if not confirmed:
                        self.assertFalse(pilot.corner_passed)
                        injected = True
                    self.assertIs(pilot.release_receipt(action.source_id, seconds, confirmed=confirmed), confirmed)
            elif fault != 'missing_receipt':
                self.assertNotEqual(intent.reason, 'await_release')
            if releases and pilot.corner_passed and longitudinal(
                    fix.xy, self.plan.nodes[corner.index+1].xy, outgoing) >= 0.:
                break  # 到达松键锚点；不把剩余航段算作已通过。
            motion.advance(intent)
        return pilot, motion, trace, presses, releases, injected

    def test_delayed_bounded_turn_exits_on_measured_course_with_continuous_w_and_one_space_up(self):
        pilot, _, trace, presses, releases, _ = self.run_local()
        corner = self.corner
        a, b, c = self.plan.nodes[corner.index-1:corner.index+2]
        outgoing = unit(corner.incoming+corner.turn)
        self.assertTrue(pilot.corner_passed, trace[-1][1])
        self.assertTrue(all(intent.forward for _, intent, _ in trace), trace[-1][1])
        self.assertEqual(len(presses), 1)
        self.assertEqual(len(releases), 1)
        source_id, up_at, seconds = releases[0]
        self.assertEqual((source_id, pilot.credited), (self.action.source_id, [self.action.source_id]))
        self.assertAlmostEqual(up_at-presses[0], self.action.seconds, places=12)
        self.assertAlmostEqual(seconds, self.action.seconds, places=12)
        self.assertGreaterEqual(longitudinal(trace[-1][0].xy, c.xy, outgoing), 0.)

        first_yaw = next(i for i, (_, intent, _) in enumerate(trace) if abs(intent.yaw) > 1e-8)
        first_turn = next(i for i, (fix, _, _) in enumerate(trace)
                          if abs(angle_diff(fix.heading, corner.incoming)) > 1e-8)
        self.assertAlmostEqual((first_turn-first_yaw-1)*DT, DELAY)
        self.assertLess(longitudinal(trace[first_yaw][0].xy, corner.entry, unit(corner.incoming)), 0.)
        self.assertLess(presses[0], trace[first_turn][0].stamp)
        self.assertLess(trace[first_turn][0].stamp, up_at)
        self.assertEqual(trace[first_turn][1].vertical, 'Space')

        exit_i = next(i for i, (_, _, passed) in enumerate(trace) if passed)
        before, at_exit = trace[exit_i-1][0], trace[exit_i][0]
        self.assertLess(longitudinal(before.xy, corner.exit, outgoing), 0.)
        self.assertGreaterEqual(longitudinal(at_exit.xy, corner.exit, outgoing), 0.)
        self.assertLessEqual(abs(angle_diff(at_exit.course, corner.incoming+corner.turn)), 15.)
        self.assertTrue(all(passed for _, _, passed in trace[exit_i:]))
        # 相对原两边的偏离，不把横差报告或圆弧计划本身当成实际轨迹证据。
        for fix, _, _ in trace[first_yaw:exit_i+1]:
            self.assertLessEqual(min(distance_to(fix.xy, a.xy, b.xy), distance_to(fix.xy, b.xy, c.xy)),
                                 1.6*UNITS)
        for (previous, old, _), (fix, intent, _) in zip(trace, trace[1:]):
            self.assertLessEqual(abs(angle_diff(fix.heading, previous.heading)), RATE*DT+1e-9)
            self.assertGreaterEqual(intent.progress, old.progress)
            self.assertAlmostEqual(math.dist(fix.xy, previous.xy), SPEED*UNITS*DT)

    def test_bad_measurements_mid_turn_never_advance_corner(self):
        for fault in ('stale', 'conflicting', 'spoofed_course'):
            with self.subTest(fault=fault):
                pilot, motion, trace, _, releases, injected = self.run_local(fault=fault)
                self.assertTrue(injected, trace[-1][1])
                self.assertFalse(pilot.corner_passed)
                self.assertEqual((releases, pilot.credited), ([], []))
                motion.advance(trace[-1][1])
                resumed = pilot.step(motion.observe(), motion.now)
                self.assertFalse(resumed.forward)
                self.assertEqual(resumed.progress, trace[-1][1].progress)
                self.assertFalse(pilot.corner_passed)

    def test_larger_realized_lag_fails_closed_before_exit(self):
        pilot, _, trace, presses, releases, _ = self.run_local(delay=.60)
        self.assertTrue(presses)
        self.assertTrue(any(abs(intent.yaw) > 1e-8 for _, intent, _ in trace))
        self.assertTrue(any(abs(angle_diff(fix.heading, self.corner.incoming)) > 1e-8
                            for fix, _, _ in trace))
        self.assertFalse(pilot.corner_passed)
        self.assertFalse(trace[-1][1].forward, trace[-1][1])
        self.assertEqual((trace[-1][1].yaw, releases, pilot.credited), (0., [], []))
        self.assertLess(trace[-1][1].progress, self.plan.progress[self.corner.index+1])

    def test_unknown_space_up_prevents_corner_passage_and_credit(self):
        pilot, _, trace, presses, releases, injected = self.run_local(fault='unknown_receipt')
        self.assertTrue(injected, trace[-1][1])
        self.assertEqual((len(presses), len(releases), pilot.credited), (1, 1, []))
        self.assertEqual(trace[-2][1].reason, 'await_release')
        self.assertEqual(trace[-1][1].reason, 'unknown_receipt')
        self.assertEqual((trace[-1][1].forward, trace[-1][1].yaw), (False, 0.))
        self.assertEqual(trace[-1][1].progress, trace[-2][1].progress)
        self.assertFalse(any(passed for _, _, passed in trace))
        self.assertFalse(pilot.corner_passed)


    def test_missing_space_up_does_not_credit_exit(self):
        pilot, _, trace, presses, releases, _ = self.run_local(fault='missing_receipt')
        self.assertEqual((len(presses), len(releases)), (1, 1))
        self.assertIn(trace[-1][1].reason, ('corner_release_unconfirmed', 'release_timeout'))
        self.assertFalse(trace[-1][1].forward)
        self.assertEqual(pilot.credited, [])
        self.assertFalse(pilot.corner_passed)


class FlightCornerCompilerTests(unittest.TestCase):
    def test_rejects_required_vertex_action_boundary_and_foldback(self):
        a = FlightNode(0., (0., 0.), 'air', 0)
        b = FlightNode(1., (6.*UNITS, 0.), 'air', 0)
        c = FlightNode(2., translated(b.xy, unit(56.), 6.*UNITS), 'air', 0)
        plan = FlightPlan((a, b, c), (), 2., (), (), 0., 2.)
        self.assertAlmostEqual(compile_bend(plan, 1).turn, 56.)
        for label, variant in (
                ('required', replace(plan, nodes=(a, replace(b, required=True), c))),
                ('action_start', replace(plan, actions=(VerticalAction('k2', 'Space', b.t, c.t, 1., 'ready', 'air'),))),
                ('action_end', replace(plan, actions=(VerticalAction('k2', 'Space', a.t, b.t, 1., 'ready', 'air'),))),
                ('foldback', replace(plan, nodes=(a, b, replace(c, xy=a.xy))))):
            with self.subTest(label=label), self.assertRaises(ValueError):
                compile_bend(variant, 1)
