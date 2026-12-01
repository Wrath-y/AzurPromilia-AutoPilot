"""派生AA真实决策与Mock物理、辅助键所有者回执的集成验收。"""
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

from src.autopilot import SCHEME_AA, SCHEME_CONFIG_KEY
from src.autopilot.recorded_feedback_runner import RecordedFeedbackRunner
from src.autopilot.pipeline import InlineWorker, Pipeline
from src.map.geometry import Point
from src.map.recorded_route_edit import preview_edit
from tests import test_autopilot_runtime as sim


class FeedbackClock(sim.FakeClock):
    owner = None

    def sleep(self, seconds):
        end = self.t + max(0., seconds)
        while self.t < end - 1e-10:
            super().sleep(min(.005, end - self.t))
            if self.owner is not None:
                self.owner.check()


class AuxiliaryIO:
    def __init__(self, task):
        self.task = task
        self.held, self.edges = {}, []
        self.focus = True

    def allowed(self):
        return self.focus

    def idle(self):
        return not self.held

    def down(self, key, permission):
        if not permission():
            return False
        if key in self.held:
            return False
        self.held[key] = self.task.clock.t
        self.edges.append(('down', key, self.task.clock.t, self.task.world.position))
        return True

    def up(self, key):
        if key not in self.held:
            return False
        self.held.pop(key)
        self.edges.append(('up', key, self.task.clock.t, self.task.world.position))
        return True

    def close(self):
        pass


def route():
    samples = [dict(t=float(i), x=float(i * 40), y=float(100 if i in (2, 3) else 0),
                    phase='air', segment=0, heading=0.) for i in range(9)]
    track = dict(version=1, reference_speed=907, duration=8., samples=samples,
        intervals=[dict(id='w', key='W', start=0., end=8., phase='air', segment=0),
                   dict(id='up', key='Space', start=1., end=3., phase='air', segment=0),
                   dict(id='down', key='Ctrl', start=3., end=4., phase='air', segment=0)],
        turns=[dict(t=2., dx=500, dy=0, segment=0)], turn_source='raw_relative', issues=[])
    original = dict(id='r-feedback', name='弯曲源', input_track=track, follow_mode='recorded_path',
        waypoints=[dict(id=f'w{i}', track_t=s['t'], x=s['x'], y=s['y']) for i, s in enumerate(samples)])
    candidate = deepcopy(original)
    candidate['waypoints'] = [p for i, p in enumerate(candidate['waypoints']) if i not in (2, 3)]
    candidate['recorded_edit'] = dict(version=1, source_digest='', spans=[dict(id='e', start_t=1.,
        end_t=4., start_id='w1', end_id='w4')])
    return preview_edit(original, candidate)['route']


class FeedbackRunnerTests(unittest.TestCase):
    def test_actual_motion_is_straight_net_height_distributed_and_raw_mouse_not_sent(self):
        world = sim.World(speed=9.07 * sim.U)
        clock = FeedbackClock(world)
        task = sim.FakeTask(world, clock, config={SCHEME_CONFIG_KEY: SCHEME_AA})
        task._patrol_recorded_path = True
        task._patrol_active_route_id = 'r-feedback'
        task._patrol_deadline = 1000.
        task._patrol_action_done, task._patrol_action_unknown = set(), set()
        aux = AuxiliaryIO(task)
        options = dict(clock=clock, localizer=sim.FakeLocalizer(world), reader=sim.FakeReader(world),
            odometry=sim.FakeOdometry(world, clock), pipeline_factory=lambda: Pipeline(InlineWorker),
            flight_status=lambda _: 'airborne', input_allowed=lambda _: True,
            pointer_io=(lambda: [0, 0, 0], lambda _: True), auxiliary_io=aux)
        runner = RecordedFeedbackRunner(task, sim.FakeController(0.), route(),
            SimpleNamespace(position=Point(0., 0.)), 2 * sim.U, start_counter=0, **options)
        # 从首次TP接手后的原点进入，不伪造几何和辅助键完成量。
        runner.cursor = 1
        runner._start((0., 0.), 2 * sim.U, (0., 0.))
        clock.owner = runner._feedback_owner
        positions = []
        error = None
        try:
            runner._resume()
            for _ in range(1500):
                result = runner._tick(clock.t)
                positions.append(world.position)
                if result is not None:
                    self.assertEqual(result['status'], 'complete')
                    break
                clock.sleep(runner.TICK)
            else:
                self.fail(f'派生执行未在预算内结束 cursor={runner.brain.cursor} phase={runner.brain.phase} owner={runner._feedback_owner.error}')
        finally:
            runner._shutdown()
        self.assertTrue(positions)
        self.assertLess(max(abs(y) for x, y in positions), 1.)
        self.assertGreater(world.x, 250.)
        downs = [row for row in aux.edges if row[0] == 'down']
        self.assertTrue(downs)
        self.assertTrue(all(key == 'Space' for _, key, _, _ in downs))
        self.assertLess(min(xy[0] for _, _, _, xy in downs), 120.)
        held = sum(up[2] - down[2] for down, up in zip(aux.edges[::2], aux.edges[1::2]))
        self.assertGreaterEqual(held, .995)
        self.assertLess(held, 1.25)
        self.assertLess(abs(world.mouse_pixels), 100)
        self.assertFalse(aux.held)
        self.assertEqual(runner.auto_report['execution_mode'], 'derived_feedback')
