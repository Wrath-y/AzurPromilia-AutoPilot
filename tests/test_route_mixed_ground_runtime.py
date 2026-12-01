"""单执行器飞行→陆行→飞行的Mock交接，保留全局游标和TP消费次数。"""
from types import SimpleNamespace
import unittest

from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.pipeline import InlineWorker, Pipeline
from src.autopilot import SCHEME_AA, SCHEME_CONFIG_KEY
from src.map.geometry import Point
from src.map.wasd_navigation import Context, Measurement
from tests import test_autopilot_runtime as sim


class MixedGroundTests(unittest.TestCase):
    def test_handoff_releases_quiesces_walks_reanchors_and_continues_without_teleport(self):
        world = sim.World()
        clock = sim.FakeClock(world)
        task = sim.FakeTask(world, clock, config={SCHEME_CONFIG_KEY: SCHEME_AA})
        task._wasd_context = Context('mock-map', 'camera', 'speed', 'session')
        rows = [dict(point_id='tp', x=0., y=0.), dict(point_id='air', x=100., y=0.),
                dict(point_id='ground', x=180., y=0., ground_arrival=True),
                dict(point_id='end', x=320., y=0.)]
        calls = []
        def walk(controller, camera, route, cursor, measurement, error):
            self.assertFalse(task._flight._held_keys)
            self.assertEqual(cursor, 2)
            calls.append('walk')
            clock.sleep(.2)
            world.x = route[cursor]['x']
            world.speed = 0.
            return Measurement(Point(*world.position), clock.t, 'walk-1', task._wasd_context,
                               False, 'dead_reckoning'), sim.U
        task._patrol_walk_leg = walk
        task._patrol_takeoff = lambda: calls.append('takeoff')
        runner = AAPatrolRunner(task, sim.FakeController(0.), rows,
            SimpleNamespace(position=Point(0., 0.)), sim.U, start_counter=0,
            clock=clock, localizer=sim.FakeLocalizer(world), reader=sim.FakeReader(world),
            odometry=sim.FakeOdometry(world, clock), pipeline_factory=lambda: Pipeline(InlineWorker),
            flight_status=lambda _: 'airborne', input_allowed=lambda _: True,
            pointer_io=(lambda: [0, 0, 0], lambda _: True))
        runner.cursor = 1
        runner._start((0., 0.), sim.U, (0., 0.))
        runner._resume()
        result = None
        try:
            for _ in range(1200):
                result = runner._tick(clock.t)
                if result is not None:
                    break
                clock.sleep(runner.TICK)
            self.assertIsNotNone(result)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(calls, ['walk', 'takeoff'])
            self.assertEqual([p['point_id'] for p in runner.passed], ['air', 'ground', 'end'])
            self.assertEqual(runner.auto_report['ground_handoffs'][0]['tp_consumed'], False)
            self.assertEqual(runner.auto_report['ground_handoffs'][0]['end_cursor'], 3)
            self.assertGreater(world.x, 280.)
        finally:
            runner._shutdown()
        self.assertFalse(task._flight._held_keys)
