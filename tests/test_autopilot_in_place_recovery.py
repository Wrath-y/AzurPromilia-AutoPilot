"""原地重锚回归：使用假时钟、内存画面与模拟飞控。"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.autopilot.arrow import ArrowReading
from src.map.patrol_recovery import FailureCode, RouteExecutionFailure
from src.map.wasd_navigation import NavigationError
from test_autopilot_runtime import MAIN_ROUTE, U, make_runner, wp


class InPlaceRecoveryTests(unittest.TestCase):
    def test_run_recovers_from_lost_observations_and_finishes_at_verified_endpoint(self):
        runner, task, world, clock = make_runner([wp("tp", 0, 0), wp("end", 60, 0)])
        task._patrol_flight_state = mock.Mock(return_value=True)

        def no_fresh_frame(now):
            world.x, world.y = runner.waypoints[1].xy
            clock.sleep(runner.FRAME_MISS_ABORT + .1)
            runner._miss(clock.t, "截图时间戳重复")

        runner._tick = no_fresh_frame
        result = runner.run()
        self.assertEqual(result["status"], "complete")
        self.assertEqual([p["point_id"] for p in result["passed"]], ["tp", "end"])
        self.assertEqual(task._flight.count("start"), 0)

    def test_typed_reconfirm_timeout_reaches_route_retry_handler(self):
        runner, task, _, _ = make_runner([wp("tp", 0, 0), wp("end", 60, 0)])
        timeout = RouteExecutionFailure("重确认超时", code=FailureCode.RECONFIRM_TIMEOUT,
                                        cursor=1, confirmed=(), pulses=0, report=runner.auto_report)
        runner._tick = mock.Mock(side_effect=timeout)
        with self.assertRaises(RouteExecutionFailure) as caught:
            runner.run()
        self.assertIs(caught.exception, timeout)
        self.assertEqual(task.anchors, [])
        self.assertNotIn("in_place_recoveries", runner.auto_report)

    def recovery_runner(self, route=MAIN_ROUTE):
        runner, task, world, clock = make_runner(route)
        runner.cursor = 1
        runner._start(world.position, U, world.position)
        runner._resume()
        self.addCleanup(runner._shutdown)
        task._patrol_flight_state = mock.Mock(return_value=True)
        task._patrol_takeoff = mock.Mock()

        def fresh_frames(*, time_out, previous):
            # 保留采集至算法处理的延迟，区分采集时间与交付时间。
            for step in range(1, 4):
                clock.sleep(.1)
                yield task.next_frame(), previous + step * .1 - .04

        task._first_fresh_frames = mock.Mock(side_effect=fresh_frames)
        return runner, task, world, clock

    def test_recovery_needs_fresh_arrow_without_blind_movement(self):
        for screen, heading, slow in (("world", None, False), ("bigmap", 45., False), ("world", 45., True)):
            with self.subTest(screen=screen, heading=heading, slow=slow):
                runner, task, world, clock = self.recovery_runner()
                task.screens = [screen] * 3

                def read(frame):
                    if slow:
                        clock.sleep(1.)
                    return ArrowReading(heading=heading, sigma_deg=2.)

                runner.reader.read_frame = read
                task._flight.hold = mock.Mock()
                with self.assertRaisesRegex(NavigationError, "缺少新鲜"):
                    runner._in_place_recover("观测中断", 1, 3)
                task._flight.hold.assert_not_called()
                self.assertEqual(task._flight.count("start"), 0)
                self.assertEqual(world.mouse_pixels, 0)
                self.assertIsNone(runner.est.state(clock.t).arrow_captured_at)
                self.assertEqual([p["source"] for p in runner.est.recent_fixes], ["bigmap"])

    def test_recovery_resumes_from_source_stamp_and_preserves_advanced_cursor(self):
        runner, task, world, clock = self.recovery_runner()
        world.x, world.y = runner.waypoints[1].xy
        runner._in_place_recover("短时断帧", 1, 3)
        self.assertEqual((runner.cursor, runner.brain.cursor), (2, 2))
        self.assertEqual([p["point_id"] for p in runner.passed], ["a"])
        state = runner.est.state(clock.t)
        self.assertEqual(state.arrow_heading, world.heading)
        self.assertAlmostEqual(state.arrow_captured_at, clock.t - .04)
        self.assertEqual(runner._frame_stamp, state.arrow_captured_at)
        self.assertEqual(task._flight.count("start"), 0)

    def test_ground_recovery_uses_checked_takeoff_and_reads_heading_after_it(self):
        runner, task, _, clock = self.recovery_runner()
        task._patrol_flight_state.return_value = False
        task._patrol_takeoff.side_effect = lambda **kwargs: clock.sleep(1.)
        runner._in_place_recover("已落地", 1, 3)
        task._patrol_takeoff.assert_called_once_with(ascent=1.0)
        self.assertGreater(runner._frame_stamp, task._first_fresh_frames.call_args.kwargs["previous"])
        self.assertEqual(task._flight.count("start"), 0)

    def test_recovery_anchor_preserves_pending_action_and_terminal_arrival(self):
        for action in (True, False):
            with self.subTest(action=action):
                runner, task, world, _ = self.recovery_runner([
                    wp("tp", 0, 0), wp("end", 60, 0, altitude_seconds=1. if action else 0.)])
                world.x, world.y = runner.waypoints[1].xy
                task._patrol_flight_state.return_value = False
                result = runner._in_place_recover("断帧", 1, 3)
                task._first_fresh_frames.assert_not_called()
                task._patrol_takeoff.assert_not_called()
                self.assertEqual([p["point_id"] for p in runner.passed], ["end"])
                if action:
                    self.assertIsNone(result)
                    self.assertEqual(runner.brain._pending[0], "action")
                    self.assertEqual(runner.brain.phase, "action")
                else:
                    self.assertEqual(result["status"], "complete")
                    self.assertEqual(runner.cursor, 2)

    def test_recovery_cannot_extend_existing_budgets_or_clear_cancellation(self):
        runner, task, _, clock = self.recovery_runner()
        self.assertTrue(runner._can_in_place_recover(0, 3))
        self.assertFalse(runner._can_in_place_recover(3, 3))
        runner.brain._recovery_deadline = clock.t
        self.assertFalse(runner._can_in_place_recover(0, 3))
        runner.brain._recovery_deadline = None
        runner._reanchors = runner.MAX_REANCHORS
        self.assertFalse(runner._can_in_place_recover(0, 3))
        runner._reanchors = 0
        task._flight._cancel.set()
        self.assertFalse(runner._can_in_place_recover(0, 3))
        self.assertTrue(task._flight._cancel.is_set())
