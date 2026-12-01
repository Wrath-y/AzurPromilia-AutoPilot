"""转身松W后延迟刹车：仅假世界/假输入，守卫和原等待期限不得放宽。"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from src.autopilot import CAMERA_COURSE_CONFIG_KEY
from src.autopilot.brain import PIVOT
from tests.test_autopilot_predictive_recovery_runtime import wp
from tests.autopilot_settled_fixture import settled_runner
from tests import test_autopilot_settled_course as settled_tests


class DeferredBrakeTests(unittest.TestCase):
    def pending_turn(self):
        fixture = settled_tests.SettledCourseTests()
        brain, _, pressed = fixture.pressed_tap()
        requested = pressed + .36
        command = fixture.step(brain, requested, holding=True, speed=9., hold_seconds=.36)
        self.assertTrue(command.brake)
        released = requested + .02
        brain.observe_motion(epoch=1, pressed_at=pressed, ended_at=released,
                             released_at=released, release_confirmed=True)
        return fixture, brain, requested, released

    def test_released_turn_retries_brake_without_repressing_w(self):
        fixture, brain, requested, released = self.pending_turn()
        for at in (released+.05, released+.3):
            command = fixture.step(brain, at)
            self.assertTrue(command.brake)
            self.assertFalse(command.hold)
            self.assertEqual(brain.phase, PIVOT)
        self.assertEqual(brain._measured_turn['pulse']['release_requested'], requested)
        completed = released+.4
        brain.on_brake_completed(completed)
        command = fixture.step(brain, completed+.01)
        self.assertFalse(command.brake)
        self.assertFalse(command.hold)
        self.assertEqual(len(fixture.events(brain, 'settled_tap_released')), 1)

    def test_unconfirmed_release_reset_or_expired_budget_cannot_retry(self):
        for reason in ('unconfirmed', 'reset', 'expired'):
            with self.subTest(reason=reason):
                _, brain, requested, released = self.pending_turn()
                at = released+.1
                if reason == 'unconfirmed':
                    brain._motion_confirmed = False
                elif reason == 'reset':
                    brain.resume(at, 'paused')
                else:
                    at = requested+brain.cfg.stop_timeout_s+.001
                self.assertFalse(brain.pending_brake(at))

    def test_runtime_retries_only_current_released_turn_and_reports_skip(self):
        fixture, brain, requested, released = self.pending_turn()
        runner, task, world, clock = settled_runner(
            [wp('tp', 0, 0), wp('end', 100, 0)],
            config={CAMERA_COURSE_CONFIG_KEY: True})
        runner._start((0., 0.), 1., (0., 0.))
        self.addCleanup(runner.pipeline.stop)
        runner.brain = brain
        runner.act.strict = Mock(return_value=False)
        runner.est.heading.holding = True
        clock.t = released+.1
        command = fixture.step(brain, clock.t)
        runner._actuate(clock.t, None, command)
        self.assertFalse(runner.est.heading.holding)
        self.assertEqual(task._flight.count('pulse', 'S'), 0)
        self.assertIsNone(brain._brake_completed)
        self.assertIs(runner.auto_report['events'][-1]['tapped'], False)
        # 原同帧/前台守卫重新合格后，W已松仍允许当前转身请求补S。
        runner.act.strict.return_value = True
        clock.t += .15
        runner.guard.update(clock.t, 'world', 'airborne')
        command = fixture.step(brain, clock.t)
        runner._actuate(clock.t, None, command)
        self.assertEqual(task._flight.count('pulse', 'S'), 1)
        self.assertIsNotNone(brain._brake_completed)
        self.assertIs(runner.auto_report['events'][-1]['tapped'], True)
        self.assertIs(runner.auto_report['events'][-1]['retried_after_release'], True)
        self.assertFalse(world.holding)
        self.assertEqual(task._flight.count('start', 'W'), 0)
        fixture.step(brain, clock.t+.01)
        runner._actuate(clock.t+.01, None, SimpleNamespace(brake=True, hold=False, yaw_pixels=0))
        self.assertEqual(task._flight.count('pulse', 'S'), 1)

    def test_command_computed_before_expiry_cannot_send_after_expiry(self):
        fixture, brain, requested, released = self.pending_turn()
        command = fixture.step(brain, released+.1)
        runner, _, _, clock = settled_runner(
            [wp('tp', 0, 0), wp('end', 100, 0)],
            config={CAMERA_COURSE_CONFIG_KEY: True})
        runner._start((0., 0.), 1., (0., 0.))
        self.addCleanup(runner.pipeline.stop)
        runner.brain = brain
        runner.act.brake = Mock(return_value=True)
        clock.t = requested+brain.cfg.stop_timeout_s+.01
        runner._actuate(released+.1, None, command)
        runner.act.brake.assert_not_called()


if __name__ == '__main__':
    unittest.main()
