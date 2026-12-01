"""恢复成功202的控制节拍；真实Flight+假时钟/窗口/输入，不发真实输入。"""
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

with patch.dict('sys.modules', {'win32gui': Mock()}):
    from src.interaction import flight

from src.autopilot.actuator import ActuatorError
from src.autopilot.brain import Command
from tests.test_autopilot_runtime import make_runner, wp


class HistoricalHoldCadenceTests(unittest.TestCase):
    def setUp(self):
        self.runner, self.task, _, self.clock = make_runner(
            [wp('tp', 0, 0), wp('end', 200, 0)], heading_offset=0.)
        self.clock.monotonic = lambda: self.clock.t + 5000.
        self.events = []
        interaction = SimpleNamespace(
            send_key_down=Mock(side_effect=lambda key, **kw: self.events.append(('down', key, self.clock.t)) or True),
            send_key_up=Mock(side_effect=lambda key: self.events.append(('up', key, self.clock.t)) or True))
        self.task.enabled = True
        self.task.get_game_hwnd = Mock(return_value=7)
        self.task.executor = SimpleNamespace(paused=False, exit_event=threading.Event(), interaction=interaction)
        self.foreground = Mock(return_value=7)
        for item in (patch.object(flight.time, 'monotonic', self.clock.monotonic),
                     patch.object(flight.win32gui, 'GetForegroundWindow', self.foreground)):
            item.start()
            self.addCleanup(item.stop)
        self.controller = flight.FlightController(self.task)
        self.controller._watcher = Mock()
        self.addCleanup(self.controller.close)
        self.runner.flight = self.task._flight = self.controller
        self.runner.cursor = 1
        self.runner._start((0., 0.), 1., (0., 0.))
        self.runner._resume()
        self.addCleanup(self.runner.pipeline.stop)
        self.runner.brain = SimpleNamespace(cursor=1, phase='cruise', resume=Mock(),
                                            target=None, _stopped_at=None)

    def start_w(self):
        self.runner.guard.update(self.clock.t, 'world', 'airborne')
        self.runner._guard_check(self.clock.t)
        self.assertTrue(self.runner.act.hold(self.clock.t))
        self.runner.est.on_hold(True, self.clock.t)

    @staticmethod
    def command(*, hold=True, yaw=0):
        return Command(hold=hold, yaw_pixels=yaw)

    def watchdog_tick(self):
        with patch.object(self.controller, '_done', Mock(wait=Mock(side_effect=[False, True]))):
            self.controller._watch_input()

    def isolate_tick(self, command=None):
        runner = self.runner
        runner._check = Mock()
        runner._budget_cap = Mock(return_value=None)
        runner._drain = Mock()
        runner._capture = Mock(return_value=(None, None))
        runner._collect = Mock()
        runner._guard_check = Mock()
        runner.brain.tick = Mock(return_value=command or self.command(hold=False))
        runner._safety = Mock(side_effect=lambda now, state, cmd: cmd)
        runner._sync_brain = Mock()
        runner._publish = Mock()
        runner._record = Mock()

    def test_stale_source_defers_refresh_without_new_press_or_navigation_reset(self):
        self.start_w()
        verified = self.controller._verified_at
        self.clock.t = 100.5
        self.runner.guard.update(100.4, 'world', 'airborne')
        self.clock.t = 101.1
        self.runner._guard_check(self.clock.t)
        self.runner._actuate(self.clock.t, None, self.command(yaw=12))
        self.assertTrue(self.controller._held_keys)
        self.assertEqual(self.controller._verified_at, verified)
        self.assertEqual(self.runner.act.stats['refresh_deferred'], 1)
        self.assertEqual(self.runner.act.stats['yaw_calls'], 0)
        self.runner.brain.resume.assert_not_called()
        # 原0.9秒软释放仍有效，保持原心跳截止，不能用过期guard续命。
        self.clock.t = 101.401
        self.runner._guard_check(self.clock.t)
        self.assertFalse(self.controller._held_keys)
        self.runner.brain.resume.assert_called_once_with(self.clock.t, 'guard_stale')
        self.assertEqual(self.controller._verified_at, verified)
        self.assertFalse(self.controller._cancel.is_set())

    def test_stale_source_cannot_start_new_w(self):
        self.runner.guard.update(self.clock.t, 'world', 'airborne')
        self.clock.t += .7
        self.runner._actuate(self.clock.t, None, self.command())
        self.assertEqual(self.events, [])
        self.assertFalse(self.runner.est.heading.holding)

    def test_healthy_decisions_preserve_w_epoch_and_refresh_only_when_due(self):
        self.start_w()
        epoch = self.controller._direction_epoch
        for step in range(1, 41):
            self.clock.t = 100. + step*.1
            self.runner.guard.update(self.clock.t-.05, 'world', 'airborne')
            self.runner._actuate(self.clock.t, None, self.command())
            self.assertEqual(self.controller.direction_held, 'W')
            self.assertEqual(self.controller._direction_epoch, epoch)
        self.assertEqual([event[:2] for event in self.events], [('down', 'w')])
        self.assertEqual(self.runner.act.stats['refreshes'], 8)
        self.assertEqual(self.runner.act.stats['refresh_deferred'], 0)
        self.assertEqual(self.runner.auto_report['stats']['guard_releases'], 0)
        self.runner.brain.resume.assert_not_called()
        self.assertEqual(self.controller._verified_at, 5104.)

    def test_historical_request_cadence_and_actual_heartbeat_are_distinct(self):
        self.start_w()
        self.clock.t = 100.5
        self.runner.guard.update(self.clock.t, 'world', 'airborne')
        def delayed_guard():
            self.clock.t += .2
            return self.runner.guard.lenient()
        self.runner.act.guard = delayed_guard
        self.assertTrue(self.runner.act.hold(100.5))
        self.assertAlmostEqual(self.runner.act._last_refresh, 100.5)
        self.assertAlmostEqual(self.controller._verified_at, 5100.7)
        snapshot = self.runner.act.heartbeat_snapshot()
        self.assertAlmostEqual(snapshot['refresh_requested_at'], 100.5)
        self.assertAlmostEqual(snapshot['refresh_completed_at'], 100.7)
        self.assertAlmostEqual(snapshot['deadline_monotonic'], 5102.5)
        self.assertEqual(self.controller.HEARTBEAT_SECONDS, 1.8)

    def test_yaw_is_before_refresh_of_existing_w(self):
        self.start_w()
        self.clock.t = 100.5
        self.runner.guard.update(self.clock.t, 'world', 'airborne')
        def mouse(*args, **kwargs):
            self.assertEqual(self.controller._verified_at, 5100.)
            self.assertTrue(self.controller._held_keys)
            self.clock.t += .1
            return True
        self.task.active_and_send_mouse_delta = Mock(side_effect=mouse)
        self.runner._actuate(self.clock.t, None, self.command(yaw=12))
        self.task.active_and_send_mouse_delta.assert_called_once()
        self.assertAlmostEqual(self.controller._verified_at, 5100.6)
        self.assertTrue(self.controller._held_keys)

    def test_yaw_then_requested_release_matches_saved_runner_order(self):
        self.start_w()
        self.clock.t = 100.1
        def mouse(*args, **kwargs):
            self.assertTrue(self.controller._held_keys)
            self.events.append(('yaw', 12, self.clock.t))
            return True
        self.task.active_and_send_mouse_delta = Mock(side_effect=mouse)
        self.runner._actuate(self.clock.t, None, self.command(hold=False, yaw=12))
        self.assertEqual([event[0] for event in self.events], ['down', 'yaw', 'up'])
        self.assertFalse(self.controller._held_keys)

    def test_new_w_starts_after_yaw(self):
        self.runner.guard.update(self.clock.t, 'world', 'airborne')
        def mouse(*args, **kwargs):
            self.assertFalse(self.controller._held_keys)
            self.events.append(('yaw', 12, self.clock.t))
            self.clock.t += .1
            return True
        self.task.active_and_send_mouse_delta = Mock(side_effect=mouse)
        self.runner._actuate(self.clock.t, None, self.command(yaw=12))
        self.assertEqual([event[0] for event in self.events], ['yaw', 'down'])
        self.assertAlmostEqual(self.runner.act._last_refresh, 100.1)

    def test_true_heartbeat_expiry_cannot_be_revived_by_fresh_guard(self):
        self.start_w()
        self.clock.t = 101.81
        self.runner.guard.update(self.clock.t, 'world', 'airborne')
        with self.assertRaisesRegex(ActuatorError, '心跳超时'):
            self.runner.act.hold(self.clock.t)
        self.assertFalse(self.controller._held_keys)
        self.assertTrue(self.controller._cancel.is_set())
        self.assertEqual(self.controller._verified_at, 5100.)

    def test_pause_focus_and_cancel_do_not_become_deferred_refresh(self):
        self.start_w()
        self.task.executor.paused = True
        self.watchdog_tick()
        self.assertFalse(self.controller._held_keys)
        self.task.executor.paused = False
        with self.assertRaisesRegex(ActuatorError, '输入门控'):
            self.runner.act.hold(self.clock.t)
        self.assertFalse(self.controller.start_direction('W', screen_guard=lambda: True))

    def test_focus_loss_is_checked_before_refresh(self):
        self.start_w()
        self.clock.t += .5
        self.runner.guard.update(self.clock.t, 'world', 'airborne')
        self.foreground.return_value = 8
        with self.assertRaisesRegex(ActuatorError, '输入门控'):
            self.runner.act.hold(self.clock.t)
        self.assertFalse(self.controller._held_keys)
        self.assertEqual(self.controller._verified_at, 5100.)

    def test_tick_has_no_hidden_maintenance_before_capture_or_publish(self):
        self.start_w()
        self.clock.t = 100.5
        self.runner.guard.update(self.clock.t, 'world', 'airborne')
        self.isolate_tick(self.command())
        def capture(now):
            self.assertEqual(self.controller._verified_at, 5100.)
            return None, None
        self.runner._capture.side_effect = capture
        self.runner._publish.side_effect = lambda *args: self.assertAlmostEqual(self.controller._verified_at, 5100.5)
        self.runner._tick(self.clock.t)
        self.assertEqual(self.runner.act.stats['refreshes'], 1)
        self.assertNotIn('input_service', self.runner.auto_report['timing'])
        self.assertFalse(hasattr(self.runner, '_service_existing_hold'))

    def test_blocking_capture_still_triggers_independent_hard_watchdog(self):
        self.start_w()
        self.isolate_tick(self.command())
        def capture(now):
            self.clock.t += 1.81
            self.runner.guard.update(self.clock.t, 'world', 'airborne')
            self.watchdog_tick()
            return None, None
        self.runner._capture.side_effect = capture
        with self.assertRaisesRegex(ActuatorError, '心跳超时'):
            self.runner._tick(self.clock.t)
        self.assertTrue(self.controller._cancel.is_set())
        self.assertFalse(self.controller._held_keys)
        self.assertEqual(self.controller._verified_at, 5100.)

    def test_failed_capture_still_records_elapsed_time(self):
        self.isolate_tick()
        self.runner._resume = Mock()
        def capture(now):
            self.clock.t += .3
            raise RuntimeError('mock capture failed')
        self.runner._capture.side_effect = capture
        with self.assertRaisesRegex(RuntimeError, 'mock capture failed'):
            self.runner._loop()
        for stage in ('capture', 'control', 'tick'):
            self.assertAlmostEqual(self.runner.auto_report['timing'][stage]['max_seconds'], .3)
        self.assertEqual(self.events, [])

    def test_diagnostic_snapshot_does_not_refresh_input(self):
        self.start_w()
        self.clock.t += .2
        self.runner.recorder = SimpleNamespace(tick=Mock(), image=Mock())
        self.runner.auto_report['last_tick_timing'] = {'capture': .12}
        self.runner._record(self.clock.t, self.runner.est.state(self.clock.t), self.command(), None, None)
        row = self.runner.recorder.tick.call_args.args[0]
        self.assertEqual(row['input']['verified_at_monotonic'], 5100.)
        self.assertAlmostEqual(row['input']['heartbeat_age'], .2)
        self.assertEqual(self.controller._verified_at, 5100.)
        json.dumps(row, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
