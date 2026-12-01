"""短 pulse 的准入/物理截止合同；全假时钟、窗口和输入，不创建 OS 输入通道。"""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

with patch.dict('sys.modules', {'win32gui': Mock()}):
    from src.interaction import flight


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(seconds, 1e-9)


class FlightPulseDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.events = []
        self.dispatch_deadlines = []
        self.input_allowed = True
        self.interaction = SimpleNamespace(
            send_key_down=Mock(side_effect=self.key_down),
            send_key_up=Mock(side_effect=self.key_up))
        self.task = SimpleNamespace(
            enabled=True, get_game_hwnd=Mock(side_effect=AssertionError('禁止真实查窗')),
            executor=SimpleNamespace(paused=False, exit_event=threading.Event(),
                                     interaction=self.interaction),
            loop=Mock(side_effect=self.loop))
        for item in (patch.object(flight.time, 'monotonic', self.clock),
                     patch.object(flight.time, 'sleep', side_effect=self.clock.sleep),
                     patch.object(flight, 'game_input_allowed', side_effect=self.allowed),
                     patch.object(flight.threading, 'Thread',
                                  side_effect=AssertionError('禁止启动输入线程'))):
            item.start()
            self.addCleanup(item.stop)
        self.controller = flight.FlightController(self.task)
        self.controller._watcher = Mock()  # 按需手动推进 watchdog，不依赖真实调度。
        self.addCleanup(self.controller.close)

    def allowed(self, task):
        return (self.input_allowed and task.enabled and not task.executor.paused
                and not task.executor.exit_event.is_set())

    def key_down(self, key, **kwargs):
        self.assertEqual(kwargs, {'activate': False})
        self.events.append(('down', key, self.clock.now))
        self.dispatch_deadlines.append((self.controller._release_deadline,
                                        self.controller._pulse_deadline))
        return True

    def key_up(self, key):
        self.events.append(('up', key, self.clock.now))
        return True

    def loop(self, *, time_out, yield_frame, raise_if_time_out):
        self.assertFalse(yield_frame)
        self.assertFalse(raise_if_time_out)
        end = self.clock.now + time_out
        for _ in range(1000):
            if self.clock.now >= end:
                return
            yield None
        self.fail('假时钟下 pulse 未有界结束')

    def tick(self):
        done = Mock(wait=Mock(side_effect=[False, True]))
        with patch.object(self.controller, '_done', done):
            self.controller._watch_input()

    def pulse(self, guard=None):
        return self.controller.cardinal_pulse('S', .12, max_wall_seconds=.5,
                                              screen_guard=guard or (lambda: True))

    def assert_clean(self):
        self.assertFalse(self.controller._held_keys)
        self.assertIsNone(self.controller._release_deadline)
        self.assertIsNone(self.controller._pulse_deadline)
        self.assertFalse(self.controller._pulse_running)
        self.task.get_game_hwnd.assert_not_called()

    def test_slow_first_input_gate_does_not_spend_short_s_hold_duration(self):
        original = self.controller._allowed
        calls = []

        def slow_allowed():
            if not calls:
                self.clock.now += .13  # 大于 .12s；旧代码在首次 send 前报计划松键超时。
            calls.append(self.clock.now)
            return original()

        with patch.object(self.controller, '_allowed', side_effect=slow_allowed):
            pulse = self.pulse()
        self.assertIsNotNone(pulse)
        self.assertAlmostEqual(pulse.pressed_at, 100.13)
        self.assertAlmostEqual(self.dispatch_deadlines[0][0], 100.25)
        self.assertAlmostEqual(self.dispatch_deadlines[0][1], 100.63)
        self.assertAlmostEqual(pulse.requested_seconds, .12)
        # 原有 25% 提前释放裕度保留；只统计首 send 到已确认 up 的实际包络。
        self.assertAlmostEqual(pulse.held_seconds, .09)
        self.assertTrue(pulse.release_confirmed)
        self.assertIsNone(pulse.interruption_reason)
        self.assertEqual([e[:2] for e in self.events], [('down', 's'), ('up', 's')])
        self.assertFalse(self.controller._cancel.is_set())
        self.assert_clean()

    def test_admission_includes_screen_guard_and_input_gate_without_rebasing(self):
        def guard():
            self.clock.now += .35
            return True

        original = self.controller._allowed
        calls = []

        def gate():
            if not calls:
                self.clock.now += .16
            calls.append(self.clock.now)
            return original()

        with patch.object(self.controller, '_allowed', side_effect=gate):
            self.assertIsNone(self.pulse(guard))
        self.assertIn('准入超过时限', self.controller.last_pulse.interruption_reason)
        self.assertIsNone(self.controller.last_pulse.pressed_at)
        self.assertEqual(self.controller.last_pulse.held_seconds, 0.)
        self.interaction.send_key_down.assert_not_called()
        self.task.loop.assert_not_called()
        self.assert_clean()

    def test_exact_admission_deadline_rejects_without_sending(self):
        def guard():
            self.clock.now += .5
            return True

        self.assertIsNone(self.pulse(guard))
        self.assertIn('准入超过时限', self.controller.last_pulse.interruption_reason)
        self.assertEqual(self.events, [])
        self.assert_clean()

    def test_pair_uses_first_send_deadlines_and_actual_envelope(self):
        def down(key, **kwargs):
            accepted = self.key_down(key, **kwargs)
            if key == 'w':
                self.clock.now += .02
            return accepted

        self.interaction.send_key_down.side_effect = down
        pulse = self.controller.diagonal_pulse('WD', .2, max_wall_seconds=.5,
                                                screen_guard=lambda: True)
        self.assertIsNotNone(pulse)
        self.assertEqual(len(self.dispatch_deadlines), 2)
        self.assertEqual(self.dispatch_deadlines[0], self.dispatch_deadlines[1])
        self.assertAlmostEqual(self.dispatch_deadlines[0][0], 100.17)
        self.assertAlmostEqual(self.dispatch_deadlines[0][1], 100.5)
        self.assertAlmostEqual(self.events[1][2], 100.02)
        self.assertAlmostEqual(pulse.pressed_at, 100.)
        self.assertAlmostEqual(pulse.held_seconds, pulse.released_at - pulse.pressed_at)
        self.assertLessEqual(pulse.released_at, 100.17)
        self.assertTrue(pulse.release_confirmed)
        self.assert_clean()

    def test_second_key_gate_crossing_first_deadline_releases_without_second_send(self):
        original = self.controller._allowed
        held_checks = []

        def gate():
            if 'w' in self.controller._held_keys:
                held_checks.append(self.clock.now)
                if len(held_checks) == 1:  # 首键已发送；这次是第二键准入。
                    self.clock.now += .18
            return original()

        with patch.object(self.controller, '_allowed', side_effect=gate):
            self.assertIsNone(self.controller.diagonal_pulse(
                'WD', .2, max_wall_seconds=.5, screen_guard=lambda: True))
        self.assertEqual([e[:2] for e in self.events], [('down', 'w'), ('up', 'w')])
        self.assertIn('派发超过计划松键时限', self.controller.last_pulse.interruption_reason)
        self.assertAlmostEqual(self.controller.last_pulse.held_seconds, .18)
        self.task.loop.assert_not_called()
        self.assert_clean()

    def test_second_key_cannot_restart_after_watchdog_released_first_key(self):
        original = self.controller._down

        def down(key, **kwargs):
            if key == 'd':
                self.clock.now = 100.18
                self.tick()
                self.assertFalse(self.controller._held_keys)
            return original(key, **kwargs)

        with patch.object(self.controller, '_down', side_effect=down):
            self.assertIsNone(self.controller.diagonal_pulse(
                'WD', .2, max_wall_seconds=.5, screen_guard=lambda: True))
        self.assertEqual([e[:2] for e in self.events], [('down', 'w'), ('up', 'w')])
        self.assertIn('已被释放', self.controller.last_pulse.interruption_reason)
        self.assert_clean()

    def test_gate_cancellation_and_exit_block_every_following_key(self):
        original = self.controller._allowed
        held_checks = []

        def gate():
            accepted = original()
            if 'w' in self.controller._held_keys and not held_checks:
                held_checks.append(self.clock.now)
                self.task.executor.exit_event.set()
                self.clock.now += .04
            return accepted

        with patch.object(self.controller, '_allowed', side_effect=gate):
            self.assertIsNone(self.controller.diagonal_pulse(
                'WD', .2, max_wall_seconds=.5, screen_guard=lambda: True))
        self.assertEqual([e[:2] for e in self.events], [('down', 'w'), ('up', 'w')])
        self.assertTrue(self.controller._cancel.is_set())
        self.assertTrue(self.controller.last_pulse.release_confirmed)
        self.assert_clean()

    def test_second_send_return_keeps_first_deadline_and_releases_both_keys(self):
        def down(key, **kwargs):
            self.key_down(key, **kwargs)
            self.clock.now += .02 if key == 'w' else .16
            return True

        self.interaction.send_key_down.side_effect = down
        self.assertIsNone(self.controller.diagonal_pulse(
            'WD', .2, max_wall_seconds=.5, screen_guard=lambda: True))
        self.assertEqual(self.dispatch_deadlines[0], self.dispatch_deadlines[1])
        self.assertEqual([e[:2] for e in self.events],
                         [('down', 'w'), ('down', 'd'), ('up', 'd'), ('up', 'w')])
        self.assertAlmostEqual(self.controller.last_pulse.pressed_at, 100.)
        self.assertAlmostEqual(self.controller.last_pulse.held_seconds, .18)
        self.assertIn('派发返回超过计划松键时限', self.controller.last_pulse.interruption_reason)
        self.assertTrue(self.controller.last_pulse.release_confirmed)
        self.task.loop.assert_not_called()
        self.assert_clean()

    def test_slow_send_is_counted_from_call_entry_not_return(self):
        def down(key, **kwargs):
            accepted = self.key_down(key, **kwargs)
            self.clock.now += .04
            return accepted

        self.interaction.send_key_down.side_effect = down
        pulse = self.pulse()
        self.assertIsNotNone(pulse)
        self.assertAlmostEqual(pulse.pressed_at, 100.)
        self.assertAlmostEqual(self.dispatch_deadlines[0][0], 100.12)
        self.assertAlmostEqual(self.task.loop.call_args.kwargs['time_out'], .08)
        self.assertAlmostEqual(pulse.held_seconds, .09)
        self.assertLessEqual(pulse.released_at, 100.12)
        self.assert_clean()

    def test_send_return_after_planned_release_fails_and_releases_immediately(self):
        def down(key, **kwargs):
            self.key_down(key, **kwargs)
            self.clock.now += .13
            return True

        self.interaction.send_key_down.side_effect = down
        self.assertIsNone(self.pulse())
        receipt = self.controller.last_pulse
        self.assertAlmostEqual(receipt.pressed_at, 100.)
        self.assertAlmostEqual(receipt.released_at, 100.13)
        self.assertAlmostEqual(receipt.held_seconds, .13)
        self.assertIn('派发返回超过计划松键时限', receipt.interruption_reason)
        self.assertTrue(receipt.release_confirmed)
        self.task.loop.assert_not_called()
        self.assert_clean()

    def test_send_crossing_hard_wall_remains_failure_and_latches_cancel(self):
        def down(key, **kwargs):
            self.key_down(key, **kwargs)
            self.clock.now += .51
            return True

        self.interaction.send_key_down.side_effect = down
        self.assertIsNone(self.pulse())
        self.assertEqual(self.controller.last_pulse.interruption_reason, '超过按键硬性时限')
        self.assertAlmostEqual(self.controller.last_pulse.held_seconds, .51)
        self.assertTrue(self.controller.last_pulse.release_confirmed)
        self.assertTrue(self.controller._cancel.is_set())
        self.task.loop.assert_not_called()
        self.assert_clean()

    def test_send_crossing_heartbeat_keeps_1_8s_limit_without_renewal(self):
        def down(key, **kwargs):
            self.key_down(key, **kwargs)
            self.clock.now += 1.81
            return True

        self.interaction.send_key_down.side_effect = down
        self.assertIsNone(self.pulse())
        self.assertEqual(self.controller.HEARTBEAT_SECONDS, 1.8)
        self.assertEqual(self.controller._verified_at, 100.)
        self.assertIn('心跳超时', self.controller.interruption_reason)
        self.assertTrue(self.controller._cancel.is_set())
        self.assertAlmostEqual(self.controller.last_pulse.held_seconds, 1.81)
        self.task.loop.assert_not_called()
        self.assert_clean()

    def test_cancellation_during_slow_successful_gate_cannot_send(self):
        original = self.controller._allowed
        calls = []

        def gate():
            accepted = original()
            if not calls:
                self.clock.now += .13
                self.controller._cancel.set()
            calls.append(self.clock.now)
            return accepted  # 模拟调用中取消、返回仍是调用前的 True。

        with patch.object(self.controller, '_allowed', side_effect=gate):
            self.assertIsNone(self.pulse())
        self.interaction.send_key_down.assert_not_called()
        self.assertTrue(self.controller._cancel.is_set())
        self.assertIn('取消', self.controller.last_pulse.interruption_reason)
        self.assert_clean()

    def test_pause_during_slow_successful_gate_cannot_send(self):
        original = self.controller._allowed
        calls = []

        def gate():
            accepted = original()
            if not calls:
                self.clock.now += .13
                self.task.executor.paused = True
            calls.append(self.clock.now)
            return accepted

        with patch.object(self.controller, '_allowed', side_effect=gate):
            self.assertIsNone(self.pulse())
        self.interaction.send_key_down.assert_not_called()
        self.assertTrue(self.controller._cancel.is_set())
        self.assert_clean()

    def test_foreground_denial_never_dispatches_even_inside_admission_budget(self):
        self.input_allowed = False
        self.assertIsNone(self.pulse())
        self.interaction.send_key_down.assert_not_called()
        self.assertTrue(self.controller._cancel.is_set())
        self.assert_clean()

    def test_cancel_during_send_releases_and_does_not_allow_followup(self):
        def down(key, **kwargs):
            self.key_down(key, **kwargs)
            self.clock.now += .04
            self.controller._cancel.set()
            return True

        self.interaction.send_key_down.side_effect = down
        self.assertIsNone(self.pulse())
        self.assertEqual([e[:2] for e in self.events], [('down', 's'), ('up', 's')])
        self.assertAlmostEqual(self.controller.last_pulse.held_seconds, .04)
        self.assertTrue(self.controller.last_pulse.release_confirmed)
        self.assertIsNone(self.pulse())
        self.assertEqual(self.interaction.send_key_down.call_count, 1)
        self.assert_clean()

    def test_foreground_loss_during_send_releases_without_additional_sleep(self):
        def down(key, **kwargs):
            self.key_down(key, **kwargs)
            self.clock.now += .04
            self.input_allowed = False
            return True

        self.interaction.send_key_down.side_effect = down
        self.assertIsNone(self.pulse())
        self.assertIn('门控拒绝', self.controller.last_pulse.interruption_reason)
        self.assertAlmostEqual(self.controller.last_pulse.held_seconds, .04)
        self.assertTrue(self.controller.last_pulse.release_confirmed)
        self.assert_clean()

    def test_send_rejection_cannot_be_accepted_as_brake(self):
        self.interaction.send_key_down.return_value = False
        self.interaction.send_key_down.side_effect = None
        self.assertIsNone(self.pulse())
        self.assertIn('派发被拒绝', self.controller.last_pulse.interruption_reason)
        self.interaction.send_key_up.assert_called_once_with('s')
        self.assert_clean()

    def test_send_exception_releases_and_propagates(self):
        self.interaction.send_key_down.side_effect = RuntimeError('fake send failed')
        with self.assertRaisesRegex(RuntimeError, 'fake send failed'):
            self.pulse()
        self.interaction.send_key_up.assert_called_once_with('s')
        self.assertIn('脉冲异常', self.controller.last_pulse.interruption_reason)
        self.assert_clean()

    def test_failed_release_preserves_ownership_for_cleanup_retry(self):
        self.interaction.send_key_up.side_effect = None
        self.interaction.send_key_up.return_value = False
        with self.assertLogs(flight.__name__, level='ERROR'):
            self.assertIsNone(self.pulse())
        self.assertEqual(self.controller._held_keys, {'s'})
        self.assertFalse(self.controller.last_pulse.release_confirmed)
        self.assertIsNone(self.controller.last_pulse.released_at)
        self.assertTrue(self.controller._cancel.is_set())
        self.interaction.send_key_up.side_effect = self.key_up
        self.assertTrue(self.controller.release_all())
        self.assert_clean()

    def test_w_to_s_does_not_create_w_motion_and_following_hold_keeps_own_deadline(self):
        self.assertTrue(self.controller.start_direction('W', screen_guard=lambda: True))
        self.clock.now += .4
        self.controller.release_all()
        motion = self.controller.drain_direction_motion()
        self.assertTrue(motion)
        self.assertTrue(all(item.key == 'W' for item in motion))
        self.assertIsNotNone(self.pulse())
        self.assertEqual(self.controller.drain_direction_motion(), ())
        self.assert_clean()
        self.assertTrue(self.controller.hold('space', .2))
        receipt = self.controller.last_hold
        self.assertAlmostEqual(receipt.held_seconds, .2)
        self.assertEqual(receipt.reason, 'deadline_expired')
        self.assertTrue(receipt.release_confirmed)
        self.assert_clean()


if __name__ == '__main__':
    unittest.main()
