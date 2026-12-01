"""hold 独立截止合同；仅虚拟时钟和假交互，不构造真实输入控制器。"""
import dataclasses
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


class FlightHoldDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.events = []
        self.input_allowed = True
        self.interaction = SimpleNamespace(
            send_key_down=Mock(side_effect=self.key_down),
            send_key_up=Mock(side_effect=self.key_up))
        self.task = SimpleNamespace(
            enabled=True,
            executor=SimpleNamespace(paused=False, exit_event=threading.Event(), interaction=self.interaction),
            loop=Mock(side_effect=self.loop))
        for item in (patch.object(flight.time, 'monotonic', self.clock),
                     patch.object(flight.time, 'sleep', side_effect=self.clock.sleep),
                     patch.object(flight, 'game_input_allowed', side_effect=lambda task: (
                         self.input_allowed and task.enabled and not task.executor.paused
                         and not task.executor.exit_event.is_set()))):
            item.start()
            self.addCleanup(item.stop)
        self.controller = self.make_controller()

    def make_controller(self, **kwargs):
        controller = flight.FlightController(self.task, **kwargs)
        controller._watcher = Mock()  # 手动运行 watchdog 一轮，避免真实调度影响合同。
        self.addCleanup(controller.close)
        return controller

    def key_down(self, key, **kwargs):
        self.assertEqual(kwargs, {'activate': False})
        self.events.append(('down', key, self.clock.now))
        return True

    def key_up(self, key):
        self.events.append(('up', key, self.clock.now))
        return True

    def loop(self, *, time_out, yield_frame, raise_if_time_out):
        self.assertFalse(yield_frame)
        self.assertFalse(raise_if_time_out)
        deadline = self.clock.now + time_out
        for _ in range(1000):
            if self.clock.now >= deadline:
                return
            yield None
        self.fail('虚拟持键未按截止结束')

    def tick(self, controller=None):
        controller = controller or self.controller
        done = Mock(wait=Mock(side_effect=[False, True]))
        with patch.object(controller, '_done', done):
            controller._watch_input()

    def thread_call(self, call):
        results, errors = [], []
        def run():
            try:
                results.append(call())
            except BaseException as exc:
                errors.append(exc)
        worker = threading.Thread(target=run)
        worker.start()
        self.addCleanup(lambda: worker.join(2.))
        return worker, results, errors

    def test_seven_second_ascent_excludes_pre_guard_and_post_release_validation(self):
        calls = []
        def guard():
            calls.append(self.clock.now)
            if len(calls) == 1:
                self.clock.now += 1.2
            elif self.clock.now + .18 >= 108.2:
                self.clock.now = 108.2
                self.tick()
                self.assertNotIn('space', self.controller._held_keys)
                self.clock.now += 2.  # 截止后验证仍未返回，但键已松开。
            else:
                self.clock.now += .16
            return True
        self.assertTrue(self.controller.ascend(7., screen_guard=guard))
        receipt = self.controller.hold_snapshot()
        self.assertEqual(receipt.key, 'space')
        self.assertEqual(receipt.requested, 7.)
        self.assertAlmostEqual(receipt.pressed_at, 101.2)
        self.assertAlmostEqual(receipt.released_at, 108.2)
        self.assertAlmostEqual(receipt.held_seconds, 7.)
        self.assertTrue(receipt.release_confirmed)
        self.assertEqual(receipt.reason, 'deadline_expired')
        self.assertEqual(self.controller.last_hold, receipt)
        self.assertFalse(self.controller._cancel.is_set())
        self.assertIsNone(self.controller._hold_deadline)
        self.assertIsNone(self.controller._pulse_deadline)
        self.assertIsNone(self.controller._release_deadline)
        self.assertGreater(self.clock.now - 100., receipt.held_seconds)

    def test_blocked_guard_releases_on_watchdog_and_allows_followup_takeoff_altitude(self):
        entered, unblock = threading.Event(), threading.Event()
        calls = []
        def guard():
            calls.append(self.clock.now)
            if len(calls) > 1:
                entered.set()
                if not unblock.wait(2.):
                    raise AssertionError('测试 guard 未解除')
            return True
        worker, results, errors = self.thread_call(
            lambda: self.controller.hold('space', .25, screen_guard=guard))
        try:
            self.assertTrue(entered.wait(1.))
            self.clock.now = 100.25
            self.tick()
            self.assertTrue(worker.is_alive())
            receipt = self.controller.hold_snapshot()
            self.assertEqual(receipt.released_at, 100.25)
            self.assertEqual(receipt.reason, 'deadline_expired')
            self.assertTrue(receipt.release_confirmed)
            self.assertFalse(self.controller._held_keys)
            self.assertFalse(self.controller._cancel.is_set())
            self.clock.now += 2.
        finally:
            unblock.set()
            worker.join(2.)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(results, [True])
        self.assertTrue(self.controller.takeoff(screen_guard=lambda: True))
        self.assertTrue(self.controller.ascend(.2, screen_guard=lambda: True))
        self.assertTrue(self.controller.descend(.1))
        self.assertFalse(self.controller._cancel.is_set())
        self.assertFalse(self.controller._held_keys)

    def test_blocked_task_loop_cannot_delay_release(self):
        entered, unblock = threading.Event(), threading.Event()
        def blocked_loop(**kwargs):
            entered.set()
            if not unblock.wait(2.):
                raise AssertionError('测试 task.loop 未解除')
            return iter(())
        self.task.loop.side_effect = blocked_loop
        worker, results, errors = self.thread_call(lambda: self.controller.hold('ctrl', .3))
        try:
            self.assertTrue(entered.wait(1.))
            self.clock.now = 100.3
            self.tick()
            self.assertTrue(worker.is_alive())
            self.assertEqual(self.events, [('down', 'ctrl', 100.), ('up', 'ctrl', 100.3)])
            self.assertFalse(self.controller._cancel.is_set())
        finally:
            unblock.set()
            worker.join(2.)
        self.assertEqual(errors, [])
        self.assertEqual(results, [True])
        self.assertAlmostEqual(self.controller.last_hold.held_seconds, .3)

    def test_snapshot_is_frozen_does_not_refresh_and_retains_release_tail(self):
        self.assertIsNone(self.controller.last_hold)
        snapshots = []
        def guard():
            if 'space' in self.controller._held_keys:
                self.clock.now += .05
                verified = self.controller._verified_at
                snapshots.append(self.controller.hold_snapshot())
                self.assertEqual(self.controller._verified_at, verified)
            return True
        self.assertTrue(self.controller.hold('space', .2, screen_guard=guard))
        before = snapshots[0]
        after = self.controller.last_hold
        self.assertFalse(before.release_confirmed)
        self.assertIsNone(before.released_at)
        self.assertAlmostEqual(before.held_seconds, .05)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            before.requested = 9.
        self.clock.now += 20.
        self.assertEqual(self.controller.last_hold, after)
        self.assertIsNone(before.released_at)
        self.assertTrue(after.release_confirmed)

    def test_guard_denial_or_exception_before_during_and_after_expiry_fails_closed(self):
        for stage in ('before', 'during', 'after_expiry'):
            for raises in (False, True):
                with self.subTest(stage=stage, raises=raises):
                    self.clock.now = 100.
                    controller = self.make_controller()
                    calls = []
                    def guard():
                        calls.append(self.clock.now)
                        if stage != 'before' and len(calls) == 1:
                            return True
                        if stage == 'after_expiry':
                            self.clock.now = 100.2
                            self.tick(controller)
                            self.assertTrue(controller.hold_snapshot().release_confirmed)
                        if raises:
                            raise RuntimeError('mock guard')
                        return False
                    self.assertFalse(controller.hold('space', .2, screen_guard=guard))
                    receipt = controller.last_hold
                    self.assertEqual(receipt.pressed_at is None, stage == 'before')
                    self.assertTrue(receipt.release_confirmed)
                    self.assertIn('屏幕门控', receipt.reason)
                    self.assertTrue(controller._cancel.is_set())
                    self.assertFalse(controller._held_keys)

    def test_heartbeat_timeout_cannot_be_hidden_by_expired_hold_deadline(self):
        calls = []
        def guard():
            calls.append(self.clock.now)
            if len(calls) > 1:
                self.clock.now += 2.
                self.tick()
            return True
        self.assertFalse(self.controller.hold('space', .2, screen_guard=guard))
        receipt = self.controller.last_hold
        self.assertTrue(receipt.release_confirmed)
        self.assertEqual(receipt.held_seconds, 2.)
        self.assertIn('心跳', receipt.reason)
        self.assertTrue(self.controller._cancel.is_set())
        self.assertFalse(self.controller.takeoff())

    def test_heartbeat_timeout_before_long_hold_deadline_remains_failure(self):
        calls = []
        def guard():
            calls.append(self.clock.now)
            if len(calls) > 1:
                self.clock.now += 1.81
                self.tick()
            return True
        self.assertFalse(self.controller.ascend(7., screen_guard=guard))
        self.assertIn('心跳', self.controller.last_hold.reason)
        self.assertAlmostEqual(self.controller.last_hold.held_seconds, 1.81)
        self.assertFalse(self.controller._held_keys)
        self.assertTrue(self.controller._cancel.is_set())

    def test_cancel_pause_disable_exit_and_input_denial_release_and_latch(self):
        for action in ('cancel', 'pause', 'disable', 'exit', 'input'):
            with self.subTest(action=action):
                self.clock.now = 100.
                controller = self.make_controller()
                calls = []
                def guard():
                    calls.append(self.clock.now)
                    if len(calls) > 1:
                        self.clock.now += .1
                        if action == 'cancel':
                            controller._cancel.set()
                        elif action == 'pause':
                            self.task.executor.paused = True
                        elif action == 'disable':
                            self.task.enabled = False
                        elif action == 'exit':
                            self.task.executor.exit_event.set()
                        else:
                            self.input_allowed = False
                        self.tick(controller)
                    return True
                try:
                    self.assertFalse(controller.hold('space', .5, screen_guard=guard))
                    self.assertTrue(controller.last_hold.release_confirmed)
                    self.assertAlmostEqual(controller.last_hold.held_seconds, .1)
                    self.assertTrue(controller._cancel.is_set())
                    self.assertFalse(controller._held_keys)
                finally:
                    self.task.executor.paused, self.task.enabled = False, True
                    self.task.executor.exit_event.clear()
                    self.input_allowed = True
                self.assertFalse(controller.ascend(.1))

    def test_wait_timeout_and_exception_propagate_after_cleanup(self):
        for error_type in (RuntimeError, TimeoutError):
            with self.subTest(error=error_type):
                self.clock.now = 100.
                controller = self.make_controller()
                def broken_loop(**kwargs):
                    self.clock.now += .1
                    raise error_type('mock wait')
                self.task.loop.side_effect = broken_loop
                with self.assertRaisesRegex(error_type, 'mock wait'):
                    controller.hold('space', .5)
                receipt = controller.last_hold
                self.assertTrue(receipt.release_confirmed)
                self.assertAlmostEqual(receipt.held_seconds, .1)
                self.assertNotIn(receipt.reason, ('completed', 'deadline_expired'))
                self.assertFalse(controller._held_keys)
                self.assertTrue(controller._cancel.is_set())

    def test_late_down_is_immediately_released_and_fails_without_rebasing(self):
        def down(key, **kwargs):
            self.key_down(key, **kwargs)
            self.clock.now += .35
            return True
        self.interaction.send_key_down.side_effect = down
        self.assertFalse(self.controller.hold('space', .2))
        receipt = self.controller.last_hold
        self.assertEqual(receipt.pressed_at, 100.)
        self.assertEqual(receipt.released_at, 100.35)
        self.assertAlmostEqual(receipt.held_seconds, .35)
        self.assertTrue(receipt.release_confirmed)
        self.assertIn('派发超过截止', receipt.reason)
        self.task.loop.assert_not_called()
        self.assertFalse(self.controller._held_keys)
        self.assertTrue(self.controller._cancel.is_set())

    def test_key_down_denial_and_exception_are_not_success(self):
        for raises in (False, True):
            with self.subTest(raises=raises):
                controller = self.make_controller()
                def down(key, **kwargs):
                    self.key_down(key, **kwargs)
                    if raises:
                        raise RuntimeError('mock down')
                    return False
                self.interaction.send_key_down.side_effect = down
                try:
                    if raises:
                        with self.assertRaisesRegex(RuntimeError, 'mock down'):
                            controller.hold('space', .2)
                    else:
                        self.assertFalse(controller.hold('space', .2))
                    receipt = controller.last_hold
                    self.assertTrue(receipt.release_confirmed)
                    self.assertNotIn(receipt.reason, ('completed', 'deadline_expired'))
                    self.assertFalse(controller._held_keys)
                    self.assertTrue(controller._cancel.is_set())
                finally:
                    self.interaction.send_key_down.side_effect = self.key_down

    def test_failed_key_up_preserves_ownership_and_receipt_until_retry(self):
        for raises in (False, True):
            with self.subTest(raises=raises):
                self.clock.now = 100.
                controller = self.make_controller()
                def failed_up(key):
                    if raises:
                        raise RuntimeError('mock up')
                    return False
                self.interaction.send_key_up.side_effect = failed_up
                try:
                    with self.assertLogs(flight.__name__, level='ERROR'):
                        self.assertFalse(controller.hold('space', .2))
                        receipt = controller.last_hold
                    self.assertFalse(receipt.release_confirmed)
                    self.assertIsNone(receipt.released_at)
                    self.assertEqual(controller._held_keys, {'space'})
                    self.assertEqual(controller._hold_owned_key, 'space')
                    self.assertTrue(controller._cancel.is_set())
                    self.assertNotIn(receipt.reason, ('completed', 'deadline_expired'))
                finally:
                    self.interaction.send_key_up.side_effect = self.key_up
                self.clock.now += .1
                self.assertTrue(controller.release_all())
                after = controller.last_hold
                self.assertTrue(after.release_confirmed)
                self.assertEqual(after.released_at, self.clock.now)
                self.assertAlmostEqual(after.held_seconds, .3)
                self.assertIsNone(controller._hold_owned_key)
                self.assertFalse(receipt.release_confirmed)

    def test_key_up_latency_is_in_actual_hold_not_clamped_to_request(self):
        def delayed_up(key):
            self.clock.now += .04
            return self.key_up(key)
        self.interaction.send_key_up.side_effect = delayed_up
        self.assertTrue(self.controller.hold('space', .2))
        receipt = self.controller.last_hold
        self.assertAlmostEqual(receipt.held_seconds, .24)
        self.assertAlmostEqual(receipt.released_at - receipt.pressed_at, .24)
        self.assertEqual(receipt.requested, .2)
        self.assertFalse(self.controller._cancel.is_set())

    def test_pending_and_active_hold_reservation_denies_competing_apis_without_stealing(self):
        phases = []
        def guard():
            phases.append(bool(self.controller._held_keys))
            verified = self.controller._verified_at
            denied_guard = Mock(return_value=True)
            self.assertFalse(self.controller.hold('space', .1, screen_guard=denied_guard))
            self.assertFalse(self.controller.start_direction('W', screen_guard=denied_guard))
            self.assertFalse(self.controller.refresh_direction(screen_guard=denied_guard))
            self.assertFalse(self.controller.start_forward())
            self.assertFalse(self.controller.sprint(.1, screen_guard=denied_guard))
            self.assertFalse(self.controller.start_sprint_until(101., screen_guard=denied_guard))
            self.assertFalse(self.controller.authorize_forward_until(101., 1, denied_guard))
            self.assertIsNone(self.controller.cardinal_pulse('D', .1, screen_guard=denied_guard))
            denied_guard.assert_not_called()
            self.assertEqual(self.controller._verified_at, verified)
            self.assertEqual(self.controller.last_hold.key, 'space')
            self.assertFalse(self.controller._forward_opt_in)
            return True
        self.assertTrue(self.controller.hold('space', .1, screen_guard=guard))
        self.assertIn(False, phases)
        self.assertIn(True, phases)
        self.assertEqual([event[:2] for event in self.events], [('down', 'space'), ('up', 'space')])
        self.assertFalse(self.controller._cancel.is_set())

    def test_hold_cannot_steal_direction_sprint_forward_authorization_or_pulse(self):
        for owner in ('direction', 'sprint', 'authorization', 'pulse'):
            with self.subTest(owner=owner):
                controller = self.make_controller()
                denied_guard = Mock(return_value=True)
                if owner == 'pulse':
                    def guard():
                        self.assertTrue(controller._pulse_running)
                        self.assertFalse(controller.hold('space', .1, screen_guard=denied_guard))
                        return True
                    controller.cardinal_pulse('D', .1, screen_guard=guard)
                else:
                    if owner == 'authorization':
                        self.assertTrue(controller.authorize_forward_until(self.clock.now + 1., 1, lambda: True))
                    else:
                        self.assertTrue(controller.start_direction('W', screen_guard=lambda: True))
                        if owner == 'sprint':
                            self.assertTrue(controller.start_sprint_until(self.clock.now + 1., screen_guard=lambda: True))
                    held, events = set(controller._held_keys), list(self.events)
                    self.assertFalse(controller.hold('space', .1, screen_guard=denied_guard))
                    self.assertEqual(controller._held_keys, held)
                    self.assertEqual(self.events, events)
                denied_guard.assert_not_called()
                self.assertIsNone(controller.last_hold)
                controller.release_all()

    def test_old_short_pulse_deadline_cannot_cancel_following_hold(self):
        def pulse_loop(**kwargs):
            self.clock.now += .03
            return iter(())
        self.task.loop.side_effect = pulse_loop
        self.assertIsNotNone(self.controller.cardinal_pulse('D', .05))
        self.assertIsNone(self.controller._pulse_deadline)
        self.assertIsNone(self.controller._release_deadline)
        self.task.loop.side_effect = self.loop
        self.assertTrue(self.controller.hold('space', .3))
        self.assertAlmostEqual(self.controller.last_hold.held_seconds, .3)
        self.assertFalse(self.controller._cancel.is_set())
        self.assertIsNone(self.controller._hold_deadline)

    def test_legacy_forward_sprint_releases_only_shift(self):
        self.assertTrue(self.controller.start_forward())
        with patch.object(self.controller, 'hold', wraps=self.controller.hold) as hold:
            self.assertTrue(self.controller.sprint(.1))
            hold.assert_called_once_with('shift', .1)
        self.assertEqual(self.controller._held_keys, {'w'})
        self.assertEqual(self.controller.last_hold.key, 'shift')
        self.assertTrue(self.controller.last_hold.release_confirmed)
        self.assertAlmostEqual(self.controller.last_hold.held_seconds, .1)
        self.assertIsNone(self.controller.sprint_snapshot())
        self.assertFalse(any(event[:2] == ('up', 'w') for event in self.events))
        self.assertFalse(self.controller.sprint(.1))
        self.assertFalse(self.controller._cancel.is_set())

    def test_legacy_short_loop_success_and_explicit_stop_are_distinct(self):
        for stop in (False, True):
            with self.subTest(stop=stop):
                controller = self.make_controller()
                def short_loop(**kwargs):
                    self.clock.now += .05
                    if stop:
                        controller.release_all()
                    return iter(())
                self.task.loop.side_effect = short_loop
                self.assertEqual(controller.hold('space', .5), not stop)
                receipt = controller.last_hold
                self.assertTrue(receipt.release_confirmed)
                self.assertAlmostEqual(receipt.held_seconds, .05)
                self.assertEqual(receipt.reason, 'released_all' if stop else 'completed')
                self.assertFalse(controller._held_keys)

    def test_stop_during_pre_guard_cannot_dispatch_later(self):
        def guard():
            self.controller.release_all()
            return True
        self.assertFalse(self.controller.hold('space', .1, screen_guard=guard))
        self.assertEqual(self.events, [])
        self.assertIsNone(self.controller.last_hold.pressed_at)
        self.assertEqual(self.controller.last_hold.reason, 'released_all')
        self.task.loop.assert_not_called()


if __name__ == '__main__':
    unittest.main()
