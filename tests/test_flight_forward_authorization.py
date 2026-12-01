"""连续 W 授权的离线契约；所有窗口/键盘/鼠标/指针 I/O 均为替身。"""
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


class ForwardAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.events = []
        self.released = threading.Event()
        interaction = SimpleNamespace(
            send_key_down=Mock(side_effect=lambda key, **kw: self.events.append(('down', key)) or True),
            send_key_up=Mock(side_effect=self.key_up))
        self.task = SimpleNamespace(
            enabled=True, get_game_hwnd=Mock(return_value=7),
            executor=SimpleNamespace(paused=False, exit_event=threading.Event(), interaction=interaction),
            active_and_send_mouse_delta=Mock(return_value=True), loop=Mock(return_value=iter(())))
        self.patches = [patch.object(flight.time, 'monotonic', self.clock),
                        patch.object(flight.win32gui, 'GetForegroundWindow', return_value=7),
                        patch.object(flight.FlightController, '_read_pointer_acceleration', return_value=[6, 10, 1]),
                        patch.object(flight.FlightController, '_write_pointer_acceleration', return_value=True)]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        self.controller = flight.FlightController(self.task)
        self.addCleanup(self.controller.close)

    def key_up(self, key):
        self.events.append(('up', key))
        if key == 'w':
            self.released.set()
        return True

    def authorize(self, deadline=101., sequence=1, guard=lambda: True):
        return self.controller.authorize_forward_until(deadline, sequence, guard)

    def snapshot(self, sequence=None):
        return self.controller.forward_authorization_snapshot(sequence)

    def thread_call(self, function):
        result, errors = [], []
        def run():
            try:
                result.append(function())
            except BaseException as exc:
                errors.append(exc)
        worker = threading.Thread(target=run)
        worker.start()
        self.addCleanup(lambda: worker.join(1.))
        return worker, result, errors

    def blocked(self):
        entered, unblock = threading.Event(), threading.Event()
        self.addCleanup(unblock.set)
        def block(*args, **kwargs):
            entered.set()
            if not unblock.wait(2.):
                raise AssertionError('测试阻塞未解开')
            return True
        return entered, unblock, block

    def test_guard_crossing_deadline_never_starts_and_receipt_is_immutable(self):
        def guard():
            self.clock.now = 101.1
            return True
        self.assertFalse(self.authorize(guard=guard))
        self.assertEqual(self.events, [])
        receipt = self.snapshot()
        self.assertEqual(receipt.deadline, 101.)
        self.assertEqual(receipt.status, 'deadline_expired')
        self.assertIsNone(receipt.pressed_at)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            receipt.deadline = 999.
        self.assertFalse(self.authorize(102., 1))
        self.assertFalse(self.authorize(100.9, 2))
        self.assertEqual(self.events, [])

    def test_same_id_only_shortens_and_expired_id_cannot_replay(self):
        self.assertTrue(self.authorize())
        self.assertTrue(self.authorize(110.))
        self.assertEqual(self.snapshot().deadline, 101.)
        self.assertTrue(self.authorize(100.5))
        self.clock.now = 100.6
        receipt = self.snapshot()
        self.assertTrue(receipt.release_confirmed)
        self.assertEqual(receipt.released_at, 100.6)
        self.assertAlmostEqual(receipt.late_seconds, .1)
        self.assertFalse(self.authorize(120.))
        self.assertEqual(self.events, [('down', 'w'), ('up', 'w')])

    def test_existing_w_shorter_deadline_installed_before_blocked_guard(self):
        self.assertTrue(self.authorize())
        entered, unblock, guard = self.blocked()
        worker, result, errors = self.thread_call(lambda: self.authorize(100.2, guard=guard))
        self.assertTrue(entered.wait(1.))
        self.clock.now = 100.3
        self.assertTrue(self.released.wait(1.), 'watchdog 必须在 guard 仍阻塞时松 W')
        self.assertTrue(worker.is_alive())
        unblock.set()
        worker.join(1.)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(result, [False])
        self.assertEqual(self.snapshot().deadline, 100.2)
        self.assertEqual(self.events.count(('down', 'w')), 1)

    def test_new_id_expired_approval_stops_existing_w_without_restarting(self):
        self.assertTrue(self.authorize())
        self.assertFalse(self.authorize(99., 2))
        self.assertEqual(self.events, [('down', 'w'), ('up', 'w')])
        self.assertFalse(self.authorize(105., 2))
        self.assertTrue(self.authorize(101., 3))
        self.assertEqual(self.snapshot(1).released_at, 100.)

    def test_stop_release_and_direction_change_consume_id_and_legacy_w_cannot_bypass(self):
        for sequence, stop in enumerate((self.controller.stop_forward, self.controller.release_all,
                     lambda: self.controller.start_direction('S', screen_guard=lambda: True)), 1):
            self.assertTrue(self.authorize(101., sequence))
            stop()
            self.assertFalse(self.authorize(101., sequence))
            self.assertFalse(self.controller.start_forward())
            self.assertFalse(self.controller.start_direction('W', screen_guard=lambda: True))
        self.assertLess(self.events.index(('up', 'w')), self.events.index(('down', 's')))

    def test_yaw_blocked_mouse_watchdog_releases_and_return_does_not_revive_w(self):
        self.assertTrue(self.authorize())
        entered, unblock, mouse = self.blocked()
        self.task.active_and_send_mouse_delta.side_effect = mouse
        worker, result, errors = self.thread_call(
            lambda: self.controller.camera_yaw_moving(30, screen_guard=lambda: True))
        self.assertTrue(entered.wait(1.))
        self.clock.now = 101.1
        self.assertTrue(self.released.wait(1.), '鼠标阻塞不能阻塞 watchdog')
        self.assertTrue(worker.is_alive())
        self.assertTrue(self.snapshot().release_confirmed)
        unblock.set()
        worker.join(1.)
        self.assertEqual(errors, [])
        self.assertEqual(result, [True], '已确认的实际转向必须如实返回')
        self.assertFalse(self.controller.forward_held)
        self.assertEqual(self.controller.last_yaw_dispatch['status'], 'dispatched')
        self.assertTrue(self.controller.last_yaw_dispatch['authorization_ended'])
        self.assertEqual(self.controller.last_yaw_dispatch['mode'], 'stopped')
        self.assertEqual(self.events, [('down', 'w'), ('up', 'w')])
        self.assertEqual(flight.FlightController._write_pointer_acceleration.call_args.args, ([6, 10, 1],))
        self.assertTrue(self.authorize(102., 2), '正常截止不得取消后续新许可')

    def test_pointer_io_does_not_hold_state_lock_and_pre_dispatch_rechecks_deadline(self):
        self.assertTrue(self.authorize())
        entered, unblock, block = self.blocked()
        def read():
            block()
            return [6, 10, 1]
        flight.FlightController._read_pointer_acceleration.side_effect = read
        worker, result, errors = self.thread_call(
            lambda: self.controller.camera_yaw_moving(30, screen_guard=lambda: True))
        self.assertTrue(entered.wait(1.))
        self.clock.now = 101.1
        self.assertTrue(self.released.wait(1.))
        unblock.set()
        worker.join(1.)
        self.assertEqual(errors, [])
        self.assertEqual(result, [False])
        self.task.active_and_send_mouse_delta.assert_not_called()

    def test_pointer_restore_blocked_does_not_block_watchdog(self):
        self.assertTrue(self.authorize())
        entered, unblock, block = self.blocked()
        def write(values):
            return True if values == [0, 0, 0] else block()
        flight.FlightController._write_pointer_acceleration.side_effect = write
        worker, result, errors = self.thread_call(
            lambda: self.controller.camera_yaw_moving(30, screen_guard=lambda: True))
        self.assertTrue(entered.wait(1.))
        self.clock.now = 101.1
        self.assertTrue(self.released.wait(1.))
        self.assertTrue(worker.is_alive())
        unblock.set()
        worker.join(1.)
        self.assertEqual(errors, [])
        self.assertEqual(result, [True])
        self.assertTrue(self.snapshot().release_confirmed)

    def test_mouse_failure_and_restore_failure_failclose(self):
        for mouse_ok in (False, True):
            controller = flight.FlightController(self.task)
            self.addCleanup(controller.close)
            self.task.active_and_send_mouse_delta.return_value = mouse_ok
            flight.FlightController._write_pointer_acceleration.side_effect = (
                lambda values: not mouse_ok or values == [0, 0, 0])
            self.assertTrue(controller.authorize_forward_until(101., 1, lambda: True))
            self.assertFalse(controller.camera_yaw_moving(30, screen_guard=lambda: True))
            self.assertFalse(controller.forward_held)
            self.assertFalse(controller.authorize_forward_until(102., 2, lambda: True))

    def test_mouse_exception_releases_before_propagating(self):
        self.assertTrue(self.authorize())
        self.task.active_and_send_mouse_delta.side_effect = RuntimeError('mock mouse')
        with self.assertRaisesRegex(RuntimeError, 'mock mouse'):
            self.controller.camera_yaw_moving(30, screen_guard=lambda: True)
        self.assertTrue(self.snapshot().release_confirmed)
        self.assertFalse(self.authorize(102., 2))
        self.assertEqual(self.controller.last_yaw_dispatch['status'], 'dispatch_raised')

    def test_cancel_during_yaw_never_revives_w(self):
        self.assertTrue(self.authorize())
        entered, unblock, mouse = self.blocked()
        self.task.active_and_send_mouse_delta.side_effect = mouse
        worker, result, errors = self.thread_call(
            lambda: self.controller.camera_yaw_moving(20, screen_guard=lambda: True))
        self.assertTrue(entered.wait(1.))
        self.task.executor.exit_event.set()
        self.assertTrue(self.released.wait(1.))
        unblock.set()
        worker.join(1.)
        self.assertEqual(errors, [])
        self.assertEqual(result, [False])
        self.assertFalse(self.authorize(102., 2))
        self.assertEqual(self.events.count(('down', 'w')), 1)

    def test_yaw_guard_crossing_deadline_does_not_dispatch_or_rebase(self):
        self.assertTrue(self.authorize())
        def guard():
            self.clock.now = 101.2
            return True
        self.assertFalse(self.controller.camera_yaw_moving(10, screen_guard=guard))
        self.task.active_and_send_mouse_delta.assert_not_called()
        self.assertEqual(self.snapshot().deadline, 101.)
        self.assertFalse(self.controller.forward_held)

    def test_release_failure_preserves_actual_ownership_and_failcloses(self):
        self.assertTrue(self.authorize())
        self.task.executor.interaction.send_key_up.side_effect = None
        self.task.executor.interaction.send_key_up.return_value = False
        self.clock.now = 101.2
        receipt = self.snapshot()
        self.assertFalse(receipt.release_confirmed)
        self.assertIsNone(receipt.released_at)
        self.assertTrue(receipt.forward_owned)
        self.assertTrue(receipt.late)
        self.assertTrue(self.controller._cancel.is_set())
        motion = self.controller.drain_direction_motion()
        self.assertTrue(motion)
        self.assertFalse(any(item.release_confirmed for item in motion))
        self.task.executor.interaction.send_key_up.return_value = True
        self.assertTrue(self.controller.release_all())
        self.assertTrue(self.snapshot().release_confirmed)

    def test_frontground_denial_releases_w_and_does_not_dispatch_mouse(self):
        self.assertTrue(self.authorize())
        flight.win32gui.GetForegroundWindow.return_value = 8
        self.assertFalse(self.controller.camera_yaw_moving(10, screen_guard=lambda: True))
        self.task.active_and_send_mouse_delta.assert_not_called()
        self.assertTrue(self.snapshot().release_confirmed)
        self.assertFalse(self.authorize(102., 2))

    def test_snapshot_does_not_renew_heartbeat_and_deadline_does_not_send_s(self):
        self.assertTrue(self.authorize(110.))
        self.clock.now = 101.
        self.snapshot()
        self.clock.now = 101.9
        self.assertFalse(self.controller.forward_held)
        self.assertIn('心跳', self.controller.interruption_reason)
        self.assertNotIn(('down', 's'), self.events)

    def test_fresh_authorization_refreshes_heartbeat_but_not_deadline(self):
        self.assertTrue(self.authorize(110.))
        self.clock.now = 101.
        self.assertTrue(self.authorize(110.))
        self.clock.now = 102.
        self.assertTrue(self.controller.forward_held)
        self.assertEqual(self.snapshot().deadline, 110.)

    def test_invalid_parameters_failclosed(self):
        for deadline, sequence, guard in ((float('nan'), 2, lambda: True),
                                         (10**400, 2, lambda: True),
                                         (105., True, lambda: True), (105., 2, None)):
            with self.subTest(deadline=deadline, sequence=sequence):
                # 每次用独立控制器，永久取消不能在测试中偷清。
                controller = flight.FlightController(self.task)
                self.addCleanup(controller.close)
                self.assertTrue(controller.authorize_forward_until(101., 1, lambda: True))
                with self.assertRaises(ValueError):
                    controller.authorize_forward_until(deadline, sequence, guard)
                self.assertFalse(controller.forward_held)
                self.assertFalse(controller.authorize_forward_until(105., 3, lambda: True))

    def test_authorization_key_down_rejection_or_exception_failcloses(self):
        for raises in (False, True):
            with self.subTest(raises=raises):
                controller = flight.FlightController(self.task)
                self.addCleanup(controller.close)
                self.task.executor.interaction.send_key_down.side_effect = (
                    RuntimeError('mock key down') if raises else lambda *a, **kw: False)
                if raises:
                    with self.assertRaisesRegex(RuntimeError, 'mock key down'):
                        controller.authorize_forward_until(101., 1, lambda: True)
                else:
                    self.assertFalse(controller.authorize_forward_until(101., 1, lambda: True))
                self.assertTrue(controller.forward_authorization_snapshot().release_confirmed)
                self.assertFalse(controller.forward_held)
                self.assertFalse(controller.authorize_forward_until(102., 2, lambda: True))

    def test_authorization_key_up_exception_consumes_id_before_propagating(self):
        self.assertTrue(self.authorize())
        self.assertTrue(self.controller.start_direction('S', screen_guard=lambda: True))
        self.task.executor.interaction.send_key_up.side_effect = RuntimeError('mock key up')
        with self.assertLogs(flight.__name__, level='ERROR'):
            with self.assertRaisesRegex(RuntimeError, 'mock key up'):
                self.authorize(101., 2)
        self.task.executor.interaction.send_key_up.side_effect = self.key_up
        self.assertTrue(self.controller.release_all())
        self.assertNotEqual(self.snapshot(2).status, 'checking')
        self.assertFalse(self.authorize(102., 3))
        self.assertEqual(self.events.count(('down', 'w')), 1)

    def test_guard_denial_and_exception_release_and_latch_cancel(self):
        for exception in (False, True):
            controller = flight.FlightController(self.task)
            self.addCleanup(controller.close)
            self.assertTrue(controller.authorize_forward_until(101., 1, lambda: True))
            def guard():
                if exception:
                    raise RuntimeError('mock guard')
                return False
            self.assertFalse(controller.authorize_forward_until(100.5, 1, guard))
            self.assertFalse(controller.forward_held)
            self.assertFalse(controller.authorize_forward_until(105., 2, lambda: True))

    def test_receipts_bounded_and_evicted_ids_cannot_replay(self):
        for sequence in range(1, 71):
            self.assertTrue(self.authorize(101., sequence))
        self.assertLessEqual(len(self.controller._forward_records), 64)
        self.assertIsNone(self.snapshot(1))
        self.assertFalse(self.authorize(105., 1))
        self.assertFalse(self.controller.forward_held)

    def test_pulse_conflict_does_not_steal_authorized_w(self):
        self.assertTrue(self.authorize())
        self.assertIsNone(self.controller.cardinal_pulse('D', .1, screen_guard=lambda: True))
        self.assertEqual(self.events, [('down', 'w')])
        self.assertEqual(self.snapshot().status, 'active')

    def test_authorization_rejected_while_pulse_guard_running_before_pulse_deadline(self):
        entered, unblock, guard = self.blocked()
        worker, result, errors = self.thread_call(
            lambda: self.controller.cardinal_pulse('D', .1, screen_guard=guard))
        self.assertTrue(entered.wait(1.))
        self.assertIsNone(self.controller._pulse_deadline)
        self.assertFalse(self.authorize())
        unblock.set()
        worker.join(1.)
        self.assertEqual(errors, [])
        self.assertEqual(len(result), 1)
        self.assertNotIn(('down', 'w'), self.events)

    def test_deadline_drains_actual_release_tail_once(self):
        self.assertTrue(self.authorize())
        self.clock.now = 100.4
        first = self.controller.drain_direction_motion()
        self.clock.now = 101.2
        second = self.controller.drain_direction_motion()
        self.assertAlmostEqual(sum(item.held_seconds for item in first + second), 1.2)
        self.assertEqual(second[-1].released_at, 101.2)
        self.assertTrue(second[-1].release_confirmed)
        self.assertEqual(self.controller.drain_direction_motion(), ())

    def test_legacy_owned_pulse_still_returns_actual_confirmed_envelope(self):
        def up(key):
            self.clock.now = 100.1
            return self.key_up(key)
        self.task.executor.interaction.send_key_up.side_effect = up
        pulse = self.controller.cardinal_pulse('W', .1, screen_guard=lambda: True)
        self.assertIsNotNone(pulse)
        self.assertTrue(pulse.release_confirmed)
        self.assertAlmostEqual(pulse.held_seconds, .1)
        self.assertEqual(pulse.pressed_at, 100.)
        self.assertEqual(pulse.released_at, 100.1)
        self.assertEqual(self.events, [('down', 'w'), ('up', 'w')])
        self.assertTrue(self.controller.start_forward())

    def test_legacy_direction_and_yaw_remain_default(self):
        self.assertTrue(self.controller.start_forward())
        self.assertTrue(self.controller.camera_yaw_moving(10, screen_guard=lambda: True))
        self.controller.stop_forward()
        self.assertTrue(self.controller.start_direction('WA', screen_guard=lambda: True))
        self.assertTrue(self.controller.start_direction('WD', screen_guard=lambda: True))
        self.assertEqual(self.events.count(('down', 'w')), 2)
        self.assertIn(('up', 'a'), self.events)
        self.assertIsNone(self.snapshot())


if __name__ == '__main__':
    unittest.main()
