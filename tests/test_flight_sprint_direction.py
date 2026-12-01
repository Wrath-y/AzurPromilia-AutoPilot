"""冲刺辅助键的离线契约；虚拟时钟/看门狗，窗口、键盘及任务均为 Mock。"""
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


class SprintDirectionTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.events = []
        self.interaction = SimpleNamespace(
            send_key_down=Mock(side_effect=self.key_down), send_key_up=Mock(side_effect=self.key_up))
        self.task = SimpleNamespace(
            enabled=True, get_game_hwnd=Mock(return_value=7),
            executor=SimpleNamespace(paused=False, exit_event=threading.Event(), interaction=self.interaction),
            loop=Mock(return_value=iter(())), active_and_send_mouse_delta=Mock(return_value=True))
        for item in (patch.object(flight.time, 'monotonic', self.clock),
                     patch.object(flight.time, 'sleep', side_effect=AssertionError('冲刺接口不得阻塞 sleep')),
                     patch.object(flight.win32gui, 'GetForegroundWindow', return_value=7)):
            item.start()
            self.addCleanup(item.stop)
        self.controller = self.make_controller()

    def make_controller(self, **kwargs):
        controller = flight.FlightController(self.task, **kwargs)
        controller._watcher = Mock()  # 手动推进 watchdog，不依赖真实线程调度或时钟。
        self.addCleanup(controller.close)
        return controller

    def key_down(self, key, **kwargs):
        self.events.append(('down', key, self.clock.now))
        return True

    def key_up(self, key):
        self.events.append(('up', key, self.clock.now))
        return True

    def start_w(self, controller=None):
        return (controller or self.controller).start_direction('W', screen_guard=lambda: True)

    def sprint(self, deadline=101., **kwargs):
        return self.controller.start_sprint_until(deadline, screen_guard=kwargs.pop('guard', lambda: True), **kwargs)

    def tick(self):
        self.controller._done = Mock(wait=Mock(side_effect=[False, True]))
        self.controller._watch_input()

    def test_w_shift_preserves_epoch_all_seconds_and_release_tail(self):
        self.assertTrue(self.start_w())
        epoch, motion_epoch = self.controller._direction_epoch, self.controller.motion_epoch
        self.clock.now = 100.2
        with patch.object(self.controller, 'hold', side_effect=AssertionError('不得借用 hold')):
            self.assertTrue(self.sprint(101.2))
        active = self.controller.sprint_snapshot()
        self.assertTrue(active.sprint_owned)
        self.assertEqual(active.pressed_at, 100.2)
        self.assertFalse(active.release_confirmed)
        self.assertEqual(self.controller.direction_held, 'W')
        self.clock.now = 100.8
        first = self.controller.drain_direction_motion()
        self.clock.now = 101.25
        self.tick()
        self.assertEqual(self.controller.direction_held, 'W')
        self.assertEqual(self.controller._direction_epoch, epoch)
        self.assertEqual(self.controller.motion_epoch, motion_epoch)
        receipt = self.controller.sprint_snapshot()
        self.assertTrue(receipt.release_confirmed)
        self.assertEqual(receipt.released_at, 101.25)
        self.assertEqual(receipt.expired_reason, 'deadline_expired')
        self.assertAlmostEqual(receipt.late_seconds, .05)
        self.assertTrue(receipt.late)
        self.assertFalse(self.controller._cancel.is_set())
        self.assertNotIn(('up', 'w', 101.25), self.events)
        self.clock.now = 101.4
        self.controller.stop_forward()
        second = self.controller.drain_direction_motion()
        self.assertTrue(all(item.key == 'W' and item.epoch == epoch for item in first + second))
        self.assertAlmostEqual(sum(item.held_seconds for item in first + second), 1.4)
        self.assertEqual(second[-1].released_at, 101.4)
        self.assertTrue(second[-1].release_confirmed)
        self.assertEqual(self.controller.drain_direction_motion(), ())
        self.assertIsNone(self.controller._pulse_deadline)
        self.assertIsNone(self.controller._forward_deadline)
        self.task.loop.assert_not_called()

    def test_snapshot_is_frozen_and_independent_of_later_release(self):
        self.assertTrue(self.start_w())
        self.assertIsNone(self.controller.sprint_snapshot())
        self.assertTrue(self.sprint())
        before = self.controller.sprint_snapshot()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            before.requested_deadline = 900.
        self.clock.now = 100.4
        self.assertTrue(self.controller.stop_sprint('caller_stop'))
        after = self.controller.sprint_snapshot()
        self.assertIsNone(before.released_at)
        self.assertTrue(before.sprint_owned)
        self.assertEqual(after.released_at, 100.4)
        self.assertEqual(after.expired_reason, 'caller_stop')
        self.assertTrue(self.controller.forward_held)

    def test_w_stop_and_all_release_stop_helper_synchronously(self):
        for stop_name in ('stop_forward', 'stop_direction', 'release_all', 'close'):
            with self.subTest(stop=stop_name):
                controller = self.make_controller()
                self.assertTrue(self.start_w(controller))
                self.assertTrue(controller.start_sprint_until(101., screen_guard=lambda: True))
                getattr(controller, stop_name)()
                receipt = controller.sprint_snapshot()
                self.assertTrue(receipt.release_confirmed)
                self.assertFalse(receipt.sprint_owned)
                self.assertFalse(controller._held_keys)
                self.assertIsNone(controller._sprint_deadline)

    def test_switch_to_diagonal_or_reverse_releases_before_guard(self):
        for direction in ('WA', 'WD', 'S', 'SA', 'D'):
            with self.subTest(direction=direction):
                controller = self.make_controller()
                self.assertTrue(self.start_w(controller))
                self.assertTrue(controller.start_sprint_until(101., screen_guard=lambda: True))
                def guard():
                    self.assertNotIn('shift', controller._held_keys)
                    self.assertTrue(controller.sprint_snapshot().release_confirmed)
                    return True
                self.assertTrue(controller.start_direction(direction, screen_guard=guard))
                self.assertEqual(controller.direction_held, direction)
                controller.release_all()

    def test_diagonal_reverse_and_legacy_forward_are_not_pure_w_direction(self):
        for direction in ('WA', 'WD', 'A', 'S', 'D', 'SA', 'SD', None):
            with self.subTest(direction=direction):
                controller = self.make_controller()
                if direction is None:
                    self.assertTrue(controller.start_forward())
                else:
                    self.assertTrue(controller.start_direction(direction, screen_guard=lambda: True))
                self.assertFalse(controller.start_sprint_until(101., screen_guard=lambda: True))
                self.assertNotIn('shift', controller._held_keys)
                controller.release_all()

    def test_unowned_modifier_is_not_ignored_and_exact_diagonal_remains_diagonal(self):
        self.assertTrue(self.start_w())
        self.assertTrue(self.controller._down('shift'))
        self.assertIsNone(self.controller._physical_direction_locked())
        self.assertFalse(self.sprint())
        self.controller._up('shift')
        self.assertTrue(self.sprint())
        with self.controller._lock:
            self.controller._held_keys.add('a')
            self.assertEqual(self.controller._physical_direction_locked(), 'WA')
            self.controller._held_keys.remove('a')
        self.assertTrue(self.controller._down('a'))
        self.assertNotIn('shift', self.controller._held_keys)
        self.assertEqual(self.controller.direction_held, 'WA')

    def test_guard_crossing_deadline_does_not_start_or_rebase(self):
        self.assertTrue(self.start_w())
        def guard():
            self.clock.now = 100.21
            return True
        self.assertFalse(self.sprint(100.2, guard=guard))
        receipt = self.controller.sprint_snapshot()
        self.assertEqual(receipt.requested_deadline, 100.2)
        self.assertEqual(receipt.expired_reason, 'deadline_expired')
        self.assertIsNone(receipt.pressed_at)
        self.assertTrue(self.controller.forward_held)
        self.assertEqual(self.events, [('down', 'w', 100.)])
        self.assertEqual(self.controller._verified_at, 100.)

    def test_deadline_crossing_final_input_gate_does_not_start(self):
        self.assertTrue(self.start_w())
        original = self.controller._down
        def delayed_down(key):
            self.clock.now = 101.
            return original(key)
        with patch.object(self.controller, '_down', side_effect=delayed_down):
            self.assertFalse(self.sprint())
        self.assertEqual(self.events, [('down', 'w', 100.)])
        self.assertEqual(self.controller.sprint_snapshot().expired_reason, 'deadline_expired')

    def test_repeat_never_extends_deadline_or_renews_heartbeat(self):
        self.assertTrue(self.start_w())
        self.assertTrue(self.sprint(101.5))
        self.clock.now = 101.
        guard = Mock(return_value=True)
        self.assertFalse(self.sprint(102., guard=guard))
        self.assertFalse(self.sprint(101.2, guard=guard))
        guard.assert_not_called()
        self.assertEqual(self.controller.sprint_snapshot().requested_deadline, 101.5)
        self.assertEqual(self.controller._verified_at, 100.)
        self.clock.now = 101.6
        self.tick()
        self.assertTrue(self.controller.forward_held)
        self.clock.now = 101.9
        self.assertFalse(self.sprint(102.5))
        self.assertFalse(self.controller.forward_held)
        self.assertIn('心跳', self.controller.interruption_reason)

    def test_snapshot_and_cooldown_denial_cannot_keep_heartbeat_alive(self):
        self.assertTrue(self.start_w())
        self.assertTrue(self.sprint(100.5))
        self.clock.now = 101.
        self.controller.sprint_snapshot()
        guard = Mock(return_value=True)
        self.assertFalse(self.sprint(101.5, guard=guard))
        guard.assert_not_called()
        self.clock.now = 101.9
        self.controller.sprint_snapshot()
        self.assertFalse(self.controller.forward_held)
        self.assertIn('心跳', self.controller.interruption_reason)

    def test_new_successful_guard_can_refresh_heartbeat_without_extending_deadline(self):
        self.assertTrue(self.start_w())
        self.clock.now = 101.
        self.assertTrue(self.sprint(102.4))
        self.assertEqual(self.controller._verified_at, 101.)
        self.clock.now = 102.
        self.assertTrue(self.controller.forward_held)
        self.assertEqual(self.controller.sprint_snapshot().requested_deadline, 102.4)

    def test_cooldown_uses_actual_start_and_cannot_shorten_config_or_prior_request(self):
        for config_cd, requested_cd, effective in ((8., 0., 8.), (10., 1., 10.), (8., 12., 12.)):
            with self.subTest(config=config_cd, request=requested_cd):
                self.clock.now = 100.
                controller = self.make_controller(sprint_cooldown=config_cd)
                self.assertTrue(self.start_w(controller))
                def guard():
                    self.clock.now = 100.3
                    return True
                self.assertTrue(controller.start_sprint_until(101., cooldown=requested_cd, screen_guard=guard))
                self.assertEqual(controller.sprint_snapshot().pressed_at, 100.3)
                self.clock.now = 100.5
                controller.stop_direction()
                self.clock.now = 100.3 + effective - .01
                self.assertTrue(self.start_w(controller))
                self.assertFalse(controller.start_sprint_until(self.clock.now + .5, cooldown=0., screen_guard=lambda: True))
                self.clock.now = 100.3 + effective
                self.assertTrue(controller.start_sprint_until(self.clock.now + .5, cooldown=0., screen_guard=lambda: True))
                controller.release_all()

    def test_duration_cap_and_expired_requests_are_denied(self):
        self.assertTrue(self.start_w())
        for deadline in (99., 100., 101.5001):
            self.assertFalse(self.sprint(deadline))
        self.assertTrue(self.sprint(101.5))
        self.assertEqual(self.controller.sprint_snapshot().requested_deadline, 101.5)

    def test_key_overlap_and_aliases_failclosed_without_leaving_w(self):
        for kwargs in ({'sprint_key': key} for key in ('w', 'W', 'a', 's', 'd', 'space', 'ctrl', 't', ' ', 'rctrl', '')):
            with self.subTest(kwargs=kwargs):
                controller = self.make_controller(**kwargs)
                self.assertTrue(self.start_w(controller))
                with self.assertRaises(ValueError):
                    controller.start_sprint_until(101., screen_guard=lambda: True)
                self.assertFalse(controller._held_keys)
                self.assertTrue(controller._cancel.is_set())
        for kwargs in ({'forward_key': 'q', 'sprint_key': 'Q'}, {'ascend_key': 'SHIFT', 'sprint_key': 'lshift'},
                       {'takeoff_key': 'x', 'sprint_key': 'x'}, {'dismount_key': 'esc', 'sprint_key': 'escape'}):
            with self.subTest(kwargs=kwargs):
                controller = self.make_controller(**kwargs)
                self.assertTrue(self.start_w(controller))
                with self.assertRaises(ValueError):
                    controller.start_sprint_until(101., screen_guard=lambda: True)
                self.assertFalse(controller._held_keys)

    def test_invalid_parameters_failclosed(self):
        for deadline, cooldown, guard in ((float('nan'), None, lambda: True),
                                          (float('inf'), None, lambda: True),
                                          (10**400, None, lambda: True), (True, None, lambda: True),
                                          (101., -1., lambda: True), (101., float('nan'), lambda: True),
                                          (101., True, lambda: True), (101., None, None)):
            with self.subTest(deadline=deadline, cooldown=cooldown):
                controller = self.make_controller()
                self.assertTrue(self.start_w(controller))
                with self.assertRaises(ValueError):
                    controller.start_sprint_until(deadline, cooldown=cooldown, screen_guard=guard)
                self.assertFalse(controller._held_keys)
                self.assertTrue(controller._cancel.is_set())

    def test_cancel_focus_pause_disable_and_exit_release_both_never_revive(self):
        actions = (lambda: self.controller._cancel.set(),
                   lambda: setattr(flight.win32gui.GetForegroundWindow, 'return_value', 8),
                   lambda: setattr(self.task.executor, 'paused', True),
                   lambda: setattr(self.task, 'enabled', False), self.task.executor.exit_event.set)
        for action in actions:
            with self.subTest(action=action):
                flight.win32gui.GetForegroundWindow.return_value = 7
                self.task.executor.paused, self.task.enabled = False, True
                self.task.executor.exit_event.clear()
                self.controller = self.make_controller()
                self.assertTrue(self.start_w())
                self.assertTrue(self.sprint())
                action()
                self.tick()
                self.assertFalse(self.controller._held_keys)
                self.assertTrue(self.controller.sprint_snapshot().release_confirmed)
                self.assertFalse(self.sprint())
                self.assertTrue(self.controller._cancel.is_set())

    def test_guard_denial_exception_and_cancel_during_guard_failclosed(self):
        for mode in ('denial', 'exception', 'cancel'):
            with self.subTest(mode=mode):
                self.controller = self.make_controller()
                self.assertTrue(self.start_w())
                def guard():
                    if mode == 'exception':
                        raise RuntimeError('mock guard')
                    if mode == 'cancel':
                        self.controller._cancel.set()
                        return True
                    return False
                self.assertFalse(self.sprint(guard=guard))
                self.assertFalse(self.controller._held_keys)
                self.assertIsNone(self.controller.sprint_snapshot().pressed_at)
                self.assertFalse(self.sprint())

    def test_pending_guard_does_not_block_watchdog_and_cannot_revive_after_stop(self):
        self.assertTrue(self.start_w())
        entered, unblock = threading.Event(), threading.Event()
        result = []
        def guard():
            entered.set()
            if not unblock.wait(1.):
                raise AssertionError('测试 guard 未解除')
            return True
        worker = threading.Thread(target=lambda: result.append(self.sprint(100.4, guard=guard)))
        worker.start()
        try:
            self.assertTrue(entered.wait(1.))
            repeated_guard = Mock(return_value=True)
            self.assertFalse(self.sprint(101., guard=repeated_guard))
            repeated_guard.assert_not_called()
            self.clock.now = 100.5
            self.tick()
            self.assertTrue(worker.is_alive())
            self.assertEqual(self.controller.sprint_snapshot().expired_reason, 'deadline_expired')
            self.controller.stop_direction()
            self.assertTrue(self.start_w())
        finally:
            unblock.set()
            worker.join(1.)
        self.assertEqual(result, [False])
        self.assertNotIn('shift', self.controller._held_keys)

    def test_direction_changes_and_pending_stop_in_guard_cannot_revive(self):
        for action in ('stop', 'direction'):
            with self.subTest(action=action):
                self.controller = self.make_controller()
                self.assertTrue(self.start_w())
                def guard():
                    if action == 'stop':
                        self.controller.stop_sprint('caller_cancel')
                    else:
                        self.controller.start_direction('WA', screen_guard=lambda: True)
                        self.controller.start_direction('W', screen_guard=lambda: True)
                    return True
                self.assertFalse(self.sprint(guard=guard))
                self.assertIsNone(self.controller.sprint_snapshot().pressed_at)
                self.assertNotIn('shift', self.controller._held_keys)
                self.controller.release_all()

    def test_release_failure_keeps_ownership_tail_and_failcloses(self):
        for raises in (False, True):
            with self.subTest(raises=raises):
                self.clock.now = 100.
                self.controller = self.make_controller()
                self.assertTrue(self.start_w())
                self.assertTrue(self.sprint())
                def fail_up(key):
                    if key == 'shift':
                        if raises:
                            raise RuntimeError('mock key up')
                        return False
                    return self.key_up(key)
                self.interaction.send_key_up.side_effect = fail_up
                try:
                    self.clock.now = 101.1
                    with self.assertLogs(flight.__name__, level='ERROR'):
                        self.tick()
                        receipt = self.controller.sprint_snapshot()
                    self.assertFalse(receipt.release_confirmed)
                    self.assertIsNone(receipt.released_at)
                    self.assertTrue(receipt.sprint_owned)
                    self.assertTrue(receipt.late)
                    self.assertTrue(self.controller._cancel.is_set())
                    self.assertNotIn('w', self.controller._held_keys)
                finally:
                    self.interaction.send_key_up.side_effect = self.key_up
                self.clock.now = 101.2
                self.assertTrue(self.controller.release_all())
                self.assertEqual(self.controller.sprint_snapshot().released_at, 101.2)
                motion = self.controller.drain_direction_motion()
                self.assertAlmostEqual(sum(item.held_seconds for item in motion), 1.1)
                self.assertTrue(motion[-1].release_confirmed)
                self.assertFalse(self.sprint(102.))

    def test_key_down_denial_exception_and_delayed_dispatch_release(self):
        for mode in ('denial', 'exception', 'late'):
            with self.subTest(mode=mode):
                self.clock.now = 100.
                self.controller = self.make_controller()
                self.assertTrue(self.start_w())
                def down(key, **kwargs):
                    self.key_down(key, **kwargs)
                    if mode == 'exception':
                        raise RuntimeError('mock key down')
                    if mode == 'late':
                        self.clock.now = 101.1
                        return True
                    return False
                self.interaction.send_key_down.side_effect = down
                try:
                    if mode == 'exception':
                        with self.assertRaisesRegex(RuntimeError, 'mock key down'):
                            self.sprint()
                    else:
                        self.assertFalse(self.sprint())
                    receipt = self.controller.sprint_snapshot()
                    self.assertEqual(receipt.pressed_at, 100.)
                    self.assertTrue(receipt.release_confirmed)
                    self.assertEqual(self.controller._cancel.is_set(), mode != 'late')
                finally:
                    self.interaction.send_key_down.side_effect = self.key_down
                self.controller.release_all()

    def test_forward_authorization_deadline_stops_helper_and_renewal_preserves_it(self):
        self.assertTrue(self.controller.authorize_forward_until(100.5, 1, lambda: True))
        self.assertTrue(self.sprint())
        epoch = self.controller._direction_epoch
        self.assertTrue(self.controller.authorize_forward_until(100.6, 2, lambda: True))
        self.assertEqual(self.controller._held_keys, {'w', 'shift'})
        self.assertEqual(self.controller._direction_epoch, epoch)
        self.clock.now = 100.7
        self.tick()
        self.assertFalse(self.controller._held_keys)
        self.assertTrue(self.controller.sprint_snapshot().release_confirmed)
        self.assertTrue(self.controller.forward_authorization_snapshot().release_confirmed)
        self.assertFalse(self.controller._cancel.is_set())
        self.assertTrue(self.controller.authorize_forward_until(101.2, 3, lambda: True))
        self.assertEqual(self.controller._held_keys, {'w'})
        self.assertFalse(self.sprint())

    def test_sprint_deadline_does_not_end_longer_forward_authorization(self):
        self.assertTrue(self.controller.authorize_forward_until(101.5, 1, lambda: True))
        self.assertTrue(self.sprint(100.5))
        self.clock.now = 100.6
        self.tick()
        self.assertEqual(self.controller._held_keys, {'w'})
        self.assertEqual(self.controller.forward_authorization_snapshot().status, 'active')
        self.assertEqual(self.controller._forward_deadline, 101.5)
        self.assertIsNone(self.controller._pulse_deadline)

    def test_pulse_guard_and_hard_deadline_are_exclusive_with_sprint(self):
        self.assertTrue(self.start_w())
        for name, value in (('_pulse_running', True), ('_pulse_deadline', 101.)):
            setattr(self.controller, name, value)
            self.assertFalse(self.sprint())
            setattr(self.controller, name, False if name == '_pulse_running' else None)
        def guard():
            self.assertTrue(self.controller._pulse_running)
            self.assertIsNone(self.controller._pulse_deadline)
            self.assertFalse(self.sprint())
            return True
        self.controller.cardinal_pulse('D', .1, screen_guard=guard)
        self.assertFalse(any(event[1] == 'shift' for event in self.events))

    def test_owned_pulse_releases_helper_without_borrowing_its_deadline(self):
        self.assertTrue(self.start_w())
        self.assertTrue(self.sprint())
        def guard():
            self.assertNotIn('shift', self.controller._held_keys)
            self.assertIsNone(self.controller._sprint_deadline)
            return True
        self.controller.cardinal_pulse('D', .1, screen_guard=guard)
        self.assertTrue(self.controller.sprint_snapshot().release_confirmed)
        self.assertFalse(self.controller._held_keys)
        self.assertFalse(self.controller._cancel.is_set())
        self.assertIsNone(self.controller._pulse_deadline)

    def test_legacy_no_sprint_keeps_default_direction_behavior(self):
        self.assertTrue(self.controller.start_direction('WA', screen_guard=lambda: True))
        self.assertTrue(self.controller.start_direction('WD', screen_guard=lambda: True))
        self.assertEqual(self.controller.direction_held, 'WD')
        self.assertIsNone(self.controller.sprint_snapshot())
        self.assertNotIn('shift', self.controller._held_keys)
        self.assertEqual(sum(event[:2] == ('down', 'w') for event in self.events), 1)


if __name__ == '__main__':
    unittest.main()
