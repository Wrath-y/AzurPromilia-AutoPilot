"""旧同步冲刺的连续 W 契约；沿用专用冲刺测试的 Mock I/O 与虚拟时钟。"""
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


class LegacySprintDirectionTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.events = []
        self.interaction = SimpleNamespace(
            send_key_down=Mock(side_effect=self.key_down), send_key_up=Mock(side_effect=self.key_up))
        self.task = SimpleNamespace(
            enabled=True, get_game_hwnd=Mock(return_value=7),
            executor=SimpleNamespace(paused=False, exit_event=threading.Event(), interaction=self.interaction),
            loop=Mock(side_effect=self.loop), active_and_send_mouse_delta=Mock(return_value=True))
        for item in (patch.object(flight.time, 'monotonic', self.clock),
                     patch.object(flight.time, 'sleep', side_effect=self.clock.sleep),
                     patch.object(flight.win32gui, 'GetForegroundWindow', return_value=7)):
            item.start()
            self.addCleanup(item.stop)
        self.controller = self.make_controller()

    def make_controller(self, **kwargs):
        controller = flight.FlightController(self.task, **kwargs)
        controller._watcher = Mock()  # 手动推进 watchdog，绝不启动真实输入或截屏。
        self.addCleanup(controller.close)
        return controller

    def key_down(self, key, **kwargs):
        self.events.append(('down', key, self.clock.now))
        return True

    def key_up(self, key):
        self.events.append(('up', key, self.clock.now))
        return True

    def loop(self, *, time_out, yield_frame, raise_if_time_out):
        self.assertFalse(yield_frame)
        self.assertFalse(raise_if_time_out)
        deadline = self.clock.now + time_out
        for _ in range(200):
            if self.clock.now >= deadline:
                return
            yield None
        self.fail('虚拟等待未在截止内结束')

    def start_w(self, controller=None):
        return (controller or self.controller).start_direction('W', screen_guard=lambda: True)

    def sprint(self, duration=1.5, *, controller=None, guard=lambda: True, cooldown=None):
        return (controller or self.controller).sprint(duration, cooldown, screen_guard=guard)

    def tick(self):
        self.controller._done = Mock(wait=Mock(side_effect=[False, True]))
        self.controller._watch_input()

    def assert_motion(self, motion, seconds, epoch):
        self.assertTrue(motion)
        self.assertTrue(all(item.key == 'W' and item.epoch == epoch for item in motion))
        self.assertAlmostEqual(sum(item.held_seconds for item in motion), seconds)
        for before, after in zip(motion, motion[1:]):
            self.assertAlmostEqual(before.elapsed_after, after.elapsed_before)

    def test_two_full_sprints_cover_actual_w_without_epoch_or_owner_changes(self):
        self.assertTrue(self.start_w())
        epoch, motion_epoch = self.controller._direction_epoch, self.controller.motion_epoch
        motion = []
        self.clock.now = 100.2
        motion.extend(self.controller.drain_direction_motion())
        with patch.object(self.controller, 'hold', side_effect=AssertionError('连续 W 不得借用 hold')):
            self.assertTrue(self.sprint())
            first = self.controller.sprint_snapshot()
            self.assertAlmostEqual(first.released_at - first.pressed_at, 1.5)
            self.assertEqual(first.expired_reason, 'deadline_expired')
            self.assertEqual(self.controller._held_keys, {'w'})
            self.assertEqual(self.controller._direction_epoch, epoch)
            self.assertEqual(self.controller.motion_epoch, motion_epoch)
            motion.extend(self.controller.drain_direction_motion())
            # 两次冲刺间由原方向所有者正常续屏幕心跳，物理 W 始终不松。
            while self.clock.now < first.pressed_at + 8.:
                self.clock.now = min(self.clock.now + 1., first.pressed_at + 8.)
                self.assertTrue(self.controller.refresh_direction(screen_guard=lambda: True))
            self.assertTrue(self.sprint())
            second = self.controller.sprint_snapshot()
        self.assertAlmostEqual(second.released_at - second.pressed_at, 1.5)
        self.assertEqual(self.controller._direction_epoch, epoch)
        self.assertEqual(self.controller.motion_epoch, motion_epoch)
        self.assertEqual(self.controller.direction_held, 'W')
        self.assertEqual(sum(event[:2] == ('down', 'w') for event in self.events), 1)
        self.assertFalse(any(event[:2] == ('up', 'w') for event in self.events))
        self.assertEqual(sum(event[:2] == ('down', 'shift') for event in self.events), 2)
        self.clock.now += .1
        self.controller.stop_forward()
        motion.extend(self.controller.drain_direction_motion())
        self.assert_motion(motion, self.clock.now - 100., epoch)
        self.assertTrue(motion[-1].release_confirmed)
        self.assertEqual(motion[-1].released_at, self.clock.now)
        self.assertEqual(self.controller.drain_direction_motion(), ())
        self.assertIsNone(self.controller._pulse_deadline)
        self.assertIsNone(self.controller._forward_deadline)

    def test_no_callable_guard_denies_without_hold_dispatch_or_heartbeat(self):
        self.assertTrue(self.start_w())
        epoch = self.controller._direction_epoch
        self.clock.now = 100.4
        with patch.object(self.controller, 'hold', side_effect=AssertionError('缺 guard 不得回退')):
            self.assertFalse(self.controller.sprint(1.5))
            for guard in (None, False, True, 'guard'):
                self.assertFalse(self.sprint(guard=guard))
        self.assertEqual(self.events, [('down', 'w', 100.)])
        self.assertEqual(self.controller._verified_at, 100.)
        self.assertEqual(self.controller.direction_held, 'W')
        self.assertEqual(self.controller._direction_epoch, epoch)
        self.assertIsNone(self.controller.sprint_snapshot())
        self.task.loop.assert_not_called()

    def test_invalid_duration_never_dispatches_or_runs_guard(self):
        self.assertTrue(self.start_w())
        guard = Mock(return_value=True)
        for duration in (-1., 0., 1.5001, float('nan'), float('inf'), True, '1', None, 10**400):
            with self.subTest(duration=duration):
                self.assertFalse(self.sprint(duration, guard=guard))
        guard.assert_not_called()
        self.assertEqual(self.events, [('down', 'w', 100.)])
        self.assertTrue(self.controller.forward_held)

    def test_guard_cost_consumes_deadline_and_cooldown_anchors_at_actual_down(self):
        for config_cd, requested_cd, effective in ((8., 0., 8.), (10., 1., 10.), (8., 12., 12.)):
            with self.subTest(config=config_cd, requested=requested_cd):
                self.clock.now = 100.
                controller = self.make_controller(sprint_cooldown=config_cd)
                self.assertTrue(self.start_w(controller))
                calls = []
                def guard():
                    if not calls:
                        self.clock.now += .3
                    calls.append(self.clock.now)
                    return True
                self.assertTrue(self.sprint(1., controller=controller, guard=guard, cooldown=requested_cd))
                snapshot = controller.sprint_snapshot()
                self.assertEqual(snapshot.requested_deadline, 101.)
                self.assertEqual(snapshot.pressed_at, 100.3)
                self.assertAlmostEqual(snapshot.released_at, 101.)
                self.assertEqual(snapshot.cooldown, effective)
                self.assertEqual(controller._sprint_last_at, 100.3)
                controller.stop_direction()
                self.clock.now = snapshot.pressed_at + effective - .01
                self.assertTrue(self.start_w(controller))
                denied_guard = Mock(return_value=True)
                self.assertFalse(self.sprint(.1, controller=controller, guard=denied_guard, cooldown=0.))
                denied_guard.assert_not_called()
                self.clock.now = snapshot.pressed_at + effective
                self.assertTrue(self.sprint(.1, controller=controller, cooldown=0.))
                controller.release_all()

    def test_reentrant_call_cannot_renew_deadline_heartbeat_or_release_helper(self):
        self.assertTrue(self.start_w())
        repeated = []
        def guard():
            verified_at = self.controller._verified_at
            receipt = self.controller.sprint_snapshot()
            inner_guard = Mock(return_value=True)
            self.assertFalse(self.sprint(1.5, guard=inner_guard))
            inner_guard.assert_not_called()
            self.assertEqual(self.controller._verified_at, verified_at)
            self.assertEqual(self.controller.sprint_snapshot(), receipt)
            repeated.append(receipt.sprint_owned)
            return True
        self.assertTrue(self.sprint(guard=guard))
        self.assertIn(False, repeated)  # 首次 guard 尚未派发。
        self.assertIn(True, repeated)  # 等待期间也不准续期。
        self.assertEqual(self.controller.sprint_snapshot().requested_deadline, 101.5)
        self.assertEqual(sum(event[:2] == ('down', 'shift') for event in self.events), 1)
        self.assertEqual(sum(event[:2] == ('up', 'shift') for event in self.events), 1)
        denied_guard = Mock(return_value=True)
        verified_at = self.controller._verified_at
        self.assertFalse(self.sprint(guard=denied_guard))
        denied_guard.assert_not_called()
        self.assertEqual(self.controller._verified_at, verified_at)

    def test_guard_crossing_deadline_does_not_rebase_or_send_shift(self):
        self.assertTrue(self.start_w())
        def guard():
            self.clock.now = 100.3
            return True
        self.assertFalse(self.sprint(.2, guard=guard))
        snapshot = self.controller.sprint_snapshot()
        self.assertEqual(snapshot.requested_deadline, 100.2)
        self.assertIsNone(snapshot.pressed_at)
        self.assertEqual(snapshot.expired_reason, 'deadline_expired')
        self.assertEqual(self.events, [('down', 'w', 100.)])
        self.assertTrue(self.controller.forward_held)
        self.task.loop.assert_not_called()

    def test_guard_false_or_exception_before_and_during_wait_failcloses(self):
        for during_wait in (False, True):
            for raises in (False, True):
                with self.subTest(during_wait=during_wait, raises=raises):
                    self.clock.now = 100.
                    self.controller = self.make_controller()
                    self.assertTrue(self.start_w())
                    epoch = self.controller._direction_epoch
                    calls = []
                    def guard():
                        calls.append(self.clock.now)
                        if during_wait and len(calls) == 1:
                            return True
                        if raises:
                            raise RuntimeError('mock guard')
                        return False
                    self.assertFalse(self.sprint(guard=guard))
                    self.assertFalse(self.controller._held_keys)
                    self.assertTrue(self.controller._cancel.is_set())
                    receipt = self.controller.sprint_snapshot()
                    self.assertEqual(receipt.pressed_at is not None, during_wait)
                    self.assertTrue(receipt.release_confirmed)
                    self.assert_motion(self.controller.drain_direction_motion(), self.clock.now - 100., epoch)
                    self.assertFalse(self.sprint())

    def test_cancel_focus_pause_disable_and_exit_during_wait_release_all(self):
        for action in ('cancel', 'focus', 'pause', 'disable', 'exit'):
            with self.subTest(action=action):
                self.clock.now = 100.
                self.controller = self.make_controller()
                self.assertTrue(self.start_w())
                epoch = self.controller._direction_epoch
                def sleep(seconds):
                    self.clock.sleep(seconds)
                    if action == 'cancel':
                        self.controller._cancel.set()
                    elif action == 'focus':
                        flight.win32gui.GetForegroundWindow.return_value = 8
                    elif action == 'pause':
                        self.task.executor.paused = True
                    elif action == 'disable':
                        self.task.enabled = False
                    else:
                        self.task.executor.exit_event.set()
                try:
                    with patch.object(flight.time, 'sleep', side_effect=sleep):
                        self.assertFalse(self.sprint())
                    self.assertTrue(self.controller._cancel.is_set())
                    self.assertFalse(self.controller._held_keys)
                    self.assertTrue(self.controller.sprint_snapshot().release_confirmed)
                    self.assert_motion(self.controller.drain_direction_motion(), .02, epoch)
                finally:
                    flight.win32gui.GetForegroundWindow.return_value = 7
                    self.task.executor.paused, self.task.enabled = False, True
                    self.task.executor.exit_event.clear()
                self.assertFalse(self.sprint())

    def test_guard_blocking_watchdog_cannot_revive_expired_heartbeat(self):
        self.assertTrue(self.start_w())
        epoch = self.controller._direction_epoch
        calls = []
        def guard():
            calls.append(self.clock.now)
            if len(calls) > 1:
                self.clock.now += 2.
                self.tick()
            return True
        self.assertFalse(self.sprint(guard=guard))
        self.assertGreater(len(calls), 1)
        self.assertIn('心跳', self.controller.interruption_reason)
        self.assertFalse(self.controller._held_keys)
        self.assertTrue(self.controller._cancel.is_set())
        self.assertTrue(self.controller.sprint_snapshot().late)
        self.assert_motion(self.controller.drain_direction_motion(), self.clock.now - 100., epoch)

    def test_wait_exception_cleans_up_and_propagates(self):
        self.assertTrue(self.start_w())
        epoch = self.controller._direction_epoch
        def broken_loop(**kwargs):
            self.clock.now += .1
            raise RuntimeError('mock wait')
        self.task.loop.side_effect = broken_loop
        with self.assertRaisesRegex(RuntimeError, 'mock wait'):
            self.sprint()
        self.assertFalse(self.controller._held_keys)
        self.assertTrue(self.controller._cancel.is_set())
        self.assertTrue(self.controller.sprint_snapshot().release_confirmed)
        self.assert_motion(self.controller.drain_direction_motion(), .1, epoch)

    def test_explicit_stop_is_false_but_normal_short_loop_keeps_legacy_success(self):
        for explicit_stop in (False, True):
            with self.subTest(explicit_stop=explicit_stop):
                self.clock.now = 100.
                self.controller = self.make_controller()
                self.assertTrue(self.start_w())
                epoch, motion_epoch = self.controller._direction_epoch, self.controller.motion_epoch
                def short_loop(**kwargs):
                    self.clock.now += .1
                    if explicit_stop:
                        self.controller.stop_sprint('caller_cancel')
                    return iter(())
                self.task.loop.side_effect = short_loop
                self.assertEqual(self.sprint(), not explicit_stop)
                self.assertEqual(self.controller._held_keys, {'w'})
                self.assertEqual(self.controller.direction_held, 'W')
                self.assertEqual(self.controller._direction_epoch, epoch)
                self.assertEqual(self.controller.motion_epoch, motion_epoch)
                self.assertTrue(self.controller.sprint_snapshot().release_confirmed)
                self.assertFalse(self.controller._cancel.is_set())
                self.controller.stop_forward()
                self.assert_motion(self.controller.drain_direction_motion(), .1, epoch)

    def test_failed_shift_release_keeps_tail_ownership_and_failcloses(self):
        for raises in (False, True):
            with self.subTest(raises=raises):
                self.clock.now = 100.
                self.controller = self.make_controller()
                self.assertTrue(self.start_w())
                epoch = self.controller._direction_epoch
                def failed_up(key):
                    if key == 'shift':
                        if raises:
                            raise RuntimeError('mock key up')
                        return False
                    return self.key_up(key)
                self.interaction.send_key_up.side_effect = failed_up
                try:
                    with self.assertLogs(flight.__name__, level='ERROR'):
                        self.assertFalse(self.sprint(.5))
                        receipt = self.controller.sprint_snapshot()
                    self.assertFalse(receipt.release_confirmed)
                    self.assertIsNone(receipt.released_at)
                    self.assertTrue(receipt.sprint_owned)
                    self.assertEqual(self.controller._held_keys, {'shift'})
                    self.assertTrue(self.controller._cancel.is_set())
                finally:
                    self.interaction.send_key_up.side_effect = self.key_up
                self.clock.now += .1
                self.assertTrue(self.controller.release_all())
                receipt = self.controller.sprint_snapshot()
                self.assertTrue(receipt.release_confirmed)
                self.assertEqual(receipt.released_at, self.clock.now)
                self.assertAlmostEqual(receipt.late_seconds, .1)
                self.assert_motion(self.controller.drain_direction_motion(), .5, epoch)
                self.assertFalse(self.sprint())

    def test_shift_release_latency_is_accounted_without_ending_w(self):
        self.assertTrue(self.start_w())
        epoch, motion_epoch = self.controller._direction_epoch, self.controller.motion_epoch
        def delayed_up(key):
            if key == 'shift':
                self.clock.now += .04
            return self.key_up(key)
        self.interaction.send_key_up.side_effect = delayed_up
        self.assertTrue(self.sprint(.5))
        self.assertAlmostEqual(self.controller.sprint_snapshot().late_seconds, .04)
        self.assertEqual(self.controller._direction_epoch, epoch)
        self.assertEqual(self.controller.motion_epoch, motion_epoch)
        self.controller.stop_forward()
        self.assert_motion(self.controller.drain_direction_motion(), .54, epoch)

    def test_authorized_or_pulse_mode_never_borrows_legacy_hold(self):
        guard = Mock(return_value=True)
        self.assertTrue(self.controller.authorize_forward_until(101., 1, lambda: True))
        with patch.object(self.controller, 'hold', side_effect=AssertionError('不可绕过授权')):
            self.assertFalse(self.sprint(guard=guard))
        guard.assert_not_called()
        self.assertEqual(self.controller._held_keys, {'w'})
        self.assertEqual(self.controller.forward_authorization_snapshot().status, 'active')
        self.controller.release_all()
        for field, value in (('_pulse_running', True), ('_pulse_deadline', 101.)):
            with self.subTest(field=field):
                controller = self.make_controller()
                self.assertTrue(self.start_w(controller))
                setattr(controller, field, value)
                with patch.object(controller, 'hold', side_effect=AssertionError('不可借用 pulse')):
                    self.assertFalse(self.sprint(controller=controller, guard=guard))
                self.assertIsNone(controller.sprint_snapshot())
                self.assertEqual(controller._held_keys, {'w'})
                controller.release_all()
        guard.assert_not_called()

    def test_diagonal_or_unowned_modifier_is_rejected(self):
        for direction in ('WA', 'WD', 'A', 'S', 'D', 'SA', 'SD', 'W'):
            with self.subTest(direction=direction):
                controller = self.make_controller()
                self.assertTrue(controller.start_direction(direction, screen_guard=lambda: True))
                if direction == 'W':
                    self.assertTrue(controller._down('shift'))
                held, epoch = set(controller._held_keys), controller._direction_epoch
                guard = Mock(return_value=True)
                with patch.object(controller, 'hold', side_effect=AssertionError('不可裸叠辅助键')):
                    self.assertFalse(self.sprint(controller=controller, guard=guard))
                guard.assert_not_called()
                self.assertEqual(controller._held_keys, held)
                self.assertEqual(controller._direction_epoch, epoch)
                self.assertIsNone(controller.sprint_snapshot())
                controller.release_all()

    def test_waiting_guard_stop_does_not_release_a_successor_sprint(self):
        self.assertTrue(self.start_w())
        calls = []
        def guard():
            calls.append(self.clock.now)
            if len(calls) > 1:
                self.controller.stop_sprint('caller_cancel')
                self.clock.now += .01
                self.assertTrue(self.controller.start_sprint_until(
                    self.clock.now + .5, cooldown=0., screen_guard=lambda: True))
            return True
        self.controller.sprint_cooldown = 0.
        self.assertFalse(self.sprint(.5, guard=guard, cooldown=0.))
        self.assertEqual(self.controller._held_keys, {'w', 'shift'})
        self.assertTrue(self.controller.sprint_snapshot().sprint_owned)
        self.assertEqual(self.controller.direction_held, 'W')

    def test_waiting_guard_direction_switch_keeps_w_accounted_to_switch(self):
        self.assertTrue(self.start_w())
        epoch = self.controller._direction_epoch
        calls = []
        def guard():
            calls.append(self.clock.now)
            if len(calls) > 1:
                self.assertTrue(self.controller.start_direction('S', screen_guard=lambda: True))
            return True
        self.assertFalse(self.sprint(guard=guard))
        self.assertEqual(self.controller.direction_held, 'S')
        receipt = self.controller.sprint_snapshot()
        self.assertEqual(receipt.expired_reason, 'direction_changed')
        self.assertTrue(receipt.release_confirmed)
        self.assertFalse(self.controller._cancel.is_set())
        self.controller.stop_direction()
        motion = self.controller.drain_direction_motion()
        self.assert_motion([item for item in motion if item.key == 'W'], calls[-1] - 100., epoch)

    def test_shift_dispatch_failure_or_exception_cleans_up(self):
        for raises in (False, True):
            with self.subTest(raises=raises):
                self.clock.now = 100.
                self.controller = self.make_controller()
                self.assertTrue(self.start_w())
                def failed_down(key, **kwargs):
                    self.key_down(key, **kwargs)
                    if raises:
                        raise RuntimeError('mock shift down')
                    return False
                self.interaction.send_key_down.side_effect = failed_down
                try:
                    if raises:
                        with self.assertRaisesRegex(RuntimeError, 'mock shift down'):
                            self.sprint()
                    else:
                        self.assertFalse(self.sprint())
                    self.assertFalse(self.controller._held_keys)
                    self.assertTrue(self.controller._cancel.is_set())
                    self.assertTrue(self.controller.sprint_snapshot().release_confirmed)
                finally:
                    self.interaction.send_key_down.side_effect = self.key_down

    def test_legacy_non_direction_call_keeps_boolean_hold_behavior(self):
        for moving in (False, True):
            with self.subTest(moving=moving):
                self.clock.now = 100.
                controller = self.make_controller()
                if moving:
                    self.assertTrue(controller.start_forward())
                with patch.object(controller, 'hold', wraps=controller.hold) as hold:
                    self.assertTrue(controller.sprint(.1))
                    hold.assert_called_once_with('shift', .1)
                self.assertIsNone(controller.sprint_snapshot())
                self.assertAlmostEqual(controller._sprint_last_at, self.clock.now)
                self.assertNotIn('shift', controller._held_keys)
                self.assertEqual('w' in controller._held_keys, moving)
                self.assertFalse(controller.sprint(.1))
                controller.release_all()


if __name__ == '__main__':
    unittest.main()
