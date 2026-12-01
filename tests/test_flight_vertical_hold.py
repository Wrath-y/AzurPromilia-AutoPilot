"""独立升降键离线合同：只用 fake 窗口、时钟、派发和守卫。"""
import dataclasses
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

with patch.dict('sys.modules', {'win32gui': Mock()}):
    from src.interaction import flight


class PairedAdapter:
    """与内置适配器相同：无 down 配对时 up 返回 True，但不发事件。"""

    def __init__(self, test):
        self.test = test
        self._input_lock = threading.RLock()
        self._pressed_keys = {}

    @staticmethod
    def _key_identity(key):
        return key.lower()

    def send_key_down(self, key, *, activate):
        with self._input_lock:
            self._pressed_keys[key] = self._pressed_keys.get(key, 0) + 1
            return self.test.down(key, activate=activate)

    def send_key_up(self, key):
        with self._input_lock:
            if not self._pressed_keys.get(key):
                return True
            self._pressed_keys[key] -= 1
            return self.test.up(key)


class VerticalHoldTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.events = []
        self.io = SimpleNamespace(send_key_down=Mock(side_effect=self.down),
                                  send_key_up=Mock(side_effect=self.up))
        self.task = SimpleNamespace(
            enabled=True, executor=SimpleNamespace(paused=False, exit_event=threading.Event(), interaction=self.io),
            loop=Mock(side_effect=AssertionError('辅助升降不得进入阻塞任务循环')))
        for p in (patch.object(flight.time, 'monotonic', lambda: self.now),
                  patch.object(flight, 'game_input_allowed', self.allowed),
                  patch.object(flight.time, 'sleep', side_effect=AssertionError('辅助升降不得 sleep'))):
            p.start()
            self.addCleanup(p.stop)
        self.f = self.controller()

    def allowed(self, task):
        return task.enabled and not task.executor.paused and not task.executor.exit_event.is_set()

    def controller(self, **kwargs):
        controller = flight.FlightController(self.task, **kwargs)
        controller._watcher = Mock()  # 用 fake 时钟手动执行一轮真正 watchdog 逻辑。
        self.addCleanup(controller.close)
        return controller

    def down(self, key, *, activate):
        self.assertFalse(activate)
        self.events.append(('down', key, self.now))
        return True

    def up(self, key):
        self.events.append(('up', key, self.now))
        return True

    def w(self, controller=None):
        return (controller or self.f).start_direction('W', screen_guard=lambda: True)

    def start(self, direction='ascend', duration=.5, token=1, guard=lambda: True,
              admission=None, controller=None, active_guard=None):
        return (controller or self.f).start_vertical_hold(
            direction, duration, action_token=token, screen_guard=guard, admission_deadline=admission,
            active_guard=active_guard)

    def tick(self):
        self.f._done = Mock(wait=Mock(side_effect=[False, True]))
        self.f._watch_input()

    def test_forward_limit_watchdog_releases_without_waiting_for_control_tick(self):
        self.assertFalse(self.f.limit_forward_hold_until(100.4))
        self.assertTrue(self.w())
        self.assertTrue(self.f.limit_forward_hold_until(100.4))
        self.assertTrue(self.f.limit_forward_hold_until(101.))  # 不得延长当前代次。
        self.now = 100.3
        self.assertTrue(self.f.refresh_direction(screen_guard=lambda: True))
        self.now = 100.41
        self.tick()
        self.assertEqual(self.events, [('down', 'w', 100.), ('up', 'w', 100.41)])
        self.assertFalse(self.f.clear_forward_hold_limit())
        self.assertFalse(self.f._cancel.is_set())

    def test_forward_limit_can_clear_before_expiry_on_handoff(self):
        self.assertTrue(self.w())
        self.assertTrue(self.f.limit_forward_hold_until(100.4))
        self.now = 100.2
        self.assertTrue(self.f.clear_forward_hold_limit())
        self.now = 100.5
        self.tick()
        self.assertEqual(self.events, [('down', 'w', 100.)])

    def test_vertical_guard_is_checked_after_adapter_wait(self):
        fresh = True
        self.assertTrue(self.w())

        class DelayedLock:
            def __enter__(lock):
                nonlocal fresh
                self.now = 100.05
                fresh = False

            def __exit__(lock, *_):
                pass

        self.io._input_lock = DelayedLock()
        receipt = self.start(admission=100.1, active_guard=lambda: fresh)
        self.assertEqual(receipt.reason, 'active_guard_denied')
        self.assertIsNone(receipt.dispatch_started_at)
        self.assertEqual(self.events, [('down', 'w', 100.), ('up', 'w', 100.05)])

    def test_normal_watchdog_release_keeps_w_epoch_and_horizontal_accounting(self):
        self.assertTrue(self.w())
        motion_epoch = self.f.motion_epoch
        self.now = 100.2
        first = self.start()
        self.assertEqual(first.status, 'active')
        self.assertTrue(first.vertical_owned and first.down_confirmed)
        self.assertFalse(first.release_confirmed)
        self.assertEqual(first.key, 'space')  # 默认起飞/上升共用；只允许飞行守卫下借用。
        self.assertEqual(first.pressed_at, 100.2)
        self.assertEqual(first.deadline, 100.7)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.deadline = 999.
        self.now = 100.5
        self.assertTrue(self.w())
        self.assertEqual(self.f.vertical_hold_snapshot(1).deadline, first.deadline)
        first_motion = self.f.drain_direction_motion()
        self.now = 100.75
        self.tick()
        receipt = self.f.vertical_hold_snapshot()
        self.assertEqual(receipt.reason, 'deadline_expired')
        self.assertEqual(receipt.ended_at, 100.75)
        self.assertEqual(receipt.released_at, 100.75)
        self.assertEqual(receipt.release_attempted_at, 100.75)
        self.assertTrue(receipt.release_confirmed and receipt.late)
        self.assertFalse(receipt.vertical_owned)
        self.assertAlmostEqual(receipt.late_seconds, .05)
        self.assertAlmostEqual(receipt.held_seconds, .55)
        self.assertEqual(self.f.direction_held, 'W')
        self.assertEqual(self.f.motion_epoch, motion_epoch)
        self.assertEqual(self.f._verified_at, 100.5)
        self.assertEqual(self.events, [('down', 'w', 100.), ('down', 'space', 100.2), ('up', 'space', 100.75)])
        self.now = 101.
        self.f.stop_forward()
        motion = first_motion + self.f.drain_direction_motion()
        self.assertTrue(all(item.key == 'W' and item.epoch == first.direction_epoch for item in motion))
        self.assertAlmostEqual(sum(item.held_seconds for item in motion), 1.)
        self.assertEqual(motion[-1].released_at, 101.)
        self.task.loop.assert_not_called()

    def test_confirmation_sets_deadline_once_but_never_renews_w_heartbeat(self):
        self.assertTrue(self.w())

        def slow_down(key, *, activate):
            self.down(key, activate=activate)
            self.now += .2
            return True

        self.io.send_key_down.side_effect = slow_down
        self.now = 100.1
        receipt = self.start('descend', 3.)
        self.assertEqual(flight.FlightController.MAX_VERTICAL_HOLD_SECONDS, 3.)
        self.assertAlmostEqual(receipt.dispatch_started_at, 100.1)
        self.assertAlmostEqual(receipt.pressed_at, 100.3)
        self.assertAlmostEqual(receipt.deadline, 103.3)
        self.assertEqual(receipt.key, 'ctrl')
        self.now = 101.
        self.assertTrue(self.f.verify())
        self.assertFalse(self.f.stop_vertical_hold(True))
        self.assertIsNone(self.start(token=1, guard=Mock(side_effect=AssertionError('不得重验'))))
        self.assertIsNone(self.start(token=2))
        self.assertEqual(self.f.vertical_hold_snapshot().deadline, receipt.deadline)
        self.assertEqual(self.f._verified_at, 100.)
        self.now = 101.81
        self.tick()
        ended = self.f.vertical_hold_snapshot(1)
        self.assertEqual(ended.reason, '看门狗心跳超时')
        self.assertTrue(ended.release_confirmed)
        self.assertIsNone(self.f.direction_held)
        self.assertEqual([item[:2] for item in self.events[-2:]], [('up', 'ctrl'), ('up', 'w')])

    def test_full_route_hold_requires_admission_and_active_guard_never_extends_deadline(self):
        self.assertTrue(self.w())
        self.assertIsNone(self.start(duration=15., admission=100.1))
        self.assertIsNone(self.start(duration=15., active_guard=lambda: True))
        self.assertIsNone(self.start(duration=15.001, admission=100.1, active_guard=lambda: True))
        receipt = self.start(duration=15., admission=100.1, active_guard=lambda: True)
        self.assertEqual(receipt.deadline, 115.)
        for i in range(1,15):
            self.now = 100.+i
            self.assertTrue(self.f.refresh_direction(screen_guard=lambda: True))
            self.assertEqual(self.f.vertical_hold_snapshot(1).deadline,115.)
        self.now=115.
        self.tick()
        self.assertEqual(self.f.vertical_hold_snapshot(1).held_seconds,15.)
        self.assertEqual([e[:2] for e in self.events],[('down','w'),('down','space'),('up','space')])

    def test_repress_requires_real_pair_keeps_heartbeat_and_refuses_revive(self):
        adapter = PairedAdapter(self)
        self.task.executor.interaction = adapter
        repress = lambda guard: self.f.repress_owned_forward(guard=guard,deadline=self.now+.1)
        self.assertFalse(repress(lambda: True))
        self.assertTrue(self.w())
        self.now=100.55
        self.assertTrue(repress(lambda: True))
        self.assertEqual(self.events,[('down','w',100.),('up','w',100.55),('down','w',100.55)])
        self.assertEqual(self.f._verified_at,100.)
        adapter._pressed_keys['w']=0
        self.assertFalse(repress(lambda: True))
        self.assertEqual(len(self.events),3)
        adapter._pressed_keys['w']=1
        checks=iter((True,False))
        self.assertFalse(repress(lambda: next(checks)))
        self.assertIsNone(self.f.direction_held)
        self.assertEqual(self.events[-1],('up','w',100.55))
        self.assertEqual(len(self.events),4)

    def test_full_three_second_hold_can_run_with_existing_w_heartbeat(self):
        self.assertTrue(self.w())
        receipt = self.start(duration=3.)
        for now in (101., 102., 102.99):
            self.now = now
            self.assertTrue(self.f.refresh_direction(screen_guard=lambda: True))
            self.assertEqual(self.f.vertical_hold_snapshot(1).deadline, receipt.deadline)
        self.now = 103.
        self.tick()
        ended = self.f.vertical_hold_snapshot(1)
        self.assertTrue(ended.release_confirmed)
        self.assertEqual(ended.held_seconds, 3.)
        self.assertEqual(ended.reason, 'deadline_expired')
        self.assertEqual(self.f.direction_held, 'W')

    def test_only_continuous_pure_w_no_invalid_parameters_or_truncation(self):
        guard = Mock(return_value=True)
        self.assertTrue(self.f.start_forward())
        self.assertIsNone(self.start(guard=guard))
        self.assertTrue(self.f.start_direction('WA', screen_guard=lambda: True))
        self.assertIsNone(self.start(guard=guard))
        self.assertTrue(self.w())
        for duration in (None, False, 0., -1., float('nan'), float('inf'), 3.000001):
            self.assertIsNone(self.start(duration=duration, guard=guard))
        for token in (False, 0, -2, 1.0, '1'):
            self.assertIsNone(self.start(token=token, guard=guard))
        self.assertIsNone(self.start('space', guard=guard))
        self.assertIsNone(self.start(guard=guard, admission=self.now))
        self.assertIsNone(self.start(guard=guard, admission=float('inf')))
        guard.assert_not_called()
        self.assertIsNone(self.f.vertical_hold_snapshot())
        self.assertEqual(self.f.direction_held, 'W')
        self.assertEqual(self.start(duration=3.).requested_seconds, 3.)

    def test_conflicting_aliases_and_system_keys_cannot_become_auxiliary(self):
        cases = (
            ('ascend', dict(ascend_key='W')),
            ('descend', dict(descend_key='A')),
            ('ascend', dict(ascend_key='i', forward_key='I')),
            ('descend', dict(descend_key='ctrl_r', sprint_key='LCTRL')),
            ('ascend', dict(ascend_key='j', takeoff_key='J')),
            ('ascend', dict(ascend_key='K', dismount_key='k')),
            ('descend', dict(descend_key=' ', ascend_key='space')),
            ('descend', dict(descend_key='alt')),
            ('ascend', dict(ascend_key='ctrl+w')),
        )
        for direction, kwargs in cases:
            with self.subTest(direction=direction, kwargs=kwargs):
                f = self.controller(**kwargs)
                self.assertTrue(self.w(f))
                guard = Mock(return_value=True)
                self.assertIsNone(self.start(direction, controller=f, guard=guard))
                guard.assert_not_called()
                self.assertEqual(f.direction_held, 'W')
                f.close()

    def test_sprint_pulse_and_blocking_hold_mutual_exclusion(self):
        self.assertTrue(self.w())
        called = Mock(return_value=True)

        def vertical_guard():
            self.assertFalse(self.f.start_sprint_until(101., screen_guard=called))
            self.assertFalse(self.f.hold('x', .1, screen_guard=called))
            self.assertIsNone(self.f.cardinal_pulse('S', .1, screen_guard=called))
            self.assertIsNone(self.start(token=2, guard=called))
            return True

        self.assertTrue(self.start(guard=vertical_guard).down_confirmed)
        vertical_guard()  # 同样覆盖已按下的状态。
        self.assertTrue(self.f.stop_vertical_hold(1))

        def sprint_guard():
            self.assertIsNone(self.start(token=2, guard=called))
            return True

        self.assertTrue(self.f.start_sprint_until(101., screen_guard=sprint_guard))
        self.assertIsNone(self.start(token=2, guard=called))
        self.assertTrue(self.f.stop_sprint())
        self.assertTrue(self.start(token=2).down_confirmed)
        called.assert_not_called()
        self.assertEqual(self.f.direction_held, 'W')

    def test_action_token_stop_and_replay_cannot_touch_new_owner(self):
        self.assertTrue(self.w())
        self.assertTrue(self.start(token=2).vertical_owned)
        self.assertTrue(self.f.stop_vertical_hold(2, reason='caller_stop'))
        self.assertEqual(self.f.vertical_hold_snapshot(2).reason, 'caller_stop')
        self.assertIsNone(self.start(token=1))
        self.assertIsNone(self.start(token=2))
        self.now = 100.2
        new = self.start('descend', token=3)
        self.assertTrue(new.vertical_owned)
        self.assertTrue(self.f.stop_vertical_hold(2))
        self.assertFalse(self.f.stop_vertical_hold(1))
        self.assertTrue(self.f.vertical_hold_snapshot(3).vertical_owned)
        self.assertEqual(self.events[-1], ('down', 'ctrl', 100.2))
        self.assertEqual(self.f.direction_held, 'W')

    def test_delayed_guard_cannot_revive_after_direction_epoch_change(self):
        self.assertTrue(self.w())
        thread, unblock, record = self.start_in_guard()
        try:
            self.assertTrue(self.f.start_direction('WD', screen_guard=lambda: True))
            self.assertTrue(self.w())
            self.assertTrue(self.start('descend', token=2).vertical_owned)
        finally:
            unblock.set()
            thread.join(2.)
        self.assertFalse(thread.is_alive())
        self.assertEqual(record[0].reason, 'direction_changed')
        self.assertIsNone(record[0].dispatch_started_at)
        self.assertFalse(record[0].down_confirmed)
        self.assertNotEqual(record[0].direction_epoch, self.f.vertical_hold_snapshot(2).direction_epoch)
        self.assertTrue(self.f.vertical_hold_snapshot(2).vertical_owned)
        self.assertNotIn('space', [event[1] for event in self.events])

    def start_in_guard(self, result=True, **kwargs):
        entered = threading.Event()
        unblock = threading.Event()
        returns = []

        def guard():
            entered.set()
            if not unblock.wait(2.):
                raise AssertionError('测试未解除守卫')
            return result

        thread = threading.Thread(target=lambda: returns.append(self.start(guard=guard, **kwargs)), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2.)
        self.addCleanup(unblock.set)
        self.assertTrue(entered.wait(2.))
        return thread, unblock, returns

    def test_blocked_start_guard_does_not_prevent_watchdog_releasing_w(self):
        self.assertTrue(self.w())
        thread, unblock, returns = self.start_in_guard()
        try:
            self.now = 101.9
            self.tick()
            self.assertEqual(self.events, [('down', 'w', 100.), ('up', 'w', 101.9)])
            self.assertTrue(thread.is_alive())
        finally:
            unblock.set()
            thread.join(2.)
        self.assertEqual(returns[0].reason, '看门狗心跳超时')
        self.assertIsNone(returns[0].pressed_at)

    def test_expired_guard_result_never_dispatches_or_cancels_new_action(self):
        self.assertTrue(self.w())
        thread, unblock, returns = self.start_in_guard(result=False, admission=100.2)
        try:
            self.now = 100.3
            self.tick()
            self.assertTrue(self.start('descend', token=2).vertical_owned)
        finally:
            unblock.set()
            thread.join(2.)
        self.assertEqual(returns[0].reason, 'admission_expired')
        self.assertIsNone(returns[0].dispatch_started_at)
        self.assertTrue(self.f.vertical_hold_snapshot(2).vertical_owned)
        self.assertEqual(self.f.direction_held, 'W')

    def test_blocked_refresh_guard_does_not_prevent_auxiliary_release(self):
        self.assertTrue(self.w())
        self.assertTrue(self.start().vertical_owned)
        entered = threading.Event()
        unblock = threading.Event()

        def guard():
            entered.set()
            return unblock.wait(2.)

        thread = threading.Thread(target=lambda: self.f.refresh_direction(screen_guard=guard), daemon=True)
        thread.start()
        try:
            self.assertTrue(entered.wait(2.))
            self.now = 100.6
            self.tick()
            self.assertTrue(self.f.vertical_hold_snapshot(1).release_confirmed)
            self.assertEqual(self.f.direction_held, 'W')
        finally:
            unblock.set()
            thread.join(2.)
        self.assertFalse(thread.is_alive())

    def test_watchdog_releases_both_when_cached_world_frame_stales_during_main_loop_stall(self):
        self.assertTrue(self.w())
        capture_guard = Mock(return_value=True)
        source_stamp = self.now
        cache_guard = Mock(side_effect=lambda: self.now - source_stamp <= .6)
        self.assertTrue(self.start(duration=2., guard=capture_guard, active_guard=cache_guard).vertical_owned)
        self.now = 100.5
        self.tick()
        self.assertTrue(self.f.vertical_hold_snapshot(1).vertical_owned)
        self.now = 100.61
        self.tick()  # 主控制循环没有下一帧也会收尾，不等 W 心跳或辅助截止。
        capture_guard.assert_called_once_with()
        self.assertEqual(cache_guard.call_count, 3)  # 派发前复查一次，watchdog 查两次。
        receipt = self.f.vertical_hold_snapshot(1)
        self.assertEqual(receipt.reason, 'active_guard_denied')
        self.assertTrue(receipt.release_confirmed)
        self.assertEqual(receipt.deadline, 102.)
        self.assertEqual(receipt.released_at, 100.61)
        self.assertEqual(self.f._verified_at, 100.)
        self.assertEqual(self.events, [('down', 'w', 100.), ('down', 'space', 100.),
                                      ('up', 'space', 100.61), ('up', 'w', 100.61)])

    def test_late_async_cache_denial_does_not_affect_replacement_token_or_block_stop(self):
        self.assertTrue(self.w())
        entered = threading.Event()
        unblock = threading.Event()

        caller = threading.current_thread()

        def cache_guard():
            if threading.current_thread() is caller:
                return True  # 先通过派发前复检；仅延迟 watchdog 的后续读。
            entered.set()
            if not unblock.wait(2.):
                raise AssertionError('测试未解除缓存守卫')
            return False

        self.assertTrue(self.start(active_guard=cache_guard).vertical_owned)
        thread = threading.Thread(target=self.tick, daemon=True)
        thread.start()
        try:
            self.assertTrue(entered.wait(2.))
            self.assertTrue(self.f.stop_vertical_hold(1))
            self.assertTrue(self.start('descend', token=2).vertical_owned)
        finally:
            unblock.set()
            thread.join(2.)
        self.assertFalse(thread.is_alive())
        self.assertEqual(self.f.vertical_hold_snapshot(1).reason, 'stopped')
        self.assertTrue(self.f.vertical_hold_snapshot(2).vertical_owned)
        self.assertFalse(self.f._cancel.is_set())

    def test_active_cache_non_boolean_or_exception_fails_closed(self):
        for cache in (Mock(side_effect=[True, RuntimeError('cache unavailable')]),
                      Mock(side_effect=[True, SimpleNamespace(fresh=False)])):
            with self.subTest(cache=cache):
                self.f = self.controller()
                self.assertTrue(self.w())
                self.assertTrue(self.start(active_guard=cache).vertical_owned)
                self.tick()
                receipt = self.f.vertical_hold_snapshot(1)
                self.assertEqual(receipt.reason, 'active_guard_denied')
                self.assertTrue(receipt.release_confirmed)
                self.assertIsNone(self.start(token=2))
                self.assertEqual([event[:2] for event in self.events[-4:]], [
                    ('down', 'w'), ('down', 'space'), ('up', 'space'), ('up', 'w')])

    def test_dispatch_after_admission_is_never_published_as_active(self):
        self.assertTrue(self.w())

        def slow_down(key, *, activate):
            self.down(key, activate=activate)
            self.now = 100.6
            return True

        self.io.send_key_down.side_effect = slow_down
        self.now = 100.1
        receipt = self.start(admission=100.4)
        self.assertTrue(receipt.down_confirmed and receipt.release_confirmed)
        self.assertFalse(receipt.vertical_owned)
        self.assertEqual(receipt.reason, 'dispatch_late')
        self.assertEqual(receipt.dispatch_started_at, 100.1)
        self.assertEqual(receipt.pressed_at, 100.6)
        self.assertEqual(receipt.released_at, 100.6)
        self.assertAlmostEqual(receipt.dispatch_late_seconds, .2)
        self.assertEqual(receipt.deadline, 101.1)
        self.assertEqual(self.f.direction_held, 'W')

    def test_down_failure_leaves_uncertain_not_accepted_and_attempts_up(self):
        for result in (False, None, RuntimeError('down threw after send')):
            with self.subTest(result=result):
                f = self.controller()
                self.io.send_key_down.side_effect = self.down
                self.assertTrue(self.w(f))

                def uncertain_down(key, *, activate):
                    self.down(key, activate=activate)
                    if isinstance(result, Exception):
                        raise result
                    return result

                self.io.send_key_down.side_effect = uncertain_down
                receipt = self.start(controller=f)
                self.assertEqual(receipt.reason, 'dispatch_unconfirmed')
                self.assertIsNotNone(receipt.dispatch_started_at)
                self.assertIsNotNone(receipt.dispatch_finished_at)
                self.assertIsNone(receipt.pressed_at)
                self.assertIsNone(receipt.deadline)
                self.assertFalse(receipt.down_confirmed)
                self.assertIsNotNone(receipt.release_attempted_at)
                self.assertIsNotNone(receipt.release_acknowledged_at)
                self.assertFalse(receipt.release_confirmed)
                self.assertIsNone(receipt.released_at)
                self.assertFalse(receipt.vertical_owned)
                self.assertTrue(f._cancel.is_set())
                self.assertEqual([item[:2] for item in self.events[-2:]], [('up', 'space'), ('up', 'w')])

    def test_pause_cancel_stop_forward_release_all_and_close_cleanup(self):
        for stop, reason in (
            (lambda f: self.task.executor.exit_event.set(), '输入门控拒绝（失去前台/暂停/禁用/退出/取消）'),
            (lambda f: setattr(self.task.executor, 'paused', True), '输入门控拒绝（失去前台/暂停/禁用/退出/取消）'),
            (lambda f: f._cancel.set(), '输入门控拒绝（失去前台/暂停/禁用/退出/取消）'),
            (lambda f: f.stop_forward(), 'forward_stopped'),
            (lambda f: f.release_all(), 'released_all'),
            (lambda f: f.close(), 'cancelled'),
        ):
            with self.subTest(reason=reason):
                self.task.executor.exit_event.clear()
                self.task.executor.paused = False
                f = self.controller()
                self.assertTrue(self.w(f))
                self.assertTrue(self.start(controller=f).vertical_owned)
                stop(f)
                snapshot = f.vertical_hold_snapshot(1)
                self.assertEqual(snapshot.reason, reason)
                self.assertTrue(snapshot.release_confirmed)
                self.assertFalse(snapshot.vertical_owned)
                self.assertFalse(f._held_keys)

    def test_guard_reject_and_exception_fail_closed_without_aux_dispatch(self):
        for guard in (lambda: False, Mock(side_effect=RuntimeError('bad probe'))):
            with self.subTest(guard=guard):
                f = self.controller()
                self.assertTrue(self.w(f))
                snapshot = self.start(controller=f, guard=guard)
                self.assertEqual(snapshot.reason, 'screen_guard_denied')
                self.assertIsNone(snapshot.dispatch_started_at)
                self.assertIsNone(snapshot.release_attempted_at)
                self.assertFalse(snapshot.down_confirmed)
                self.assertTrue(f._cancel.is_set())
                self.assertEqual(self.events[-1][:2], ('up', 'w'))

    def test_up_failure_preserves_owner_until_confirmed_retry_with_late_tail(self):
        self.assertTrue(self.w())
        self.assertTrue(self.start().down_confirmed)
        fail = True

        def up(key):
            if key == 'space' and fail:
                return False
            return self.up(key)

        self.io.send_key_up.side_effect = up
        self.now = 100.6
        with self.assertLogs('src.interaction.flight', 'ERROR'):
            self.tick()
        failed = self.f._vertical_receipt_locked(1)
        self.assertEqual(failed.reason, 'release_unconfirmed')
        self.assertTrue(failed.vertical_owned)
        self.assertFalse(failed.release_confirmed)
        self.assertIsNone(failed.released_at)
        self.assertAlmostEqual(failed.late_seconds, .1)
        self.assertNotIn('w', self.f._held_keys)
        fail = False
        self.now = 100.8
        self.assertTrue(self.f.close())
        recovered = self.f.vertical_hold_snapshot(1)
        self.assertTrue(recovered.release_confirmed)
        self.assertEqual(recovered.released_at, 100.8)
        self.assertAlmostEqual(recovered.late_seconds, .3)
        self.assertTrue(self.f._cancel.is_set())

    def test_adapter_ownership_blocks_conflict_and_does_not_fake_up_after_external_pause(self):
        self.task.executor.interaction = adapter = PairedAdapter(self)
        self.assertTrue(self.w())
        adapter._pressed_keys['space'] = 1  # 模拟外部已持同一物理键。
        denied = self.start()
        self.assertEqual(denied.reason, 'key_owned_elsewhere')
        self.assertIsNone(denied.dispatch_started_at)
        self.assertEqual(adapter._pressed_keys['space'], 1)
        adapter.send_key_up('space')
        self.assertTrue(self.start(token=2).down_confirmed)
        self.now = 100.2
        self.task.executor.paused = True
        adapter.send_key_up('space')  # 等价于 executor 暂停时先自行清理。
        self.now = 100.3
        self.tick()
        snapshot = self.f.vertical_hold_snapshot(2)
        self.assertTrue(snapshot.down_confirmed)
        self.assertEqual(snapshot.release_acknowledged_at, 100.3)
        self.assertIsNone(snapshot.released_at)
        self.assertFalse(snapshot.release_confirmed)
        self.assertFalse(snapshot.vertical_owned)
        self.assertEqual(self.events.count(('up', 'space', 100.3)), 0)

    def test_unknown_down_and_no_paired_up_cannot_report_cleanup_success(self):
        self.task.executor.interaction = adapter = PairedAdapter(self)
        self.assertTrue(self.w())

        def break_before_bookkeeping(key, *, activate):
            self.down(key, activate=activate)
            raise RuntimeError('发送可能成功，但未留下配对')

        adapter.send_key_down = break_before_bookkeeping
        with self.assertLogs('src.interaction.flight', 'ERROR'):
            receipt = self.start()
        self.assertEqual(receipt.reason, 'dispatch_unconfirmed')
        self.assertTrue(receipt.vertical_owned)
        self.assertIsNotNone(receipt.release_acknowledged_at)
        self.assertFalse(receipt.release_confirmed)
        self.assertNotIn('w', self.f._held_keys)
        with (self.assertLogs('src.interaction.flight', 'ERROR'),
              patch.object(flight.time, 'sleep')):
            self.assertFalse(self.f.close())
        self.assertFalse(any(event[:2] == ('up', 'space') for event in self.events))
        # 模拟适配器稍后恢复配对，允许收掉所持键，但不能补写历史 down/up 证据。
        adapter._pressed_keys['space'] = 1
        self.assertTrue(self.f.release_all())
        self.assertFalse(self.f.vertical_hold_snapshot(1).release_confirmed)

    def test_actual_up_ack_time_and_dispatch_adapter_are_preserved(self):
        self.task.executor.interaction = old = PairedAdapter(self)
        self.assertTrue(self.w())
        self.assertTrue(self.start().down_confirmed)
        new = PairedAdapter(self)
        self.task.executor.interaction = new
        original = old.send_key_up

        def slow_up(key):
            result = original(key)
            self.now += .2
            return result

        old.send_key_up = slow_up
        self.now = 100.5
        self.tick()
        snapshot = self.f.vertical_hold_snapshot()
        self.assertTrue(snapshot.release_confirmed)
        self.assertEqual(snapshot.release_attempted_at, 100.5)
        self.assertEqual(snapshot.released_at, 100.7)
        self.assertAlmostEqual(snapshot.late_seconds, .2)
        self.assertEqual(old._pressed_keys['space'], 0)
        self.assertNotIn('space', new._pressed_keys)
        self.assertEqual(self.f.direction_held, 'W')
        old.send_key_up = original
        self.task.executor.interaction = old  # 旧 W 按原有适配器语义收尾。

    def test_forward_authorization_refresh_retains_aux_until_w_ends(self):
        self.assertTrue(self.f.authorize_forward_until(100.7, 1, lambda: True))
        initial = self.start('descend', 1.)
        self.now = 100.4
        self.assertTrue(self.f.authorize_forward_until(100.9, 2, lambda: True))
        kept = self.f.vertical_hold_snapshot(1)
        self.assertEqual(kept.deadline, initial.deadline)
        self.assertEqual(kept.direction_epoch, initial.direction_epoch)
        self.assertTrue(kept.vertical_owned)
        self.now = 100.91
        self.tick()
        ended = self.f.vertical_hold_snapshot(1)
        self.assertEqual(ended.reason, 'forward_stopped')
        self.assertTrue(ended.release_confirmed)
        self.assertEqual([item[:2] for item in self.events[-2:]], [('up', 'ctrl'), ('up', 'w')])


if __name__ == '__main__':
    unittest.main()
