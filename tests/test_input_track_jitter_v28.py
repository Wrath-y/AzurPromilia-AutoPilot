"""纯 Mock 时钟、设备和前台身份；不读取历史数据或构造真实输入通道。"""
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS

from src.map.input_timeline import Edge, ReplayDenied
from src.tasks import input_track_replay as rt
from src.tasks.input_track_policy import RECORDED_V32, STRICT


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def wait(self, seconds):
        self.now += seconds


class Rig:
    def __init__(self, policy=RECORDED_V32):
        self.clock, self.events, self.held = Clock(), [], set()
        self.hwnd, self.pid, self.live = 71, 23, True
        self.identity_calls = 0
        self.on_identity = lambda: None
        self.on_emit = lambda kind, value: True
        self.on_down = lambda: None
        self.class_name = 'game'
        gui = NS(GetForegroundWindow=lambda: self.hwnd, IsIconic=lambda hwnd: False,
                 IsWindowVisible=lambda hwnd: True, GetClientRect=lambda hwnd: (0, 0, 1920, 1080),
                 GetClassName=lambda hwnd: self.class_name)

        def identity(hwnd):
            self.identity_calls += 1
            self.on_identity()
            return 1, self.pid

        def emit(kind, value):
            self.events.append((kind, value, self.clock()))
            ok = self.on_emit(kind, value)
            if ok and kind == 'down':
                self.held.add(value.lower())
            elif ok and kind == 'up':
                self.held.remove(value.lower())
            return ok

        self.io = NS(hwnd_window=NS(hwnd=71), _input_lock=threading.RLock(), _pressed_keys=self.held,
                     _key_identity=lambda key: key,
                     send_key_down=lambda key, **kw: emit('down', key),
                     send_key_up=lambda key: emit('up', key))
        self.task = NS(enabled=True, executor=NS(interaction=self.io, paused=False, exit_event=threading.Event()),
                       _patrol_interrupted=False, _flight=NS(interruption_reason=None))
        self.fg = object.__new__(rt.ForegroundIO)
        self.fg.window, self.fg.io, self.fg.task = (71, 23), self.io, self.task
        self.fg.source = NS(classes='game', gui=gui, process=NS(GetWindowThreadProcessId=identity),
                            key_state=lambda vk: 0)
        self.fg.vks = {key: 0 for key in (*'WASD', 'Ctrl', 'Space', 'Shift')}
        self.fg.process_live = lambda: self.live
        self.fg.send_delta = lambda hwnd, dx, dy, **kw: emit('turn', (dx, dy))
        down = self.fg.down

        def admit_down(key, permission):
            self.on_down()
            return down(key, permission)

        self.fg.down = admit_down
        self.owner = rt.Owner(self.fg, self.fg.allowed, 120., clock=self.clock, policy=policy)
        self.owner.valid_until = 90.
        self.diag = rt.dispatch_diagnostics()

    def run(self, edges, *, phases=(), phase=lambda edge: True, wait=None):
        plan = NS(edges=tuple(edges), times=tuple(t for t, p in phases),
                  samples=tuple(dict(phase=p) for t, p in phases))
        rt.dispatch_edges(plan, self.owner, 0., phase, wait or self.clock.wait, self.diag, self.clock)

    def values(self, kind=None):
        return [(k, v) for k, v, t in self.events if kind is None or k == kind]


class JitterTests(unittest.TestCase):
    def test_tiny_62ms_packet_warns_and_preserves_original_order_values_and_future_clock(self):
        rig = Rig()
        rig.clock.now = .0620664
        edges = [Edge(0., 'turn', (1, 0)), Edge(.001, 'turn', (-2, 1)),
                 Edge(.001, 'turn', (2, -1)), Edge(.2, 'turn', (1, 0))]
        rig.run(edges)
        self.assertEqual(rig.values(), [(e.kind, e.value) for e in edges])
        self.assertEqual(rig.diag['processed'], 4)
        self.assertIsNone(rig.diag['first_failure'])
        self.assertEqual(rig.diag['late_warnings'], 3)
        self.assertAlmostEqual(rig.diag['max_late_ms'], 62.0664)
        self.assertEqual((rig.diag['jitter_drains'], rig.diag['max_drain_packets'],
                          rig.diag['max_drain_motion']), (1, 3, 7))
        self.assertEqual([r['same_time_seq'] for r in rig.diag['recent']], [1, 1, 2, 1])
        self.assertEqual([r['dispatch_mode'] for r in rig.diag['recent']],
                         ['bounded_jitter']*3+['normal'])
        self.assertAlmostEqual(rig.events[-1][2], .2)
        self.assertEqual(rig.identity_calls, 4)

    def test_strict_default_keeps_45ms_contract_and_dataclass_replace_uses_flag(self):
        for policy, accepted in ((STRICT, False), (replace(RECORDED_V32), True)):
            rig = Rig(policy)
            rig.clock.now = .062
            if accepted:
                rig.run([Edge(0., 'turn', (1, 0))])
                self.assertEqual(rig.values(), [('turn', (1, 0))])
            else:
                with self.assertRaisesRegex(ReplayDenied, '不追发'):
                    rig.run([Edge(0., 'turn', (1, 0))])
                self.assertEqual(rig.events, [])
        self.assertIs(rt.Owner(NS(), lambda: True, 1.).policy, STRICT)

    def test_mouse_preflight_rejects_packet_count_or_absolute_motion_before_any_send(self):
        for values in ([(1, 0)]*25, [(25, 0), (-25, 0)], [(49, 0)]):
            rig = Rig()
            rig.clock.now = .062
            with self.subTest(values=values), self.assertRaisesRegex(ReplayDenied, '总量超限'):
                rig.run([Edge(0., 'turn', value) for value in values])
            self.assertEqual(rig.events, [])
            self.assertEqual(rig.diag['first_failure']['state'], 'not_sent')

    def test_v30_measured_burst_drains_in_source_order_without_moving_key_up(self):
        # seq164–170：同一录制空中持键区段，保留同刻包顺序。
        suffix = ((0., -16, 2), (.016, -16, 3), (.016, -16, 2),
                  (.031, -13, 3), (.031, -13, 2), (.047, -11, 1), (.047, -8, 2))
        start, release = 4.471863, 5.661209
        edges = [Edge(start+dt, 'turn', (dx, dy)) for dt, dx, dy in suffix]
        rig = Rig()
        rig.owner.apply(Edge(0., 'down', 'Space', until=release), 0.)
        rig.clock.now = 4.488300
        rig.on_identity = lambda: setattr(rig.clock, 'now', max(rig.clock(), 4.530725))
        rig.run([*edges, Edge(release, 'up', 'Space')], phases=((0., 'air'),))
        self.assertEqual(rig.values('turn'), [(e.kind, e.value) for e in edges])
        self.assertEqual(rig.diag['coherent_drains'], 1)
        self.assertEqual(rig.diag['peak_backlog_motion'], 108)
        self.assertEqual(rig.diag['max_drain_packets'], 7)
        self.assertAlmostEqual(rig.events[-1][2], release)

    def test_large_candidate_keeps_packet_motion_duration_and_epoch_limits(self):
        cases = [([(20, 0)]*9, 0., ()), ([(50, 0)]*3, 0., ()), ([(49, 0), (1, 0)], 0., ()),
                 ([(20, 0), (-20, 0), (20, 0)], 0., ()),
                 ([(20, 12)]*2, 0., ()), ([(28, 0)]*2, .06, ()),
                 ([(20, 0)]*3, 0., ((0., 'air'), (.04, 'ground')))]
        for values, step, phases in cases:
            with self.subTest(values=values, step=step, phases=phases):
                rig = Rig()
                rig.clock.now = .063
                with self.assertRaises(ReplayDenied):
                    rig.run([Edge(i*step, 'turn', value) for i, value in enumerate(values)], phases=phases)
                self.assertEqual(rig.events, [])

    def test_removed_terminal_key_boundary_still_blocks_previous_turn(self):
        rig = Rig()
        rig.clock.now = .063
        plan = NS(edges=(Edge(0., 'turn', (1, 0)),))
        with self.assertRaisesRegex(ReplayDenied, '边界'):
            rt.dispatch_edges(plan, rig.owner, 0., lambda _: True, rig.clock.wait,
                              rig.diag, rig.clock, source_key_times=(.05, .07))
        self.assertEqual(rig.events, [])

    def test_mouse_budget_edges_24_packets_and_48_absolute_pixels_are_accepted(self):
        rig = Rig()
        rig.clock.now = .062
        rig.run([Edge(0., 'turn', (1, -1)) for _ in range(24)])
        self.assertEqual(len(rig.events), 24)
        self.assertEqual(rig.diag['max_drain_motion'], 48)

    def test_drain_budget_does_not_renew_for_each_packet_or_compensating_motion(self):
        rig = Rig()
        rig.clock.now = .062
        rig.on_emit = lambda kind, value: (rig.clock.wait(.01) or True)
        with self.assertRaisesRegex(ReplayDenied, '回执过晚'):
            rig.run([Edge(0., 'turn', (1, 0)) for _ in range(4)])
        self.assertEqual(len(rig.events), 3)
        self.assertEqual(rig.diag['first_failure']['state'], 'sent')
        self.assertEqual(rig.diag['processed'], 2)
        self.assertGreater(rig.diag['max_drain_ms'], 25.)
        self.assertTrue(all(r['device_ms'] >= 9.99 for r in rig.diag['recent']))

    def test_newly_due_packets_are_included_in_the_original_drain_budget(self):
        rig = Rig(replace(RECORDED_V32, max_late_mouse_motion=2, dense_turn_motion=2))
        rig.clock.now = .062
        rig.on_emit = lambda kind, value: (rig.clock.wait(.002) or True)
        with self.assertRaisesRegex(ReplayDenied, '总量超限'):
            rig.run([Edge(0., 'turn', (1, 0)), Edge(.063, 'turn', (1, 0)),
                     Edge(.064, 'turn', (1, 0))])
        self.assertEqual(rig.values(), [('turn', (1, 0))])
        self.assertEqual(rig.diag['first_failure']['seq'], 2)

    def test_150ms_hard_wall_and_long_stall_never_emit_late_mouse(self):
        for at in (.150001, .8):
            rig = Rig()
            rig.clock.now = at
            with self.subTest(at=at), self.assertRaisesRegex(ReplayDenied, '不追发'):
                rig.run([Edge(0., 'turn', (1, 0))])
            self.assertEqual(rig.events, [])

    def test_old_mouse_does_not_cross_ctrl_release_even_if_watchdog_released_it(self):
        for released in (False, True):
            rig = Rig()
            rig.owner.apply(Edge(0., 'down', 'Ctrl', until=.15), 0.)
            rig.clock.now = .15
            if released:
                rig.owner.check()
            rig.clock.now = .162
            with self.subTest(released=released), self.assertRaisesRegex(ReplayDenied, '边界'):
                rig.run([Edge(.1, 'turn', (1, 0)), Edge(.15, 'up', 'Ctrl')])
            self.assertEqual(rig.values('turn'), [])
            rig.owner.close()
            self.assertEqual(rig.values('up'), [('up', 'ctrl')])

    def test_key_and_phase_epochs_reject_before_any_accumulated_mouse(self):
        for edge, phases in ((Edge(.04, 'down', 'W', until=1.), ()),
                             (None, ((0., 'air'), (.04, 'ground'))),
                             (None, ((0., 'air'), (.03, 'ground'), (.04, 'air')))):
            rig = Rig()
            rig.clock.now = .062
            edges = [Edge(0., 'turn', (1, 0))]+([edge] if edge else [])
            with self.subTest(edge=edge, phases=phases), self.assertRaisesRegex(ReplayDenied, '边界'):
                rig.run(edges, phases=phases)
            self.assertEqual(rig.events, [])

    def test_identity_delay_rechecks_epoch_and_drain_inside_final_commit(self):
        for fault in ('epoch', 'drain', 'hard'):
            rig = Rig()
            rig.clock.now = .062
            rig.on_identity = lambda: rig.clock.wait(.02 if fault == 'epoch' else .03 if fault == 'drain' else .1)
            edges = [Edge(0., 'turn', (1, 0))]
            if fault == 'epoch':
                edges.append(Edge(.075, 'down', 'W', until=1.))
            with self.subTest(fault=fault), self.assertRaises(ReplayDenied):
                rig.run(edges)
            self.assertEqual(rig.events, [])
            self.assertEqual(rig.diag['first_failure']['state'], 'not_sent')

    def test_every_packet_still_checks_foreground_cancel_identity_phase_and_lease(self):
        for fault in ('focus', 'pid', 'process', 'cancel', 'pause', 'class', 'io', 'phase', 'lease', 'hold'):
            rig = Rig()
            rig.clock.now = .062

            def change():
                if rig.identity_calls != 2:
                    return
                if fault == 'focus': rig.hwnd = 72
                elif fault == 'pid': rig.pid = 24
                elif fault == 'process': rig.live = False
                elif fault == 'cancel': rig.task.executor.exit_event.set()
                elif fault == 'pause': rig.task.executor.paused = True
                elif fault == 'class': rig.class_name = 'other'
                elif fault == 'io': rig.task.executor.interaction = object()
                elif fault == 'lease': rig.owner.valid_until = rig.clock()
                elif fault == 'hold': rig.owner.suspended = True

            rig.on_identity = change
            if fault == 'class':
                rig.on_emit = lambda kind, value: (setattr(rig, 'class_name', 'other') or True)
            phase = lambda edge: not (fault == 'phase' and rig.identity_calls == 2)
            with self.subTest(fault=fault), self.assertRaises(ReplayDenied):
                rig.run([Edge(0., 'turn', (1, 0)), Edge(0., 'turn', (2, 0))], phase=phase)
            self.assertEqual(rig.values(), [('turn', (1, 0))])
            self.assertEqual(rig.diag['first_failure']['state'], 'not_sent')

    def test_moderate_slow_confirmed_mouse_is_never_retried_and_future_time_is_unchanged(self):
        rig = Rig()
        once = [True]

        def emit(kind, value):
            if once:
                once.pop()
                rig.clock.wait(.062)
            return True

        rig.on_emit = emit
        rig.run([Edge(0., 'turn', (1, 0)), Edge(.2, 'turn', (2, 0))])
        self.assertEqual(rig.values(), [('turn', (1, 0)), ('turn', (2, 0))])
        self.assertAlmostEqual(rig.events[-1][2], .2)
        self.assertEqual(rig.diag['late_warnings'], 1)
        self.assertEqual(rig.diag['recent'][0]['state'], 'sent')

    def test_unconfirmed_or_hard_late_receipt_never_sends_the_next_mouse(self):
        for acknowledged in (True, False):
            rig = Rig()
            rig.on_emit = lambda kind, value: (rig.clock.wait(.16) or acknowledged)
            with self.subTest(acknowledged=acknowledged), self.assertRaises(ReplayDenied):
                rig.run([Edge(0., 'turn', (1, 0)), Edge(.01, 'turn', (2, 0))])
            self.assertEqual(rig.values(), [('turn', (1, 0))])
            self.assertEqual(rig.diag['first_failure']['state'], 'sent' if acknowledged else 'unconfirmed')

    def test_down_lateness_preserves_original_up_and_bounds_vertical_vs_horizontal_compression(self):
        for key, duration, late in (('Space', 1., .062), ('Ctrl', .5, .049),
                                    ('D', .062, .03), ('Shift', .062, .03)):
            rig = Rig()
            rig.clock.now = late
            rig.run([Edge(0., 'down', key, until=duration), Edge(duration, 'up', key)])
            self.assertEqual(rig.values(), [('down', key.lower()), ('up', key.lower())])
            self.assertAlmostEqual(rig.events[0][2], late)
            self.assertAlmostEqual(rig.events[-1][2], duration)
            self.assertFalse(rig.held)

    def test_down_rejects_excessive_compression_and_whole_missed_short_pulse(self):
        for key, duration, late in (('Space', .5, .051), ('Ctrl', .5, .051),
                                    ('D', .062, .032), ('W', 1., .081), ('D', .062, .063)):
            rig = Rig()
            rig.clock.now = late
            with self.subTest(key=key, duration=duration, late=late), self.assertRaises(ReplayDenied):
                rig.run([Edge(0., 'down', key, until=duration), Edge(duration, 'up', key)])
            self.assertEqual(rig.events, [])

    def test_key_admission_cannot_cross_future_boundary(self):
        rig = Rig()
        rig.on_down = lambda: rig.clock.wait(.062)
        with self.assertRaisesRegex(ReplayDenied, '边界'):
            rig.run([Edge(0., 'down', 'W', until=1.), Edge(.04, 'down', 'D', until=.1)])
        self.assertEqual(rig.events, [])

    def test_watchdog_confirmed_up_is_idempotent_even_when_dispatch_wakes_later_than_grace(self):
        rig = Rig()
        rig.owner.apply(Edge(0., 'down', 'Space', until=.2), 0.)
        rig.clock.now = .2
        rig.owner.check()
        rig.clock.now = .7
        rig.run([Edge(.2, 'up', 'Space'), Edge(.8, 'turn', (1, 0))])
        self.assertEqual(rig.values(), [('down', 'space'), ('up', 'space'), ('turn', (1, 0))])
        row = rig.diag['recent'][0]
        self.assertEqual(row['state'], 'sent')
        self.assertEqual(row['dispatch_mode'], 'confirmed_release')
        self.assertAlmostEqual(row['finished_at'], .2)
        self.assertAlmostEqual(row['wake_at'], .7)
        self.assertEqual(row['late_ms'], 0.)

    def test_real_release_receipt_has_independent_100ms_grace(self):
        for delay, accepted in ((.08, True), (.100001, False)):
            rig = Rig()
            rig.owner.apply(Edge(0., 'down', 'Ctrl', until=.2), 0.)
            rig.clock.now = .2
            rig.on_emit = lambda kind, value: (rig.clock.wait(delay) or True)
            if accepted:
                rig.run([Edge(.2, 'up', 'Ctrl')])
                self.assertEqual(rig.diag['processed'], 1)
            else:
                with self.assertRaisesRegex(ReplayDenied, '松开错过'):
                    rig.run([Edge(.2, 'up', 'Ctrl')])
                self.assertEqual(rig.diag['first_failure']['state'], 'sent')
            self.assertEqual(rig.values('up'), [('up', 'ctrl')])

    def test_consuming_watchdog_record_during_check_cannot_reclassify_its_confirmed_receipt(self):
        rig = Rig()
        rig.owner.apply(Edge(0., 'down', 'Ctrl', until=.2), 0.)
        rig.clock.now = .2
        release, row = rig.owner._release, {}

        def consume(key, end=None, **kwargs):
            result = release(key, end, **kwargs)
            rig.owner.release_receipt(key, row)
            rig.clock.now = .7
            return result

        rig.owner._release = consume
        rig.owner.check()
        self.assertEqual(row['state'], 'sent')
        self.assertAlmostEqual(row['receipt_at'], .2)
        self.assertIsNone(rig.owner.error)

    def test_failed_release_receipt_is_preserved_after_owned_cleanup_retry(self):
        rig = Rig()
        rig.owner.apply(Edge(0., 'down', 'Ctrl', until=.2), 0.)
        rig.clock.now = .2
        attempts = []

        def emit(kind, value):
            attempts.append(kind)
            return len(attempts) > 1

        rig.on_emit = emit
        with self.assertRaisesRegex(ReplayDenied, '松键未确认'):
            rig.run([Edge(.2, 'up', 'Ctrl')])
        self.assertEqual(rig.diag['first_failure']['state'], 'unconfirmed')
        self.assertEqual(rig.values('up'), [('up', 'ctrl'), ('up', 'ctrl')])
        self.assertFalse(rig.held)

    def test_late_key_down_receipt_after_abort_is_owned_and_released_once(self):
        rig = Rig()

        def cancel_during_emit(kind, value):
            if kind == 'down':
                rig.owner.abort('模拟取消')
                rig.clock.wait(.01)
            return True

        rig.on_emit = cancel_during_emit
        with self.assertRaisesRegex(ReplayDenied, '模拟取消'):
            rig.run([Edge(0., 'down', 'W', until=1.), Edge(.2, 'turn', (1, 0))])
        self.assertEqual(rig.values(), [('down', 'w'), ('up', 'w')])
        self.assertFalse(rig.held)
        self.assertFalse(rig.owner.held)
        self.assertEqual(rig.diag['first_failure']['state'], 'sent')

    def test_receipt_exactly_at_next_key_epoch_stops_without_submitting_future_key(self):
        rig = Rig()
        rig.on_emit = lambda kind, value: (rig.clock.wait(.04) or True)
        with self.assertRaisesRegex(ReplayDenied, '回执过晚'):
            rig.run([Edge(0., 'turn', (1, 0)), Edge(.04, 'down', 'W', until=1.)])
        self.assertEqual(rig.values(), [('turn', (1, 0))])
        self.assertEqual(rig.diag['first_failure']['state'], 'sent')

    def test_wrong_up_epoch_cannot_consume_another_interval_release_receipt(self):
        rig = Rig()
        rig.owner.apply(Edge(0., 'down', 'Ctrl', until=.2), 0.)
        rig.clock.now = .2
        rig.owner.check()
        with self.assertRaisesRegex(ReplayDenied, '缺少回执'):
            rig.run([Edge(.1, 'up', 'Ctrl')])
        self.assertEqual(rig.diag['first_failure']['state'], 'not_sent')
        self.assertIn('Ctrl', rig.owner.releases)
        self.assertEqual(rig.owner.releases['Ctrl']['release_end'], .2)

    def test_2667_synthetic_edges_keep_order_and_single_identity_check_per_mouse(self):
        rig = Rig()
        edges = [Edge(i*.001, 'turn', (i % 5-2, i % 3-1)) for i in range(2667)]
        rig.run(edges)
        self.assertEqual(rig.values(), [(e.kind, e.value) for e in edges])
        self.assertEqual(rig.identity_calls, 2667)
        self.assertEqual(rig.diag['processed'], 2667)
        self.assertEqual(len(rig.diag['recent']), rt.RECENT_EDGES)
        self.assertIsNone(rig.diag['first_failure'])
        self.assertEqual(rig.diag['late_warnings'], 0)


if __name__ == '__main__':
    unittest.main()
