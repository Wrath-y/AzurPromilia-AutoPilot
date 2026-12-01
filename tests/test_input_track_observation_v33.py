"""v33 实测证据时限及松键后的只观测窗口；设备和观察均为内存替身。"""
from dataclasses import replace
import time
import unittest

from src.map.input_timeline import ReplayDenied, compile_timeline
from src.tasks import input_track_replay as rt
from src.tasks.input_track_monitor import PhaseMonitor, PoseMonitor, control_expiry, validate_measurement
from src.tasks.input_track_policy import RECORDED_V33, RECORDED_V32
from tests.test_input_timeline_replay import IO, action, track
from tests.test_input_track_monitor_v28 import fix, plan


class ObservationWindowTests(unittest.TestCase):
    def test_pose_reject_span_changes_without_changing_distance_or_recovery(self):
        old = PoseMonitor(plan(), 1., RECORDED_V32, {})
        new = PoseMonitor(plan(), 1., RECORDED_V33, {})
        for t in (1., 1.13):
            for monitor in (old, new):
                monitor.update(fix(t, x=9.), t, t+.01)
        with self.assertRaisesRegex(ReplayDenied, '连续多帧'):
            old.update(fix(1.26, x=9.), 1.26, 1.27)
        self.assertFalse(new.update(fix(1.26, x=9.), 1.26, 1.27).strict_eligible)
        self.assertAlmostEqual(new.pending, 1.95)
        self.assertFalse(new.update(fix(1.30), 1.30, 1.31).strict_eligible)
        self.assertTrue(new.update(fix(1.39), 1.39, 1.40).strict_eligible)

        new = PoseMonitor(plan(), 1., RECORDED_V33, {})
        for t in (1., 1.13, 1.26, 1.34):
            new.update(fix(t, x=9.), t, t+.01)
        with self.assertRaisesRegex(ReplayDenied, '连续多帧'):
            new.update(fix(1.36, x=9.), 1.36, 1.37)
        with self.assertRaisesRegex(ReplayDenied, '明显远离'):
            PoseMonitor(plan(), 1., RECORDED_V33, {}).update(fix(1., x=20.1), 1., 1.01)
        new = PoseMonitor(plan(), 1., RECORDED_V33, {})
        new.update(fix(1., x=9.), 1., 1.01)
        with self.assertRaisesRegex(ReplayDenied, '确认期限'):
            new.update(fix(1.96), 1.96, 1.97)

    def test_phase_confirm_timeout_changes_but_continuous_counterevidence_does_not(self):
        monitor = PhaseMonitor(RECORDED_V33, {})
        for stamp in (1., 1.13):
            monitor.update(fix(stamp, phase='ground'), 'air', stamp+.01)
        self.assertAlmostEqual(monitor.pending, 1.95)
        with self.assertRaisesRegex(ReplayDenied, '连续多帧确认空地'):
            monitor.update(fix(1.26, phase='ground'), 'air', 1.27)
        monitor = PhaseMonitor(RECORDED_V33, {})
        for stamp in (1., 1.15, 1.81, 1.93):
            self.assertFalse(monitor.update(fix(stamp, phase='unknown'), 'air', stamp+.01).strict_eligible)
        with self.assertRaisesRegex(ReplayDenied, '确认期限'):
            monitor.update(fix(1.96), 'air', 1.97)

    def test_position_and_world_ages_are_independent_and_do_not_extend_display(self):
        observed = replace(fix(10.), world_stamp=9.90)
        self.assertAlmostEqual(observed.expires, 10.35)
        self.assertAlmostEqual(control_expiry(observed, RECORDED_V33), 10.85)
        validate_measurement(observed, RECORDED_V33, 10.84)
        with self.assertRaisesRegex(ReplayDenied, '世界画面'):
            validate_measurement(observed, RECORDED_V33, 10.86)
        validate_measurement(fix(10.), RECORDED_V33, 10.94)
        with self.assertRaisesRegex(ReplayDenied, '原生位置'):
            validate_measurement(fix(10.), RECORDED_V33, 10.96)


class TerminalObservationTests(unittest.TestCase):
    def run_loop(self, *, policy=RECORDED_V33, phase='air', failure=None, deadline=None):
        raw = track(action('W', .10, .25, phase), phase=phase,
                    times=(0., .2, .4), xs=(0., 0., 0.))
        raw['ground_reference_speed'] = 907
        replay = compile_timeline(raw, [], air_speed=907, ground_speed=907)
        if failure == 'required':
            replay = replace(replay, shape=((2, 'required', (0., 0.)),), required_points=frozenset({'required'}))
        io, report, published = IO(), {}, []
        io_times = []
        origin = time.perf_counter()
        clock = time.perf_counter
        seq = 0
        allowed = True
        context = True

        class Device:
            def down(self, key, permit):
                result = io.down(key, permit)
                if result:
                    io_times.append(clock())
                return result

            def up(self, key):
                result = io.up(key)
                io_times.append(clock())
                return result

        class Observer:
            def valid_context(self):
                return context

            def observe(self):
                nonlocal allowed, context, seq
                time.sleep(.009)
                now = clock()
                start = report['replay_start']
                boundary = start+replay.duration+policy.endpoint_seconds
                seq += 1
                if now > boundary+.025:
                    if failure == 'focus':
                        allowed = False
                    if failure == 'pause':
                        context = False
                # 刹车在原窗口先正常完成，然后靠近 10m 圈的有效三帧跨越旧截止。
                if failure == 'never_admit':
                    outside = start+.19 < now < boundary+.015
                elif failure == 'outside':
                    outside = now > start+.38
                elif failure == 'required':
                    outside = start+.38 < now < start+replay.duration+.87
                else:
                    outside = start+.38 < now < boundary-.05
                x = 21. if failure == 'hard' and now > boundary+.025 else 11. if outside else 0.
                return fix(now, x=x, phase=phase, seq=seq)

            def publish(self, observed, _elapsed):
                published.append(observed.stamp)

        owner = rt.Owner(Device(), lambda: allowed, origin+(4. if deadline is None else deadline), policy=policy)
        first = fix(origin, phase=phase, seq=0)
        run = lambda: rt.play(replay, owner, Observer(), first, units=1., report=report)
        if failure is None:
            self.assertEqual(run()['status'], 'complete')
        else:
            with self.assertRaises(ReplayDenied):
                run()
            self.assertIn('first_control_error', report)
        self.assertFalse(io.held)
        dispatch_deadline = report['replay_start']+replay.duration+policy.endpoint_seconds
        self.assertTrue(io_times)
        self.assertLess(max(io_times), dispatch_deadline)
        return report, io.events, published, dispatch_deadline, owner.deadline

    def test_post_release_grace_only_observes_with_or_without_terminal_brake(self):
        for phase in ('air', 'ground'):
            with self.subTest(phase=phase):
                report, events, published, dispatch_until, _ = self.run_loop(phase=phase)
                self.assertEqual(events, [('down', 'W'), ('up', 'W')]+(
                    [('down', 'S'), ('up', 'S')] if phase == 'air' else []))
                terminal = report['terminal_observation']
                self.assertEqual(terminal['dispatch_deadline'], dispatch_until)
                self.assertAlmostEqual(terminal['observation_deadline'], dispatch_until+.35)
                self.assertGreater(max(published), dispatch_until)
                self.assertGreaterEqual(report['endpoint_check']['frames'], 3)

    def test_old_policy_cannot_pass_only_with_additional_observation(self):
        report, events, published, dispatch_until, _ = self.run_loop(policy=RECORDED_V32, failure='old')
        self.assertNotIn('terminal_observation', report)
        self.assertEqual(events, [('down', 'W'), ('up', 'W'), ('down', 'S'), ('up', 'S')])
        self.assertLess(max(published), dispatch_until)

    def test_missing_brake_admission_cannot_use_grace_or_send_s(self):
        report, events, _, _, _ = self.run_loop(failure='never_admit')
        self.assertNotIn('terminal_observation', report)
        self.assertEqual(events, [('down', 'W'), ('up', 'W')])

    def test_required_point_cannot_use_extended_source_age(self):
        report, events, published, _, _ = self.run_loop(failure='required')
        self.assertEqual(events, [('down', 'W'), ('up', 'W'), ('down', 'S'), ('up', 'S')])
        self.assertLess(max(published)-report['replay_start'], .4+.82)

    def test_in_grace_focus_pause_hard_distance_and_deadline_still_stop(self):
        for failure, deadline, reason in (
            ('focus', None, '失焦'), ('pause', None, '上下文'), ('hard', None, '明显远离'),
            ('outside', 1.71, '截止'),
        ):
            with self.subTest(failure=failure):
                report, events, published, dispatch_until, absolute = self.run_loop(failure=failure, deadline=deadline)
                self.assertEqual(events, [('down', 'W'), ('up', 'W'), ('down', 'S'), ('up', 'S')])
                self.assertGreater(max(published), dispatch_until)
                self.assertAlmostEqual(report['terminal_observation']['observation_deadline'],
                                       min(absolute, dispatch_until+.35))
                self.assertIn(reason, report['first_control_error'])
