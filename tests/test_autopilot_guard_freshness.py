"""守卫新鲜证据的一致快照：确定性假时钟重现 tick 中途正判竞态。"""

import json
import unittest
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import Mock

from src.autopilot.pipeline import GuardState
from src.map.wasd_navigation import NavigationError
from tests.test_autopilot_runtime import FakeClock, make_runner, wp, U


class GuardSnapshotTests(unittest.TestCase):
    def test_snapshot_keeps_source_completion_sampling_and_strict_evidence_separate(self):
        clock = FakeClock()
        guard = GuardState(clock=clock)
        source = clock.t
        clock.t += 0.2
        guard.update(source, "world", "airborne")
        completed = clock.t
        clock.t += 0.1
        verdict = guard.verdict()
        self.assertEqual(verdict.stamp, source)
        self.assertEqual(verdict.positive_stamp, source)
        self.assertEqual(verdict.completed_at, completed)
        self.assertEqual(verdict.positive_completed_at, completed)
        self.assertEqual(verdict.sampled_at, clock.t)
        self.assertEqual(verdict.last_fresh_at, clock.t)
        self.assertEqual(verdict.last_fresh_stamp, source)
        self.assertAlmostEqual(verdict.age, 0.3)
        self.assertTrue(verdict.fresh)
        with self.assertRaises(FrozenInstanceError):
            verdict.stamp = clock.t
        clock.t = source + 0.61
        stale = guard.verdict()
        self.assertFalse(stale.fresh)
        self.assertFalse(guard.fresh_positive())
        self.assertEqual(stale.last_fresh_at, verdict.last_fresh_at)
        self.assertEqual(stale.stamp, source)

    def test_old_positive_completion_cannot_rejuvenate_source_or_extend_deadline(self):
        clock = FakeClock()
        guard = GuardState(clock=clock)
        guard.update(clock.t, "world", "airborne")
        initial = guard.verdict()
        clock.t += 2.1
        guard.update(clock.t - 0.7, "world", "airborne")
        snapshot = guard.verdict()
        self.assertEqual(snapshot.completed_at, clock.t)
        self.assertEqual(snapshot.positive_stamp, clock.t - 0.7)
        self.assertEqual(snapshot.last_fresh_at, initial.last_fresh_at)
        self.assertEqual(snapshot.last_fresh_stamp, initial.stamp)
        self.assertFalse(snapshot.fresh)
        self.assertFalse(guard.fresh_positive())

    def test_future_or_duplicate_source_does_not_renew_fresh_evidence(self):
        clock = FakeClock()
        guard = GuardState(clock=clock)
        guard.update(clock.t + 1.0, "world", "airborne")
        self.assertFalse(guard.fresh_positive())
        self.assertIsNone(guard.verdict().last_fresh_at)
        guard.reset()
        guard.update(clock.t, "world", "airborne")
        initial = guard.verdict()
        clock.t += 1.0
        guard.update(initial.stamp, "world", "airborne")
        snapshot = guard.verdict()
        self.assertEqual(snapshot.completed_at, initial.completed_at)
        self.assertEqual(snapshot.last_fresh_at, initial.last_fresh_at)
        self.assertFalse(snapshot.fresh)

    def test_reset_clears_positive_history_and_negative_blocks_strict(self):
        clock = FakeClock()
        guard = GuardState(clock=clock)
        guard.update(clock.t, "world", "airborne")
        initial = guard.verdict()
        clock.t += 0.1
        guard.update(clock.t, "loading", "unavailable")
        snapshot = guard.verdict()
        self.assertFalse(snapshot.fresh)
        self.assertEqual(snapshot.negatives, 1)
        self.assertEqual(snapshot.positive_stamp, initial.stamp)
        self.assertEqual(snapshot.last_fresh_at, initial.last_fresh_at)
        guard.reset()
        snapshot = guard.verdict()
        self.assertIsNone(snapshot.stamp)
        self.assertIsNone(snapshot.completed_at)
        self.assertIsNone(snapshot.positive_stamp)
        self.assertIsNone(snapshot.last_fresh_at)
        self.assertEqual(snapshot.screen, "unknown")
        self.assertFalse(snapshot.fresh)

    def test_unchanged_strict_max_age_rejects_point_six_plus(self):
        clock = FakeClock()
        guard = GuardState(clock=clock)
        self.assertEqual(guard.max_age, 0.6)
        stamp = clock.t
        guard.update(stamp, "world", "airborne")
        clock.t = stamp + 0.59
        self.assertTrue(guard.fresh_positive())
        clock.t = stamp + 0.6001
        self.assertFalse(guard.fresh_positive())


class RunnerGuardRaceTests(unittest.TestCase):
    def runner(self):
        runner, task, world, clock = make_runner([wp("tp", 0, 0), wp("end", 50, 0)])
        runner.cursor = 1
        runner._start((0.0, 0.0), U, (0.0, 0.0))
        runner._resume()
        self.addCleanup(runner._shutdown)
        return runner, task, world, clock

    def test_positive_between_ticks_prevents_old_deadline_but_never_allows_stale_actions(self):
        for strict_read in (False, True):
            with self.subTest(strict_read=strict_read):
                runner, task, _, clock = self.runner()
                start = clock.t
                runner.guard.update(start, "world", "airborne")
                runner._guard_check(start)
                old_deadline = start + runner.GUARD_STALE_ABORT
                # tick 后段的慢线程给出新正判；旧代码只更新缓存，不更新 runner 超时时钟。
                clock.t = start + 1.0
                runner.guard.update(start + 0.9, "world", "airborne")
                if strict_read:
                    clock.t = start + 1.1
                    self.assertTrue(runner.act.strict())
                last_fresh = clock.t
                clock.t = old_deadline + 0.05
                runner._guard_check(clock.t)  # 旧代码此处误报“2秒未更新”。
                self.assertEqual(runner._guard_ok_at, last_fresh)
                self.assertFalse(runner.guard.fresh_positive())
                self.assertFalse(runner.act.hold(clock.t))
                self.assertEqual(task._flight.count("start"), 0)
                diagnostic = runner.auto_report["guard"]
                self.assertAlmostEqual(diagnostic["stale_seconds"], clock.t - last_fresh)
                self.assertEqual(diagnostic["last_fresh_stamp"], start + 0.9)
                self.assertEqual(diagnostic["positive_completed_at"], start + 1.0)
                json.dumps(diagnostic, allow_nan=False)
                # 新证据也真正过期后，原2秒门照样拒绝。
                clock.t = last_fresh + 2.0001
                with self.assertRaisesRegex(NavigationError, "守卫结论.*未更新"):
                    runner._guard_check(clock.t)

    def test_slow_completion_of_old_frame_does_not_postpone_true_timeout(self):
        runner, _, _, clock = self.runner()
        start = clock.t
        runner.guard.update(start, "world", "airborne")
        runner._guard_check(start)
        clock.t = start + 2.01
        runner.guard.update(start + 1.0, "world", "airborne")
        with self.assertRaisesRegex(NavigationError, "守卫结论.*未更新"):
            runner._guard_check(clock.t)
        diagnostic = runner.auto_report["guard"]
        self.assertEqual(diagnostic["completed_at"], clock.t)
        self.assertEqual(diagnostic["last_fresh_at"], start)
        self.assertFalse(diagnostic["fresh"])

    def test_first_loading_negative_releases_and_second_aborts(self):
        runner, task, _, clock = self.runner()
        start = clock.t
        runner.guard.update(start, "world", "airborne")
        runner._guard_check(start)
        self.assertTrue(runner.act.hold(start))
        runner.est.on_hold(True, start)
        clock.t += 0.1
        runner.guard.update(clock.t, "loading", "unavailable")
        runner._guard_check(clock.t)
        self.assertFalse(runner.act.holding)
        self.assertFalse(runner.guard.fresh_positive())
        self.assertEqual(runner.auto_report["events"][-1]["reason"], "guard_negative")
        self.assertEqual(task._flight.count("pulse", "S"), 0)
        clock.t += 0.1
        runner.guard.update(clock.t, "loading", "unavailable")
        with self.assertRaisesRegex(NavigationError, "守卫拒绝"):
            runner._guard_check(clock.t)

    def test_guard_snapshot_is_recorded_without_changing_fix_fields(self):
        runner, _, _, clock = self.runner()
        runner.guard.update(clock.t, "world", "airborne")
        runner._guard_check(clock.t)
        recorder = SimpleNamespace(tick=Mock(), event=Mock(), image=Mock(), close=Mock(), summary=lambda: {})
        runner.recorder = recorder
        st = runner.est.state(clock.t)
        command = SimpleNamespace(hold=False, yaw_pixels=0, brake=False, request=None)
        runner._record(clock.t, st, command, None, None)
        row = recorder.tick.call_args.args[0]
        self.assertEqual(row["guard"], runner.auto_report["guard"])
        self.assertEqual(row["guard"]["sampled_at"], clock.t)
        self.assertIsNone(row["fix"])
        json.dumps(row, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
