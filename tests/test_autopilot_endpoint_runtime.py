"""终点补搜运行时回归：假时钟/假定位/可控 worker，不创建真实截图或输入通道。"""
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.autopilot.brain import STOPPED  # noqa: E402
from src.autopilot.localizer import Fix  # noqa: E402
from src.map.wasd_navigation import NavigationError  # noqa: E402
from test_autopilot_runtime import U, make_runner, wp  # noqa: E402


class PendingWorker:
    """手工选择任务完成时刻，复现线程迟到、未消费结果和暂停，不启动线程。"""

    def __init__(self):
        self.job = self.result = None
        self.completed = self.dropped = 0
        self.paused = self.stopped = False
        self.before_submit = None

    @property
    def idle(self):
        return self.job is None

    def submit(self, fn, *args):
        if self.paused or self.stopped:
            return False
        if self.before_submit is not None:
            self.before_submit()
        self.job = fn, args
        return True

    def finish(self):
        fn, args = self.job
        self.job = None
        self.result = fn(*args)
        self.completed += 1
        return self.result

    def take(self):
        result, self.result = self.result, None
        return result

    def quiesce(self, timeout=5.0):
        self.paused = True
        self.job = None
        return True

    def resume(self):
        self.paused = False

    def stop(self, timeout=5.0):
        self.stopped = True
        self.job = None
        return True


class WindowLocalizer:
    """仅按是否带先验选择合成结果；保留原帧/时间戳及原置信度。"""

    def __init__(self, position, *, local_ok=False, global_ok=True):
        self.position = position
        self.local_ok, self.global_ok = local_ok, global_ok
        self.calls = []
        self.on_local = self.on_global = None

    def locate(self, frame, captured_at, *, prior=None, search_radius=None):
        wide = prior is None and search_radius is None
        self.calls.append((frame, captured_at, prior, search_radius))
        hook = self.on_global if wide else self.on_local
        if hook is not None:
            hook()
        ok = self.global_ok if wide else self.local_ok
        return Fix(self.position if ok else None, U if ok else math.inf, captured_at,
                   inliers=7 if ok else 0, second=2, matches=17, keypoints=53,
                   accepted=ok, backend="sift", reason="" if ok else
                   "ambiguous" if wide else "votes_outside_window", elapsed=0.04)


class EndpointRuntimeTests(unittest.TestCase):
    def endpoint(self, *, enabled=True, must_reach=False, local_ok=False, global_ok=True, pending=False):
        route = [wp("tp", 0, 0), wp("end", 40, 0, must_reach=must_reach)]
        runner, task, world, clock = make_runner(route, heading_offset=0.0,
                                                config={"终点允许小地图确认": enabled})
        world.x, world.y = runner.waypoints[-1].xy
        runner.cursor = 1
        runner._start(world.position, U, (0.0, 0.0))
        runner._resume()
        runner.brain.phase = STOPPED
        runner.brain._stopped_at = clock.t
        runner.brain._endpoint_deadline = clock.t + runner.bcfg.stopped_wait_s + 1.0
        runner.brain._after_stop = "arrive"
        runner.localizer = WindowLocalizer(world.position, local_ok=local_ok, global_ok=global_ok)
        if pending:
            runner.pipeline.fix = PendingWorker()
        self.addCleanup(runner.pipeline.stop)
        return runner, task, world, clock

    def frame(self, runner, task, clock, offset, *, collect=True):
        clock.t = 100.0 + offset
        runner.est.advance(clock.t)
        frame = task.next_frame()
        runner._perceive(frame, clock.t)
        if collect:
            runner._collect()
        return frame

    def command(self, runner, clock):
        return runner.brain.tick(clock.t, runner.est.state(clock.t), list(runner.est.recent_fixes))

    def test_local_failure_global_success_needs_three_distinct_frames(self):
        runner, task, world, clock = self.endpoint()
        for index, offset in enumerate((0.1, 0.4, 0.7), 1):
            self.frame(runner, task, clock, offset)
            cmd = self.command(runner, clock)
            self.assertEqual(len(runner.est.recent_fixes), index)
            self.assertEqual(len(runner.localizer.calls), index * 2)
            local, wide = runner.localizer.calls[-2:]
            self.assertIs(local[0], wide[0])
            self.assertEqual(local[1], wide[1])
            self.assertIsNotNone(local[2])
            self.assertIsNotNone(local[3])
            self.assertEqual(wide[2:], (None, None))
            if index < 3:
                self.assertIsNone(cmd.request)
                self.assertFalse(runner.brain.passed)
        self.assertEqual(cmd.request, "done")
        self.assertEqual(runner.brain.passed[0]["kind"], "minimap_endpoint_confirmed")
        self.assertEqual(runner.brain.passed[0]["captured_at"], 100.7)
        stats = runner.auto_report["stats"]
        self.assertEqual((stats["endpoint_local_attempts"], stats["endpoint_global_attempts"]), (3, 3))
        self.assertEqual(stats["fixes_fused"], 3)
        self.assertEqual(runner._tick_fix.inliers, 7)
        self.assertEqual(runner._tick_fix.second, 2)
        self.assertEqual(task.anchors, [])
        self.assertEqual(task._flight.count("start"), 0)

    def test_same_frame_cannot_be_resubmitted_or_vote_twice(self):
        runner, task, world, clock = self.endpoint(pending=True)
        self.frame(runner, task, clock, 0.1, collect=False)
        result = runner.pipeline.fix.finish()
        runner._collect()
        prior, radius = runner._fix_prior(clock.t)
        self.assertFalse(runner._submit_fix(np.zeros((8, 8, 3), np.uint8), clock.t, prior, radius, clock.t))
        runner._on_fix(result)
        runner._on_fix(result)
        self.assertEqual(len(runner.localizer.calls), 2)
        self.assertEqual(len(runner.est.recent_fixes), 1)
        self.assertEqual(runner.auto_report["stats"]["fixes_fused"], 1)
        self.assertIsNone(self.command(runner, clock).request)

    def test_local_success_never_runs_global_and_keeps_original_fix_contract(self):
        runner, task, world, clock = self.endpoint(local_ok=True)
        for offset in (0.1, 0.4, 0.7):
            self.frame(runner, task, clock, offset)
        self.assertEqual(len(runner.localizer.calls), 3)
        self.assertTrue(all(call[2] is not None for call in runner.localizer.calls))
        self.assertEqual(runner.auto_report["stats"]["endpoint_global_attempts"], 0)
        raw = runner._fix_job(np.zeros((8, 8, 3), np.uint8), clock.t, world.position, U)
        self.assertIsInstance(raw, Fix)
        runner._on_fix(replace(raw, captured_at=clock.t + 0.1))
        self.assertIsInstance(runner._tick_fix, Fix)

    def test_three_jittered_local_fixes_leave_three_global_attempts(self):
        runner, task, world, clock = self.endpoint(local_ok=True, global_ok=False)
        deadline = runner.brain._endpoint_deadline
        jitter_m = runner.bcfg.endpoint_spread_m / 2 + .1
        for index, (offset, jitter) in enumerate(zip((0.1, 0.4, 0.7), (-jitter_m, jitter_m, -jitter_m)), 1):
            runner.localizer.position = (world.x, world.y + jitter * U)
            self.frame(runner, task, clock, offset)
            self.assertEqual(runner.auto_report["stats"]["fixes_fused"], index)
            self.assertEqual(runner._endpoint_reserved, 0)
            self.assertIsNone(self.command(runner, clock).request)
        fixes = list(runner.est.recent_fixes)
        self.assertGreater(max(math.dist(a["position"], b["position"]) for a in fixes for b in fixes),
                           runner.bcfg.endpoint_spread_m * U)
        self.assertFalse(runner.brain.passed)
        runner.localizer.local_ok = False
        for offset in (1.0, 1.3, 1.6, 1.9, 2.2):
            self.frame(runner, task, clock, offset)
            self.assertIsNone(self.command(runner, clock).request)
        wide = [call for call in runner.localizer.calls if call[2:] == (None, None)]
        self.assertEqual(len(wide), 3)
        self.assertEqual([call[1] for call in wide], [101.0, 101.3, 101.6])
        stats = runner.auto_report["stats"]
        self.assertEqual(stats["endpoint_global_reserved"], 6)
        self.assertEqual(stats["endpoint_global_refunded"], 3)
        self.assertEqual(stats["endpoint_global_attempts"], 3)
        self.assertEqual(runner._endpoint_reserved, 3)
        self.assertEqual(runner.brain._endpoint_deadline, deadline)
        clock.t = deadline
        self.assertEqual(self.command(runner, clock).request, "anchor")

    def test_local_reservation_refunds_once_when_consumed_not_on_worker_completion(self):
        runner, task, world, clock = self.endpoint(local_ok=True, pending=True)
        self.frame(runner, task, clock, 0.1, collect=False)
        result = runner.pipeline.fix.finish()
        self.assertTrue(result.retry_reserved)
        self.assertEqual(runner._endpoint_reserved, 1)
        self.assertEqual(runner.auto_report["stats"].get("endpoint_global_refunded", 0), 0)
        runner._collect()
        self.assertEqual(runner._endpoint_reserved, 0)
        self.assertEqual(runner.auto_report["stats"]["endpoint_global_refunded"], 1)
        runner._on_fix(result)
        self.assertEqual(runner._endpoint_reserved, 0)
        self.assertEqual(runner.auto_report["stats"]["endpoint_global_refunded"], 1)
        self.assertEqual(len(runner.est.recent_fixes), 1)

    def test_local_success_without_reservation_cannot_refund_spent_global_attempts(self):
        runner, task, world, clock = self.endpoint(global_ok=False)
        for offset in (0.1, 0.4, 0.7):
            self.frame(runner, task, clock, offset)
        runner.localizer.local_ok = True
        self.frame(runner, task, clock, 1.0)
        self.assertEqual(runner._endpoint_reserved, 3)
        self.assertEqual(runner.auto_report["stats"].get("endpoint_global_refunded", 0), 0)
        runner.localizer.local_ok = False
        self.frame(runner, task, clock, 1.3)
        self.assertEqual(sum(call[2:] == (None, None) for call in runner.localizer.calls), 3)

    def test_stale_local_success_never_refunds_after_invalidation_or_timeout(self):
        for kind in ("resume", "new_stop", "new_w", "anchor", "stale_frame", "timeout"):
            with self.subTest(kind=kind):
                runner, task, world, clock = self.endpoint(local_ok=True, pending=True)
                self.frame(runner, task, clock, 0.1, collect=False)
                runner.pipeline.fix.finish()
                if kind == "resume":
                    runner._resume()
                elif kind == "new_stop":
                    runner.brain._stopped_at += 0.05
                elif kind == "new_w":
                    runner.guard.update(clock.t, "world", "airborne")
                    self.assertTrue(runner.act.hold(clock.t))
                    runner.act.release()
                elif kind == "anchor":
                    runner.brain.phase = "anchor"
                elif kind == "stale_frame":
                    clock.t = 101.8
                else:
                    clock.t = runner.brain._endpoint_deadline
                runner._collect()
                self.assertEqual(runner._endpoint_reserved, 1)
                self.assertEqual(runner.auto_report["stats"].get("endpoint_global_refunded", 0), 0)
                self.assertEqual(len(runner.est.recent_fixes), 0)
                if kind in ("resume", "new_stop", "new_w"):
                    runner.localizer.local_ok = False
                    runner.localizer.global_ok = False
                    for offset in (0.4, 0.7, 1.0):
                        self.frame(runner, task, clock, offset, collect=False)
                        runner.pipeline.fix.finish()
                        runner._collect()
                    self.assertEqual(sum(call[2:] == (None, None) for call in runner.localizer.calls), 2)
                    self.assertEqual(runner._endpoint_reserved, 3)

    def test_old_deadline_local_success_cannot_refund_new_episode_budget(self):
        runner, task, world, clock = self.endpoint(local_ok=True, pending=True)
        self.frame(runner, task, clock, 0.1, collect=False)
        old_result = runner.pipeline.fix.finish()
        self.assertTrue(old_result.retry_reserved)
        clock.t = 100.2
        runner.brain._stopped_at = clock.t
        runner.brain._endpoint_deadline = clock.t + runner.bcfg.stopped_wait_s + 1.0
        runner.localizer.local_ok = False
        runner.localizer.global_ok = False
        self.frame(runner, task, clock, 0.4, collect=False)
        self.assertEqual(runner._endpoint_reserved, 1)
        self.assertEqual(runner.auto_report["stats"].get("endpoint_global_refunded", 0), 0)
        runner._on_fix(old_result)
        self.assertEqual(runner._endpoint_reserved, 1)
        runner.pipeline.fix.finish()
        runner._collect()
        for offset in (0.7, 1.0, 1.3):
            self.frame(runner, task, clock, offset, collect=False)
            runner.pipeline.fix.finish()
            runner._collect()
        self.assertEqual(sum(call[2:] == (None, None) for call in runner.localizer.calls), 3)
        self.assertEqual(runner._endpoint_reserved, 3)
        self.assertEqual(runner.auto_report["stats"].get("endpoint_global_refunded", 0), 0)

    def test_global_failures_cap_at_three_without_extending_deadline(self):
        runner, task, world, clock = self.endpoint(global_ok=False)
        stopped, deadline = runner.brain._stopped_at, runner.brain._endpoint_deadline
        for offset in (0.1, 0.4, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.8):
            self.frame(runner, task, clock, offset)
            self.assertIsNone(self.command(runner, clock).request)
        stats = runner.auto_report["stats"]
        self.assertEqual(stats["endpoint_global_reserved"], 3)
        self.assertEqual(stats["endpoint_global_attempts"], 3)
        self.assertEqual(stats["endpoint_global_reasons"], {"ambiguous": 3})
        self.assertEqual(len(runner.est.recent_fixes), 0)
        self.assertEqual(runner.brain._stopped_at, stopped)
        self.assertEqual(runner.brain._endpoint_deadline, deadline)
        clock.t = deadline
        cmd = self.command(runner, clock)
        self.assertEqual((cmd.request, cmd.reason), ("anchor", "route_end_confirmation"))
        self.assertEqual(task.frozen, [])

    def test_disabled_or_must_reach_keeps_bigmap_path(self):
        for kwargs, reason in (({"enabled": False}, "route_end_confirmation"),
                               ({"must_reach": True}, "must_reach_confirmation")):
            with self.subTest(kwargs=kwargs):
                runner, task, world, clock = self.endpoint(**kwargs)
                self.frame(runner, task, clock, 0.1)
                self.assertEqual(len(runner.localizer.calls), 1)
                self.assertIsNotNone(runner.localizer.calls[0][2])
                self.assertEqual(runner.auto_report["stats"]["endpoint_global_reserved"], 0)
                cmd = self.command(runner, clock)
                self.assertEqual((cmd.request, cmd.reason), ("anchor", reason))

    def test_cruise_or_nonfinal_never_gets_global_retry(self):
        for phase, final in (("cruise", True), (STOPPED, False), ("stopping", True)):
            with self.subTest(phase=phase, final=final):
                runner, task, world, clock = self.endpoint()
                runner.brain.phase = phase
                runner.brain.route[-1] = replace(runner.brain.target, final=final)
                self.frame(runner, task, clock, 0.1)
                self.assertEqual(len(runner.localizer.calls), 1)
                self.assertEqual(runner.auto_report["stats"]["endpoint_global_attempts"], 0)

    def test_retry_requires_both_holds_released_and_low_speed(self):
        for kind in ("actual_w", "est_w", "moving"):
            with self.subTest(kind=kind):
                runner, task, world, clock = self.endpoint()
                if kind == "actual_w":
                    task._flight._held_keys.add("W")
                elif kind == "est_w":
                    runner.est.on_hold(True, clock.t)
                else:
                    original = runner.est.state
                    runner.est.state = lambda now=None: replace(original(now), speed=2.0 * U)
                self.frame(runner, task, clock, 0.1)
                self.assertEqual(runner.auto_report["stats"]["endpoint_global_reserved"], 0)
                self.assertEqual(len(runner.localizer.calls), 1)

    def test_reservation_happens_before_submit_and_refusal_returns_it(self):
        runner, task, world, clock = self.endpoint(pending=True)
        worker = runner.pipeline.fix
        worker.before_submit = lambda: self.assertEqual(runner._endpoint_reserved, 1)
        self.frame(runner, task, clock, 0.1, collect=False)
        self.assertEqual(runner._endpoint_reserved, 1)
        self.assertEqual(len(runner.localizer.calls), 0)
        worker.quiesce()
        prior, radius = runner._fix_prior(clock.t)
        self.assertFalse(runner._submit_fix(np.zeros((8, 8, 3), np.uint8), 100.4, prior, radius, 100.4))
        self.assertEqual(runner._endpoint_reserved, 1)
        self.assertEqual(runner.auto_report["stats"]["endpoint_global_reserved"], 1)

    def test_pending_result_is_consumed_before_next_submit_overwrites_it(self):
        runner, task, world, clock = self.endpoint(pending=True)
        self.frame(runner, task, clock, 0.1, collect=False)
        runner.pipeline.fix.finish()
        self.frame(runner, task, clock, 0.4, collect=False)
        self.assertEqual(len(runner.est.recent_fixes), 1)
        runner.pipeline.fix.finish()
        runner._collect()
        self.assertEqual([f["captured_at"] for f in runner.est.recent_fixes], [100.1, 100.4])

    def test_completed_result_is_rejected_after_epoch_cursor_hold_or_resume_change(self):
        for kind in ("new_stop", "cursor", "anchor", "action", "new_w", "resume", "moving"):
            with self.subTest(kind=kind):
                runner, task, world, clock = self.endpoint(pending=True)
                self.frame(runner, task, clock, 0.1, collect=False)
                runner.pipeline.fix.finish()
                if kind == "new_stop":
                    runner.brain._stopped_at += 0.05
                elif kind == "cursor":
                    runner.brain.cursor = 0
                elif kind in ("anchor", "action"):
                    runner.brain.phase = kind
                elif kind == "new_w":
                    runner.guard.update(clock.t, "world", "airborne")
                    self.assertTrue(runner.act.hold(clock.t))
                    runner.act.release()
                elif kind == "resume":
                    runner._resume()
                else:
                    original = runner.est.state
                    runner.est.state = lambda now=None: replace(original(now), speed=2.0 * U)
                with mock.patch.object(runner.est, "observe_fix", wraps=runner.est.observe_fix) as observe:
                    runner._collect()
                    observe.assert_not_called()
                self.assertEqual(len(runner.est.recent_fixes), 0)
                self.assertEqual(len(runner._raw_fixes), 0)
                self.assertIsNone(runner._endpoint_pending)
                self.assertEqual(runner.auto_report["stats"]["endpoint_stale_tokens"], 1)

    def test_completed_global_after_deadline_is_never_fused(self):
        runner, task, world, clock = self.endpoint(pending=True)
        self.frame(runner, task, clock, 0.1, collect=False)
        runner.pipeline.fix.finish()
        clock.t = runner.brain._endpoint_deadline
        runner._collect()
        self.assertEqual(len(runner.est.recent_fixes), 0)
        self.assertEqual(runner.auto_report["stats"]["endpoint_timeouts"], 1)
        self.assertEqual(self.command(runner, clock).request, "anchor")

    def test_local_job_running_past_deadline_does_not_start_global(self):
        runner, task, world, clock = self.endpoint()
        deadline = runner.brain._endpoint_deadline
        runner.localizer.on_local = lambda: setattr(clock, "t", deadline)
        self.frame(runner, task, clock, 0.1)
        self.assertEqual(len(runner.localizer.calls), 1)
        self.assertEqual(runner.auto_report["stats"]["endpoint_timeouts"], 1)
        self.assertEqual(self.command(runner, clock).request, "anchor")

    def test_global_job_finishing_past_deadline_is_diagnostic_only(self):
        runner, task, world, clock = self.endpoint()
        runner.localizer.on_global = lambda: setattr(clock, "t", runner.brain._endpoint_deadline + 0.1)
        self.frame(runner, task, clock, 0.1)
        self.assertEqual(runner.auto_report["stats"]["endpoint_global_attempts"], 1)
        self.assertEqual(runner.auto_report["stats"]["endpoint_timeouts"], 1)
        self.assertEqual(len(runner.est.recent_fixes), 0)
        self.assertEqual(self.command(runner, clock).request, "anchor")

    def test_inflight_local_cancelled_by_resume_cannot_start_global(self):
        runner, task, world, clock = self.endpoint()
        runner.localizer.on_local = runner._resume
        self.frame(runner, task, clock, 0.1)
        self.assertEqual(len(runner.localizer.calls), 1)
        self.assertEqual(runner.auto_report["stats"]["endpoint_stale_tokens"], 1)
        self.assertEqual(len(runner.est.recent_fixes), 0)

    def test_speed_rebound_cancels_candidate_without_renewing_global_budget(self):
        runner, task, world, clock = self.endpoint(global_ok=False)
        for offset in (0.1, 0.4):
            self.frame(runner, task, clock, offset)
        deadline = runner.brain._endpoint_deadline
        clock.t = 100.5
        with mock.patch.object(runner.est, "state", return_value=replace(runner.est.state(clock.t), speed=2.0 * U)):
            runner._collect()
            self.command(runner, clock)
        clock.t = 100.6
        self.command(runner, clock)
        self.assertEqual(runner.brain._endpoint_deadline, deadline)
        for offset in (0.8, 1.1, 1.4):
            self.frame(runner, task, clock, offset)
        self.assertEqual(runner.auto_report["stats"]["endpoint_global_reserved"], 3)
        self.assertEqual(runner.auto_report["stats"]["endpoint_global_attempts"], 3)

    def test_stale_or_pre_stop_capture_cannot_contribute_proof(self):
        for stamp in (99.9, 100.01):
            with self.subTest(stamp=stamp):
                runner, task, world, clock = self.endpoint(local_ok=True)
                clock.t = 100.1
                prior, radius = runner._fix_prior(stamp)
                runner._submit_fix(np.zeros((8, 8, 3), np.uint8), stamp, prior, radius, clock.t)
                runner._collect()
                self.assertEqual(runner.auto_report["stats"]["endpoint_global_reserved"], 0)
                self.assertEqual(len(runner.est.recent_fixes), 0)
        runner, task, world, clock = self.endpoint(pending=True)
        self.frame(runner, task, clock, 0.1, collect=False)
        runner.pipeline.fix.finish()
        clock.t = 101.8
        runner._collect()
        self.assertEqual(len(runner.est.recent_fixes), 0)
        self.assertEqual(runner.auto_report["stats"]["endpoint_reasons"].get("stale_frame"), 1)

    def test_kf_rejected_raw_global_fix_does_not_enter_proof(self):
        runner, task, world, clock = self.endpoint()
        runner.localizer.position = (10000.0, 10000.0)
        self.frame(runner, task, clock, 0.1)
        self.assertTrue(runner._tick_fix.accepted)
        self.assertEqual(runner.auto_report["stats"]["fixes_accepted"], 1)
        self.assertEqual(runner.auto_report["stats"]["fixes_fused"], 0)
        self.assertEqual(len(runner.est.recent_fixes), 0)
        self.assertEqual(runner.auto_report["stats"]["endpoint_reasons"].get("kf_rejected"), 1)
        self.assertIsNone(self.command(runner, clock).request)

    def test_single_frame_retry_exception_is_not_task_failure(self):
        runner, task, world, clock = self.endpoint()
        runner.localizer.on_global = mock.Mock(side_effect=RuntimeError("synthetic global failure"))
        for offset in (0.1, 0.4, 0.7, 1.0):
            self.frame(runner, task, clock, offset)
        self.assertEqual(runner.auto_report["stats"]["endpoint_global_attempts"], 3)
        self.assertEqual(runner.auto_report["stats"]["endpoint_global_reasons"], {"error:RuntimeError": 3})
        self.assertEqual(task.frozen, [])
        clock.t = runner.brain._endpoint_deadline
        self.assertEqual(self.command(runner, clock).request, "anchor")

    def test_halt_discards_unconsumed_candidate_and_pause_failure_never_reuses_localizer(self):
        runner, task, world, clock = self.endpoint(pending=True)
        self.frame(runner, task, clock, 0.1, collect=False)
        runner.pipeline.fix.finish()
        runner._halt()
        self.assertEqual(len(runner.est.recent_fixes), 0)
        self.assertIsNone(runner._endpoint_pending)
        runner._resume()
        runner.strategy = "仅小地图"
        with mock.patch.object(runner.pipeline, "quiesce", return_value=False):
            with self.assertRaisesRegex(NavigationError, "后台识别线程未能及时暂停"):
                runner._anchor("lost")
        self.assertEqual(len(runner.localizer.calls), 2)
        self.assertEqual(runner.auto_report["stats"]["relocalizations"], 0)

    def test_bigmap_proof_preserves_measurement_capture_time(self):
        runner, task, world, clock = self.endpoint()
        captured = []
        observe = task._patrol_observe_with_retry

        def measurement(*args, **kwargs):
            fix, error = observe(*args, **kwargs)
            captured.append(fix.captured_at)
            clock.sleep(0.15)
            return fix, error

        task._patrol_observe_with_retry = measurement
        runner.brain.phase = "anchor"
        runner.brain._anchor_reason = "route_end_confirmation"
        with mock.patch.object(runner.brain, "on_anchor", wraps=runner.brain.on_anchor) as callback:
            runner._anchor("route_end_confirmation")
        self.assertEqual(callback.call_args.kwargs["captured_at"], captured[-1])
        self.assertGreater(callback.call_args.args[0], captured[-1])
        self.assertEqual(runner.brain.passed[0]["captured_at"], captured[-1])
        self.assertEqual(runner.brain.passed[0]["kind"], "bigmap_confirmed")


if __name__ == "__main__":
    unittest.main()
