"""预测恢复运行时接线：只用假世界、假回执及临时 trace，不导入真实 Flight 或访问 configs。"""
import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests import test_autopilot_runtime as runtime
from tests.test_autopilot_runtime import FakeClock, FakeFlight, U, World, make_runner, wp
from src.autopilot import RECOVERY_CONFIG_KEY, SCHEME_B, TWO_STAGE_CONFIG_KEY, config_label
from src.autopilot.brain import CRUISE, Brain, BrainConfig, Command
from src.autopilot.estimator import NavState
from src.autopilot.predictive_recovery import PredictiveRecoveryBrain, PredictiveRecoveryConfig
from src.autopilot.runner import IMPLEMENTATION, RECOVERY_IMPLEMENTATION, TWO_STAGE_IMPLEMENTATION
from src.autopilot.two_stage_candidate import TwoStageBrain, TwoStageConfig
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError


class OffsetClock(FakeClock):
    """两个时钟同速，但绝对起点相差 5000 秒，防止零偏移掩盖接线错误。"""

    def monotonic(self):
        return self.perf_counter() + 5000.0


class ReceiptFlight(FakeFlight):
    """仅为旧假飞行器补齐 DirectionMotion 字段；按下、采样、释放均取假 monotonic。"""

    def __init__(self, world=None, clock=None):
        super().__init__(world, clock)
        self.epoch = 0
        self.press_delay = 0.0
        self.confirm_release = True
        self.receipts = []
        self._ending = False
        self._previous_direction = None

    def _now(self):
        return self.clock.monotonic()

    def start_direction(self, key, *, screen_guard):
        if self.direction_held == key:
            return self.refresh_direction(screen_guard=screen_guard)
        if self.press_delay:
            self.clock.sleep(self.press_delay)
        accepted = super().start_direction(key, screen_guard=screen_guard)
        if accepted:
            self._previous_direction = "W" if self.epoch else None
            self.epoch += 1
        return accepted

    def _sample(self, now, reason=None):
        if "W" not in self._held_keys or self._sampled_at is None:
            return
        now = max(now, self._sampled_at)
        if now == self._sampled_at and not self._ending:
            return
        confirmed = self._ending and self.confirm_release
        sample = SimpleNamespace(
            key="W", epoch=self.epoch, previous_key=self._previous_direction,
            pressed_at=self._held_since, sampled_at=now,
            elapsed_before=self._sampled_at - self._held_since,
            elapsed_after=now - self._held_since,
            held_seconds=now - self._sampled_at,
            ended_at=now if self._ending else None,
            released_at=now if confirmed else None,
            release_confirmed=confirmed, interruption_reason=reason,
        )
        self._samples.append(sample)
        self.receipts.append(sample)
        self._sampled_at = now

    def _notify_release(self, was_holding):
        notify = getattr(self.world, "on_release", None)
        if was_holding and callable(notify):
            notify()

    def release_all(self):
        was_holding = self.direction_held == "W"
        self._ending = True
        try:
            super().release_all()
        finally:
            self._ending = False
        self._notify_release(was_holding)

    def external_release(self, reason="外部松键"):
        was_holding = self.direction_held == "W"
        self._ending = True
        try:
            super().external_release(reason)
        finally:
            self._ending = False
        self._notify_release(was_holding)


class ReboundWorld(World):
    """前两次有差角的松键会回摆 15 度；观测仍由原 FakeReader 读取世界朝向。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rebounds = 0
        self._rebound_left = 0.0
        self._rebound_sign = 0.0

    def on_release(self):
        gap = (self.camera - self.heading + 180.0) % 360.0 - 180.0
        if self.rebounds < 2 and abs(gap) >= 10.0:
            self.rebounds += 1
            self._rebound_left = 15.0
            self._rebound_sign = -1.0 if gap > 0.0 else 1.0

    def step(self, seconds):
        super().step(seconds)
        if not self.holding and self._rebound_left > 0.0:
            moved = min(self._rebound_left, 150.0 * seconds)
            self.heading = (self.heading + self._rebound_sign * moved) % 360.0
            self._rebound_left -= moved


def receipt_runner(route, *, clock_type=FakeClock, world_type=World, **kwargs):
    """只替换既有工厂的假对象构造器，保留 runner、估计器、执行器和内联流水线。"""
    with (patch.object(runtime, "FakeFlight", ReceiptFlight),
          patch.object(runtime, "FakeClock", clock_type),
          patch.object(runtime, "World", world_type)):
        return make_runner(route, **kwargs)


def nav_state(t, **changes):
    state = NavState(
        t=t, position=(40.0 * U, 0.0), velocity=(0.0, 0.0), position_sigma=U,
        speed=0.0, camera_yaw=0.0, camera_sigma=1.0,
        character_heading=0.0, character_sigma=1.0, turn_rate=90.0,
        speed_gain=1.0, pixels_per_degree=15.0, holding=False,
        last_fix_at=t, steady=False, arrow_heading=0.0,
        arrow_captured_at=t, arrow_sigma=2.0,
    )
    return replace(state, **changes)


def world_state(world, clock):
    return nav_state(
        clock.perf_counter(), position=world.position, velocity=world.velocity,
        speed=world.speed, camera_yaw=world.camera,
        character_heading=world.heading, arrow_heading=world.heading,
        holding=world.holding,
    )


def fix_row(stamp, position=(40.0 * U, 0.0), *, source="sift"):
    return dict(captured_at=stamp, position=position, sigma=U, source=source)


class PredictiveRecoveryRuntimeTests(unittest.TestCase):
    ROUTE = [wp("tp", 0, 0), wp("end", 40, 0)]
    LONG_ROUTE = [wp("tp", 0, 0), wp("end", 120, 0)]

    def started(self, *, route=None, **kwargs):
        runner, task, world, clock = receipt_runner(route or self.LONG_ROUTE, **kwargs)
        self.addCleanup(runner._shutdown)
        position, sigma, departure = runner._depart()
        runner._start(position, sigma, departure)
        return runner, task, world, clock

    def bounded(self, runner, task, clock, *, seconds=60.0):
        def budget(_):
            self.assertLess(clock.perf_counter() - runner._started_at, seconds,
                            runner.auto_report["events"][-8:])
        task.on_budget = budget

    def test_four_switch_combinations_select_exact_brain_and_report_meta(self):
        self.assertEqual(RECOVERY_CONFIG_KEY, "B预测偏航恢复")
        self.assertEqual(RECOVERY_IMPLEMENTATION, "autopilot-b5-predictive-recovery-trial")
        cases = (
            (False, False, Brain, BrainConfig, IMPLEMENTATION),
            (True, False, TwoStageBrain, TwoStageConfig, TWO_STAGE_IMPLEMENTATION),
            (False, True, PredictiveRecoveryBrain, PredictiveRecoveryConfig, RECOVERY_IMPLEMENTATION),
            (True, True, PredictiveRecoveryBrain, PredictiveRecoveryConfig, RECOVERY_IMPLEMENTATION),
        )
        for two_stage, recovery, brain_type, config_type, version in cases:
            with self.subTest(two_stage=two_stage, recovery=recovery):
                recorder = Mock()
                runner, task, _, _ = self.started(
                    config={TWO_STAGE_CONFIG_KEY: two_stage, RECOVERY_CONFIG_KEY: recovery},
                    recorder_factory=lambda: recorder,
                )
                self.assertIs(type(runner.brain), brain_type)
                self.assertIs(type(runner.bcfg), config_type)
                report = runner.auto_report
                self.assertIs(task._first_report["autopilot"], report)
                self.assertEqual(report["implementation"], version)
                self.assertEqual(report["scheme"], SCHEME_B)
                recorder.meta.assert_called_once()
                meta = recorder.meta.call_args.kwargs
                self.assertEqual(meta["implementation"], version)
                for key, expected in (("two_stage_turn", two_stage),
                                      ("predictive_recovery", recovery),
                                      ("response_path", two_stage and recovery)):
                    self.assertIs(report["settings"][key], expected)
                    self.assertIs(meta[key], expected)
                if recovery:
                    self.assertIs(runner.bcfg.response_path_enabled, two_stage)
                    self.assertTrue(runner.bcfg.local_recovery_enabled)
                    self.assertTrue(runner.bcfg.monitor_all_legs)
                    self.assertIs(report["brain_config"]["response_path_enabled"], two_stage)
                    self.assertTrue(report["brain_config"]["monitor_all_legs"])
                elif two_stage:
                    self.assertTrue(runner.bcfg.two_stage_enabled)
                json.dumps(task._first_report, allow_nan=False)

    def test_missing_recovery_flag_preserves_original_and_legacy_trial(self):
        for two_stage, expected in ((False, Brain), (True, TwoStageBrain)):
            with self.subTest(two_stage=two_stage):
                config = {TWO_STAGE_CONFIG_KEY: True} if two_stage else {}
                runner, task, _, _ = self.started(config=config)
                self.assertNotIn(RECOVERY_CONFIG_KEY, task.config)
                self.assertIs(type(runner.brain), expected)
                self.assertFalse(runner.recovery_enabled)
                self.assertFalse(runner.auto_report["settings"]["response_path"])

    def test_invalid_flags_are_refused_before_fake_input(self):
        with (patch.object(ReceiptFlight, "start_direction") as start,
              patch.object(ReceiptFlight, "cardinal_pulse") as pulse,
              patch.object(runtime.FakeTask, "active_and_send_mouse_delta") as yaw):
            for key in (RECOVERY_CONFIG_KEY, TWO_STAGE_CONFIG_KEY):
                for value in ("true", "false", 0, 1, None, []):
                    with self.subTest(key=key, value=value):
                        with self.assertRaisesRegex(NavigationError, config_label(key) + " 必须是布尔值"):
                            receipt_runner(self.ROUTE, config={key: value})
            start.assert_not_called()
            pulse.assert_not_called()
            yaw.assert_not_called()

    def test_recovery_or_two_stage_requires_brake_before_input(self):
        with (patch.object(ReceiptFlight, "start_direction") as start,
              patch.object(ReceiptFlight, "cardinal_pulse") as pulse):
            for two_stage, recovery in ((False, True), (True, False), (True, True)):
                with self.subTest(two_stage=two_stage, recovery=recovery):
                    with self.assertRaisesRegex(NavigationError, "需要开启停键点按S刹车"):
                        receipt_runner(self.ROUTE, config={
                            TWO_STAGE_CONFIG_KEY: two_stage, RECOVERY_CONFIG_KEY: recovery,
                            "停键点按S刹车": False,
                        })
            start.assert_not_called()
            pulse.assert_not_called()

    def test_changing_either_switch_while_actually_holding_stops_and_releases(self):
        for key in (RECOVERY_CONFIG_KEY, TWO_STAGE_CONFIG_KEY):
            for initial in (False, True):
                with self.subTest(key=key, initial=initial):
                    config = {RECOVERY_CONFIG_KEY: True, TWO_STAGE_CONFIG_KEY: False, key: initial}
                    runner, task, world, clock = receipt_runner(
                        self.LONG_ROUTE, heading_offset=0.0, config=config)
                    changed = []

                    def budget(t):
                        self.assertLess(clock.perf_counter() - runner._started_at, 30.0)
                        flight = t._flight
                        if (not changed and flight.direction_held == "W"
                                and clock.monotonic() - flight._held_since >= 1.1):
                            changed.append(clock.perf_counter())
                            t.config[key] = not initial

                    task.on_budget = budget
                    with self.assertRaisesRegex(NavigationError, config_label(key) + "已变更"):
                        runner.run()
                    self.assertEqual(len(changed), 1)
                    self.assertIn(config_label(key) + "已变更", runner.auto_report["status"])
                    self.assertEqual(len(task.frozen), 1)
                    self.assertGreaterEqual(task._flight.count("pulse", "S"), 1)
                    self.assertEqual(task._flight.calls[-1], ("release",))
                    self.assertFalse(task._flight._held_keys)
                    self.assertFalse(world.holding)
                    self.assertFalse(task._camera_navigation_active)
                    self.assertTrue(runner.auto_report["pipeline_stopped"])

    def test_receipts_map_nonzero_clock_offset_without_double_counting(self):
        runner, task, _, clock = self.started(
            heading_offset=0.0, clock_type=OffsetClock, config={RECOVERY_CONFIG_KEY: True})
        flight = task._flight
        flight.press_delay = 0.25
        requested_at = clock.perf_counter()
        with patch.object(runner.brain, "observe_motion", wraps=runner.brain.observe_motion) as observe:
            self.assertTrue(flight.start_direction("W", screen_guard=lambda: True))
            pressed_at = clock.perf_counter()
            clock.sleep(0.2)
            runner._drain()
            clock.sleep(0.3)
            flight.release_all()
            released_at = clock.perf_counter()
            clock.sleep(0.1)  # 回执晚到，不应把 drain 的时刻当成释放时刻。
            runner._drain()
            runner._drain()
        self.assertEqual(observe.call_count, 2)
        live, ended = [call.kwargs for call in observe.call_args_list]
        self.assertAlmostEqual(pressed_at - requested_at, 0.25)
        self.assertAlmostEqual(runner._motion_clock_offset, -5000.0)
        self.assertAlmostEqual(live["pressed_at"], pressed_at)
        self.assertIsNone(live["ended_at"])
        self.assertIsNone(live["released_at"])
        self.assertFalse(live["release_confirmed"])
        self.assertEqual(live["epoch"], ended["epoch"])
        self.assertAlmostEqual(ended["pressed_at"], pressed_at)
        self.assertAlmostEqual(ended["ended_at"], released_at)
        self.assertAlmostEqual(ended["released_at"], released_at)
        self.assertTrue(ended["release_confirmed"])
        self.assertFalse(ended["interrupted"])
        self.assertAlmostEqual(runner._held_total, 0.5)
        self.assertEqual(runner.auto_report["stats"]["motion_samples"], 2)
        self.assertAlmostEqual(flight.receipts[0].elapsed_after, flight.receipts[1].elapsed_before)
        receipt = next(e for e in runner.auto_report["events"] if e["event"] == "W_motion_receipt")
        self.assertEqual(receipt["clock"], "monotonic")
        self.assertAlmostEqual(receipt["pressed_at"], pressed_at + 5000.0)
        self.assertAlmostEqual(receipt["released_at"], released_at + 5000.0)

    def test_unconfirmed_or_interrupted_release_cannot_teach_rebound(self):
        for confirmed, interrupted, expected in ((True, False, 1), (False, False, 0), (True, True, 0)):
            with self.subTest(confirmed=confirmed, interrupted=interrupted):
                runner, task, world, clock = self.started(
                    heading_offset=0.0, world_type=ReboundWorld,
                    config={RECOVERY_CONFIG_KEY: True, TWO_STAGE_CONFIG_KEY: True})
                world.heading = 330.0
                flight = task._flight
                flight.confirm_release = confirmed
                self.assertTrue(flight.start_direction("W", screen_guard=lambda: True))
                clock.sleep(0.15)
                before = world_state(world, clock)
                runner.brain._record_arrow(clock.perf_counter(), before)
                if interrupted:
                    flight.external_release("假窗口失焦")
                else:
                    flight.release_all()
                released_at = clock.perf_counter()
                runner._drain(strict=False)
                clock.sleep(0.2)
                runner.brain._observe_response(clock.perf_counter(), world_state(world, clock))
                self.assertEqual(world.rebounds, 1)
                self.assertIs(flight.receipts[-1].release_confirmed, confirmed)
                evidence = [e for e in runner.brain.events if e["event"] == "response_release_evidence"]
                self.assertEqual(len(evidence), expected)
                self.assertFalse(runner.brain._response_policy)  # 一次确认也不足以启用响应路径。
                if evidence:
                    self.assertAlmostEqual(evidence[0]["release_at"], released_at)
                    self.assertGreater(evidence[0]["after_at"], evidence[0]["before_at"])
                    self.assertGreater(evidence[0]["rebound"], 10.0)
                self.assertFalse(flight._held_keys)

    def test_prediction_requires_fresh_finite_raw_arrow_not_filtered_heading(self):
        runner, _, _, _ = self.started(config={RECOVERY_CONFIG_KEY: True})
        now = 101.0
        good = nav_state(now, speed=8.0 * U, arrow_heading=90.0, character_heading=0.0)
        prediction = runner.brain._prediction(now, good)
        self.assertIsNotNone(prediction)
        self.assertGreater(prediction["endpoints"][0][1], good.position[1] + 7.0 * U)
        bad_arrows = (
            {"arrow_captured_at": now - 0.41}, {"arrow_captured_at": now + 0.01},
            {"arrow_captured_at": None}, {"arrow_heading": None},
            {"arrow_heading": float("nan")}, {"arrow_heading": True},
            {"arrow_sigma": 0.0}, {"arrow_sigma": 13.0}, {"arrow_sigma": float("inf")},
        )
        for bad in bad_arrows:
            with self.subTest(raw=bad):
                self.assertIsNone(runner.brain._prediction(now, replace(good, **bad)))

    def test_local_recovery_needs_two_distinct_fresh_sift_observations(self):
        runner, _, _, _ = self.started(config={RECOVERY_CONFIG_KEY: True, TWO_STAGE_CONFIG_KEY: False})
        brain = runner.brain
        brain.phase = CRUISE
        now = 110.0
        state = nav_state(now, position=(60.0 * U, 12.0 * U), speed=5.0 * U,
                          holding=True, hold_seconds=2.0, arrow_heading=45.0)
        positions = ((58.0 * U, 11.0 * U), (59.0 * U, 12.0 * U))
        cases = (
            ("过期", (108.0, 108.2), "sift"),
            ("未来", (110.1, 110.3), "sift"),
            ("重复帧", (109.8, 109.8), "sift"),
            ("间隔不足", (109.7, 109.75), "sift"),
            ("非小地图定位", (109.5, 109.8), "bigmap"),
        )
        for label, stamps, source in cases:
            with self.subTest(evidence=label):
                fixes = [fix_row(t, p, source=source) for t, p in zip(stamps, positions)]
                command = brain.tick(now, state, fixes)
                self.assertTrue(command.hold)
                self.assertFalse(any(e["event"] == "path_recovery_stop" for e in brain.events))
        fixes = [fix_row(t, p) for t, p in zip((109.5, 109.8), positions)]
        command = brain.tick(now, state, fixes)
        self.assertFalse(command.hold)
        self.assertTrue(command.brake)
        event = next(e for e in brain.events if e["event"] == "path_recovery_stop")
        self.assertEqual(event["reason"], "measured_growing_deviation")
        self.assertAlmostEqual(event["evidence"]["measured_m"], 12.0)

    def test_capture_waits_for_actual_pressed_at_after_dispatch_delay(self):
        runner, task, _, clock = self.started(
            heading_offset=0.0, clock_type=OffsetClock, config={RECOVERY_CONFIG_KEY: True})
        flight = task._flight
        flight.press_delay = 1.0
        requested_at = clock.perf_counter()
        self.assertTrue(flight.start_direction("W", screen_guard=lambda: True))
        pressed_at = clock.perf_counter()
        results = []
        for age in (0.1, 0.25, 0.4, 0.65, 0.8, 0.95):
            clock.sleep(pressed_at + age - clock.perf_counter())
            runner._drain()
            now = clock.perf_counter()
            state = nav_state(now, holding=True, hold_seconds=10.0, speed=2.0 * U)
            fixes = [fix_row(now - 0.2), fix_row(now)]
            results.append(runner.brain._captured(now, state, fixes, since=requested_at))
        self.assertAlmostEqual(pressed_at - requested_at, 1.0)
        self.assertEqual(results, [False, False, False, False, False, True])

    def test_safety_refuses_recovery_aim_outside_geometry_or_clearance(self):
        for failure in ("geometry", "clearance"):
            with self.subTest(failure=failure):
                runner, task, _, clock = self.started(config={RECOVERY_CONFIG_KEY: True})
                aim = (50.0 * U, 20.0 * U)
                runner.brain.safety_target = Mock(return_value=aim)
                runner.controller.safe_leg = Mock(
                    side_effect=lambda p, q: failure != "geometry" or q.y <= 5.0 * U)
                runner.controller.clearance = Mock(
                    side_effect=lambda p: 0.0 if failure == "clearance" and p.y > 5.0 * U else 1e6)
                state = nav_state(clock.perf_counter())
                self.assertEqual(runner._envelope(state), "ok")
                with self.assertRaisesRegex(NavigationError, "边界/障碍安全包络"):
                    command = runner._safety(clock.perf_counter(), state, Command(hold=True))
                    runner._actuate(clock.perf_counter(), state, command)
                runner.brain.safety_target.assert_called_once()
                self.assertEqual(runner.auto_report["stats"]["envelope"], 1)
                self.assertEqual(task._flight.count("start", "W"), 0)
                self.assertFalse(task._flight._held_keys)

    def test_safety_refuses_new_yaw_sweep_even_when_both_end_directions_are_safe(self):
        runner, task, _, clock = self.started(config={RECOVERY_CONFIG_KEY: True})
        state = nav_state(clock.perf_counter(), position=(0.0, 0.0))
        # 东向、北向均通畅，但东北角有障碍；只检查旧镜头或新镜头端点都不够。
        runner.controller.safe_leg = Mock(side_effect=lambda p, q: not (q.x > 3.0 * U and q.y > 3.0 * U))
        self.assertTrue(runner.controller.safe_leg(Point(0.0, 0.0), Point(25.0 * U, 0.0)))
        self.assertTrue(runner.controller.safe_leg(Point(0.0, 0.0), Point(0.0, 25.0 * U)))
        self.assertEqual(runner._envelope(state), "ok")
        with self.assertRaisesRegex(NavigationError, "边界/障碍安全包络"):
            command = runner._safety(clock.perf_counter(), state, Command(hold=True, yaw_pixels=-1350))
            runner._actuate(clock.perf_counter(), state, command)
        self.assertEqual(runner.auto_report["stats"]["envelope"], 1)
        self.assertEqual(task._flight.count("start", "W"), 0)
        self.assertEqual(runner.act.stats["yaw_calls"], 0)
        self.assertFalse(task._flight._held_keys)

    def test_straight_fake_runs_complete_with_guard_off_or_on_and_release_keys(self):
        for two_stage in (False, True):
            for recovery in (False, True):
                with self.subTest(two_stage=two_stage, recovery=recovery):
                    runner, task, world, clock = receipt_runner(self.ROUTE, heading_offset=0.0, config={
                        TWO_STAGE_CONFIG_KEY: two_stage, RECOVERY_CONFIG_KEY: recovery,
                    })
                    self.bounded(runner, task, clock)
                    result = runner.run()
                    self.assertEqual(result["status"], "complete", runner.auto_report["events"][-8:])
                    self.assertEqual([p["point_id"] for p in result["passed"]], ["tp", "end"])
                    self.assertEqual(result["passed"][-1]["kind"], "minimap_endpoint_confirmed")
                    self.assertLessEqual(math.dist(world.position, (40.0 * U, 0.0)), 12.0 * U)
                    self.assertGreater(task._flight.count("start", "W"), 0)
                    self.assertEqual(task._flight.calls[-1], ("release",))
                    self.assertFalse(task._flight._held_keys)
                    self.assertFalse(world.holding)
                    self.assertFalse(task._camera_navigation_active)
                    self.assertTrue(runner.auto_report["pipeline_stopped"])
                    self.assertEqual(task.frozen, [])
                    self.assertEqual(runner.auto_report["stats"]["guard_releases"], 0)
                    self.assertEqual(runner.auto_report["stats"]["envelope"], 0)
                    triggered = {"response_path_enter", "path_recovery_stop", "path_abort"}
                    self.assertFalse(any(e["event"] in triggered for e in runner.auto_report["events"]))
                    self.assertTrue(any(r.release_confirmed for r in task._flight.receipts))
                    json.dumps(task._first_report, allow_nan=False)

    def test_rebound_world_enters_response_path_through_real_runner_receipts(self):
        route = [wp("tp", 0, 0), wp("fold", 60, 0), wp("end", 0, 0)]
        runner, task, world, clock = receipt_runner(
            route, heading_offset=120.0, world_type=ReboundWorld,
            config={RECOVERY_CONFIG_KEY: True, TWO_STAGE_CONFIG_KEY: True, "镜头灵敏度在线标定": False},
        )

        def budget(t):
            self.assertLess(clock.perf_counter() - runner._started_at, 60.0,
                            runner.auto_report["events"][-12:])
            if any(e["event"] == "response_path_enter" for e in runner.auto_report["events"]):
                # 此例只检查学到回摆后的入弯接线；通过正常预算出口结束，完整到达另有覆盖。
                t._patrol_run_pulse_cap = runner.counter

        task.on_budget = budget
        result = runner.run()
        self.assertEqual(result["status"], "bounded camera movement budget reached")
        entries = [e for e in runner.auto_report["events"] if e["event"] == "response_path_enter"]
        self.assertGreaterEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["cursor"], 2)
        self.assertGreaterEqual(len(entry["evidence"]), 2)
        self.assertEqual(world.rebounds, 2)
        released = {r.epoch: r for r in task._flight.receipts if r.release_confirmed}
        self.assertGreaterEqual(len({e["epoch"] for e in entry["evidence"]}), 2)
        for evidence in entry["evidence"]:
            receipt = released[evidence["epoch"]]
            self.assertAlmostEqual(evidence["release_at"], receipt.released_at)
            self.assertLess(evidence["before_at"], evidence["after_at"])
            self.assertLessEqual(evidence["at"], entry["at"])
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(world.holding)
        self.assertTrue(runner.auto_report["pipeline_stopped"])

    def disturbed_runtime(self, duration):
        class DisturbedWorld(World):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.elapsed = 0.
                self.disturbance_start = None
            def step(self, seconds):
                self.elapsed += seconds
                if self.disturbance_start is None and self.holding and self.x >= 45.*U:
                    self.disturbance_start = self.elapsed
                if self.holding and self.disturbance_start is not None and self.elapsed-self.disturbance_start <= duration:
                    self.heading = 75.
                super().step(seconds)

        runner, task, world, clock = receipt_runner(
            [wp('tp', 0, 0), wp('end', 200, 0)], heading_offset=0., world_type=DisturbedWorld,
            config={RECOVERY_CONFIG_KEY: True, TWO_STAGE_CONFIG_KEY: False, '镜头灵敏度在线标定': False})
        self.bounded(runner, task, clock, seconds=90.)
        result = runner.run()
        return runner, task, world, result

    def test_actual_runtime_recovers_disturbed_leg_and_completes_without_anchor(self):
        runner, task, world, result = self.disturbed_runtime(1.3)
        self.assertEqual(result['status'], 'complete')
        self.assertFalse(any(row['kind'] == 'skipped' for row in result['passed']))
        events = runner.auto_report['events']
        stops = [row for row in events if row['event'] == 'path_recovery_stop']
        self.assertEqual(len(stops), 1)
        self.assertEqual(stops[0]['reason'], 'measured_growing_deviation')
        launch = next(row for row in events if row['event'] == 'path_recovery_launch')
        captures = [row for row in events if row['event'] == 'path_captured' and row['recovery']]
        self.assertTrue(captures, [row for row in events if row['event'].startswith(('path_', 'stop', 'stall', 'phase'))])
        captured = captures[0]
        self.assertLess(stops[0]['at'], launch['at'])
        self.assertLess(launch['at'], captured['at'])
        interval = [row for row in events if launch['at'] <= row['at'] <= captured['at']]
        self.assertFalse(any(row['event'] in ('pivot_start', 'brake', 'W_released', 'path_abort') for row in interval))
        self.assertFalse(task.anchors)
        self.assertFalse(task._flight._held_keys)
        self.assertTrue(runner.auto_report['pipeline_stopped'])

    def test_continued_disturbance_exits_recovery_once_and_uses_existing_anchor(self):
        runner, task, world, result = self.disturbed_runtime(2.5)
        self.assertEqual(result['status'], 'complete')
        events = runner.auto_report['events']
        self.assertEqual(sum(row['event'] == 'path_recovery_stop' for row in events), 1)
        aborted = [row for row in events if row['event'] == 'path_abort']
        self.assertEqual(len(aborted), 1)
        self.assertEqual(aborted[0]['reason'], 'recovery_corridor_limit')
        self.assertTrue(task.anchors)
        self.assertFalse(any(row['kind'] == 'skipped' for row in result['passed']))
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(world.holding)

    def test_trace_records_recovery_version_switches_and_raw_receipt_domain(self):
        for two_stage in (False, True):
            with self.subTest(two_stage=two_stage), TemporaryDirectory() as folder:
                runner, task, _, clock = receipt_runner(
                    self.ROUTE, heading_offset=0.0, clock_type=OffsetClock, out=Path(folder),
                    config={RECOVERY_CONFIG_KEY: True, TWO_STAGE_CONFIG_KEY: two_stage},
                )
                try:
                    position, sigma, departure = runner._depart()
                    runner._start(position, sigma, departure)
                    self.assertTrue(task._flight.start_direction("W", screen_guard=lambda: True))
                    clock.sleep(0.25)
                    task._flight.release_all()
                    runner._drain()
                finally:
                    runner._shutdown()
                path = Path(folder) / "autopilot" / "route_T1_1" / "trace.jsonl"
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                metas = [row for row in rows if row["type"] == "meta"]
                self.assertEqual(len(metas), 1)
                self.assertEqual(metas[0]["implementation"], "autopilot-b5-predictive-recovery-trial")
                self.assertTrue(metas[0]["predictive_recovery"])
                self.assertIs(metas[0]["two_stage_turn"], two_stage)
                self.assertIs(metas[0]["response_path"], two_stage)
                receipts = [row for row in rows if row.get("event") == "W_motion_receipt"]
                self.assertEqual(len(receipts), 1)
                self.assertEqual(receipts[0]["clock"], "monotonic")
                self.assertTrue(receipts[0]["release_confirmed"])
                self.assertGreater(receipts[0]["pressed_at"], 5000.0)
                self.assertAlmostEqual(receipts[0]["released_at"] - receipts[0]["pressed_at"], 0.25)
                self.assertTrue(runner.auto_report["recorder"]["closed"])
                self.assertEqual(runner.auto_report["recorder"]["errors"], 0)
                self.assertFalse(task._flight._held_keys)


if __name__ == "__main__":
    unittest.main()
