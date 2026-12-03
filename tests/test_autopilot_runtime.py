"""方案 B 运行时：执行层、流水线、记录器与 runner 闭环（全部用假对象，不发送任何真实输入）。"""
import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.autopilot import SCHEME_A, SCHEME_B, SCHEME_C, SCHEME_CONFIG_KEY  # noqa: E402
from src.autopilot.actuator import Actuator, ActuatorError  # noqa: E402
from src.autopilot.arrow import ArrowReading  # noqa: E402
from src.autopilot.estimator import EstimatorConfig, NavEstimator  # noqa: E402
from src.autopilot.localizer import Fix  # noqa: E402
from src.autopilot.odometry import OdometryReading  # noqa: E402
from src.autopilot.pipeline import GuardState, InlineWorker, LatestWorker, Pipeline  # noqa: E402
from src.autopilot.recorder import Recorder, jsonable  # noqa: E402
from src.autopilot.runner import AutopilotPatrolRunner  # noqa: E402
from src.map.geometry import Point  # noqa: E402
from src.map.wasd_navigation import NavigationError  # noqa: E402

U = 3.2768
CAMERA = "转镜头 + W（实验）"
HYBRID = "大地图+小地图"


class FakeClock:
    """假时钟：只有 ``sleep`` 推进时间，同时按 5ms 步长推进假世界。"""

    def __init__(self, world=None):
        self.t = 100.0
        self.world = world

    def perf_counter(self):
        return self.t

    monotonic = perf_counter

    def time(self):
        return self.t

    def sleep(self, seconds):
        end = self.t + max(0.0, float(seconds))
        while self.t < end - 1e-12:
            step = min(0.005, end - self.t)
            if self.world is not None:
                self.world.step(step)
            self.t += step


class World:
    """极简飞行物理：持 W 加速、角色以有限转速追镜头、松键滑行、点 S 急停（只验证接线，不验证调参）。"""

    def __init__(self, x=0.0, y=0.0, heading=0.0, *, camera=None, ppd=15.0, speed=9.07 * U):
        self.x, self.y = float(x), float(y)
        self.heading = float(heading)
        self.camera = float(heading if camera is None else camera)
        self.ppd, self.v_max = float(ppd), float(speed)
        self.speed = 0.0
        self.holding = False
        self.brake_left = 0.0
        self.turn_rate = 90.0
        self.mouse_pixels = 0

    def mouse(self, dx):
        self.mouse_pixels += int(dx)
        self.camera = (self.camera - dx / self.ppd) % 360.0

    def step(self, h):
        if self.holding:
            gap = (self.camera - self.heading + 180.0) % 360.0 - 180.0
            limit = self.turn_rate * h
            self.heading = (self.heading + max(-limit, min(limit, gap))) % 360.0
            self.speed = min(self.v_max, self.speed + self.v_max / 0.9 * h)
        elif self.brake_left > 0:
            self.brake_left -= h
            self.speed = max(0.0, self.speed - self.v_max / 0.12 * h)
        else:
            self.speed = max(0.0, self.speed * math.exp(-h / 2.0) - 0.5 * U * h)
        r = math.radians(self.heading)
        self.x += self.speed * math.cos(r) * h
        self.y += self.speed * math.sin(r) * h

    @property
    def position(self):
        return (self.x, self.y)

    @property
    def velocity(self):
        r = math.radians(self.heading)
        return (self.speed * math.cos(r), self.speed * math.sin(r))


class FakeFlight:
    """FlightController 公开 API 的替身：只改假世界状态并记账，绝不触碰真实键鼠。"""

    ascend_key, descend_key = "space", "ctrl"

    def __init__(self, world=None, clock=None):
        self.world, self.clock = world, clock
        self._lock = threading.Lock()
        self._held_keys = set()
        self._cancel = threading.Event()
        self.interruption_reason = None
        self._forward_opt_in = False
        self.calls = []
        self._samples = []
        self._held_since = None
        self._sampled_at = None
        self.start_ok = True
        self.pulse_ok = True

    def _now(self):
        return self.clock.perf_counter() if self.clock is not None else 0.0

    @property
    def direction_held(self):
        return "W" if "W" in self._held_keys else None

    def _guard(self, screen_guard):
        if screen_guard is not None and not screen_guard():
            self.interruption_reason = "screen guard rejected"
            self._cancel.set()
            return False
        return True

    def start_direction(self, key, *, screen_guard):
        self.calls.append(("start", key))
        if not self.start_ok or not self._guard(screen_guard):
            return False
        with self._lock:
            self._held_keys.add(key)
        self._held_since = self._sampled_at = self._now()
        if self.world is not None:
            self.world.holding = True
        return True

    def refresh_direction(self, *, screen_guard):
        self.calls.append(("refresh",))
        return self._guard(screen_guard)

    def _sample(self, now, reason=None):
        if "W" not in self._held_keys or self._sampled_at is None:
            return
        self._samples.append(SimpleNamespace(key="W", held_seconds=max(0.0, now - self._sampled_at),
                                             interruption_reason=reason))
        self._sampled_at = now

    def release_all(self):
        now = self._now()
        self.calls.append(("release",))
        with self._lock:
            self._sample(now)
            self._held_keys.clear()
        self._held_since = self._sampled_at = None
        if self.world is not None:
            self.world.holding = False

    def drain_direction_motion(self):
        with self._lock:
            self._sample(self._now())
            samples, self._samples = self._samples, []
        return samples

    def cardinal_pulse(self, key, duration, *, max_wall_seconds=0.5, screen_guard=None):
        self.calls.append(("pulse", key, round(float(duration), 3)))
        if not self.pulse_ok or not self._guard(screen_guard):
            return None
        if key == "S" and self.world is not None:
            self.world.holding = False
            self.world.brake_left = float(duration)
        if self.clock is not None:
            self.clock.sleep(duration)
        return SimpleNamespace(key=key, held_seconds=float(duration))

    def external_release(self, reason="外部松键"):
        """模拟游戏/控制器外部中断：键被松开，区间带中断原因。"""
        with self._lock:
            self._sample(self._now(), reason)
            self._held_keys.clear()
        self._held_since = self._sampled_at = None
        self.interruption_reason = reason
        if self.world is not None:
            self.world.holding = False

    def count(self, kind, *args):
        return sum(1 for c in self.calls if c[0] == kind and c[1:1 + len(args)] == args)


class FakeTask:
    """任务对象替身：只实现方案 B runner 调用到的方法，全部只改内存。"""

    def __init__(self, world, clock, *, strategy=HYBRID, config=None, out=None):
        self.world, self.clock = world, clock
        self.config = {SCHEME_CONFIG_KEY: SCHEME_B, "停键点按S刹车": True, "刹车点按时长(秒)": 0.12,
                       "终点允许小地图确认": True, "镜头弧线过点": True, "镜头灵敏度在线标定": True,
                       "飞行速度(单位)": 907}
        self.config.update(config or {})
        self._flight = FakeFlight(world, clock)
        self._strategy = strategy
        self._patrol_route_pulse_cap = 100000
        self._patrol_run_pulse_cap = 100000
        self._patrol_run_pulses = 0
        self._patrol_units = U
        self._patrol_control_settings = dict(mode=CAMERA, pixels_per_degree=15.0, invert=False,
                                             deadzone_deg=6.0, max_pixels=360)
        self._first_report = {"teleport": {"target": {"x": 0.0, "y": 0.0}}}
        self._first_out = out
        self._wasd_context = ("session", "map", 1)
        self._patrol_active_route_id = "T1"
        self._minimap_matcher = None
        self._patrol_altitude_done = set()
        self.storage_root = ROOT
        self.frames = 0
        self.screens = []
        self.on_budget = None
        self.anchors, self.altitude_calls, self.frozen, self.logs = [], [], [], []
        self.special_captures = 0
        self.visits = []

    def _patrol_strategy_config(self):
        return {"strategy": self._strategy}

    def _patrol_control_config(self):
        return dict(self._patrol_control_settings)

    def _camera_speed_prior(self, panel):
        return float(panel) * 0.01 * U

    def _patrol_must_reach_radius(self):
        return 26.0

    def _patrol_waypoint_radius(self, entry):
        return 12.0 * U

    def _patrol_budget(self):
        if self.on_budget is not None:
            self.on_budget(self)

    frame_shape = (8, 8, 3)

    def next_frame(self):
        self.frames += 1
        return np.zeros(self.frame_shape, np.uint8)

    def _first_capture(self, frame, previous=0.0):
        stamp = self.clock.perf_counter()
        if stamp <= previous:
            raise NavigationError("截图时间戳重复或未递增")
        return stamp

    def _diagnostic_screen(self, frame, *, force=False):
        return self.screens.pop(0) if self.screens else "world"

    def _special_capture(self, frame, **kwargs):
        self.special_captures += 1

    def _publish_hud(self, frame, **kwargs):
        pass

    def _patrol_trace(self, *args, **kwargs):
        pass

    def _record_path_visits(self, path, uncertainty, label):
        self.visits.append((len(path), label))
        return [label]

    def _first_stage(self, stage):
        self.stage = stage

    def _first_transition(self, target, *, fatal=True):
        self.transitions = getattr(self, "transitions", 0) + 1

    def _patrol_record(self, measurement, error, label):
        pass

    def _patrol_freeze_failure(self, status, *, cursor=None):
        self.frozen.append((status, cursor))

    def info_set(self, key, value):
        pass

    def log_info(self, text, notify=False):
        self.logs.append(text)

    def active_and_send_mouse_delta(self, dx, dy, *, activate=False, steps=1, delay=0.0):
        self.world.mouse(dx)
        return True

    def _patrol_waypoint_altitude(self, entry, index, position, *, brake=True):
        seconds = entry.get("altitude_seconds", 0.0) or 0.0
        if not seconds or index in self._patrol_altitude_done:
            return
        self._flight.release_all()
        self.altitude_calls.append((index, seconds, brake, tuple(position.as_tuple())))
        self.clock.sleep(abs(seconds))
        self._patrol_altitude_done.add(index)

    def _patrol_observe_with_retry(self, label, *, attempts=3, leave_map_open=False):
        self.clock.sleep(0.4)
        self.frames += 1
        position = Point(*self.world.position)
        self.anchors.append((label, position.as_tuple()))
        measurement = SimpleNamespace(position=position, captured_at=self.clock.perf_counter(),
                                      context=self._wasd_context, verified=True, frame_id=self.frames)
        return measurement, 1.0 * U


class FakeController:
    def __init__(self, heading):
        self.heading = heading
        self.speed = 29.7

    def safe_leg(self, a, b):
        return True

    def clearance(self, p):
        return 1e6


class FakeReader:
    """箭头读数直接取假世界的角色朝向（加确定性小误差），不看像素。"""

    def __init__(self, world):
        self.world = world

    def read_frame(self, frame):
        return ArrowReading(heading=self.world.heading % 360.0, score=0.9, margin=0.3, sigma_deg=2.0)


class FakeOdometry:
    def __init__(self, world, clock):
        self.world, self.clock = world, clock
        self.last = None

    def reset(self):
        self.last = None

    def update(self, frame, captured_at, *, predicted_velocity=None, moving_expected=False, predicted_sigma=None):
        if self.last is not None and captured_at - self.last < 0.25:
            return None
        self.last = captured_at
        return OdometryReading(captured_at=captured_at, dt=0.25, shift_px=(0.0, 0.0),
                               velocity=self.world.velocity, sigma=0.3 * U, peak=0.8, psr=12.0,
                               zero_excluded=False, accepted=True)


class FakeLocalizer:
    """绝对定位直接返回假世界位置（小地图走廊定位的理想替身）。"""

    def __init__(self, world):
        self.world = world
        self.calls = 0

    def locate(self, frame, captured_at, *, prior=None, search_radius=None):
        self.calls += 1
        return Fix(tuple(self.world.position), 1.0 * U, captured_at, inliers=20, second=2, matches=40,
                   keypoints=80, accepted=True, backend="sift")


def make_runner(route, *, heading_offset=40.0, config=None, strategy=HYBRID, out=None, matcher=None,
                world_heading=None, **overrides):
    start, nxt = route[0], route[1]
    bearing = math.degrees(math.atan2(nxt["y"] - start["y"], nxt["x"] - start["x"])) % 360.0
    heading = (bearing + heading_offset) % 360.0 if world_heading is None else world_heading
    world = World(start["x"], start["y"], heading)
    clock = FakeClock(world)
    task = FakeTask(world, clock, strategy=strategy, config=config, out=out)
    task._first_report["teleport"]["target"] = {"x": start["x"], "y": start["y"]}
    if matcher is not None:
        task._minimap_matcher = matcher
    controller = FakeController(heading)
    origin = SimpleNamespace(position=Point(start["x"], start["y"]))
    options = dict(clock=clock, localizer=FakeLocalizer(world), reader=FakeReader(world),
                   odometry=FakeOdometry(world, clock),
                   pipeline_factory=lambda: Pipeline(InlineWorker),
                   flight_status=lambda frame: "airborne", input_allowed=lambda t: True,
                   pointer_io=(lambda: [0, 0, 0], lambda values: True))
    if matcher is not None:
        options.pop("localizer")
    options.update(overrides)
    runner = AutopilotPatrolRunner(task, controller, route, origin, 2.0 * U, start_counter=0, **options)
    return runner, task, world, clock


def wp(point_id, x_m, y_m, **extra):
    return dict(point_id=point_id, x=x_m * U, y=y_m * U, **extra)


MAIN_ROUTE = [wp("tp", 0, 0), wp("a", 60, 0), wp("must", 60, 50, must_reach=True),
              wp("lift", 110, 50, altitude_seconds=3.0), wp("end", 150, 30)]


class RunnerLoopTests(unittest.TestCase):
    def test_full_route_completes_with_anchor_action_and_endpoint(self):
        runner, task, world, clock = make_runner(MAIN_ROUTE)
        result = runner.run()
        self.assertEqual(result["status"], "complete", runner.auto_report.get("events")[-10:])
        self.assertEqual(result["waypoints"], 5)
        self.assertEqual([p["point_id"] for p in result["passed"]], ["tp", "a", "must", "lift", "end"])
        kinds = {p["point_id"]: p["kind"] for p in result["passed"]}
        self.assertEqual(kinds["tp"], "tp_departure")
        self.assertEqual(kinds["must"], "bigmap_confirmed")
        self.assertEqual(kinds["end"], "minimap_endpoint_confirmed")
        self.assertEqual([(i, s, b) for i, s, b, _ in task.altitude_calls], [(3, 3.0, True)])
        self.assertGreaterEqual(len(task.anchors), 2)
        self.assertLessEqual(math.dist(world.position, (150 * U, 30 * U)), 12.0 * U)
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task._camera_navigation_active)
        self.assertGreater(result["pulses"], 0)
        self.assertEqual(task._patrol_run_pulses, result["pulses"])
        rep = runner.auto_report
        self.assertEqual(rep["status"], "complete")
        self.assertEqual(rep["stats"]["actions"], 1)
        self.assertTrue(rep["pipeline_stopped"])
        self.assertGreater(task._flight.count("pulse", "W", 0.12), 0)
        self.assertTrue(task.visits)
        self.assertEqual(task.frozen, [])
        json.dumps(task._first_report, allow_nan=False)

    def test_minimap_only_refuses_must_reach_without_bigmap(self):
        route = [wp("tp", 0, 0), wp("must", 50, 0, must_reach=True), wp("end", 90, 0)]
        runner, task, world, clock = make_runner(route, strategy="仅小地图")
        with self.assertRaisesRegex(NavigationError, "仅小地图模式无法完成必达点确认"):
            runner.run()
        self.assertEqual(task.anchors, [])
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task._camera_navigation_active)
        self.assertEqual(len(task.frozen), 1)
        self.assertTrue(task.frozen[0][0].startswith("NavigationError"))
        json.dumps(task._first_report, allow_nan=False)

    def test_exception_while_holding_w_releases_then_taps_w(self):
        route = [wp("tp", 0, 0), wp("far", 400, 0)]
        runner, task, world, clock = make_runner(route, heading_offset=0.0)

        def budget(t):
            hold = runner.est.heading.hold_since if runner.est is not None else None
            if hold is not None and clock.perf_counter() - hold > 2.0:
                raise NavigationError("预算用尽（测试）")
        task.on_budget = budget
        with self.assertRaisesRegex(NavigationError, "预算用尽"):
            runner.run()
        calls = task._flight.calls
        self.assertEqual(calls[-3:], [("release",), ("pulse", "W", 0.12), ("release",)])
        self.assertFalse(task._flight._held_keys)
        exits = [e for e in runner.auto_report["events"] if e["event"] == "exit_brake"]
        self.assertEqual(len(exits), 1)
        self.assertTrue(exits[0]["tapped"])
        self.assertEqual(task.frozen[0][0], "NavigationError: 预算用尽（测试）")

    def test_pulse_budget_returns_bounded_status(self):
        route = [wp("tp", 0, 0), wp("far", 400, 0)]
        runner, task, world, clock = make_runner(route, heading_offset=0.0)
        task._patrol_run_pulse_cap = 5
        result = runner.run()
        self.assertEqual(result["status"], "bounded camera movement budget reached")
        self.assertGreaterEqual(result["pulses"], 5)
        self.assertLessEqual(result["pulses"], 7)
        self.assertEqual(task._flight.calls[-3:], [("release",), ("pulse", "W", 0.12), ("release",)])
        self.assertFalse(task._flight._held_keys)
        self.assertEqual(task.frozen[0][0], "bounded camera movement budget reached")

    def test_two_negative_guard_frames_release_without_brake_and_stop(self):
        route = [wp("tp", 0, 0), wp("far", 400, 0)]
        runner, task, world, clock = make_runner(route, heading_offset=0.0)

        def budget(t):
            hold = runner.est.heading.hold_since if runner.est is not None else None
            if hold is not None and clock.perf_counter() - hold > 2.0 and not t.screens:
                t.screens = ["bigmap", "bigmap"]
                t.on_budget = None
        task.on_budget = budget
        with self.assertRaisesRegex(NavigationError, "守卫拒绝"):
            runner.run()
        self.assertEqual(task._flight.count("pulse"), 0)
        self.assertFalse(task._flight._held_keys)
        self.assertEqual(runner.auto_report["stats"]["guard_releases"], 1)

    def test_external_interruption_counts_held_time_then_stops(self):
        route = [wp("tp", 0, 0), wp("far", 400, 0)]
        runner, task, world, clock = make_runner(route, heading_offset=0.0)

        def budget(t):
            hold = runner.est.heading.hold_since if runner.est is not None else None
            if hold is not None and clock.perf_counter() - hold > 1.5 and t._flight._held_keys:
                t._flight.external_release("游戏窗口失焦")
        task.on_budget = budget
        with self.assertRaisesRegex(NavigationError, "输入被中断：游戏窗口失焦"):
            runner.run()
        held = runner.auto_report["held_seconds"]
        self.assertGreater(held, 1.4)
        self.assertLess(abs(runner.counter - held / runner.PULSE_WINDOW), 1.0)
        self.assertEqual(task._flight.count("pulse"), 0)
        self.assertFalse(task._flight._held_keys)

    def test_scheme_switch_mid_route_stops(self):
        route = [wp("tp", 0, 0), wp("far", 400, 0)]
        runner, task, world, clock = make_runner(route, heading_offset=0.0)

        def budget(t):
            if clock.perf_counter() - runner._started_at > 3.0:
                t.config[SCHEME_CONFIG_KEY] = SCHEME_A
        task.on_budget = budget
        with self.assertRaisesRegex(NavigationError, "镜头导航方案已变更"):
            runner.run()
        self.assertFalse(task._flight._held_keys)

    def test_recorder_writes_trace_under_first_out(self):
        route = [wp("tp", 0, 0), wp("end", 40, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            runner, task, world, clock = make_runner(route, heading_offset=0.0, out=Path(tmp))
            task.frame_shape = (1080, 1920, 3)
            result = runner.run()
            self.assertEqual(result["status"], "complete")
            directory = Path(tmp) / "autopilot" / "route_T1_1"
            rows = [json.loads(line) for line in (directory / "trace.jsonl").read_text("utf-8").splitlines()]
            types = {row["type"] for row in rows}
            self.assertTrue({"meta", "tick", "event", "img"} <= types)
            self.assertTrue(any(r.get("event") == "passed" for r in rows if r["type"] == "event"))
            self.assertTrue(list(directory.glob("roi_*.jpg")))
            summary = runner.auto_report["recorder"]
            self.assertTrue(summary["closed"])
            self.assertEqual(summary["errors"], 0)


class RunnerConstructionTests(unittest.TestCase):
    ROUTE = [wp("tp", 0, 0), wp("end", 40, 0)]

    def assertRefused(self, pattern, **kwargs):
        with self.assertRaisesRegex(NavigationError, pattern):
            make_runner(kwargs.pop("route", self.ROUTE), **kwargs)

    def test_refuses_unsupported_setups_before_any_input(self):
        self.assertRefused("仅大地图", strategy="仅大地图")
        self.assertRefused("未知的镜头导航方案", config={SCHEME_CONFIG_KEY: SCHEME_A})
        self.assertRefused("未知的镜头导航方案", config={SCHEME_CONFIG_KEY: "乱写"})
        self.assertRefused("必须是布尔值", config={"停键点按S刹车": "true"})
        self.assertRefused("必须是有限数值", config={"刹车点按时长(秒)": float("nan")})
        self.assertRefused("升降动作无效", route=[wp("tp", 0, 0), wp("end", 40, 0, altitude_seconds=99)])
        runner, task, _, _ = make_runner([wp('tp', 0, 0), wp('a', 20, 0), wp('g', 40, 0, ground_arrival=True)])
        self.assertTrue(runner.mixed_ground)
        self.assertTrue(runner.waypoints[1].has_action)
        self.assertEqual(task._flight.calls, [])

    def test_empty_route_and_missing_matcher_are_refused(self):
        world = World()
        clock = FakeClock(world)
        task = FakeTask(world, clock)
        origin = SimpleNamespace(position=Point(0.0, 0.0))
        with self.assertRaisesRegex(NavigationError, "航线为空"):
            AutopilotPatrolRunner(task, FakeController(0.0), [], origin, U, start_counter=0, clock=clock)
        with self.assertRaisesRegex(NavigationError, "缺少本航线的小地图走廊"):
            AutopilotPatrolRunner(task, FakeController(0.0), self.ROUTE, origin, U, start_counter=0, clock=clock)
        self.assertEqual(task._flight.calls, [])

    def test_refuses_fixed_camera_settings_and_forward_opt_in(self):
        runner, task, world, clock = make_runner(self.ROUTE)
        task._patrol_control_settings = dict(mode="固定镜头 WASD")
        with self.assertRaisesRegex(NavigationError, "转镜头"):
            AutopilotPatrolRunner(task, FakeController(0.0), self.ROUTE, SimpleNamespace(position=Point(0, 0)),
                                  U, start_counter=0, clock=clock, localizer=FakeLocalizer(world))
        task._patrol_control_settings = dict(mode=CAMERA, pixels_per_degree=15.0)
        task._flight._forward_opt_in = True
        with self.assertRaisesRegex(NavigationError, "W 授权模式"):
            AutopilotPatrolRunner(task, FakeController(0.0), self.ROUTE, SimpleNamespace(position=Point(0, 0)),
                                  U, start_counter=0, clock=clock, localizer=FakeLocalizer(world))
        self.assertEqual(task._flight.calls, [])


class FakeMatcher:
    """``MinimapLocalMatcher`` 的走廊接口替身（随机纹理）。"""

    _base_shape = None

    def __init__(self):
        self.corridor_crop_bgr = np.random.default_rng(3).integers(0, 255, (300, 300, 3), dtype=np.uint8)
        self.corridor_crop_rect_base_px = (0, 0, 300, 300)

    def corridor_crop_affine(self):
        return 92.8 / (60.0 * U), -100.0, 100.0


class SchemeSelectionTests(unittest.TestCase):
    ROUTE = [wp("tp", 0, 0), wp("end", 40, 0)]

    def test_scheme_c_fails_in_constructor_before_any_input(self):
        with self.assertRaisesRegex(NavigationError, "方案 B（LoFTR）"):
            make_runner(self.ROUTE, config={SCHEME_CONFIG_KEY: SCHEME_C}, matcher=FakeMatcher())

    def test_scheme_b_builds_sift_corridor_localizer_from_matcher(self):
        runner, task, world, clock = make_runner(self.ROUTE, matcher=FakeMatcher())
        self.assertEqual(type(runner.localizer).__name__, "SiftCorridorLocalizer")
        self.assertEqual(runner.auto_report["backend"], "sift")
        self.assertEqual(task._first_report["navigation_scheme"], SCHEME_B)
        self.assertEqual(task._flight.calls, [])

    def dispatch(self, scheme):
        from src.tasks.onetime import special_kibo_scan_task as module
        fake = SimpleNamespace(config={} if scheme is None else {SCHEME_CONFIG_KEY: scheme},
                               _patrol_control_settings=dict(mode=module.PATROL_CONTROL_CAMERA),
                               _patrol_strategy_config=lambda: {"strategy": HYBRID})
        calls = []
        with mock.patch("src.autopilot.runner.follow_autopilot_route",
                        lambda *a, **k: calls.append("B") or {"status": "B"}), \
                mock.patch("src.map.camera_patrol.follow_camera_route",
                           lambda *a, **k: calls.append("A") or {"status": "A"}):
            result = module.SpecialKiboScanTask._patrol_follow_route(fake, None, None, [], None, 0.0,
                                                                     start_counter=0)
        return result["status"], calls

    def test_task_dispatches_camera_mode_by_scheme(self):
        self.assertEqual(self.dispatch(None), ("B", ["B"]))  # 缺省选择旧内部 B，即新版推荐 A。
        self.assertEqual(self.dispatch(SCHEME_A), ("A", ["A"]))
        self.assertEqual(self.dispatch(SCHEME_B), ("B", ["B"]))
        self.assertEqual(self.dispatch(SCHEME_C), ("B", ["B"]))


class ActuatorTests(unittest.TestCase):
    def make(self, *, strict=True, allowed=True, saved=(6, 10, 1), send=None, **kwargs):
        world = World()
        clock = FakeClock(world)
        flight = FakeFlight(world, clock)
        state = SimpleNamespace(strict=strict, allowed=allowed, writes=[], sent=[])

        def default_send(dx, dy, **_):
            state.sent.append(dx)
            return True
        task = SimpleNamespace(active_and_send_mouse_delta=send or default_send)
        act = Actuator(task, flight, lambda: True, strict=lambda: state.strict, clock=clock,
                       pointer_io=(lambda: list(saved), lambda v: state.writes.append(list(v)) or True),
                       input_allowed=lambda t: state.allowed, **kwargs)
        return act, flight, state

    def test_hold_needs_strict_guard_and_input_gate(self):
        act, flight, state = self.make(strict=False)
        self.assertFalse(act.hold(0.0))
        state.strict, state.allowed = True, False
        self.assertFalse(act.hold(0.1))
        self.assertEqual(act.stats["denied"], 2)
        self.assertEqual(flight.calls, [])
        state.allowed = True
        self.assertTrue(act.hold(0.2))
        self.assertEqual(flight.calls, [("start", "W")])

    def test_refresh_is_rate_limited_and_deferred_on_stale_guard(self):
        act, flight, state = self.make()
        act.hold(0.0)
        act.hold(0.2)
        self.assertEqual(flight.count("refresh"), 0)
        act.hold(0.5)
        self.assertEqual(flight.count("refresh"), 1)
        state.strict = False
        self.assertTrue(act.hold(1.2))
        self.assertEqual(flight.count("refresh"), 1)
        self.assertEqual(act.stats["refresh_deferred"], 1)

    def test_refused_start_and_cancelled_controller_raise(self):
        act, flight, state = self.make()
        flight.start_ok = False
        with self.assertRaisesRegex(ActuatorError, "W 派发未确认"):
            act.hold(0.0)
        act, flight, state = self.make()
        flight._cancel.set()
        with self.assertRaisesRegex(ActuatorError, "已取消"):
            act.hold(0.0)
        with self.assertRaisesRegex(ActuatorError, "已取消"):
            act.yaw(10)

    def test_yaw_zeroes_pointer_acceleration_temporarily_and_inverts(self):
        act, flight, state = self.make()
        self.assertTrue(act.yaw(40))
        self.assertEqual(state.writes, [[0, 0, 0], [6, 10, 1]])
        self.assertEqual(state.sent, [40])
        act, flight, state = self.make(invert=True, saved=(0, 0, 0))
        self.assertTrue(act.yaw(40))
        self.assertEqual(state.writes, [])
        self.assertEqual(state.sent, [-40])

    def test_yaw_restores_acceleration_when_send_fails(self):
        def boom(dx, dy, **_):
            raise RuntimeError("send failed")
        act, flight, state = self.make(send=boom)
        with self.assertRaises(RuntimeError):
            act.yaw(10)
        self.assertEqual(state.writes, [[0, 0, 0], [6, 10, 1]])
        act, flight, state = self.make(send=lambda dx, dy, **_: False)
        with self.assertRaisesRegex(ActuatorError, "派发失败"):
            act.yaw(10)
        self.assertEqual(state.writes[-1], [6, 10, 1])

    def test_yaw_denied_or_bounded(self):
        act, flight, state = self.make(strict=False)
        self.assertFalse(act.yaw(30))
        self.assertEqual(state.sent, [])
        self.assertTrue(act.yaw(0))
        with self.assertRaisesRegex(ActuatorError, "上限"):
            act.yaw(5000)

    def test_brake_only_taps_w_with_fresh_guard(self):
        act, flight, state = self.make(strict=False)
        self.assertFalse(act.brake())
        self.assertEqual(flight.count("pulse"), 0)
        self.assertEqual(act.stats["brakes_skipped"], 1)
        state.strict = True
        self.assertTrue(act.brake())
        self.assertEqual([c for c in flight.calls if c[0] == "pulse"], [("pulse", "W", 0.12)])
        flight.pulse_ok = False
        with self.assertRaisesRegex(ActuatorError, "刹车被中断"):
            act.brake()


def wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


class PipelineTests(unittest.TestCase):
    def test_latest_worker_keeps_newest_job_and_reraises_errors(self):
        worker = LatestWorker("t")
        self.addCleanup(worker.stop, 1.0)
        gate, started = threading.Event(), threading.Event()

        def slow(value):
            started.set()
            gate.wait(2.0)
            return value
        self.assertTrue(worker.submit(slow, 1))
        self.assertTrue(started.wait(2.0))
        worker.submit(lambda v: v, 2)
        worker.submit(lambda v: v, 3)
        self.assertEqual(worker.dropped, 1)
        gate.set()
        self.assertTrue(wait_for(lambda: worker.completed == 2 and worker.idle))
        self.assertEqual(worker.take(), 3)
        self.assertIsNone(worker.take())

        def bad():
            raise ValueError("boom")
        worker.submit(bad)
        self.assertTrue(wait_for(lambda: worker.idle))
        with self.assertRaises(ValueError):
            worker.take()
        self.assertTrue(worker.quiesce(1.0))
        self.assertFalse(worker.submit(lambda: 1))
        worker.resume()
        self.assertTrue(worker.submit(lambda: 1))

    def test_stop_reports_a_stuck_worker(self):
        worker = LatestWorker("stuck")
        gate, started = threading.Event(), threading.Event()
        worker.submit(lambda: (started.set(), gate.wait(5.0)))
        self.assertTrue(started.wait(2.0))
        self.assertFalse(worker.stop(0.05))
        gate.set()
        self.assertTrue(worker.stop(2.0))

    def test_inline_worker_matches_the_contract_synchronously(self):
        worker = InlineWorker("inline")
        self.assertTrue(worker.submit(lambda v: v * 2, 21))
        self.assertEqual(worker.take(), 42)
        self.assertIsNone(worker.take())
        worker.submit(lambda: 1 / 0)
        with self.assertRaises(ZeroDivisionError):
            worker.take()
        self.assertTrue(worker.quiesce())
        self.assertFalse(worker.submit(lambda: 1))
        worker.resume()
        self.assertTrue(worker.submit(lambda: 1))
        self.assertTrue(Pipeline(InlineWorker).stop())

    def test_guard_state_strict_and_lenient(self):
        clock = FakeClock()
        guard = GuardState(clock=clock)
        self.assertFalse(guard.fresh_positive())
        guard.update(clock.t, "world", "airborne")
        self.assertTrue(guard.fresh_positive())
        clock.t += 0.7
        self.assertFalse(guard.fresh_positive())
        self.assertTrue(guard.lenient())
        guard.update(clock.t, "bigmap", "airborne")
        self.assertFalse(guard.fresh_positive())
        self.assertTrue(guard.lenient())
        guard.update(clock.t - 1.0, "bigmap", "airborne")
        self.assertEqual(guard.verdict().negatives, 1)
        clock.t += 0.1
        guard.update(clock.t, "bigmap", "airborne")
        self.assertFalse(guard.lenient())
        self.assertEqual(guard.verdict().negatives, 2)
        clock.t += 0.1
        guard.update(clock.t, "world", "grounded")
        self.assertFalse(guard.lenient())
        clock.t += 0.1
        guard.update(clock.t, "world", "airborne")
        self.assertTrue(guard.fresh_positive())
        guard.reset()
        self.assertFalse(guard.lenient())


class RecorderTests(unittest.TestCase):
    def test_jsonable_drops_non_finite_and_numpy(self):
        fix = Fix((1.0, float("nan")), math.inf, 2.0)
        value = jsonable(dict(a=float("nan"), b=np.float32(1.5), c=np.arange(3), d=(1, float("inf")),
                              e=fix, f={1: np.int64(4)}))
        text = json.dumps(value, allow_nan=False)
        self.assertEqual(value["a"], None)
        self.assertEqual(value["c"], [0, 1, 2])
        self.assertEqual(value["d"], [1, None])
        self.assertEqual(value["f"], {"1": 4})
        self.assertIn("captured_at", text)

    def test_writes_trace_and_throttled_minimap_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(Path(tmp) / "r", image_interval=0.4, image_cap=2)
            rec.meta(route_id="x")
            rec.tick(dict(t=1.0, x=float("nan")))
            rec.event(dict(event="passed", at=1.0))
            frame = np.zeros((1080, 1920, 3), np.uint8)
            self.assertTrue(rec.image(frame, 1.0))
            self.assertFalse(rec.image(frame, 1.2))
            self.assertTrue(rec.image(frame, 1.5))
            self.assertFalse(rec.image(frame, 3.0))
            self.assertFalse(rec.image(np.zeros((8, 8), np.uint8), 9.0))
            rec.close()
            self.assertFalse(rec.tick(dict(t=2.0)))
            rows = [json.loads(line) for line in (Path(tmp) / "r" / "trace.jsonl").read_text("utf-8").splitlines()]
            self.assertEqual([r["type"] for r in rows], ["meta", "tick", "event", "img", "img"])
            self.assertIsNone(rows[1]["x"])
            self.assertEqual(len(list((Path(tmp) / "r").glob("roi_*.jpg"))), 2)
            self.assertEqual((rec.stats["errors"], rec.stats["dropped"]), (0, 0))

    def test_full_queue_drops_instead_of_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(Path(tmp) / "q", queue_size=2)
            gate = threading.Event()
            original = rec._write_line
            rec._write_line = lambda row: (gate.wait(2.0), original(row))
            self.assertTrue(rec.tick(dict(t=0)))
            self.assertTrue(wait_for(lambda: rec._queue.empty()))
            self.assertTrue(rec.tick(dict(t=1)))
            self.assertTrue(rec.tick(dict(t=2)))
            self.assertFalse(rec.tick(dict(t=3)))
            self.assertEqual(rec.stats["dropped"], 1)
            gate.set()
            rec.close()
            self.assertEqual(rec.stats["lines"], 3)


class HoldInPlaceTests(unittest.TestCase):
    def test_vertical_action_keeps_xy_and_fix_age(self):
        def coasting():
            est = NavEstimator(EstimatorConfig(units=U, speed=29.7), (10.0, 20.0), 1.0 * U, 0.0,
                               camera_yaw=0.0, camera_sigma=2.0)
            est.pos.observe_velocity((1.0, 0.0), 0.3 * U, 0.5)
            est.advance(1.0)
            return est
        est = coasting()
        before = est.state(1.0)
        fixes = len(est.recent_fixes)
        est.hold_in_place(1.0, 8.0)
        after = est.state(8.0)
        self.assertLess(math.dist(after.position, before.position), 1e-6)
        self.assertEqual(after.speed, 0.0)
        self.assertEqual(after.last_fix_at, before.last_fix_at)
        self.assertEqual(len(est.recent_fixes), fixes)
        self.assertLess(after.position_sigma, before.position_sigma + 1.0 * U)
        drifting = coasting()
        drifting.advance(8.0)
        self.assertGreater(drifting.state(8.0).position_sigma, 2.0 * after.position_sigma)
        self.assertTrue(any(e["event"] == "hold_in_place" for e in est.drain_events()))


if __name__ == "__main__":
    unittest.main()
