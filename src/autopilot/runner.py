"""SIFT/LoFTR runner（显示方案 A/B）：把感知/估计/决策层接到任务对象上，约 12Hz 闭环。

入口 ``follow_autopilot_route`` 与旧版 ``follow_camera_route`` 同签名、同返回值
（``status/pulses/passed/waypoints``），只通过任务对象既有方法与 FlightController 公开 API
交互，不调用旧版导航代码。线程分工见 ``pipeline``：主线程取帧/控制，慢线程判界面与
HUD（守卫缓存），定位线程做走廊定位。阻塞动作（开大地图、升降）前先 ``quiesce`` 两个后台线程。
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

from src.interaction.flight import game_input_allowed
from src.map.geometry import Point
from src.map.patrol_routes import consume_departure
from src.map.patrol_recovery import FailureCode, RouteExecutionFailure
from src.map.wasd_navigation import NavigationError

from . import (SCHEME_B, SCHEME_C, SCHEME_DEFAULT, SCHEME_LEGACY, SCHEME_CONFIG_KEY,
               SCHEME_LABEL_VERSION, scheme_id, scheme_label, scheme_letter, TWO_STAGE_CONFIG_KEY,
               RECOVERY_CONFIG_KEY, CAMERA_COURSE_CONFIG_KEY, PIVOT_TAP_SCALE_CONFIG_KEY,
               MINIMAP_MASK_CONFIG_KEY, config_label)
from .actuator import Actuator, ActuatorError
from .arrow import ArrowReader
from .brain import Brain, BrainConfig, Waypoint
from .estimator import EstimatorConfig, NavEstimator
from .geometry import crop_minimap, minimap_px_per_unit, unit
from .guidance import GuidanceConfig, project
from .localizer import CorridorImage, Fix, LocalizerUnavailable, create_localizer, loftr_status
from .odometry import MinimapOdometry
from .pipeline import GuardState, LatestWorker, Pipeline
from .recorder import Recorder, jsonable
from .two_stage_candidate import TwoStageBrain, TwoStageConfig
from .predictive_recovery import PredictiveRecoveryBrain, PredictiveRecoveryConfig
from .settled_course import SettledCourseBrain, SettledCourseConfig

IMPLEMENTATION = "autopilot-b3-endpoint-margin"

_FREEZE_SIDE = 40
_FREEZE_YS, _FREEZE_XS = np.mgrid[:_FREEZE_SIDE, :_FREEZE_SIDE].astype(np.float32)
_FREEZE_DIST = np.hypot(_FREEZE_XS - (_FREEZE_SIDE - 1) / 2.0, _FREEZE_YS - (_FREEZE_SIDE - 1) / 2.0)
_FREEZE_MASK = (_FREEZE_DIST >= 8.5) & (_FREEZE_DIST <= 18.8)
_FREEZE_N = int(_FREEZE_MASK.sum())


def _minimap_freeze_vec(frame, *, roi=None):
    """提取小地图外环（避开中心箭头与视野扇形）零均值归一化灰度向量，供撞墙静止兜底检测。"""
    if roi is None:
        roi = crop_minimap(frame, 80)
    if roi is None:
        return None
    small = cv2.resize(roi.image, (_FREEZE_SIDE, _FREEZE_SIDE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    v = gray[_FREEZE_MASK].astype(np.float32)
    v -= float(v.mean())
    norm = float(np.linalg.norm(v))
    if norm < 4.0 * math.sqrt(_FREEZE_N):
        return None
    return v / norm
TWO_STAGE_IMPLEMENTATION = "autopilot-b4-two-stage-trial"
RECOVERY_IMPLEMENTATION = "autopilot-b5-predictive-recovery-trial"
CAMERA_COURSE_IMPLEMENTATION = "autopilot-b6-camera-course-sync"
SETTLED_COURSE_IMPLEMENTATION = "autopilot-b7-settled-course"
BACKENDS = {SCHEME_B: "sift", SCHEME_C: "loftr"}
PHASES = {"align": "对准镜头", "pivot": "原地转身", "cruise": "持 W 巡航", "stopping": "松键刹停",
          "stopped": "停稳判定", "anchor": "大地图重锚", "action": "航点动作", "skip": "跳过航点",
          "done": "完成", "failed": "失败"}
REASONS = {"lost": "定位丢失", "stall": "长时间无进展", "stuck": "持 W 但小地图不动（疑似撞墙）",
           "blind_window_ended": "短时续航未重获可信定位",
           "envelope_uncertainty": "贴边且定位误差过大", "skip_fallback": "跳过后重锚",
           "must_reach_confirmation": "必达点确认", "route_end_confirmation": "终点确认"}
QUIET_EVENTS = {"camera_update_rejected", "fix_rejected", "turn_rate_sample"}


def _number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise NavigationError(f"{name} 必须是有限数值")
    return min(high, max(low, float(value)))


def _flag(task, key, default):
    value = task.config.get(key, default)
    if type(value) is not bool:
        raise NavigationError(f"{config_label(key)} 必须是布尔值")
    return value


@dataclass(frozen=True)
class _EndpointToken:
    """提交时冻结的终点停稳代次；恢复/重启 W/速度回弹均使旧结果失效。"""

    cursor: int
    stopped_at: float
    deadline: float
    hold_epoch: int
    generation: int


@dataclass(frozen=True)
class _EndpointFixResult:
    """仅终点补搜路径使用；普通定位 worker 继续返回原有 Fix。"""

    token: _EndpointToken
    captured_at: float
    fix: Fix
    global_attempted: bool
    retry_reserved: bool
    local_reason: str
    reason: str


@dataclass(frozen=True)
class _DiscoveryFixResult:
    """发现旁路重用定位工作器，结果不注入导航估计。"""

    fix: Fix
    source: dict


class AutopilotPatrolRunner:
    SUPPORTED_SCHEMES = (SCHEME_B, SCHEME_C)
    SCHEME_BACKENDS = BACKENDS
    CONTROL_SCHEMES = (SCHEME_B,)
    TICK = 1.0 / 12.0
    FIX_INTERVAL = 0.2
    PUBLISH_INTERVAL = 0.35
    VISIT_FLUSH_SECONDS = 3.0
    BUDGET_INTERVAL = 0.15
    PULSE_WINDOW = 0.35
    GUARD_STALE_RELEASE = 1.55
    GUARD_STALE_ABORT = 2.0
    STARTUP_GRACE = 4.0
    FRAME_MISS_RELEASE = 0.5
    FRAME_MISS_ABORT = 2.5
    MAX_REANCHORS = 12
    MAX_ENVELOPE_ANCHORS = 2
    NO_W_SECONDS = 300.0
    PREPARE_SECONDS = 3.0
    MAX_EVENTS = 1500
    STUCK_HOLD_S = 2.0
    STUCK_WINDOW_S = 1.8
    STUCK_MIN_SPAN_S = 1.2
    STUCK_MOVED_M = 2.0
    STUCK_EXPECTED_M = 8.0
    LEG_LOOKAHEAD_M = 25.0
    ANCHORED_ERROR_M = 8.0
    ENDPOINT_GLOBAL_LIMIT = 3

    def __init__(self, task, controller, route, origin, error, *, start_counter, clock=None,
                 localizer=None, reader=None, odometry=None, pipeline_factory=None,
                 recorder_factory=None, flight_status=None, input_allowed=None, pointer_io=None):
        self.task, self.controller = task, controller
        self.route = [dict(entry) for entry in route]
        for entry in self.route:
            actions = entry.get('actions', ())
            if (entry.get('_actions_version') == 1 and len(actions) == 1
                    and actions[0]['kind'] in ('ascend', 'descend')):
                action = actions[0]
                entry['altitude_seconds'] = action['seconds'] * (1 if action['kind'] == 'ascend' else -1)
                entry['altitude_mode'] = action.get('mode')
                entry['_single_vertical_action'] = action['id']
        self.flight = task._flight
        self.clock = clock or time
        self.scheme = task.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT)
        if self.scheme not in self.SUPPORTED_SCHEMES:
            raise NavigationError(f"Autopilot runner 收到未知的镜头导航方案：{scheme_label(self.scheme)}")
        self.scheme_label = scheme_label(self.scheme)
        self.scheme_letter = scheme_letter(self.scheme)
        self.backend = self.SCHEME_BACKENDS[self.scheme]
        self.initial_counter = self.counter = int(start_counter)
        self.route_cap = min(int(task._patrol_route_pulse_cap), int(task._patrol_run_pulse_cap))
        self.strategy = task._patrol_strategy_config()["strategy"]
        if self.strategy == "仅大地图":
            raise NavigationError(f"{self.scheme_label} 需要小地图定位；仅大地图请使用固定镜头 WASD 或{scheme_label(SCHEME_LEGACY)}")
        if not self.route:
            raise NavigationError(f"{self.scheme_label} 航线为空")
        self.leading_ground = 0
        while (1 + self.leading_ground < len(self.route)
               and self.route[1 + self.leading_ground].get("ground_arrival")):
            self.leading_ground += 1
        if self.route[0].get("ground_arrival"):
            # 首点为传送起点没有入段，忽略该标记继续执行后续陆行/刷怪航段
            self.task.log_info("首点为传送起点无入段，已自动忽略首点陆行标记")
        self.mixed_ground = any(p.get('ground_arrival') for p in self.route[1 + self.leading_ground:])
        matcher = getattr(task, "_minimap_matcher", None)
        if matcher is None and localizer is None:
            raise NavigationError(f"{self.scheme_label} 缺少本航线的小地图走廊（匹配器构造失败），未发送任何移动")
        self.brake_enabled = _flag(task, "停键点按S刹车", True)
        self.minimap_endpoint = _flag(task, "终点允许小地图确认", True)
        self.arc_enabled = _flag(task, "镜头弧线过点", True)
        self.estimate_ppd = _flag(task, "镜头灵敏度在线标定", True)
        self.icon_mask_enabled = _flag(task, MINIMAP_MASK_CONFIG_KEY, False)
        self.two_stage_enabled = self.scheme in self.CONTROL_SCHEMES and _flag(task, TWO_STAGE_CONFIG_KEY, False)
        self.recovery_enabled = self.scheme in self.CONTROL_SCHEMES and _flag(task, RECOVERY_CONFIG_KEY, False)
        self.camera_course_enabled = self.scheme in self.CONTROL_SCHEMES and _flag(task, CAMERA_COURSE_CONFIG_KEY, False)
        # 短W/S停稳转身保留离线候选，不再由镜头纠正开关隐式启用。
        self.settled_course_enabled = False
        self.pivot_tap_scale = 1.
        if self.settled_course_enabled:
            scale = task.config.get(PIVOT_TAP_SCALE_CONFIG_KEY, 1.)
            if (isinstance(scale, bool) or not isinstance(scale, (int, float))
                    or not math.isfinite(scale) or not .60 <= scale <= 1.60):
                raise NavigationError(f"{config_label(PIVOT_TAP_SCALE_CONFIG_KEY)}必须为0.60到1.60之间的有限数值")
            self.pivot_tap_scale = float(scale)
        if self.two_stage_enabled and not self.brake_enabled:
            raise NavigationError(f"{config_label(TWO_STAGE_CONFIG_KEY)}需要开启停键点按S刹车")
        if self.recovery_enabled and not self.brake_enabled:
            raise NavigationError(f"{config_label(RECOVERY_CONFIG_KEY)}需要开启停键点按S刹车")
        if (self.recovery_enabled or self.settled_course_enabled) and not callable(getattr(self.flight, "drain_direction_motion", None)):
            raise NavigationError("A转身与恢复试用需要实际持键区间回执，请更新源码后重启")
        self.brake_seconds = _number(task.config.get("刹车点按时长(秒)", 0.12), "刹车点按时长(秒)", 0.05, 0.3)
        self.settings = dict(getattr(task, "_patrol_control_settings", None) or task._patrol_control_config())
        if "pixels_per_degree" not in self.settings:
            raise NavigationError(f"{self.scheme_label} 只用于“转镜头 + W”控制方式")
        if getattr(self.flight, "_forward_opt_in", False):
            raise NavigationError(f"控制器已进入 W 授权模式（标定工具），{self.scheme_label} 不与之混用；请重新启动任务")
        self.units = U = float(task._patrol_units)
        panel = task._first_report.get("speed_source", {}).get("value", task.config.get("飞行速度(单位)", 900))
        panel = _number(panel, "飞行速度(单位)", 1.0, 9999.0)
        self.panel_speed = float(panel)
        prior = getattr(task, "_camera_speed_prior", None)
        speed = float(prior(panel)) if callable(prior) else float(controller.speed)
        if not math.isfinite(speed) or speed <= 0:
            raise NavigationError(f"{self.scheme_label} 速度先验无效")
        self._base_speed = float(speed)
        init_ratio = getattr(task, '_patrol_satiety_speed_ratio', 1.0)
        try:
            init_ratio = max(0.5, min(1.0, float(init_ratio)))
        except (TypeError, ValueError):
            init_ratio = 1.0
        self._satiety_ratio = init_ratio
        self.speed = self._base_speed * init_ratio
        ppd = _number(self.settings["pixels_per_degree"], "镜头转向灵敏度(像素/度)", 0.1, 50.0)
        user_max = int(_number(self.settings.get("max_pixels", 360), "镜头单次转向上限(像素)", 5, 2000))
        self.invert = bool(self.settings.get("invert", False))
        config_type = (SettledCourseConfig if self.settled_course_enabled else
                       PredictiveRecoveryConfig if self.recovery_enabled else
                       TwoStageConfig if self.two_stage_enabled else BrainConfig)
        self.bcfg = config_type(units=U, cruise_speed=speed, align_max_pixels=min(600, user_max),
                                cruise_max_pixels=min(300, user_max), brake_enabled=self.brake_enabled,
                                minimap_endpoint=self.minimap_endpoint, arc_enabled=self.arc_enabled)
        if self.settled_course_enabled:
            self.bcfg.pivot_tap_scale = self.pivot_tap_scale
        if self.recovery_enabled:
            self.bcfg.response_path_enabled = self.two_stage_enabled
            self.bcfg.local_recovery_enabled = True
            self.bcfg.monitor_all_legs = True
        elif self.two_stage_enabled:
            self.bcfg.two_stage_enabled = True
        self.gcfg = GuidanceConfig(units=U, brake_s=self.brake_seconds)
        self.ecfg = EstimatorConfig(units=U, speed=speed, pixels_per_degree=ppd, estimate_ppd=self.estimate_ppd,
                                    brake_window=self.brake_seconds + 0.06,
                                    camera_course_sync=self.camera_course_enabled)
        self.waypoints = []
        for i, entry in enumerate(self.route):
            seconds = entry.get("altitude_seconds", 0.0) or 0.0
            if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                    or not math.isfinite(seconds) or abs(seconds) > 15):
                raise NavigationError("航点升降动作无效")
            must = bool(entry.get("must_reach"))
            radius = task._patrol_must_reach_radius() if must else task._patrol_waypoint_radius(entry)
            self.waypoints.append(Waypoint(float(entry["x"]), float(entry["y"]), float(radius), must_reach=must,
                                           has_action=bool(seconds or entry.get('actions') or (
                                               i + 1 < len(self.route) and self.route[i + 1].get('ground_arrival'))),
                                           point_id=str(entry.get("point_id") or f"wp-{i + 1}"),
                                           final=i == len(self.route) - 1))
        if self.backend == "loftr":
            self.loftr = loftr_status()
        else:
            self.loftr = None
        if localizer is None:
            try:
                corridor = CorridorImage.from_matcher(matcher, self._base_image(task, matcher))
                options = {"icon_mask_enabled": self.icon_mask_enabled} if self.backend == "sift" else {}
                selected = getattr(self, 'experiment_selection', {})
                if self.backend == 'sift' and selected.get('scale_retry') == 'guarded':
                    options['scale_retry_mode'] = 'guarded'
                localizer = create_localizer(self.backend, corridor, **options)
            except LocalizerUnavailable as exc:
                raise NavigationError(str(exc)) from None
        self.localizer = localizer
        self._query_mask_diagnostics = None
        try:
            # 精灵素材随程序打包（与 src/image/arrow_heading.py 同一位置），不在用户数据目录下。
            self.reader = reader or ArrowReader()
        except (FileNotFoundError, RuntimeError) as exc:
            raise NavigationError(f"{self.scheme_label} 箭头素材不可用：{exc}") from None
        px_per_unit = (matcher.corridor_crop_affine()[0] if matcher is not None
                       else minimap_px_per_unit(U, getattr(task, "_patrol_minimap_radius_m", 60.0)))
        self.odometry = odometry or MinimapOdometry(px_per_unit)
        self._pipeline_factory = pipeline_factory or (lambda: Pipeline(LatestWorker))
        self._recorder_factory = recorder_factory
        self._flight_status = flight_status or self._default_flight_status
        self._input_allowed = input_allowed
        self._pointer_io = pointer_io
        heading = getattr(controller, "heading", None)
        if isinstance(heading, bool) or not isinstance(heading, (int, float)) or not math.isfinite(heading):
            raise NavigationError(f"{self.scheme_label} 需要 TP 落地朝向作为镜头先验")
        self.initial_heading = float(heading) % 360.0
        self.origin = origin
        self.origin_error = float(error)
        self._context = task._wasd_context
        self.cursor = 0
        self.passed = []
        self.est = self.brain = self.pipeline = self.guard = self.act = self.recorder = None
        self._started_at = self.clock.perf_counter()
        self._motion_clock_offset = None
        if self.recovery_enabled or self.settled_course_enabled:
            before = self.clock.perf_counter()
            monotonic = self.clock.monotonic()
            after = self.clock.perf_counter()
            if after-before > .05:
                raise NavigationError("A预测偏航恢复无法确认动作与观测的时间映射")
            self._motion_clock_offset = (before+after)*.5-monotonic
        self._tick_index = 0
        self._last_budget_at = -math.inf
        self._last_publish_at = -math.inf
        self._visit_path, self._visit_uncertainty, self._visit_flushed_at = [], 0.0, None
        self._held_accum = 0.0
        self._held_total = 0.0
        self._last_fix_submit = -math.inf
        self._endpoint_generation = 0
        self._endpoint_token = self._endpoint_cancel = self._endpoint_pending = None
        self._endpoint_episode = None
        self._endpoint_reserved = 0
        self._endpoint_stamps = set()
        self._endpoint_suspended = False
        self._raw_fixes = deque(maxlen=32)
        self._minimap_freeze_buf = deque(maxlen=48)
        self._last_discovery_capture_stamp = -math.inf
        self._last_discovery_sample_stamp = -math.inf
        self._discovery_fix_lock = threading.Lock()
        self._discovery_fix_pending = None
        self._discovery_fix_stamps = deque(maxlen=16)
        self._world_range_probe = None
        self._frame_stamp = 0.0
        self._last_frame_at = self._started_at
        self._resumed_at = self._started_at
        self._grace = self.STARTUP_GRACE
        self._guard_ok_at = -math.inf
        self._guard_seen = False
        self._reanchors = 0
        self._envelope_anchors = 0
        self._envelope_cursor = None
        self._brain_passed_seen = 0
        self._stage = None
        self._tick_arrow = None
        self._tick_fix = None
        self._errors_logged = set()
        self.report = task._first_report
        self.auto_report = dict(
            route_id=str(getattr(task, "_patrol_active_route_id", "") or ""), scheme=self.scheme,
            scheme_id=scheme_id(self.scheme), scheme_label=self.scheme_label,
            label_version=SCHEME_LABEL_VERSION, backend=self.backend,
            implementation=(SETTLED_COURSE_IMPLEMENTATION if self.settled_course_enabled else
                            CAMERA_COURSE_IMPLEMENTATION if self.camera_course_enabled else
                            RECOVERY_IMPLEMENTATION if self.recovery_enabled else
                            TWO_STAGE_IMPLEMENTATION if self.two_stage_enabled else IMPLEMENTATION),
            status="constructed",
            clock_domains=dict(events="perf_counter", pulses="monotonic"),
            initial_heading=self.initial_heading, speed_prior_world=speed, panel_speed=panel,
            settings=dict(pixels_per_degree=ppd, estimate_ppd=self.estimate_ppd, invert=self.invert,
                          max_pixels=user_max, brake=self.brake_enabled, brake_seconds=self.brake_seconds,
                          minimap_endpoint=self.minimap_endpoint, arc=self.arc_enabled,
                          icon_mask_enabled=self.icon_mask_enabled,
                          two_stage_turn=self.two_stage_enabled, predictive_recovery=self.recovery_enabled,
                          response_path=self.recovery_enabled and self.two_stage_enabled,
                          camera_course_sync=self.camera_course_enabled,
                          settled_course=self.settled_course_enabled,
                          pivot_tap_scale=self.pivot_tap_scale if self.settled_course_enabled else None,
                          pivot_tap_seconds=.35*self.pivot_tap_scale if self.settled_course_enabled else self.bcfg.pivot_tap_s,
                          strategy=self.strategy, deadzone_ignored=self.settings.get("deadzone_deg")),
            brain_config=asdict(self.bcfg), guidance_config=asdict(self.gcfg), loftr=self.loftr,
            events=[], event_counts={}, timing={},
            stats=dict(frames=0, frame_misses=0, miss_reasons={}, arrow_reads=0, arrow_accepted=0,
                       arrow_reasons={}, vo_reads=0, vo_accepted=0, fixes=0, fixes_accepted=0,
                       fixes_fused=0, fix_reasons={}, slow_jobs=0, slow_screens={}, slow_flight={},
                       slow_errors={}, guard_releases=0, motion_samples=0, held_seconds=0.0,
                       stuck=0, envelope=0, anchors=0, relocalizations=0, actions=0, skips=0,
                       endpoint_local_attempts=0, endpoint_global_attempts=0, endpoint_global_reserved=0,
                       endpoint_local_reasons={}, endpoint_global_reasons={}, endpoint_reasons={},
                       endpoint_timeouts=0, endpoint_stale_tokens=0))
        self.report.setdefault("autopilot_routes", []).append(self.auto_report)
        # 切线时一并发布归属和新清单，不让 HUD 在中间状态用新路线解释旧点。
        self.report.update(autopilot=self.auto_report, run_passed=self.passed)
        self.report["control_mode"] = self.settings.get("mode")
        self.report["control_settings"] = self.settings
        self.report["navigation_scheme"] = self.scheme  # 保留历史持久值，只新增显示版本与稳定身份。
        self.report.update(scheme_id=scheme_id(self.scheme), scheme_label=self.scheme_label,
                           label_version=SCHEME_LABEL_VERSION)
        self.report["calibration_strategy"] = dict(
            strategy=self.strategy, minimap_matcher=matcher is not None, localizer_backend=self.backend,
            icon_mask_enabled=self.icon_mask_enabled,
            minimap_localizations=0, minimap_attempts=0, minimap_accepted=0, bigmap_midroute_fixes=0,
            periodic_bigmap_interval_seconds=None,
            bigmap_policy="只在定位丢失/卡住/贴边误差过大、必达/终点确认时打开，不周期打断")

    @staticmethod
    def _base_image(task, matcher):
        cache = getattr(task, "_base_image_cache", None)
        base = cache[1] if isinstance(cache, tuple) and len(cache) == 2 else None
        shape = getattr(matcher, "_base_shape", None)
        if base is None or shape is None or tuple(base.shape[:2]) != tuple(shape):
            return None
        return base

    @staticmethod
    def _default_flight_status(frame):
        if getattr(frame, "shape", (0, 0))[:2] != (1080, 1920):
            return "unavailable"
        from src.image.flight_pixel_detector import detect_flight_pixels
        return detect_flight_pixels(frame).status

    # ── 生命周期 ──

    def run(self):
        task = self.task
        task._camera_navigation_active = True
        task._camera_navigation_reader = None
        self.auto_report["status"] = "running"
        try:
            self._check_mask_config()
            position, sigma, departure = self._depart()
            if self.cursor >= len(self.route):
                return self._result("complete")
            self._start(position, sigma, departure)
            in_place_recoveries = 0
            max_in_place_recoveries = 3
            while True:
                try:
                    return self._loop()
                except (ActuatorError, NavigationError) as exc:
                    if not self._can_in_place_recover(exc, in_place_recoveries, max_in_place_recoveries):
                        raise
                    in_place_recoveries += 1
                    self._in_place_recover(exc, in_place_recoveries, max_in_place_recoveries)
        except ActuatorError as exc:
            status = f"NavigationError: {self.scheme_label} 键鼠执行失败：{exc}"
            self.auto_report["status"] = status
            self._freeze(status)
            raise NavigationError(f"{self.scheme_label} 键鼠执行失败：{exc}") from exc
        except Exception as exc:
            status = f"{type(exc).__name__}: {exc}"
            self.auto_report["status"] = status
            self._freeze(status)
            raise
        finally:
            self._shutdown()

    def apply_satiety_speed_ratio(self, ratio: float):
        """按饱食度档位（如黄色 0.8 / 绿色 1.0）实时联动里程推算速度，消除低饱食度 20% 推算超前漂移。"""
        try:
            r = max(0.5, min(1.0, float(ratio)))
        except (TypeError, ValueError):
            return
        if abs(r - getattr(self, '_satiety_ratio', 1.0)) < 0.02:
            return
        self._satiety_ratio = r
        scaled = self._base_speed * r
        self.speed = scaled
        est = getattr(self, 'est', None)
        if est is not None:
            if hasattr(est, 'speed'):
                est.speed = scaled
            if hasattr(est, 'speed_prior'):
                est.speed_prior = scaled
        brain = getattr(self, 'brain', None)
        if brain is not None and hasattr(brain, 'speed'):
            brain.speed = scaled

    def _result(self, status):
        self.auto_report["status"] = status
        return dict(status=status, pulses=self.counter, passed=self.passed, waypoints=len(self.route))

    def _can_in_place_recover(self, exc, attempts, max_attempts):
        """判断是否允许在触发回 TP 重试前，原地松键体检 + 大地图重锚续飞。"""
        task = self.task
        if attempts >= max_attempts or self.cursor >= len(self.route):
            return False
        if (not getattr(task, "enabled", True)
                or getattr(task.executor, "paused", False)
                or getattr(task.executor, "exit_event", None).is_set()):
            return False
        msg = str(exc)
        non_recoverable = ("预算", "总时长", "任务已禁用", "任务已暂停", "执行器正在退出", "分辨率", "未知目标冒险地图")
        if any(k in msg for k in non_recoverable):
            return False
        return True

    def _in_place_recover(self, exc, attempt, max_attempts):
        """统一原地自恢复：安全松键 -> 等前台/退面板/落地重起飞 -> 大地图锚定坐标 -> 箭头遮挡微转 -> 原航点续飞。"""
        task = self.task
        task.log_info(
            f"{self.scheme_label} 触发可恢复异常（{exc}），"
            f"开始原地自恢复（第 {attempt}/{max_attempts} 次，当前航点 {self.cursor}/{len(self.route)}）")
        # 1. 安全松开全部按键并清理挂起的中间状态
        for fn in (getattr(self.flight, "release_all", None),
                   getattr(getattr(self, "act", None), "release", None)):
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
        for attr, val in (("_vertical", None), ("_vertical_interrupted", False),
                          ("_rejoin_pending", None), ("_rejoin_ready", None),
                          ("_blind", None), ("_shape_recover", None)):
            if hasattr(self, attr):
                setattr(self, attr, val)
        vq = getattr(self, "_vertical_queue", None)
        if vq is not None:
            vq.clear()
        if hasattr(self.flight, "reset_cancel"):
            self.flight.reset_cancel()
        self.clock.sleep(0.6)

        # 2. 前台、界面与飞行状态体检
        task._first_check_input("in_place_recover")
        frame = task.next_frame()
        if frame is not None and task._diagnostic_screen(frame) != "world":
            task._patrol_press_esc("in_place_recover_non_world")
            self.clock.sleep(0.6)
            frame = task.next_frame()
        if getattr(self, "brain", None) is not None:
            self.cursor = max(self.cursor, getattr(self.brain, "cursor", self.cursor))
        if (frame is not None and self._default_flight_status(frame) == "grounded"
                and not self.route[self.cursor].get("ground_arrival")):
            task.log_info(f"{self.scheme_label} 原地自恢复检测到已落地，重新起飞并拉升安全高度")
            task._patrol_takeoff()
            self.flight.hold(self.flight.ascend_key, 1.0)
            self.clock.sleep(0.3)

        # 3. 强制大地图锚定当前精确坐标（无视草地低纹理与小地图图标遮挡）
        if self._reanchors >= self.MAX_REANCHORS:
            self._reanchors = max(0, self.MAX_REANCHORS - 1)
        self._anchor("in_place_recovery")

        # 4. 检查小地图箭头是否可读；若被图标压住则微转视角 ~20° 避开遮挡后重读
        read_arrow = getattr(self.reader, "read_robust_frame", self.reader.read_frame)
        arrow_ok = False
        for _ in range(3):
            f = task.next_frame()
            if f is not None:
                ar = read_arrow(f)
                if ar is not None and ar.accepted:
                    self.est.observe_arrow(ar, self.clock.perf_counter())
                    arrow_ok = True
                    break
            self.clock.sleep(0.15)
        if not arrow_ok:
            # 黄色地面/图标遮挡小地图箭头时，按“两点位移测向”：先记下当前精确坐标 P1，
            # 直线前飞 1.2s (~11m) 后用小地图地形 SIFT 读出 P2，直接由 P1->P2 算出真实朝向，
            # 不依赖黄色箭头识别，也不需要反复开大地图。
            from .geometry import bearing
            p1 = self.est.state(self.clock.perf_counter()).position
            task.log_info(f"{self.scheme_label} 原地自恢复后箭头仍受图标/黄色路面遮挡，直线前移 1.2s 通过两点位移测算朝向")
            try:
                self.flight.hold(self.flight.forward_key, 1.2)
            except Exception:
                pass
            self.clock.sleep(0.30)
            heading_found = False
            for _ in range(4):
                f = task.next_frame()
                if f is not None:
                    now_probe = self.clock.perf_counter()
                    ar = read_arrow(f)
                    if ar is not None and ar.accepted:
                        self.est.observe_arrow(ar, now_probe)
                        heading_found = True
                    try:
                        fix2 = self.localizer.locate(f, now_probe, prior=p1, search_radius=320.0)
                    except Exception as loc_exc:
                        task.log_info(f"{self.scheme_label} 两点位移测向定位异常：{type(loc_exc).__name__}: {loc_exc}")
                        fix2 = None
                    if fix2 is not None and fix2.accepted and fix2.position is not None:
                        p2 = tuple(map(float, fix2.position))
                        dist_u = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                        if dist_u >= 3.0 * self.units:
                            from .arrow import ArrowReading as _ArrowReading
                            disp_hdg = bearing(p2[0] - p1[0], p2[1] - p1[1])
                            self.est.observe_anchor(p2, max(float(fix2.sigma), 2.5 * self.units), now_probe,
                                                    heading=disp_hdg, source='two_point_recover')
                            self.est.observe_arrow(_ArrowReading(
                                heading=disp_hdg, score=0.95, margin=0.35,
                                source='two_point_recover', sigma_deg=4.0,
                            ), now_probe)
                            heading_found = True
                            task.log_info(
                                f"{self.scheme_label} 两点位移测向成功：位移 {dist_u / self.units:.1f}m，"
                                f"推算真实朝向 {disp_hdg:.1f}°（跳过黄色箭头依赖）")
                            # 若当前航点已知，直接按推算朝向转向目标并飞离黄色遮挡区（避免回到 ALIGN 又卡在原地读黄色箭头）
                            if self.cursor < len(self.route):
                                tgt_wp = self.route[self.cursor]
                                tgt_xy = (float(tgt_wp["x"]), float(tgt_wp["y"]))
                                aim_hdg = bearing(tgt_xy[0] - p2[0], tgt_xy[1] - p2[1])
                                from .geometry import angle_diff
                                turn_deg = angle_diff(aim_hdg, disp_hdg)
                                st_now = self.est.state(self.clock.perf_counter())
                                ppd = float(getattr(st_now, "pixels_per_degree", 15.0) or 15.0)
                                yaw_px = int(round(-turn_deg * ppd))
                                if abs(yaw_px) >= 15:
                                    try:
                                        self.act.yaw(yaw_px)
                                        self.clock.sleep(0.25)
                                    except Exception:
                                        pass
                                try:
                                    self.flight.hold(self.flight.forward_key, 1.5)
                                    self.clock.sleep(0.20)
                                except Exception:
                                    pass
                                t_after = self.clock.perf_counter()
                                self.est.observe_anchor(p2, max(float(fix2.sigma), 4.0 * self.units), t_after,
                                                        heading=aim_hdg, source='two_point_flyoff')
                                self.est.observe_arrow(_ArrowReading(
                                    heading=aim_hdg, score=0.90, margin=0.30,
                                    source='two_point_flyoff', sigma_deg=5.0,
                                ), t_after)
                            break
                    if heading_found:
                        break
                self.clock.sleep(0.15)
            if not heading_found:
                try:
                    self.act.yaw(int(round(25.0 * getattr(self.est, "pixels_per_degree", 15.0))))
                except Exception:
                    pass
                self.clock.sleep(0.25)

        # 5. 重置对准与超时状态，从当前未完成航点原地续飞
        from .brain import ALIGN
        now = self.clock.perf_counter()
        self.brain.cursor = self.cursor
        self.brain._set(ALIGN, now)
        for attr in ("_alignment_deadline", "_alignment_origin", "_recovery_deadline",
                     "_reconfirm", "_post_altitude", "_lost_since"):
            if hasattr(self.brain, attr):
                setattr(self.brain, attr, None)
        self._resumed_at = now
        self._grace = self.STARTUP_GRACE
        self.auto_report.setdefault("in_place_recoveries", []).append(
            dict(attempt=attempt, cursor=self.cursor, reason=str(exc)[:240], at=now))
        task.log_info(f"{self.scheme_label} 原地自恢复完成，从航点 {self.cursor}/{len(self.route)} 继续巡航")

    def _depart(self):
        task, U = self.task, self.units
        measurement, error = self.origin, self.origin_error
        departure = measurement.position.as_tuple()
        if self.route[0].get('_actions_version') == 1 and self.route[0].get('actions'):
            task._patrol_waypoint_altitude(dict(self.route[0], _action_trigger='departure_before_first_leg'),
                                           0, measurement.position, brake=False)
        self.cursor = consume_departure(task, self.route, measurement, error, self._record_pass)
        if self.leading_ground:
            if self.cursor not in (0, 1):
                raise NavigationError("开头陆行段起点游标无效；未发送移动")
            measurement, error = self._walk_ground(measurement, error)
            departure = measurement.position.as_tuple()
        position = measurement.position.as_tuple()
        return position, max(float(error), 2.0 * U), departure

    def _build_ground_camera(self):
        """陆行段优先复用镜头转向控制器（连续按住 W + 边走边实时微调视角），
        避免回退到固定视角 WASD 导致角色向视野左右侧横走。"""
        task = self.task
        try:
            from src.tasks.onetime.special_kibo_scan_task import PATROL_CONTROL_CAMERA
            from src.map.camera_steering import CameraSteeringController
            control_settings = getattr(task, '_patrol_control_settings', None) or task._patrol_control_config()
            if control_settings.get('mode') != PATROL_CONTROL_CAMERA:
                return None
            task._patrol_control_settings = control_settings
            task._first_report.setdefault('camera_steering', {'events': []})
            return CameraSteeringController(
                self.controller.heading,
                units_per_meter=task._patrol_units,
                **{k: v for k, v in control_settings.items() if k != 'mode'},
            )
        except Exception as exc:
            task.log_info(f"陆行镜头控制器初始化失败，回退固定方向：{type(exc).__name__}: {exc}")
            return None

    def _walk_ground(self, measurement, error):
        task = self.task
        task._patrol_last_fix = (measurement, error)
        task._patrol_approach = None
        camera = self._build_ground_camera()
        count = self.leading_ground + (1 if self.cursor == 0 else 0)
        try:
            for step_i in range(count):
                entry = self.route[self.cursor]
                self._before_ground_leg(self.cursor)
                task._first_stage(f"autopilot ground leg {self.cursor}/{len(self.route)}: walking to {entry['point_id']}")
                keep_moving = (
                    step_i + 1 < count
                    and self.cursor + 1 < len(self.route)
                    and bool(self.route[self.cursor + 1].get('ground_arrival'))
                    and float(entry.get('gather_seconds', 0.0) or 0.0) <= 0
                    and float(entry.get('farm_seconds', 0.0) or 0.0) <= 0
                )
                if not getattr(self.flight, 'direction_held', False):
                    self.flight.release_all()
                measurement, error = task._patrol_walk_leg(
                    self.controller, camera, self.route, self.cursor,
                    measurement, error, keep_moving_on_exit=keep_moving)
                task._patrol_last_fix = (measurement, error)
                self._record_pass(dict(point_id=self.waypoints[self.cursor].point_id, kind="ground_walk"))
                task._patrol_waypoint_gather(entry, self.cursor)
                if callable(getattr(task, '_patrol_waypoint_farm', None)):
                    task._patrol_waypoint_farm(entry, self.cursor)
                if entry.get('_actions_version') == 1:
                    task._patrol_waypoint_altitude(entry, self.cursor, measurement.position, brake=False)
                task._patrol_approach = None
                self.cursor += 1
        finally:
            self.flight.release_all()
        if self.cursor < len(self.route):
            walked = self.route[self.cursor - 1]
            task._first_stage("ground leg complete; departure actions")
            if walked.get('_actions_version') != 1:
                self._takeoff_after_ground(walked, self.cursor - 1, measurement)
            task._patrol_record(measurement, error, "ground_walk_takeoff")
            task._patrol_waypoint_altitude(walked, self.cursor - 1, measurement.position, brake=False)
        self.auto_report["ground_legs"] = dict(walked=self.leading_ground, end_x=measurement.position.x,
                                               end_y=measurement.position.y, uncertainty_world=float(error))
        return measurement, error

    def _before_ground_leg(self, index):
        pass

    def _takeoff_after_ground(self, entry, index, measurement):
        self.task._patrol_takeoff()

    def _ground_handoff(self):
        """在同一执行器里交接；游标、报告和动作账本不重建，不重复消费TP。"""
        from src.map.wasd_navigation import Measurement
        task = self.task
        self._halt()
        now = self.clock.perf_counter()
        state = self.est.state(now)
        self.controller.heading = state.camera_yaw
        measurement = Measurement(Point(*state.position), now, f'ground-handoff-{self.cursor}',
                                  self._context, False, source='dead_reckoning')
        error = state.position_sigma
        camera = self._build_ground_camera()
        first = self.cursor
        try:
            while self.cursor < len(self.route) and self.route[self.cursor].get('ground_arrival'):
                task._patrol_budget()
                self._before_ground_leg(self.cursor)
                entry = self.route[self.cursor]
                keep_moving = (
                    self.cursor + 1 < len(self.route)
                    and bool(self.route[self.cursor + 1].get('ground_arrival'))
                    and float(entry.get('gather_seconds', 0.0) or 0.0) <= 0
                    and float(entry.get('farm_seconds', 0.0) or 0.0) <= 0
                )
                measurement, error = task._patrol_walk_leg(
                    self.controller, camera, self.route, self.cursor,
                    measurement, error, keep_moving_on_exit=keep_moving)
                self._record_pass(dict(point_id=entry['point_id'], kind='ground_walk', cursor=self.cursor))
                task._patrol_waypoint_gather(entry, self.cursor)
                if callable(getattr(task, '_patrol_waypoint_farm', None)):
                    task._patrol_waypoint_farm(entry, self.cursor)
                if entry.get('_actions_version') == 1:
                    task._patrol_waypoint_altitude(entry, self.cursor, measurement.position, brake=False)
                self.cursor += 1
        finally:
            self.flight.release_all()
        task._patrol_last_fix = measurement, error
        self.auto_report.setdefault('ground_handoffs', []).append(dict(start_cursor=first, end_cursor=self.cursor,
            tp_consumed=False, camera_heading_source='preserved_camera_prior',
            at=self.clock.perf_counter(), x=measurement.position.x, y=measurement.position.y))
        if self.cursor >= len(self.route):
            self.brain.cursor = self.cursor
            return self._result('complete')
        if self.route[self.cursor - 1].get('_actions_version') != 1:
            self._takeoff_after_ground(self.route[self.cursor - 1], self.cursor - 1, measurement)
            task._patrol_waypoint_altitude(self.route[self.cursor - 1], self.cursor - 1,
                                           measurement.position, brake=False)
        elif not task._patrol_flight_state('ground_handoff_explicit_takeoff'):
            raise NavigationError('陆行结束后缺少起飞动作；请在出发点添加起飞')
        fix, arrow = self._handoff_observation(measurement.position.as_tuple())
        now = self.clock.perf_counter()
        self.est.observe_anchor(fix.position, max(fix.sigma, 2. * self.units), fix.captured_at,
                                source='ground_handoff')
        self.est.observe_arrow(arrow, fix.captured_at)
        self.brain.cursor = self.cursor
        self.brain._leg_start[self.cursor] = fix.position
        self.brain.on_anchor(now, fix.position, fix.sigma, confirm=False)
        if hasattr(self.brain, '_alignment_cursor'):
            self.brain._alignment_cursor = self.cursor
            self.brain._alignment_deadline = None
            self.brain._alignment_origin = None
            self.brain._recovery_deadline = self.brain._reconfirm = None
            self.brain._post_altitude = None
        self._brain_passed_seen = len(self.brain.passed)
        self._raw_fixes.clear()
        self._stage = None
        self._resume()
        return None

    def _handoff_observation(self, prior):
        deadline = self.clock.perf_counter() + 4.
        previous = self._frame_stamp
        while self.clock.perf_counter() < deadline:
            self.task._patrol_budget()
            frame = self.task.next_frame()
            stamp = self.task._first_capture(frame, previous)
            previous = stamp
            if self.task._diagnostic_screen(frame) != 'world':
                self.clock.sleep(.05)
                continue
            fix = self.localizer.locate(frame, stamp, prior=prior, search_radius=60. * self.units)
            read_arrow = getattr(self.reader, 'read_robust_frame', self.reader.read_frame)
            arrow = read_arrow(frame)
            if (fix.accepted and fix.backend == 'sift' and arrow.accepted
                    and self.clock.perf_counter() - stamp <= .6):
                self._frame_stamp = stamp
                return fix, arrow
            self.clock.sleep(.1)
        raise NavigationError('地空交接后未取得新鲜小地图位置与方向；已松键')

    def _start(self, position, sigma, departure):
        now = self.clock.perf_counter()
        self.pipeline = self._pipeline_factory()
        self.guard = GuardState(clock=self.clock)
        extra = {}
        if self._input_allowed is not None:
            extra["input_allowed"] = self._input_allowed
        if self._pointer_io is not None:
            extra["pointer_io"] = self._pointer_io
        self.act = Actuator(self.task, self.flight, self.guard.lenient, strict=self.guard.fresh_positive,
                            invert=self.invert, brake_seconds=self.brake_seconds, clock=self.clock, **extra)
        self.est = NavEstimator(self.ecfg, position, sigma, now, camera_yaw=self.initial_heading,
                                camera_sigma=8.0)
        brain_type = (SettledCourseBrain if self.settled_course_enabled else
                      PredictiveRecoveryBrain if self.recovery_enabled else
                      TwoStageBrain if self.two_stage_enabled else Brain)
        self.brain = brain_type(self.waypoints, self.bcfg, self.gcfg, start_cursor=self.cursor,
                                departure=departure, now=now)
        self._prepare_localizer()
        self.recorder = self._make_recorder()
        if self.recorder is not None:
            self.recorder.meta(route_id=self.auto_report["route_id"], scheme=self.scheme, backend=self.backend,
                               scheme_id=scheme_id(self.scheme), scheme_label=self.scheme_label,
                               label_version=SCHEME_LABEL_VERSION, icon_mask_enabled=self.icon_mask_enabled,
                               implementation=self.auto_report['implementation'], two_stage_turn=self.two_stage_enabled,
                               predictive_recovery=self.recovery_enabled,
                               response_path=self.recovery_enabled and self.two_stage_enabled,
                               camera_course_sync=self.camera_course_enabled,
                               settled_course=self.settled_course_enabled,
                               pivot_tap_scale=self.pivot_tap_scale if self.settled_course_enabled else None,
                               units=self.units, speed=self.speed, initial_heading=self.initial_heading,
                               start_cursor=self.cursor, departure=departure, started_at=now,
                               waypoints=[asdict(w) for w in self.waypoints])
        self.task._first_stage(f"autopilot {self.scheme_label}: 起飞后开始闭环")

    def _prepare_localizer(self):
        prepare = getattr(self.localizer, "prepare", None)
        if not callable(prepare):
            return
        started = self.clock.perf_counter()
        tiles = 0
        while self.clock.perf_counter() - started < self.PREPARE_SECONDS:
            self.task._patrol_budget()
            self._check_mask_config()
            done = prepare(max_tiles=4)
            tiles += done
            if not done:
                break
        self.auto_report["localizer_prepare"] = dict(tiles=tiles,
                                                     seconds=self.clock.perf_counter() - started)

    def _make_recorder(self):
        if self._recorder_factory is not None:
            return self._recorder_factory()
        out = getattr(self.task, "_first_out", None)
        if out is None:
            return None
        route_id = re.sub(r"[^0-9A-Za-z_-]+", "_", self.auto_report["route_id"])[:40] or "route"
        index = len(self.report.get("autopilot_routes", []))
        try:
            return Recorder(out / "autopilot" / f"route_{route_id}_{index}")
        except Exception as exc:  # noqa: BLE001 - 记录器是附带产物，不阻断飞行
            self.task.log_info(f"{self.scheme_label} 记录器不可用：{type(exc).__name__}: {exc}")
            return None

    def _resume(self, *, grace=STARTUP_GRACE):
        self._last_discovery_capture_stamp = -math.inf
        self._last_discovery_sample_stamp = -math.inf
        lock = getattr(self, '_discovery_fix_lock', None)
        if lock is not None:
            with lock:
                self._discovery_fix_pending = None
                self._discovery_fix_stamps.clear()
        self._invalidate_endpoint()
        self._endpoint_suspended = False
        now = self.clock.perf_counter()
        trial = getattr(self.task, '_perception_trial', None)
        if trial is not None:
            trial.reset(getattr(self.task, '_patrol_active_route_id', None), after=now, reason='navigation_resume')
        self.guard.reset()
        self.odometry.reset()
        fbuf = getattr(self, '_minimap_freeze_buf', None)
        if fbuf is not None:
            fbuf.clear()
        vbuf = getattr(self, '_vo_motion_buf', None)
        if vbuf is not None:
            vbuf.clear()
        reset_scale = getattr(self.localizer, 'reset_scale_profile', None)
        if callable(reset_scale):
            reset_scale()
        break_continuity = getattr(self.est, 'break_odometry_continuity', None)
        if callable(break_continuity):
            break_continuity('navigation_resume')
        self._guard_seen = False
        self._guard_ok_at = -math.inf
        self._resumed_at = now
        self._grace = grace
        self._last_frame_at = now
        self.pipeline.resume()

    # ── 主循环 ──

    def _loop(self):
        self._resume()
        while True:
            started = self.clock.perf_counter()
            try:
                result = self._tick(started)
            finally:
                self._timing("tick", self.clock.perf_counter() - started)
            if result is not None:
                return result
            remaining = self.TICK - (self.clock.perf_counter() - started)
            if remaining > 0:
                self.clock.sleep(remaining)

    def _tick(self, now):
        self.auto_report["last_tick_timing"] = {}
        return self._timed("control", self._tick_control, now)

    def _tick_control(self, now):
        self._tick_index += 1
        self._tick_arrow = self._tick_fix = None
        self._timed("check", self._check, now)
        capped = self._budget_cap()
        if capped is not None:
            return capped
        self._timed("drain", self._drain)
        self._sync_hold(now)
        if self.brain.cursor < len(self.route) and self.route[self.brain.cursor].get('ground_arrival'):
            self.cursor = self.brain.cursor
            return self._ground_handoff()
        frame, stamp = self._timed("capture", self._capture, now)
        self._control_frame_stamp = stamp if frame is not None else None
        if frame is not None:
            self._perceive(frame, stamp)
        self._timed("collect", self._collect)
        now = self.clock.perf_counter()
        self._guard_check(now)
        self.est.advance(now)
        if self.brain.phase == 'cruise' and self.act.holding and self.guard.fresh_positive():
            self.est.sync_camera_course(now)
        st = self.est.state(now)
        cmd = self._timed("brain", self._decide, now, st)
        cmd = self._timed("safety", self._safety, now, st, cmd)
        self._timed("actuate", self._actuate, now, st, cmd)
        self._sync_brain(now)
        self._timed("publish", self._publish, now, st)
        self._timed("record", self._record, now, st, cmd, frame, stamp)
        if cmd.request:
            return self._timed(f"request_{cmd.request}", self._request, cmd)
        return None

    def _decide(self, now, st):
        return self.brain.tick(now, st, list(self.est.recent_fixes))

    def _check_mask_config(self):
        # 构造时冻结，准备/运行时变化均拒绝，不能在 worker 中热切换掩膜。
        value = self.task.config.get(MINIMAP_MASK_CONFIG_KEY, False)
        if type(value) is not bool or value != self.icon_mask_enabled:
            raise NavigationError(f"{MINIMAP_MASK_CONFIG_KEY}已变更；请停止后重新开始")

    def _check(self, now):
        self._check_context()
        self._check_mask_config()
        if self.task.config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT) != self.scheme:
            raise NavigationError("镜头导航方案已变更；请停止后重新开始")
        if self.scheme in self.CONTROL_SCHEMES and _flag(self.task, TWO_STAGE_CONFIG_KEY, False) != self.two_stage_enabled:
            raise NavigationError(f"{config_label(TWO_STAGE_CONFIG_KEY)}已变更；请停止后重新开始")
        if self.scheme in self.CONTROL_SCHEMES and _flag(self.task, RECOVERY_CONFIG_KEY, False) != self.recovery_enabled:
            raise NavigationError(f"{config_label(RECOVERY_CONFIG_KEY)}已变更；请停止后重新开始")
        if self.scheme in self.CONTROL_SCHEMES and _flag(self.task, CAMERA_COURSE_CONFIG_KEY, False) != self.camera_course_enabled:
            raise NavigationError(f"{config_label(CAMERA_COURSE_CONFIG_KEY)}已变更；请停止后重新开始")
        if self.settled_course_enabled:
            scale=self.task.config.get(PIVOT_TAP_SCALE_CONFIG_KEY,1.)
            if (isinstance(scale,bool) or not isinstance(scale,(int,float)) or not math.isfinite(scale)
                    or not .60<=scale<=1.60 or float(scale)!=self.pivot_tap_scale):
                raise NavigationError(f"{config_label(PIVOT_TAP_SCALE_CONFIG_KEY)}已变更；请停止后重新开始")
        if (self.recovery_enabled or self.settled_course_enabled) and abs((self.clock.perf_counter()-self.clock.monotonic())-self._motion_clock_offset) > .05:
            raise NavigationError("A预测偏航恢复的动作时间映射已变化；停止以免混用证据")
        if now - self._started_at > self.NO_W_SECONDS and self.counter == self.initial_counter:
            raise NavigationError(f"{self.scheme_label} 300 秒内未发出有效 W；停止空转")
        if now - self._last_budget_at >= self.BUDGET_INTERVAL:
            self.task._patrol_budget()
            self._last_budget_at = self.clock.perf_counter()
            self._check_mask_config()

    def _check_context(self):
        if self.task._wasd_context != self._context:
            raise NavigationError(f"{self.scheme_label} 航线会话/地图/速度基线已变化；禁止混用速度和定位证据")

    def _budget_cap(self):
        if (self.counter - self.initial_counter >= self.route_cap
                or self.counter >= self.task._patrol_run_pulse_cap):
            status = "bounded camera movement budget reached"
            self._freeze(status)
            return self._result(status)
        return None

    def _freeze(self, status):
        """与方案 A 相同：首个终态时冻结失败截图快照（只冻结内存快照，写盘由任务在松键后做）。"""
        frames = getattr(self, '_altitude_frames', None)
        if (frames is not None and frames.cursor is not None and getattr(self.task, '_patrol_failure_evidence', None) is not None
                and self.cursor in (frames.cursor, frames.cursor+1) and 'altitude_frame_window' not in self.auto_report):
            try:
                self.auto_report['altitude_frame_window'] = frames.evidence()
            except Exception as exc:
                self.auto_report['altitude_frame_error'] = type(exc).__name__
        freeze = getattr(self.task, "_patrol_freeze_failure", None)
        if callable(freeze):
            try:
                freeze(str(status)[:500], cursor=self.cursor)
            except Exception as exc:  # noqa: BLE001 - 证据快照不能掩盖原始失败
                self.auto_report["freeze_error"] = f"{type(exc).__name__}: {exc}"[:300]

    def _drain(self, *, strict=True):
        """把控制器的持键区间计入 W 预算；被中断的区间也先计入，再报中断。"""
        interrupted = None
        for sample in self.flight.drain_direction_motion():
            if sample.interruption_reason and interrupted is None:
                interrupted = str(sample.interruption_reason)
            if sample.key != "W":
                continue
            if (self.recovery_enabled or self.settled_course_enabled) and self.brain is not None:
                offset = self._motion_clock_offset
                fields = ('pressed_at', 'ended_at', 'released_at')
                values = {key: getattr(sample, key, None) for key in fields}
                if values['pressed_at'] is not None:
                    mapped = {key: None if value is None else float(value)+offset for key, value in values.items()}
                    self.brain.observe_motion(epoch=getattr(sample, 'epoch', None), **mapped,
                                              release_confirmed=getattr(sample, 'release_confirmed', False),
                                              interrupted=bool(sample.interruption_reason))
            held = max(0.0, float(sample.held_seconds))
            self._held_total += held
            self._held_accum += held
            while self._held_accum >= self.PULSE_WINDOW:
                self._held_accum -= self.PULSE_WINDOW
                self.counter += 1
            stats = self.auto_report["stats"]
            stats["motion_samples"] += 1
            stats["held_seconds"] = self._held_total
            if getattr(sample, "ended_at", None) is not None:
                self._event(dict(event="W_motion_receipt", at=self.clock.perf_counter(),
                    cursor=self.brain.cursor, clock="monotonic", epoch=getattr(sample, "epoch", None),
                    pressed_at=getattr(sample, "pressed_at", None), ended_at=sample.ended_at,
                    released_at=getattr(sample, "released_at", None),
                    elapsed_after=getattr(sample, "elapsed_after", None),
                    release_confirmed=getattr(sample, "release_confirmed", None),
                    interruption_reason=sample.interruption_reason))
        self.task._patrol_run_pulses = self.counter
        if interrupted is not None and strict:
            raise NavigationError(f"{self.scheme_label} 输入被中断：" + interrupted)
        return interrupted

    def _sync_hold(self, now):
        self._refresh_endpoint(now)
        believed = self.est.heading.holding
        actual = self.act.holding
        if believed and not actual:
            if self.act.cancelled():
                raise NavigationError(f"{self.scheme_label} 控制器已取消：" + self.act._reason())
            self.est.on_hold(False, now)
            self.brain.resume(now, "keys_released_externally")
            self._event(dict(event="keys_released_externally", at=now))
        elif actual and not believed:
            self.act.release()
            self._event(dict(event="stray_hold_released", at=now))

    def _capture(self, now):
        try:
            frame = self.task.next_frame()
            stamp = self.task._first_capture(frame, self._frame_stamp)
        except NavigationError as exc:
            text = str(exc)
            if "焦点/输入门控拒绝" in text or "预算用尽" in text:
                raise
            self._miss(now, text.split(";")[0])
            return None, None
        self._frame_stamp = stamp
        # 只读显示元数据：不额外截图/配准，不向控制状态写回任何投影坐标。
        getter = getattr(self.task, 'metadata_for_frame', None)
        try:
            metadata = getter(frame) if callable(getter) else None
            self._display_source_frame = (dict(frame_clock='perf_counter', frame_timestamp=metadata.timestamp,
                frame_seq=metadata.sequence) if metadata is not None and metadata.timestamp == stamp
                else dict(frame_clock='unknown'))
        except Exception:
            self._display_source_frame = dict(frame_clock='unknown')  # 显示元数据缺失不改变导航结果。
        self._last_frame_at = self.clock.perf_counter()
        self.auto_report["stats"]["frames"] += 1
        return frame, stamp

    def _miss(self, now, reason):
        stats = self.auto_report["stats"]
        stats["frame_misses"] += 1
        stats["miss_reasons"][reason] = stats["miss_reasons"].get(reason, 0) + 1
        gap = now - self._last_frame_at
        if gap > self.FRAME_MISS_RELEASE and self.act.holding:
            self._release(now, "frame_miss")
        if gap > self.FRAME_MISS_ABORT:
            raise NavigationError(f"{self.scheme_label} 连续 {gap:.1f}s 没有新鲜截图（{reason}）；安全停止")

    # ── 感知 ──

    def _altitude_arrow_window(self, stamp, now):
        """当前动作的额外读数只取当帧；普通过点、地面和其他方案仍用原箭头。"""
        brain = self.brain
        ordinary = (getattr(self,'_continuous_turn',False)
                    and (getattr(self,'experiment_selection',{}).get('ordinary_altitude') == 'stopped'
                         or getattr(self,'_ordinary_rejoin_enabled',lambda:False)()))
        if ((getattr(brain, 'recorded_context', None) is None and not ordinary)
                or stamp is None or not 0 <= now-stamp <= .3
                or stamp != self._control_frame_stamp or stamp <= self._resumed_at):
            return None
        if brain._post_altitude is not None:
            cursor, after = brain._post_altitude
            # 已派发 W 不等于转身已完成；原恢复硬限内的 pivot 仍属于这次交接。
            restarting = (brain.phase in ('align', 'pivot') or
                          (brain.phase == 'cruise' and self._altitude_resume == cursor))
            if cursor == brain.cursor and 0 < stamp-after <= brain.RECOVERY_MAX_S and restarting:
                return 'resume', cursor-1, max(after, self._resumed_at)
        if brain.phase != 'cruise' or self._blind is not None or not self.act.holding:
            return None
        if self._vertical is not None:
            return 'approach', self._vertical['cursor'], max(self._resumed_at, self._vertical['proof'])
        wp = brain.target
        if wp is None or wp.final or wp.must_reach or not wp.has_action or brain.cursor <= self.leading_ground:
            return None
        from src.map.patrol_routes import effective_altitude_mode
        entry = self.route[brain.cursor]
        if entry.get('ground_arrival') or effective_altitude_mode(entry.get('altitude_seconds', 0.), entry.get('altitude_mode')) != 'smooth':
            return None
        # 仅在接近动作圈时启用；此粗筛只限制读取范围，不提供任何移动或升降授权。
        pos, _ = self.est.pos.state_at(stamp)
        if math.dist(pos[:2], wp.xy) > wp.radius + 1.5*self.speed:
            return None
        return 'approach', brain.cursor, max(self._resumed_at, brain._cursor_at)

    def _read_current_arrow(self, frame, stamp, now):
        read_arrow = getattr(self.reader, 'read_robust_frame', self.reader.read_frame)
        scope = self._altitude_arrow_window(stamp, now)
        if scope is None:
            return read_arrow(frame)
        phase, index, after = scope
        getter = getattr(self.task, 'metadata_for_frame', None)
        meta = getter(frame) if callable(getter) else None
        if (meta is None or meta.timestamp != stamp or type(meta.sequence) is not int
                or stamp <= after or self._world_airborne() is None):
            return read_arrow(frame)
        narrow_read = getattr(self.reader, 'read_altitude_frame', None)
        reading = (narrow_read(frame, captured_at=stamp, not_before=after) if callable(narrow_read)
                   else read_arrow(frame))
        if not reading.accepted and callable(getattr(self.reader, 'read_robust_frame', None)):
            fallback = self.reader.read_robust_frame(frame)
            if fallback.accepted:
                reading = fallback
        if getattr(self.task, '_patrol_failure_evidence', None) is not None:
            try:
                if getattr(self, '_altitude_frames', None) is None:
                    from .altitude_frames import AltitudeFrameWindow
                    self._altitude_frames = AltitudeFrameWindow()
                self._altitude_frames.observe(frame, stamp=stamp, sequence=meta.sequence, action_cursor=index,
                                              phase=phase, reading=reading)
            except Exception as exc:  # 与导航分离；不因调试图失败改变控制结果。
                self.auto_report['altitude_frame_error'] = type(exc).__name__
        return reading

    def _perceive(self, frame, stamp):
        started = self.clock.perf_counter()
        stats = self.auto_report["stats"]
        reading = self._read_current_arrow(frame, stamp, started)
        self._tick_arrow = reading
        stats["arrow_reads"] += 1
        if reading.accepted:
            stats["arrow_accepted"] += 1
            self.est.observe_arrow(reading, stamp)
        else:
            stats["arrow_reasons"][reading.reason] = stats["arrow_reasons"].get(reading.reason, 0) + 1
        x, P = self.est.pos.state_at(stamp)
        speed = math.hypot(x[2], x[3])
        vsig = math.sqrt(max(float(P[2, 2]), float(P[3, 3]), 0.0))
        moving = self.est.heading.holding or speed > 2.0 * self.units
        roi = crop_minimap(frame, 80)
        odo = self.odometry.update(roi.image if roi is not None else frame, stamp,
                                   predicted_velocity=(float(x[2]), float(x[3])),
                                   moving_expected=moving, predicted_sigma=vsig)
        if odo is not None:
            stats["vo_reads"] += 1
            if odo.accepted:
                stats["vo_accepted"] += 1
                vel = getattr(odo, 'velocity', None)
                dt_vo = float(getattr(odo, 'dt', 0.0) or 0.0)
                if vel is not None and len(vel) == 2 and dt_vo > 0:
                    vo_disp = float(math.hypot(float(vel[0]), float(vel[1])) * dt_vo)
                    vbuf = getattr(self, '_vo_motion_buf', None)
                    if vbuf is None:
                        vbuf = self._vo_motion_buf = []
                    vbuf.append((float(stamp), vo_disp))
                    if len(vbuf) > 48:
                        del vbuf[:-48]
            if self.est.observe_odometry(odo):
                stats["vo_fused"] = stats.get("vo_fused", 0) + 1
        fvec = _minimap_freeze_vec(frame, roi=roi)
        if fvec is not None:
            fbuf = getattr(self, '_minimap_freeze_buf', None)
            if fbuf is None:
                fbuf = self._minimap_freeze_buf = deque(maxlen=48)
            fbuf.append((float(stamp), fvec))
        self._timing("perceive", self.clock.perf_counter() - started)
        source_context = None
        journal = getattr(self.task, '_discoveries', None)
        shared_icons = journal is not None and (getattr(journal, 'shared_icon_tracking_enabled', False)
                                               or getattr(journal, 'site_binding_enabled', False))
        trial = getattr(self.task, '_perception_trial', None)
        if shared_icons:
            source_context = self.task._special_frame_source(frame, stamp)
        elif trial is not None:
            metadata = self.task.metadata_for_frame(frame)
            valid_source = metadata is not None and metadata.timestamp == stamp
            source_context = dict(frame_id=f'{self.task._first_out.name}:{metadata.sequence}' if valid_source else None,
                                  captured_at=stamp, run_id=self.task._first_out.name,
                                  route_id=getattr(self.task, '_patrol_active_route_id', None), epoch=trial.epoch)
        shared = frame.copy()
        st = self.est.state(stamp)
        now = self.clock.perf_counter()
        binding = journal is not None and getattr(journal, 'site_binding_enabled', False)
        navigation_due = now-self._last_fix_submit >= self.FIX_INTERVAL and self.pipeline.fix.idle
        sample = binding and (navigation_due
            or stamp-getattr(self, '_last_discovery_sample_stamp', -math.inf) >= .25)
        if sample:
            self._last_discovery_sample_stamp = stamp
        if source_context is not None and binding:
            source_context = dict(source_context, discovery_sample=sample)
        if source_context is None:
            self.pipeline.slow.submit(self._slow_job, shared, stamp, st.position, st.position_sigma)
        else:
            self.pipeline.slow.submit(self._slow_job, shared, stamp, st.position, st.position_sigma, source_context)
        # 沿v4/v5的导航节拍：发现只消费原定位，不强迫额外导航fix或占用其工作槽。
        if navigation_due:
            prior, radius = self._fix_prior(stamp)
            if self._submit_fix(shared, stamp, prior, radius, now) and binding:
                self._remember_discovery_fix(stamp)

    def _remember_discovery_fix(self, stamp):
        lock = getattr(self, '_discovery_fix_lock', None)
        if lock is not None:
            with lock:
                self._discovery_fix_stamps.append(stamp)

    def _queue_discovery_fix(self, frame, stamp, pose, source):
        """慢线程只保留一个原帧引用；主线程有容量才提交，不抢占导航定位。"""
        lock = getattr(self, '_discovery_fix_lock', None)
        if (lock is None or source is None or not source.get('frame_id') or pose is None
                or source.get('captured_at') != stamp):
            return
        if not 0 <= self.clock.perf_counter()-stamp <= .45:
            return
        with lock:
            if stamp in self._discovery_fix_stamps:
                return
            self._discovery_fix_pending = (frame, stamp, tuple(pose), dict(source))

    def _submit_pending_discovery_fix(self, now):
        """兼容旧调用；发现补定位不能占导航定位线程，保留无坐标观测。"""
        lock = getattr(self, '_discovery_fix_lock', None)
        if lock is not None:
            with lock:
                self._discovery_fix_pending = None
        return False

    def _discovery_fix_job(self, frame, stamp, prior, radius, source):
        return _DiscoveryFixResult(self._fix_job(frame, stamp, prior, radius), source)

    def _submit_fix(self, frame, stamp, prior, radius, now):
        # worker 的 idle 仍可能带着上一帧结果；先消费，避免新任务覆盖旧候选或挤掉一次投票。
        ready = self.pipeline.fix.take()
        if ready is not None:
            self._on_fix(ready)
        token, _ = self._refresh_endpoint(now)
        if token is None:
            submitted = self.pipeline.fix.submit(self._fix_job, frame, stamp, prior, radius)
        else:
            # 同帧只提交一次；许可先预留，仅当前有效局部成功可归还，暂停/过期不退。
            if stamp in self._endpoint_stamps:
                return False
            fresh = (token.stopped_at + 0.05 <= stamp <= now
                     and now - stamp <= self.bcfg.arrival_fix_max_age)
            retry = fresh and self._endpoint_reserved < self.ENDPOINT_GLOBAL_LIMIT
            if retry:
                self._endpoint_reserved += 1
            self._endpoint_pending = (token, stamp)
            submitted = self.pipeline.fix.submit(self._endpoint_fix_job, frame, stamp, prior, radius,
                                                  token, retry, self._endpoint_cancel)
            if submitted:
                self._endpoint_stamps.add(stamp)
                if retry:
                    self.auto_report["stats"]["endpoint_global_reserved"] += 1
            else:
                self._endpoint_pending = None
                if retry:
                    self._endpoint_reserved -= 1
        if submitted:
            self._last_fix_submit = now
        return submitted

    def _invalidate_endpoint(self):
        """主线程撤销未消费候选；worker 只读取消信号，不读取可变的 brain/est。"""
        if self._endpoint_cancel is not None:
            self._endpoint_cancel.set()
        self._endpoint_generation += 1
        self._endpoint_token = self._endpoint_cancel = self._endpoint_pending = None

    def _refresh_endpoint(self, now):
        brain = self.brain
        wp = brain.target
        stopped = brain._stopped_at
        deadline = getattr(brain, "_endpoint_deadline", None)
        if deadline is None and stopped is not None:
            deadline = stopped + self.bcfg.stopped_wait_s + 1.0
        reason = ""
        if self._endpoint_suspended:
            reason = "suspended"
        elif self.backend != "sift" or not self.bcfg.minimap_endpoint:
            reason = "disabled"
        elif wp is None or not wp.final or wp.must_reach:
            reason = "not_optional_endpoint"
        elif brain.phase != "stopped" or stopped is None:
            reason = "not_stopped"
        elif self.act.holding or self.est.heading.holding:
            reason = "holding"
        elif not (math.isfinite(stopped) and math.isfinite(deadline) and stopped <= now < deadline):
            reason = "timeout"
        else:
            st = self.est.state(now)
            if st.holding or not math.isfinite(st.speed) or st.speed > self.bcfg.stop_speed_m * self.units:
                reason = "moving"
        if reason:
            if self._endpoint_token is not None:
                self._invalidate_endpoint()
            return None, reason
        # 硬截止时刻标识整个 STOPPED episode；速度回弹只更新 proof 起点，不重置 3 次额度。
        episode = (brain.cursor, deadline)
        if episode != self._endpoint_episode:
            self._endpoint_episode = episode
            self._endpoint_reserved = 0
            self._endpoint_stamps.clear()
        token = _EndpointToken(brain.cursor, stopped, deadline, self.act.stats["holds"],
                               self._endpoint_generation)
        if token != self._endpoint_token:
            self._invalidate_endpoint()
            token = _EndpointToken(brain.cursor, stopped, deadline, self.act.stats["holds"],
                                   self._endpoint_generation)
            self._endpoint_token = token
            self._endpoint_cancel = threading.Event()
        return token, ""

    def _fix_prior(self, stamp):
        x, P = self.est.pos.state_at(stamp)
        sigma = math.sqrt(max(float(P[0, 0]), float(P[1, 1]), 0.0))
        U = self.units
        radius = min(85.0 * U, max(10.0 * U, 3.0 * sigma + 6.0 * U))
        setter = getattr(self.localizer, "set_motion_hint", None)
        if callable(setter):
            hdg = getattr(getattr(self.est, "heading", None), "arrow_heading", None)
            setter(heading_deg=hdg)
        return (float(x[0]), float(x[1])), radius

    def _fix_job(self, frame, stamp, prior, radius):
        """定位线程：只碰 ``self.localizer``（定位线程独占；暂停后主线程才可用它做全局重定位）。"""
        try:
            fix = self.localizer.locate(frame, stamp, prior=prior, search_radius=radius)
        except Exception as exc:  # noqa: BLE001 - 单帧定位失败不是飞行故障
            fix = Fix(None, math.inf, stamp, backend=self.backend, reason=f"error:{type(exc).__name__}")
            self._query_mask_diagnostics = None
        else:
            self._snapshot_query_mask(stamp)
        return fix

    def _snapshot_query_mask(self, stamp):
        """定位所有者发布标量快照；不把帧、mask 或新字段塞进 Fix。"""
        source = getattr(self.localizer, "last_query_mask", None)
        counts = ("ring_pixels", "valid_pixels", "excluded_pixels")
        if (not isinstance(source, dict) or type(source.get("enabled")) is not bool
                or any(type(source.get(key)) is not int for key in counts)):
            self._query_mask_diagnostics = None
            return
        self._query_mask_diagnostics = dict(captured_at=float(stamp), enabled=source["enabled"],
                                            **{key: source[key] for key in counts})

    def _endpoint_fix_job(self, frame, stamp, prior, radius, token, retry, cancelled):
        """同一 worker、同一采集帧至多补搜一次；不放宽 SIFT 门，也不合成定位分数。"""
        local = self._fix_job(frame, stamp, prior, radius)
        if local.backend == 'sift_scale_guarded':
            local = replace(local, accepted=False, reason='scale_retry_not_endpoint_evidence')
        fix, attempted = local, False
        if local.accepted:
            reason = "local_accepted"
        elif cancelled.is_set():
            reason = "stale_token"
        elif self.clock.perf_counter() >= token.deadline:
            reason = "timeout"
        elif not retry:
            reason = "retry_not_reserved"
        else:
            attempted = True
            fix = self._fix_job(frame, stamp, None, None)
            reason = "global_accepted" if fix.accepted else "global_rejected"
            if self.clock.perf_counter() >= token.deadline:
                reason = "timeout"
            elif cancelled.is_set():
                reason = "stale_token"
        local_reason = local.reason or ("accepted" if local.accepted else "rejected")
        return _EndpointFixResult(token, stamp, fix, attempted, retry, local_reason, reason)

    def _optional_world_range(self, frame, source, journal, *, submit):
        """可选增强不读新截图、不参与导航成功条件；失败保留小地图链。"""
        if getattr(getattr(self, 'brain', None), '_reconfirm', None) is not None:
            return
        try:
            probe = getattr(self, '_world_range_probe', None)
            if probe is not None:
                journal.accept_world_range(probe.take(), terrain_alt=getattr(self, '_terrain_alt', None))
            if submit and source is not None:
                if probe is None:
                    # 独立OCR实例惰性在可选worker加载，不竞争导航OCR的RLock。
                    from src.perception.world_range import WorldRangeProbe
                    from src.perception.range_ocr import IndependentRangeOCR
                    root = getattr(self.task, 'storage_root', None)
                    if root is None:
                        return
                    ocr = IndependentRangeOCR(model_dir=Path(root)/'local-ocr', assets_dir=Path(root)/'assets')
                    probe = self._world_range_probe = WorldRangeProbe(ocr, clock=self.clock)
                probe.submit(frame, source)
        except Exception as exc:
            journal.report['world_range_enhancement'] = dict(status='degraded',
                reason=type(exc).__name__, optional=True, fallback='minimap_unchanged')

    def _slow_job(self, frame, stamp, pose, pose_error, source_context=None):
        """慢线程：界面/飞行判定写守卫缓存，然后识别奇波图标与 HUD（OCR 只在本线程用）。"""
        task = self.task
        started = time.perf_counter()
        errors = []
        try:
            screen = task._diagnostic_screen(frame)
        except Exception as exc:  # noqa: BLE001
            screen, errors = "error", [f"screen:{type(exc).__name__}"]
        try:
            flight = self._flight_status(frame)
        except Exception as exc:  # noqa: BLE001
            flight = "error"
            errors.append(f"flight:{type(exc).__name__}")
        # v77 快速扫描切人后 0.85s 内飞行 HUD 会播放下方浮现动画导致短暂读成 ground；界面仍为 world 时做防抖
        sp = getattr(self, "_scan_pulse", None)
        if screen == "world" and flight == "ground" and sp is not None and sp.in_hud_debounce(stamp):
            flight = "airborne"
        self.guard.update(stamp, screen, flight)
        judged = time.perf_counter()
        if screen == "world":
            task._patrol_last_world_frame = frame
            task._patrol_last_world_stamp = stamp
            try:
                from src.perception.debug_overlay import get_debug_overlay
                ov_enabled = bool(getattr(task, 'config', {}).get('识别框叠加显示', False))
                ov = get_debug_overlay()
                ov.set_enabled(ov_enabled)
                if ov_enabled:
                    get_hwnd = getattr(task, 'get_game_hwnd', None)
                    hwnd_val = get_hwnd() if callable(get_hwnd) else getattr(getattr(task, 'hwnd', None), 'hwnd', None)
                    if hwnd_val:
                        ov.update_layer("hwnd_sync", (), hwnd=int(hwnd_val), frame_size=(frame.shape[1], frame.shape[0]))
            except Exception:
                pass
            with self.pipeline.report_lock:
                try:
                    journal = getattr(task, '_discoveries', None)
                    paired_mode = (journal is not None and getattr(journal, 'site_binding_enabled', False)
                                   and getattr(journal, 'site_binding_variant', 'catalog') == 'catalog_site')
                    if journal is not None and getattr(journal, 'site_binding_enabled', False):
                        journal.drain_binding_fixes()
                    sp = getattr(self, '_scan_pulse', None)
                    now_pulse = self.clock.perf_counter()
                    in_ripple = bool(sp is not None and sp.in_ripple_window(now_pulse))
                    if paired_mode:
                        # 识别与定位共享主线程选源；优先处理本帧小地图，再结算上一帧可选浮标，避免浮标反挤掉当前帧。
                        pairing = journal.report.setdefault('discovery_frame_pairing',
                            dict(version='shared-source-sampling-v3', captured_frames=0,
                                 skipped_cadence=0, skipped_stale=0, skipped_ripple=0))
                        now = now_pulse
                        if in_ripple:
                            pairing['skipped_ripple'] = pairing.get('skipped_ripple', 0) + 1
                        elif not 0 <= now - stamp <= .85:
                            pairing['skipped_stale'] += 1
                        elif ((source_context is not None
                               and source_context.get('discovery_sample') is False)
                              or stamp-getattr(self, '_last_discovery_capture_stamp', -math.inf) < .12):
                            pairing['skipped_cadence'] += 1
                        else:
                            kwargs = {} if source_context is None else {'source_context': source_context}
                            task._special_capture(frame, force=True, pose=pose, pose_error=pose_error,
                                pose_verified=False, frame_stamp=stamp, **kwargs)
                            # 模型异步结果尚未提交时也可看浮标；probe自己限流，不能依赖上一帧统计。
                            self._optional_world_range(frame, source_context, journal, submit=True)
                            self._last_discovery_capture_stamp = stamp
                            pairing.update(captured_frames=pairing['captured_frames']+1,
                                last_frame_id=(source_context or {}).get('frame_id'), captured_at=stamp,
                                consumed_age_seconds=now-stamp)
                        if in_ripple or not 0 <= now - stamp <= .85:
                            self._optional_world_range(frame, source_context, journal, submit=False)
                    elif not in_ripple:
                        kwargs = {} if source_context is None else {'source_context': source_context}
                        task._special_capture(frame, pose=pose, pose_error=pose_error, pose_verified=False,
                                              frame_stamp=stamp, **kwargs)
                        # v77 快速扫描开启时同步启用异步 3D 浮标测距，把 60~100m 贴边目标结合 Z 轴单帧投影为精确坐标
                        if journal is not None and bool(getattr(task, 'config', {}).get('快速扫描刷新', False)):
                            self._optional_world_range(frame, source_context, journal, submit=(source_context is not None))
                except Exception as exc:  # noqa: BLE001 - 识别失败不影响导航
                    errors.append(f"special:{type(exc).__name__}: {exc}")
                try:
                    is_airborne = (flight == "airborne")
                    brain_phase = getattr(getattr(self, 'brain', None), 'phase', None)
                    est_heading = getattr(getattr(self, 'est', None), 'heading', None)
                    is_steady_cruise = (
                        is_airborne
                        and brain_phase == 'cruise'
                        and bool(getattr(est_heading, 'holding', False))
                        and not getattr(self, '_vertical', None)
                    )
                    task._publish_hud(
                        frame,
                        airborne=is_airborne,
                        captured_at=stamp,
                        frame_id=(source_context or {}).get('frame_id'),
                        steady_cruise=is_steady_cruise,
                    )
                except TypeError:
                    try:
                        task._publish_hud(frame, airborne=(flight == "airborne"), captured_at=stamp)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"hud:{type(exc).__name__}: {exc}")
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"hud:{type(exc).__name__}: {exc}")
        return dict(stamp=stamp, screen=screen, flight=flight, errors=errors,
                    judge_s=judged - started, total_s=time.perf_counter() - started)

    def _collect(self):
        self._refresh_endpoint(self.clock.perf_counter())
        fix = self.pipeline.fix.take()
        if fix is not None:
            self._on_fix(fix)
        slow = self.pipeline.slow.take()
        if slow is not None:
            self._on_slow(slow)

    def _on_endpoint_fix(self, result):
        stats = self.auto_report["stats"]
        stats["endpoint_local_attempts"] += 1
        local_reason = result.local_reason
        reasons = stats["endpoint_local_reasons"]
        reasons[local_reason] = reasons.get(local_reason, 0) + 1
        if result.global_attempted:
            stats["endpoint_global_attempts"] += 1
            global_reason = result.fix.reason or ("accepted" if result.fix.accepted else "rejected")
            reasons = stats["endpoint_global_reasons"]
            reasons[global_reason] = reasons.get(global_reason, 0) + 1
        now = self.clock.perf_counter()
        token, invalid = self._refresh_endpoint(now)
        pending = self._endpoint_pending == (result.token, result.captured_at)
        if pending:
            self._endpoint_pending = None
        reason = result.reason
        refunded = False
        if now >= result.token.deadline:
            reason = "timeout"
            stats["endpoint_timeouts"] += 1
        elif token != result.token or not pending:
            reason = "stale_token"
            stats["endpoint_stale_tokens"] += 1
        elif (result.fix.captured_at != result.captured_at
              or not result.token.stopped_at + 0.05 <= result.captured_at <= now
              or now - result.captured_at > self.bcfg.arrival_fix_max_age):
            reason = "stale_frame"
        else:
            if (result.retry_reserved and not result.global_attempted and result.fix.accepted
                    and reason == "local_accepted"
                    and self._endpoint_episode == (result.token.cursor, result.token.deadline)):
                # 只归还本次有效结果未使用的全局许可；消费凭证已取走，重复/旧代次不能退款。
                self._endpoint_reserved -= 1
                stats["endpoint_global_refunded"] = stats.get("endpoint_global_refunded", 0) + 1
                refunded = True
            fused = self._on_fix(result.fix)
            if result.fix.accepted and not fused:
                reason = "kf_rejected"
        reasons = stats["endpoint_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1
        self._event(dict(event="endpoint_fix", at=now, captured_at=result.captured_at,
                         token=asdict(result.token), global_attempted=result.global_attempted,
                         retry_reserved=result.retry_reserved, reservation_refunded=refunded,
                         local_reason=local_reason, result_reason=result.fix.reason, reason=reason,
                         invalid=invalid))

    def _on_fix(self, fix):
        if isinstance(fix, _DiscoveryFixResult):
            journal = getattr(self.task, '_discoveries', None)
            if journal is None:
                return False
            source, raw = fix.source, fix.fix
            if raw.backend == 'sift_scale_guarded':
                return False
            diagnostics = journal.report.setdefault('discovery_fix_requests',
                dict(completed=0, accepted=0, rejected={}))
            diagnostics['completed'] += 1
            if (raw.captured_at != source.get('captured_at')
                    or source.get('route_id') != getattr(self.task, '_patrol_active_route_id', None)
                    or source.get('icon_epoch') != journal.shared_icon_epoch
                    or not 0 <= self.clock.perf_counter()-raw.captured_at <= .75):
                reason = 'source_context_changed_or_stale'
            elif raw.accepted:
                journal.accept_binding_fix(raw, report_lock=self.pipeline.report_lock)
                diagnostics['accepted'] += 1
                return True
            else:
                reason = raw.reason or 'rejected'
                journal.accept_binding_fix(raw, report_lock=self.pipeline.report_lock)
            diagnostics['rejected'][reason] = diagnostics['rejected'].get(reason, 0)+1
            return False
        if isinstance(fix, _EndpointFixResult):
            return self._on_endpoint_fix(fix)
        stats = self.auto_report["stats"]
        calib = self.report["calibration_strategy"]
        stats["fixes"] += 1
        calib["minimap_attempts"] += 1
        self._tick_fix = fix
        self._timing("fix", fix.elapsed)
        if fix.backend == 'sift_scale_guarded':
            # 尺度备用只供当前导航复核，不能绕三拒reset、进入发现实测或当独立镜头证据。
            if not fix.accepted:
                return False
            stats['scale_retry_candidates'] = stats.get('scale_retry_candidates', 0)+1
            if self.est.observe_fix(fix, source='sift_scale_guarded', allow_reset=False):
                stats['scale_retry_fused'] = stats.get('scale_retry_fused', 0)+1
                return True
            return False
        if not fix.accepted:
            key = fix.reason or "rejected"
            stats["fix_reasons"][key] = stats["fix_reasons"].get(key, 0) + 1
            journal = getattr(self.task, '_discoveries', None)
            if journal is not None and getattr(journal, 'site_binding_enabled', False):
                journal.accept_binding_fix(fix, report_lock=self.pipeline.report_lock)
            return
        stats["fixes_accepted"] += 1
        calib["minimap_accepted"] += 1
        self.task._minimap_localizations = getattr(self.task, "_minimap_localizations", 0) + 1
        self._raw_fixes.append((fix.captured_at, tuple(fix.position)))
        # 原生测量的独立发现旁路；不依赖本 tick 的临时值或是否开启影子模块。
        journal = getattr(self.task, '_discoveries', None)
        if journal is not None and getattr(journal, 'site_binding_enabled', False) and self.backend == 'sift':
            try:
                journal.accept_binding_fix(fix, report_lock=self.pipeline.report_lock)
            except Exception as exc:  # 目录显示失败不能改变原控制返回/融合路径。
                journal.report['fixed_site_binding']['diagnostics'] = dict(
                    status='source_fix_error', reason=type(exc).__name__)
        if self.est.observe_fix(fix, source="sift"):
            stats["fixes_fused"] += 1
            from skibo.hud_evidence import remember_source_fix
            remember_source_fix(self.task, fix.position, fix.captured_at, source='autopilot_sift_fused')
            return True
        return False

    def _on_slow(self, result):
        stats = self.auto_report["stats"]
        stats["slow_jobs"] += 1
        for key, value in (("slow_screens", result["screen"]), ("slow_flight", result["flight"])):
            stats[key][value] = stats[key].get(value, 0) + 1
        self._timing("slow_judge", result["judge_s"])
        self._timing("slow_total", result["total_s"])
        for error in result["errors"]:
            kind = error.split(":")[0]
            stats["slow_errors"][kind] = stats["slow_errors"].get(kind, 0) + 1
            if kind not in self._errors_logged:
                self._errors_logged.add(kind)
                self.task.log_info(f"{self.scheme_label} 慢线程识别跳过（只记一次）：{error}")

    # ── 守卫与安全 ──

    def _guard_check(self, now):
        verdict = self.guard.verdict()
        # 使用同锁快照的采样时刻；slow worker/act.strict 在 tick 中途看到的新鲜
        # 正判也属于有效证据，不能只用上一次 tick 恰好采到正判的时间计超时。
        now = verdict.sampled_at
        if verdict.last_fresh_at is not None:
            self._guard_ok_at = verdict.last_fresh_at
            self._guard_seen = True
        since = self._guard_ok_at if self._guard_seen else self._resumed_at
        stale = now - since
        self.auto_report["guard"] = jsonable(dict(asdict(verdict), stale_seconds=stale,
                                                   positive_age=None if verdict.positive_stamp is None
                                                   else now - verdict.positive_stamp))
        if verdict.fresh:
            return
        # 已派发边飞边调期间，若画面仍在世界界面（未切进菜单/大地图/加载），放宽瞬时飞行标识抖动，
        # 避免单帧 flight=ground 误杀整段平滑升降（需连续 5 帧确认才松键中止）。
        vertical_active = getattr(self, "_vertical", None) is not None
        real_screen_exit = verdict.screen in ("menu", "map", "bigmap", "loading", "dialog")
        if vertical_active and not real_screen_exit:
            if verdict.negatives >= 5:
                if self.act.holding:
                    self._release(now, "guard_negative")
                if self._guard_seen or now - self._resumed_at > self._grace:
                    raise NavigationError(f"飞行状态异常：连续 {verdict.negatives} 帧判定 {verdict.flight}（界面={verdict.screen}）")
            return
        # 首个否定/loading 即松键；连续两帧否定沿用原中止规则，不允许旧正判续持。
        if verdict.negatives and self.act.holding:
            self._release(now, "guard_negative")
        if verdict.negatives >= 2:
            if self._guard_seen or now - self._resumed_at > self._grace:
                raise NavigationError(f"飞行状态异常：连续 {verdict.negatives} 帧判定 {verdict.flight}（界面={verdict.screen}）")
        if self.act.holding and stale > self.GUARD_STALE_RELEASE:
            self._release(now, "guard_stale")
        limit = self.GUARD_STALE_ABORT if self._guard_seen else self._grace
        if stale > limit:
            raise NavigationError(f"{self.scheme_label} 守卫结论 {stale:.1f}s 未更新（界面={verdict.screen} "
                                  f"飞行={verdict.flight}）；安全停止")

    def _release(self, now, reason):
        """守卫/缺帧时只松键滑行（此刻没有新鲜的世界帧，不点 S）。"""
        requested_at = self.clock.perf_counter()
        before = self.act.heartbeat_snapshot()
        actual = self.act.holding
        was = self.est.heading.holding or actual
        self.act._require_active()  # holding 的验证若已发现硬故障，不能伪装成正常软释放。
        self.act.release()
        released_at = self.clock.perf_counter()
        if was:
            self.est.on_hold(False, released_at)
            self.brain.resume(released_at, reason)
            self.auto_report["stats"]["guard_releases"] += 1
            self._event(dict(event="released", at=released_at, requested_at=requested_at, reason=reason,
                             input_before=before, input_after=self.act.heartbeat_snapshot()))

    def _skippable(self):
        wp = self.brain.target
        return wp is not None and self.bcfg.allow_skip and not wp.must_reach and not wp.final

    def _safety(self, now, st, cmd):
        """独立安全判据：持 W 前检查已知边界包络，持 W 中检查是否卡住。"""
        if not cmd.hold:
            return cmd
        verdict = self._envelope(st)
        if self.recovery_enabled or self.settled_course_enabled:
            recovery_verdict = self._recovery_envelope(st, cmd)
            if recovery_verdict == "geometry" or verdict == "ok":
                verdict = recovery_verdict
        reason = None
        if verdict == "uncertainty":
            if self._envelope_cursor == self.brain.cursor:
                self._envelope_anchors += 1
            else:
                self._envelope_cursor, self._envelope_anchors = self.brain.cursor, 1
            if self._envelope_anchors > self.MAX_ENVELOPE_ANCHORS:
                verdict = "geometry"
            else:
                reason = "envelope_uncertainty"
        if verdict == "geometry":
            self.auto_report["stats"]["envelope"] += 1
            if not self._skippable():
                raise NavigationError(f"{self.scheme_label} 航段越过已知边界/障碍安全包络；请在地图工作台把该段航线移离边界")
            self._event(dict(event="envelope_geometry", at=now, cursor=self.brain.cursor))
            self.brain.interrupt(now, "envelope_geometry", skip=True)
            return self.brain.tick(now, st, list(self.est.recent_fixes))
        if reason is None and self._stuck(now, st):
            self.auto_report["stats"]["stuck"] += 1
            reason = "stuck"
        if reason is not None:
            self._event(dict(event="safety_interrupt", at=now, reason=reason, cursor=self.brain.cursor))
            self.brain.interrupt(now, reason)
            return self.brain.tick(now, st, list(self.est.recent_fixes))
        return cmd

    def _envelope(self, st):
        """``ok`` / ``uncertainty``（几何够宽，只是定位误差大）/ ``geometry``（越界或贴边）。

        与方案 A 同一判据：本窗终点与前视点的连线必须在已知边界内，且离边界 ≥ 2m + 定位误差
        （终点再加半窗余量）。角色朝向尚未跟上镜头时两个方向都检查。
        """
        controller = self.controller
        if not (callable(getattr(controller, "safe_leg", None)) and callable(getattr(controller, "clearance", None))):
            return "geometry"
        U = self.units
        p = Point(*st.position)
        window = 0.6
        reach = max(st.speed, 1.15 * self.speed * st.speed_gain) * window
        headings = {round(st.camera_yaw, 1)}
        if st.character_heading is not None:
            headings.add(round(st.character_heading, 1))
        a, b = self.brain.leg()
        tt, _, length = project(st.position, a, b)
        ahead = min(length, tt * length + self.LEG_LOOKAHEAD_M * U)
        aim = (Point(a[0] + (b[0] - a[0]) * ahead / length, a[1] + (b[1] - a[1]) * ahead / length)
               if length > 1e-6 else Point(*b))
        steps = [Point(p.x + reach * ux, p.y + reach * uy) for ux, uy in (unit(h) for h in headings)]
        if not controller.safe_leg(p, aim) or not all(controller.safe_leg(p, q) for q in steps):
            return "geometry"
        here = controller.clearance(p)
        nearest = min(controller.clearance(q) for q in steps)
        reserve = 0.5 * reach

        def fits(error):
            margin = 2.0 * U + error
            return here >= margin and nearest >= margin + reserve

        if fits(st.position_sigma):
            return "ok"
        anchored = self.ANCHORED_ERROR_M * U
        if st.position_sigma > 1.5 * anchored and fits(anchored):
            return "uncertainty"
        return "geometry"

    def _recovery_envelope(self, st, cmd):
        """恢复目标及本tick转向扫过的方向必须仍在已知安全区内。"""
        controller = self.controller
        if not (callable(getattr(controller, 'safe_leg', None)) and callable(getattr(controller, 'clearance', None))):
            return "geometry"
        p = Point(*st.position)
        target = self.brain.safety_target()
        U = self.units
        reach = max(st.speed, 1.15*self.speed*st.speed_gain)*.6
        future = st.camera_yaw-cmd.yaw_pixels/st.pixels_per_degree
        origin = st.arrow_heading if st.arrow_heading is not None else st.character_heading
        origin = st.camera_yaw if origin is None else origin
        gap = (future-origin+180.) % 360.-180.
        count = max(1, int(math.ceil(abs(gap)/15.)))
        headings = [st.camera_yaw] + [origin+gap*i/count for i in range(count+1)]
        steps = [Point(p.x+reach*ux, p.y+reach*uy) for ux, uy in (unit(h) for h in headings)]
        if not all(controller.safe_leg(p, q) for q in steps):
            return "geometry"
        if target is not None and not controller.safe_leg(p, Point(*target)):
            return "geometry"
        here = controller.clearance(p)
        nearest = min(controller.clearance(q) for q in steps)
        target_clearance = math.inf if target is None else controller.clearance(Point(*target))

        def fits(error):
            margin = 2.*U+error
            return here >= margin and nearest >= margin+.5*reach and target_clearance >= margin

        if fits(st.position_sigma):
            return "ok"
        anchored = self.ANCHORED_ERROR_M*U
        return "uncertainty" if st.position_sigma > 1.5*anchored and fits(anchored) else "geometry"

    def _stuck(self, now, st):
        """持 W ≥2s、估计应走 ≥8m，最近 ≥1.2s 内小地图定位或视觉里程计却几乎不动（撞墙防盲推）。"""
        hold_since = self.est.heading.hold_since
        if not st.holding or hold_since is None or now - hold_since < self.STUCK_HOLD_S:
            return False
        since = max(hold_since + 0.5, now - self.STUCK_WINDOW_S)
        U = self.units
        # 1) 原始 SIFT 小地图定位存在时，以 SIFT 实测位移为准
        recent = [f for f in self._raw_fixes if f[0] >= since]
        if len(recent) >= 2 and recent[-1][0] - recent[0][0] >= self.STUCK_MIN_SPAN_S:
            moved = math.dist(recent[0][1], recent[-1][1])
            expected = self.speed * st.speed_gain * (recent[-1][0] - recent[0][0])
            return expected >= self.STUCK_EXPECTED_M * U and moved <= self.STUCK_MOVED_M * U
        # 2) 仅在撞墙飘窗导致无新 SIFT 定位时，才用小地图光流/VO 累计位移兜底抓撞墙
        vo_recent = [v for v in (getattr(self, '_vo_motion_buf', None) or ()) if v[0] >= since]
        if len(vo_recent) >= 5 and vo_recent[-1][0] - vo_recent[0][0] >= self.STUCK_MIN_SPAN_S:
            vo_moved = sum(v[1] for v in vo_recent)
            vo_expected = self.speed * st.speed_gain * (vo_recent[-1][0] - vo_recent[0][0])
            return vo_expected >= self.STUCK_EXPECTED_M * U and vo_moved <= self.STUCK_MOVED_M * 1.25 * U
        # 3) 当 SIFT 飘窗失锁且 VO 因零位移掩膜无输出时，用小地图外环零位移相关性兜底抓撞墙
        fbuf = getattr(self, '_minimap_freeze_buf', None)
        if fbuf and len(fbuf) >= 3:
            f_recent = [f for f in fbuf if f[0] >= since]
            if len(f_recent) >= 3:
                t_cur, v_cur = f_recent[-1]
                mid = [f for f in f_recent if 0.45 <= t_cur - f[0] <= 0.85]
                old = [f for f in f_recent if 1.0 <= t_cur - f[0] <= 1.8]
                if mid and old:
                    dt_span = t_cur - old[0][0]
                    expected = self.speed * st.speed_gain * dt_span
                    if expected >= self.STUCK_EXPECTED_M * U:
                        c_mid = float(np.dot(v_cur, mid[-1][1]))
                        c_old = float(np.dot(v_cur, old[0][1]))
                        if c_mid >= 0.93 and c_old >= 0.93:
                            return True
        return False

    # ── 执行 ──

    def _actuate(self, now, st, cmd):
        # 恢复成功202的执行顺序：先镜头，再按决策续持/刹车/释放。
        if cmd.yaw_pixels and self.act.yaw(cmd.yaw_pixels):
            completed = self.clock.perf_counter()
            self.est.on_mouse(cmd.yaw_pixels, completed)
            self._event(dict(event="yaw_dispatched", at=completed, requested_at=now,
                             pixels=cmd.yaw_pixels, cursor=self.brain.cursor))
        holding = self.est.heading.holding
        retry_brake = (cmd.brake and not holding and self.settled_course_enabled
                       and self.brain.pending_brake(self.clock.perf_counter()))
        if cmd.brake and (holding or retry_brake):
            released_at = self.clock.perf_counter()
            tapped = self.act.brake()
            if tapped:
                self.est.on_brake(released_at, self.brake_seconds + 0.06)
                if self.settled_course_enabled:
                    self.brain.on_brake_completed(self.clock.perf_counter())
            else:
                self.est.on_hold(False, released_at)
            self._event(dict(event="brake", at=released_at, completed_at=self.clock.perf_counter(),
                             cursor=self.brain.cursor, tapped=tapped, retried_after_release=retry_brake,
                             timestamp_basis="dispatch_call_bounds"))
        elif cmd.hold:
            if cmd.continue_only:
                self.act.hold(self.clock.perf_counter(), allow_start=False)
                return
            if self.act.hold(self.clock.perf_counter()) and not holding:
                pressed = self.clock.perf_counter()
                self.est.on_hold(True, pressed)
                self._event(dict(event="W_started", at=pressed, requested_at=now,
                                 cursor=self.brain.cursor, timestamp_basis="dispatch_completed",
                                 input=self.act.heartbeat_snapshot()))
        elif holding:
            self.act.release()
            released = self.clock.perf_counter()
            self.est.on_hold(False, released)
            self._event(dict(event="W_released", at=released, requested_at=now,
                             cursor=self.brain.cursor, timestamp_basis="dispatch_completed"))

    # ── 报告与界面 ──

    def _sync_brain(self, now):
        self._refresh_endpoint(now)
        brain = self.brain
        for record in brain.passed[self._brain_passed_seen:]:
            self._record_pass(record)
        self._brain_passed_seen = len(brain.passed)
        events, brain.events = brain.events, []
        for row in self.est.drain_events() + events:
            self._event(row)
        if brain.cursor != self.cursor:
            self.cursor = brain.cursor
            self._raw_fixes.clear()

    def _record_pass(self, record):
        row = jsonable(dict(record))
        self.passed.append(row)
        if self.recorder is not None:
            self.recorder.event(dict(event="passed", **row))

    def _event(self, row):
        name = str(row.get("event", "?"))
        counts = self.auto_report["event_counts"]
        counts[name] = counts.get(name, 0) + 1
        if self.recorder is not None:
            self.recorder.event(row)
        if name in QUIET_EVENTS and counts[name] > 20:
            return
        events = self.auto_report["events"]
        if len(events) < self.MAX_EVENTS:
            events.append(jsonable(row))
        elif len(events) == self.MAX_EVENTS:
            events.append(dict(event="events_truncated", at=row.get("at")))

    def _timed(self, name, fn, *args):
        started = self.clock.perf_counter()
        try:
            return fn(*args)
        finally:
            elapsed = self.clock.perf_counter() - started
            self._timing(name, elapsed)
            self.auto_report.setdefault("last_tick_timing", {})[name] = elapsed

    def _timing(self, name, seconds):
        row = self.auto_report["timing"].setdefault(name, dict(count=0, total_seconds=0.0, max_seconds=0.0))
        seconds = max(0.0, float(seconds))
        row["count"] += 1
        row["total_seconds"] += seconds
        row["max_seconds"] = max(row["max_seconds"], seconds)

    def _publish(self, now, st, *, force=False):
        task = self.task
        task._special_pose = st.position
        task._special_pose_error = st.position_sigma
        task._special_pose_verified = False
        self.controller.heading = st.camera_yaw
        if not force and now - self._last_publish_at < self.PUBLISH_INTERVAL:
            return
        lock = self.pipeline.report_lock if self.pipeline is not None else None
        if lock is not None and not lock.acquire(timeout=0.0 if force else 0.02):
            if not force:
                return
            lock = None
        try:
            self._last_publish_at = now
            wp = self.brain.target
            self.report.update(route_cursor=self.cursor, pulse_count=self.counter,
                               current_target=self.route[self.cursor] if self.cursor < len(self.route) else None)
            stage = PHASES.get(self.brain.phase, self.brain.phase)
            if stage != self._stage:
                self._stage = stage
                task._first_stage(f"{self.scheme_label}：{stage}（航点 {min(self.cursor + 1, len(self.route))}/{len(self.route)}）")
            position = Point(*st.position)
            from skibo.live_trajectory import runner_metadata
            task._patrol_trace(position, st.position_sigma, "estimated", label=f"autopilot:{self.cursor}",
                               captured_at=now, input_frame=runner_metadata(self, now, st))
            self._visit_path.append(position)
            self._visit_uncertainty = max(self._visit_uncertainty, st.position_sigma)
            if self._visit_flushed_at is None:
                self._visit_flushed_at = now
            elif force or now - self._visit_flushed_at >= self.VISIT_FLUSH_SECONDS:
                self._flush_visits(now, break_line=force)
            self._sync_report(st)
        finally:
            if lock is not None:
                lock.release()
        fresh = st.last_fix_at is not None and now - st.last_fix_at <= 1.5
        task.info_set("当前坐标", f"{st.position[0]:.1f}, {st.position[1]:.1f}")
        task.info_set("当前朝向", "未确认" if st.character_heading is None else f"{st.character_heading:.1f}°")
        task.info_set("镜头先验", f"{st.camera_yaw:.1f}°（方案 {self.scheme_letter} 估计）")
        task.info_set("当前航点", f"{min(self.cursor + 1, len(self.route)):02d}/{len(self.route):02d}"
                      + ("" if wp is None else f"（半径 {wp.radius / self.units:.0f}m）"))
        task.info_set("扫描进度", f"{min(self.cursor, len(self.route))}/{len(self.route)}")
        task.info_set("配准状态", "观测" if fresh else "推算")

    def _flush_visits(self, now=None, *, break_line=False):
        record = getattr(self.task, "_record_path_visits", None)
        path = self._visit_path
        if callable(record) and len(path) >= 2:
            ids = record(list(path), self._visit_uncertainty, f"autopilot_path:{self.cursor}")
            if ids:
                self._event(dict(event="path_visits", at=now, points=len(path), visited=len(ids)))
        self._visit_path = [] if break_line or not path else [path[-1]]
        self._visit_uncertainty = 0.0 if not self._visit_path else self._visit_uncertainty
        self._visit_flushed_at = now

    def _sync_report(self, st):
        rep = self.auto_report
        rep["navigation"] = jsonable(st.to_dict())
        bridge_quality = getattr(self.est, 'bridge_quality', None)
        if callable(bridge_quality):
            # 单快照，不复制帧、不逐 tick 追加事件；VO 一直常开，不等同于已启用跨水控制。
            snapshot = bridge_quality(st.t)
            query = getattr(self.localizer, 'last_query_mask', None)
            candidate = query.get('candidate') if isinstance(query, dict) else None
            snapshot['localizer_diagnostics'] = dict(candidate) if isinstance(candidate, dict) else None
            snapshot['absolute_missing_or_stale'] = (st.last_fix_at is None or st.t-st.last_fix_at > 1.5)
            rep['bridge_quality'] = jsonable(snapshot)
        diagnostic = self._query_mask_diagnostics
        if diagnostic is not None:
            rep["last_query_mask"] = dict(diagnostic)
        else:
            rep.pop("last_query_mask", None)
        rep["phase"] = self.brain.phase
        rep["cursor"] = self.cursor
        rep["reanchors"] = self._reanchors
        rep["actuator"] = dict(self.act.stats)
        rep["pipeline"] = dict(slow_completed=self.pipeline.slow.completed, slow_dropped=self.pipeline.slow.dropped,
                               fix_completed=self.pipeline.fix.completed, fix_dropped=self.pipeline.fix.dropped)
        if self.recorder is not None:
            rep["recorder"] = self.recorder.summary()

    def _record(self, now, st, cmd, frame, stamp):
        if self.recorder is None:
            return
        arrow, fix = self._tick_arrow, self._tick_fix
        row = dict(t=now, stamp=stamp, phase=self.brain.phase, cursor=self.cursor,
                   x=st.position[0], y=st.position[1], vx=st.velocity[0], vy=st.velocity[1],
                   sigma=st.position_sigma, speed=st.speed, camera=st.camera_yaw, camera_sigma=st.camera_sigma,
                   character=st.character_heading, character_sigma=st.character_sigma, turn_rate=st.turn_rate,
                   ppd=st.pixels_per_degree, gain=st.speed_gain, holding=st.holding,
                   hold=cmd.hold, yaw=cmd.yaw_pixels, brake=cmd.brake, request=cmd.request,
                   arrow=None if arrow is None else arrow.to_dict(),
                   fix=None if fix is None else fix.to_dict(), guard=self.auto_report.get("guard"),
                   input=self.act.heartbeat_snapshot(), input_service=self.auto_report.get("input_service"),
                   timing=dict(self.auto_report.get("last_tick_timing", {})))
        self.recorder.tick(row)
        if frame is not None and stamp is not None:
            self.recorder.image(frame, stamp)

    # ── 阻塞动作 ──

    def _request(self, cmd):
        if cmd.request == "done":
            return self._result("complete")
        if cmd.request == "fail":
            message = f"{self.scheme_label} 安全停止：" + (cmd.reason or "未知原因")
            if (cmd.route_failure is FailureCode.RECONFIRM_TIMEOUT and self.act.keys_released()
                    and not self.act.cancelled() and game_input_allowed(self.task)):
                confirmed = tuple(row['point_id'] for row in self.passed
                                  if row.get('kind') in ('minimap_endpoint_confirmed', 'bigmap_confirmed')
                                  and row.get('point_id'))
                raise RouteExecutionFailure(message, code=cmd.route_failure, cursor=self.brain.cursor,
                                            confirmed=confirmed, pulses=self.counter, report=self.auto_report)
            raise NavigationError(message)
        if cmd.request == "skip":
            self._skip(cmd.reason)
        elif cmd.request == "anchor":
            self._anchor(cmd.reason)
        elif cmd.request == "action":
            self._action()
        return None

    def _skip(self, reason):
        skipped = next((p for p in reversed(self.brain.passed) if p.get("kind") == "skipped"), None)
        index = skipped["cursor"] if skipped else max(0, self.brain.cursor - 1)
        entry = self.route[index]
        name = entry.get("name") or entry.get("point_id") or f"wp-{index + 1}"
        text = REASONS.get(reason, reason)
        self.task.log_info(f"【自动跳过失败航点】航点 {index + 1:02d}/{len(self.route)} ({name}) "
                           f"无法到达（原因: {text}），自动跳过前往下一航点", notify=True)
        self.auto_report["stats"]["skips"] += 1
        now = self.clock.perf_counter()
        self._event(dict(event="waypoint_skipped", at=now, cursor=index, reason=reason))
        self.brain.on_skip_done(now, self.est.state(now).position)

    def _halt(self):
        """阻塞动作前：松键、等两个后台线程停在帧边界，确认按键已松开。"""
        self._endpoint_suspended = True
        self._invalidate_endpoint()
        self.act.release()
        now = self.clock.perf_counter()
        if self.est.heading.holding:
            self.est.on_hold(False, now)
        if not self.pipeline.quiesce():
            raise NavigationError(f"{self.scheme_label} 后台识别线程未能及时暂停；不与开图 OCR 并发")
        self._collect()
        self._drain()
        with self.flight._lock:
            if self.flight._held_keys:
                raise NavigationError(f"{self.scheme_label} 按键释放未确认")
        with self.pipeline.report_lock:
            self._flush_visits(now, break_line=True)

    def _anchor(self, reason):
        task = self.task
        self._halt()
        if self._reanchors >= self.MAX_REANCHORS:
            raise NavigationError(f"{self.scheme_label} 本航线重锚次数上限；安全停止")
        self._reanchors += 1
        if self.strategy == "仅小地图":
            self._relocalize(reason)
            return
        label = f"autopilot_anchor_{self._reanchors}"
        task.log_info(f"{self.scheme_label} 大地图重锚：{REASONS.get(reason, reason)}（第 {self._reanchors} 次）")
        task._camera_bigmap_heading = None
        started = self.clock.perf_counter()
        first, _ = task._patrol_observe_with_retry(label, leave_map_open=True)
        self.clock.sleep(0.25)
        measurement, error = task._patrol_observe_with_retry(label + "_verify", leave_map_open=True)
        frames = 2
        if self.clock.perf_counter() - measurement.captured_at > 8.0:
            first = measurement
            measurement, error = task._patrol_observe_with_retry(label + "_verify_fresh", attempts=1,
                                                                 leave_map_open=True)
            frames += 1
        self._check_context()
        if (measurement.context != task._wasd_context or first.context != measurement.context
                or not first.verified or not measurement.verified
                or measurement.captured_at - first.captured_at < 0.2 or measurement.frame_id == first.frame_id):
            raise NavigationError(f"{self.scheme_label} 重锚缺少同会话两张不同采集时刻的已验证帧")
        if first.position.distance_to(measurement.position) > 3.0 * self.units:
            raise NavigationError(f"{self.scheme_label} 大地图停键后位置仍在变化或配准冲突；不确认终点")
        task._patrol_last_fix = (measurement, error)
        task._patrol_trace(measurement.position, error, "verified", label=label, captured_at=measurement.captured_at)
        task._patrol_record(measurement, error, label)
        with self.flight._lock:
            if self.flight._held_keys:
                raise NavigationError(f"{self.scheme_label} 关图前移动键未释放")
        task._first_transition("world")
        task._first_world_ready_at = self.clock.perf_counter()
        self.report["calibration_strategy"]["bigmap_midroute_fixes"] += 1
        position = measurement.position.as_tuple()
        self.est.observe_anchor(position, error, measurement.captured_at)
        self.brain.on_anchor(self.clock.perf_counter(), position, error, captured_at=measurement.captured_at)
        self.auto_report["stats"]["anchors"] += 1
        self._event(dict(event="bigmap_anchor", at=measurement.captured_at, reason=reason, x=position[0],
                         y=position[1], error=error, frames=frames,
                         jitter=first.position.distance_to(measurement.position),
                         seconds=self.clock.perf_counter() - started))
        self._raw_fixes.clear()
        self._stage = None
        self._resume()

    def _relocalize(self, reason):
        """仅小地图模式：停稳后无先验全局定位两次（≥0.2s、≤3m）作为新起点；不作到点证据。"""
        task, U = self.task, self.units
        if reason in ("must_reach_confirmation", "route_end_confirmation"):
            raise NavigationError(f"仅小地图模式无法完成{REASONS.get(reason, reason)}（需要大地图）；"
                                  "不静默打开大地图")
        fixes, previous = [], 0.0
        deadline = self.clock.perf_counter() + 4.0
        while len(fixes) < 2 and self.clock.perf_counter() < deadline:
            task._patrol_budget()
            frame = task.next_frame()
            try:
                stamp = task._first_capture(frame, previous)
            except NavigationError as exc:
                if "焦点/输入门控拒绝" in str(exc) or "预算用尽" in str(exc):
                    raise
                self.clock.sleep(0.05)
                continue
            previous = stamp
            if task._diagnostic_screen(frame) != "world":
                self.clock.sleep(0.05)
                continue
            fix = self.localizer.locate(frame, stamp)
            self._snapshot_query_mask(stamp)
            self._event(dict(event="relocalize_fix", at=stamp, fix=fix.to_dict()))
            if fix.accepted and fix.backend == 'sift' and (not fixes or stamp - fixes[-1].captured_at >= 0.2):
                fixes.append(fix)
            self.clock.sleep(0.1)
        if len(fixes) < 2 or math.dist(fixes[0].position, fixes[1].position) > 3.0 * U:
            raise NavigationError(f"仅小地图证据不足（{REASONS.get(reason, reason)}）；全局重定位失败，"
                                  "不静默打开大地图")
        position = tuple((a + b) / 2.0 for a, b in zip(fixes[0].position, fixes[1].position))
        sigma = max(fixes[0].sigma, fixes[1].sigma, 2.0 * U)
        now = self.clock.perf_counter()
        self.est.observe_anchor(position, sigma, fixes[1].captured_at, source="relocalize")
        self.brain.on_anchor(now, position, sigma, confirm=False)
        self.auto_report["stats"]["relocalizations"] += 1
        self._event(dict(event="relocalized", at=now, reason=reason, x=position[0], y=position[1], sigma=sigma))
        self._raw_fixes.clear()
        self._stage = None
        self._resume()

    def _action(self):
        """航点升降：复用任务的原地升降（含反向键惯性急停、前后飞行状态检查）。"""
        self._halt()
        index = self.brain.cursor
        entry = self.route[index]
        started = self.clock.perf_counter()
        st = self.est.state(started)
        self.task._patrol_waypoint_altitude(entry, index, Point(*st.position))
        now = self.clock.perf_counter()
        self.est.hold_in_place(started, now)
        self.auto_report["stats"]["actions"] += 1
        self._event(dict(event="action_done", at=now, cursor=index, seconds=now - started,
                         altitude_seconds=entry.get("altitude_seconds")))
        self.brain.on_action_done(now)
        self._stage = None
        self._resume()

    # ── 退出 ──

    def _exit_brake(self):
        """异常/结束时仍在持 W：与方案 A 一样先点 S（长持 W 只松键会满速惯性滑 ~40m）。"""
        act = self.act
        if act is None or not act.holding:
            return
        held = self.est.state(self.clock.perf_counter()).hold_seconds if self.est is not None else 0.0
        if not self.brake_enabled or held < self.bcfg.brake_min_hold_s or act.cancelled():
            return
        try:
            tapped = act.brake()
            self._event(dict(event="exit_brake", at=self.clock.perf_counter(), tapped=tapped, held=held))
        except Exception as exc:  # noqa: BLE001 - 退出路径不掩盖原始异常
            self._event(dict(event="exit_brake_failed", at=self.clock.perf_counter(),
                             error=f"{type(exc).__name__}: {exc}"))

    def _shutdown(self):
        """松键与收尾；每一步单独兜底，不掩盖 ``run`` 的原始异常。"""
        self._endpoint_suspended = True
        self._invalidate_endpoint()
        rep = self.auto_report
        try:
            self._exit_brake()
            try:
                self.flight.release_all()
            except Exception as exc:  # noqa: BLE001
                rep["exit_release_error"] = f"{type(exc).__name__}: {exc}"[:300]
            try:
                interrupted = self._drain(strict=False)
                if interrupted:
                    rep["exit_interruption"] = interrupted[:300]
            except Exception as exc:  # noqa: BLE001
                rep["exit_drain_error"] = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            started_workers = []
            try:
                if self.pipeline is not None:
                    started_workers.append('pipeline')
                    rep["pipeline_stopped"] = bool(self.pipeline.stop())
                probe = getattr(self, '_world_range_probe', None)
                if probe is not None:
                    started_workers.append('world_range')
                    try:
                        rep['world_range_stopped'] = bool(probe.close(timeout=3.0))
                    except TypeError:
                        rep['world_range_stopped'] = bool(probe.close())
                    except Exception:
                        rep['world_range_stopped'] = False
                rep['started_workers'] = started_workers
                if None not in (self.pipeline, self.act, self.est, self.brain):
                    now = self.clock.perf_counter()
                    if self.est.heading.holding:
                        self.est.on_hold(False, now)
                    self._sync_brain(now)
                    self.est.advance(now)
                    self._publish(now, self.est.state(now), force=True)
            except Exception as exc:  # noqa: BLE001
                rep["exit_publish_error"] = f"{type(exc).__name__}: {exc}"[:300]
            finally:
                rep.update(elapsed_seconds=self.clock.perf_counter() - self._started_at,
                           passed=len(self.passed), reanchors=self._reanchors,
                           pulses=self.counter - self.initial_counter, held_seconds=self._held_total)
                if self.recorder is not None:
                    try:
                        self.recorder.close()
                        rep["recorder"] = self.recorder.summary()
                    except Exception as exc:  # noqa: BLE001
                        rep["recorder_error"] = f"{type(exc).__name__}: {exc}"[:300]
                self.task._camera_navigation_active = False
                self.task._special_motion = None


def follow_autopilot_route(task, controller, learning, route, origin, error, *, start_counter):
    """方案 B/C 入口；与 ``follow_camera_route`` 同签名、同返回值。"""
    # 固定镜头的速度学习器不参与方案 B（速度增益由 VO 在线估计）；重置以免跨航线沿用旧证据。
    learning.reset()
    return AutopilotPatrolRunner(task, controller, route, origin, error, start_counter=start_counter).run()


__all__ = ["AutopilotPatrolRunner", "follow_autopilot_route"]
