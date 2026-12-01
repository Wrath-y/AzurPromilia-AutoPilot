"""镜头巡航的纯状态机：位置、角色角和镜头先验分别管理。

本模块不捕获、不发键、不写盘。用户确认的物理关系是：镜头转动不会
立即转动角色；持续 W 后角色短暂跟随，箭头才可以确认镜头方向。
所有盲推预算来自实际持键区间，开图/识别耗时不会伪造位移或续期。
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace
import math
import statistics

from src.map.camera_steering import wrapped_error
from src.map.geometry import Point
from src.map.flight_speed_model import FlightSpeedModel
from src.map.wasd_navigation import NavigationError, continuous_effective_seconds


def finite(value, *, low=0., high=1e12):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not low <= value <= high):
        raise NavigationError('镜头导航收到非法数值或时间戳')
    return float(value)


def angle_mean(values):
    x = sum(math.cos(math.radians(v)) for v in values)
    y = sum(math.sin(math.radians(v)) for v in values)
    return math.degrees(math.atan2(y, x)) % 360.


@dataclass(frozen=True)
class CameraNavConfig:
    units: float = 3.2768
    pixels_per_degree: float = 15.
    invert: bool = False
    max_pixels: int = 360
    deadzone_deg: float = 6.
    trusted_score: float = .35
    watch_score: float = .25
    watch_weight: float = .3
    blind_seconds: float = 8.
    blind_meters: float = 60.
    anchored_blind_seconds: float = 12.
    anchored_blind_meters: float = 120.
    # 水面等小地图无解：上次细纹理/大地图定位后箭头从未断档（每帧≤0.75s）时的盲推档。
    # 方向是实测箭头，误差主要来自速度模型（~5%），150m 约 8m，远小于 45m 扫描半径。
    tracked_blind_seconds: float = 16.
    tracked_blind_meters: float = 150.
    # 用户「盲推额度倍率」：三档预算按同一倍率放大；上限随倍率放大（最多 2 倍）。
    # G55 实测 3 次实飞：盲推 6～20s 后与下一次定位的误差中位 0.7～5.1m、最大约 17m。
    blind_scale: float = 1.
    follow_min_seconds: float = .45
    follow_stable_seconds: float = .20
    follow_timeout_seconds: float = 2.5
    frame_max_age: float = .75
    arrival_meters: float = 12.
    auto_calibrate: bool = True
    minimap_endpoint: bool = False

    def __post_init__(self):
        for name in ('units', 'pixels_per_degree', 'blind_seconds', 'blind_meters',
                     'anchored_blind_seconds', 'anchored_blind_meters',
                     'tracked_blind_seconds', 'tracked_blind_meters',
                     'follow_min_seconds', 'follow_stable_seconds', 'follow_timeout_seconds',
                     'frame_max_age', 'arrival_meters'):
            finite(getattr(self, name), low=.001, high=1000.)
        finite(self.deadzone_deg, low=3., high=25.)
        finite(self.trusted_score, low=.35, high=1.)
        finite(self.watch_score, low=.25, high=self.trusted_score)
        finite(self.watch_weight, low=0., high=.5)
        if (type(self.invert) is not bool or type(self.auto_calibrate) is not bool
                or type(self.minimap_endpoint) is not bool
                or type(self.max_pixels) is not int or not 1 <= self.max_pixels <= 400):
            raise NavigationError('镜头转向反向/像素上限非法')
        scale = finite(self.blind_scale, low=1., high=BLIND_SCALE_MAX)
        if not self.blind_seconds <= self.anchored_blind_seconds <= 12.*scale:
            raise NavigationError(f'有锚盲推时间不得少于普通预算或超过{12.*scale:g}秒')
        if not self.blind_meters <= self.anchored_blind_meters <= 120.*scale:
            raise NavigationError(f'有锚盲推距离不得少于普通预算或超过{120.*scale:g}米')
        if not (self.blind_seconds <= self.tracked_blind_seconds <= 20.*scale
                and self.blind_meters <= self.tracked_blind_meters <= 180.*scale):
            raise NavigationError(f'箭头连续盲推预算不得少于普通预算或超过{20.*scale:g}秒/{180.*scale:g}米')
        if self.follow_timeout_seconds <= self.follow_min_seconds + self.follow_stable_seconds:
            raise NavigationError('跟随确认的超时小于所需采样窗口')

    def scaled_blind(self, scale):
        """返回三档盲推预算统一乘以 ``scale`` 的新配置（1～2 倍）。"""
        scale = finite(scale, low=1., high=BLIND_SCALE_MAX)
        return replace(self, blind_scale=scale,
            blind_seconds=self.blind_seconds*scale, blind_meters=self.blind_meters*scale,
            anchored_blind_seconds=self.anchored_blind_seconds*scale,
            anchored_blind_meters=self.anchored_blind_meters*scale,
            tracked_blind_seconds=self.tracked_blind_seconds*scale,
            tracked_blind_meters=self.tracked_blind_meters*scale)


BLIND_SCALE_MAX = 2.


def _budget_label(prefix, seconds, meters):
    return f'{prefix}_{seconds:g}s_{meters:g}m'


@dataclass(frozen=True)
class PositionFix:
    position: Point
    captured_at: float
    source: str
    uncertainty: float
    score: float | None = None
    method: str = ''
    verified: bool = False
    frame_id: str = ''

    def __post_init__(self):
        if not isinstance(self.position, Point):
            raise NavigationError('位置证据必须使用世界坐标')
        finite(self.position.x, low=-1e12)
        finite(self.position.y, low=-1e12)
        finite(self.captured_at)
        finite(self.uncertainty)
        if self.score is not None:
            finite(self.score, low=-1., high=1.)
        if self.source not in ('minimap', 'bigmap', 'tp_cache') or type(self.verified) is not bool:
            raise NavigationError('位置证据来源非法')
        if self.verified and self.source != 'bigmap':
            raise NavigationError('小地图分数/缓存不构成绝对位置认证')


@dataclass(frozen=True)
class MotionEstimate:
    """独立位置拟合；速度/速度误差均为地图单位每秒，不含任何预测补帧。"""
    vx: float | None = None
    vy: float | None = None
    captured_at: float | None = None
    residual_units: float | None = None
    quality: str = 'missing'
    valid: bool = False
    age: float | None = None
    uncertainty_units: float | None = None
    epoch: int = 0
    sample_count: int = 0
    duration: float = 0.
    source: str = 'none'

    @property
    def stamp(self):
        return self.captured_at

    @property
    def residual(self):
        return self.residual_units

    @property
    def uncertainty_speed(self):
        return self.uncertainty_units


@dataclass(frozen=True)
class CameraEstimate:
    """镜头预测与确认状态分开发布；fresh 不改变已有 confirmed 阶段。"""
    heading: float
    uncertainty: float
    confirmed: bool
    phase: str
    source: str
    last_yaw_at: float | None
    confirmed_at: float | None
    fresh: bool


@dataclass(frozen=True)
class NavAction:
    kind: str
    reason: str
    mouse_dx: int = 0
    desired_heading: float | None = None
    error_deg: float | None = None


@dataclass(frozen=True)
class MotionSlice:
    pressed_at: float  # 已转换到帧的 perf_counter 时间基
    before: float
    after: float
    heading: float
    speed: float
    transition: float
    transient: bool
    speed_upper: float | None = None
    owner_epoch: int = 0
    turn_epoch: int = 0
    kind: str = 'W'
    initial_fraction: float = 0.

    def tail(self, stamp):
        lower = max(self.before, stamp - self.pressed_at)
        if lower >= self.after:
            return Point(0., 0.), 0.
        lower = max(0., lower)
        duration = self.after-lower
        if self.kind == 'coast':
            # 滑行线性慢衰减；分割/延迟定位后仍按原松键时刻取尾账。
            def integral(t):
                t = min(t, self.transition)
                return self.initial_fraction*(t-t*t/(2.*self.transition))
            effective = integral(self.after)-integral(lower)
        else:
            effective = (self.initial_fraction*duration+(1.-self.initial_fraction)
                         *continuous_effective_seconds(lower, self.after, self.transition))
        a = math.radians(self.heading)
        return (Point(math.cos(a)*self.speed*effective, math.sin(a)*self.speed*effective),
                self.after - max(0., lower))


class CameraNavigation:
    """一次航线的控制与证据仲裁；不依赖真实输入控制器。"""
    ENDPOINT_WAIT_SECONDS = 4.

    def __init__(self, origin: PositionFix, heading_prior, *, speed, config=None, speed_model=None):
        self.config = config or CameraNavConfig()
        self.speed = finite(speed, low=.01, high=1e5)
        self.speed_upper = self.speed
        self.speed_model = speed_model
        self._speed_at = origin.captured_at
        if speed_model is not None:
            if not isinstance(speed_model, FlightSpeedModel) or abs(speed_model.prior_speed-self.speed) > 1e-6:
                raise NavigationError('镜头本次速度模型与控制器基线不一致')
            self._speed_at = speed_model.states[0].effective_at
            self.speed_upper = speed_model.upper_at(self._speed_at)
        self.camera_heading = finite(heading_prior, low=-1e12) % 360.
        self.camera_source = 'tp_camera_prior'
        self.heading_uncertainty_deg = 12.
        self.character_uncertainty_deg = 12.
        self.character_heading = None
        self.character_at = None
        self.character_source = None
        self.motion_bearing = None
        self.heading_phase = 'align'
        self.position_phase = 'blind'
        self.estimate = origin.position
        self.uncertainty = max(origin.uncertainty, 4.*self.config.units)
        self.last_fix = origin
        self.last_absolute = origin if origin.verified else None
        self._stationary_map_stamp = None
        self._map_close_pending = None
        self._closed_map_ready_at = None
        self._anchor_origin = origin
        self._anchor_motion = 0.
        self._anchor_distance = 0.
        self._held_since_fix = self._distance_since_fix = 0.
        self.total_held = 0.
        self._history = deque(maxlen=512)
        self._motion_watermark = {}
        self._fix_watermark = None
        self._character_watermark = None
        self._character_history = deque(maxlen=12)
        self._role_history = deque(maxlen=512)
        self._axis_history = deque([(origin.captured_at, self.camera_heading, 0)], maxlen=512)
        self._measured_positions = deque(maxlen=12)
        self._measurement_epoch = 0
        self._measurement_frames = deque(maxlen=64)
        self._candidates = deque(maxlen=4)
        self._bearings = deque(maxlen=6)
        self._headings = deque(maxlen=8)
        self._speed_positions = deque(maxlen=16)
        self._steady_since = None
        self._w_started = self._w_stopped = None
        self._last_w_started = None
        self._w_initial_fraction = 0.
        self._coast_origin = self._coast_accounted = None
        self._coast_fraction = 0.
        self._coast_heading = self.camera_heading
        self._coast_duration = 4.8
        self._follow_wall_started = None
        self._follow_held_origin = 0.
        self.speed_learning_paused = False
        self.total_coast = 0.
        self._last_yaw_at = None
        self._follow_started = None
        self._recovery_follow_seconds = self.config.follow_timeout_seconds
        self._confirmed_at = None
        self._confirmed_role_heading = None
        self._heading_event_at = None
        self._follow_character_before = None
        self._calib_start_heading = None
        self._calib_pixels = 0
        self._calib_complex = False
        self._last_yaw_sign = None
        self._micro_yaw_degrees = 0.
        self._calib_source = None
        self._calib_uncertainty = None
        self._sign_conflicts = deque(maxlen=3)
        self._calib_samples = deque(maxlen=9)
        self.sensitivity_calibrated = False
        self.turn_epoch = 0
        self.total_pixels = 0
        self.total_turn_degrees = 0.
        self.leg_pixels = 0
        self.leg_turn_degrees = 0.
        self.reanchors = 0
        self.heading_reanchors = 0
        self.stop_reason = None
        self.last_rejection = None
        self.follow_rejection = None
        self._replan_required = True
        self._active_goal = None
        self._course_heading = None
        self._blind_policy = _budget_label('normal', self.config.blind_seconds, self.config.blind_meters)
        # 本次定位（小地图/大地图）之后已用盲推偏航重规划的次数；见 decide()。
        self._blind_heading_replans = 0
        self._effective_blind_seconds = self.config.blind_seconds
        self._effective_blind_meters = self.config.blind_meters
        self._replan_reason = 'initial_leg'
        self._displacement_previous = None
        self.arrival_evidence = None
        self.arrival_kind = None
        self._arrival_key = None
        self._arrival_stamps = deque(maxlen=3)
        self._stationary_fixes = deque(maxlen=3)
        self._endpoint_wait_since = None
        # 箭头连续性：上次细纹理/大地图定位之后，箭头帧间隔从未超过 frame_max_age。
        self._arrow_break_at = origin.captured_at
        self._trusted_fix_at = origin.captured_at if origin.verified else None
        self.events = []

    @property
    def heading(self):
        """兼容诊断字段；只代表镜头先验，不冒充角色测量。"""
        return self.camera_heading

    @property
    def heading_confirmed(self):
        return self.heading_phase == 'confirmed'

    @property
    def heading_confirmed_at(self):
        return self._confirmed_at

    def camera_estimate(self, now=None):
        if now is not None:
            now = finite(now)
        fresh = (self._confirmed_at is not None and
                 (now is None or self._fresh(self._confirmed_at, now)))
        return CameraEstimate(self.camera_heading, self.heading_uncertainty_deg,
            self.heading_confirmed, self.heading_phase, self.camera_source,
            self._last_yaw_at, self._confirmed_at, fresh)

    def _reset_measurement(self):
        self._measured_positions.clear()
        self._measurement_epoch += 1

    def _record_measured_position(self, fix, strong):
        # frame_id 可识别同一图像被重新标时；重复图像不参与速度投票。
        if fix.frame_id and fix.frame_id in self._measurement_frames:
            return
        if fix.frame_id:
            self._measurement_frames.append(fix.frame_id)
        if self._measured_positions:
            previous, tier = self._measured_positions[-1]
            if (fix.captured_at <= previous.captured_at or
                    fix.captured_at-previous.captured_at > self.config.frame_max_age or
                    strong != tier):
                self._reset_measurement()
        self._measured_positions.append((fix, strong))

    def motion_estimate(self, now):
        """采集时间回归的实测速度；watch、断帧、残差失败均不授权可信控制。"""
        now = finite(now)
        samples = list(self._measured_positions)
        if not samples:
            return MotionEstimate(epoch=self._measurement_epoch)
        first, last = samples[0][0], samples[-1][0]
        duration = last.captured_at-first.captured_at
        age = now-last.captured_at
        result = MotionEstimate(captured_at=last.captured_at, age=age,
            quality='insufficient', epoch=self._measurement_epoch,
            sample_count=len(samples), duration=duration, source='minimap')
        if len(samples) < 3 or duration < .35-1e-6:
            return replace(result, quality='stale' if not self._fresh(last.captured_at, now) else 'insufficient')
        times = [fix.captured_at-first.captured_at for fix, _ in samples]
        mt = statistics.mean(times)
        denominator = sum((t-mt)**2 for t in times)
        mx = statistics.mean(fix.position.x for fix, _ in samples)
        my = statistics.mean(fix.position.y for fix, _ in samples)
        vx = sum((t-mt)*(fix.position.x-mx) for t,(fix,_) in zip(times,samples))/denominator
        vy = sum((t-mt)*(fix.position.y-my) for t,(fix,_) in zip(times,samples))/denominator
        residual = max(math.hypot(fix.position.x-mx-vx*(t-mt), fix.position.y-my-vy*(t-mt))
                       for t,(fix,_) in zip(times,samples))
        # 误差由观测本身给出，不借速度模型/预测方向降低；常量重复位置仍允许测出静止。
        error = max(fix.uncertainty for fix, _ in samples)
        uncertainty = 2.*(error+residual)/duration
        quality = 'trusted' if all(tier for _, tier in samples) else 'watch'
        if residual > 3.*self.config.units:
            quality = 'rejected'
        if not self._fresh(last.captured_at, now):
            quality = 'stale'
        return replace(result, vx=vx, vy=vy, residual_units=residual,
            uncertainty_units=uncertainty, quality=quality, valid=quality == 'trusted')

    @property
    def blind_held(self):
        return self._held_since_fix

    @property
    def blind_distance(self):
        return self._distance_since_fix

    def _event(self, event, at, **values):
        self.events.append(dict(event=event, at=at, **values))
        # 只限制内存里的高频尾部，任务适配器会顺序消费后落进自己的报告。
        if len(self.events) > 128:
            del self.events[:64]

    def enter_leg(self, target, *, at, reason='route_change'):
        """换段或重锚后撤销旧目标直飞许可；不续期定位/移动预算。"""
        if not isinstance(target, Point):
            raise NavigationError('新航段目标必须使用世界坐标')
        finite(at)
        changed = self._active_goal != target
        self._active_goal = target
        self._replan_required = True
        self._replan_reason = reason
        self._course_heading = None
        if changed or reason != 'turn_settled':
            self._arrival_key = None
            self._arrival_stamps.clear()
        if changed:
            self._stationary_fixes.clear()
            self._endpoint_wait_since = None
            self.leg_pixels = 0
            self.leg_turn_degrees = 0.
        self._bearings.clear()
        self._displacement_previous = None
        self._reset_speed_learning('leg_replan')
        self._event('leg_replan_required', at, reason=reason, target_x=target.x, target_y=target.y)

    def reset_leg_turn_budget(self):
        """重置单航段累计转向预算。"""
        self.leg_pixels = 0
        self.leg_turn_degrees = 0.

    def control_position(self, now):
        """新鲜相对位置用于航段制导，融合估计另作盲推，不互相冒充。"""
        if self._position_fresh(now):
            tail, _ = self.motion_after(self.last_fix.captured_at)
            return Point(self.last_fix.position.x+tail.x, self.last_fix.position.y+tail.y)
        return self.estimate

    def _role_at(self, stamp):
        return next((item for item in reversed(self._role_history)
                     if 0 <= stamp-item['captured_at'] <= self.config.frame_max_age), None)

    def _axis_at(self, stamp):
        return next((item for item in reversed(self._axis_history) if item[0] <= stamp),
                    self._axis_history[0])

    def motion_heading_at(self, stamp):
        """只能使用该采集时间以前的角色/轴历史，latest 不能冒充过去方向。"""
        stamp = finite(stamp)
        role = self._role_at(stamp)
        return role['heading'] if role is not None else self._axis_at(stamp)[1]

    def start_forward(self, at):
        at = finite(at)
        self.advance_coast(at)
        self._w_initial_fraction = self.residual_fraction(at)
        self._coast_origin = self._coast_accounted = None
        self._w_started, self._w_stopped = at, None
        self._last_w_started = at
        self._steady_since = None
        self._map_close_pending = self._closed_map_ready_at = None
        self._stationary_fixes.clear()
        self._reset_speed_learning('new_W_owner')
        if self.heading_phase != 'confirmed':
            self.heading_phase = 'following'
            if self._follow_started is None:
                self._follow_started = at
            if self._follow_wall_started is None:
                self._follow_wall_started = at
                self._follow_held_origin = self.total_held
            self._headings.clear()
            self._bearings.clear()
        self._event('forward_start', at, heading_phase=self.heading_phase)

    def stop_forward(self, at):
        at = finite(at)
        # 零移动的重复清理不能改写真实松W时刻、使已停稳的绝对证据失效。
        if self._w_started is not None or self._w_stopped is None:
            self._w_stopped = at
        if self._w_started is not None:
            age = max(0., at-self._w_started)
            self._coast_fraction = min(1., self._w_initial_fraction+(1.-self._w_initial_fraction)*age/.9)
            self._coast_origin = self._coast_accounted = at
            self._coast_heading = self.motion_heading_at(at)
        self._w_started = None
        if not self.speed_learning_paused:
            self._follow_started = None
            if self.heading_phase == 'following':
                self.heading_phase = 'align'
        # 普通停键不继续计跟随时钟；episode松按保留累计和墙钟预算。
        self._steady_since = None
        self._reset_speed_learning('W_stopped')
        self._headings.clear()
        self._bearings.clear()
        self._displacement_previous = None

    def residual_fraction(self, at):
        if self._coast_origin is None:
            return 0.
        return self._coast_fraction*max(0., 1.-(at-self._coast_origin)/self._coast_duration)

    def confirm_stationary(self, at):
        """只能由独立静止位置证据调用；松键本身不是停稳。"""
        self.advance_coast(at)
        # 晚处理的静止实测否决该采集时刻之后的预测滑行；不能否决真实 W。
        from dataclasses import replace
        self._history = deque((replace(item, after=min(item.after, at-item.pressed_at))
            if item.kind=='coast' else item for item in self._history
            if item.kind!='coast' or item.pressed_at+item.before<at), maxlen=512)
        self._coast_origin = self._coast_accounted = None
        self._coast_fraction = 0.
        # 只有独立停稳才能开启新的有限航向验证窗，普通松按W不能续期。
        self._follow_started = self._follow_wall_started = None
        self._follow_held_origin = self.total_held

    def advance_coast(self, at):
        """松键运动逐段记账；预测/不确定性/可达/延迟定位共用同一时间线。"""
        at = finite(at)
        if self._w_started is not None or self._coast_origin is None:
            return
        end = min(at, self._coast_origin+self._coast_duration)
        start = self._coast_accounted
        if end <= start:
            return
        item = MotionSlice(self._coast_origin, start-self._coast_origin,
            end-self._coast_origin, self._coast_heading, self.speed,
            self._coast_duration, True, self.speed_upper, -1, self.turn_epoch,
            'coast', self._coast_fraction)
        delta, duration = item.tail(start)
        self._history.append(item)
        self.estimate = Point(self.estimate.x+delta.x, self.estimate.y+delta.y)
        # 不确定的衰减不能缩小安全上界，整段按释放时速度上界计。
        bound = self.speed_upper*duration
        # _anchor_motion 保留实际W时长供“持续持键却无进展”门控；
        # 滑行的时间进入盲推时钟，里程进入绝对锚可达上界。
        self._anchor_distance += bound
        self._held_since_fix += duration
        self._distance_since_fix += bound
        self.uncertainty += bound
        self.total_coast += duration
        self._coast_accounted = end
        self._reset_speed_learning('coast_or_reaccelerating')

    def consume_motion(self, sample, *, clock_offset=0.):
        """精确消费每个实际 W 区间一次，包含处理/松键尾部，不反改旧轴。"""
        if sample.key != 'W':
            raise NavigationError('镜头导航只能消费自身的 W 输入')
        before = finite(sample.elapsed_before)
        after = finite(sample.elapsed_after, low=before)
        pressed = finite(finite(sample.pressed_at) - clock_offset)
        if type(sample.epoch) is not int or sample.epoch<0:
            raise NavigationError('W 所有者标识非法')
        if abs(finite(sample.held_seconds)-(after-before))>.02:
            raise NavigationError('实际持键长度与区间时间不一致')
        previous = self._motion_watermark.get(sample.epoch, 0.)
        if after <= previous:
            if sample.ended_at is not None:
                self.stop_forward(sample.ended_at-clock_offset)
            return
        if before < previous - 1e-6 or before > previous + .02:
            raise NavigationError('W 持键区间重叠或缺失，禁止伪造连续位移')
        self._motion_watermark[sample.epoch] = after
        if after == before:
            return
        if sample.interruption_reason:
            self.stop_reason = 'input_interrupted'
        # 已消费片段保存各自速度/上界；HUD变化和失效只在时间边界后生效。
        transient = self.heading_phase != 'confirmed'
        boundaries = set(self.speed_model.changes_between(pressed+before, pressed+after)
                         if self.speed_model is not None else [pressed+before, pressed+after])
        # 晚消费的W可能横跨若干真实采集/鼠标边界；分段而不是拿当前latest整段重算。
        for role in self._role_history:
            for stamp in (role['captured_at'], role['captured_at']+self.config.frame_max_age):
                if pressed+before < stamp < pressed+after:
                    boundaries.add(stamp)
        boundaries.update(at for at, _, _ in self._axis_history if pressed+before < at < pressed+after)
        boundaries = sorted(boundaries)
        for lower, upper in zip(boundaries, boundaries[1:]):
            direction = self.motion_heading_at((lower+upper)/2.)
            measured = self._role_at((lower+upper)/2.) is not None
            growth = 1. if transient and not measured else .25
            epoch = self._axis_at(lower)[2]
            speed = self.speed_model.speed_at(lower) if self.speed_model is not None else self.speed
            ceiling = self.speed_model.upper_at(lower) if self.speed_model is not None else self.speed_upper
            item = MotionSlice(pressed, lower-pressed, upper-pressed, direction, speed, .9,
                               transient, ceiling, sample.epoch, epoch,
                               'W', self._w_initial_fraction)
            delta, held = item.tail(lower)
            self._history.append(item)
            self.estimate = Point(self.estimate.x+delta.x, self.estimate.y+delta.y)
            self.total_held += held
            self._anchor_motion += held
            self._anchor_distance += ceiling*held
            self._held_since_fix += held
            self._distance_since_fix += ceiling*held
            self.uncertainty += ceiling*held*growth
        self.update_speed(pressed+after)
        if self._w_started is not None:
            self._w_started = pressed
            self._last_w_started = pressed
        if sample.ended_at is not None:
            self.stop_forward(sample.ended_at-clock_offset)

    def motion_after(self, stamp):
        dx = dy = held = 0.
        for item in self._history:
            p, duration = item.tail(stamp)
            dx += p.x
            dy += p.y
            held += duration
        return Point(dx, dy), held

    def distance_after(self, stamp):
        """按历史上界核算尾部里程，不用当前降速重新缩小已消费预算。"""
        return sum((item.speed_upper if item.speed_upper is not None else item.speed)*item.tail(stamp)[1]
                   for item in self._history)

    def update_speed(self, now):
        self._speed_at = finite(now)
        if self.speed_model is not None:
            self.speed = self.speed_model.speed_at(now)
            self.speed_upper = self.speed_model.upper_at(now)
            self.events.extend(self.speed_model.events)
            self.speed_model.events.clear()
            if len(self.events) > 128:
                del self.events[:-128]

    def observe_panel_speed(self, value, captured_at, *, now, satiety=None):
        if self.speed_model is None:
            return False
        accepted = self.speed_model.observe_panel(value, captured_at, now=now, satiety=satiety)
        if accepted:
            # 新速度分界不能混进同一个相对位移学习窗。
            self._speed_positions.clear()
        self.update_speed(now)
        return accepted

    def _reset_speed_learning(self, reason):
        self._speed_positions.clear()
        if self.speed_model is not None:
            self.speed_model.reset_motion_windows(reason)

    def prediction_at(self, stamp):
        tail, _ = self.motion_after(stamp)
        return Point(self.estimate.x-tail.x, self.estimate.y-tail.y)

    def _fresh(self, stamp, now):
        return 0 <= now-stamp <= self.config.frame_max_age

    def observe_minimap(self, fix: PositionFix, *, now):
        now = finite(now)
        if fix.source != 'minimap' or fix.verified:
            raise NavigationError('相对跟踪只接受小地图观测')
        if (not self._fresh(fix.captured_at, now)
                or self._fix_watermark is not None and fix.captured_at <= self._fix_watermark):
            self.last_rejection = 'stale_or_repeated_position'
            self._reset_speed_learning('minimap_rejected')
            return False
        self._fix_watermark = fix.captured_at
        if fix.score is None or fix.score < self.config.watch_score:
            self.last_rejection = 'low_position_score'
            self._reset_speed_learning('minimap_rejected')
            return False
        prior = self.prediction_at(fix.captured_at)
        radius = max(12.*self.config.units, min(self.uncertainty, 60.*self.config.units))
        if fix.position.distance_to(prior) > radius:
            self._candidates.clear()
            self.last_rejection = 'position_outside_reachable_prediction'
            self._reset_speed_learning('minimap_rejected')
            return False
        if self.last_fix.source=='minimap':
            # 新候选也必须相对上次已采纳观测可达，不能清空候选后用两帧假峰跳过门控。
            travelled=max(0.,self.distance_after(self.last_fix.captured_at)-self.distance_after(fix.captured_at))
            if fix.position.distance_to(self.last_fix.position)>travelled*1.5+8.*self.config.units:
                self._candidates.clear()
                self.last_rejection='jump_from_accepted_position'
                self._reset_speed_learning('minimap_rejected')
                return False
        if self._candidates:
            previous = self._candidates[-1]
            dt = fix.captured_at-previous.captured_at
            if dt > 2.5 or fix.position.distance_to(previous.position) > self.speed_upper*dt*1.5+6.*self.config.units:
                self._candidates.clear()
                self.last_rejection = 'position_jump'
        self._candidates.append(fix)
        strong = (fix.score >= self.config.trusted_score
                  and not fix.method.startswith('structure_'))
        required = 2 if strong else 3
        if len(self._candidates) < required or fix.captured_at-self._candidates[-required].captured_at < .15:
            self.last_rejection = 'position_needs_consistency'
            self._reset_speed_learning('minimap_rejected')
            return False
        tail, tail_held = self.motion_after(fix.captured_at)
        measured = Point(fix.position.x+tail.x, fix.position.y+tail.y)
        weight = 1. if strong else self.config.watch_weight
        prior_uncertainty = self.uncertainty
        self.estimate = Point(self.estimate.x*(1.-weight)+measured.x*weight,
                              self.estimate.y*(1.-weight)+measured.y*weight)
        fix_error = fix.uncertainty
        if not strong:
            # 三角不等式：watch 帧误差 ≤ 先验误差 + 与先验的距离；比固定 45m 更贴近实际，
            # 且分歧越大误差越大。可信帧仍用自身误差，避免定位器跟着先验自证。
            fix_error = min(fix_error, prior_uncertainty+fix.position.distance_to(prior))
        measured_uncertainty = max(fix_error, 4.*self.config.units)+self.distance_after(fix.captured_at)*.25
        # 加权平均的误差不超过各自误差的同权和：连续跟踪中的 watch 帧不再把误差重置成 45m
        # （212 实测：贴边航段因此被安全包络误停）；强帧 weight=1 时与旧式相同。
        self.uncertainty = min(measured_uncertainty, (1.-weight)*prior_uncertainty+weight*measured_uncertainty)
        self._held_since_fix = tail_held
        self._blind_heading_replans = 0
        self._distance_since_fix = self.distance_after(fix.captured_at)
        self.last_fix = fix
        self.position_phase = 'minimap'
        self.last_rejection = None
        if strong:
            self._trusted_fix_at = fix.captured_at
        self._event('position_accepted', fix.captured_at, source=fix.source,
                    tier='trusted' if strong else 'watch', score=fix.score, method=fix.method,
                    x=fix.position.x, y=fix.position.y, absolute_verified=False)
        self._note_stationary(fix, strong)
        self._record_measured_position(fix, strong)
        if strong:
            self._observe_motion_bearing(fix)
        else:
            self._bearings.clear()
        self._observe_motion_speed(fix, now=now)
        return True

    def _observe_motion_bearing(self, fix):
        # 只用本次 W 所有者、最近一次转向之后的非瞬态实测位置。
        start = max(self._w_started if self._w_started is not None else 1e15, self._last_yaw_at or 0.)
        if fix.captured_at-start < self.config.follow_min_seconds:
            return
        self._bearings.append(fix)
        if len(self._bearings) < 3:
            return
        first, last = self._bearings[0], self._bearings[-1]
        dt = last.captured_at-first.captured_at
        if dt < .4 or first.position.distance_to(last.position) < 6.*self.config.units:
            return
        times = [p.captured_at-first.captured_at for p in self._bearings]
        mt = statistics.mean(times)
        denom = sum((t-mt)**2 for t in times)
        if denom <= 1e-9:
            return
        mx = statistics.mean(p.position.x for p in self._bearings)
        my = statistics.mean(p.position.y for p in self._bearings)
        vx = sum((t-mt)*(p.position.x-mx) for t,p in zip(times,self._bearings))/denom
        vy = sum((t-mt)*(p.position.y-my) for t,p in zip(times,self._bearings))/denom
        if not .15*self.speed <= math.hypot(vx,vy) <= 1.5*self.speed:
            return
        residual = max(math.hypot(p.position.x-(mx+vx*(t-mt)), p.position.y-(my+vy*(t-mt)))
                       for t,p in zip(times,self._bearings))
        if residual > 3.*self.config.units:
            return
        self.motion_bearing = math.degrees(math.atan2(vy,vx)) % 360.
        # 新鲜箭头优先；位移方向仅在箭头失效且同一转向后直飞窗口内兜底。
        if self.character_at is None or last.captured_at-self.character_at > self.config.frame_max_age:
            fit_error = max(12., math.degrees(math.atan2(residual+2.*self.config.units,
                                                   first.position.distance_to(last.position))))
            self._confirm_heading(self.motion_bearing, last.captured_at, 'minimap_displacement',
                                  uncertainty_deg=min(30., fit_error))

    def _observe_motion_speed(self, fix, *, now):
        """细纹理+稳态直接箭头+同实际W窗口才学习，本次增益不升级绝对精度。"""
        if self.speed_model is None:
            return
        if self.speed_learning_paused:
            self._reset_speed_learning('intermittent_W_episode')
            return
        start = max(self._w_started if self._w_started is not None else 1e15,
                    self._last_yaw_at or 0.)
        qualified = (fix.score >= self.config.trusted_score and not fix.method.startswith('structure_')
            and fix.captured_at-start >= 1.2 and self.heading_confirmed
            and self.camera_source == 'minimap_arrow+W_follow' and self.character_uncertainty_deg <= 15.
            and self._steady_since is not None
            and fix.captured_at-self._steady_since >= .2 and self.character_at is not None
            and 0 <= fix.captured_at-self.character_at <= self.config.frame_max_age)
        if not qualified:
            self._reset_speed_learning('relative_speed_not_steady_fine_direct')
            return
        if self._speed_positions and fix.captured_at-self._speed_positions[-1][0] > 1.:
            self._reset_speed_learning('relative_speed_sample_gap')
        self._speed_positions.append((fix.captured_at, fix.position, self.character_heading))
        first = self._speed_positions[0]
        duration = fix.captured_at-first[0]
        if len(self._speed_positions) < 4 or duration < 1.5-1e-6:
            return
        window = [item for item in self._history
                  if item.pressed_at+item.after > first[0] and item.pressed_at+item.before < fix.captured_at]
        valid = (window and all(not item.transient and item.turn_epoch == self.turn_epoch
                 and item.owner_epoch == window[-1].owner_epoch for item in window)
                 and all(abs(wrapped_error(h, self.character_heading)) <= 8. for _,_,h in self._speed_positions))
        if not valid:
            self._reset_speed_learning('relative_speed_motion_owner_or_heading_changed')
            return
        times = [t-first[0] for t,_,_ in self._speed_positions]
        mt = statistics.mean(times)
        denom = sum((t-mt)**2 for t in times)
        mx = statistics.mean(p.x for _,p,_ in self._speed_positions)
        my = statistics.mean(p.y for _,p,_ in self._speed_positions)
        vx = sum((t-mt)*(p.x-mx) for t,(_,p,_) in zip(times, self._speed_positions))/denom
        vy = sum((t-mt)*(p.y-my) for t,(_,p,_) in zip(times, self._speed_positions))/denom
        residual = max(math.hypot(p.x-(mx+vx*(t-mt)), p.y-(my+vy*(t-mt)))
                       for t,(_,p,_) in zip(times, self._speed_positions))
        bearing = math.degrees(math.atan2(vy,vx)) % 360.
        eligible = (residual <= 2.*self.config.units and first[1].distance_to(fix.position) >= 8.*self.config.units
                    and abs(wrapped_error(bearing, self.character_heading)) <= 12.)
        if eligible:
            self.speed_model.observe_motion_speed(math.hypot(vx,vy), first[0], fix.captured_at, now=now)
            self._event('relative_speed_window', now, captured_at=fix.captured_at, duration=duration,
                        speed_world_per_second=math.hypot(vx,vy), residual_world=residual,
                        source='steady_fine_minimap+direct_arrow', absolute_calibration=False)
            self.update_speed(now)
        else:
            self._reset_speed_learning('relative_speed_fit_or_direction_rejected')
        self._speed_positions.clear()
        self._speed_positions.append((fix.captured_at, fix.position, self.character_heading))

    def _reject_follow(self, reason, at):
        """记录跟随拒绝原因，不把角色测量/静止箭头变成镜头确认。"""
        if reason != self.follow_rejection:
            self._event('heading_follow_rejected', at, reason=reason,
                        camera_prior=self.camera_heading, character_heading=self.character_heading,
                        character_uncertainty_deg=self.character_uncertainty_deg,
                        follow_character_before=self._follow_character_before)
        self.follow_rejection = reason
        return False

    def observe_character(self, heading, captured_at, *, now, source='minimap_arrow', uncertainty_deg=12.):
        heading = finite(heading, low=-1e12) % 360.
        uncertainty_deg = finite(uncertainty_deg, low=1., high=90.)
        captured_at, now = finite(captured_at), finite(now)
        if not self._fresh(captured_at, now) or (
                self._character_watermark is not None and captured_at <= self._character_watermark):
            return self._reject_follow('stale_or_repeated_character', now)
        self._character_watermark = captured_at
        previous = self._role_at(captured_at)
        if previous is not None:
            dt = captured_at-previous['captured_at']
            delta = abs(wrapped_error(heading, previous['heading']))
            # 跳变直接拒绝，不能夹成一个中间角再以高可信进入历史；跨0°采用wrapped差。
            if dt > 0 and delta > max(35., 120.*dt):
                self._headings.clear()
                return self._reject_follow('character_heading_jump', now)
        if self.character_at is None or captured_at-self.character_at > self.config.frame_max_age:
            self._arrow_break_at = captured_at
        self.character_heading, self.character_at, self.character_source = heading, captured_at, source
        self.character_uncertainty_deg = uncertainty_deg
        # 短数值尾部供下一次实测回读；不续期证据，不把静止角色角冒充镜头角。
        self._character_history.append(dict(captured_at=captured_at,observed_at=now,heading=heading,
            uncertainty_deg=uncertainty_deg,source=source,w_active=self._w_started is not None,
            turn_epoch=self._axis_at(captured_at)[2]))
        self._role_history.append(dict(self._character_history[-1]))
        start = max(self._w_started if self._w_started is not None else 1e15, self._last_yaw_at or 0.)
        if captured_at-start < self.config.follow_min_seconds:
            # 静止/刚转镜头的箭头只更新角色角，不能回写镜头角。
            return self._reject_follow('stationary_or_follow_window', now)
        if self.heading_phase == 'following' and self._follow_character_before is not None:
            expected = abs(wrapped_error(self.camera_heading, self._follow_character_before))
            moved = abs(wrapped_error(heading, self._follow_character_before))
            # 小 yaw 可能只跨一个量化档，不能要求固定4°变化；大 yaw 仍须有可分辨响应。
            quantum = max(2., min(6., uncertainty_deg*.5))
            response = min(4., max(1., expected-quantum))
            gap = abs(wrapped_error(self.camera_heading, heading))
            if expected > max(quantum, uncertainty_deg) and moved < response and gap > quantum:
                self._headings.clear()
                return self._reject_follow('no_resolvable_yaw_response', now)
        self._headings.append((captured_at,heading))
        # 只取连续稳定尾窗；较早的转向瞬态不能阻塞最新两张稳定帧。
        # 高帧率时可取更多连续帧补足0.2s，但不能跳过中间的变化/重复帧。
        candidates = []
        required = 2
        # 量化平台在转弯lag中可持续超过0.2s；远离镜头预测时须看到更长独立稳态响应。
        stable_seconds = self.config.follow_stable_seconds
        if self.camera_source == 'mouse_prediction' and abs(wrapped_error(self.camera_heading, heading)) > 8.:
            stable_seconds = max(stable_seconds, .8)
        for at, measured in reversed(self._headings):
            if captured_at-at > 1.5 or abs(wrapped_error(measured, heading)) > 12.:
                break
            candidates.append((at, measured))
            if len(candidates) == 2 and abs(wrapped_error(measured, heading)) > 8.:
                required = 3  # 相邻10°模板的量化抖动要第三帧，不能当连续转动确认。
            if len(candidates) >= required and captured_at-at >= stable_seconds-1e-6:
                break
        if len(candidates) < required or captured_at-candidates[-1][0] < stable_seconds-1e-6:
            return self._reject_follow('stable_tail_too_short', now)
        mean = angle_mean([h for _,h in candidates])
        if any(abs(wrapped_error(h,mean)) > 8. for _,h in candidates):
            return self._reject_follow('unstable_character_tail', now)
        if self.camera_source == 'mouse_prediction' and self._still_closing(mean, captured_at):
            return self._reject_follow('character_still_closing', now)
        return self._confirm_heading(mean, captured_at, source+'+W_follow', uncertainty_deg=uncertainty_deg)

    def _still_closing(self, heading, captured_at):
        """箭头仍在向鼠标预测镜头角收敛就不是“跟上了”：持 W 跟随约 27°/s，0.2s 稳定窗内
        5° 量化箭头常不变，旧逻辑会在转弯中把滞后角色角回写成镜头角（208 实测 246°→215°）。"""
        gap = abs(wrapped_error(self.camera_heading, heading))
        if gap <= 8.:
            return False
        earlier = [h for h in self._role_history
                   if .2 <= captured_at-h['captured_at'] <= 1.5
                   and h['turn_epoch'] == self.turn_epoch and h['w_active']]
        if not earlier:
            return False
        # 每个真实capture的wrapped角差/有效dt；不取固定窗中任意一张冒充运动趋势。
        slopes = [(abs(wrapped_error(self.camera_heading, h['heading']))-gap)
                  /(captured_at-h['captured_at']) for h in earlier]
        return statistics.median(slopes) > 4.

    def _confirm_heading(self, heading, at, source, *, uncertainty_deg=12.):
        heading = finite(heading, low=-1e12) % 360.
        at = finite(at)
        uncertainty_deg = finite(uncertainty_deg, low=1., high=90.)
        before = self.camera_heading
        measured_heading = heading
        was_prediction = self.camera_source == 'mouse_prediction'
        direct = source in ('minimap_arrow+W_follow', 'bigmap_arrow+preceding_W_follow')
        if not direct:
            # 位移的回归残差与跟随弯曲不同于直接箭头；不能裁决鼠标符号/训练PPD。
            self._calib_start_heading, self._calib_pixels = None, 0
            self._calib_source, self._calib_uncertainty = None, None
            error = wrapped_error(heading, before)
            if abs(error) > 45.:
                self._event('heading_evidence_rejected', at, source=source, measured_heading=heading,
                            camera_prior=before, reason='displacement_direction_disagreement')
                return False
            correction = max(-8., min(8., error*.35))
            heading = (before+correction) % 360.
            uncertainty_deg = max(uncertainty_deg, 15.)
        elif self._calib_start_heading is not None and self._calib_pixels:
            measured = wrapped_error(heading, self._calib_start_heading)
            expected = (1 if self.config.invert else -1)*self._calib_pixels
            predicted_turn = abs(self._calib_pixels/self.config.pixels_per_degree)
            interval = 2.*((self._calib_uncertainty or 12.)+uncertainty_deg)
            eligible = (source == self._calib_source and abs(measured) > max(24., interval)
                        and 24. < predicted_turn < 150.)
            if eligible and measured*expected < 0:
                # 至少两次大幅、同通道、已稳定的反向证据才可安全停机，绝不自动反转设置。
                self._sign_conflicts.append(at)
                self._event('yaw_sign_conflict_candidate', at, source=source, measured_turn=measured,
                            expected_turn=expected/self.config.pixels_per_degree,
                            evidence_count=len(self._sign_conflicts))
                if len(self._sign_conflicts) >= 2:
                    self.stop_reason = 'yaw_sign_mismatch'
            elif eligible:
                self._sign_conflicts.clear()
                ppd = abs(self._calib_pixels/measured)
                if self.config.auto_calibrate and not self._calib_complex and 3. <= ppd <= 120.:
                    self._calib_samples.append(ppd)
                    if len(self._calib_samples) >= 3:
                        median = statistics.median(self._calib_samples)
                        matching = [v for v in self._calib_samples if abs(v-median) <= .15*median]
                        if len(matching) >= 3:
                            from dataclasses import replace
                            self.sensitivity_calibrated = True
                            # 每次更新最多15%，避免单一量化角造成控制增益跳变。
                            updated = max(.85*self.config.pixels_per_degree,
                                          min(1.15*self.config.pixels_per_degree, statistics.median(matching)))
                            self.config = replace(self.config, pixels_per_degree=updated)
        self._calib_start_heading, self._calib_pixels = None, 0
        self._calib_source, self._calib_uncertainty = None, None
        if direct:
            # 确认“角色已稳态响应”与校正镜头是两件事。一次响应只有限校正一次，
            # 后续相同箭头不能逐帧把预测镜头拉回角色lag角。
            if was_prediction:
                heading = (before+max(-8., min(8., wrapped_error(measured_heading, before)*.35))) % 360.
            elif self._confirmed_role_heading is not None:
                response = wrapped_error(measured_heading, self._confirmed_role_heading)
                heading = (before+max(-3., min(3., response*.35))) % 360.
            self._confirmed_role_heading = measured_heading
        self._calib_complex = False
        self._last_yaw_sign = None
        self._micro_yaw_degrees = 0.
        emit = (not self.heading_confirmed or abs(wrapped_error(heading, before)) >= 1.
                or self._heading_event_at is None or at-self._heading_event_at >= 1.)
        self.camera_heading, self.camera_source = heading % 360., source
        self.heading_uncertainty_deg = uncertainty_deg
        if self.heading_phase != 'confirmed' or self._steady_since is None:
            self._steady_since = at
        self.heading_phase = 'confirmed'
        self._recovery_follow_seconds = self.config.follow_timeout_seconds
        self.follow_rejection = None
        self._follow_character_before = self.camera_heading
        self._confirmed_at = at
        self._axis_history.append((at, self.camera_heading, self.turn_epoch))
        self._follow_started = None
        self._follow_wall_started = None
        self._follow_held_origin = self.total_held
        if emit:
            self._heading_event_at = at
            self._event('heading_confirmed', at, camera_prior_before=before,
                        character_heading=self.character_heading, heading=self.camera_heading,
                        measured_heading=measured_heading, correction_deg=wrapped_error(heading, before),
                        response_kind='steady_direct' if direct else 'displacement',
                        uncertainty_deg=uncertainty_deg, source=source,
                        calibration_eligible=direct and not was_prediction, pixels_per_degree=self.config.pixels_per_degree)
        return True

    def plan_yaw(self, desired):
        desired = finite(desired, low=-1e12) % 360.
        error = wrapped_error(desired,self.camera_heading)
        pixels = min(self.config.max_pixels,max(1,round(abs(error)*self.config.pixels_per_degree)))
        sign = 1 if self.config.invert else -1
        return NavAction('yaw','route_heading',pixels*sign*(1 if error>0 else -1),desired,error)

    def commit_yaw(self, mouse_dx, *, at, moving):
        if type(mouse_dx) is not int or not 0 < abs(mouse_dx) <= self.config.max_pixels:
            raise NavigationError('转向派发结果非法')
        at = finite(at)
        yaw_degrees = abs(mouse_dx)/self.config.pixels_per_degree
        self._micro_yaw_degrees += yaw_degrees
        preserve_confirmation = (moving and self.heading_confirmed
            and self._micro_yaw_degrees <= self.config.deadzone_deg)
        if (self._calib_start_heading is None and self.heading_confirmed
                and self._confirmed_at is not None and 0 <= at-self._confirmed_at <= 1.5
                and self.camera_source in ('minimap_arrow+W_follow', 'bigmap_arrow+preceding_W_follow')):
            self._calib_start_heading = (self._confirmed_role_heading if self._confirmed_role_heading is not None
                                         else self.camera_heading)
            self._calib_source = self.camera_source
            self._calib_uncertainty = self.heading_uncertainty_deg
        if self.heading_phase!='align' or self._follow_character_before is None:
            self._follow_character_before=self.motion_heading_at(at)
        sign = 1 if mouse_dx > 0 else -1
        if self._last_yaw_sign is not None and sign != self._last_yaw_sign:
            self._calib_complex = True
        self._last_yaw_sign = sign
        self._calib_pixels += mouse_dx
        self.camera_heading = (self.camera_heading+(1 if self.config.invert else -1)*mouse_dx/self.config.pixels_per_degree)%360.
        self.camera_source = 'mouse_prediction'
        self.turn_epoch += 1
        self._axis_history.append((at, self.camera_heading, self.turn_epoch))
        self.total_pixels += abs(mouse_dx)
        self.total_turn_degrees += abs(mouse_dx)/self.config.pixels_per_degree
        self.leg_pixels += abs(mouse_dx)
        self.leg_turn_degrees += abs(mouse_dx)/self.config.pixels_per_degree
        self._last_yaw_at = at
        self._steady_since = None
        self._map_close_pending = self._closed_map_ready_at = None
        self._reset_speed_learning('new_yaw')
        if not preserve_confirmation:
            self._confirmed_at = None
            if yaw_degrees > self.config.deadzone_deg:
                self._headings.clear()
            self._bearings.clear()
            self.heading_phase = 'following' if moving else 'align'
            if moving and self._follow_started is None:
                self._follow_started = at
            if self._follow_wall_started is None:
                self._follow_wall_started = at
                self._follow_held_origin = self.total_held
        self._event('yaw_committed',at,mouse_dx=mouse_dx,camera_prior=self.camera_heading,
                    character_heading=self.character_heading,heading_measured=False,moving=moving)

    def _stationary_map_fresh(self,fix,now):
        # 采纳仍限8s；慢关图只保留已采纳、无W/转向的同次稳定证据。
        closure_fresh = (self._closed_map_ready_at is not None
                         and 0 <= now-self._closed_map_ready_at <= self.config.frame_max_age)
        return (self._stationary_map_stamp == fix.captured_at and 0 <= now-fix.captured_at
                and (now-fix.captured_at <= 8. or closure_fresh)
                and self._w_started is None and self._w_stopped is not None
                and self._w_stopped <= fix.captured_at and self.motion_after(fix.captured_at)[1] <= 1e-6)

    def complete_map_close(self, captured_at, *, started_at, ready_at, keys_released):
        """适配器确认授权关图全程松键；不改快照/箭头原采集时刻。"""
        captured_at, started_at, ready_at = finite(captured_at), finite(started_at), finite(ready_at)
        pending = self._map_close_pending
        if (keys_released is not True or pending is None or captured_at != pending['captured_at']
                or not pending['accepted_at'] <= started_at <= ready_at
                or ready_at-pending['accepted_at'] > 30. or self._w_started is not None
                or self.total_held != pending['held'] or self.turn_epoch != pending['turn_epoch']
                or self.last_absolute is None or self.last_absolute.captured_at != captured_at
                or self.motion_after(captured_at)[1] > 1e-6):
            raise NavigationError('大地图关闭的静止证据保管未确认；禁止刷新到点证据')
        self._map_close_pending = None  # 一次关图只能消费一次，不能反复延寿。
        self._closed_map_ready_at = ready_at
        self._event('stationary_map_close_confirmed', ready_at, captured_at=captured_at,
                    close_seconds=ready_at-started_at, position_timestamp_refreshed=False,
                    heading_timestamp_refreshed=False)

    def accept_bigmap(self, fix, *, now, character_heading=None, stationary_verified=False):
        now = finite(now)
        if type(stationary_verified) is not bool:
            raise NavigationError('停键稳定复核标志非法')
        stationary = (stationary_verified and self._w_started is None
            and self._w_stopped is not None and self._w_stopped <= fix.captured_at
            and 0 <= now-fix.captured_at <= 8. and self.motion_after(fix.captured_at)[1] <= 1e-6)
        if (fix.source != 'bigmap' or not fix.verified
                or not (self._fresh(fix.captured_at,now) or stationary)
                or self.last_absolute is not None and fix.captured_at <= self.last_absolute.captured_at):
            raise NavigationError('最终重锚缺少新鲜、已验证的大地图证据')
        ceiling = (self._anchor_distance*1.75+self._anchor_origin.uncertainty
                   +fix.uncertainty+12.*self.config.units)
        if fix.position.distance_to(self._anchor_origin.position) > ceiling:
            self.stop_reason = 'bigmap_anchor_unreachable'
            raise NavigationError('大地图位置超过实际持键可达范围；不重置盲推预算')
        if stationary:
            self.confirm_stationary(fix.captured_at)
        tail, held = self.motion_after(fix.captured_at)
        self.estimate = Point(fix.position.x+tail.x,fix.position.y+tail.y)
        self.last_fix = self.last_absolute = self._anchor_origin = fix
        self._trusted_fix_at = fix.captured_at
        self._anchor_motion = self._held_since_fix = held
        self._blind_heading_replans = 0
        self._anchor_distance = self._distance_since_fix = self.distance_after(fix.captured_at)
        self.uncertainty = fix.uncertainty+self._distance_since_fix*.25
        self._stationary_map_stamp = fix.captured_at if stationary else None
        self._closed_map_ready_at = None
        self._map_close_pending = (dict(captured_at=fix.captured_at, accepted_at=now,
            held=self.total_held, turn_epoch=self.turn_epoch) if stationary else None)
        self._reset_speed_learning('absolute_anchor')
        self._reset_measurement()
        self._candidates.clear()
        self._bearings.clear()
        self._headings.clear()
        self._stationary_fixes.clear()
        self._endpoint_wait_since = None
        self.position_phase = 'blind'
        self._replan_required = True
        self._replan_reason = 'bigmap_anchor'
        self.reanchors += 1
        # 独立绝对定位结束旧恢复窗，但静止角色角不能冒充镜头。
        if not self.heading_confirmed:
            self.heading_phase='align'
        self._follow_started=self._follow_wall_started=None
        self._follow_held_origin=self.total_held
        # 开图前有充分 W 跟随，且此后没有新的镜头转向，角色角才可确认镜头。
        follow_origin=(max(self._last_w_started,self._last_yaw_at or 0.)
                       if self._last_w_started is not None else None)
        followed = (self._w_stopped is not None and follow_origin is not None
                    and self._w_stopped-follow_origin >= self.config.follow_min_seconds+.4)
        if character_heading is not None:
            self.character_heading = finite(character_heading,low=-1e12)%360.
            self.character_at,self.character_source = fix.captured_at,'bigmap_arrow'
            if followed:
                self._confirm_heading(self.character_heading,fix.captured_at,'bigmap_arrow+preceding_W_follow')
        self._event('bigmap_anchor_accepted',fix.captured_at,x=fix.position.x,y=fix.position.y,
                    character_heading=character_heading,camera_confirmed_by_W=followed and character_heading is not None)

    def _position_fresh(self, now):
        return self.last_fix.source == 'minimap' and self._fresh(self.last_fix.captured_at,now)

    def _note_stationary(self, fix, strong):
        # 只收松键之后、没有W积分尾部的细纹理帧；任何粗帧或移动都清空。
        if (strong and not self.speed_learning_paused and self._w_started is None and self._w_stopped is not None
                and fix.captured_at >= self._w_stopped):
            self._stationary_fixes.append(fix)
        else:
            self._stationary_fixes.clear()

    def stationary_endpoint(self, target, *, now, radius):
        """终点小地图确认：松键后三张新鲜细纹理帧跨≥0.35s、互差≤1.5m、都在0.65半径内。

        只是航线终点的到点证据，不是绝对认证；PositionFix.verified 仍为 False。
        """
        fixes = list(self._stationary_fixes)
        if (len(fixes) < 3 or self._w_started is not None
                or not self._fresh(fixes[-1].captured_at, now)
                or fixes[-1].captured_at-fixes[0].captured_at < .35-1e-6):
            return None
        jitter = max(p.position.distance_to(q.position) for p in fixes for q in fixes)
        if jitter > 1.5*self.config.units:
            return None
        if any(p.position.distance_to(target) > radius*.65 for p in fixes):
            return None
        return fixes[-1]

    def arrow_tracked(self, now):
        """自上次细纹理小地图/大地图定位起箭头从未断档，且此刻仍新鲜。

        这时盲推方向是逐帧实测的角色角，不是镜头先验；只用于放宽盲推预算和
        弧线过点，不提升位置认证等级。
        """
        # G41 约束保留：额外海面预算只给本航线已有独立大地图锚的情形（TP 缓存原点可能错）。
        return bool(self.last_absolute is not None and self.last_absolute.verified
                    and self._trusted_fix_at is not None and self.character_at is not None
                    and self._fresh(self.character_at, now)
                    and self._arrow_break_at <= self._trusted_fix_at
                    and self.character_uncertainty_deg <= 15.)

    def blind_limits(self, now, *, allow_extended=False):
        """只在有绝对锚、同段新鲜稳定角色角和远离转折时给有限额外航程。"""
        heading_samples=[(at,h) for at,h in self._headings if 0 <= now-at <= 1.5]
        stable=(len(heading_samples)>=3 and heading_samples[-1][0]-heading_samples[0][0]>=.3
                and all(abs(wrapped_error(h,self.camera_heading))<=8. for _,h in heading_samples))
        direct=self.camera_source in ('minimap_arrow+W_follow','bigmap_arrow+preceding_W_follow')
        eligible=bool(allow_extended and self.last_absolute is not None and self.last_absolute.verified
            and self.last_absolute.uncertainty <= 10.*self.config.units
            and self._anchor_distance <= 150.*self.config.units
            and self.heading_confirmed and not self._replan_required and self._course_heading is not None
            and direct and self.character_at is not None and self._fresh(self.character_at,now)
            and abs(wrapped_error(self.camera_heading,self._course_heading)) <= 15. and stable)
        if self.arrow_tracked(now):
            seconds,meters=self.config.tracked_blind_seconds,self.config.tracked_blind_meters
            self._blind_policy=_budget_label('arrow_tracked',seconds,meters)
            self._effective_blind_seconds,self._effective_blind_meters=seconds,meters
            return seconds,meters*self.config.units
        seconds=self.config.anchored_blind_seconds if eligible else self.config.blind_seconds
        meters=self.config.anchored_blind_meters if eligible else self.config.blind_meters
        self._blind_policy=_budget_label('anchored_fresh_heading' if eligible else 'normal',seconds,meters)
        self._effective_blind_seconds,self._effective_blind_meters=seconds,meters
        return seconds,meters*self.config.units

    def reached(self, target, *, now, must_reach=False, final=False, radius=None):
        radius = radius or self.config.arrival_meters*self.config.units
        self.arrival_evidence = None
        self.arrival_kind = None
        # 已采纳的绝对证据保存在独立通道，不能被后来的粗小地图覆盖。
        # 只有快照后没有新W、仍新鲜/停稳且误差半径满足，才保留此到达结论。
        absolute = self.last_absolute
        if (absolute is not None and self._w_started is None
                and self.motion_after(absolute.captured_at)[1] <= 1e-6
                and (self._fresh(absolute.captured_at, now) or self._stationary_map_fresh(absolute, now))
                and absolute.position.distance_to(target)+(absolute.uncertainty if must_reach or final else 0.) <= radius):
            # 必达/终点仍要求“距离+误差”整体落在半径内；普通点只要大地图实测落在半径内即可
            # （小地图到点同样不加误差）。202 w17：大地图 6.5m+误差 6.2m=12.7m>12m 被拒，
            # 之后小地图一直失败，角色绕点直到转向预算耗尽。
            self.arrival_evidence = absolute
            self.arrival_kind = 'bigmap_confirmed'
            return True
        if must_reach:
            return False
        if final:
            proof = (self.stationary_endpoint(target, now=now, radius=radius)
                     if self.config.minimap_endpoint else None)
            if proof is None:
                return False
            self.arrival_evidence = proof
            self.arrival_kind = 'minimap_endpoint_confirmed'
            return True
        if not self._position_fresh(now):
            return False
        fix = self.last_fix
        key = (target.x,target.y)
        if key != self._arrival_key:
            self._arrival_key=key
            self._arrival_stamps.clear()
        if fix.position.distance_to(target) > radius:
            self._arrival_stamps.clear()
            return False
        if not self._arrival_stamps or fix.captured_at != self._arrival_stamps[-1]:
            self._arrival_stamps.append(fix.captured_at)
        if len(self._arrival_stamps)>=2 and self._arrival_stamps[-1]-self._arrival_stamps[0]>=.15:
            self.arrival_evidence = fix
            self.arrival_kind = 'minimap_navigation_arrival'
            return True
        return False

    def coast_unmeasured(self, bound, *, now):
        """松键后滑行没有新鲜定位确认：滑行距离上界计入盲推距离与误差，估计位置不动。

        返回剩余盲推预算是否仍足够（False 时调用方应开大地图）。
        """
        bound = finite(bound, low=0.)
        now = finite(now)
        self._distance_since_fix += bound
        self.uncertainty += bound
        seconds, meters = self.blind_limits(now)
        self._event('coast_unmeasured', now, bound_world=bound,
                    blind_held_seconds=self._held_since_fix, blind_distance_world=self._distance_since_fix,
                    effective_blind_seconds=seconds, effective_blind_distance_world=meters)
        return self._held_since_fix < seconds and self._distance_since_fix < meters

    def arrival_pending(self, target, *, now, radius):
        """普通点只延迟旧目标转向，不把粗位置/过期快照变成到达证据。"""
        if self._position_fresh(now):
            return self.last_fix.position.distance_to(target) <= radius
        absolute = self.last_absolute
        # 大图已经显示在普通点附近，但误差半径未过精确门控：先等小图重建。
        # 慢关图之后最多等3s；这只是松键等待，不延长0.75s精确证据交接窗。
        closing_wait = (self._closed_map_ready_at is not None
                        and 0 <= now-self._closed_map_ready_at <= 3.)
        return bool(absolute is not None and absolute.verified and self._w_started is None
            and self.motion_after(absolute.captured_at)[1] <= 1e-6
            and (self._fresh(absolute.captured_at,now) or self._stationary_map_fresh(absolute,now) or closing_wait)
            and absolute.position.distance_to(target) <= radius)

    def decide(self, target, *, now, aim=None, final=False, must_reach=False, radius=None,
               allow_extended_blind=False):
        now = finite(now)
        if self.stop_reason:
            return NavAction('stop', self.stop_reason)
        if self.reached(target, now=now, final=final, must_reach=must_reach, radius=radius):
            return NavAction('reached', self.arrival_kind)
        fresh_position = self._position_fresh(now)
        self.position_phase = 'minimap' if fresh_position else 'blind'
        blind_seconds,blind_distance=self.blind_limits(now,allow_extended=allow_extended_blind)
        if (self._held_since_fix >= blind_seconds or self._distance_since_fix >= blind_distance):
            return NavAction('reanchor', 'position_blind_budget')
        follow_wall = (0. if self._follow_wall_started is None else now-self._follow_wall_started)
        follow_held = max(0., self.total_held-self._follow_held_origin)
        if (self.heading_phase == 'following' and self._follow_started is not None
                and (follow_held >= self._recovery_follow_seconds or follow_wall >= 12.
                     or (not self.speed_learning_paused and now-self._follow_started >= self._recovery_follow_seconds))):
            # 正常大弯仍在可分辨地收敛时保留连续W；仅放宽确认窗，不续任何盲推预算。
            if (fresh_position and self.character_at is not None and self._fresh(self.character_at,now)
                    and now-self._follow_started<8.
                    and (self._still_closing(self.character_heading,now)
                         or abs(wrapped_error(self.camera_heading,self.character_heading))<=max(12.,self.character_uncertainty_deg))):
                return NavAction('forward', 'character_follow_converging')
            # 已采纳的新鲜小地图+角色角可在本地停稳重对准；只有位置不能授权未知航向起步。
            local = (fresh_position and self.character_at is not None
                     and self._fresh(self.character_at, now))
            return NavAction('recover' if local else 'reanchor', 'W_follow_evidence_timeout')
        arrival_radius = radius or self.config.arrival_meters*self.config.units
        anchor_needs_approach = (self.last_absolute is not None and self._anchor_motion < .5
            and self.last_absolute.position.distance_to(target)+self.last_absolute.uncertainty > arrival_radius)
        if (self.last_absolute is not None and self.last_absolute.uncertainty >= arrival_radius
                and self.estimate.distance_to(target) <= arrival_radius):
            return NavAction('stop', 'arrival_uncertainty_exceeds_radius')
        # 允许小地图确认终点时：进入0.5半径先停键收束，停稳后在0.65半径内取三张细纹理帧；
        # 有界等待失败、丢失新鲜位置或必达点仍走大地图。
        endpoint = final and not must_reach and self.config.minimap_endpoint and not anchor_needs_approach
        if endpoint and fresh_position:
            waiting = self._endpoint_wait_since is not None
            if self.last_fix.position.distance_to(target) <= arrival_radius*(.65 if waiting else .5):
                if not waiting:
                    self._endpoint_wait_since = now
                if now-self._endpoint_wait_since <= self.ENDPOINT_WAIT_SECONDS:
                    return NavAction('wait', 'route_end_minimap_settle')
                return NavAction('reanchor', 'route_end_confirmation')
        elif endpoint and self._endpoint_wait_since is not None and self._w_started is None:
            return NavAction('reanchor', 'route_end_confirmation')
        # 只根据仍新鲜的测量接近终点；纯盲推靠近只能走位置预算重锚，不冒充已测接近。
        if ((final or must_reach) and fresh_position and not anchor_needs_approach
                and self.last_fix.position.distance_to(target) <= arrival_radius*.5):
            return NavAction('reanchor', 'route_end_confirmation' if final else 'must_reach_confirmation')
        if ((final or must_reach) and not fresh_position and self.total_held >= .5
                and self._held_since_fix >= .5 and not anchor_needs_approach
                and self.estimate.distance_to(target) <= arrival_radius*.5):
            # 已有实际W积分的盲推即将越过终点，停下安全核对；不是已测接近/完成。
            return NavAction('reanchor', 'blind_endpoint_guard')
        if (not final and not must_reach
                and self.arrival_pending(target,now=now,radius=arrival_radius)):
            return NavAction('wait', 'ordinary_arrival_pending')
        if self.heading_phase == 'following':
            return NavAction('forward', 'waiting_for_character_W_follow')
        if self.position_phase == 'blind' and self.heading_confirmed and not self._replan_required:
            # 只守住已经确定的直航角，不用盲推坐标去追另一航段或更改路线。
            if self._course_heading is not None and self.character_at is not None and self._fresh(self.character_at,now):
                drift=wrapped_error(self._course_heading,self.camera_heading)
                deadzone=max(self.config.deadzone_deg,min(15.,self.heading_uncertainty_deg))
                if abs(drift)>30.:
                    # 角色角是实测的，偏的是转向量（灵敏度未校准等），位置盲推仍在预算内可信。
                    # 先按实测角从推算位置重新规划转向，和小地图定位后一样用完本次预算；
                    # 同一次定位之后第二次偏航才开大地图（202 实测：大地图刚给的新预算 1.5～2s
                    # 就因这条再开一次）。
                    if self._blind_heading_replans < 1:
                        self._blind_heading_replans += 1
                        self._event('blind_heading_replan', now, course_heading=self._course_heading,
                                    camera_heading=self.camera_heading, drift_deg=drift,
                                    blind_held_seconds=self._held_since_fix,
                                    blind_distance_m=self._distance_since_fix/self.config.units)
                        self._replan_required = True
                        self._replan_reason = 'blind_heading_disagreement'
                        return self.decide(target, now=now, aim=aim, final=final, must_reach=must_reach,
                                           radius=radius, allow_extended_blind=allow_extended_blind)
                    return NavAction('reanchor','blind_heading_disagreement')
                if abs(drift)>deadzone:
                    proposal=self.plan_yaw(self._course_heading)
                    return NavAction('yaw','blind_course_hold',proposal.mouse_dx,
                                     proposal.desired_heading,proposal.error_deg)
            return NavAction('forward', 'bounded_dead_reckoning')
        position = self.control_position(now)
        destination = aim or target
        if destination == position:
            destination = target
        if destination == position:
            if not fresh_position:
                return NavAction('forward', 'bounded_dead_reckoning')
            return NavAction('reanchor', 'coincident_prediction_needs_measurement')
        desired = math.degrees(math.atan2(destination.y-position.y, destination.x-position.x)) % 360.
        error = wrapped_error(desired, self.camera_heading)
        deadzone = max(self.config.deadzone_deg, min(15., self.heading_uncertainty_deg))
        if abs(error) > deadzone:
            return self.plan_yaw(desired)
        self._replan_required = False
        self._course_heading = desired
        return NavAction('forward', 'camera_prior_aligned' if not self.heading_confirmed else 'minimap_tracking')

    def snapshot(self, now=None):
        self.update_speed(self._speed_at if now is None else now)
        return dict(position_phase=self.position_phase,heading_phase=self.heading_phase,
                    camera_prior_heading=self.camera_heading,camera_heading_source=self.camera_source,
                    character_heading=self.character_heading,character_captured_at=self.character_at,
                    character_source=self.character_source,motion_bearing=self.motion_bearing,
                    character_observation_tail=list(self._character_history),
                    heading_uncertainty_deg=self.heading_uncertainty_deg,
                    replan_required=self._replan_required, replan_reason=self._replan_reason,
                    blind_held_seconds=self._held_since_fix,blind_distance_m=self._distance_since_fix/self.config.units,
                    effective_blind_seconds=self._effective_blind_seconds,effective_blind_distance_m=self._effective_blind_meters,
                    blind_policy=self._blind_policy,course_heading=self._course_heading,
                    total_held_seconds=self.total_held,total_coast_seconds=self.total_coast,
                    residual_speed_fraction=self.residual_fraction(self._speed_at if now is None else now),
                    follow_wall_started=self._follow_wall_started,follow_held_origin=self._follow_held_origin,
                    speed_learning_paused=self.speed_learning_paused,
                    estimate=dict(x=self.estimate.x,y=self.estimate.y),
                    estimate_uncertainty_world=self.uncertainty,position_source=self.last_fix.source,
                    position_captured_at=self.last_fix.captured_at,position_absolute_verified=self.last_fix.verified,
                    last_rejection=self.last_rejection,follow_rejection=self.follow_rejection,
                    position_evidence_age=(None if now is None else now-self.last_fix.captured_at),
                    character_evidence_age=(None if now is None or self.character_at is None else now-self.character_at),
                    reanchors=self.reanchors,turn_epoch=self.turn_epoch,
                    speed_model=self.speed_model.snapshot(self._speed_at) if self.speed_model is not None else None,
                    speed_world_per_second=self.speed,speed_upper_world=self.speed_upper,
                    effective_config=asdict(self.config),sensitivity_calibrated=self.sensitivity_calibrated,
                    sensitivity_samples=len(self._calib_samples),stop_reason=self.stop_reason,
                    stationary_fixes=len(self._stationary_fixes),endpoint_wait_since=self._endpoint_wait_since,
                    arrow_tracked=self.arrow_tracked(self._speed_at if now is None else now))


def active_leg_aim(position, start, end, *, units, lookahead_m=25.):
    """只追当前有序航段，增加前视避免弱定位横向噪声造成原地反复转向。"""
    dx,dy=end.x-start.x,end.y-start.y
    length=math.hypot(dx,dy)
    if length<=1e-6:
        return end
    along=max(0.,min(length,((position.x-start.x)*dx+(position.y-start.y)*dy)/length))
    aim=min(length,along+lookahead_m*units)
    return Point(start.x+dx*aim/length,start.y+dy*aim/length)
