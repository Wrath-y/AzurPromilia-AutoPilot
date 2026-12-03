"""固定镜头 WASD 纯核心；不发送输入，不把箭头/地图北向当作 W。

调用方必须验证大地图玩家标记，再构造 Measurement。地图中心/预测坐标不合格。
894 坐骑面板值对应真机实测 12.96 m/s（3.275 u/m 下折合 42.44 u/s）；执行速度来自独立 W、D 实测位移与动态学习。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from src.map.geometry import Point, point_in_polygon

UNITS_PER_METER = 3.2768
MAX_PULSE_SECONDS = 0.5
MAX_HEADINGS = 32


class NavigationError(ValueError):
    """Invalid or unsafe navigation evidence; caller must stop, not fall back."""


class SmoothAltitudeInterrupted(NavigationError):
    """移动升降未确认完成，不能自动回传送点重放该航线。"""


def _number(value: float, low: float, high: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise NavigationError("数值不是有限数或超出范围")


def _text(value: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 160:
        raise NavigationError("标识无效")


def _point(value: Point) -> None:
    _number(value.x, -1_000_000, 1_000_000)
    _number(value.y, -1_000_000, 1_000_000)


def continuous_effective_seconds(elapsed_before, elapsed_after, transition):
    """Integral of one startup ramp over a disjoint, real held-time interval.

    The caller supplies cumulative ages from a physical direction epoch, not
    requested window durations. Same-axis windows therefore never restart the
    ramp. This is a prior, not calibration or proof of measured progress.
    """
    _number(elapsed_before, 0, 1e15)
    _number(elapsed_after, elapsed_before, 1e15)
    _number(transition, .001, 60)
    def integral(seconds):
        return seconds * seconds / (2 * transition) if seconds < transition else seconds - transition / 2
    return max(0., integral(elapsed_after) - integral(elapsed_before))


@dataclass(frozen=True)
class Context:
    map_id: str
    camera_id: str
    speed_id: str  # mount + movement mode + speed setting; change invalidates evidence
    calibration_id: str

    def __post_init__(self):
        for value in (self.map_id, self.camera_id, self.speed_id, self.calibration_id):
            _text(value)


@dataclass(frozen=True)
class Measurement:
    position: Point
    captured_at: float  # monotonic capture time, or inference time for an unverified cache seed
    frame_id: str
    context: Context
    verified: bool = False
    source: str = "bigmap_player_marker"

    def __post_init__(self):
        _point(self.position)
        _number(self.captured_at, 0, 1e15)
        _text(self.frame_id)
        if not isinstance(self.context, Context) or type(self.verified) is not bool:
            raise NavigationError("定位测量无效")
        if self.source not in ("bigmap_player_marker", "tp_observation_cache", "dead_reckoning", "minimap_tp_arrival"):
            raise NavigationError("不支持的位置测量来源")
        if self.source != "bigmap_player_marker" and self.verified:
            raise NavigationError("缓存或预测位置不是新鲜的已验证角色标记")

    def require_verified(self):
        if not self.verified:
            raise NavigationError("角色标记未验证")


@dataclass(frozen=True)
class MotionSample:
    key: str
    before: Measurement
    after: Measurement
    held_seconds: float  # measured key-down to key-up, not requested duration

    def velocity(self) -> Point:
        if self.key not in ("W", "D"):
            raise NavigationError("W 和 D 需要分别校准")
        self.before.require_verified()
        self.after.require_verified()
        _number(self.held_seconds, 0.02, MAX_PULSE_SECONDS)
        interval = self.after.captured_at - self.before.captured_at
        if (self.before.context != self.after.context or self.before.frame_id == self.after.frame_id
                or interval < self.held_seconds or interval > 30):
            raise NavigationError("样本测量不兼容或顺序错误")
        distance = self.before.position.distance_to(self.after.position)
        if distance < 0.5:
            raise NavigationError("移动距离相对定位噪声太小")
        speed = distance / self.held_seconds
        _number(speed, 0.5, 100 * UNITS_PER_METER)
        return Point((self.after.position.x - self.before.position.x) / self.held_seconds,
                     (self.after.position.y - self.before.position.y) / self.held_seconds)


@dataclass(frozen=True)
class Calibration:
    w_sample: MotionSample
    d_sample: MotionSample

    def __post_init__(self):
        if self.w_sample.key != "W" or self.d_sample.key != "D":
            raise NavigationError("每个轴需要一个独立样本")
        w, d = self.w_sample.velocity(), self.d_sample.velocity()
        if self.w_sample.before.context != self.d_sample.before.context:
            raise NavigationError("两个轴的样本上下文不同")
        # Shared boundary frame is OK; overlapping movement intervals are not independent.
        if not (self.w_sample.after.captured_at <= self.d_sample.before.captured_at
                or self.d_sample.after.captured_at <= self.w_sample.before.captured_at):
            raise NavigationError("两个轴的样本时间重叠")
        # Exact 2-norm condition number of [W D], stable via determinant.
        trace = w.x * w.x + w.y * w.y + d.x * d.x + d.y * d.y
        determinant = w.x * d.y - w.y * d.x
        largest = (trace + math.sqrt(max(0, trace * trace - 4 * determinant * determinant))) / 2
        if abs(determinant) < 1e-9 or largest / abs(determinant) > 10:
            raise NavigationError("W/D 速度基病态，无法求解")

    @property
    def context(self) -> Context:
        return self.w_sample.before.context

    @property
    def basis(self) -> tuple[Point, Point]:
        """Columns of the 2x2 matrix, bwiki units/second; not absolute north/east."""
        return self.w_sample.velocity(), self.d_sample.velocity()


@dataclass(frozen=True)
class Decision:
    arrived: bool
    key: str | None = None
    seconds: float = 0
    predicted_residual: Point | None = None  # diagnostic only, never a Measurement


class CruiseTestController:
    """Provisional fixed-camera experiment, never a Calibration or stored profile.

    Speed remains the user's prior. Turn transients cannot train either axis.
    Reachable disks protect against unknown direction during a key transition;
    they are conservative test envelopes, not a terrain/physics certification.
    """
    MAX_PULSES = 10
    BUDGET_SECONDS = 180
    MAX_STATIONS = 3
    # User's 60fps recording. Quarter-turn is only a provisional estimate;
    # do not interpolate rotation or fit steady speed from transient samples.
    START_SECONDS = 54 / 60
    HALF_TURN_SECONDS = 56 / 60
    REVERSAL_SETTLE_SECONDS = 57 / 60
    QUARTER_TURN_ESTIMATE = 28 / 60
    SCHEDULING_ALLOWANCE = .05

    def transition_seconds(self, key):
        previous = getattr(self, "last_key", None)
        if previous is None or previous == key:
            return self.START_SECONDS  # map observation stops between pulses
        # Even 90-degree changes use the conservative reversal settle bound.
        return max(self.START_SECONDS, self.REVERSAL_SETTLE_SECONDS)

    def continuous_transition_seconds(self, key, *, previous_key=None):
        """Fixed for an epoch; do not recompute from ``last_key`` each window."""
        keys = ('W', 'A', 'S', 'D', 'WA', 'WD', 'SA', 'SD')
        if key not in keys or (previous_key is not None and previous_key not in keys):
            raise NavigationError("连续移动轴无效")
        return (self.START_SECONDS if previous_key is None or previous_key == key
                else max(self.START_SECONDS, self.REVERSAL_SETTLE_SECONDS))

    def continuous_delta(self, key, elapsed_before, elapsed_after, *, previous_key=None):
        """Prediction only; no input, pending pulse or calibration side effects."""
        if self.heading is None:
            raise NavigationError("连续移动需要已知的固定镜头速度基")
        transition = self.continuous_transition_seconds(key, previous_key=previous_key)
        seconds = continuous_effective_seconds(elapsed_before, elapsed_after, transition)
        axis = self.movement_axes[key]
        return Point(axis.x * self.speed * seconds, axis.y * self.speed * seconds)

    def __init__(self, *, units=3.2768, speed_input=894, pulse_seconds=1.5,
                 tolerance_m=5.0, boundary, holes=(), speed_gain=1.0):
        _number(units, .01, 100)
        _number(speed_input, 1, 10000)
        _number(pulse_seconds, .05, 2)
        _number(tolerance_m, 1, 5)
        # 实测运动增益基线（路线 101 中位数 1.45）：面板速度换算后整体放大。
        # 每次运行的 MotionLearning 在此基线之上继续学习一个额外的 [0.8,1.2]
        # 有限增益（controller.speed = learning.speed * learning.gain），
        # 因此 1.45 只是先验，不是学习结果本身。
        _number(speed_gain, 0.5, 2.0)
        # 894 坐骑面板值对应真机实测 12.96 m/s 基准速度（在 3.275 u/m 下折合 42.44 u/s）
        base_speed_mps = (speed_input / 894.0) * 12.96
        self.units = units
        self.speed = base_speed_mps * units * speed_gain
        self.pulse_seconds, self.tolerance = pulse_seconds, tolerance_m * units
        self.rings = [list(boundary), *[list(h) for h in holes]]
        for ring in self.rings:
            if len(ring) < 3:
                raise NavigationError("地图边界/空洞无效")
            for x, y in ring:
                _point(Point(x, y))
        self.heading = None
        self.count = 0
        self.pending = None
        self.current = None
        self.faulted = False

    def inside(self, p):
        return (point_in_polygon((p.x, p.y), self.rings[0]) and
                not any(point_in_polygon((p.x, p.y), h) for h in self.rings[1:]))

    @staticmethod
    def _edge_distance(p, a, b):
        dx, dy = b[0]-a[0], b[1]-a[1]
        t = max(0, min(1, ((p.x-a[0])*dx+(p.y-a[1])*dy) / (dx*dx+dy*dy))) if dx or dy else 0
        return math.hypot(p.x-a[0]-t*dx, p.y-a[1]-t*dy)

    def clearance(self, p):
        if not self.inside(p):
            return 0
        return min(self._edge_distance(p, a, b) for ring in self.rings
                   for a, b in zip(ring, ring[1:]+ring[:1]))

    def safe_leg(self, a, b):
        # Exact edge intersection rejection, including concavities and holes.
        if not self.inside(a) or not self.inside(b):
            return False
        def cross(p, q, r):
            return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
        p, q = (a.x, a.y), (b.x, b.y)
        for ring in self.rings:
            for r, s in zip(ring, ring[1:]+ring[:1]):
                if (max(min(p[0], q[0]), min(r[0], s[0])) <= min(max(p[0], q[0]), max(r[0], s[0])) and
                    max(min(p[1], q[1]), min(r[1], s[1])) <= min(max(p[1], q[1]), max(r[1], s[1])) and
                    cross(p,q,r)*cross(p,q,s) <= 0 and cross(r,s,p)*cross(r,s,q) <= 0):
                    return False
        return True

    def route(self, origin, stations):
        """Nearest <=3 stored stations, each <=50m away; no bridging unsafe legs."""
        origin.require_verified()
        remaining = list(stations)
        route, p = [], origin.position
        for _ in range(self.MAX_STATIONS):
            candidates = [q for q in remaining if self.tolerance < p.distance_to(q) <= 50*self.units
                          and self.safe_leg(p, q)]
            if not candidates:
                break
            p = min(candidates, key=p.distance_to)
            route.append(p)
            remaining.remove(p)
        if not route:
            raise NavigationError("50 米内没有安全站点；请手动移动到已存站点附近")
        return route

    def _measurement(self, m):
        m.require_verified()
        if not self.inside(m.position):
            raise NavigationError("实测角色位置在边界外或空洞内")
        if self.current is not None and (m.context != self.current.context or m != self.current):
            raise NavigationError("定位测量或上下文不符；请先观测待处理的按键脉冲")

    def next_step(self, m, target):
        if self.faulted or self.pending is not None:
            raise NavigationError("控制器已停止或按键脉冲等待观测")
        self._measurement(m)
        _point(target)
        if self.heading is not None and m.position.distance_to(target) <= self.tolerance:
            return Decision(True)
        if self.count >= self.MAX_PULSES:
            raise NavigationError("已达到 10 次按键脉冲上限")
        if not self.safe_leg(m.position, target):
            raise NavigationError("目标航段不安全")
        key, duration = 'W', self.pulse_seconds
        if self.heading is not None:
            dx, dy = target.x-m.position.x, target.y-m.position.y
            projections = [(dx*v.x+dy*v.y, k) for k, v in self.axes.items()]
            projection, key = max(projections)
            duration = min(duration, projection/self.speed)
        if duration < .05:
            raise NavigationError("按键脉冲太短，无法分辨位移")
        # 1.5x prior plus 2m reserve; includes unknown transient and endpoint bias.
        # Reserve the entire hard-cap disk, including watchdog scheduling,
        # rather than assuming the planned duration is a physical guarantee.
        radius = self.speed * 2.0 * 1.5 + 2*self.units
        if self.clearance(m.position) <= radius:
            raise NavigationError("离边界/空洞太近，按键脉冲可达范围不安全")
        self.pending = (m, target, key, duration)
        self.count += 1
        return Decision(False, key, duration)

    @property
    def axes(self):
        a = math.radians(self.heading)
        w, d = Point(math.cos(a), math.sin(a)), Point(math.sin(a), -math.cos(a))
        return {'W': w, 'D': d, 'S': Point(-w.x, -w.y), 'A': Point(-d.x, -d.y)}

    @property
    def movement_axes(self):
        """Eight unit vectors, not sqrt(2) speed. Diagonal speed is unverified."""
        axes = self.axes
        for keys in ('WA', 'WD', 'SA', 'SD'):
            a, b = (axes[k] for k in keys)
            axes[keys] = Point((a.x+b.x)/math.sqrt(2), (a.y+b.y)/math.sqrt(2))
        return axes

    def quantized_axis(self, position, target, *, deadzone_deg=10.0):
        """Nearest of the eight movement axes for the bearing to ``target``.

        Continuous-steering helper (not a pulse reservation): returns
        ``(key, bearing_error_deg)`` where ``key`` is one of
        ``W/A/S/D/WA/WD/SA/SD`` and ``bearing_error_deg`` is the absolute angle
        between the current key's axis and the desired bearing. ``None`` when
        the target coincides with the position (no direction). The deadzone is
        applied by the caller; this method only quantizes.
        """
        _point(position)
        _point(target)
        _number(deadzone_deg, 0., 180.)
        dx, dy = target.x-position.x, target.y-position.y
        if dx == 0 and dy == 0:
            return None, 0.
        bearing = math.degrees(math.atan2(dy, dx)) % 360
        def angle_of(axis):
            return math.degrees(math.atan2(axis.y, axis.x)) % 360
        best_key, best_error = None, None
        for key, axis in self.movement_axes.items():
            error = abs((angle_of(axis)-bearing+180) % 360 - 180)
            if best_error is None or error < best_error:
                best_key, best_error = key, error
        return best_key, float(best_error)

    def movement_step(self, position, target, *, max_seconds=None):
        """Minimum predicted residual, including short cardinal trim pulses.

        Does not learn speed or direction from turn transients. Caller must check
        uncertainty, reachable disk and actual map feedback before continuing.
        """
        _point(position)
        _point(target)
        bound = self.pulse_seconds if max_seconds is None else min(self.pulse_seconds, max_seconds)
        _number(bound, .001, 2)
        dx, dy = target.x-position.x, target.y-position.y
        candidates = []
        for key, axis in self.movement_axes.items():
            duration = min(bound, max(0., (dx*axis.x+dy*axis.y)/self.speed))
            residual = Point(dx-axis.x*self.speed*duration, dy-axis.y*self.speed*duration)
            if duration >= .05:
                candidates.append((math.hypot(residual.x, residual.y), len(key), key, duration, residual))
        if not candidates:
            # 剩余投影不足一个最小脉冲（0.05s×speed）：目标已在扫描圈内，
            # 按 50m 发现圈语义视为到达，而非异常停机。
            return Decision(True)
        _, _, key, duration, residual = min(candidates)
        return Decision(False, key, duration, residual)

    def observe(self, after, *, held_seconds, released_at):
        if self.pending is None or self.faulted:
            raise NavigationError("没有待观测的巡航脉冲")
        before, target, key, requested = self.pending
        self.faulted = True  # every rejected result permanently stops this experiment
        after.require_verified()
        _number(held_seconds, .001, min(2.0, requested + self.SCHEDULING_ALLOWANCE))
        _number(released_at, before.captured_at + held_seconds, 1e15)
        if (after.context != before.context or after.frame_id == before.frame_id or
                after.captured_at <= max(before.captured_at, released_at)):
            raise NavigationError("需要松键后同一上下文的新鲜定位")
        dx, dy = after.position.x-before.position.x, after.position.y-before.position.y
        distance = math.hypot(dx, dy)
        if distance > self.speed*held_seconds*1.5 + 2*self.units or not self.safe_leg(before.position, after.position):
            raise NavigationError("观测到的位移不可达或越过边界")
        # Resolution floor is deliberately not the tiny repeat-frame jitter.
        floor = 1*self.units
        progress = before.position.distance_to(target)-after.position.distance_to(target)
        transition = self.transition_seconds(key)
        steady_seconds = max(0, held_seconds - transition)
        if self.heading is None:
            if distance < max(3*self.units, self.speed*steady_seconds*.35):
                raise NavigationError("W 探测方向无法确定；不自动重试")
            self.heading = math.degrees(math.atan2(dy, dx)) % 360
        else:
            axis = self.axes[key]
            if progress < floor or dx*axis.x+dy*axis.y < floor:
                raise NavigationError("没有明确的前进方向进展；停止，不学习转向过渡")
        self.current, self.pending, self.faulted = after, None, False
        self.last_key = key
        return {'displacement_world': distance, 'progress_world': progress,
                'transition_seconds_conservative': transition, 'steady_seconds_available': steady_seconds,
                'quarter_turn_seconds_provisional': self.QUARTER_TURN_ESTIMATE,
                'heading_degrees': self.heading, 'speed_prior_world_per_second': self.speed,
                'quality': 'provisional; cross-open bias unknown; repeatability is not accuracy'}


@dataclass(frozen=True)
class HeadingSample:
    session_id: str
    degrees: float

    def __post_init__(self):
        _text(self.session_id)
        _number(self.degrees, 0, 360)


@dataclass(frozen=True)
class TPProfile:
    """Stable TP ID + coordinates, scoped by calibration.context.map_id.

    Headings are measured post-arrival observations, NOT W/camera orientation.
    A changed context replaces calibration and discards old headings via with_calibration.
    """
    tp_id: str
    tp_position: Point
    calibration: Calibration
    headings: tuple[HeadingSample, ...] = ()

    def __post_init__(self):
        _text(self.tp_id)
        _point(self.tp_position)
        if len(self.headings) > MAX_HEADINGS or len({h.session_id for h in self.headings}) != len(self.headings):
            raise NavigationError("朝向记录过多或会话重复")

    @property
    def key(self) -> tuple[str, str, float, float]:
        return (self.calibration.context.map_id, self.tp_id, self.tp_position.x, self.tp_position.y)

    def with_calibration(self, calibration: Calibration) -> TPProfile:
        if calibration.context.map_id != self.calibration.context.map_id:
            raise NavigationError("TP 属于另一张地图")
        return replace(self, calibration=calibration,
                       headings=self.headings if calibration == self.calibration else ())

