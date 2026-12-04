"""状态估计（方案 B）：位置/速度卡尔曼 + 镜头/角色朝向滤波 + 三档速度模型。

* 位置/速度：4 维线性 KF。过程模型让速度以时间常数 τ 趋向"指令速度"
  （持 W：沿角色朝向的稳态速度；松 W：滑行衰减；点 S：快速归零）。
  观测带采集时刻：迟到的观测回到历史锚点重放（保留约 4 秒），卡方门控剔除异常，
  连续 3 次被拒但彼此一致则判定估计发散并重置。
* 镜头朝向：``camera = offset - k·(S - S0)``，S 为累计逻辑鼠标像素，k = 1/像素每度；
  (offset, k) 用 2 维 KF 在线修正——鼠标积分本身精确，只有偏置与灵敏度未知。
* 角色朝向：持 W 时以在线估计的转速追随镜头，否则不动；箭头与 VO 航迹角修正它；
  "稳态"（持 W、上次转镜头后已收敛）时同一观测也修正镜头 offset/k。

所有时间均为 perf_counter 秒；角度为世界方位角（东 0°，逆时针）。
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass

import numpy as np

from .geometry import angle_diff, bearing, wrap360
from .camera_course import CameraCourseObserver


@dataclass
class EstimatorConfig:
    units: float = 3.2768            # 单位/米
    speed: float = 29.72             # 稳态 W 速度（单位/秒），默认面板 907/100 m/s
    accel_tau: float = 0.45          # 起步
    follow_tau: float = 0.25         # 持 W 时速度方向贴合角色朝向
    coast_tau: float = 4.0           # 松 W 滑行：实测近匀速滑约 4.8s（~40m），长时间常数近似
    brake_tau: float = 0.06          # 点 S
    brake_window: float = 0.18
    turn_rate: float = 90.0          # 角色追随镜头的转速先验（°/s），在线修正
    turn_rate_bounds: tuple = (40.0, 110.0)
    pixels_per_degree: float = 15.0
    estimate_ppd: bool = True
    history_seconds: float = 4.0
    fix_gate: float = 13.8           # χ²(2) 99.9%
    velocity_gate: float = 18.4      # χ²(2) 99.99%
    heading_gate_sigma: float = 4.0
    initial_camera_sigma: float = 10.0
    camera_course_sync: bool = False  # 显式试用：持W稳定箭头＋SIFT航迹校正偏置


@dataclass(frozen=True)
class NavState:
    t: float
    position: tuple[float, float]
    velocity: tuple[float, float]
    position_sigma: float
    speed: float
    camera_yaw: float
    camera_sigma: float
    character_heading: float | None
    character_sigma: float
    turn_rate: float
    speed_gain: float
    pixels_per_degree: float
    holding: bool
    last_fix_at: float | None
    steady: bool
    hold_seconds: float = 0.0
    turn_rate_samples: int = 0
    arrow_heading: float | None = None
    arrow_captured_at: float | None = None
    arrow_sigma: float | None = None

    def to_dict(self) -> dict:
        return dict(t=self.t, x=round(self.position[0], 2), y=round(self.position[1], 2),
                    vx=round(self.velocity[0], 2), vy=round(self.velocity[1], 2),
                    position_sigma=round(self.position_sigma, 2), speed=round(self.speed, 2),
                    camera_yaw=round(self.camera_yaw, 2), camera_sigma=round(self.camera_sigma, 2),
                    character_heading=None if self.character_heading is None else round(self.character_heading, 2),
                    character_sigma=round(self.character_sigma, 2), turn_rate=round(self.turn_rate, 1),
                    speed_gain=round(self.speed_gain, 3), pixels_per_degree=round(self.pixels_per_degree, 3),
                    holding=self.holding, last_fix_at=self.last_fix_at, steady=self.steady,
                    hold_seconds=round(self.hold_seconds, 2), turn_rate_samples=self.turn_rate_samples,
                    arrow_heading=self.arrow_heading, arrow_captured_at=self.arrow_captured_at,
                    arrow_sigma=self.arrow_sigma)


# ── 位置/速度 KF ──

@dataclass
class _Anchor:
    t: float
    x: np.ndarray
    P: np.ndarray
    vcmd: tuple[float, float]
    tau: float
    q: float


def _propagate(x, P, dt, vcmd, tau, q):
    if dt <= 0:
        return x, P
    if math.isfinite(tau) and tau > 0:
        a = math.exp(-dt / tau)
        b = tau * (1.0 - a)
    else:
        a, b = 1.0, dt
    F = np.array([[1, 0, b, 0], [0, 1, 0, b], [0, 0, a, 0], [0, 0, 0, a]], float)
    u = np.array([(dt - b) * vcmd[0], (dt - b) * vcmd[1], (1 - a) * vcmd[0], (1 - a) * vcmd[1]])
    Q = np.zeros((4, 4))
    Q[0, 0] = Q[1, 1] = q * dt ** 3 / 3.0 + 0.05 * dt
    Q[2, 2] = Q[3, 3] = q * dt
    Q[0, 2] = Q[2, 0] = Q[1, 3] = Q[3, 1] = q * dt ** 2 / 2.0
    return F @ x + u, F @ P @ F.T + Q


_H_POS = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
_H_VEL = np.array([[0, 0, 1, 0], [0, 0, 0, 1]], float)


def _update(x, P, H, z, R):
    y = np.asarray(z, float) - H @ x
    S = H @ P @ H.T + R
    Si = np.linalg.inv(S)
    K = P @ H.T @ Si
    x = x + K @ y
    I = np.eye(4)
    P = (I - K @ H) @ P @ (I - K @ H).T + K @ R @ K.T
    return x, P, float(y @ Si @ y)


class PositionFilter:
    def __init__(self, cfg: EstimatorConfig, position, sigma, t):
        self.cfg = cfg
        x = np.array([position[0], position[1], 0.0, 0.0], float)
        P = np.diag([sigma ** 2, sigma ** 2, 4.0, 4.0])
        self._anchors = [_Anchor(float(t), x, P, (0.0, 0.0), cfg.coast_tau, 4.0)]
        self._meas: list = []   # (t, kind, z, R)，仅已采纳
        self._rejected: deque = deque(maxlen=4)
        self.last_fix_at = float(t)   # 初始位置（TP/大地图/步行终点）即一次定位
        self.events: list = []

    @property
    def latest(self) -> _Anchor:
        return self._anchors[-1]

    def advance(self, t, vcmd, tau, q):
        last = self._anchors[-1]
        if t <= last.t:
            last.vcmd, last.tau, last.q = vcmd, tau, q
            return
        x, P = _propagate(last.x, last.P, t - last.t, last.vcmd, last.tau, last.q)
        self._anchors.append(_Anchor(float(t), x, P, vcmd, tau, q))
        horizon = t - self.cfg.history_seconds
        while len(self._anchors) > 2 and self._anchors[1].t <= horizon:
            self._anchors.pop(0)
        oldest = self._anchors[0].t
        self._meas = [m for m in self._meas if m[0] >= oldest]

    def state_at(self, t):
        last = self._anchors[-1]
        return _propagate(last.x, last.P, max(0.0, t - last.t), last.vcmd, last.tau, last.q)

    def _prior_at(self, t):
        times = [a.t for a in self._anchors]
        i = max(0, bisect_right(times, t) - 1)
        a = self._anchors[i]
        x, P = _propagate(a.x, a.P, max(0.0, t - a.t), a.vcmd, a.tau, a.q)
        return i, x, P

    def _replay_from(self, i):
        """锚点 i 的状态已改：按记录的分段参数与已采纳观测重放到最新锚点。"""
        for j in range(i, len(self._anchors) - 1):
            a, b = self._anchors[j], self._anchors[j + 1]
            x, P, t = a.x, a.P, a.t
            for m in self._meas:
                if a.t < m[0] <= b.t:
                    x, P = _propagate(x, P, m[0] - t, a.vcmd, a.tau, a.q)
                    x, P, _ = _update(x, P, m[1], m[2], m[3])
                    t = m[0]
            x, P = _propagate(x, P, b.t - t, a.vcmd, a.tau, a.q)
            b.x, b.P = x, P

    def _insert(self, t, H, z, R, gate):
        if t < self._anchors[0].t:
            return False, math.inf, "too_old"
        if t > self._anchors[-1].t:
            last = self._anchors[-1]
            self.advance(t, last.vcmd, last.tau, last.q)
        i, x, P = self._prior_at(t)
        y = np.asarray(z, float) - H @ x
        S = H @ P @ H.T + R
        nis = float(y @ np.linalg.inv(S) @ y)
        if gate is not None and nis > gate:
            return False, nis, "gate"
        a = self._anchors[i]
        # 在锚点 i 内插入观测并重放
        self._meas.append((float(t), H, np.asarray(z, float), np.asarray(R, float)))
        self._meas.sort(key=lambda m: m[0])
        if t == a.t:
            a.x, a.P, _ = _update(a.x, a.P, H, z, R)
        self._replay_from(i)
        return True, nis, ""

    def observe_position(self, z, sigma, t, *, gate=True, allow_reset=True):
        # 高速飞行期间存在帧延迟与速度增益波动，按当前预测速度引入动态观测方差，
        # 避免 14~20 单位的正常巡航残差被过窄的 1.7u 先验方差误判为野点（静止时附加项为 0，不影响定点精度）。
        x_pred, _ = self.state_at(float(t))
        v_est = math.hypot(float(x_pred[2]), float(x_pred[3]))
        eff_sigma = math.hypot(float(sigma), 0.14 * v_est)
        R = np.eye(2) * eff_sigma ** 2
        blind_age = (float(t) - self.last_fix_at) if self.last_fix_at is not None else 0.0
        # 盲推超过 2.0s / 3.5s 后重新抓到绝对定位时平滑放宽门限，避免把真实重连当“瞬移”拒掉。
        if gate:
            if blind_age >= 3.5:
                eff_gate = self.cfg.fix_gate * 4.0
            elif blind_age >= 2.0:
                eff_gate = self.cfg.fix_gate * 3.0
            else:
                eff_gate = self.cfg.fix_gate
        else:
            eff_gate = None
        ok, nis, reason = self._insert(t, _H_POS, z, R, eff_gate)
        if ok:
            self.last_fix_at = max(self.last_fix_at or -math.inf, float(t))
            self._rejected.clear()
            return True, nis, ""
        if not allow_reset:
            # bridge 复核候选不可污染普通一致恢复队列，也不能靠重复拒绝续租预算。
            self._rejected.clear()
            return False, nis, reason
        if reason == "gate":
            self._rejected.append((float(t), tuple(z), float(sigma)))
            min_consistent = 2 if blind_age >= 1.5 else 3
            if self._consistent_rejections(min_count=min_consistent):
                self.reset(z, max(float(sigma) * 1.5, 2.0 * self.cfg.units), t, keep_velocity=True)
                self.events.append(dict(event="position_reset", at=float(t), x=z[0], y=z[1],
                                        reason="consistent_rejected_fixes"))
                return True, nis, "reset"
        return False, nis, reason

    def _consistent_rejections(self, *, min_count=3):
        if len(self._rejected) < min_count:
            return False
        recent = list(self._rejected)[-min_count:]
        if recent[-1][0] - recent[0][0] > 3.0:
            return False
        _, P = self.state_at(recent[-1][0])
        speed_bound = max(5.0 * self.cfg.units, math.sqrt(P[2, 2] + P[3, 3]) + self.cfg.speed * 1.2)
        for (ta, za, sa), (tb, zb, sb) in zip(recent, recent[1:]):
            if math.dist(za, zb) > 3.0 * (sa + sb) + speed_bound * abs(tb - ta):
                return False
        return True

    def observe_velocity(self, z, sigma, t):
        R = np.eye(2) * float(sigma) ** 2
        return self._insert(t, _H_VEL, z, R, self.cfg.velocity_gate)

    def reset(self, position, sigma, t, *, keep_velocity=False):
        x, P = self.state_at(t)
        nx = np.array([position[0], position[1], x[2] if keep_velocity else 0.0, x[3] if keep_velocity else 0.0])
        nP = np.diag([sigma ** 2, sigma ** 2, P[2, 2] if keep_velocity else 1.0, P[3, 3] if keep_velocity else 1.0])
        last = self._anchors[-1]
        self._anchors = [_Anchor(float(t), nx, nP, last.vcmd, last.tau, last.q)]
        self._meas.clear()
        self._rejected.clear()
        self.last_fix_at = float(t)


# ── 朝向滤波 ──

class HeadingFilter:
    def __init__(self, cfg: EstimatorConfig):
        self.cfg = cfg
        self.theta = np.array([0.0, 1.0 / cfg.pixels_per_degree])
        k_var = (0.04 / cfg.pixels_per_degree) ** 2 if cfg.estimate_ppd else 0.0
        self.Pc = np.diag([180.0 ** 2, k_var])
        self.S = 0.0
        self.S0 = 0.0
        self.character = None
        self.character_var = 180.0 ** 2
        self.turn_rate = cfg.turn_rate
        self._rate_samples: deque = deque(maxlen=12)
        self._t = None
        self.holding = False
        self.hold_since = None
        self.settle_until = math.inf
        self._reject_streak: list = []
        self._turn_probe = None
        self.events: list = []

    # 镜头
    def camera_yaw(self) -> float:
        return wrap360(self.theta[0] - self.theta[1] * (self.S - self.S0))

    def camera_var(self) -> float:
        h = np.array([1.0, -(self.S - self.S0)])
        return float(h @ self.Pc @ h)

    def init_camera(self, yaw, sigma):
        self.theta = np.array([float(yaw) + self.theta[1] * (self.S - self.S0), self.theta[1]])
        self.Pc[0, 0] = float(sigma) ** 2
        self.Pc[0, 1] = self.Pc[1, 0] = 0.0

    def on_mouse(self, pixels, t):
        self.S += float(pixels)
        if abs(self.S - self.S0) > 3000.0:
            d = self.S - self.S0
            J = np.array([[1.0, -d], [0.0, 1.0]])
            self.theta = np.array([self.theta[0] - self.theta[1] * d, self.theta[1]])
            self.Pc = J @ self.Pc @ J.T
            self.S0 = self.S
        self._refresh_settle(t)

    def _refresh_settle(self, t):
        if self.character is None:
            self.settle_until = math.inf
            return
        gap = abs(angle_diff(self.camera_yaw(), self.character))
        start = t if self.holding else math.inf
        self.settle_until = start + gap / max(self.turn_rate, 1.0) + 0.35
        if gap > 25.0 and self.holding:
            self._turn_probe = dict(started=t, gap=gap, samples=[])
        elif gap > 25.0:
            self._turn_probe = dict(started=None, gap=gap, samples=[])

    def set_holding(self, holding, t):
        if holding and not self.holding:
            self.hold_since = t
            self.holding = True
            self._refresh_settle(t)
            if self._turn_probe is not None and self._turn_probe['started'] is None:
                self._turn_probe['started'] = t
        elif not holding and self.holding:
            self.holding = False
            self.hold_since = None
            self.settle_until = math.inf
            # 转速只按同一次连续持 W 内的箭头斜率估计（原地转身的点按间隔不计入）
            if self._turn_probe is not None:
                self._turn_probe = dict(started=None, gap=self._turn_probe['gap'], samples=[])

    def steady(self, t) -> bool:
        return (self.holding and self.hold_since is not None and t - self.hold_since >= 0.4
                and t >= self.settle_until and self.character is not None
                and abs(angle_diff(self.camera_yaw(), self.character)) <= 3.0)

    def predict(self, t):
        if self._t is None:
            self._t = t
            return
        dt = t - self._t
        self._t = t
        if dt <= 0 or self.character is None:
            return
        if self.holding:
            target = self.camera_yaw()
            gap = angle_diff(target, self.character)
            step = self.turn_rate * dt
            if abs(gap) <= step:
                self.character = target
                self.character_var = min(self.character_var + 0.5 * dt, self.camera_var() + 4.0)
            else:
                self.character = wrap360(self.character + math.copysign(step, gap))
                if abs(gap) >= 135.0:
                    # 近 180° 转身存在顺/逆时针二义性，放大预测方差以信任实测箭头。
                    self.character_var += (0.85 * step) ** 2 + 25.0 * dt
                else:
                    self.character_var += (0.35 * step) ** 2 + 1.0 * dt
        else:
            self.character_var += 0.2 * dt

    def observe_character(self, heading, sigma, t, *, source):
        """箭头/航迹角观测；返回 (是否采纳, 新息)。"""
        heading = float(heading)
        r = float(sigma) ** 2
        if self.character is None:
            self.character, self.character_var = wrap360(heading), r
            self.events.append(dict(event="character_initialized", at=t, heading=heading, source=source))
            return True, 0.0
        innov = angle_diff(heading, self.character)
        s = self.character_var + r
        if innov * innov > (self.cfg.heading_gate_sigma ** 2) * s:
            if float(sigma) <= 8.0:
                self._reject_streak = [x for x in self._reject_streak if t - x[0] <= 2.0] + [(t, heading, source, float(sigma))]
                streak = self._reject_streak[-3:]
                if len(streak) == 3:
                    steady_ok = (all(x[3] <= 4.0 for x in streak)
                                 and max(abs(angle_diff(a[1], b[1])) for a in streak for b in streak) <= 10.0)
                    if steady_ok:
                        mean = wrap360(streak[-1][1] + sum(angle_diff(x[1], streak[-1][1]) for x in streak) / 3.0)
                        self.character, self.character_var = mean, r + 9.0
                        self._reject_streak = []
                        self.events.append(dict(event="character_reset", at=t, heading=mean, source=source))
                        if self.steady(t):
                            self._camera_update(mean, r + 9.0, t, force=True)
                        return True, innov
                    if self.holding and streak[-1][0] - streak[0][0] <= 0.8:
                        d1 = angle_diff(streak[1][1], streak[0][1])
                        d2 = angle_diff(streak[2][1], streak[1][1])
                        if d1 * d2 >= 0.0 and abs(d1) <= 55.0 and abs(d2) <= 55.0 and abs(d1) + abs(d2) <= 95.0:
                            latest = wrap360(streak[-1][1])
                            self.character, self.character_var = latest, r + 16.0
                            self._reject_streak = []
                            self.events.append(dict(event="character_reset", at=t, heading=latest,
                                                    source=source, reason="turning_arrow_track"))
                            return True, innov
            return False, innov
        self._reject_streak = []
        k = self.character_var / s
        self.character = wrap360(self.character + k * innov)
        self.character_var = (1.0 - k) * self.character_var
        self._probe_turn(heading, t)
        if self.steady(t):
            self._camera_update(heading, r + 4.0, t)
        return True, innov

    def _camera_update(self, heading, r, t, *, force=False):
        d = self.S - self.S0
        h = np.array([1.0, -d]) if self.cfg.estimate_ppd else np.array([1.0, 0.0])
        innov = angle_diff(heading, self.camera_yaw())
        s = float(h @ self.Pc @ h) + r
        if not force and innov * innov > (self.cfg.heading_gate_sigma ** 2) * s:
            self.events.append(dict(event="camera_update_rejected", at=t, innovation=round(innov, 2)))
            return
        if force:
            self.init_camera(heading, math.sqrt(r))
            self.events.append(dict(event="camera_reset", at=t, heading=round(heading, 2)))
            return
        K = (self.Pc @ h) / s
        self.theta = self.theta + K * innov
        if not self.cfg.estimate_ppd:
            self.theta[1] = 1.0 / self.cfg.pixels_per_degree
        lo, hi = 1.0 / (self.cfg.pixels_per_degree * 1.3), 1.0 / (self.cfg.pixels_per_degree * 0.75)
        self.theta[1] = min(hi, max(lo, self.theta[1]))
        self.Pc = (np.eye(2) - np.outer(K, h)) @ self.Pc
        if self.cfg.estimate_ppd:
            self.Pc[1, 1] += (0.002 / self.cfg.pixels_per_degree) ** 2
        else:
            self.Pc[0, 1] = self.Pc[1, 0] = self.Pc[1, 1] = 0.0

    def _probe_turn(self, heading, t):
        probe = self._turn_probe
        if probe is None or probe['started'] is None or not self.holding:
            return
        gap = abs(angle_diff(self.camera_yaw(), heading))
        probe['samples'].append((t, heading, gap))
        samples = probe['samples']
        turning = [s for s in samples if s[2] > 8.0]
        if len(turning) >= 2:
            (t0, h0, _), (t1, h1, _) = turning[0], turning[-1]
            if t1 - t0 >= 0.30 and abs(angle_diff(h1, h0)) >= 12.0:
                rate = abs(angle_diff(h1, h0)) / (t1 - t0)
                lo, hi = self.cfg.turn_rate_bounds
                if lo <= rate <= hi:
                    self._rate_samples.append(rate)
                    self.turn_rate = float(np.median(self._rate_samples))
                    self.events.append(dict(event="turn_rate_sample", at=t, rate=round(rate, 1),
                                            estimate=round(self.turn_rate, 1)))
                self._turn_probe = None
        if gap <= 3.0 and len(samples) > 1:
            self._turn_probe = None


# ── VO 桥接诊断（不参与控制放行） ──

class _BridgeDiagnostics:
    """保留绝对锚点预算；包络按最大可能运动累加，不使用融合后收缩的 KF 位置 sigma。

    这是未校准的最坏运动包络，不是经真值验证的误差置信界。来源连续也不等于质量合格。
    """
    MAX_VO_GAP = 1.2

    def __init__(self, cfg, t, sigma):
        self.cfg = cfg
        self.fix_at = self.t = float(t)
        self.sigma = float(sigma)
        self.distance = self.motion_envelope = 0.0
        self._segments = deque(maxlen=512)
        self.vo_end = None
        self.vo_start = None
        self.vo_break = 'not_observed'
        self.last_odometry = None

    def advance(self, t, speed0, speed1, velocity_sigma):
        if t <= self.t:
            return
        start = max(self.t, self.fix_at)
        dt = max(0.0, t - start)
        distance = max(speed0, speed1) * dt
        # 即使 VO/KF 自信地报零速，也保留完整速度先验上界；不把键盘积分当位置证据。
        upper = max(1.6 * self.cfg.speed, speed0, speed1) + 3.0 * velocity_sigma
        envelope = upper * dt
        if dt > 0:
            self._segments.append((start, float(t), distance, envelope))
        self.distance += distance
        self.motion_envelope += envelope
        self.t = float(t)

    def absolute_fix(self, t, sigma):
        if t <= self.fix_at:
            return
        self.fix_at, self.sigma = float(t), float(sigma)
        self.distance = self.motion_envelope = 0.0
        if t < self.t and (not self._segments or t < self._segments[0][0]):
            self.distance = self.motion_envelope = math.inf
        else:
            for a, b, distance, envelope in self._segments:
                fraction = max(0.0, b - max(a, t)) / (b - a)
                self.distance += distance * fraction
                self.motion_envelope += envelope * fraction

    def break_continuity(self, reason):
        self.vo_start = self.vo_end = None
        self.vo_break = reason

    def odometry(self, reading, fused, nis, reason, now):
        start, end = getattr(reading, 'source_start', None), getattr(reading, 'source_end', None)
        valid = (all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                     for v in (start, end)) and start < end <= now
                 and math.isclose(end - start, reading.dt, rel_tol=1e-6, abs_tol=1e-6)
                 and math.isclose((end + start) * .5, reading.captured_at, abs_tol=1e-6)
                 and end - start <= self.MAX_VO_GAP
                 and getattr(reading, 'key_id', None) is not None
                 and getattr(reading, 'frame_id', None) is not None)
        serialize = getattr(reading, 'to_dict', None)
        raw = serialize() if callable(serialize) else dict(captured_at=reading.captured_at,
            accepted=reading.accepted, reason=getattr(reading, 'reason', ''))
        self.last_odometry = dict(raw, fused=bool(fused),
            fusion_nis=nis if math.isfinite(nis) else None, fusion_reason=reason,
            provenance_valid=bool(valid))
        if not fused or not valid:
            self.break_continuity(reason or 'missing_or_invalid_provenance')
            return
        if self.vo_end is not None and end <= self.vo_end:
            self.break_continuity('non_increasing_source')
            return
        if (self.vo_end is None or end - self.vo_end > self.MAX_VO_GAP
                or start - self.vo_end > self.MAX_VO_GAP):
            self.vo_start = start
        self.vo_end, self.vo_break = end, ''

    def snapshot(self, now):
        gap = None if self.vo_end is None else max(0.0, now - self.vo_end)
        age = max(0.0, now - self.fix_at)
        # state(now) 可以外推；只读快照不能反过来续期/推进预算。
        extra = max(0.0, now - self.t) * 1.6 * self.cfg.speed
        envelope = self.motion_envelope + extra
        drift = self.sigma + envelope
        return dict(mode='diagnostics_only', control_enabled=False, quality_verified=False,
            last_trusted_absolute_at=self.fix_at, absolute_age_s=age,
            distance_since_absolute_m=self.distance / self.cfg.units, distance_is_model_estimate=True,
            motion_envelope_m=envelope / self.cfg.units, conservative_drift_m=drift / self.cfg.units,
            drift_model='uncalibrated_full_motion_envelope_not_kf_sigma',
            vo_source_start=self.vo_start, vo_source_end=self.vo_end, vo_gap_s=gap,
            vo_continuous=gap is not None and self.vo_end <= now and gap <= self.MAX_VO_GAP,
            vo_last_reason=self.vo_break, max_vo_gap_s=self.MAX_VO_GAP,
            within_original_age_limit=age <= 10.0, within_original_drift_limit=drift <= 25.0 * self.cfg.units,
            independent_camera_evidence=False)


# ── 组合 ──

class NavEstimator:
    def __init__(self, cfg: EstimatorConfig, position, sigma, t, *, camera_yaw=None, camera_sigma=None):
        self.cfg = cfg
        self.pos = PositionFilter(cfg, position, sigma, t)
        self.heading = HeadingFilter(cfg)
        if camera_yaw is not None:
            self.heading.init_camera(camera_yaw, camera_sigma or cfg.initial_camera_sigma)
            self.heading.character = wrap360(camera_yaw)
            self.heading.character_var = (camera_sigma or cfg.initial_camera_sigma) ** 2
        self.speed_gain = 1.0
        self._brake_until = -math.inf
        self.t = float(t)
        self.heading.predict(t)
        self.recent_fixes: deque = deque(maxlen=24)
        self._arrow_heading = self._arrow_at = self._arrow_sigma = None
        self._fix_watermark = None
        self._bridge = _BridgeDiagnostics(cfg, t, sigma)
        self._last_fix_fusion = None
        self._camera_course = CameraCourseObserver(cfg.units, cfg.speed)
        self.events: list = []

    # 输入
    def on_mouse(self, pixels, t):
        self._camera_course.on_mouse(pixels, 1./self.heading.theta[1], t)
        self.heading.on_mouse(pixels, t)

    def on_hold(self, holding, t):
        self.advance(t)
        if bool(holding) != self.heading.holding:
            self._camera_course.reset(t, holding=bool(holding))
        self.heading.set_holding(bool(holding), t)
        self.advance(t)

    def on_brake(self, t, seconds=None):
        self.advance(t)
        self._camera_course.reset(t)
        self._brake_until = t + (seconds or self.cfg.brake_window)
        self.heading.set_holding(False, t)
        self.advance(t)

    # 时间推进
    def _segment(self, t):
        h = self.heading
        if t < self._brake_until:
            return (0.0, 0.0), self.cfg.brake_tau, 25.0
        if h.holding and h.character is not None:
            ux, uy = math.cos(math.radians(h.character)), math.sin(math.radians(h.character))
            target = self.speed_gain * self.cfg.speed
            x = self.pos.latest.x
            current = math.hypot(x[2], x[3])
            tau = self.cfg.follow_tau if current >= 0.7 * target else self.cfg.accel_tau
            sigma_h = math.radians(min(30.0, math.sqrt(max(h.character_var, 0.0))))
            q = 16.0 + (target * sigma_h) ** 2 / self.cfg.follow_tau
            return (target * ux, target * uy), tau, q
        return (0.0, 0.0), self.cfg.coast_tau, 9.0

    def advance(self, t):
        t = float(t)
        if t < self.t:
            return
        self.heading.predict(t)
        vcmd, tau, q = self._segment(t)
        speed0 = math.hypot(*self.pos.latest.x[2:4])
        sigma0 = max(float(self.pos.latest.P[2, 2]), float(self.pos.latest.P[3, 3]), 0.0)
        self.pos.advance(t, vcmd, tau, q)
        speed1 = math.hypot(*self.pos.latest.x[2:4])
        velocity_sigma = math.sqrt(max(sigma0, float(self.pos.latest.P[2, 2]),
                                       float(self.pos.latest.P[3, 3]), 0.0))
        self._bridge.advance(t, speed0, speed1, velocity_sigma)
        self.t = t

    # 观测
    def _diagnose_odometry(self, reading, fused, nis, reason):
        # 可选 provenance/序列化不能给原融合路径新增异常；不以异常制造可用质量票。
        try:
            dt = getattr(reading, 'dt', 0.0)
            source_now = max(self.t, reading.captured_at + .5 * dt)
            self._bridge.odometry(reading, fused, nis, reason, source_now)
        except Exception as exc:  # 诊断附带信息，不改变原 accepted/fused 返回值。
            self._bridge.break_continuity('diagnostic_error')
            self._bridge.last_odometry = dict(fused=bool(fused), provenance_valid=False,
                fusion_reason=reason, diagnostic_error=type(exc).__name__)

    def observe_arrow(self, reading, t):
        if reading is None or not reading.accepted:
            return False
        values = (reading.heading, reading.sigma_deg, t)
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values)
                or reading.sigma_deg <= 0 or self._arrow_at is not None and t <= self._arrow_at):
            return False
        # 原始箭头与模型角分开保留；预测追上镜头不能代替真实角色完成转身。
        self._arrow_heading, self._arrow_at, self._arrow_sigma = wrap360(reading.heading), float(t), float(reading.sigma_deg)
        self._camera_course.arrow(t, self._arrow_heading, self._arrow_sigma)
        self.advance(max(self.t, t))
        ok, innov = self.heading.observe_character(reading.heading, reading.sigma_deg, t, source="arrow")
        return ok

    def observe_odometry(self, reading):
        if reading is None:
            return False
        if not reading.accepted:
            self._diagnose_odometry(reading, False, math.inf, getattr(reading, 'reason', '') or 'quality_rejected')
            return False
        # 低纹理草地光流容易“打滑偏慢”：持 W 稳态巡航时若光流报出异常低速（< 60% 预期速）或方向偏离当前朝向 > 45°，
        # 拒掉该打滑帧，避免把位置估计往后拖偏几十米；正常帧也采用更真实的速度噪声底限，防止误差估计过度乐观。
        if (self.heading.holding and self.heading.hold_since is not None
                and reading.captured_at - self.heading.hold_since >= 1.2):
            expected = self.speed_gain * self.cfg.speed
            vo_speed = float(getattr(reading, 'speed', 0.0) or 0.0)
            if vo_speed < 0.60 * expected:
                self._diagnose_odometry(reading, False, math.inf, 'vo_grass_slip_slow')
                return False
            if self.heading.character is not None and vo_speed > 0.1:
                if abs(angle_diff(bearing(*reading.velocity), self.heading.character)) > 45.0:
                    self._diagnose_odometry(reading, False, math.inf, 'vo_heading_mismatch')
                    return False
        ok, nis, reason = self.pos.observe_velocity(reading.velocity, max(reading.sigma, 1.0 * self.cfg.units),
                                                    reading.captured_at)
        if ok and self.heading.holding and self.heading.steady(reading.captured_at):
            speed = reading.speed
            if speed >= 0.5 * self.cfg.speed:
                sigma = math.degrees(max(reading.sigma, 0.3 * self.cfg.units) / speed) + 1.5
                self.heading.observe_character(bearing(*reading.velocity), sigma, reading.captured_at,
                                               source="vo_course")
                if self.heading.hold_since is not None and reading.captured_at - self.heading.hold_since >= 1.5:
                    ratio = speed / self.cfg.speed
                    if 0.5 <= ratio <= 1.6:
                        self.speed_gain = min(1.4, max(0.6, self.speed_gain + 0.08 * (ratio - self.speed_gain)))
        self._diagnose_odometry(reading, ok, nis, reason)
        return ok

    def observe_fix(self, fix, *, source="sift", gate=True, allow_reset=True):
        if fix is None or not fix.accepted or fix.position is None:
            return False
        stamp = fix.captured_at
        if (isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp)
                or self._fix_watermark is not None and stamp <= self._fix_watermark):
            return False
        self._fix_watermark = stamp
        sigma = max(float(fix.sigma), 1.0 * self.cfg.units)
        previous_fix_at = self.pos.last_fix_at
        if source == 'sift_scale_guarded':
            allow_reset = False
        ok, nis, reason = self.pos.observe_position(fix.position, sigma, stamp, gate=gate, allow_reset=allow_reset)
        self._last_fix_fusion = dict(captured_at=stamp, fused=ok, reason=reason,
                                    nis=nis if math.isfinite(nis) else None, allow_reset=allow_reset)
        if ok:
            if source == 'sift_scale_guarded':
                # 几何备用可修正当前位置，但不独立续绝对锚预算/到点/镜头取证。
                # 原last_fix_at不可被连续备用候选延长，仍受原10秒安全期限。
                self.pos.last_fix_at = previous_fix_at
                return True
            # 延迟绝对观测只回到其采集时刻；绝不能以消费时刻买回预算。
            self._bridge.absolute_fix(stamp, sigma)
            if reason == "reset":
                self.recent_fixes.clear()
                self._camera_course.reset(self.t, holding=self.heading.holding)
            elif source == "sift" and gate:
                self._camera_course.fix(stamp, fix.position, sigma)
            row = dict(position=tuple(fix.position), captured_at=stamp,
                       sigma=sigma, source=source, inliers=getattr(fix, "inliers", None))
            if reason == 'reset':
                row['reset'] = True
            self.recent_fixes.append(row)
        else:
            self.events.append(dict(event="fix_rejected", at=fix.captured_at, nis=round(nis, 2) if math.isfinite(nis) else None,
                                    reason=reason, x=fix.position[0], y=fix.position[1]))
        return ok

    def observe_anchor(self, position, sigma, t, *, heading=None, source="bigmap"):
        """静止绝对锚点（大地图两帧复核，或仅小地图模式的全局重定位）：直接重置位置（速度归零）。"""
        self.advance(max(self.t, t))
        self._camera_course.reset(self.t, holding=self.heading.holding)
        self.pos.reset(position, max(float(sigma), 0.5 * self.cfg.units), t)
        self._bridge.absolute_fix(t, max(float(sigma), 0.5 * self.cfg.units))
        self._bridge.break_continuity('absolute_anchor')
        self.recent_fixes.clear()
        self._fix_watermark = max(t, self._fix_watermark if self._fix_watermark is not None else t)
        self._arrow_heading = self._arrow_at = self._arrow_sigma = None
        self.recent_fixes.append(dict(position=tuple(position), captured_at=t, sigma=float(sigma),
                                      source=source, inliers=None))
        if heading is not None:
            self.heading.observe_character(heading, 6.0, t, source="bigmap_arrow")
        self.events.append(dict(event="anchor", at=t, x=position[0], y=position[1], sigma=float(sigma)))

    def hold_in_place(self, since, until, *, residual_tau=1.0):
        """原地纯升降动作（``since``→``until``）期间不往滑行模型里外推水平位移。

        动作前已停稳并点过反向键，水平只剩小残速：位置保持 ``since`` 时刻的估计，误差按
        残速×``residual_tau`` 放宽，速度归零。不是观测：``last_fix_at`` 保持原值，
        不进 ``recent_fixes``（不能当到点证据）。
        """
        since, until = float(since), float(until)
        self._camera_course.reset(until)
        self.advance(max(self.t, since))
        x, P = self.pos.state_at(since)
        sigma = math.sqrt(max(float(np.linalg.eigvalsh(P[:2, :2]).max()), 0.0))
        drift = math.hypot(float(x[2]), float(x[3])) * float(residual_tau)
        last_fix_at = self.pos.last_fix_at
        self.advance(max(self.t, until))
        self.pos.reset((float(x[0]), float(x[1])), math.hypot(sigma, drift, 0.3 * self.cfg.units),
                       max(self.t, until))
        self.pos.last_fix_at = last_fix_at
        self.events.append(dict(event="hold_in_place", at=until, seconds=until - since,
                                x=float(x[0]), y=float(x[1]), drift=drift))

    def sync_camera_course(self, now):
        """由控制tick调用；观测采集时刻不能自行推进当前时钟并证明新鲜。"""
        if not self.cfg.camera_course_sync or not self.heading.holding or now < self.t:
            return False
        evidence = self._camera_course.candidate(now, self.heading.camera_yaw())
        if evidence is None:
            return False
        self.advance(now)
        before = self.heading.camera_yaw()
        # 只修offset，保留灵敏度k；不以历史拟合位置或模型角色角作为证据。
        self.heading.S0 = self.heading.S
        self.heading.theta[0] = evidence['heading']
        k_var = float(self.heading.Pc[1, 1])
        self.heading.Pc = np.diag([evidence['sigma_deg']**2, k_var])
        self.heading.character = evidence['heading']
        self.heading.character_var = evidence['sigma_deg']**2
        self.heading._reject_streak.clear()
        self.heading._turn_probe = None
        self.heading._refresh_settle(now)
        self._camera_course.applied(now, evidence)
        self.advance(now)
        self.events.append(dict(event='camera_course_sync', at=now, camera_before=before,
                                camera_after=self.heading.camera_yaw(), pixels_per_degree=1./self.heading.theta[1],
                                evidence=evidence))
        return True

    # 读取
    def break_odometry_continuity(self, reason='navigation_resume'):
        """暂停/关键帧重建只断 VO 来源链，不刷新绝对定位预算。"""
        self._bridge.break_continuity(reason)

    def bridge_quality(self, now=None) -> dict:
        """单个有界诊断快照；不是 water 分类，也不能被当作导航放行票。"""
        out = self._bridge.snapshot(self.t if now is None else float(now))
        out['last_odometry'] = self._bridge.last_odometry
        out['last_fix_fusion'] = self._last_fix_fusion
        return out

    def state(self, now=None) -> NavState:
        now = self.t if now is None else float(now)
        x, P = self.pos.state_at(now)
        h = self.heading
        sig = math.sqrt(max(float(np.linalg.eigvalsh(P[:2, :2]).max()), 0.0))
        return NavState(now, (float(x[0]), float(x[1])), (float(x[2]), float(x[3])), sig,
                        float(math.hypot(x[2], x[3])), h.camera_yaw(), math.sqrt(max(h.camera_var(), 0.0)),
                        h.character, math.sqrt(max(h.character_var, 0.0)), h.turn_rate, self.speed_gain,
                        1.0 / h.theta[1], h.holding, self.pos.last_fix_at, h.steady(now),
                        (now - h.hold_since) if (h.holding and h.hold_since is not None) else 0.0,
                        len(h._rate_samples), self._arrow_heading, self._arrow_at, self._arrow_sigma)

    def drain_events(self) -> list:
        out = self.events + self.pos.events + self.heading.events
        self.events, self.pos.events, self.heading.events = [], [], []
        return out


__all__ = ["EstimatorConfig", "HeadingFilter", "NavEstimator", "NavState", "PositionFilter"]
