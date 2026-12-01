"""方案 B 离线闭环仿真：假物理 + 假传感器，驱动与实机同一套 Estimator/Brain。

物理（全部为可调假设，不是实机标定）：
* 持 W：速度线性加速到 v；速度方向 = 角色朝向；
* 角色朝向以 ω°/s 追随镜头（另有固定跟随滞后）；
* 松 W：先匀速滑一段再线性减速（总时长 coast_s）；点 S：brake_s 内线性归零；
* 镜头 = 鼠标像素 / 真实像素每度（可与配置值不同，检验在线灵敏度估计）。

传感器：箭头（噪声/偏置/丢帧/翻转）、VO（区间平均速度 + 噪声）、SIFT 定位（延迟/噪声/丢帧/离群）、
大地图锚定（耗时 + 噪声）。验收门沿用 ``tests/fixtures/camera_navigation/route_206.json``。
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field

from .brain import Brain, BrainConfig, Waypoint
from .estimator import EstimatorConfig, NavEstimator
from .geometry import angle_diff, wrap360
from .guidance import GuidanceConfig, cross_track


@dataclass
class SimProfile:
    name: str = "nominal"
    turn_rate: float = 90.0          # 真实角色转速 °/s
    follow_lag: float = 0.15
    action_start_delay_s: float = 0.0  # 声明压力：每次实际 W 起步的角色动作延迟，不延迟平移加速
    release_rebound_deg: float = 0.0  # 声明压力：松键后瞬时退回本次已转角的一部分；非实机模型
    speed_mps: float = 9.07
    accel_s: float = 0.9
    coast_s: float = 4.8
    brake_s: float = 0.12
    true_ppd: float = 15.0
    camera_offset_deg: float = 0.0   # 初始镜头相对角色朝向的真实偏差
    arrow_rate: float = 12.0
    arrow_sigma: float = 2.0
    arrow_bias: float = 0.0
    arrow_dropout: float = 0.25
    arrow_flip: float = 0.003
    vo_sigma_mps: float = 0.3
    vo_dropout: float = 0.1
    fix_rate: float = 4.0
    fix_latency: float = 0.12
    fix_sigma_m: float = 1.8         # 定位误差总标准差：相关部分（同一片地形答案相近）+ 白噪声
    fix_corr_s: float = 3.0
    fix_white_m: float = 0.4
    fix_dropout: float = 0.2
    fix_outlier: float = 0.03
    anchor_seconds: float = 6.0
    action_seconds: float = 7.0
    control_hz: float = 12.0
    mouse_latency: float = 0.03
    key_latency: float = 0.05
    max_seconds: float = 600.0
    seed: int = 1


@dataclass
class _Truth:
    x: float
    y: float
    speed: float = 0.0
    heading: float = 0.0
    camera: float = 0.0
    holding: bool = False
    hold_since: float = 0.0
    brake_until: float = -1.0
    release_at: float | None = None
    release_speed: float = 0.0
    turn_since_hold: float = 0.0


def _release_character(truth, profile):
    """只在 W 从按下变松开时施加一次回摆，不凭重复 brake/up 再扣角度。"""
    if not truth.holding:
        return
    amount = min(max(0.0, profile.release_rebound_deg), abs(truth.turn_since_hold))
    if amount:
        truth.heading = wrap360(truth.heading - math.copysign(amount, truth.turn_since_hold))
    truth.turn_since_hold = 0.0


def _turn_character(truth, profile, now, dt, target):
    if now - truth.hold_since < profile.action_start_delay_s:
        return
    gap = angle_diff(target, truth.heading)
    step = max(-profile.turn_rate * dt, min(profile.turn_rate * dt, gap))
    truth.heading = wrap360(truth.heading + step)
    truth.turn_since_hold += step


class _Arrow:
    def __init__(self, heading, sigma):
        self.heading = heading
        self.sigma_deg = sigma
        self.accepted = True


class _Odo:
    def __init__(self, t, v, sigma):
        self.captured_at, self.velocity, self.sigma = t, v, sigma
        self.accepted = True

    @property
    def speed(self):
        return math.hypot(*self.velocity)


class _Fix:
    def __init__(self, position, sigma, t):
        self.position, self.sigma, self.captured_at = position, sigma, t
        self.accepted = True
        self.inliers = 12


def build_waypoints(route, units, *, must_reach_radius=None):
    out = []
    for i, e in enumerate(route):
        radius = float(e.get("radius_m", 12.0)) * units
        if e.get("must_reach") and must_reach_radius is not None:
            radius = must_reach_radius
        out.append(Waypoint(float(e["x"]), float(e["y"]), radius, bool(e.get("must_reach")),
                            bool(e.get("altitude_seconds")), str(e.get("point_id", i)), i == len(route) - 1))
    return out


@dataclass
class SimResult:
    profile: str
    status: str
    elapsed: float
    passed: list
    trajectory: list
    metrics: dict = field(default_factory=dict)
    events: list = field(default_factory=list)


def run_sim(route_entries, profile: SimProfile, *, units=3.2768, brain_cfg=None, guidance_cfg=None,
            estimator_cfg=None, start_cursor=1) -> SimResult:
    rnd = random.Random(profile.seed)
    U = units
    v_max = profile.speed_mps * U
    route = build_waypoints(route_entries, U)
    start = route[0].xy
    first_leg = math.degrees(math.atan2(route[1].y - start[1], route[1].x - start[0]))
    truth = _Truth(start[0], start[1], heading=wrap360(first_leg + 75.0))
    truth.camera = wrap360(truth.heading + profile.camera_offset_deg)
    ecfg = estimator_cfg or EstimatorConfig(units=U, speed=v_max, turn_rate=60.0)
    gcfg = guidance_cfg or GuidanceConfig(units=U)
    bcfg = brain_cfg or BrainConfig(units=U, cruise_speed=v_max)
    t = 0.0
    est = NavEstimator(ecfg, start, 2.0 * U, t, camera_yaw=truth.heading, camera_sigma=8.0)
    brain = Brain(route, bcfg, gcfg, start_cursor=start_cursor, departure=start, now=t)
    pending_mouse: deque = deque()
    pending_keys: deque = deque()
    pending_fixes: deque = deque()
    pending_motion: deque = deque()
    motion_epoch = 0
    motion_observer = getattr(brain, 'observe_motion', None)
    heading_hist: deque = deque()
    pos_hist: deque = deque(maxlen=400)
    traj, events = [], []
    dt_ctrl = 1.0 / profile.control_hz
    next_arrow = next_fix = 0.0
    last_vo_at = None
    status = "timeout"
    corr = [0.0, 0.0]
    corr_sigma = math.sqrt(max(profile.fix_sigma_m ** 2 - profile.fix_white_m ** 2, 0.0)) * U

    def physics(t0, t1):
        nonlocal motion_epoch
        n = max(1, int(math.ceil((t1 - t0) / 0.01)))
        h = (t1 - t0) / n
        for k in range(n):
            now = t0 + (k + 1) * h
            while pending_mouse and pending_mouse[0][0] <= now:
                _, px = pending_mouse.popleft()
                truth.camera = wrap360(truth.camera - px / profile.true_ppd)
            while pending_keys and pending_keys[0][0] <= now:
                _, kind = pending_keys.popleft()
                if kind == "down" and not truth.holding and now >= truth.brake_until:
                    truth.holding, truth.hold_since, truth.release_at = True, now, None
                    truth.turn_since_hold = 0.0
                    motion_epoch += 1
                    if callable(motion_observer):
                        pending_motion.append(dict(epoch=motion_epoch, pressed_at=now))
                elif kind == "up" and truth.holding:
                    if callable(motion_observer):
                        pending_motion.append(dict(epoch=motion_epoch, pressed_at=truth.hold_since,
                                                   ended_at=now, released_at=now, release_confirmed=True))
                    _release_character(truth, profile)
                    truth.holding, truth.release_at, truth.release_speed = False, now, truth.speed
                elif kind == "brake":
                    if truth.holding and callable(motion_observer):
                        pending_motion.append(dict(epoch=motion_epoch, pressed_at=truth.hold_since,
                                                   ended_at=now, released_at=now, release_confirmed=True))
                    _release_character(truth, profile)
                    truth.holding = False
                    truth.brake_until = now + profile.brake_s
                    truth.release_at, truth.release_speed = now, truth.speed
            heading_hist.append((now, truth.camera))
            while len(heading_hist) > 1 and heading_hist[1][0] <= now - profile.follow_lag:
                heading_hist.popleft()
            lagged = heading_hist[0][1]
            if truth.holding:
                _turn_character(truth, profile, now, h, lagged)
                truth.speed = min(v_max, truth.speed + v_max / profile.accel_s * h)
            elif now < truth.brake_until:
                truth.speed = max(0.0, truth.speed - truth.release_speed / profile.brake_s * h)
            elif truth.release_at is not None:
                tau = now - truth.release_at
                glide = 0.6 * profile.coast_s
                if tau > glide:
                    truth.speed = max(0.0, truth.speed - truth.release_speed / (0.4 * profile.coast_s) * h)
            r = math.radians(truth.heading)
            truth.x += truth.speed * math.cos(r) * h
            truth.y += truth.speed * math.sin(r) * h
            pos_hist.append((now, truth.x, truth.y))

    def true_pos_at(ts):
        best = None
        for item in reversed(pos_hist):
            if item[0] <= ts:
                best = item
                break
        return (best[1], best[2]) if best else (truth.x, truth.y)

    while t < profile.max_seconds:
        t1 = t + dt_ctrl
        physics(t, t1)
        t = t1
        est.advance(t)
        # 传感器
        if t >= next_arrow:
            next_arrow = t + 1.0 / profile.arrow_rate
            if rnd.random() > profile.arrow_dropout:
                h = truth.heading + profile.arrow_bias + rnd.gauss(0, profile.arrow_sigma)
                if rnd.random() < profile.arrow_flip:
                    h += 180.0
                est.observe_arrow(_Arrow(wrap360(h), max(1.5, profile.arrow_sigma)), t)
        if last_vo_at is None or t - last_vo_at >= 0.25:
            if last_vo_at is not None and rnd.random() > profile.vo_dropout:
                p0, p1 = true_pos_at(t - 0.55), (truth.x, truth.y)
                v = ((p1[0] - p0[0]) / 0.55 + rnd.gauss(0, profile.vo_sigma_mps * U),
                     (p1[1] - p0[1]) / 0.55 + rnd.gauss(0, profile.vo_sigma_mps * U))
                est.observe_odometry(_Odo(t - 0.275, v, profile.vo_sigma_mps * U))
            last_vo_at = t
        if t >= next_fix:
            next_fix = t + 1.0 / profile.fix_rate
            # 相关误差（OU 过程）：静止时连续定位几乎相同，移动时缓慢变化
            a = math.exp(-(1.0 / profile.fix_rate) / profile.fix_corr_s)
            for k in (0, 1):
                corr[k] = a * corr[k] + math.sqrt(1 - a * a) * rnd.gauss(0, corr_sigma)
            if rnd.random() > profile.fix_dropout:
                p = (truth.x + corr[0] + rnd.gauss(0, profile.fix_white_m * U),
                     truth.y + corr[1] + rnd.gauss(0, profile.fix_white_m * U))
                if rnd.random() < profile.fix_outlier:
                    ang = rnd.uniform(0, 2 * math.pi)
                    p = (p[0] + 60 * U * math.cos(ang), p[1] + 60 * U * math.sin(ang))
                pending_fixes.append((t + profile.fix_latency, _Fix(p, profile.fix_sigma_m * U, t)))
        while pending_fixes and pending_fixes[0][0] <= t:
            est.observe_fix(pending_fixes.popleft()[1])
        if brain.phase == 'cruise' and truth.holding:
            est.sync_camera_course(t)
        st = est.state(t)
        while pending_motion:
            motion_observer(**pending_motion.popleft())
        cmd = brain.tick(t, st, list(est.recent_fixes))
        # 指令
        if cmd.yaw_pixels:
            est.on_mouse(cmd.yaw_pixels, t)
            pending_mouse.append((t + profile.mouse_latency, cmd.yaw_pixels))
        if cmd.brake:
            # 实机 cardinal_pulse('S') 是同步的：点完 S 才返回，期间不会有新 tick
            est.on_brake(t, profile.brake_s)
            pending_keys.append((t + profile.key_latency, "brake"))
            blocked = profile.key_latency + profile.brake_s + 0.02
            physics(t, t + blocked)
            t += blocked
            est.advance(t)
            brake_observer = getattr(brain, 'on_brake_completed', None)
            if callable(brake_observer):
                brake_observer(t)
        elif cmd.hold and not st.holding:
            est.on_hold(True, t)
            pending_keys.append((t + profile.key_latency, "down"))
        elif not cmd.hold and st.holding:
            est.on_hold(False, t)
            pending_keys.append((t + profile.key_latency, "up"))
        traj.append((t, truth.x, truth.y, brain.cursor, brain.phase, st.position[0], st.position[1]))
        if cmd.request == "done":
            status = "complete"
            break
        if cmd.request == "fail":
            status = "failed: " + cmd.reason
            break
        if cmd.request in ("anchor", "action", "skip"):
            # 阻塞动作：先让角色停稳（与实机 runner 相同：动作前确认按键已松开）
            physics(t, t + (profile.anchor_seconds if cmd.request == "anchor" else
                            profile.action_seconds if cmd.request == "action" else 0.5))
            t += profile.anchor_seconds if cmd.request == "anchor" else profile.action_seconds if cmd.request == "action" else 0.5
            est.advance(t)
            if cmd.request == "anchor":
                p = (truth.x + rnd.gauss(0, 1.0 * U), truth.y + rnd.gauss(0, 1.0 * U))
                est.observe_anchor(p, 2.0 * U, t, heading=truth.heading)
                brain.on_anchor(t, p, 2.0 * U)
            elif cmd.request == "action":
                brain.on_action_done(t)
            else:
                brain.on_skip_done(t, est.state(t).position)
    events = est.drain_events() + brain.events
    result = SimResult(profile.name, status, t, list(brain.passed), traj, events=events)
    result.metrics = evaluate(route, start, result, units=U)
    return result


def evaluate(route, departure, result: SimResult, *, units) -> dict:
    """按冻结航线折线计算偏航：直段 / 转角邻域分开统计（单位：米）。"""
    pts = [departure] + [w.xy for w in route[1:]]
    straight, corner = [], []
    length = 0.0
    prev = None
    for t, x, y, cursor, phase, ex, ey in result.trajectory:
        if prev is not None:
            length += math.dist(prev, (x, y))
        prev = (x, y)
        i = max(1, min(cursor, len(pts) - 1))
        segs = [(pts[i - 1], pts[i])]
        if i + 1 < len(pts):
            segs.append((pts[i], pts[i + 1]))
        if i - 2 >= 0:
            segs.append((pts[i - 2], pts[i - 1]))
        d = min(cross_track((x, y), a, b) for a, b in segs) / units
        near_vertex = min(math.dist((x, y), v) for v in pts[max(0, i - 1):i + 2]) / units
        (corner if near_vertex <= 25.0 else straight).append(d)
    planned = sum(math.dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1)) / units

    def pct(v, q):
        if not v:
            return 0.0
        s = sorted(v)
        return s[min(len(s) - 1, int(q * len(s)))]

    kinds = [p["kind"] for p in result.passed]
    order = [p["cursor"] for p in result.passed]
    return dict(status=result.status, elapsed_s=round(result.elapsed, 1),
                straight_p95_m=round(pct(straight, 0.95), 2), straight_max_m=round(max(straight, default=0), 2),
                corner_max_m=round(max(corner, default=0), 2), passed=len(result.passed),
                skipped=kinds.count("skipped"), anchors=sum(1 for e in result.events if e.get("event") == "anchor"),
                ordered=order == sorted(order), length_ratio=round(length / units / max(planned, 1e-6), 3),
                stops=sum(1 for e in result.events if e.get("event") == "stop"),
                arcs=sum(1 for e in result.events if e.get("event") == "arc_switch"))


def acceptance(metrics: dict, gates: dict, waypoints: int) -> list[str]:
    """返回未通过的验收项（空 = 通过）。"""
    bad = []
    if metrics["status"] != "complete":
        bad.append(f"status={metrics['status']}")
    if metrics["straight_p95_m"] > gates.get("straight_p95_m", 5.0):
        bad.append(f"straight_p95={metrics['straight_p95_m']}")
    if metrics["straight_max_m"] > gates.get("straight_max_m", 10.0):
        bad.append(f"straight_max={metrics['straight_max_m']}")
    if metrics["corner_max_m"] > gates.get("corner_corridor_max_m", 12.0):
        bad.append(f"corner_max={metrics['corner_max_m']}")
    if metrics["elapsed_s"] > gates.get("max_duration_seconds", 360.0):
        bad.append(f"elapsed={metrics['elapsed_s']}")
    if metrics["length_ratio"] > gates.get("max_length_ratio", 1.6):
        bad.append(f"length_ratio={metrics['length_ratio']}")
    if metrics["skipped"] or not metrics["ordered"] or metrics["passed"] < waypoints - 1:
        bad.append(f"passed={metrics['passed']} skipped={metrics['skipped']} ordered={metrics['ordered']}")
    return bad


PROFILES = {
    "fast": SimProfile("fast", turn_rate=100.0, follow_lag=0.12),
    "nominal": SimProfile("nominal", turn_rate=60.0, follow_lag=0.15),
    "slow": SimProfile("slow", turn_rate=25.0, follow_lag=0.35, fix_dropout=0.3),
    "ppd_error": SimProfile("ppd_error", turn_rate=90.0, true_ppd=13.0, camera_offset_deg=8.0),
    "noisy": SimProfile("noisy", turn_rate=90.0, arrow_sigma=4.0, arrow_bias=3.0, fix_sigma_m=3.0,
                        fix_outlier=0.08, fix_dropout=0.35, vo_sigma_mps=0.5),
}


__all__ = ["PROFILES", "SimProfile", "SimResult", "acceptance", "build_waypoints", "evaluate", "run_sim"]
