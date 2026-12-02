"""制导（方案 B）：航段纯追踪、转角规划（弧线切入 / 刹停转向）、镜头像素指令。

* 直段：在当前航段上取前视点（距离随速度变化），镜头直接对准前视点方位——
  横向偏差自然产生回航角，不需要单独的"偏航判定 → 大角度转 → 停等确认"循环。
* 转角：按 R = v/ω 算最小转弯半径。内切距离 ``R(1/cos(Δ/2) - 1)`` 足够小、且在到达圈内
  停留时间够两次定位时走弧线：在切点前 ``R·tan(Δ/2) + v·延迟`` 处把镜头转到下一段；
  否则（急弯、折返、必达点、带升降动作的点、终点）提前松 W/点 S 刹停后再转。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import angle_diff, bearing


@dataclass
class GuidanceConfig:
    units: float = 3.2768
    lookahead_k: float = 1.15        # 秒：缩短前视距离，提升连续小弯贴线精度
    lookahead_min_m: float = 6.0
    ground_lookahead_min_m: float = 2.0  # 地面徒步/采集精密模式下限（米）
    lookahead_max_m: float = 18.0
    stanley_gain: float = 0.85       # Stanley 横向误差纠偏增益（兼顾地面/坐骑贴线不画龙）
    stanley_softening_mps: float = 1.5
    stanley_max_deg: float = 18.0
    polyline_smooth_turn_deg: float = 55.0
    latency_s: float = 0.45          # 观测 → 镜头 → 角色开始转（含跟随滞后）的总延迟
    plan_rate_cap: float = 120.0     # 规划弧线时角速度的上限（°/s，偏保守）
    plan_rate_floor: float = 25.0
    arc_cut_ratio: float = 0.35      # 内切距离 / 到达半径（收窄切弯余量，更贴航线）
    arc_min_dwell_s: float = 1.0     # 到达圈内的最短停留（≥ 两次定位）
    arc_max_turn_deg: float = 85.0   # >85° 大转弯强制刹停原地转，不再高速拉大弧
    straight_turn_deg: float = 12.0  # 小于此角视为直通
    brake_s: float = 0.12
    coast_tau: float = 4.0


def project(p, a, b):
    """点 p 在线段 ab 上的投影：返回 (t∈[0,1], 投影点, 段长)。"""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return 1.0, (bx, by), 0.0
    t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (length * length)
    t = max(0.0, min(1.0, t))
    return t, (ax + t * dx, ay + t * dy), length


def cross_track(p, a, b) -> float:
    _, q, _ = project(p, a, b)
    return math.dist(p, q)


def lookahead(cfg: GuidanceConfig, speed: float, *, precision_mode: bool = False) -> float:
    """速度自适应前瞻距离：地面慢走自动收窄至 ~2m，骑坐骑 ~3.5-8m，高速飞行 ~6-18m。"""
    speed_mps = max(0.0, speed / max(cfg.units, 1e-6))
    if precision_mode or speed_mps < 5.5:
        floor_m = cfg.ground_lookahead_min_m
        k = 0.72 if precision_mode else 0.90
        m = k * speed_mps
        return cfg.units * max(floor_m, min(cfg.lookahead_max_m, m))
    m = cfg.lookahead_k * speed_mps
    return cfg.units * max(cfg.lookahead_min_m, min(cfg.lookahead_max_m, m))


def _circle_segment_forward(p, a, b, radius: float, t_min: float):
    """求以 p 为圆心、radius 为半径的圆与线段 ab 在 t∈[t_min, 1] 上的最远交点。"""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    if seg2 < 1e-9:
        return None
    fx, fy = ax - p[0], ay - p[1]
    b_coef = 2.0 * (fx * dx + fy * dy)
    c_coef = fx * fx + fy * fy - radius * radius
    disc = b_coef * b_coef - 4.0 * seg2 * c_coef
    if disc < 0.0:
        return None
    root = math.sqrt(disc)
    best_t = None
    for cand in ((-b_coef + root) / (2.0 * seg2), (-b_coef - root) / (2.0 * seg2)):
        if t_min <= cand <= 1.0:
            if best_t is None or cand > best_t:
                best_t = cand
    if best_t is None:
        return None
    return (ax + best_t * dx, ay + best_t * dy)


def pursuit_course(cfg: GuidanceConfig, p, a, b, speed: float, *,
                   next_point=None, allow_polyline_blend: bool = False,
                   precision_mode: bool = False) -> float:
    """Pure Pursuit（圆弧交点前瞻）+ Stanley 横向误差纠偏混合制导，兼顾地面采集/坐骑/高速飞行。"""
    t, q, length = project(p, a, b)
    if length < 1e-9:
        return bearing(b[0] - p[0], b[1] - p[1]) if math.dist(p, b) > 1e-6 else 0.0
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    remaining = (1.0 - t) * length
    L = lookahead(cfg, speed, precision_mode=precision_mode)
    xte_u = math.dist(p, q)
    xte_m = xte_u / max(cfg.units, 1e-6)
    min_floor = (cfg.ground_lookahead_min_m if (precision_mode or speed / max(cfg.units, 1e-6) < 5.5)
                 else 5.5) * cfg.units
    if xte_m > 12.0:
        # 大偏离：按约 35°~40° 平滑斜切回航线
        L = max(10.0 * cfg.units, min(36.0 * cfg.units, 1.35 * xte_m * cfg.units))
    elif xte_m > 2.5:
        shrink = max(0.55, 1.0 - 0.035 * (xte_m - 2.5))
        L = max(min_floor, L * shrink)

    # 1. Pure Pursuit 几何圆交点：优先在当前段找圆交点，平缓弯道临近终点时平滑衔接下一段
    target = None
    if allow_polyline_blend and next_point is not None and remaining < L:
        nx, ny = next_point
        nlen = math.hypot(nx - b[0], ny - b[1])
        if nlen > 1e-6:
            turn = abs(angle_diff(bearing(nx - b[0], ny - b[1]), bearing(ux, uy)))
            if turn <= cfg.polyline_smooth_turn_deg:
                target = _circle_segment_forward(p, b, next_point, L, 0.0)
    if target is None:
        if remaining <= L:
            target = b
        else:
            target = _circle_segment_forward(p, a, b, L, t) or (q[0] + ux * L, q[1] + uy * L)

    dx, dy = target[0] - p[0], target[1] - p[1]
    if math.hypot(dx, dy) < (0.8 if precision_mode else 2.0) * cfg.units:
        base_course = bearing(ux, uy)
    else:
        base_course = bearing(dx, dy)

    # 2. Stanley 横向误差纠偏（中小偏离时压低稳态误差，让地面/坐骑紧贴中线不画龙）
    if cfg.stanley_gain > 0.0 and 0.25 < xte_m <= 10.0 and remaining > 1.5 * cfg.units:
        # 叉积符号：>0 表示 p 在 ab 左侧，需向右（减小世界角）微调；<0 表示在右侧，需向左（增大世界角）微调
        signed_cross = ux * (p[1] - a[1]) - uy * (p[0] - a[0])
        signed_xte_m = math.copysign(xte_m, signed_cross)
        speed_mps = max(0.0, speed / max(cfg.units, 1e-6))
        delta_deg = -math.degrees(math.atan2(cfg.stanley_gain * signed_xte_m, speed_mps + cfg.stanley_softening_mps))
        # 只取与基础前瞻角不冲突的微调量，封顶 ±stanley_max_deg
        delta_deg = max(-cfg.stanley_max_deg, min(cfg.stanley_max_deg, delta_deg * 0.35))
        return (base_course + delta_deg) % 360.0
    return base_course


@dataclass(frozen=True)
class CornerPlan:
    mode: str                 # 'straight' | 'arc' | 'stop'
    turn_deg: float
    radius: float             # 转弯半径（单位）
    cut: float                # 内切距离（单位）
    lead: float               # 弧线：距顶点多远开始转（单位）
    dwell_s: float
    reason: str = ""

    def to_dict(self) -> dict:
        return dict(mode=self.mode, turn_deg=round(self.turn_deg, 1), radius=round(self.radius, 1),
                    cut=round(self.cut, 1), lead=round(self.lead, 1), dwell_s=round(self.dwell_s, 2),
                    reason=self.reason)


def plan_corner(cfg: GuidanceConfig, a, v, c, *, speed: float, turn_rate: float, arrival_radius: float,
                force_stop: str = "") -> CornerPlan:
    """顶点 v 处从航段 a→v 转到 v→c 的方式。``c`` 为 None 表示终点。"""
    if c is None:
        return CornerPlan("stop", 0.0, 0.0, 0.0, 0.0, 0.0, "final")
    turn = abs(angle_diff(bearing(c[0] - v[0], c[1] - v[1]), bearing(v[0] - a[0], v[1] - a[1])))
    speed = max(speed, 1e-6)
    omega = math.radians(max(cfg.plan_rate_floor, min(cfg.plan_rate_cap, turn_rate)))
    radius = speed / omega
    half = math.radians(turn) / 2.0
    cut = radius * (1.0 / math.cos(half) - 1.0) if turn < 179.0 else math.inf
    lead = radius * math.tan(half) + speed * cfg.latency_s if turn < 179.0 else math.inf
    dwell = 2.0 * math.sqrt(max(arrival_radius ** 2 - cut ** 2, 0.0)) / speed if math.isfinite(cut) else 0.0
    if force_stop and force_stop != "arc_disabled":
        return CornerPlan("stop", turn, radius, cut, lead, dwell, force_stop)
    if turn <= cfg.straight_turn_deg:
        return CornerPlan("straight", turn, radius, cut, 0.0, dwell, "")
    if force_stop:
        return CornerPlan("stop", turn, radius, cut, lead, dwell, force_stop)
    incoming = math.dist(a, v)
    outgoing = math.dist(v, c)
    if turn > cfg.arc_max_turn_deg:
        return CornerPlan("stop", turn, radius, cut, lead, dwell, "sharp_turn")
    if cut > cfg.arc_cut_ratio * arrival_radius:
        return CornerPlan("stop", turn, radius, cut, lead, dwell, "cut_too_large")
    if dwell < cfg.arc_min_dwell_s:
        return CornerPlan("stop", turn, radius, cut, lead, dwell, "dwell_too_short")
    if lead > 0.8 * incoming or lead > 0.8 * outgoing:
        return CornerPlan("stop", turn, radius, cut, lead, dwell, "legs_too_short")
    return CornerPlan("arc", turn, radius, cut, lead, dwell, "")


def stop_distance(cfg: GuidanceConfig, speed: float, *, brake: bool) -> float:
    """从现在松 W（必要时点 S）到停稳还会前进的距离（单位）。"""
    if brake:
        return speed * (cfg.latency_s + 0.5 * cfg.brake_s + 0.05)
    return speed * (cfg.latency_s + cfg.coast_tau)


def yaw_pixels(desired: float, camera: float, ppd: float, *, max_pixels: int, deadband_deg: float,
               min_pixels: int = 1) -> int:
    """镜头从 ``camera`` 转到 ``desired`` 的逻辑鼠标像素（正 = 向右 = 世界角减小）。"""
    err = angle_diff(desired, camera)
    if abs(err) < deadband_deg:
        return 0
    px = -err * ppd
    px = max(-max_pixels, min(max_pixels, px))
    rounded = int(round(px))
    if rounded == 0 and min_pixels > 0 and px != 0.0:
        return min_pixels if px > 0.0 else -min_pixels
    return rounded


__all__ = ["CornerPlan", "GuidanceConfig", "cross_track", "lookahead", "plan_corner", "project",
           "pursuit_course", "stop_distance", "yaw_pixels"]
