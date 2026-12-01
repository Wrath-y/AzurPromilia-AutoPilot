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
    lookahead_max_m: float = 18.0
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


def lookahead(cfg: GuidanceConfig, speed: float) -> float:
    m = cfg.lookahead_k * speed / cfg.units
    return cfg.units * max(cfg.lookahead_min_m, min(cfg.lookahead_max_m, m))


def pursuit_course(cfg: GuidanceConfig, p, a, b, speed: float) -> float:
    """航段 ab 上的纯追踪航向：横向偏离（左右）增大时动态缩短前视，加快回线但不追回前后已飞过点。"""
    t, q, length = project(p, a, b)
    if length < 1e-9:
        return bearing(b[0] - p[0], b[1] - p[1]) if math.dist(p, b) > 1e-6 else 0.0
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    remaining = (1.0 - t) * length
    L = lookahead(cfg, speed)
    xte_m = math.dist(p, q) / max(cfg.units, 1e-6)
    if xte_m > 12.0:
        # 大偏离（如黄岛起飞/自恢复后偏出长直线）：按约 35°~40° 平滑斜切回航线，既不直角硬切也不无视原航线
        L = max(10.0 * cfg.units, min(36.0 * cfg.units, 1.35 * xte_m * cfg.units))
    elif xte_m > 2.5:
        # 中小偏离（2.5~12m）：逐步收缩前视距离（最低保底 5.5m），迅速贴回中线
        shrink = max(0.55, 1.0 - 0.035 * (xte_m - 2.5))
        L = max(5.5 * cfg.units, L * shrink)
    if remaining <= L:
        target = b
    else:
        target = (q[0] + ux * L, q[1] + uy * L)
    dx, dy = target[0] - p[0], target[1] - p[1]
    if math.hypot(dx, dy) < 2.0 * cfg.units:
        return bearing(ux, uy)
    return bearing(dx, dy)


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
