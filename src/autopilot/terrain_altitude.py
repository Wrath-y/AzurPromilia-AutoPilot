"""3D 融合地形高度实时闭环：维护绝对高度 Z 估计、航点净空修偏、巡航前瞻防撞爬升与落地重置。

2026-12-02 真机 380 帧 Unity 世界枢轴 (x, y, z) 实测标定参数：
- 原地起飞: ΔY = +4.03 m
- 原地上升: ΔY = +8.74 * t - 3.00 m  (稳态 8.74 m/s, 死区 0.34 s)
- 原地下降: ΔY = -8.72 * t + 3.18 m  (稳态 8.72 m/s, 死区 0.36 s)
- 边飞边升: ΔY = +6.21 * t - 1.72 m  (稳态 6.21 m/s, 死区 0.28 s)
- 边飞边降: ΔY = -6.06 * t + 1.15 m  (稳态 6.06 m/s, 死区 0.19 s)
"""
from __future__ import annotations

import math
from pathlib import Path

from src.map.elevation import load_elevation_field, sample_elevation
from .geometry import unit

# 2026-12-02 实测标定垂速与起停惯性死区
STOP_ASCEND_MPS = 8.74
STOP_ASCEND_DEADBAND_S = 0.34
STOP_DESCEND_MPS = 8.72
STOP_DESCEND_DEADBAND_S = 0.36
SMOOTH_ASCEND_MPS = 6.21
SMOOTH_ASCEND_DEADBAND_S = 0.28
SMOOTH_DESCEND_MPS = 6.06
SMOOTH_DESCEND_DEADBAND_S = 0.19

# 兼容旧引用常量
CLIMB_MPS = 0.5 * (STOP_ASCEND_MPS + STOP_DESCEND_MPS)
SMOOTH_RATIO = 0.5 * (SMOOTH_ASCEND_MPS / STOP_ASCEND_MPS + SMOOTH_DESCEND_MPS / STOP_DESCEND_MPS)
SMOOTH_CLIMB_MPS = 0.5 * (SMOOTH_ASCEND_MPS + SMOOTH_DESCEND_MPS)

WP_TARGET_AGL = 35.0              # 航点目标离地高度（m）
MID_MIN_AGL = 15.0                # 航段中段最低净空（m）
CRUISE_GUARD_MIN_AGL = 12.0       # 巡航前瞻触发自动补爬升的净空阈值（m）
CRUISE_GUARD_RECOVER_AGL = 20.0   # 触发自动补爬升后的目标净空（m）
TAKEOFF_BASE_AGL = 4.03           # 起飞/落地重新起飞的实测离地基准（m）


def _vertical_params(sign: float, mode: str) -> tuple[float, float]:
    """返回 (稳态垂速 m/s, 起停死区秒数)。"""
    is_smooth = (mode == 'smooth')
    if sign >= 0:
        return (SMOOTH_ASCEND_MPS, SMOOTH_ASCEND_DEADBAND_S) if is_smooth else (STOP_ASCEND_MPS, STOP_ASCEND_DEADBAND_S)
    return (SMOOTH_DESCEND_MPS, SMOOTH_DESCEND_DEADBAND_S) if is_smooth else (STOP_DESCEND_MPS, STOP_DESCEND_DEADBAND_S)


def vertical_delta_m(signed_seconds: float, mode: str = 'stop') -> float:
    """给定带符号按键时长（正=升，负=降）计算实际高度变化（米，含起停死区）。"""
    if not math.isfinite(signed_seconds) or abs(signed_seconds) <= 1e-4:
        return 0.0
    sign = 1.0 if signed_seconds > 0 else -1.0
    rate, dead = _vertical_params(sign, mode)
    eff = max(0.0, abs(signed_seconds) - dead)
    return sign * eff * rate


def vertical_seconds_for_delta(delta_m: float, mode: str = 'stop') -> float:
    """给定目标高度变化（米，正=升，负=降）反算所需按键时长（秒，含起停死区）。"""
    if not math.isfinite(delta_m) or abs(delta_m) < 0.5:
        return 0.0
    sign = 1.0 if delta_m > 0 else -1.0
    rate, dead = _vertical_params(sign, mode)
    return sign * (abs(delta_m) / rate + dead)


def smooth_remaining_to_stop_seconds(remaining_smooth_s: float, direction: str = 'ascend') -> float:
    """将剩余边飞边调时长按实测物理模型折算为等效原地补按时长（秒）。"""
    if not math.isfinite(remaining_smooth_s) or remaining_smooth_s <= 0.05:
        return 0.0
    sign = 1.0 if direction == 'ascend' else -1.0
    rate_sm, _ = _vertical_params(sign, 'smooth')
    rate_st, dead_st = _vertical_params(sign, 'stop')
    # 边飞边调已处于稳态，剩余高度按稳态垂速算；原地补按需重新起步，补足原地起停死区
    rem_m = remaining_smooth_s * rate_sm
    return max(0.0, rem_m / rate_st + dead_st)


def effective_waypoint_altitude_seconds(entry: dict) -> float:
    """统一读取航点的升降秒数（兼容旧 altitude_seconds 与新版 actions 动作流）。"""
    if not isinstance(entry, dict):
        return 0.0
    acts = entry.get('actions') or []
    if acts:
        total = 0.0
        for act in acts:
            if not isinstance(act, dict):
                continue
            kind = act.get('kind')
            if kind == 'ascend':
                total += float(act.get('seconds') or 0.0)
            elif kind == 'descend':
                total -= float(act.get('seconds') or 0.0)
        if abs(total) > 1e-4:
            return total
    return float(entry.get('altitude_seconds') or 0.0)


class TerrainAltitudeLoop:
    """基于 256×256 融合地形的实时高度软闭环控制器。"""

    def __init__(self, data_root: Path | str | None, map_id: str | None, start_xy: tuple[float, float] | None = None):
        self.field = None
        self.enabled = False
        self.upm = 3.2768
        self.ceiling_z = 9999.0
        self.est_z: float | None = None
        self._active_vertical: tuple[float, float, str] | None = None  # (sign, started_at, mode)
        self.boosts = 0
        self.trims = 0
        self.resets = 0
        self.events: list[dict] = []
        self._last_check_at = -1e9
        self._boost_cooldown_until = -1e9

        if data_root and map_id:
            try:
                field = load_elevation_field(Path(data_root), str(map_id))
                if field is not None:
                    self.field = field
                    self.enabled = True
                    self.upm = float(field.get('units_per_meter') or 3.2768)
                    if field.get('ceiling_z') is not None and math.isfinite(float(field['ceiling_z'])):
                        self.ceiling_z = float(field['ceiling_z'])
            except Exception:
                self.enabled = False
        if self.enabled and start_xy is not None:
            self.reset_at_ground(start_xy, reason='departure_init')

    def ground_z(self, xy: tuple[float, float]) -> float | None:
        if not self.enabled or self.field is None:
            return None
        v = sample_elevation(self.field, float(xy[0]), float(xy[1]))
        return float(v) if v is not None and math.isfinite(v) else None

    def _record(self, event: dict):
        self.events.append(event)
        if len(self.events) > 40:
            del self.events[:-40]

    def reset_at_ground(self, xy: tuple[float, float], *, reason: str = 'ground_reset') -> float | None:
        g = self.ground_z(xy)
        if g is None:
            return self.est_z
        self.est_z = min(self.ceiling_z, g + TAKEOFF_BASE_AGL)
        self.resets += 1
        self._record(dict(event=reason, x=round(xy[0], 1), y=round(xy[1], 1),
                          ground_z=round(g, 1), est_z=round(self.est_z, 1)))
        return self.est_z

    def _clamp_z(self, z: float, xy: tuple[float, float] | None) -> float:
        g = self.ground_z(xy) if xy is not None else None
        lo = (g + 2.0) if g is not None else -1000.0
        return max(lo, min(self.ceiling_z, z))

    def begin_vertical(self, sign: float, started_at: float, mode: str = 'smooth'):
        """记录正在进行中的平滑/原地升降起点，供实时高度查询连续插值。"""
        if sign != 0 and math.isfinite(started_at):
            self._active_vertical = (1.0 if sign > 0 else -1.0, float(started_at), mode)

    def end_vertical(self):
        self._active_vertical = None

    def live_est_z(self, now: float | None = None) -> float | None:
        """返回含进行中升降实时插值的瞬时高度 Z，消除爬升期间高度冻结与结束跳变。"""
        if self.est_z is None:
            return None
        act = self._active_vertical
        if act is None or now is None:
            return self.est_z
        sign, started_at, mode = act
        elapsed = max(0.0, min(16.0, float(now) - started_at))
        return self._clamp_z(self.est_z + vertical_delta_m(sign * elapsed, mode), None)

    def on_stationary_vertical(self, signed_held_seconds: float, xy: tuple[float, float] | None = None):
        self._active_vertical = None
        if not self.enabled or not math.isfinite(signed_held_seconds):
            return
        if self.est_z is None and xy is not None:
            self.reset_at_ground(xy, reason='lazy_init')
        if self.est_z is None:
            return
        self.est_z = self._clamp_z(self.est_z + vertical_delta_m(signed_held_seconds, 'stop'), xy)

    def on_smooth_vertical(self, signed_held_seconds: float, xy: tuple[float, float] | None = None):
        self._active_vertical = None
        if not self.enabled or not math.isfinite(signed_held_seconds):
            return
        if self.est_z is None and xy is not None:
            self.reset_at_ground(xy, reason='lazy_init')
        if self.est_z is None:
            return
        self.est_z = self._clamp_z(self.est_z + vertical_delta_m(signed_held_seconds, 'smooth'), xy)

    def leg_max_ground(self, a_xy: tuple[float, float], b_xy: tuple[float, float]) -> float | None:
        if not self.enabled:
            return None
        dist_m = math.hypot(b_xy[0] - a_xy[0], b_xy[1] - a_xy[1]) / self.upm
        steps = max(4, int(math.ceil(dist_m / 8.0)))
        max_g = None
        for s in range(steps + 1):
            t = s / steps
            g = self.ground_z((a_xy[0] + (b_xy[0] - a_xy[0]) * t, a_xy[1] + (b_xy[1] - a_xy[1]) * t))
            if g is not None:
                max_g = g if max_g is None else max(max_g, g)
        return max_g

    def trim_waypoint_seconds(
        self,
        route: list[dict],
        index: int,
        planned_seconds: float,
        mode: str,
        cur_xy: tuple[float, float],
    ) -> float:
        """航点升降前基于当前估算 Z 与前方 3D 地形修偏时长，防止累计漂移。"""
        if (not self.enabled or self.est_z is None or index + 1 >= len(route)
                or route[index + 1].get('ground_arrival')):
            return planned_seconds
        nxt = route[index + 1]
        nxt_xy = (float(nxt['x']), float(nxt['y']))
        nxt_g = self.ground_z(nxt_xy)
        leg_g = self.leg_max_ground(cur_xy, nxt_xy)
        if nxt_g is None:
            return planned_seconds
        target_z = min(self.ceiling_z, max(nxt_g + WP_TARGET_AGL, (leg_g if leg_g is not None else nxt_g) + MID_MIN_AGL))
        needed_dz = target_z - self.est_z
        if abs(needed_dz) < 3.0:
            if abs(planned_seconds) >= 0.4:
                self.trims += 1
                self._record(dict(event='trim_skip', cursor=index, planned=round(planned_seconds, 2),
                                  est_z=round(self.est_z, 1), target_z=round(target_z, 1)))
            return 0.0
        cap = 14.0 if mode == 'smooth' else 15.0
        ideal = max(-cap, min(cap, vertical_seconds_for_delta(needed_dz, mode)))
        # 单次修偏限幅 ±5s（除非需要额外抬升保证航段最低净空），避免单帧位置抖动导致过调
        delta = ideal - planned_seconds
        projected_z = self.est_z + vertical_delta_m(planned_seconds, mode)
        if abs(delta) > 5.0 and not (ideal > planned_seconds and projected_z < (leg_g or nxt_g) + MID_MIN_AGL):
            trimmed = planned_seconds + math.copysign(5.0, delta)
        else:
            trimmed = ideal
        trimmed = round(max(-cap, min(cap, trimmed)), 2)
        if abs(trimmed - planned_seconds) >= 0.3:
            self.trims += 1
            self._record(dict(event='trim', cursor=index, mode=mode,
                              planned=round(planned_seconds, 2), trimmed=trimmed,
                              est_z=round(self.est_z, 1), target_z=round(target_z, 1)))
        return trimmed

    def check_cruise_clearance(
        self,
        now: float,
        xy: tuple[float, float],
        heading_deg: float,
    ) -> tuple[float, float, float] | None:
        """巡航前瞻（0m/18m/36m）：净空低于 12m 时返回 (boost_seconds, clearance_m, ahead_ground_z)。"""
        if not self.enabled or self.est_z is None:
            return None
        if now - self._last_check_at < 0.5 or now < self._boost_cooldown_until:
            return None
        self._last_check_at = now
        ux, uy = unit(heading_deg)
        ahead_g = None
        for d_m in (0.0, 18.0, 36.0):
            px = xy[0] + ux * d_m * self.upm
            py = xy[1] + uy * d_m * self.upm
            g = self.ground_z((px, py))
            if g is not None:
                ahead_g = g if ahead_g is None else max(ahead_g, g)
        if ahead_g is None:
            return None
        clearance = self.est_z - ahead_g
        if clearance >= CRUISE_GUARD_MIN_AGL:
            return None
        if self.est_z >= self.ceiling_z - 2.0:
            return None
        boost_m = min(self.ceiling_z - self.est_z, CRUISE_GUARD_RECOVER_AGL - clearance)
        boost_s = round(max(0.8, min(4.0, vertical_seconds_for_delta(boost_m, 'smooth'))), 1)
        self._boost_cooldown_until = now + boost_s + 3.0
        self.boosts += 1
        self._record(dict(event='cruise_boost', x=round(xy[0], 1), y=round(xy[1], 1),
                          est_z=round(self.est_z, 1), ahead_ground_z=round(ahead_g, 1),
                          clearance_m=round(clearance, 1), boost_s=boost_s))
        return boost_s, clearance, ahead_g

    def summary(self) -> dict:
        return dict(
            enabled=self.enabled,
            est_z=round(self.est_z, 1) if self.est_z is not None else None,
            boosts=self.boosts,
            trims=self.trims,
            resets=self.resets,
            events=self.events[-20:],
        )
