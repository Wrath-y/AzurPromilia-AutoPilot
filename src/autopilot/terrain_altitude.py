"""3D 融合地形高度实时闭环：维护绝对高度 Z 估计、航点净空修偏、巡航前瞻防撞爬升与落地重置。"""
from __future__ import annotations

import math
from pathlib import Path

from src.map.elevation import load_elevation_field, sample_elevation
from .geometry import unit

CLIMB_MPS = 200.0 / 26.0          # 7.6923 m/s（原地垂直升降）
SMOOTH_RATIO = 0.71               # 边飞边升降三维合速度归一化系数
SMOOTH_CLIMB_MPS = CLIMB_MPS * SMOOTH_RATIO  # 5.4615 m/s
WP_TARGET_AGL = 35.0              # 航点目标离地高度（m）
MID_MIN_AGL = 15.0                # 航段中段最低净空（m）
CRUISE_GUARD_MIN_AGL = 12.0       # 巡航前瞻触发自动补爬升的净空阈值（m）
CRUISE_GUARD_RECOVER_AGL = 20.0   # 触发自动补爬升后的目标净空（m）
TAKEOFF_BASE_AGL = 4.0            # 起飞/落地重新起飞的初始离地基准（m）


class TerrainAltitudeLoop:
    """基于 256×256 融合地形的实时高度软闭环控制器。"""

    def __init__(self, data_root: Path | str | None, map_id: str | None, start_xy: tuple[float, float] | None = None):
        self.field = None
        self.enabled = False
        self.upm = 3.2768
        self.ceiling_z = 9999.0
        self.est_z: float | None = None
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

    def on_stationary_vertical(self, signed_held_seconds: float, xy: tuple[float, float] | None = None):
        if not self.enabled or not math.isfinite(signed_held_seconds):
            return
        if self.est_z is None and xy is not None:
            self.reset_at_ground(xy, reason='lazy_init')
        if self.est_z is None:
            return
        self.est_z = self._clamp_z(self.est_z + signed_held_seconds * CLIMB_MPS, xy)

    def on_smooth_vertical(self, signed_held_seconds: float, xy: tuple[float, float] | None = None):
        if not self.enabled or not math.isfinite(signed_held_seconds):
            return
        if self.est_z is None and xy is not None:
            self.reset_at_ground(xy, reason='lazy_init')
        if self.est_z is None:
            return
        self.est_z = self._clamp_z(self.est_z + signed_held_seconds * SMOOTH_CLIMB_MPS, xy)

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
        rate = SMOOTH_CLIMB_MPS if mode == 'smooth' else CLIMB_MPS
        cap = 14.0 if mode == 'smooth' else 15.0
        ideal = max(-cap, min(cap, needed_dz / rate))
        # 单次修偏限幅 ±5s（除非需要额外抬升保证航段最低净空），避免单帧位置抖动导致过调
        delta = ideal - planned_seconds
        if abs(delta) > 5.0 and not (ideal > planned_seconds and (self.est_z + planned_seconds * rate) < (leg_g or nxt_g) + MID_MIN_AGL):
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
        boost_s = round(max(0.8, min(4.0, boost_m / SMOOTH_CLIMB_MPS)), 1)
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
