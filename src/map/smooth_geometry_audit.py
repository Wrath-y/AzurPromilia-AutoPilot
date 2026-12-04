"""Offline smooth-altitude route geometry auditor (Phase 2A).

Read-only geometric feasibility check for smooth-altitude waypoints across single routes
or full patrol route catalogs. Never mutates route data; emits structured findings and
actionable recommendations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


DEFAULT_UNITS_PER_METER = 3.2768
DEFAULT_SMOOTH_SPEED_MPS = 8.0
DEFAULT_STOP_MARGIN_M = 18.0   # startup align + corner braking buffer when next waypoint stops
DEFAULT_ARC_MARGIN_M = 6.0     # minimal alignment margin when next waypoint arcs through
DEFAULT_SHARP_TURN_DEG = 85.0
DEFAULT_TIGHT_SHARP_MARGIN_M = 12.0


@dataclass(frozen=True)
class SmoothGeometryFinding:
    route_id: str
    route_name: str
    map_id: str
    waypoint_index: int
    waypoint_id: str
    seconds: float
    leg_m: float
    required_m: float
    next_turn_deg: float
    next_requires_stop: bool
    severity: str       # 'error' | 'warning'
    code: str           # 'final_wp_smooth' | 'short_leg_before_stop' | 'short_leg_before_arc' | 'sharp_turn_overflow'
    recommendation: str

    def to_dict(self):
        return asdict(self)


def _turn_angle_deg(a, b, c) -> float:
    v1x, v1y = b[0] - a[0], b[1] - a[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_v = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_v))


def _extract_smooth_actions(wp: dict) -> list[float]:
    """Return all signed smooth vertical action durations on a waypoint (order-independent)."""
    acts: list[float] = []
    explicit = [
        act for act in (wp.get('actions') or ())
        if isinstance(act, dict) and act.get('kind') in ('ascend', 'descend') and act.get('mode') == 'smooth'
    ]
    if explicit:
        for act in explicit:
            val = float(act.get('seconds') or 0.0)
            if abs(val) >= 0.25:
                acts.append(val if act.get('kind') == 'ascend' else -val)
        return acts
    if (wp.get('altitude_mode') or '') == 'smooth':
        sec = float(wp.get('altitude_seconds') or 0.0)
        if abs(sec) >= 0.25:
            acts.append(sec)
    return acts


def _extract_smooth_seconds(wp: dict) -> float:
    acts = _extract_smooth_actions(wp)
    if not acts:
        return 0.0
    if len(acts) == 1:
        return acts[0]
    # 多个平滑动作叠加时，按总绝对时长计需求并保留主导方向符号，避免后段短动作覆盖前段长动作。
    total_abs = sum(abs(s) for s in acts)
    dominant = max(acts, key=abs)
    return total_abs if dominant >= 0 else -total_abs


def _waypoint_has_stopped_action(wp: dict) -> bool:
    if (wp.get('altitude_mode') or '') == 'stop' and abs(float(wp.get('altitude_seconds') or 0.0)) >= 0.25:
        return True
    for act in wp.get('actions') or ():
        if isinstance(act, dict) and act.get('kind') in ('ascend', 'descend') and act.get('mode') != 'smooth':
            if abs(float(act.get('seconds') or 0.0)) >= 0.25:
                return True
    return False


def audit_route_smooth_geometry(
    route: dict,
    *,
    map_id: str = '',
    units: float = DEFAULT_UNITS_PER_METER,
    smooth_speed_mps: float = DEFAULT_SMOOTH_SPEED_MPS,
    stop_margin_m: float = DEFAULT_STOP_MARGIN_M,
    arc_margin_m: float = DEFAULT_ARC_MARGIN_M,
    sharp_turn_deg: float = DEFAULT_SHARP_TURN_DEG,
) -> list[SmoothGeometryFinding]:
    """Audit one route dict for smooth-altitude geometric infeasibility (strictly read-only)."""
    rid = str(route.get('route_id') or route.get('id') or '')
    rname = str(route.get('name') or '')
    wps = route.get('waypoints') or ()
    u = max(float(units or DEFAULT_UNITS_PER_METER), 1e-6)
    findings: list[SmoothGeometryFinding] = []

    for i, wp in enumerate(wps):
        if not isinstance(wp, dict):
            continue
        sec = _extract_smooth_seconds(wp)
        if abs(sec) < 0.25:
            continue
        wp_id = str(wp.get('id') or wp.get('point_id') or f'w{i}')
        if i + 1 >= len(wps):
            findings.append(SmoothGeometryFinding(
                route_id=rid, route_name=rname, map_id=map_id,
                waypoint_index=i, waypoint_id=wp_id, seconds=round(sec, 2),
                leg_m=0.0, required_m=round(abs(sec) * smooth_speed_mps, 1),
                next_turn_deg=0.0, next_requires_stop=True,
                severity='error', code='final_wp_smooth',
                recommendation='终点无出段航程，请将平滑升降改为悬停调整（stop）或移至前一航点。',
            ))
            continue

        nxt = wps[i + 1]
        leg_m = math.hypot(float(nxt['x']) - float(wp['x']), float(nxt['y']) - float(wp['y'])) / u
        nxt_turn = (
            _turn_angle_deg(
                (float(wp['x']), float(wp['y'])),
                (float(nxt['x']), float(nxt['y'])),
                (float(wps[i + 2]['x']), float(wps[i + 2]['y'])),
            )
            if i + 2 < len(wps) else 0.0
        )
        if bool(nxt.get('ground_arrival')):
            findings.append(SmoothGeometryFinding(
                route_id=rid, route_name=rname, map_id=map_id,
                waypoint_index=i, waypoint_id=wp_id, seconds=round(sec, 2),
                leg_m=round(leg_m, 1), required_m=round(abs(sec) * smooth_speed_mps + stop_margin_m, 1),
                next_turn_deg=round(nxt_turn, 1), next_requires_stop=True,
                severity='error', code='smooth_before_ground_leg',
                recommendation='下一航点为陆行到达（ground_arrival），AA 运行时不允许在该段执行边飞边升降，请改为悬停调整（stop）。',
            ))
            continue
        smooth_acts = _extract_smooth_actions(wp)
        if len(smooth_acts) > 1:
            findings.append(SmoothGeometryFinding(
                route_id=rid, route_name=rname, map_id=map_id,
                waypoint_index=i, waypoint_id=wp_id, seconds=round(sec, 2),
                leg_m=round(leg_m, 1), required_m=round(abs(sec) * smooth_speed_mps + stop_margin_m, 1),
                next_turn_deg=round(nxt_turn, 1), next_requires_stop=True,
                severity='error', code='multi_smooth_actions',
                recommendation=f'同一航点配置了 {len(smooth_acts)} 个平滑升降动作（累计 {abs(sec):.1f}s），运行时仅支持单动作平滑升降，请合并或改悬停调整。',
            ))
        nxt_stop = (
            (i + 1 == len(wps) - 1)
            or bool(nxt.get('must_reach'))
            or bool(nxt.get('ground_arrival'))
            or nxt_turn > sharp_turn_deg
            or _waypoint_has_stopped_action(nxt)
        )
        travel_m = abs(sec) * smooth_speed_mps
        required_m = travel_m + (stop_margin_m if nxt_stop else arc_margin_m)
        if leg_m < required_m:
            code = 'short_leg_before_stop' if nxt_stop else 'short_leg_before_arc'
            severity = 'error' if nxt_stop else 'warning'
            max_safe_s = max(0.0, (leg_m - (stop_margin_m if nxt_stop else arc_margin_m)) / smooth_speed_mps)
            rec = (
                f'出段仅 {leg_m:.1f}m（需 ≥{required_m:.1f}m），'
                + (f'下点需刹停（转角 {nxt_turn:.1f}°），建议改悬停调整或将平滑时长缩至 ≤{max_safe_s:.1f}s。'
                   if nxt_stop else
                   f'建议将平滑时长缩至 ≤{max_safe_s:.1f}s 或改悬停调整。')
            )
            findings.append(SmoothGeometryFinding(
                route_id=rid, route_name=rname, map_id=map_id,
                waypoint_index=i, waypoint_id=wp_id, seconds=round(sec, 2),
                leg_m=round(leg_m, 1), required_m=round(required_m, 1),
                next_turn_deg=round(nxt_turn, 1), next_requires_stop=nxt_stop,
                severity=severity, code=code, recommendation=rec,
            ))
        elif nxt_turn > sharp_turn_deg and (leg_m - required_m) < DEFAULT_TIGHT_SHARP_MARGIN_M:
            findings.append(SmoothGeometryFinding(
                route_id=rid, route_name=rname, map_id=map_id,
                waypoint_index=i, waypoint_id=wp_id, seconds=round(sec, 2),
                leg_m=round(leg_m, 1), required_m=round(required_m, 1),
                next_turn_deg=round(nxt_turn, 1), next_requires_stop=True,
                severity='warning', code='sharp_turn_overflow',
                recommendation=(
                    f'出段 {leg_m:.1f}m 紧接 {nxt_turn:.1f}° 急弯，余量仅 {leg_m - required_m:.1f}m，'
                    f'起飞对准或掉速时易触发刹停空间不足，建议改悬停调整或缩短时长。'
                ),
            ))
    return findings


def audit_patrol_routes_file(path: str | Path, *, units: float = DEFAULT_UNITS_PER_METER) -> dict:
    """Audit all routes in a patrol_routes.json file and return a JSON-serializable summary."""
    p = Path(path)
    data = json.loads(p.read_text(encoding='utf-8'))
    findings: list[SmoothGeometryFinding] = []
    total_routes = 0
    for map_id, mdata in (data.get('maps') or {}).items():
        rm = mdata.get('routes') or {}
        items = rm.items() if isinstance(rm, dict) else [(r.get('route_id', ''), r) for r in rm]
        for rid, r in items:
            total_routes += 1
            route_dict = dict(r, route_id=r.get('route_id') or rid)
            findings.extend(audit_route_smooth_geometry(route_dict, map_id=map_id, units=units))
    return {
        'total_routes': total_routes,
        'finding_count': len(findings),
        'error_count': sum(1 for f in findings if f.severity == 'error'),
        'warning_count': sum(1 for f in findings if f.severity == 'warning'),
        'findings': [f.to_dict() for f in findings],
    }


__all__ = [
    'SmoothGeometryFinding',
    'audit_route_smooth_geometry',
    'audit_patrol_routes_file',
]
