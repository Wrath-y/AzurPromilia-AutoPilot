"""Generate complete v77 78m wide-corridor quick-scan routes for felis & sprout_valley.

Covers 100% of:
- Normal kibo spawns (patrol_points_{map_id}.json)
- All Boss / Elite sites (fixed_sites/{map_id}.json kind=='boss_elite' + {map_id}.json bosses)
- All Kibo Eggs (fixed_sites kind=='egg' + official_tables/kibo_eggs.json)

Honors:
- Official TP landing heading (src.map.tp_baseline) to avoid sharp 180-deg takeoff U-turns
- 3D terrain elevation clearance (elevation/{map_id}.json) with empirically calibrated
  deadband-aware vertical physics (src.autopilot.terrain_altitude)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = CODE_ROOT.parent / 'data'
sys.path.insert(0, str(CODE_ROOT))

from src.map.map_data import load_map
from src.map.patrol_routes import validate_route, list_routes
from src.map.daily_patrol import segment_allowed
from src.map.tp_baseline import sample as tp_sample
from src.map.elevation import load_elevation_field, sample_elevation
from src.autopilot.terrain_altitude import (
    TAKEOFF_BASE_AGL,
    WP_TARGET_AGL,
    vertical_seconds_for_delta,
    vertical_delta_m,
)

PLAN_RADIUS_M = 78.0       # 78m corridor half-width (156m total width)
DISK_RADIUS_M = 68.0       # initial greedy disk-cover radius
MAX_LEG_M = 480.0          # cap shortcut leg length for terrain safety
MIN_ALT_DELTA_M = 6.0      # ignore tiny altitude adjustments < 6m
MID_CLEARANCE_M = 20.0     # minimum ridge clearance along a leg


def pt_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def pt_poly_dist(px: float, py: float, pts: list[tuple[float, float]]) -> float:
    if len(pts) == 1:
        return math.hypot(px - pts[0][0], py - pts[0][1])
    best = 1e18
    for i in range(len(pts) - 1):
        d = pt_seg_dist(px, py, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        if d < best:
            best = d
    return best


def angle_diff_deg(a: float, b: float) -> float:
    d = (a - b + 180.0) % 360.0 - 180.0
    return abs(d)


def leg_heading_deg(ax: float, ay: float, bx: float, by: float) -> float:
    # Map coordinates: +x east, +y north (standard math atan2 -> compass or game deg)
    # In APAP, heading_deg follows atan2(dx, dy) (0=N, 90=E) or atan2(dy, dx).
    # Let's match src/autopilot/geometry.py: bearing 0=+Y(North), 90=+X(East)
    dx, dy = bx - ax, by - ay
    return (math.degrees(math.atan2(dx, dy))) % 360.0


def load_all_targets(map_id: str, upm: float) -> list[dict]:
    """Collect deduplicated targets (kibo, boss, egg) in map units."""
    raw: list[dict] = []

    # 1. Normal kibo spawns
    pp_path = DATA_ROOT / f'assets/map/patrol_points_{map_id}.json'
    if pp_path.is_file():
        pp = json.loads(pp_path.read_text(encoding='utf-8'))
        for p in pp.get('points', []):
            x, y = p.get('x'), p.get('y')
            if x is not None and y is not None:
                raw.append({'x': float(x), 'y': float(y), 'kind': 'kibo', 'name': p.get('title', '')})

    # 2. Fixed sites: ALL bosses (boss_elite, boss_world, boss_minor) — eggs come strictly from official kibo_eggs.json
    fs_path = DATA_ROOT / f'assets/map/fixed_sites/{map_id}.json'
    if fs_path.is_file():
        fs = json.loads(fs_path.read_text(encoding='utf-8'))
        for s in fs.get('sites', []):
            k = s.get('kind')
            pos = s.get('position')
            if k in ('boss_elite', 'boss_world', 'boss_minor') and isinstance(pos, list) and len(pos) >= 2:
                raw.append({
                    'x': float(pos[0]),
                    'y': float(pos[1]),
                    'kind': 'boss',
                    'name': s.get('name', ''),
                })

    # 3. Map JSON bosses
    m_path = DATA_ROOT / f'assets/map/{map_id}.json'
    if m_path.is_file():
        md = json.loads(m_path.read_text(encoding='utf-8'))
        for b in md.get('bosses', []):
            x, y = b.get('x'), b.get('y')
            if x is not None and y is not None:
                raw.append({'x': float(x), 'y': float(y), 'kind': 'boss', 'name': b.get('name', '')})

    # 4. Official kibo_eggs.json
    eggs_path = DATA_ROOT / 'assets/map/official_tables/kibo_eggs.json'
    if eggs_path.is_file():
        eg = json.loads(eggs_path.read_text(encoding='utf-8'))
        me = eg.get('maps', {}).get(map_id, {})
        for key in ('fixed_kibo_eggs', 'wild_egg_nests'):
            for e in me.get(key, []):
                if e.get('is_story'):
                    continue
                x, y = e.get('map_x'), e.get('map_y')
                if x is not None and y is not None:
                    raw.append({'x': float(x), 'y': float(y), 'kind': 'egg', 'name': e.get('name', '')})

    # Deduplicate within 12m, keeping highest-priority kind (boss > egg > kibo)
    prio = {'boss': 3, 'egg': 2, 'kibo': 1}
    raw.sort(key=lambda t: -prio[t['kind']])
    dedup_u = 12.0 * upm
    kept: list[dict] = []
    for t in raw:
        dup = False
        for k in kept:
            if math.hypot(t['x'] - k['x'], t['y'] - k['y']) <= dedup_u:
                dup = True
                break
        if not dup:
            kept.append(t)
    return kept


def greedy_disk_cover(wmap, targets: list[dict], tp_xy: tuple[float, float], radius_u: float) -> list[tuple[float, float]]:
    """Greedy weighted set-cover returning waypoint centers (excluding TP itself)."""
    uncovered = [t for t in targets if math.hypot(t['x'] - tp_xy[0], t['y'] - tp_xy[1]) > radius_u]
    centers: list[tuple[float, float]] = []
    weights = {'boss': 1.5, 'egg': 1.15, 'kibo': 1.0}

    while uncovered:
        best_score = -1.0
        best_cov: list[int] = []
        best_xy = (round(uncovered[0]['x'], 1), round(uncovered[0]['y'], 1))
        for i, c in enumerate(uncovered):
            cx, cy = round(c['x'], 1), round(c['y'], 1)
            cov = []
            score = 0.0
            for j, t in enumerate(uncovered):
                if math.hypot(t['x'] - cx, t['y'] - cy) <= radius_u:
                    cov.append(j)
                    score += weights[t['kind']]
            if score > best_score:
                best_score = score
                best_cov = cov
                mx = round(sum(uncovered[j]['x'] for j in cov) / len(cov), 1)
                my = round(sum(uncovered[j]['y'] for j in cov) / len(cov), 1)
                if (
                    segment_allowed((mx, my), (mx, my), wmap)
                    and all(math.hypot(uncovered[j]['x'] - mx, uncovered[j]['y'] - my) <= radius_u for j in cov)
                ):
                    best_xy = (mx, my)
                else:
                    best_xy = (cx, cy)
        centers.append(best_xy)
        cov_set = set(best_cov)
        uncovered = [t for idx, t in enumerate(uncovered) if idx not in cov_set]
    return centers


import heapq


def _astar_around(wmap, a: tuple[float, float], b: tuple[float, float], step: float, margin: float) -> list[tuple[float, float]] | None:
    min_x = min(a[0], b[0]) - margin
    max_x = max(a[0], b[0]) + margin
    min_y = min(a[1], b[1]) - margin
    max_y = max(a[1], b[1]) + margin
    nx = max(2, int((max_x - min_x) / step) + 1)
    ny = max(2, int((max_y - min_y) / step) + 1)
    valid: dict[tuple[int, int], tuple[float, float]] = {}
    for ix in range(nx):
        gx = round(min_x + ix * step, 1)
        for iy in range(ny):
            gy = round(min_y + iy * step, 1)
            if segment_allowed((gx, gy), (gx, gy), wmap):
                valid[(ix, iy)] = (gx, gy)
    start_id = (-1, -1)
    goal_id = (-2, -2)
    coords = dict(valid)
    coords[start_id] = a
    coords[goal_id] = b

    def nearest_visible(pt: tuple[float, float], k: int = 10) -> list[tuple[int, int]]:
        cands = sorted(valid.keys(), key=lambda key: math.hypot(valid[key][0] - pt[0], valid[key][1] - pt[1]))
        out = []
        for key in cands[:60]:
            if segment_allowed(pt, valid[key], wmap):
                out.append(key)
                if len(out) >= k:
                    break
        return out

    start_nbrs = nearest_visible(a)
    goal_nbrs = set(nearest_visible(b))
    if not start_nbrs or not goal_nbrs:
        return None

    pq: list[tuple[float, float, tuple[int, int]]] = [(math.hypot(b[0] - a[0], b[1] - a[1]), 0.0, start_id)]
    best_g: dict[tuple[int, int], float] = {start_id: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    found = False
    while pq:
        _, g, u = heapq.heappop(pq)
        if u == goal_id:
            found = True
            break
        if g > best_g.get(u, 1e18) + 1e-6:
            continue
        ux, uy = coords[u]
        if u == start_id:
            nbrs = start_nbrs
        else:
            nbrs = []
            if u in goal_nbrs:
                nbrs.append(goal_id)
            for dx, dy in dirs:
                v = (u[0] + dx, u[1] + dy)
                if v in valid and segment_allowed((ux, uy), valid[v], wmap):
                    nbrs.append(v)
        for v in nbrs:
            vx, vy = coords[v]
            ng = g + math.hypot(vx - ux, vy - uy)
            if ng < best_g.get(v, 1e18):
                best_g[v] = ng
                parent[v] = u
                h = math.hypot(b[0] - vx, b[1] - vy)
                heapq.heappush(pq, (ng + h, ng, v))

    if not found:
        return None
    path = []
    cur = goal_id
    while cur != start_id:
        path.append(coords[cur])
        cur = parent[cur]
    path.append(a)
    path.reverse()
    pulled = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not segment_allowed(path[i], path[j], wmap):
            j -= 1
        pulled.append(path[j])
        i = j
    return pulled


def route_around_boundary(wmap, a: tuple[float, float], b: tuple[float, float], upm: float) -> list[tuple[float, float]]:
    """Find a short sequence of strictly allowed segments from a to b using multi-scale local grid A*."""
    a = (round(a[0], 1), round(a[1], 1))
    b = (round(b[0], 1), round(b[1], 1))
    if segment_allowed(a, b, wmap):
        return [a, b]
    for step_m, margin_m in [(18.0, 220.0), (40.0, 450.0), (75.0, 1100.0)]:
        res = _astar_around(wmap, a, b, step_m * upm, margin_m * upm)
        if res is not None:
            return res
    # If b is trapped in a narrow boundary pinch, pull b slightly toward a (up to 45m) while still covering b within 78m
    for frac in (0.1, 0.2, 0.3, 0.45):
        bx = round(b[0] + (a[0] - b[0]) * frac, 1)
        by = round(b[1] + (a[1] - b[1]) * frac, 1)
        if math.hypot(bx - b[0], by - b[1]) <= 60.0 * upm and segment_allowed((bx, by), (bx, by), wmap):
            if segment_allowed(a, (bx, by), wmap):
                return [a, (bx, by)]
            res = _astar_around(wmap, a, (bx, by), 25.0 * upm, 400.0 * upm)
            if res is not None:
                return res
    print(f"  WARN: could not route around boundary between {a} and {b}")
    return [a, b]


def repair_invalid_segments(wmap, poly: list[tuple[float, float]], upm: float) -> list[tuple[float, float]]:
    if len(poly) < 2:
        return poly
    out = [poly[0]]
    for i in range(len(poly) - 1):
        seg = route_around_boundary(wmap, out[-1], poly[i + 1], upm)
        out.extend(seg[1:])
    return out


def solve_open_tsp(
    wmap,
    tp_xy: tuple[float, float],
    centers: list[tuple[float, float]],
    tp_heading_deg: float | None,
    upm: float,
) -> list[tuple[float, float]]:
    """Open-path TSP starting at tp_xy with 2-opt refinement, boundary penalty, and TP landing heading preference."""
    if not centers:
        return [tp_xy]
    if len(centers) == 1:
        return [tp_xy, centers[0]]

    nodes = [tp_xy] + list(centers)
    n_all = len(nodes)
    dist_mat = [[0.0] * n_all for _ in range(n_all)]
    for i in range(n_all):
        for j in range(i + 1, n_all):
            d = math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1])
            if not segment_allowed(nodes[i], nodes[j], wmap):
                d += 2500.0 * upm
            dist_mat[i][j] = dist_mat[j][i] = d

    def heading_penalty_u(first_idx: int) -> float:
        if tp_heading_deg is None:
            return 0.0
        first_pt = nodes[first_idx]
        h = leg_heading_deg(tp_xy[0], tp_xy[1], first_pt[0], first_pt[1])
        diff = angle_diff_deg(h, tp_heading_deg)
        if diff <= 70.0:
            return 0.0
        return ((diff - 70.0) / 110.0) * 90.0 * upm

    def turn_penalty_u(a_idx: int, b_idx: int, c_idx: int) -> float:
        ax, ay = nodes[a_idx]
        bx, by = nodes[b_idx]
        cx, cy = nodes[c_idx]
        v1x, v1y = bx - ax, by - ay
        v2x, v2y = cx - bx, cy - by
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-3 or l2 < 1e-3:
            return 0.0
        cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
        turn_deg = math.degrees(math.acos(cos_a))  # 0 = straight, 90 = right angle, 180 = U-turn
        if turn_deg <= 80.0:
            return 0.0
        # Strongly discourage >90 deg sharp/hairpin turns
        return ((turn_deg - 80.0) / 100.0) ** 1.5 * 260.0 * upm

    def path_cost(order: list[int]) -> float:
        cost = dist_mat[0][order[0]] + heading_penalty_u(order[0])
        prev = 0
        for i in range(len(order) - 1):
            cost += dist_mat[order[i]][order[i + 1]]
            cost += turn_penalty_u(prev, order[i], order[i + 1])
            prev = order[i]
        return cost

    best_order: list[int] | None = None
    best_cost = 1e18
    idxs = list(range(1, n_all))
    for start_pos in range(len(idxs)):
        rem = list(idxs)
        cur = rem.pop(start_pos)
        order = [cur]
        while rem:
            nxt_i = min(range(len(rem)), key=lambda k: dist_mat[cur][rem[k]])
            cur = rem.pop(nxt_i)
            order.append(cur)
        improved = True
        while improved:
            improved = False
            cur_c = path_cost(order)
            n = len(order)
            for i in range(n - 1):
                for j in range(i + 1, n):
                    cand = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                    c = path_cost(cand)
                    if c + 1e-3 < cur_c:
                        order = cand
                        cur_c = c
                        improved = True
                        break
                if improved:
                    break
        c_fin = path_cost(order)
        if c_fin < best_cost:
            best_cost = c_fin
            best_order = order

    return [tp_xy] + [nodes[i] for i in (best_order or idxs)]


def get_upm(map_id: str) -> float:
    pp_path = DATA_ROOT / f'assets/map/patrol_points_{map_id}.json'
    if pp_path.is_file():
        pp = json.loads(pp_path.read_text(encoding='utf-8'))
        if pp.get('units_per_meter'):
            return float(pp['units_per_meter'])
    return 3.2768


def prune_polyline(
    wmap,
    pts: list[tuple[float, float]],
    targets: list[dict],
    corridor_u: float,
    max_leg_u: float,
) -> list[tuple[float, float]]:
    """Iteratively remove intermediate waypoints if all targets stay within corridor_u."""
    pts = list(pts)
    changed = True
    while changed and len(pts) > 2:
        changed = False
        for i in range(1, len(pts) - 1):
            # Don't create overly long legs or cross forbidden boundary
            if math.hypot(pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]) > max_leg_u:
                continue
            if not segment_allowed(pts[i - 1], pts[i + 1], wmap):
                continue
            cand = pts[:i] + pts[i + 1:]
            if all(pt_poly_dist(t['x'], t['y'], cand) <= corridor_u for t in targets):
                pts = cand
                changed = True
                break
        # Also check if the last waypoint can be trimmed
        if not changed and len(pts) > 2:
            cand = pts[:-1]
            if all(pt_poly_dist(t['x'], t['y'], cand) <= corridor_u for t in targets):
                pts = cand
                changed = True
    return pts


def smooth_ramp_dist_m(signed_sec: float) -> float:
    horiz = 7.64 if signed_sec >= 0 else 6.70
    return max(1.0, abs(signed_sec) * horiz)


def compute_altitude_waypoints(
    route_id: str,
    tp_name: str,
    pts: list[tuple[float, float]],
    field,
    upm: float,
) -> tuple[list[dict], list[float]]:
    """Unified 380-frame calibrated altitude planner — 100% identical to frontend suggestRouteAltitudes.

    Checks exact 6m ramp clearance along every leg so smooth climbs/descents NEVER cut through hills!
    """
    wps: list[dict] = []
    wp_zs: list[float] = []
    if field is not None:
        g0 = sample_elevation(field, pts[0][0], pts[0][1])
        cur_z = (g0 if g0 is not None else 0.0) + TAKEOFF_BASE_AGL
    else:
        cur_z = TAKEOFF_BASE_AGL

    def leg_profile(ax: float, ay: float, bx: float, by: float):
        dist_m = math.hypot(bx - ax, by - ay) / upm
        steps = max(4, math.ceil(dist_m / 6.0))
        lpts = []
        max_g = -1e9
        for s in range(steps + 1):
            t = s / steps
            g = sample_elevation(field, ax + (bx - ax) * t, ay + (by - ay) * t)
            gv = g if g is not None else 0.0
            lpts.append((dist_m * t, gv))
            if gv > max_g:
                max_g = gv
        return dist_m, lpts, max_g

    def smooth_clears_leg(dist_m: float, lpts: list[tuple[float, float]], start_z: float, signed_sec: float, is_takeoff: bool = False) -> bool:
        ramp_m = smooth_ramp_dist_m(signed_sec)
        if ramp_m > dist_m * 0.92:
            return False
        end_z = start_z + vertical_delta_m(signed_sec, mode='smooth')
        for d, g in lpts:
            frac = min(1.0, d / ramp_m) if ramp_m > 0 else 1.0
            f_alt = start_z + (end_z - start_z) * frac
            min_req = (3.0 + 11.0 * min(1.0, d / 25.0)) if is_takeoff else 14.0
            if f_alt < g + min_req:
                return False
        return True

    for idx, (x, y) in enumerate(pts):
        wp_zs.append(cur_z)
        wp: dict = {
            'id': f'{route_id}-w{idx}',
            'x': round(x, 1),
            'y': round(y, 1),
            'name': f'TP 起点 · {tp_name}' if idx == 0 else f'快扫点 {idx}',
            'must_reach': False,
            'altitude_seconds': 0.0,
        }
        if field is not None and idx < len(pts) - 1:
            nx, ny = pts[idx + 1]
            dist_m, lpts, max_g = leg_profile(x, y, nx, ny)
            nxt_g = sample_elevation(field, nx, ny)
            if nxt_g is not None:
                target = max(nxt_g + 32.0, max_g + 16.0)
                dz = target - cur_z
                if idx == 0:
                    if dz > 2.0:
                        sec_sm = round(min(15.0, vertical_seconds_for_delta(dz, 'smooth')), 1)
                        if sec_sm <= 15.0 and smooth_clears_leg(dist_m, lpts, cur_z, sec_sm, is_takeoff=True):
                            wp['altitude_seconds'] = sec_sm
                            wp['altitude_mode'] = 'smooth'
                            cur_z += vertical_delta_m(sec_sm, 'smooth')
                        else:
                            sec_st = round(min(15.0, vertical_seconds_for_delta(dz, 'stop')), 1)
                            wp['altitude_seconds'] = sec_st
                            wp['altitude_mode'] = 'stop'
                            cur_z += vertical_delta_m(sec_st, 'stop')
                elif dz >= 4.0:
                    sec_sm = round(min(15.0, vertical_seconds_for_delta(dz, 'smooth')), 1)
                    if sec_sm <= 15.0 and smooth_clears_leg(dist_m, lpts, cur_z, sec_sm):
                        wp['altitude_seconds'] = sec_sm
                        wp['altitude_mode'] = 'smooth'
                        cur_z += vertical_delta_m(sec_sm, 'smooth')
                    else:
                        sec_st = round(min(15.0, vertical_seconds_for_delta(dz, 'stop')), 1)
                        wp['altitude_seconds'] = sec_st
                        wp['altitude_mode'] = 'stop'
                        cur_z += vertical_delta_m(sec_st, 'stop')
                else:
                    # Anti-yo-yo lookahead: don't descend into a dip if the very next leg climbs right back up
                    # unless staying high would exceed 60m AGL at the destination!
                    next_climbs = False
                    if idx + 2 < len(pts):
                        nnx, nny = pts[idx + 2]
                        _, _, nxt_max_g = leg_profile(nx, ny, nnx, nny)
                        n2_g = sample_elevation(field, nnx, nny) or nxt_g
                        next_target = max(n2_g + 32.0, nxt_max_g + 16.0)
                        if next_target > cur_z - 14.0 and (cur_z - nxt_g) <= 60.0:
                            next_climbs = True
                    desc_target = nxt_g + 32.0
                    desc_dz = desc_target - cur_z
                    if not next_climbs and desc_dz <= -8.0:
                        max_sec = min(15.0, abs(vertical_seconds_for_delta(desc_dz, 'smooth')))
                        if smooth_clears_leg(dist_m, lpts, cur_z, -max_sec):
                            best_safe = max_sec
                        else:
                            lo, hi = 0.0, max_sec
                            for _ in range(10):
                                mid = 0.5 * (lo + hi)
                                if smooth_clears_leg(dist_m, lpts, cur_z, -mid):
                                    lo = mid
                                else:
                                    hi = mid
                            best_safe = lo
                        sec_sm = round(best_safe, 1)
                        if sec_sm >= 0.5 and abs(vertical_delta_m(-sec_sm, 'smooth')) >= 4.0:
                            wp['altitude_seconds'] = -sec_sm
                            wp['altitude_mode'] = 'smooth'
                            cur_z = max(nxt_g + 14.0, cur_z + vertical_delta_m(-sec_sm, 'smooth'))
        wps.append(wp)
    return wps, wp_zs


def target_3d_covered(t: dict, poly: list[tuple[float, float]], wp_zs: list[float], field, upm: float, r3d_m: float = 94.0) -> bool:
    """Check if target t is within 3D Euclidean distance r3d_m of the 3D flight polyline."""
    tz = sample_elevation(field, t['x'], t['y']) if field is not None else 0.0
    if tz is None:
        tz = 0.0
    r2 = r3d_m * r3d_m
    for i in range(len(poly) - 1):
        ax, ay = poly[i]
        bx, by = poly[i + 1]
        az = wp_zs[min(i, len(wp_zs) - 1)]
        bz = wp_zs[min(i + 1, len(wp_zs) - 1)]
        leg_m = math.hypot(bx - ax, by - ay) / upm
        n_samp = max(2, int(leg_m / 18.0))
        for s in range(n_samp + 1):
            f = s / n_samp
            sx = ax + (bx - ax) * f
            sy = ay + (by - ay) * f
            sz = az + (bz - az) * f
            dx = (t['x'] - sx) / upm
            dy = (t['y'] - sy) / upm
            if dx * dx + dy * dy > r2:
                continue
            dz = tz - sz
            if dx * dx + dy * dy + dz * dz <= r2:
                return True
    return False


def clean_tp_name(raw_name: str) -> str:
    s = str(raw_name or '').strip()
    for suffix in ('·简易节点', '·星脉节点', '·传送点', '简易节点', '星脉节点'):
        s = s.replace(suffix, '')
    s = s.replace('·', '').strip()
    return s or '未命名'


TP_OVERHEAD_M = 200.0      # ~22s TP + load + mount + climb equivalent flight distance (m)
MAX_MERGED_ROUTE_M = 2300.0  # keep individual routes under ~4 min so they stay comfortable


def pull_corners_inward(
    wmap,
    poly: list[tuple[float, float]],
    cluster: list[dict],
    corridor_u: float,
    corner_safe_u: float,
    upm: float,
) -> list[tuple[float, float]]:
    """Pull corner/leaf waypoints inward so we don't overshoot into corners or hug walls,
    while keeping corner targets safely within corner_safe_u (~55m, even without 123 pulse)
    and all cluster targets within corridor_u (78m).
    """
    pts = list(poly)
    if len(pts) < 3:
        return pts
    step_u = 12.0 * upm
    for _round in range(5):
        moved = False
        for i in range(1, len(pts)):
            if i < len(pts) - 1:
                tx = 0.5 * (pts[i - 1][0] + pts[i + 1][0])
                ty = 0.5 * (pts[i - 1][1] + pts[i + 1][1])
            else:
                tx, ty = pts[i - 1]
            dx, dy = tx - pts[i][0], ty - pts[i][1]
            dist = math.hypot(dx, dy)
            if dist < step_u:
                continue
            cand_pt = (round(pts[i][0] + (dx / dist) * step_u, 1), round(pts[i][1] + (dy / dist) * step_u, 1))
            if not segment_allowed(pts[i - 1], cand_pt, wmap):
                continue
            if i < len(pts) - 1 and not segment_allowed(cand_pt, pts[i + 1], wmap):
                continue
            cand_poly = pts[:i] + [cand_pt] + pts[i + 1:]
            # Keep every target covered within corridor_u, AND any target near this corner within corner_safe_u (~55m)
            ok = True
            for t in cluster:
                d_new = pt_poly_dist(t['x'], t['y'], cand_poly)
                if d_new > corridor_u:
                    ok = False
                    break
                if math.hypot(t['x'] - pts[i][0], t['y'] - pts[i][1]) <= corner_safe_u and d_new > corner_safe_u:
                    ok = False
                    break
            if ok:
                pts[i] = cand_pt
                moved = True
        if not moved:
            break
    return pts


def build_cluster_polyline(
    wmap,
    map_id: str,
    tp_xy: tuple[float, float],
    cluster: list[dict],
    disk_u: float,
    corridor_u: float,
    max_leg_u: float,
    upm: float,
) -> tuple[list[tuple[float, float]], float]:
    sample = tp_sample(map_id, tp_xy)
    tp_heading = float(sample['heading_deg']) if sample and sample.get('heading_deg') is not None else None
    centers = greedy_disk_cover(wmap, cluster, tp_xy, disk_u)
    poly = solve_open_tsp(wmap, tp_xy, centers, tp_heading, upm)
    poly = repair_invalid_segments(wmap, poly, upm)
    poly = prune_polyline(wmap, poly, cluster, corridor_u, max_leg_u)
    poly = pull_corners_inward(wmap, poly, cluster, corridor_u, 55.0 * upm, upm)
    for t in cluster:
        if pt_poly_dist(t['x'], t['y'], poly) > corridor_u:
            best_k = len(poly)
            best_inc = 1e18
            for k in range(1, len(poly) + 1):
                prev_p = poly[k - 1]
                if k < len(poly):
                    nxt_p = poly[k]
                    inc = (
                        math.hypot(t['x'] - prev_p[0], t['y'] - prev_p[1])
                        + math.hypot(nxt_p[0] - t['x'], nxt_p[1] - t['y'])
                        - math.hypot(nxt_p[0] - prev_p[0], nxt_p[1] - prev_p[1])
                    )
                else:
                    inc = math.hypot(t['x'] - prev_p[0], t['y'] - prev_p[1])
                if inc < best_inc:
                    best_inc = inc
                    best_k = k
            poly.insert(best_k, (t['x'], t['y']))
    poly = repair_invalid_segments(wmap, poly, upm)
    if len(poly) < 2:
        rad = math.radians(tp_heading if tp_heading is not None else 0.0)
        poly.append((tp_xy[0] + math.sin(rad) * 35.0 * upm, tp_xy[1] + math.cos(rad) * 35.0 * upm))
    dist_m = sum(math.hypot(poly[j + 1][0] - poly[j][0], poly[j + 1][1] - poly[j][1]) for j in range(len(poly) - 1)) / upm
    return poly, dist_m


def plan_map(map_id: str, prefix: str) -> tuple[dict[str, dict], dict]:
    wmap = load_map(DATA_ROOT / f'assets/map/{map_id}.json')
    upm = get_upm(map_id)
    corridor_u = PLAN_RADIUS_M * upm
    disk_u = DISK_RADIUS_M * upm
    max_leg_u = MAX_LEG_M * upm
    field = load_elevation_field(DATA_ROOT, map_id)
    targets = load_all_targets(map_id, upm)

    # Filter out targets strictly outside map boundary (if any)
    targets = [t for t in targets if segment_allowed((t['x'], t['y']), (t['x'], t['y']), wmap)]

    # Combine normal teleports + teleportable Red/Blue Bosses (wmap.bosses) strictly inside legal boundary
    tp_pool: list[dict] = []
    for tp in list(wmap.teleports) + list(wmap.bosses):
        tx, ty = round(float(tp['x']), 1), round(float(tp['y']), 1)
        if segment_allowed((tx, ty), (tx, ty), wmap):
            tp_pool.append({'x': tx, 'y': ty, 'name': clean_tp_name(tp.get('name', ''))})

    # Initial Voronoi assignment of targets to nearest legal TP/Boss
    tp_clusters: dict[int, list[dict]] = {i: [] for i in range(len(tp_pool))}
    for t in targets:
        best_i = min(
            range(len(tp_pool)),
            key=lambda i: math.hypot(t['x'] - tp_pool[i]['x'], t['y'] - tp_pool[i]['y']),
        )
        tp_clusters[best_i].append(t)

    # Build initial per-TP routes and greedily merge any pair where merging beats TP overhead
    units_list: list[dict] = []
    for i, lst in tp_clusters.items():
        if not lst:
            continue
        tp = tp_pool[i]
        tp_xy = (float(tp['x']), float(tp['y']))
        poly, dist_m = build_cluster_polyline(wmap, map_id, tp_xy, lst, disk_u, corridor_u, max_leg_u, upm)
        units_list.append({
            'tp': tp,
            'tp_xy': tp_xy,
            'cluster': list(lst),
            'poly': poly,
            'dist_m': dist_m,
        })

    # Fast TP-cost-aware greedy route merging: absorb short/stub routes into nearest neighbor when flying beats TP
    merged_any = True
    while merged_any and len(units_list) > 1:
        merged_any = False
        best_saving = 0.0
        best_pair: tuple[int, int, int] | None = None  # (i, j, host_is_u1: 1 or 0)
        for i in range(len(units_list)):
            for j in range(i + 1, len(units_list)):
                u1, u2 = units_list[i], units_list[j]
                if u1['dist_m'] + u2['dist_m'] > MAX_MERGED_ROUTE_M + 250.0:
                    continue
                # Only consider pairs where at least one route is short (< 1050m or <= 6 wps)
                if min(u1['dist_m'], u2['dist_m']) > 1050.0 and min(len(u1['poly']), len(u2['poly'])) > 6:
                    continue
                # Fast bridge estimate: tail of host to nearest non-TP point of guest
                for host_is_1, (host, guest) in ((1, (u1, u2)), (0, (u2, u1))):
                    tail = host['poly'][-1]
                    g_pts = guest['poly'][1:] if len(guest['poly']) > 1 else guest['poly']
                    bridge_m = min(math.hypot(tail[0] - p[0], tail[1] - p[1]) for p in g_pts) / upm
                    if bridge_m > 380.0:
                        continue
                    est_merged = host['dist_m'] + guest['dist_m'] + bridge_m - (
                        math.hypot(guest['poly'][1][0] - guest['poly'][0][0], guest['poly'][1][1] - guest['poly'][0][1]) / upm
                        if len(guest['poly']) > 1 else 0.0
                    )
                    if est_merged > MAX_MERGED_ROUTE_M:
                        continue
                    stub_bonus = 120.0 if (len(guest['poly']) <= 3 or guest['dist_m'] < 500.0) else 0.0
                    saving = (u1['dist_m'] + u2['dist_m'] + TP_OVERHEAD_M + stub_bonus) - est_merged
                    if saving > best_saving:
                        best_saving = saving
                        best_pair = (i, j, host_is_1)
        if best_pair is not None:
            i, j, host_is_1 = best_pair
            u1, u2 = units_list[i], units_list[j]
            host = u1 if host_is_1 else u2
            comb_cluster = u1['cluster'] + u2['cluster']
            m_poly, m_dist = build_cluster_polyline(
                wmap, map_id, host['tp_xy'], comb_cluster, disk_u, corridor_u, max_leg_u, upm
            )
            units_list[i] = {
                'tp': host['tp'],
                'tp_xy': host['tp_xy'],
                'cluster': comb_cluster,
                'poly': m_poly,
                'dist_m': m_dist,
            }
            units_list.pop(j)
            merged_any = True

    # Sort final routes spatially (north-to-south, west-to-east)
    units_list.sort(key=lambda u: (-u['tp_xy'][1], u['tp_xy'][0]))

    routes: dict[str, dict] = {}
    all_polylines: list[tuple[list[tuple[float, float]], list[float]]] = []
    total_dist_m = 0.0
    globally_covered: set[int] = set()
    seq = 0

    for u in units_list:
        tp_xy = u['tp_xy']
        tp_name = str(u['tp']['name'])
        # Drop border targets already covered in 3D by previously planned routes
        cluster = [t for t in u['cluster'] if id(t) not in globally_covered]
        if not cluster:
            continue
        seq += 1
        poly, _ = build_cluster_polyline(wmap, map_id, tp_xy, cluster, disk_u, corridor_u, max_leg_u, upm)

        rid = f'{prefix}-{seq:03d}'
        wps, wp_zs = compute_altitude_waypoints(rid, tp_name, poly, field, upm)

        # True 3D sphere coverage verification: insert waypoint over any cliff/valley target > 94m in 3D
        for _pass in range(2):
            missed_3d = [t for t in cluster if not target_3d_covered(t, poly, wp_zs, field, upm, r3d_m=94.0)]
            if not missed_3d:
                break
            for t in missed_3d:
                if target_3d_covered(t, poly, wp_zs, field, upm, r3d_m=94.0):
                    continue
                best_k = len(poly)
                best_inc = 1e18
                for k in range(1, len(poly) + 1):
                    prev_p = poly[k - 1]
                    if k < len(poly):
                        nxt_p = poly[k]
                        inc = (
                            math.hypot(t['x'] - prev_p[0], t['y'] - prev_p[1])
                            + math.hypot(nxt_p[0] - t['x'], nxt_p[1] - t['y'])
                            - math.hypot(nxt_p[0] - prev_p[0], nxt_p[1] - prev_p[1])
                        )
                    else:
                        inc = math.hypot(t['x'] - prev_p[0], t['y'] - prev_p[1])
                    if inc < best_inc:
                        best_inc = inc
                        best_k = k
                poly.insert(best_k, (round(t['x'], 1), round(t['y'], 1)))
            poly = repair_invalid_segments(wmap, poly, upm)
            wps, wp_zs = compute_altitude_waypoints(rid, tp_name, poly, field, upm)

        route = {
            'id': rid,
            'name': f'{seq:03d} {tp_name}',
            'waypoints': wps,
        }
        validate_route(route, wmap)
        routes[rid] = route
        all_polylines.append((poly, wp_zs))
        r_dist = sum(math.hypot(poly[j + 1][0] - poly[j][0], poly[j + 1][1] - poly[j][1]) for j in range(len(poly) - 1)) / upm
        total_dist_m += r_dist
        print(f"    {route['name']}: {len(wps)} wps, {r_dist:.0f} m")

        for t in targets:
            if id(t) in globally_covered:
                continue
            if pt_poly_dist(t['x'], t['y'], poly) <= corridor_u and target_3d_covered(t, poly, wp_zs, field, upm, r3d_m=94.0):
                globally_covered.add(id(t))

    # Verify global 2D & 3D coverage by kind
    cov_by_kind = {'kibo': [0, 0], 'boss': [0, 0], 'egg': [0, 0]}
    cov3d_by_kind = {'kibo': [0, 0], 'boss': [0, 0], 'egg': [0, 0]}
    for t in targets:
        k = t['kind']
        cov_by_kind[k][1] += 1
        cov3d_by_kind[k][1] += 1
        d = min(pt_poly_dist(t['x'], t['y'], p) for p, _ in all_polylines)
        if d <= corridor_u + 1e-6:
            cov_by_kind[k][0] += 1
        if any(target_3d_covered(t, p, zs, field, upm, r3d_m=94.0) for p, zs in all_polylines):
            cov3d_by_kind[k][0] += 1

    stats = {
        'map_id': map_id,
        'routes': len(routes),
        'waypoints': sum(len(r['waypoints']) for r in routes.values()),
        'total_dist_m': round(total_dist_m, 1),
        'coverage': cov_by_kind,
        'coverage_3d': cov3d_by_kind,
    }
    return routes, stats


def main() -> None:
    rp = DATA_ROOT / 'special_kibo_outputs/patrol_routes.json'
    store = json.loads(rp.read_text(encoding='utf-8'))

    for map_id, prefix in [('felis', 'qs-felis'), ('sprout_valley', 'qs-sv')]:
        wmap = load_map(DATA_ROOT / f'assets/map/{map_id}.json')
        existing = store['maps'].setdefault(map_id, {}).setdefault('routes', {})

        # Measure classic 45m patrol routes for comparison
        old_cnt = 0
        old_dist_m = 0.0
        upm = get_upm(map_id)
        for rid, r in existing.items():
            if rid.startswith('qs-') or rid.startswith('v77-') or r.get('purpose') == 'gather' or r.get('input_track'):
                continue
            old_cnt += 1
            wps = r.get('waypoints', [])
            for i in range(len(wps) - 1):
                old_dist_m += math.hypot(wps[i + 1]['x'] - wps[i]['x'], wps[i + 1]['y'] - wps[i]['y']) / upm

        # Remove old qs-* and temporary v77-test-* before writing fresh qs-* set
        for rid in list(existing.keys()):
            if rid.startswith('qs-') or rid.startswith('v77-test-'):
                del existing[rid]

        qs_routes, stats = plan_map(map_id, prefix)
        # Insert qs-* routes at the front of the map's route dict for clean default ordering
        merged = dict(qs_routes)
        merged.update(existing)
        store['maps'][map_id]['routes'] = merged

        pct = (1.0 - stats['total_dist_m'] / old_dist_m) * 100.0 if old_dist_m > 0 else 0.0
        print(f"=== {map_id} ===")
        print(f"  Classic 45m: {old_cnt} routes, {old_dist_m:.0f} m")
        print(f"  QuickScan 78m: {stats['routes']} routes, {stats['waypoints']} wps, {stats['total_dist_m']:.0f} m (saved {pct:.1f}%)")
        print(f"  Coverage @78m 2D: kibo={stats['coverage']['kibo']}, boss={stats['coverage']['boss']}, egg={stats['coverage']['egg']}")
        print(f"  Coverage @94m 3D: kibo={stats['coverage_3d']['kibo']}, boss={stats['coverage_3d']['boss']}, egg={stats['coverage_3d']['egg']}")

    rp.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding='utf-8')

    # Final validation via list_routes
    for map_id in ('felis', 'sprout_valley'):
        wmap = load_map(DATA_ROOT / f'assets/map/{map_id}.json')
        loaded = list_routes(wmap, rp)
        rlist = loaded.get('routes', []) if isinstance(loaded, dict) else loaded
        qs_loaded = [r for r in rlist if isinstance(r, dict) and str(r.get('id', '')).startswith('qs-')]
        print(f"Validated {map_id}: total={len(rlist)}, qs={len(qs_loaded)}")


if __name__ == '__main__':
    main()
