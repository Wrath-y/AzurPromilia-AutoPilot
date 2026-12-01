"""Offline regional drafts from exact spawn coordinates; never execution evidence."""
from __future__ import annotations

import json
import math
from pathlib import Path

from src.map.daily_patrol import map_identity, segment_allowed, SCAN_RADIUS_METERS
from src.map.patrol_routes import validate_route


def landmark_tp_names(world_map, *, tolerance=2.0):
    """TP/Boss 的玩家可见真实地名，按坐标对齐巡点采集源数据。

    底图 JSON 的 teleport.name 多为通用名（简易星脉/星脉节点），而
    ``assets/map/patrol_points_<map>.json`` 的 excluded[].source 带真实地标
    标题（如 融冬湖·星脉节点 / 丰饶谷地）。文件缺失或字段异常时返回空表
    （调用方退回通用名），绝不因素材缺失抛错。
    """
    try:
        directory = world_map.source_path.parent if world_map.source_path else Path(__file__).resolve().parents[2] / 'assets/map'
        path = directory / f'patrol_points_{map_identity(world_map)}.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        sources = []
        for entry in data.get('excluded', []):
            source = entry.get('source') or {}
            point, title = source.get('point'), source.get('title')
            if not title or not isinstance(point, dict):
                continue
            sources.append((float(point['x']), float(point['y']), str(title)))
    except (OSError, ValueError, TypeError, KeyError):
        return {}

    def name_at(x, y):
        best, best_d = None, float(tolerance)
        for sx, sy, title in sources:
            d = math.hypot(sx - x, sy - y)
            if d <= best_d:
                best, best_d = title, d
        return best

    out = {}
    for tp in [*world_map.teleports, *world_map.bosses]:
        label = name_at(float(tp['x']), float(tp['y']))
        if label:
            out[(round(float(tp['x']), 2), round(float(tp['y']), 2))] = label
    return out


def _tp_label(tp, tp_names):
    """起点显示名：优先真实地标名，退回通用名+坐标（重名星脉靠坐标区分）。"""
    real = tp_names.get((round(float(tp['x']), 2), round(float(tp['y']), 2)))
    if real:
        return real
    generic = str(tp.get('name') or 'TP')
    return f"{generic} ({tp['x']:g},{tp['y']:g})" if generic in ('简易星脉', '星脉节点') else generic


def _snap_bearing(bearing_rad):
    """Quantize a bearing to the nearest 45-degree sector (user-requested motion)."""
    step = math.pi / 4
    return round(bearing_rad / step) * step


def _forty_five_detour(current, target, world_map, max_leg, units_per_meter=3.2768):
    """Polyline of 45-degree-sector legs from current to target, or None.

    First leg follows the target bearing snapped to the nearest 45-degree
    sector; the second closes the remaining gap (also snapped). Every vertex
    must satisfy boundary/hole containment when a world_map is supplied.
    A mid vertex within the 45m discovery scan circle of either endpoint is
    skipped: the capsule sweep along the direct leg already scans it, so an
    extra near-duplicate turn point only adds direction changes.
    Returns [] when one snapped leg already reaches the target; None when no
    two-leg 45-degree walk exists within the budget.
    """
    dx, dy = target[0]-current[0], target[1]-current[1]
    if math.hypot(dx, dy) <= 1e-9:
        return []
    def reachable(a, b):
        return world_map is None or segment_allowed(a, b, world_map)
    bearing = math.atan2(dy, dx)
    scan_circle = SCAN_RADIUS_METERS*units_per_meter
    for snap in (_snap_bearing(bearing), _snap_bearing(bearing + math.pi/8) - math.pi/8):
        ax, ay = math.cos(snap), math.sin(snap)
        along = max(0., dx*ax + dy*ay)
        if along <= 1e-9 or along > max_leg:
            continue
        mid = (current[0] + ax*along, current[1] + ay*along)
        rem = (target[0]-mid[0], target[1]-mid[1])
        if math.hypot(*rem) > max_leg:
            continue
        if math.hypot(*rem) <= 1e-9:
            return []
        if math.dist(current, mid) <= scan_circle or math.dist(mid, target) <= scan_circle:
            # 转向点落在端点 45m 扫描圆内：跳过该顶点（覆盖胶囊沿直达腿
            # 已扫描它），直达目标；下一段会重新对齐 45° 扇区。
            if reachable(current, target):
                return [target]
            continue
        if not reachable(current, mid):
            continue
        if not reachable(mid, target):
            continue
        return [mid, target]
    return None





def _cluster_and_order(points, *, k, units_per_meter, max_leg):
    """两阶段规划：空间分簇（k-means）→ 簇内最近邻 + 2-opt 优化。

    相比贪心最近邻：总长接近，但每条路线空间紧凑、簇内刷新点密度均匀，
    末尾不会出现长直线夹稀疏点（用户实测反馈的痛点）。
    """
    import random
    if len(points) <= k:
        return [list(points)]
    rng = random.Random(42)
    pts = [(float(p.position[0]), float(p.position[1]), p) for p in points]
    centers = rng.sample([(x, y) for x, y, _ in pts], min(k, len(pts)))
    assign = {i: [] for i in range(len(centers))}
    for _ in range(50):
        assign = {i: [] for i in range(len(centers))}
        for x, y, p in pts:
            ci = min(range(len(centers)), key=lambda c: math.hypot(x-centers[c][0], y-centers[c][1]))
            assign[ci].append((x, y, p))
        moved = False
        for c in range(len(centers)):
            if assign[c]:
                nx = sum(x for x, _, _ in assign[c]) / len(assign[c])
                ny = sum(y for _, y, _ in assign[c]) / len(assign[c])
                if (nx, ny) != centers[c]:
                    centers[c] = (nx, ny)
                    moved = True
        if not moved:
            break
    clusters = []
    for c in range(len(centers)):
        seq = assign[c]
        if not seq:
            continue
        cur = min(seq, key=lambda v: math.hypot(v[0]-centers[c][0], v[1]-centers[c][1]))
        rest = [v for v in seq if v is not cur]
        ordered = [cur]
        while rest:
            nxt = min(rest, key=lambda v: math.hypot(
                v[0]-ordered[-1][0], v[1]-ordered[-1][1]))
            ordered.append(nxt)
            rest.remove(nxt)
        improved = True
        while improved:
            improved = False
            for i in range(1, len(ordered)-2):
                for j in range(i+1, len(ordered)-1):
                    a, b = ordered[i-1], ordered[i]
                    c2, d2 = ordered[j], ordered[j+1]
                    if (math.hypot(a[0]-c2[0], a[1]-c2[1]) + math.hypot(b[0]-d2[0], b[1]-d2[1]) <
                            math.hypot(a[0]-b[0], a[1]-b[1]) + math.hypot(c2[0]-d2[0], c2[1]-d2[1]) - 1):
                        ordered[i:j+1] = reversed(ordered[i:j+1])
                        improved = True
        clusters.append([v[2] for v in ordered])
    return clusters


def generate_drafts(world_map, points, *, units_per_meter=3.2768, radius_m=SCAN_RADIUS_METERS,
                    max_waypoints=16, max_routes=100, forty_five=False, cluster_mode=False,
                    tp_names=None):
    """Bounded TP-rooted greedy walks, with explicit per-ID coverage/deferred IDs.

    Only boundary-authorized catalogue teleports/bosses are used. Coverage is a
    geometric possibility, not a visit or terrain accessibility assertion.
    Stations are original points, never centroids. Split routes restart at a TP.
    With ``forty_five`` every leg is snapped to a 45-degree sector (single or
    paired WASD keys), inserting detour vertices when a straight bearing is not
    sector-aligned; the 45m discovery radius tolerates the longer path. A turn
    vertex within 45m of the current position or the target is skipped (scan
    circle already covers it), merging near-duplicate bends.
    ``tp_names``：可选 {(x, y): 真实地标名}；缺省自动从巡点源数据解析。
    """
    if not math.isfinite(units_per_meter) or units_per_meter <= 0:
        raise ValueError('units_per_meter 无效')
    tp_names = dict(tp_names) if tp_names else landmark_tp_names(world_map)
    radius = radius_m * units_per_meter
    leg = 500 * units_per_meter
    region = 1800 * units_per_meter
    remaining = {p.point_id: p for p in points}
    if cluster_mode:
        # 两阶段：分簇→簇内优化。每簇一条路线（不再受 max_waypoints 限制，
        # 簇大小由空间密度决定），起点为簇内离任一授权 TP 最近的点。
        clusters = _cluster_and_order(list(remaining.values()), k=max_routes,
                                      units_per_meter=units_per_meter, max_leg=None)
        routes, coverage = [], {}
        for ci, seq in enumerate(clusters):
            if len(seq) < 2:
                continue
            start = seq[0]
            tp = min([t for t in [*world_map.teleports, *world_map.bosses]
                      if segment_allowed((t['x'], t['y']), (t['x'], t['y']), world_map)],
                     key=lambda t: math.dist((t['x'], t['y']), (start.position[0], start.position[1])))
            positions = [(tp['x'], tp['y'])]
            names = [f"TP 起点 · {_tp_label(tp, tp_names)}"]
            covered = []
            for p in seq:
                positions.append((p.position[0], p.position[1]))
                names.append(f'刷新点 {p.point_id}')
            for cur in positions[1:]:
                covered_here = [pid for pid, q in remaining.items()
                                if math.dist((cur[0], cur[1]), q.position) <= radius
                                and segment_allowed((cur[0], cur[1]), q.position, world_map)]
                covered.extend(covered_here)
                for pid in covered_here:
                    remaining.pop(pid)
            rid = f'generated-{len(routes) + 1:03d}'
            route = {'id': rid, 'name': f"生成底稿 {len(routes)+1:02d} · {_tp_label(tp, tp_names)} · 分簇优化",
                     'waypoints': [{'id': f'w{i}', 'x': q[0], 'y': q[1], 'name': names[i]}
                                   for i, q in enumerate(positions)]}
            routes.append(validate_route(route, world_map).to_dict())
            coverage[rid] = covered
        return {'routes': routes, 'coverage_ids': coverage, 'deferred_ids': sorted(remaining),
                'requested_count': len(points), 'covered_count': sum(map(len, coverage.values())),
                'radius_m': radius_m, 'radius_units': radius, 'units_per_meter': units_per_meter,
                'note': '分簇两阶段优化：空间紧凑、密度均匀；几何覆盖非访问证据，地形未知。'}
    starts = sorted([t for t in [*world_map.teleports, *world_map.bosses]
                     if segment_allowed((t['x'], t['y']), (t['x'], t['y']), world_map)],
                    key=lambda t: (str(t.get('name', '')), t['x'], t['y']))
    routes, coverage = [], {}
    while remaining and len(routes) < max_routes:
        # Select the closest reachable TP/point pair without inventing detours.
        pairs = sorted((math.dist((t['x'], t['y']), p.position), i, p.point_id)
                       for i, t in enumerate(starts) for p in remaining.values()
                       if math.dist((t['x'], t['y']), p.position) <= leg)
        chosen = next(((i, pid) for _, i, pid in pairs
                       if segment_allowed((starts[i]['x'], starts[i]['y']), remaining[pid].position, world_map)), None)
        if chosen is None:
            break
        tp = starts[chosen[0]]
        start = (tp['x'], tp['y'])
        positions = [start]
        names = [f"TP 起点 · {_tp_label(tp, tp_names)}"]
        covered = []
        for _ in range(max_waypoints - 1):
            current = positions[-1]
            candidates = sorted((math.dist(current, p.position), p.point_id) for p in remaining.values()
                                if math.dist(current, p.position) <= leg and math.dist(start, p.position) <= region)
            target_id = next((pid for _, pid in candidates
                              if segment_allowed(current, remaining[pid].position, world_map)
                              or (forty_five and _forty_five_detour(current, remaining[pid].position,
                                                                    world_map, leg, units_per_meter) is not None)), None)
            if target_id is None:
                break
            target = remaining[target_id].position
            if forty_five:
                detour = _forty_five_detour(current, target, world_map, leg, units_per_meter)
                if detour is None:
                    continue
                for vertex in detour:
                    if positions and math.dist(positions[-1], vertex) <= 1e-9:
                        continue
                    positions.append(vertex)
                    names.append(f'刷新点 {target_id}' if vertex == target else '45° 转向点')
            else:
                positions.append(target)
                names.append(f'刷新点 {target_id}')
            # Conservative circle coverage only: no credit across holes or edges.
            covered_here = [pid for pid, p in remaining.items()
                            if math.dist(target, p.position) <= radius
                            and segment_allowed(target, p.position, world_map)]
            covered.extend(covered_here)
            for pid in covered_here:
                remaining.pop(pid)
        rid = f'generated-{len(routes) + 1:03d}'
        route = {'id': rid, 'name': f"生成底稿 {len(routes)+1:02d} · {_tp_label(tp, tp_names)} · 地形未核验",
                 'waypoints': [{'id': f'w{i}', 'x': p[0], 'y': p[1], 'name': names[i]}
                               for i, p in enumerate(positions)]}
        routes.append(validate_route(route, world_map).to_dict())
        coverage[rid] = covered
    return {'routes': routes, 'coverage_ids': coverage, 'deferred_ids': sorted(remaining),
            'requested_count': len(points), 'covered_count': sum(map(len, coverage.values())),
            'radius_m': radius_m, 'radius_units': radius, 'units_per_meter': units_per_meter,
            'note': '几何底稿，不是历史计划或已访问证据；地形未知。每条从 TP 重新开始，未覆盖点保留待规划。'}
