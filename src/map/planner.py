"""不规则地图的全覆盖航线规划。

两个策略
--------

**蛇形（boustrophedon，默认）** —— 用一组平行扫描线与边界多边形求交，每条扫描线
得到若干条线段；凹进去的地方自然断成多段，按「蛇形」顺序把相邻扫描线的线段首尾
相连。**凹多边形（你地图里那些「凹进去」的区域）会得到额外的转场点，但不会漏扫。**

**螺旋** —— 边界整体逐层向内收缩，形成同心环并首尾相连。适合边界接近凸的地图；
凹多边形收缩时可能自交，因此规划后会做退化检查，不合格时自动退回蛇形。

覆盖间距的硬约束
----------------
图标**发现距离 50m** 意味着：两条相邻航线若相距 ``2 × 50 = 100m``，正中间的奇波
恰好压在探测边缘上 —— 没有误差余量。因此默认间距取 **80m**（``DEFAULT_LANE_SPACING_M``），
把 ``2 × discover_m`` 当作**上限**而不是目标值。:func:`plan_coverage` 会在间距超限时
抛出 :class:`PlanError`，避免悄无声息地漏扫。

坐标：全部为米制世界坐标，``(x, y)``，逆时针边界。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.map.geometry import (
    ensure_ccw,
    offset_polygon_inward,
    point_in_polygon,
    polygon_area,
    polygon_bounds,
    polygon_centroid,
    rotate_points,
    scanline_segments,
)

# ── 策略 / 方向常量 ───────────────────────────────────────

STRATEGY_SERPENTINE = "serpentine"
STRATEGY_SPIRAL = "spiral"
STRATEGY_CRUISE = "cruise"

DIRECTION_VERTICAL = "vertical"
DIRECTION_HORIZONTAL = "horizontal"

#: 默认车道间距（米）。小于「2 × 发现距离」以留配准误差余量。
DEFAULT_LANE_SPACING_M = 80.0


class PlanError(ValueError):
    """航线规划参数非法或无法生成有效航线。"""


@dataclass
class ScanPlan:
    """一次全覆盖扫描的航线。"""

    waypoints: list[tuple[float, float]]
    strategy: str
    direction: str
    lane_spacing: float
    lane_count: int = 0

    @property
    def length(self) -> float:
        """航线总长度（米）。"""
        total = 0.0
        for a, b in zip(self.waypoints, self.waypoints[1:]):
            total += math.hypot(b[0] - a[0], b[1] - a[1])
        return total




# ── 蛇形 ────────────────────────────────────────────────


def _lane_positions(lo: float, hi: float, spacing: float) -> list[float]:
    """在 ``[lo, hi]`` 内均匀铺 n 条扫描线（n = ceil(跨度 / spacing)）。

    均匀铺开而不是「从 lo 起固定步长」有两个好处：

    * 边界条带与车道间距都等于 ``step / 2``，而 ``step = 跨度 / n ≤ spacing``，
      因此**任意点到最近航线的距离都不超过 ``step / 2``**，覆盖上限由构造保证。
    * 车道严格落在区间内部，不会出现「浮点误差让首条车道刚好压在边界上、
      扫描线求交得到空集」的退化情形。
    """
    if hi - lo <= 1e-9:
        return [(lo + hi) / 2.0]
    span = hi - lo
    n = max(1, int(math.ceil(span / spacing - 1e-9)))
    step = span / n
    return [lo + step * (k + 0.5) for k in range(n)]


def _serpentine_along_x(
    polygon: list[tuple[float, float]],
    spacing: float,
    holes: list[list[tuple[float, float]]] | None = None,
) -> list[tuple[float, float]]:
    """在「扫描线为水平线、沿 x 方向往返」的坐标系里生成蛇形航点。

    ``holes``（禁区多边形，如湖泊）从每条扫描线里减掉：与车道相交的禁区
    把车道段切开，飞行走「段—绕行—段」。
    """
    min_x, min_y, max_x, max_y = polygon_bounds(polygon)
    lanes = _lane_positions(min_y, max_y, spacing)
    waypoints: list[tuple[float, float]] = []
    lane_index = 0

    for y in lanes:
        segments = scanline_segments(polygon, y)
        if holes:
            segments = _subtract_holes(segments, y, holes)
        if not segments:
            continue

        if lane_index % 2 == 1:
            # 反向车道：段的访问顺序与段内方向都反转
            ordered = [(b, a) for (a, b) in sorted(segments, reverse=True)]
        else:
            ordered = sorted(segments)

        for x_start, x_end in ordered:
            waypoints.append((x_start, y))
            waypoints.append((x_end, y))
        lane_index += 1

    return _dedupe_consecutive(waypoints)


def _subtract_holes(
    segments: list[tuple[float, float]],
    y: float,
    holes: list[list[tuple[float, float]]],
    margin: float = 10.0,
) -> list[tuple[float, float]]:
    """从扫描线段中减掉禁区在 ``y`` 处的截段（外扩 ``margin`` 米安全边距）。"""
    for hole in holes:
        hole_spans = scanline_segments(ensure_ccw(hole), y)
        if not hole_spans:
            continue
        # 禁区段外扩 margin
        expanded = [(a - margin, b + margin) for a, b in hole_spans]
        new_segments: list[tuple[float, float]] = []
        for seg_start, seg_end in segments:
            pieces = [(seg_start, seg_end)]
            for hole_start, hole_end in expanded:
                next_pieces: list[tuple[float, float]] = []
                for piece_start, piece_end in pieces:
                    if hole_end <= piece_start or hole_start >= piece_end:
                        next_pieces.append((piece_start, piece_end))
                        continue
                    # 相交：切掉 [max(start,h0), min(end,h1)]
                    if piece_start < hole_start:
                        next_pieces.append((piece_start, min(hole_start, piece_end)))
                    if piece_end > hole_end:
                        next_pieces.append((max(hole_end, piece_start), piece_end))
                pieces = next_pieces
            new_segments.extend(pieces)
        segments = [s for s in new_segments if s[1] - s[0] > 1e-6]
    return segments


def _plan_serpentine(
    boundary: list[tuple[float, float]],
    spacing: float,
    direction: str,
    holes: list[list[tuple[float, float]]] | None = None,
) -> list[tuple[float, float]]:
    """生成蛇形航点。``vertical`` = 纵向车道（沿 y 上下往返，逐列推进）。

    先飞一圈**贴边环**（闭合），再飞蛇形车道。原因：蛇形车道只覆盖「车道线段
    附近」，在边界拐角 / 凹角附近，车道段被边界截断，会留下楔形空隙（实测 L 形
    边界在间距 40m 时拐角空隙 30.9m，超过间距的一半）。贴边环把整个边界条带
    直接扫掉，空隙只取决于车道间距本身。``holes``（禁区）从车道中减掉。
    """
    boundary_ring = [tuple(v) for v in boundary] + [tuple(boundary[0])]
    if direction == DIRECTION_HORIZONTAL:
        lanes = _serpentine_along_x(boundary, spacing, holes)
    elif direction == DIRECTION_VERTICAL:
        rotated = rotate_points(boundary, 90.0)
        rotated_holes = [rotate_points(h, 90.0) for h in (holes or [])]
        lanes = rotate_points(_serpentine_along_x(rotated, spacing, rotated_holes), -90.0)
    else:
        raise PlanError(f"未知扫描方向：{direction}")

    return _dedupe_consecutive(boundary_ring + lanes)


# ── 螺旋 ────────────────────────────────────────────────


def is_convex(polygon: list[tuple[float, float]], eps: float = 1e-6) -> bool:
    """顶点按逆时针给出时判断多边形是否为凸。

    螺旋策略依赖向内收缩；**凹多边形收缩会产生自交**（实测：L 形边界收缩后
    自交，最大覆盖空隙从 42m 恶化到 73m，直接导致漏扫），因此凹多边形必须走蛇形。
    """
    polygon = ensure_ccw(polygon)
    n = len(polygon)
    if n < 3:
        return False
    sign = 0
    for i in range(n):
        ax, ay = polygon[i]
        bx, by = polygon[(i + 1) % n]
        cx, cy = polygon[(i + 2) % n]
        cross = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
        if abs(cross) <= eps:
            continue
        current = 1 if cross > 0 else -1
        if sign == 0:
            sign = current
        elif current != sign:
            return False
    return True


def _plan_spiral(
    boundary: list[tuple[float, float]],
    spacing: float,
) -> list[tuple[float, float]]:
    """由外向内逐层收缩的螺旋航点。凹多边形直接放弃（返回空，由调用方退回蛇形）。

    环与环之间用「上一环末顶点 → 下一环最近顶点」衔接。注意：环形路径的**中心
    区域**靠最后几圈收缩覆盖，内圈间距就是 ``spacing``，因此覆盖上限与蛇形一致；
    但矩形类边界用环形走线本身比蛇形多绕路，**默认策略仍是蛇形**，螺旋只作为
    凸边界的可选项。
    """
    if not is_convex(boundary):
        return []

    # 环形走线的角部空隙是 spacing·√2/2（对角单元），要达到与蛇形同级的
    # 「spacing/2」覆盖上界，环间距必须收缩为 spacing/√2。
    ring_step = spacing / math.sqrt(2.0)
    polygon = ensure_ccw(boundary)
    rings: list[list[tuple[float, float]]] = []
    max_rings = 512

    for _ in range(max_rings):
        if len(polygon) < 3:
            break
        area = abs(polygon_area(polygon))
        # 剩余区域窄于 ring_step 时停止：残区任意点到已飞环的距离
        # 不超过 ring_step，已在覆盖上界内。
        if area < ring_step * ring_step or _min_span(polygon) < ring_step:
            break

        rings.append(list(polygon))
        shrunk = offset_polygon_inward(polygon, ring_step)
        if len(shrunk) < 3:
            break
        shrunk_area = abs(polygon_area(shrunk))
        # 面积不降 = 收缩失败 / 自交，立即停止
        if shrunk_area >= area - 1e-6:
            break
        polygon = shrunk

    if not rings:
        return []

    # 环间衔接：从上一环最后一个顶点跳到下一环「离它最近」的顶点，
    # 避免从角落直接划到对角（实测会把最大覆盖空隙从 42m 拉到 74m）。
    # 每个环必须**闭合到自己的起始顶点**：环是环形走线，漏掉收边会把
    # 每个环都留出一条 spacing 宽的未扫条带（实测最大空隙 79m）。
    waypoints: list[tuple[float, float]] = []
    for index, ring in enumerate(rings):
        if index == 0:
            ordered = ring
        else:
            last = waypoints[-1]
            start_index = min(
                range(len(ring)), key=lambda i: math.hypot(ring[i][0] - last[0], ring[i][1] - last[1])
            )
            ordered = ring[start_index:] + ring[:start_index]
        if ordered:
            ordered = ordered + [ordered[0]]
        waypoints.extend(ordered)

    return _dedupe_consecutive(waypoints)


# ── 主入口 ──────────────────────────────────────────────


def plan_coverage(
    boundary: list[tuple[float, float]],
    lane_spacing: float = DEFAULT_LANE_SPACING_M,
    direction: str = DIRECTION_HORIZONTAL,
    strategy: str = STRATEGY_SERPENTINE,
    discover_m: float | None = None,
    holes: list[list[tuple[float, float]]] | None = None,
) -> ScanPlan:
    """为给定边界生成全覆盖航线。

    Args:
        boundary: 边界多边形（米制，顶点列表）。
        lane_spacing: 车道间距（米）。
        direction: ``vertical`` / ``horizontal``，蛇形策略的车道走向。
        strategy: ``serpentine`` / ``spiral``。
        discover_m: 图标发现距离（米）；给出时会校验 ``lane_spacing`` 是否会导致漏扫。
        holes: 边界内部的禁区多边形列表（湖泊等）；车道段会绕开它们。

    Returns:
        ScanPlan: 航点与元信息。

    Raises:
        PlanError: 边界非法、间距过大或无法生成航线。
    """
    if len(boundary) < 3:
        raise PlanError(f"边界至少需要 3 个顶点，得到 {len(boundary)}")
    if lane_spacing <= 0:
        raise PlanError(f"lane_spacing 必须为正，得到 {lane_spacing}")

    max_spacing = (discover_m * 2.0) if discover_m else None
    if max_spacing is not None and lane_spacing > max_spacing + 1e-9:
        raise PlanError(
            f"车道间距 {lane_spacing:.1f}m 超过覆盖上限 {max_spacing:.1f}m"
            f"（2 × 发现距离 {discover_m:.1f}m），会漏扫；请减小间距"
        )

    if strategy == STRATEGY_SPIRAL:
        waypoints = _plan_spiral(boundary, lane_spacing)
        if len(waypoints) < 2:
            # 螺旋退化（多半是凹多边形自交）→ 自动退回蛇形
            strategy = STRATEGY_SERPENTINE
            waypoints = _plan_serpentine(boundary, lane_spacing, direction, holes)
    elif strategy == STRATEGY_SERPENTINE:
        waypoints = _plan_serpentine(boundary, lane_spacing, direction, holes)
    else:
        raise PlanError(f"未知扫描策略：{strategy}")

    if len(waypoints) < 2:
        raise PlanError("无法为给定边界生成有效航线（边界可能退化）")

    lane_count = _count_lanes(boundary, lane_spacing, strategy, direction)
    return ScanPlan(
        waypoints=waypoints,
        strategy=strategy,
        direction=direction,
        lane_spacing=lane_spacing,
        lane_count=lane_count,
    )


def _count_lanes(
    boundary: list[tuple[float, float]],
    spacing: float,
    strategy: str,
    direction: str,
) -> int:
    """统计扫描车道数（仅用于信息展示）。"""
    if strategy == STRATEGY_SPIRAL:
        span = _min_span(boundary)
        return max(1, int(math.ceil(span / (2 * spacing))))
    polygon = boundary
    if direction == DIRECTION_VERTICAL:
        polygon = rotate_points(boundary, 90.0)
    _, min_y, _, max_y = polygon_bounds(polygon)
    if max_y - min_y <= 1e-9:
        return 1
    return max(1, int(math.ceil((max_y - min_y) / spacing - 1e-9)))


def _min_span(boundary: list[tuple[float, float]]) -> float:
    min_x, min_y, max_x, max_y = polygon_bounds(boundary)
    return min(max_x - min_x, max_y - min_y)


def _dedupe_consecutive(waypoints: list[tuple[float, float]], eps: float = 1e-6):
    """去掉相邻重复点（保留顺序）。"""
    result: list[tuple[float, float]] = []
    for point in waypoints:
        if not result or math.hypot(point[0] - result[-1][0], point[1] - result[-1][1]) > eps:
            result.append(point)
    return result


# ── 校验工具（供测试与自检） ────────────────────────────


def distance_to_path(point: tuple[float, float], waypoints: list[tuple[float, float]]) -> float:
    """点到航线折线的最短距离（米）。"""
    if not waypoints:
        return float("inf")
    if len(waypoints) == 1:
        return math.hypot(point[0] - waypoints[0][0], point[1] - waypoints[0][1])
    best = float("inf")
    for a, b in zip(waypoints, waypoints[1:]):
        best = min(best, _point_segment_distance(point, a, b))
    return best


def _point_segment_distance(
    point: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    px, py = point
    ax, ay = a
    bx, by = b
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    cx = ax + t * dx
    cy = ay + t * dy
    return math.hypot(px - cx, py - cy)


def coverage_gap(
    boundary: list[tuple[float, float]],
    waypoints: list[tuple[float, float]],
    samples: int = 40,
) -> float:
    """航线对地图的**最大覆盖空隙**（米）。

    在边界包围盒上均匀撒 ``samples × samples`` 个点，只统计落在多边形内部的点，
    返回「离航线最远的内部点到航线的距离」。**该值应不超过发现距离**，否则说明
    有奇波可能在两车道正中间被漏掉。
    """
    min_x, min_y, max_x, max_y = polygon_bounds(boundary)
    worst = 0.0
    for i in range(samples):
        x = min_x + (max_x - min_x) * (i + 0.5) / samples
        for j in range(samples):
            y = min_y + (max_y - min_y) * (j + 0.5) / samples
            point = (x, y)
            if not point_in_polygon(point, boundary):
                continue
            worst = max(worst, distance_to_path(point, waypoints))
    return worst


def plan_covers(
    boundary: list[tuple[float, float]],
    plan: ScanPlan,
    discover_m: float,
    samples: int = 40,
) -> bool:
    """航线是否满足全覆盖（最大空隙 ≤ 发现距离）。"""
    return coverage_gap(boundary, plan.waypoints, samples) <= discover_m + 1e-9


# ── 点位巡航规划（奇波点位 TSP 近似） ────────────────────


def nearest_neighbor_order(
    points: list[tuple[float, float]],
    start_index: int = 0,
) -> list[int]:
    """最近邻法给出遍历所有点的访问序（TSP 贪心近似）。"""
    n = len(points)
    if n == 0:
        return []
    visited = [False] * n
    order = [start_index]
    visited[start_index] = True
    for _ in range(n - 1):
        last = points[order[-1]]
        best, best_d = -1, float("inf")
        for j in range(n):
            if not visited[j]:
                d = math.hypot(points[j][0] - last[0], points[j][1] - last[1])
                if d < best_d:
                    best_d, best = d, j
        order.append(best)
        visited[best] = True
    return order


def two_opt(
    points: list[tuple[float, float]],
    order: list[int],
    max_iter: int = 3000,
) -> list[int]:
    """2-opt 局部优化：交叉边反转，减少路径总长。"""
    def dist(i: int, j: int) -> float:
        return math.hypot(points[i][0] - points[j][0], points[i][1] - points[j][1])

    improved = True
    it = 0
    while improved and it < max_iter:
        improved = False
        it += 1
        for i in range(1, len(order) - 1):
            for j in range(i + 1, len(order)):
                if j - i == 1:
                    continue
                before = dist(order[i - 1], order[i]) + dist(order[j], order[(j + 1) % len(order)])
                after = dist(order[i - 1], order[j]) + dist(order[i], order[(j + 1) % len(order)])
                if after < before - 1e-9:
                    order[i:j + 1] = order[i:j + 1][::-1]
                    improved = True
    return order


def route_length(points: list[tuple[float, float]]) -> float:
    """路径总长。"""
    return sum(
        math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
        for i in range(len(points) - 1)
    )


def plan_cruise(
    stations: list[tuple[float, float]],
    teleports: list[tuple[float, float]] | None = None,
    tp_detour: float = 250.0,
    start: tuple[float, float] | None = None,
) -> ScanPlan:
    """奇波点位巡航规划：最近邻 + 2-opt，顺路插入路径附近的传送点。

    Args:
        stations: 奇波停靠站（世界坐标，通常由点位聚类得到）。
        teleports: 传送点清单；距巡航路径 ``tp_detour`` 内的会被插入为中途点。
        tp_detour: 传送点插入的偏离阈值。
        start: 起点约束（取距它最近的站作为首站）；None 时取最西南站。

    Returns:
        ScanPlan: 巡航航点（strategy=``cruise``）。
    """
    if len(stations) < 2:
        raise PlanError(f"巡航至少需要 2 个停靠站，得到 {len(stations)}")

    if start is None:
        # 缺省起点：x+y 最小的站（西南角）
        start_index = min(range(len(stations)), key=lambda i: stations[i][0] + stations[i][1])
    else:
        start_index = min(
            range(len(stations)),
            key=lambda i: math.hypot(stations[i][0] - start[0], stations[i][1] - start[1]),
        )
    order = two_opt(stations, nearest_neighbor_order(stations, start_index))
    route = [stations[i] for i in order]

    # TP 顺路插入：找距线段最近投影距离 ≤ tp_detour 的位置插入
    if teleports:
        result = [list(p) for p in route]
        for tp in teleports:
            best_i, best_d = -1, float("inf")
            for i in range(len(result) - 1):
                d = _point_segment_distance(tuple(tp), tuple(result[i]), tuple(result[i + 1]))
                if d < best_d:
                    best_d, best_i = d, i + 1
            if best_d <= tp_detour:
                result.insert(best_i, list(tp))
        route = [tuple(p) for p in result]

    return ScanPlan(
        waypoints=_dedupe_consecutive(route),
        strategy="cruise",
        direction=DIRECTION_HORIZONTAL,
        lane_spacing=0.0,
        lane_count=len(route),
    )


__all__ = [
    "DEFAULT_LANE_SPACING_M",
    "DIRECTION_HORIZONTAL",
    "DIRECTION_VERTICAL",
    "STRATEGY_CRUISE",
    "STRATEGY_SERPENTINE",
    "STRATEGY_SPIRAL",
    "PlanError",
    "ScanPlan",
    "coverage_gap",
    "distance_to_path",
    "nearest_neighbor_order",
    "plan_coverage",
    "plan_covers",
    "plan_cruise",
    "point_in_polygon",
    "polygon_area",
    "polygon_centroid",
    "route_length",
    "two_opt",
]
