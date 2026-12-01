"""地图相关的轻量几何原语。

刻意**保持纯几何与数学独立性**（不强制依赖 OpenCV），这样航线规划、配准数学、
跟踪去重这些纯几何逻辑可以直接单测。只有真正需要裁图的
:meth:`Rect.crop` 才延迟使用 numpy。

为什么自带一个 :class:`Rect`：本包处理的是**任意坐标系**（像素、米），并需要
保留浮点精度以避免配准误差被反复取整放大。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ── 点 / 矩形 ──────────────────────────────────────────


@dataclass(frozen=True)
class Point:
    """二维点（坐标单位由调用方决定：像素或米）。"""

    x: float
    y: float

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)

    def distance_to(self, other: Point) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


@dataclass(frozen=True)
class Rect:
    """轴对齐矩形，浮点保留（区别于 ``ok.Box`` 的整数像素语义）。"""

    x: float
    y: float
    width: float
    height: float

    @property
    def x2(self) -> float:
        return self.x + self.width

    @property
    def y2(self) -> float:
        return self.y + self.height

    def center(self) -> Point:
        return Point(self.x + self.width / 2.0, self.y + self.height / 2.0)

    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def contains(self, point: Point) -> bool:
        return self.x <= point.x <= self.x2 and self.y <= point.y <= self.y2


    def as_tuple(self) -> tuple[float, float, float, float]:
        """返回 ``(x, y, width, height)``。"""
        return (self.x, self.y, self.width, self.height)


    def crop(self, frame):
        """按本矩形裁出子图（越界部分自动裁剪，返回 view）。

        仅此处需要 numpy；地图规划 / 配准数学本身不需要。
        """
        height, width = frame.shape[:2]
        x0 = max(0, min(width, round(self.x)))
        y0 = max(0, min(height, round(self.y)))
        x1 = max(x0, min(width, round(self.x2)))
        y1 = max(y0, min(height, round(self.y2)))
        return frame[y0:y1, x0:x1]


# ── 多边形运算 ─────────────────────────────────────────


def polygon_area(polygon: list[tuple[float, float]]) -> float:
    """鞋带公式求多边形**有向**面积（逆时针为正）。"""
    if len(polygon) < 3:
        return 0.0
    total = 0.0
    for i in range(len(polygon)):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % len(polygon)]
        total += x1 * y2 - x2 * y1
    return total / 2.0


def ensure_ccw(polygon: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """保证多边形为逆时针顺序（有向面积为正）。"""
    return list(polygon) if polygon_area(polygon) >= 0 else list(reversed(polygon))


def polygon_bounds(polygon: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    """返回 ``(min_x, min_y, max_x, max_y)``。"""
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return (min(xs), min(ys), max(xs), max(ys))


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """射线法判断点是否在多边形内部（边上的点视为内部）。

    对凹多边形同样正确。
    """
    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        # 点在边上（含顶点）时直接判为内部
        if _point_on_segment((x, y), (xi, yi), (xj, yj)):
            return True
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _point_on_segment(
    point: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    eps: float = 1e-9,
) -> bool:
    """点是否落在线段 ab 上。"""
    px, py = point
    ax, ay = a
    bx, by = b
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    if abs(cross) > eps * max(1.0, math.hypot(bx - ax, by - ay)):
        return False
    dot = (px - ax) * (bx - ax) + (py - ay) * (by - ay)
    if dot < -eps:
        return False
    seg_len_sq = (bx - ax) ** 2 + (by - ay) ** 2
    return dot <= seg_len_sq + eps


def rotate_points(
    points: list[tuple[float, float]],
    angle_deg: float,
    origin: tuple[float, float] = (0.0, 0.0),
) -> list[tuple[float, float]]:
    """绕 ``origin`` 旋转一组点（角度制，逆时针为正）。"""
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    ox, oy = origin
    result = []
    for x, y in points:
        dx = x - ox
        dy = y - oy
        result.append((ox + dx * cos_a - dy * sin_a, oy + dx * sin_a + dy * cos_a))
    return result




def polygon_centroid(polygon: list[tuple[float, float]]) -> tuple[float, float]:
    """多边形质心（面积加权）；退化时回退到顶点均值。"""
    area = polygon_area(polygon)
    if abs(area) < 1e-9:
        xs = [p[0] for p in polygon]
        ys = [p[1] for p in polygon]
        return (sum(xs) / len(xs), sum(ys) / len(ys))
    cx = 0.0
    cy = 0.0
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        factor = x1 * y2 - x2 * y1
        cx += (x1 + x2) * factor
        cy += (y1 + y2) * factor
    factor = 1.0 / (6.0 * area)
    return (cx * factor, cy * factor)


def offset_polygon_inward(
    polygon: list[tuple[float, float]],
    distance: float,
) -> list[tuple[float, float]]:
    """把凸 / 简单多边形整体向内收缩 ``distance``（米）。

    用角平分线法：每条边向内平移后用相邻边求交得到新顶点。**只适用于凸多边形**，
    凹多边形可能产生自交；调用方（螺旋策略）应先确认边界近似凸，否则退回蛇形。
    """
    polygon = ensure_ccw(polygon)
    n = len(polygon)
    if n < 3 or distance <= 0:
        return list(polygon)

    lines: list[tuple[float, float, float]] = []  # (a, b, c) 表示 a*x + b*y = c
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < 1e-9:
            continue
        # 逆时针多边形：内法线在边的左侧
        nx = -dy / length
        ny = dx / length
        # 边向内平移 distance
        px = x1 + nx * distance
        py = y1 + ny * distance
        # 直线 a*x + b*y = c，方向 (dx, dy)，法线 (a, b) = (-dy, dx)
        a = -dy
        b = dx
        c = a * px + b * py
        lines.append((a, b, c))

    if len(lines) < 3:
        return list(polygon)

    result: list[tuple[float, float]] = []
    m = len(lines)
    for i in range(m):
        a1, b1, c1 = lines[(i - 1) % m]
        a2, b2, c2 = lines[i]
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-9:
            # 相邻边平行（凹多边形收缩后退化）：保留原顶点兜底
            result.append(polygon[i])
            continue
        # Cramer 法则解两直线交点
        x = (c1 * b2 - b1 * c2) / det
        y = (a1 * c2 - c1 * a2) / det
        result.append((x, y))

    if abs(polygon_area(result)) < 1e-6:
        return list(polygon)
    return result


def scanline_segments(
    polygon: list[tuple[float, float]],
    y: float,
) -> list[tuple[float, float]]:
    """求水平扫描线 ``y`` 与多边形的所有相交线段，返回 ``[(x_start, x_end), ...]``。

    凹多边形会得到多段（这正是「绕道」的来源）。返回结果已按 x 升序、并合并
    重叠 / 相邻的区间。
    """
    xs: list[float] = []
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        # 半开区间规则统一处理顶点重复计数，水平边（y1 == y2）自动被排除：
        # 扫描线正好压在水平边上属于零测度情形，由相邻的非水平边给出交点。
        if (y1 <= y < y2) or (y2 <= y < y1):
            t = (y - y1) / (y2 - y1)
            xs.append(x1 + t * (x2 - x1))

    if len(xs) < 2:
        return []

    xs.sort()
    segments: list[tuple[float, float]] = []
    for i in range(0, len(xs) - 1, 2):
        start = xs[i]
        end = xs[i + 1]
        if end - start <= 1e-9:
            continue
        if segments and start <= segments[-1][1] + 1e-9:
            segments[-1] = (segments[-1][0], max(segments[-1][1], end))
        else:
            segments.append((start, end))
    return segments
