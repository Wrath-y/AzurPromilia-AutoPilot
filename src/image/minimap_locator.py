"""小地图画面定位：ROI、半径换算、朝向箭头角度与图标像素偏移提取。

职责边界：**只回答「小地图在画面哪里、人物朝向多少度、图标离圆心多少像素」**，
不做世界坐标换算（那是 :mod:`src.map.tracker` 的事），也不做配准（那是
:mod:`src.map.registration` 的事）。

ROI 来自 1920x1080 游戏内**用户实测**（2026-10）：雷达圆外接正方形
左上角 (52, 30)、右下角 (237, 216)（用户目测修正：圆上移 1px、右下各缩 1px）
→ 圆心 (144.5, 123)、半径 92.8px；比例坐标 cx=0.0753、cy=0.1139、r=0.0859。
**边缘 8px 是半透明过渡环**（不显示地图内容），有效半径 = 84.8px；
裁图配准时用有效半径（中心裁到 r-8 的内切方形），朝向检测同理。
:class:`MinimapFrame` 在运行时按当前帧高度线性缩放（1920x1080 基准）。

朝向（2026-10 实机确认）：小地图**北向固定**、人物位置在雷达圆心、
人物**箭头**指示朝向。因此朝向不再需要位移反推——
:func:`heading_from_arrow` 直接从圆心附近检测箭头主方向。

角度约定：返回值是**世界方位角**（0° = 世界 +x 东，逆时针为正）；
小地图北向固定意味着「图像上方 = 世界北（+y）」，箭头的图像方向角
（0° = 图像右，顺时针为正，OpenCV y 向下惯例）转换为世界方位角：
``world = -image_deg % 360``。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from src.core.geometry import Box

# ── 1920x1080 基准（用户实测：圆外接正方形 (52,30)-(237,216)） ──

#: 小地图雷达圆心（比例坐标）
MINIMAP_CENTER_RATIO = (144.5 / 1920, 123 / 1080)

#: 小地图雷达半径（像素，1080p 基准；含外圈）
MINIMAP_RADIUS_PX = 92.8

#: 半透明过渡环宽度（像素，1080p 基准）——裁图/检测时从半径中扣除
MINIMAP_EDGE_FADE_PX = 8.0

#: 朝向箭头 HSV 区间（2026-10 特写截图实测：偏黄色，H 12~42、S>70、V>140；
#: 箭头由填充 + 高亮描边两簇组成，该区间同时覆盖）
ARROW_HSV_RANGE = ((12, 70, 140), (42, 255, 255))

#: 箭头搜索半径（雷达有效半径的比例）：真实箭头 tip 距圆心约 20px（有效 r≈85），
#: 0.32×85≈27px 覆盖整支箭头并留余量；地形黄块多在更远处
ARROW_SEARCH_RADIUS_RATIO = 0.32

#: 箭头面积窗（1080p 基准，单位=轮廓像素面积）。
#:
#: 2026-10-27 实机 400 帧重测（此前的"≈230"没有依据，无测试/文档支撑）：
#: 箭头轮廓稳定在 **area=58、尺寸 17x13**（雷达有效半径 85px，搜索半径 27px）。
#: 旧下限 60 比实测值高 2px，把 99.6% 的帧全部拦掉——实测 400 帧只有 1 帧
#: 侥幸过线（那帧是 17x17、area=60）。下限因此下调到 40，保留对上位噪点的过滤：
#: 实测非箭头轮廓面积为 0~2。
ARROW_MIN_AREA = 40.0
ARROW_MAX_AREA = 600.0


@dataclass(frozen=True)
class MinimapFrame:
    """一帧里的小地图几何信息。"""

    box: Box                        # 覆盖雷达的方形 ROI（帧坐标）
    center_px: tuple[int, int]      # 雷达圆心（帧坐标）
    radius_px: float                # 雷达半径（帧坐标像素）


def minimap_frame(width: int, height: int) -> MinimapFrame:
    """按当前帧尺寸构造小地图几何（雷达随帧高线性缩放）。

    Returns:
        MinimapFrame: 覆盖雷达外接方形的 ROI、圆心与半径。
        ``radius_px`` 已扣除 8px 半透明过渡环（有效半径，配准/朝向用）。
    """
    scale = height / 1080.0
    radius = MINIMAP_RADIUS_PX * scale
    # 有效半径：扣除半透明过渡环（不显示地图内容）
    radius -= MINIMAP_EDGE_FADE_PX * scale
    cx = MINIMAP_CENTER_RATIO[0] * width
    cy = MINIMAP_CENTER_RATIO[1] * height
    x0 = max(0, cx - radius)
    y0 = max(0, cy - radius)
    x1 = min(width, cx + radius)
    y1 = min(height, cy + radius)
    box = Box(round(x0), round(y0), round(x1 - x0), round(y1 - y0), 1.0, "minimap_roi")
    return MinimapFrame(box=box, center_px=(round(cx), round(cy)), radius_px=radius)


def heading_from_arrow(
    minimap_content: np.ndarray,
    thresholds: tuple[tuple[int, int, int], tuple[int, int, int]] = ARROW_HSV_RANGE,
) -> float | None:
    """从雷达裁图检测人物箭头的世界方位角。

    箭头以人物（雷达圆心）为轴心旋转，因此只看圆心附近的环形区域：
    HSV 过滤 → 圆心邻域连通域 → 主成分方向（最长轴）→ 图像方向角 → 世界方位角。

    Args:
        minimap_content: 雷达区域裁图（BGR），圆心在裁图中心。
        thresholds: 箭头 HSV 区间 ``(lower, upper)``。

    Returns:
        float | None: 世界方位角（0° = 东，逆时针为正）；检测失败返回 ``None``。
    """
    if minimap_content is None or minimap_content.size == 0:
        return None
    height, width = minimap_content.shape[:2]
    cx, cy = width / 2.0, height / 2.0
    search_r = min(width, height) / 2.0 * ARROW_SEARCH_RADIUS_RATIO

    hsv = cv2.cvtColor(minimap_content, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(thresholds[0], np.uint8), np.array(thresholds[1], np.uint8))

    # 只保留圆心邻域
    region = np.zeros_like(mask)
    cv2.circle(region, (int(cx), int(cy)), int(search_r), 255, -1)
    mask = cv2.bitwise_and(mask, region)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # 面积窗**不随帧缩放**：输入是"雷达裁图"（1080p 基准下约 170x170px），
    # 箭头实测 area≈230 就是这个坐标系下的值；窗 [60,600] 滤噪点和地形黄块。
    candidates = [
        c for c in contours
        if ARROW_MIN_AREA <= cv2.contourArea(c) <= ARROW_MAX_AREA
    ]
    if not candidates:
        return None

    # 取离圆心最近的候选（箭头一定贴着人物）
    candidate = min(
        candidates,
        key=lambda c: _point_to_contour_distance((cx, cy), c),
    )
    points = candidate.reshape(-1, 2).astype(np.float64)
    if len(points) < 3:
        return None

    # 主成分方向 = 箭头最长轴；方向取「远离圆心的一侧」为箭头指向
    mean = points.mean(axis=0)
    centered = points - mean
    _, vectors = cv2.PCACompute(centered.astype(np.float32), mean=None)
    axis = vectors[0].astype(np.float64)

    projections = centered @ axis
    positive_extent = projections.max()
    negative_extent = -projections.min()
    if positive_extent < negative_extent:
        axis = -axis  # 让轴指向延伸更远的一侧（箭头尖）

    # 图像方向角（0°=图像右，顺时针为正，y 向下）→ 世界方位角（0°=东 +x，逆时针为正）。
    # 图像基向量：x=(1,0), y=(0,1)=世界 -y（北向固定小地图上北=世界 +y）。
    # 箭头图像向量 (ax, ay) 对应世界向量 (ax, -ay)，故 world = atan2(-ay, ax) = -image_deg。
    image_deg = float(np.degrees(np.arctan2(axis[1], axis[0])))
    return (-image_deg) % 360.0


def _point_to_contour_distance(point: tuple[float, float], contour) -> float:
    px, py = point
    distances = np.hypot(contour[:, 0, 0] - px, contour[:, 0, 1] - py)
    return float(distances.min())


def minimap_heading(frame: np.ndarray, *, pad: int = 0) -> float | None:
    """从整帧画面读玩家朝向（世界方位角，0=东、逆时针为正）。

    小地图**北向固定**、人物恒在雷达圆心、箭头指示朝向，因此在圆心邻域找
    箭头主方向即可，无需位移反推。海上纯蓝底图会让坐标配准失效，但箭头是
    叠加在雷达上的 UI，与底图纹理无关，朝向仍可能读到。

    Args:
        frame: 整帧 BGR 画面（任意支持的分辨率）。
        pad: 在 ``MinimapFrame.box`` 外再扩的边距（像素），默认 0。

    Returns:
        float | None: 朝向；雷达区域无效或箭头不可辨时返回 ``None``。
    """
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3:
        return None
    h, w = frame.shape[:2]
    geom = minimap_frame(w, h)
    x0 = max(0, geom.box.x - pad)
    y0 = max(0, geom.box.y - pad)
    x1 = min(w, geom.box.x + geom.box.width + pad)
    y1 = min(h, geom.box.y + geom.box.height + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return heading_from_arrow(frame[y0:y1, x0:x1])


def icon_pixel_offsets(frame: MinimapFrame, icons: list[Box]) -> list[tuple[float, float]]:
    """把图标 Box 列表换成「相对雷达圆心的像素偏移」。

    Returns:
        list[tuple[float, float]]: ``(dx, dy)``；``dy`` 保持**图像坐标语义**
        （下为正），由 :func:`src.map.tracker.icon_offset_to_world` 负责翻转。
    """
    cx, cy = frame.center_px
    result: list[tuple[float, float]] = []
    for icon in icons:
        ix, iy = icon.center()
        result.append((float(ix - cx), float(iy - cy)))
    return result


def clamp_to_radius(offset: tuple[float, float], radius_px: float) -> tuple[float, float] | None:
    """过滤超出雷达半径的偏移（图标不可能出现在雷达外）。

    Returns:
        tuple | None: 半径内的原偏移；超界返回 ``None``（调用方丢弃）。
    """
    dx, dy = offset
    if (dx * dx + dy * dy) > radius_px * radius_px:
        return None
    return offset


__all__ = [
    "ARROW_HSV_RANGE",
    "ARROW_MAX_AREA",
    "ARROW_MIN_AREA",
    "ARROW_SEARCH_RADIUS_RATIO",
    "MINIMAP_CENTER_RATIO",
    "MINIMAP_EDGE_FADE_PX",
    "MINIMAP_RADIUS_PX",
    "MinimapFrame",
    "clamp_to_radius",
    "heading_from_arrow",
    "icon_pixel_offsets",
    "minimap_frame",
    "minimap_heading",
]
