"""角度约定、小地图几何与 ROI 裁剪（1080p 基准）。

角度约定（全包统一）：
* 世界方位角 ``world_deg``：东 = 0°，逆时针为正（北 = 90°），与地图坐标 ``(x 东, y 北)`` 一致。
* 图像角 ``image_deg``：图像 x 轴为 0°，因 y 轴向下，数值增加对应屏幕上**顺时针**。
* 小地图北朝上，因此 ``world_deg = -image_deg (mod 360)``。

小地图常量与 ``src/image/minimap_local.py`` 保持一致（此处镜像一份，避免感知层
依赖任务框架）：1920×1080 下圆心 (144.5, 123)，半径 92.8px，外圈 8px 过渡环。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

REF_WIDTH = 1920
REF_HEIGHT = 1080
MINIMAP_CENTER_RATIO = (144.5 / 1920.0, 123.0 / 1080.0)
MINIMAP_RADIUS_PX = 92.8
MINIMAP_EDGE_FADE_PX = 8.0
MINIMAP_RADIUS_M = 60.0


def wrap360(deg: float) -> float:
    return float(deg) % 360.0


def wrap180(deg: float) -> float:
    """映射到 [-180, 180)。"""
    return (float(deg) + 180.0) % 360.0 - 180.0


def angle_diff(a: float, b: float) -> float:
    """有符号最短角差 a - b，范围 [-180, 180)。"""
    return wrap180(a - b)


def world_from_image(image_deg: float) -> float:
    return (-float(image_deg)) % 360.0


def image_from_world(world_deg: float) -> float:
    return (-float(world_deg)) % 360.0


def bearing(dx: float, dy: float) -> float:
    """世界向量 (dx 东, dy 北) 的方位角。"""
    return math.degrees(math.atan2(dy, dx)) % 360.0


def unit(world_deg: float) -> tuple[float, float]:
    r = math.radians(world_deg)
    return math.cos(r), math.sin(r)


def minimap_px_per_unit(units_per_meter: float, radius_m: float = MINIMAP_RADIUS_M) -> float:
    """1080p 小地图每个地图单位对应的像素（半径 92.8px ↔ radius_m 米）。"""
    return MINIMAP_RADIUS_PX / (float(radius_m) * float(units_per_meter))


@dataclass(frozen=True)
class MinimapRoi:
    """以小地图圆心为中心、按 1080p 尺度重采样的方形 ROI。

    ``image``：BGR，边长 ``2*half+1``；``center``：真圆心在 ROI 内的像素坐标
    （像素中心约定，1080p 下为 ``(half+0.5, half)``，因为圆心 x=144.5 落在两像素之间）。
    """

    image: np.ndarray
    center: tuple[float, float]
    scale: float  # 原帧像素 / 1080p 像素


def crop_minimap(frame: np.ndarray, half: int) -> MinimapRoi | None:
    """截取小地图圆心周围 ``(2*half+1)²`` 的 ROI；非 1080p 帧重采样到 1080p 尺度。"""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return None
    h, w = frame.shape[:2]
    scale = h / float(REF_HEIGHT)
    side = 2 * half + 1
    if abs(scale - 1.0) < 1e-6 and w == REF_WIDTH:
        x0, y0 = 144 - half, 123 - half
        if x0 < 0 or y0 < 0 or x0 + side > w or y0 + side > h:
            return None
        return MinimapRoi(frame[y0:y0 + side, x0:x0 + side], (half + 0.5, float(half)), 1.0)
    # 通用路径：ROI 像素 (u, v) ↔ 原帧 (cx + (u - cu)·s, cy + (v - cv)·s)
    cx = MINIMAP_CENTER_RATIO[0] * w
    cy = MINIMAP_CENTER_RATIO[1] * h
    cu, cv = half + 0.5, float(half)
    if cx - (half + 2) * scale < 0 or cy - (half + 2) * scale < 0:
        return None
    if cx + (half + 2) * scale > w or cy + (half + 2) * scale > h:
        return None
    src = frame
    if scale > 1.5:
        src = cv2.GaussianBlur(frame, (0, 0), 0.5 * scale)
    m = np.array([[scale, 0.0, cx - cu * scale], [0.0, scale, cy - cv * scale]], np.float64)
    roi = cv2.warpAffine(src, m, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return MinimapRoi(roi, (cu, cv), scale)


def ring_mask(side: int, center: tuple[float, float], r_in: float, r_out: float) -> np.ndarray:
    """uint8 环形掩膜（255 = 有效）。"""
    ys, xs = np.mgrid[:side, :side]
    d = np.hypot(xs - center[0], ys - center[1])
    return (((d >= r_in) & (d <= r_out)) * 255).astype(np.uint8)


__all__ = [
    "MINIMAP_CENTER_RATIO", "MINIMAP_EDGE_FADE_PX", "MINIMAP_RADIUS_M", "MINIMAP_RADIUS_PX",
    "MinimapRoi", "REF_HEIGHT", "REF_WIDTH", "angle_diff", "bearing", "crop_minimap",
    "image_from_world", "minimap_px_per_unit", "ring_mask", "unit", "world_from_image",
    "wrap180", "wrap360",
]
