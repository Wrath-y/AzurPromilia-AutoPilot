"""独立图标基线的模板局部掩膜；只依赖 NumPy/OpenCV，不读屏、不发输入。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np


class MaskBuildError(ValueError):
    """参考帧不能提供完整、稳定的白壳包围金纹结构。"""


@dataclass(frozen=True)
class MaskPolicy:
    """仅供人工审核参考图分割的工程参数，不是运行期检测/确认阈值。"""

    white_max_saturation: int = 65
    white_min_value: int = 175
    gold_hue_min: int = 12
    gold_hue_max: int = 42
    gold_min_saturation: int = 70
    gold_min_value: int = 130
    erosion_px: int = 1
    min_white_pixels: int = 12
    min_gold_pixels: int = 6
    min_enclosed_fraction: float = 0.85
    min_perimeter_white_fraction: float = 0.45

    def __post_init__(self):
        for name in ("white_max_saturation", "white_min_value", "gold_min_saturation",
                     "gold_min_value", "gold_hue_min", "gold_hue_max"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
                raise ValueError(f"无效的分割参数: {name}")
        if not 0 <= self.gold_hue_min <= self.gold_hue_max <= 179:
            raise ValueError("OpenCV 色相必须在 0..179")
        if self.gold_min_saturation <= self.white_max_saturation:
            raise ValueError("白壳与金纹的分割区间不能重叠")
        if self.erosion_px != 1:
            raise ValueError("此基线只支持经审核的 1px 外沿腐蚀")
        if self.min_white_pixels < 4 or self.min_gold_pixels < 4:
            raise ValueError("每个证据区域至少需要 4 个像素")
        for value in (self.min_enclosed_fraction, self.min_perimeter_white_fraction):
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError("结构占比必须在 (0, 1]")


@dataclass(frozen=True)
class ShellMasks:
    """255 表示保留；silhouette 是腐蚀前轮廓，其余均不含外沿。"""

    mask: np.ndarray
    white_mask: np.ndarray
    gold_mask: np.ndarray
    silhouette: np.ndarray
    reviewed_foreground: np.ndarray


def require_bgr(image: np.ndarray) -> np.ndarray:
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or not image.size):
        raise ValueError("需要非空 uint8 BGR 图像")
    return image


def binary_mask(mask: np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    if (not isinstance(mask, np.ndarray) or mask.shape != shape or mask.ndim != 2
            or mask.dtype not in (np.dtype(np.uint8), np.dtype(bool))):
        raise ValueError(f"{name} 必须与模板同尺寸，为 bool 或 uint8 单通道")
    if mask.dtype == np.uint8 and not np.isin(mask, (0, 255)).all():
        raise ValueError(f"{name} 必须是二值 0/255；拒绝隐式解释灰度权重")
    return np.ascontiguousarray(mask > 0, dtype=np.uint8) * 255


def outline_mask(shape: tuple[int, int], outline: Sequence[Sequence[float]]) -> np.ndarray:
    """人工指定的模板局部多边形上界，不能传入整帧坐标。"""
    points = np.asarray(outline, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 3
            or not np.isfinite(points).all()):
        raise MaskBuildError("轮廓至少需要三个有限的局部坐标点")
    height, width = shape
    if (np.any(points < 0) or np.any(points[:, 0] > width - 1)
            or np.any(points[:, 1] > height - 1)):
        raise MaskBuildError("轮廓坐标超出模板裁剪区")
    result = np.zeros(shape, np.uint8)
    cv2.fillPoly(result, [np.rint(points).astype(np.int32)], 255)
    if not result.any():
        raise MaskBuildError("人工轮廓为空")
    return result


def _hull(component: np.ndarray) -> np.ndarray:
    points = cv2.findNonZero(component)
    result = np.zeros_like(component)
    if points is not None and len(points) >= 3:
        cv2.fillConvexPoly(result, cv2.convexHull(points), 255)
    return result


def _enclosed_by_white(white: np.ndarray) -> np.ndarray:
    """同一行/列上左右上下都应有真实白壳，不能仅靠凸包填出的空白。"""
    return (np.maximum.accumulate(white, axis=1)
            & np.maximum.accumulate(white[:, ::-1], axis=1)[:, ::-1]
            & np.maximum.accumulate(white, axis=0)
            & np.maximum.accumulate(white[::-1], axis=0)[::-1])


def derive_shell_masks(
    reference_bgr: np.ndarray, *, seed: tuple[float, float],
    outline: Sequence[Sequence[float]] | None = None,
    foreground_mask: np.ndarray | None = None,
    policy: MaskPolicy | None = None,
) -> ShellMasks:
    """在人工轮廓内找包围种子的连通白壳，再保留完整内壳及内部金纹。

    轮廓/前景掩膜二选一且必须显式提供。禁止用金色连通域或矩形作主体；
    裁掉底部的壳、纯金球、缺少四面白壳的兔形/地形块都应失败。
    HSV 只用于建立经人工审核的模板局部区域，匹配时不重新阈值分割图像。
    """
    require_bgr(reference_bgr)
    p = policy or MaskPolicy()
    shape = reference_bgr.shape[:2]
    if (outline is None) == (foreground_mask is None):
        raise MaskBuildError("必须且只能提供人工 outline 或 foreground_mask")
    reviewed = (outline_mask(shape, outline) if outline is not None
                else binary_mask(foreground_mask, shape, "foreground_mask"))
    if len(seed) != 2 or not all(math.isfinite(float(v)) for v in seed):
        raise MaskBuildError("必须提供有限的模板局部种子/锚点")
    sx, sy = (int(math.floor(float(v) + 0.5)) for v in seed)
    if not (0 <= sx < shape[1] and 0 <= sy < shape[0] and reviewed[sy, sx]):
        raise MaskBuildError("种子不在人工前景内部")
    hsv = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, value = cv2.split(hsv)
    white = (sat <= p.white_max_saturation) & (value >= p.white_min_value) & (reviewed > 0)
    gold = ((hue >= p.gold_hue_min) & (hue <= p.gold_hue_max)
            & (sat >= p.gold_min_saturation) & (value >= p.gold_min_value))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)
    candidates = []
    kernel = np.ones((3, 3), np.uint8)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < p.min_white_pixels:
            continue
        component = (labels == label).astype(np.uint8) * 255
        silhouette = cv2.bitwise_and(_hull(component), reviewed)
        if not silhouette[sy, sx]:
            continue
        # 触碰裁剪边界表示壳可能被截断；不能自动补全失去的下缘。
        if (silhouette[0].any() or silhouette[-1].any()
                or silhouette[:, 0].any() or silhouette[:, -1].any()):
            continue
        contours, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) != 1:
            continue
        _, _, width, height = cv2.boundingRect(contours[0])
        if not 0.40 <= width / max(height, 1) <= 1.20:
            continue
        interior = cv2.erode(silhouette, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        rim = (silhouette > 0) & (interior == 0)
        if not rim.any() or float(white[rim].mean()) < p.min_perimeter_white_fraction:
            continue
        inside_gold = (gold & (interior > 0)).astype(np.uint8)
        gc, gl, gs, _ = cv2.connectedComponentsWithStats(inside_gold, connectivity=8)
        if gc <= 1:
            continue
        gi = 1 + int(np.argmax(gs[1:, cv2.CC_STAT_AREA]))
        pattern = gl == gi
        if np.count_nonzero(pattern) < p.min_gold_pixels:
            continue
        # 金色必须被同一真实白色组件包围，而非一团光晕外套人工多边形。
        enclosed = _enclosed_by_white(component > 0)
        if float(enclosed[pattern].mean()) < p.min_enclosed_fraction:
            continue
        shell = (component > 0) & (interior > 0)
        if np.count_nonzero(shell) < p.min_white_pixels:
            continue
        gy, gx = np.nonzero(pattern)
        wy, wx = np.nonzero(shell)
        if not (wx.min() < gx.min() and wx.max() > gx.max()
                and wy.min() < gy.min() and wy.max() > gy.max()):
            continue
        # 中间的白/金过渡纹理仍保留在 composite；不把整颗蛋抠成纯金纹。
        candidates.append(ShellMasks(
            interior, shell.astype(np.uint8) * 255, pattern.astype(np.uint8) * 255,
            silhouette, reviewed.copy(),
        ))
    if len(candidates) != 1:
        raise MaskBuildError("无法唯一识别完整白壳包围的内部金纹；请审核更清晰参考帧/完整轮廓")
    return candidates[0]


def resize_masked_pixels(
    image: np.ndarray, mask: np.ndarray, white_mask: np.ndarray, gold_mask: np.ndarray,
    size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """保守重采样：所有插值贡献点必须有效，区域边界不混入壳外背景。

    图像先预乘 composite；白壳、金纹各自独立检查完整支持度。不插值已污染
    的矩形背景，不把软掩膜交给 OpenCV 当作非零全权重掩膜。
    """
    require_bgr(image)
    shape = image.shape[:2]
    masks = [binary_mask(m, shape, name) for m, name in
             ((mask, "mask"), (white_mask, "white_mask"), (gold_mask, "gold_mask"))]
    if (len(size) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in size)):
        raise ValueError("目标尺寸必须是正整数 (width, height)")
    interpolation = cv2.INTER_AREA if size[0] < shape[1] or size[1] < shape[0] else cv2.INTER_LINEAR
    weights = [cv2.resize(m.astype(np.float32) / 255, size, interpolation=interpolation) for m in masks]
    supported = [(w >= 1.0 - 1e-6) for w in weights]
    premultiplied = image.astype(np.float32) * (masks[0][:, :, None] / np.float32(255))
    numerator = cv2.resize(premultiplied, size, interpolation=interpolation)
    resized = np.zeros((*reversed(size), 3), np.uint8)
    kept = supported[0]
    values = numerator[kept] / weights[0][kept, None]
    resized[kept] = np.rint(np.clip(values, 0, 255)).astype(np.uint8)
    return (resized, kept.astype(np.uint8) * 255,
            (supported[1] & kept).astype(np.uint8) * 255,
            (supported[2] & kept).astype(np.uint8) * 255)
