"""N6 离线候选：同帧小地图结构掩膜，不接定位默认值或发现/模型确认链。

输入是小地图 BGR ROI，不是整帧；默认已经归一到 1080p 图标尺度。
颜色只产生组件候选，必须再有蛋壳内金纹、双眼孔或圆形 boss portrait
证据。未知白块、纯白兔形、帐篷/栖息地未知变体不按颜色或目录排除。
复用的结构启发式不等于类别/独立精度验收；尤其双眼孔不证明是解谜而非栖息地。
不加载模板、模型、目录或 out 文件，也不跨帧缓存识别结果。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import cv2
import numpy as np

from src.image.minimap_special_icon import (
    PUZZLE_MAX_HULL_PURPLE,
    _boss_portrait,
    _egg_shells,
    _hull_purple,
    _puzzle_rabbits,
)


@dataclass(frozen=True)
class StructuralMaskBudget:
    """有界局部复核；排除上限同时受绝对像素和 base 有效面积比例限制。"""

    max_candidates: int = 12
    max_local_pixels: int = 24_000
    max_excluded_pixels: int = 4096
    max_excluded_fraction: float = 0.20

    def __post_init__(self):
        for name, upper in (("max_candidates", 32), ("max_local_pixels", 65_536),
                            ("max_excluded_pixels", 8192)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f"{name} 必须是 1..{upper} 的整数")
        fraction = self.max_excluded_fraction
        if (isinstance(fraction, bool) or not isinstance(fraction, Real)
                or not math.isfinite(fraction) or not 0 < fraction <= 0.35):
            raise ValueError("max_excluded_fraction 必须有限且在 (0, 0.35] 内")


_DEFAULT_BUDGET = StructuralMaskBudget()


def _box_with_margin(box, margin, shape):
    x, y, w, h = box
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(shape[1], x + w + margin), min(shape[0], y + h + margin)
    return x0, y0, x1 - x0, y1 - y0


def _view(array, box):
    x, y, w, h = box
    return array[y:y + h, x:x + w]


def _fill_contour(binary, *, oval=False):
    """兔头保留耳间凹口；只有已验证包围金纹的椭圆蛋壳允许补凸包。"""
    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(binary.shape, np.uint8)
    if contours:
        if oval:
            cv2.fillConvexPoly(filled, cv2.convexHull(np.vstack(contours)), 255)
        else:
            cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled


def _paired_ears(body):
    """双眼孔之外，还需上半部实见分开的双耳，保留带两孔的白色地形。"""
    h, w = body.shape
    min_width = max(1, int(0.08 * w))
    for row in body[:max(1, int(0.45 * h))]:
        edges = np.diff(np.pad(row.astype(np.int8), (1, 1)))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        runs = [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= min_width]
        if len(runs) != 2:
            continue
        (a, b), (c, d) = runs
        if (1 <= c - b <= 0.60 * w and a + b < w < c + d
                and b - a <= 0.45 * w and d - c <= 0.45 * w):
            return True
    return False


def _body_support(roi, hsv, labels, label, local_box, scale):
    """复用 helpers 后，把命中的结构绑定回完整 ROI 的原组件，而非裁出的地形。"""
    crop = _view(roi, local_box)
    ox, oy = local_box[:2]
    matches = [("egg_shell_gold", box) for _, _, _, box in _egg_shells(crop, scale)]
    matches.extend(("rabbit_eye_structure", box) for _, box in _puzzle_rabbits(crop, scale))
    rejection = "structure_not_supported"
    for kind, box in matches:
        x, y, w, h = map(int, box)
        global_box = (x + ox, y + oy, w, h)
        sub_hsv = _view(hsv, global_box)
        own = _view(labels, global_box) == label
        level = 170 if kind == "egg_shell_gold" else 205
        white = (sub_hsv[:, :, 1] <= 90) & (sub_hsv[:, :, 2] >= level)
        # 局部复核不得把旁边的另一个组件或截断的大块亮地形当本候选。
        if not white.any() or np.count_nonzero(white & own) < 0.85 * np.count_nonzero(white):
            rejection = "component_support_mismatch"
            continue
        if kind == "rabbit_eye_structure":
            if not _paired_ears(white & own):
                rejection = "paired_ears_not_supported"
                continue
            if _hull_purple(roi, hsv, global_box, scale) > PUZZLE_MAX_HULL_PURPLE * scale * scale:
                rejection = "purple_conflict"
                continue
        support = _fill_contour(white & own, oval=kind == "egg_shell_gold")
        if support.any():
            return (kind, global_box, support), None
    return None, rejection


def _portrait_support(hsv, labels, label, box, center, scale):
    """只收强圆盘+蓝龙框证据；金/蓝颜色比本身不够，金框小 boss 暂保留。"""
    local_hsv = _view(hsv, box)
    cx, cy = center[0] - box[0], center[1] - box[1]
    if not _boss_portrait(local_hsv, (cx, cy), scale):
        return None, "portrait_structure_not_supported"
    h, s, v = local_hsv[:, :, 0], local_hsv[:, :, 1], local_hsv[:, :, 2]
    yy, xx = np.ogrid[:h.shape[0], :h.shape[1]]
    distance2 = (xx - cx) ** 2 + (yy - cy) ** 2
    neutral = ((s <= 45) & (v >= 165)).astype(np.uint8)
    n, grey_labels, stats, _ = cv2.connectedComponentsWithStats(neutral, connectivity=8)
    own = _view(labels, box) == label
    grey = np.zeros(h.shape, bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 300 * scale * scale:
            continue
        component = grey_labels == i
        if (np.count_nonzero(component & own) < 0.80 * np.count_nonzero(component)
                or np.any(component & (distance2 > (26 * scale) ** 2))):
            continue
        grey |= component
    if not grey.any():
        return None, "portrait_core_not_bounded"

    # 先在整个局部窗口量组件，再看环带；禁止先裁圆把大块蓝色地形变成龙框。
    blue = ((h >= 85) & (h <= 125) & (s >= 60) & (v >= 120)).astype(np.uint8)
    n, blue_labels, stats, _ = cv2.connectedComponentsWithStats(blue, connectivity=8)
    frame = np.zeros(h.shape, bool)
    band = (distance2 >= (18 * scale) ** 2) & (distance2 <= (32 * scale) ** 2)
    for i in range(1, n):
        x, y, w, bh, area = map(int, stats[i])
        if (area < 8 * scale * scale or x == 0 or y == 0
                or x + w == h.shape[1] or y + bh == h.shape[0]):
            continue
        component = blue_labels == i
        if np.any(component & (distance2 > (34 * scale) ** 2)):
            continue
        if np.count_nonzero(component & band) >= 8 * scale * scale:
            frame |= component
    if np.count_nonzero(frame & band) < 300 * scale * scale:
        return None, "portrait_frame_not_bounded"
    # 至少半圈的实见框，不能仅拿圆盘旁的一块蓝色地形。
    angles = np.arctan2(yy - cy, xx - cx)
    sectors = np.floor((angles + math.pi) * 4 / math.pi).astype(np.int32) % 8
    counts = np.bincount(sectors[frame & band], minlength=8)
    if np.count_nonzero(counts >= 8 * scale * scale) < 4:
        return None, "portrait_frame_incomplete"
    combined = (frame | grey).astype(np.uint8)
    # 只闭合一个像素尺度的小缝，然后填已有外轮廓，不画固定圆或整个 bbox。
    margin = max(1, round(scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    return ("boss_portrait", box, _fill_contour(combined)), None


def build_structural_mask(roi_bgr: np.ndarray, base_mask: np.ndarray | None = None, *,
                          scale: float = 1.0,
                          budget: StructuralMaskBudget = _DEFAULT_BUDGET) -> tuple[np.ndarray, dict]:
    """返回 ``(uint8_mask, diagnostics)``；0 排除、255 有效，绝不修改输入。

    ``roi_bgr`` 必须是非空 uint8 BGR 小地图 ROI（每边最多 512px）。
    ``base_mask`` 必须是同形状的二值 uint8 几何掩膜；None 等于全 255。
    ``scale`` 是相对 1080p 图标的显式尺度，不由 ROI 高度或固定屏幕坐标猜测。
    只复用本调用的图像证据；没有支持时逐像素保留 base，输出不与输入共享存储。

    超出排除面积上限时返回原 base，但 ``reject_query=True``：调用者必须拒绝
    本次查询，不能把返回的 base 当作无掩膜重试。此标记不是定位器的接受结论。
    候选/局部复核预算耗尽只停止额外识别并记 limited；未识别区域保持原样。
    不返回新发现，也不提高蛋模型的确认等级。
    """
    if (not isinstance(roi_bgr, np.ndarray) or roi_bgr.dtype != np.uint8
            or roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3
            or min(roi_bgr.shape[:2]) < 1 or max(roi_bgr.shape[:2]) > 512):
        raise ValueError("需要非空 uint8 BGR 小地图 ROI，每边不超过 512px")
    if (isinstance(scale, bool) or not isinstance(scale, Real)
            or not math.isfinite(scale) or not 0.5 <= scale <= 2.0):
        raise ValueError("scale 必须是 [0.5, 2.0] 内的有限图标尺度")
    if not isinstance(budget, StructuralMaskBudget):
        raise ValueError("budget 必须是 StructuralMaskBudget")
    scale = float(scale)
    if base_mask is None:
        base = np.full(roi_bgr.shape[:2], 255, np.uint8)
    else:
        if (not isinstance(base_mask, np.ndarray) or base_mask.dtype != np.uint8
                or base_mask.ndim != 2 or base_mask.shape != roi_bgr.shape[:2]
                or np.any((base_mask != 0) & (base_mask != 255))):
            raise ValueError("base_mask 必须是与同帧 ROI 同尺寸的 0/255 uint8 单通道掩膜")
        base = base_mask.copy()
    base_pixels = int(np.count_nonzero(base))
    diagnostics = {
        "algorithm": "aa_structural_icon_mask_v1", "scale": scale,
        "status": "unchanged", "reason": "no_supported_structure", "reject_query": False,
        "base_pixels": base_pixels, "valid_pixels": base_pixels, "excluded_pixels": 0,
        "proposed_excluded_pixels": 0, "excluded_fraction": 0.0,
        "candidate_count": 0, "checked_candidates": 0, "local_pixels": 0,
        "exclusion_limit_pixels": min(budget.max_excluded_pixels,
                                      int(base_pixels * budget.max_excluded_fraction)),
        "limits": {"max_candidates": budget.max_candidates,
                   "max_local_pixels": budget.max_local_pixels,
                   "max_excluded_pixels": budget.max_excluded_pixels,
                   "max_excluded_fraction": float(budget.max_excluded_fraction)},
        "limited": [], "recognized": [], "rejections": [],
        "unvalidated": ["tent", "habitat_identity", "gold_frame_small_boss",
                        "unseen_shell_or_glare", "independent_accuracy"],
    }
    if not base_pixels:
        diagnostics.update(status="rejected", reason="empty_base_mask", reject_query=True)
        return base, diagnostics

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    # 两个亮度层都在完整 ROI 上量组件，绝不先用 base 环/局部窗口裁出小块地形。
    # 170 层保留暗壳/头像，205 层让实见亮兔体与相连的暗花瓣分开。
    candidates = []
    seen_boxes = set()
    for level in (170, 205):
        white = ((hsv[:, :, 1] <= 90) & (hsv[:, :, 2] >= level)).astype(np.uint8)
        n, labels, stats, centers = cv2.connectedComponentsWithStats(white, connectivity=8)
        area = stats[:, cv2.CC_STAT_AREA]
        width, height = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
        inside = np.bincount(labels[base != 0], minlength=n)
        eligible = ((area >= 45 * scale * scale) & (area <= 2200 * scale * scale)
                    & (width >= 10 * scale) & (width <= 60 * scale)
                    & (height >= 14 * scale) & (height <= 64 * scale)
                    & (width >= 0.45 * height) & (width <= 1.6 * height) & (inside > 0)
                    & (stats[:, cv2.CC_STAT_LEFT] > 0) & (stats[:, cv2.CC_STAT_TOP] > 0)
                    & (stats[:, cv2.CC_STAT_LEFT] + width < base.shape[1])
                    & (stats[:, cv2.CC_STAT_TOP] + height < base.shape[0]))
        if level == 205:
            eligible &= ((area <= 650 * scale * scale) & (width <= 28 * scale)
                         & (height <= 34 * scale))
        eligible[0] = False
        for index in np.flatnonzero(eligible):
            box = tuple(map(int, stats[index, :4]))
            if box in seen_boxes:
                continue
            seen_boxes.add(box)
            candidates.append((int(area[index]), box, int(index), labels,
                               tuple(map(float, centers[index]))))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    diagnostics["candidate_count"] = len(candidates)
    if len(candidates) > budget.max_candidates:
        diagnostics["limited"].append("candidate_budget")
    blocked = np.zeros(base.shape, np.uint8)
    recognized_keys = set()
    boundary = max(1, round(scale))
    boundary_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * boundary + 1,) * 2)

    def reserve(box):
        pixels = box[2] * box[3]
        if diagnostics["local_pixels"] + pixels > budget.max_local_pixels:
            if "local_pixel_budget" not in diagnostics["limited"]:
                diagnostics["limited"].append("local_pixel_budget")
            return False
        diagnostics["local_pixels"] += pixels
        return True

    for component_area, seed_box, label, labels, center in candidates[:budget.max_candidates]:
        x, y, w, h = seed_box
        diagnostics["checked_candidates"] += 1
        match, reason = None, "structure_not_supported"
        if w <= 28 * scale and h <= 34 * scale and component_area <= 650 * scale * scale:
            local_box = _box_with_margin(seed_box, max(2, math.ceil(3 * scale)), base.shape)
            if reserve(local_box):
                match, reason = _body_support(roi_bgr, hsv, labels, label, local_box, scale)
            else:
                reason = "local_pixel_budget"
        if match is None and component_area >= 300 * scale * scale:
            radius = math.ceil(36 * scale)
            portrait_box = _box_with_margin((round(center[0]), round(center[1]), 1, 1),
                                            radius, base.shape)
            if reserve(portrait_box):
                match, portrait_reason = _portrait_support(hsv, labels, label, portrait_box,
                                                          center, scale)
                if reason == "structure_not_supported":
                    reason = portrait_reason
            else:
                reason = "local_pixel_budget"
        if match is None:
            diagnostics["rejections"].append({"bbox": list(seed_box), "reason": reason})
            continue
        kind, box, support = match
        sx, sy, sw, sh = cv2.boundingRect(support)
        support = support[sy:sy + sh, sx:sx + sw]
        box = (box[0] + sx, box[1] + sy, sw, sh)
        padded_box = _box_with_margin(box, boundary, base.shape)
        patch = np.zeros((padded_box[3], padded_box[2]), np.uint8)
        dx, dy = box[0] - padded_box[0], box[1] - padded_box[1]
        patch[dy:dy + box[3], dx:dx + box[2]] = support
        # 仅有效几何内的实见结构可以长出有限边界；环外结构不向环内渗入。
        patch = cv2.bitwise_and(patch, _view(base, padded_box))
        patch = cv2.dilate(patch, boundary_kernel)
        patch = cv2.bitwise_and(patch, _view(base, padded_box))
        target = _view(blocked, padded_box)
        cv2.bitwise_or(target, patch, dst=target)
        # 亮度层可以复核同一目标；仅输出按 kind+bbox 去重，像素 OR 与复核预算不变。
        # 单条面积取首次见证；全帧实际排除面积仍由 blocked 的像素并集计算。
        recognition_key = (kind, box)
        if recognition_key not in recognized_keys:
            recognized_keys.add(recognition_key)
            diagnostics["recognized"].append({"kind": kind, "bbox": list(box),
                                               "source": "same_frame_component",
                                               "support_pixels": int(np.count_nonzero(support)),
                                               "excluded_pixels": int(np.count_nonzero(patch))})

    proposed = int(np.count_nonzero(blocked))
    diagnostics["proposed_excluded_pixels"] = proposed
    if proposed > diagnostics["exclusion_limit_pixels"]:
        diagnostics.update(status="rejected", reason="heavy_occlusion_exclusion_budget",
                           reject_query=True)
        return base, diagnostics
    if proposed:
        result = cv2.bitwise_and(base, cv2.bitwise_not(blocked))
        diagnostics.update(status="masked", reason="supported_structures",
                           valid_pixels=base_pixels - proposed, excluded_pixels=proposed,
                           excluded_fraction=proposed / base_pixels)
        return result, diagnostics
    if diagnostics["limited"]:
        diagnostics["reason"] = "processing_budget_without_support"
    return base, diagnostics
