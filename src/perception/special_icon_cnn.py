"""特殊奇波四分类 CNN 的纯图像入口；不读文件、不捕获、不创建线程。

颜色连通体和旧遮光候选只提供搜索位置，类别完全由已载入的 CNN 决定。
蛋类输出只作为特殊奇波的反证，不进入蛋发现链。
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from src.image.minimap_special_icon import (
    _purple_glare_mask, _purple_mask, detect_special_minimap, minimap_icon_edge_clamped,
    minimap_icon_geometry, minimap_icon_rejection,
)
from src.perception.icon_cnn4 import CLASSES_4, crop_icon_patch

VERSION = "special-icon-cnn-v1"
PROBABILITY_THRESHOLD = .90
MARGIN_THRESHOLD = .55
SUSPECT_PROBABILITY_THRESHOLD = .45
SUSPECT_MARGIN_THRESHOLD = .15
MAX_CANDIDATES = 24
NMS_RADIUS_PX = 17.
REFINEMENT_OFFSETS = ((0., 0.), (-3., 0.), (3., 0.), (0., -3.), (0., 3.))


@dataclass(frozen=True)
class SpecialCnnObservation:
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    confidence: float
    edge_clamped: bool
    pixel_offset: tuple[float, float]
    bearing_deg: float
    # 共享跟踪器以 clear 表示新的严格类别 witness；CNN 概率已在本层通过。
    mode: str = "clear"


def propose_special_centers(frame):
    """有界小地图提案；无模板依赖、无固定目标坐标。"""
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3
            or frame.dtype != np.uint8 or min(frame.shape[:2]) < 32):
        return []
    height, width = frame.shape[:2]
    scale = height / 1080.
    (cx, cy), radius = minimap_icon_geometry(width, height)
    reach = radius + 20 * scale
    x0, y0 = max(0, math.floor(cx-reach)), max(0, math.floor(cy-reach))
    x1, y1 = min(width, math.ceil(cx+reach)), min(height, math.ceil(cy+reach))
    roi = frame[y0:y1, x0:x1, :3]
    if roi.size == 0:
        return []
    proposals = []

    def add(center, source, area=0, glare=None):
        center = tuple(map(float, center))
        if (len(proposals) < MAX_CANDIDATES and minimap_icon_rejection(center, frame.shape) is None
                and all(math.dist(center, row["center"]) > 6*scale for row in proposals)):
            row = dict(center=center, source=source, area_pixels=int(area))
            if glare is not None:
                row['glare_evidence'] = glare
            proposals.append(row)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 中性光斑提案不依赖紫色残迹或旧类别规则；先发现位置，清晰后才归类。
    white = (hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 242)
    count, _, white_stats, white_centers = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
    blobs = []
    for index in range(1, count):
        _, _, w, h, area = map(int, white_stats[index])
        center = (float(white_centers[index][0]+x0), float(white_centers[index][1]+y0))
        if (40*scale*scale <= area <= 900*scale*scale and min(w, h) >= 8*scale
                and max(w, h) <= 40*scale and .5 <= w/max(1, h) <= 2.
                and minimap_icon_rejection(center, frame.shape) is None):
            blobs.append((area, center))
    for area, center in sorted(blobs, key=lambda row: -row[0])[:MAX_CANDIDATES]:
        glare = ambiguous_glare_evidence(frame, center)
        if glare is not None:
            add(tuple(glare['center']), 'glare_blob', area, glare)
    # 呼吸初期可能只有空心金环；拓扑必须是近圆外环包围孔洞，仅记录未知位置。
    h, s, v = cv2.split(hsv)
    bright = (v >= 235) & ((s <= 60) | ((h >= 10) & (h <= 45) & (s >= 40)))
    contours, hierarchy = cv2.findContours(bright.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    rings = []
    for index, contour in enumerate(contours):
        child = int(hierarchy[0, index, 2]) if hierarchy is not None else -1
        if child < 0 or hierarchy[0, index, 3] >= 0:
            continue
        bx, by, w, bh = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        hole = float(cv2.contourArea(contours[child]))
        circularity = 4*math.pi*area/max(1., perimeter*perimeter)
        if (not 8*scale <= min(w, bh) or max(w, bh) > 38*scale
                or not .72 <= w/max(1, bh) <= 1.38 or circularity < .72
                or not .20 <= hole/max(1., area) <= .80):
            continue
        moments = cv2.moments(contour)
        if moments['m00'] <= 0:
            continue
        center = (moments['m10']/moments['m00']+x0, moments['m01']/moments['m00']+y0)
        local = bright[by:by+bh, bx:bx+w]
        warm = ((h[by:by+bh, bx:bx+w] >= 10) & (h[by:by+bh, bx:bx+w] <= 45)
                & (s[by:by+bh, bx:bx+w] >= 40))
        if not local.any() or float(warm[local].mean()) < .55:
            continue
        rings.append((area, center, circularity, hole/area))
    for area, center, circularity, hole_fraction in sorted(rings, key=lambda row: -row[0])[:MAX_CANDIDATES]:
        add(center, 'glare_blob', area, dict(status='ambiguous_glare', center=list(center),
            shape='golden_ring', circularity=circularity, hole_fraction=hole_fraction))
    for icon in detect_special_minimap(frame, world_visible=True):
        add(icon.center, "color_" + icon.mode)
        if len(proposals) >= MAX_CANDIDATES:
            return proposals
    mask = _purple_glare_mask(roi, hsv)
    # 一像素级膨胀连接兔身的抗锯齿裂缝；中心仍按原始紫色像素求取。
    kernel = np.ones((2*max(1, round(scale))+1,)*2, np.uint8)
    joined = cv2.dilate(mask.astype(np.uint8), kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    components = []
    for index in range(1, n):
        x, y, w, h, _ = map(int, stats[index])
        if not (3*scale <= w <= 42*scale and 4*scale <= h <= 48*scale):
            continue
        yy, xx = np.nonzero(mask[y:y+h, x:x+w] & (labels[y:y+h, x:x+w] == index))
        if not max(3, round(3*scale*scale)) <= len(xx) <= 900*scale*scale:
            continue
        components.append((len(xx), (float(xx.mean()+x+x0), float(yy.mean()+y+y0))))
    for area, center in sorted(components, key=lambda row: -row[0]):
        add(center, "purple_component", area)
        if len(proposals) >= MAX_CANDIDATES:
            break
    return proposals


def ambiguous_glare_evidence(frame, center):
    """白色中心被暖金环淹没时只报未知提案，不能单凭CNN峰值建立新类别。

    同时要求足够大的近圆白色连通体、中心洗白比例、局部紫纹缺失和外圈暖光；
    单独的淡紫/低饱和度不会触发。旧轨迹是否连续仍由共享跟踪器实测图像决定。
    """
    scale = frame.shape[0]/1080.
    reach = max(12, math.ceil(42*scale))
    x, y = center
    x0, y0 = max(0, int(x-reach)), max(0, int(y-reach))
    roi = frame[y0:min(frame.shape[0], math.ceil(y+reach)),
                x0:min(frame.shape[1], math.ceil(x+reach)), :3]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    white = (s <= 60) & (v >= 242)
    purple = _purple_mask(roi, hsv)
    warm = (h >= 10) & (h <= 50) & (s >= 30) & (v >= 160)
    n, _, stats, centers = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
    yy, xx = np.ogrid[:roi.shape[0], :roi.shape[1]]
    for index in range(1, n):
        _, _, w, height, area = map(int, stats[index])
        gx, gy = centers[index]
        if (not 40*scale*scale <= area <= 900*scale*scale
                or not 8*scale <= min(w, height) or not max(w, height) <= 40*scale
                or not .5 <= w/max(1, height) <= 2.
                or math.dist((gx+x0, gy+y0), center) > 18*scale):
            continue
        distance = (xx-gx)**2+(yy-gy)**2
        core = distance <= (6*scale)**2
        ring = (distance >= (8*scale)**2) & (distance <= (25*scale)**2)
        if not core.any() or not ring.any():
            continue
        white_fraction = float(white[core].mean())
        purple_pixels = int((purple & core).sum())
        warm_fraction = float(warm[ring].mean())
        if white_fraction >= .40 and purple_pixels <= max(3, round(3*scale*scale)) and warm_fraction >= .55:
            return dict(status='ambiguous_glare', center=[float(gx+x0), float(gy+y0)],
                white_core_fraction=white_fraction, purple_core_pixels=purple_pixels,
                warm_ring_fraction=warm_fraction, white_component_area=area)
    return None


class SpecialIconCnnDetector:
    """模型由调用方一次载入；每帧最多24位置×5微移，一次批量推理。"""

    def __init__(self, classifier, *, model_sha256=None,
                 probability_threshold=PROBABILITY_THRESHOLD, margin_threshold=MARGIN_THRESHOLD):
        if tuple(classifier.classes) != CLASSES_4:
            raise ValueError("特殊奇波 CNN 类别顺序不匹配")
        if not (0 < probability_threshold <= 1 and 0 <= margin_threshold <= 1):
            raise ValueError("特殊奇波 CNN 门限无效")
        self.classifier = classifier
        self.model_sha256 = model_sha256
        self.probability_threshold = float(probability_threshold)
        self.margin_threshold = float(margin_threshold)
        self.rejected = []
        self.last_diagnostics = {}

    def detect(self, frame, *, world_visible=False):
        self.rejected = []
        self.last_diagnostics = dict(version=VERSION, candidates=0, patches=0, accepted=0, negative=0)
        if not world_visible:
            return []
        proposals = propose_special_centers(frame)
        neutral = []
        clear_proposals = []
        for proposal in proposals:
            glare = proposal.get('glare_evidence') or ambiguous_glare_evidence(frame, proposal['center'])
            if glare is None:
                clear_proposals.append(proposal)
            elif all(math.dist(glare['center'], previous['center']) > 6*frame.shape[0]/1080. for previous in neutral):
                neutral.append(dict(glare, proposal_center=list(proposal['center']),
                                    proposal_source=proposal['source'], class_witness=False))
        self.last_diagnostics.update(neutral_candidates=neutral, proposed=len(proposals))
        # 同一光斑的偏心提案也不能绕过未知相位门；界限为既有NMS加中心微移范围。
        proposals = [proposal for proposal in clear_proposals if all(
            math.dist(proposal['center'], row['center']) > (NMS_RADIUS_PX+3)*frame.shape[0]/1080.
            for row in neutral)]
        if not proposals:
            return []
        scale = frame.shape[0]/1080.
        patches, locations = [], []
        for index, proposal in enumerate(proposals):
            cx, cy = proposal["center"]
            for dx, dy in REFINEMENT_OFFSETS:
                center = (cx+dx*scale, cy+dy*scale)
                if minimap_icon_rejection(center, frame.shape) is not None:
                    continue
                patch = crop_icon_patch(frame, center, radius_px=16.)
                if patch is not None:
                    patches.append(patch)
                    locations.append((index, center, dx == 0 and dy == 0))
        self.last_diagnostics.update(candidates=len(proposals), patches=len(patches))
        if not patches:
            return []
        predictions = self.classifier.predict_batch(np.stack(patches))
        if len(predictions) != len(patches):
            raise ValueError("特殊奇波 CNN 批量输出数量不匹配")
        grouped = [[] for _ in proposals]
        for (index, center, central), prediction in zip(locations, predictions):
            if (prediction.label not in CLASSES_4
                    or not math.isfinite(prediction.confidence) or not 0 <= prediction.confidence <= 1
                    or not math.isfinite(prediction.margin) or not 0 <= prediction.margin <= 1):
                raise ValueError("特殊奇波 CNN 输出无效")
            grouped[index].append((center, central, prediction))
        found, suspected_raw, negative, rows = [], [], [], []
        map_center, _ = minimap_icon_geometry(frame.shape[1], frame.shape[0])
        for proposal, group in zip(proposals, grouped):
            qualified = [(xy, p) for xy, _, p in group
                         if p.label == "special_kibo" and p.confidence >= self.probability_threshold
                         and p.margin >= self.margin_threshold]
            borderline = [(xy, p) for xy, _, p in group
                          if p.label == "special_kibo" and p.confidence >= SUSPECT_PROBABILITY_THRESHOLD
                          and p.margin >= SUSPECT_MARGIN_THRESHOLD]
            central = next((p for _, is_center, p in group if is_center), None)
            if qualified:
                center, prediction = max(qualified, key=lambda row: (row[1].confidence, row[1].margin))
                dx, dy = center[0]-map_center[0], center[1]-map_center[1]
                half = max(6., 16.*scale)
                bbox = (round(center[0]-half), round(center[1]-half), round(2*half), round(2*half))
                found.append(SpecialCnnObservation(center, bbox, float(prediction.confidence),
                    minimap_icon_edge_clamped((dx, dy), scale=scale), (dx, dy),
                    math.degrees(math.atan2(dx, -dy)) % 360))
            elif (central is not None and central.label in ("egg", "other_icon")
                    and central.confidence >= self.probability_threshold and central.margin >= self.margin_threshold):
                negative.append((proposal["center"], "cnn", "cnn_" + central.label))
            elif borderline:
                center, prediction = max(borderline, key=lambda row: (row[1].confidence, row[1].margin))
                suspected_raw.append(dict(center=[float(center[0]), float(center[1])],
                    confidence=float(prediction.confidence), margin=float(prediction.margin),
                    proposal=proposal["source"]))
            rows.append(dict(center=list(proposal["center"]), proposal=proposal["source"],
                central_label=central.label if central else None,
                central_probability=float(central.confidence) if central else None,
                central_margin=float(central.margin) if central else None,
                special_qualified=bool(qualified)))
        selected = []
        for icon in sorted(found, key=lambda row: row.confidence, reverse=True):
            if all(math.dist(icon.center, other.center) > NMS_RADIUS_PX*scale for other in selected):
                selected.append(icon)
        suspected_selected = []
        for row in sorted(suspected_raw, key=lambda r: r['confidence'], reverse=True):
            if (all(math.dist(row['center'], icon.center) > NMS_RADIUS_PX*scale for icon in selected)
                    and all(math.dist(row['center'], other['center']) > NMS_RADIUS_PX*scale for other in suspected_selected)):
                suspected_selected.append(row)
        # 相邻微移的不同解释不能撤销同一帧已通过的图标；只交付独立的明确反证。
        self.rejected = [row for row in negative
                         if all(math.dist(row[0], icon.center) > NMS_RADIUS_PX*scale for icon in selected)]
        self.last_diagnostics.update(accepted=len(selected), negative=len(self.rejected),
                                     suspected_specials=suspected_selected, proposals=rows)
        return selected
