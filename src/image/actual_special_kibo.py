"""Sample-calibrated 8x8 BGR layout matching, without a full-icon fallback.

Coordinates are screen pixels, not precise world coordinates or creature identity.
Caller must establish world HUD state; big-map frames are never searched.
"""
from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np

from src.image.detection_assets import read_image
from src.image.minimap_special_icon import (
    can_exclude_special_minimap, minimap_icon_edge_clamped, minimap_icon_geometry,
)

ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "map"


@dataclass(frozen=True)
class IconObservation:
    center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    confidence: float
    edge_clamped: bool
    pixel_offset: tuple[float, float]
    bearing_deg: float  # clockwise from north


class ActualSpecialKiboDetector:
    """Single-frame layout evidence; at most 18.75% yellow corruption is ignored.

    Remaining pixels must match in color AND spatial layout. An inward/outward
    ring can obscure too much evidence: this is bounded tolerance, not immunity.
    The (+1,-1) patch-to-icon anchor is calibrated on only the two source-fixture
    icons. bbox describes the patch; edge support uses the historical icon size.
    """
    MAX_ERROR = .035  # 适度放宽容差以适应呼吸闪烁（由底部金橙底座强拓扑排除蓝羽西格尼）
    MAX_YELLOW_FRACTION = 12 / 64

    def __init__(self, template_path=None):
        path = Path(template_path) if template_path else ASSET_DIR / "special_kibo_core8_source.png"
        self.template = read_image(path)
        if self.template is None or self.template.shape != (8, 8, 3) or self.template.dtype != np.uint8:
            raise ValueError(f"特殊奇波8×8 BGR模板不可用，检测已禁用：{path}")
        self._templates = {}

    def _scaled(self, scale):
        size = max(4, round(8 * scale))
        if size not in self._templates:
            self._templates[size] = cv2.resize(self.template, (size, size)).astype(np.float32)
        return self._templates[size]

    def detect(self, frame, *, world_visible=False):
        if not world_visible or frame is None or frame.ndim != 3 or frame.shape[2] < 3:
            return []
        height, width = frame.shape[:2]
        scale = height / 1080
        (cx, cy), radius = minimap_icon_geometry(width, height)
        padding = 22 * scale
        x0, y0 = max(0, int(cx-radius-padding)), max(0, int(cy-radius-padding))
        x1, y1 = min(width, math.ceil(cx+radius+padding)), min(height, math.ceil(cy+radius+padding))
        roi = np.ascontiguousarray(frame[y0:y1, x0:x1, :3])
        template = self._scaled(scale)
        th, tw = template.shape[:2]
        if th > roi.shape[0] or tw > roi.shape[1]:
            return []
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        yellow = ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 40)
                  & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 140))
        image = roi.astype(np.float32)
        if np.any(yellow):
            # Exclude only explicitly yellow pixels, never arbitrary bad pixels.
            # Sliding masked normalized squared error keeps the original layout.
            keep = (~yellow).astype(np.float32)
            ones = np.ones((th, tw), np.float32)
            count = cv2.matchTemplate(keep, ones, cv2.TM_CCORR)
            image_energy = cv2.matchTemplate(np.sum(image * image, axis=2) * keep, ones, cv2.TM_CCORR)
            template_energy = cv2.matchTemplate(keep, np.sum(template * template, axis=2), cv2.TM_CCORR)
            cross = cv2.matchTemplate(image * keep[:, :, None], template, cv2.TM_CCORR)
            response = np.maximum(0, image_energy + template_energy - 2 * cross) / np.sqrt(
                np.maximum(1, image_energy * template_energy))
            response[count < th * tw * (1-self.MAX_YELLOW_FRACTION) - .01] = 2
        else:
            response = cv2.matchTemplate(image, template, cv2.TM_SQDIFF_NORMED)
        response = np.nan_to_num(response, nan=2., posinf=2., neginf=2.)
        candidates = []
        for _ in range(32):
            error, _, loc, _ = cv2.minMaxLoc(response)
            if error > self.MAX_ERROR:
                break
            x, y = loc
            cv2.circle(response, loc, max(3, round(7*scale)), 2., -1)
            valid = ~yellow[y:y+th, x:x+tw]
            # Retain evidence throughout the core, not just one unoccluded corner.
            if any(np.mean(q) < .5 for q in (valid[:th//2, :tw//2], valid[:th//2, tw//2:],
                                            valid[th//2:, :tw//2], valid[th//2:, tw//2:])):
                continue
            patch = image[y:y+th, x:x+tw]
            a, b = patch[valid], template[valid]
            # Per-channel spatial centering rejects pure colors and flat terrain.
            a, b = a-a.mean(axis=0), b-b.mean(axis=0)
            correlation = float(np.sum(a*b) / max(1., np.sqrt(np.sum(a*a)*np.sum(b*b))))
            if correlation < .65:
                continue
            px, py = x+x0+tw/2+scale, y+y0+th/2-scale
            dx, dy = px-cx, py-cy
            radial = math.hypot(dx, dy)
            if radial > radius + 5*scale:
                continue

            # 验证紫兔身下方是否存在紧邻相切的暖橙金底座（彻底排除蓝羽西格尼等无底座蓝羽水禽）
            pad_y0 = int(y + th + 1 * scale)
            pad_y1 = min(roi.shape[0], math.ceil(y + th + 22 * scale))
            pad_x0 = max(0, int(x - 10 * scale))
            pad_x1 = min(roi.shape[1], math.ceil(x + tw + 10 * scale))
            has_pad = False
            if pad_y1 > pad_y0 and pad_x1 > pad_x0:
                sub_hsv = hsv[pad_y0:pad_y1, pad_x0:pad_x1]
                orange_pixels = ((sub_hsv[:, :, 0] >= 5) & (sub_hsv[:, :, 0] <= 35) &
                                 (sub_hsv[:, :, 1] >= 80) & (sub_hsv[:, :, 2] >= 105))
                if int(orange_pixels.sum()) >= max(3, round(5 * scale * scale)):
                    has_pad = True
            # 如果没有金橙底座，且不是被眩光强覆盖，则判定为蓝羽西格尼/杂色噪点排除
            if not has_pad and float(np.mean(yellow[y:y+th, x:x+tw])) < 0.25:
                continue

            # The tiny patch is a sentinel, not class identity. Never let a
            # clear enclosing egg shell or white puzzle rabbit become SPECIAL.
            # Ambiguous/partly obscured purple stays eligible (recall priority).
            if can_exclude_special_minimap(frame, (px, py), world_visible=world_visible):
                continue
            edge = minimap_icon_edge_clamped((dx, dy), scale=scale)
            confidence = float((1-error) * max(0, correlation) * np.mean(valid))
            candidates.append(IconObservation((px, py), (x+x0, y+y0, tw, th),
                confidence, edge, (dx, dy), math.degrees(math.atan2(dx, -dy)) % 360))
        selected = []
        for item in sorted(candidates, key=lambda d: d.confidence, reverse=True):
            if all(math.dist(item.center, other.center) > 17*scale for other in selected):
                selected.append(item)
        return selected
