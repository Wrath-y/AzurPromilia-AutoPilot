"""特殊奇波图像入口：优先独立 CNN，缺少权重或显式回退时保留8×8布局基线。

坐标仅为屏幕像素；调用方须先确认世界HUD，损坏模型不会静默转回颜色规则。
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import math
import os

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
    """统一特殊图标入口；旧8×8基线仅用于缺权重或明确回退。

    CNN确认类别与旧布局匹配分别报告来源，均只提供屏幕图标证据。
    """
    MAX_ERROR = .035  # 适度放宽容差以适应呼吸闪烁（由底部金橙底座强拓扑排除蓝羽西格尼）
    MAX_YELLOW_FRACTION = 12 / 64

    def __init__(self, template_path=None, *, model_path=None):
        path = Path(template_path) if template_path else ASSET_DIR / "special_kibo_core8_source.png"
        self.template = None
        self._templates = {}
        self._cnn = None
        self.cnn_enabled = False
        self.cnn_selected = False
        self.cnn_rejected = []
        self.cnn_diagnostics = {}
        # 显式 False 或环境选择 legacy 可独立回退；不改变蛋识别设置。
        rollback = model_path is False or os.environ.get("APAP_SPECIAL_ICON_DETECTOR", "").lower() == "legacy"
        weights = Path(model_path) if model_path not in (None, False) else path.with_name("special_kibo_cnn.npz")
        self.cnn_status = dict(state="legacy_requested" if rollback else "weights_missing",
            enabled=False, selected=False, effective="legacy_color+core8",
            model_path=str(weights), model_sha256=None, version="special-icon-cnn-v1")
        if not rollback:
            try:
                present = weights.exists()
                if not present and model_path is None:
                    from skibo.desktop import resource_root
                    weights = resource_root() / "assets/map/special_kibo_cnn.npz"
                    self.cnn_status["model_path"] = str(weights)
                    present = weights.exists()
                if present:
                    self.cnn_selected = True
                    self.cnn_status.update(selected=True, effective="disabled_error")
                    if not weights.is_file() or not 0 < weights.stat().st_size <= 8_000_000:
                        raise ValueError("特殊奇波 CNN 模型文件大小或类型无效")
                    from src.perception.icon_cnn4 import IconCnn4Classifier
                    from src.perception.special_icon_cnn import SpecialIconCnnDetector
                    self.cnn_status["model_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
                    classifier = IconCnn4Classifier.load(weights)
                    self._cnn = SpecialIconCnnDetector(classifier, model_sha256=self.cnn_status["model_sha256"])
                    self.cnn_enabled = True
                    self.cnn_status.update(state="ready", enabled=True, effective="cnn4_special_only",
                        classes=list(classifier.classes), probability_threshold=self._cnn.probability_threshold,
                        margin_threshold=self._cnn.margin_threshold)
            except Exception as exc:
                # 损坏或不可读的现存模型明确停用该类别；不能静默走旧颜色旁路。
                self.cnn_selected = True
                self.cnn_status.update(state="load_error", selected=True, enabled=False,
                    effective="disabled_error", error=f"{type(exc).__name__}: {exc}")
        if not self.cnn_selected:
            self.template = read_image(path)
            if self.template is None or self.template.shape != (8, 8, 3) or self.template.dtype != np.uint8:
                raise ValueError(f"特殊奇波8×8 BGR模板不可用，检测已禁用：{path}")

    @property
    def status(self):
        """返回实际选择；模型只在构造阶段读盘，不在每帧重载。"""
        return dict(self.cnn_status)

    def _scaled(self, scale):
        size = max(4, round(8 * scale))
        if size not in self._templates:
            self._templates[size] = cv2.resize(self.template, (size, size)).astype(np.float32)
        return self._templates[size]

    def detect(self, frame, *, world_visible=False):
        self.cnn_rejected = []
        self.cnn_diagnostics = {}
        if self.cnn_selected:
            if not self.cnn_enabled:
                return []
            try:
                icons = self._cnn.detect(frame, world_visible=world_visible)
                self.cnn_rejected = list(self._cnn.rejected)
                self.cnn_diagnostics = dict(self._cnn.last_diagnostics)
                self.cnn_status.update(state="ready", effective="cnn4_special_only")
                self.cnn_status.pop("error", None)
                return icons
            except Exception as exc:
                self.cnn_status.update(state="inference_error", effective="disabled_error",
                    error=f"{type(exc).__name__}: {exc}")
                return []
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
