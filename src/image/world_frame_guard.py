"""短测世界图标复核：固定标注位置的结构与绝对白亮，不能单独授权输入。"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math

import cv2
import numpy as np

from src.image.hsv_config import HSVRange


@dataclass(frozen=True)
class WorldHudEvidence:
    accepted: bool = False
    gray_score: float = 0.
    white_core_fraction: float = 0.
    position: tuple[int, int] | None = None
    reason: str = 'invalid_template_or_frame'

    def to_dict(self):
        return asdict(self)


def _white(image):
    lower, upper = HSVRange.WHITE[0]
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV),
                       np.asarray(lower, np.uint8), np.asarray(upper, np.uint8)) > 0


def check_world_hud(frame, template, bbox):
    """只搜索COCO图标原位置±2px，不全图找相似物；灰度和白核心两门均须通过。

    灰度相关抗背景色，但对整体变暗不敏感。白核心沿用原WHITE范围、不做闭运算，
    只测模板已有白像素的覆盖；多出的白天空不冒充图标，仍须结构相关≥0.8。
    """
    empty = WorldHudEvidence()
    if any(not isinstance(image, np.ndarray) or image.dtype != np.uint8
           or image.ndim != 3 or image.shape[2] != 3 for image in (frame, template)):
        return empty
    if (not isinstance(bbox, (tuple, list)) or len(bbox) != 4
            or any(type(v) is not int for v in bbox)):
        return empty
    x, y, width, height = bbox
    if (min(width, height) < 3 or template.shape[:2] != (height, width)
            or width > 128 or height > 128 or x < 0 or y < 0
            or x+width > frame.shape[1] or y+height > frame.shape[0]):
        return empty
    reference = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    core = _white(template)
    if np.std(reference) <= 1. or np.count_nonzero(core) < 12:
        return empty
    x0, y0 = max(0, x-2), max(0, y-2)
    x1, y1 = min(frame.shape[1], x+width+2), min(frame.shape[0], y+height+2)
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    response = cv2.matchTemplate(gray, reference, cv2.TM_CCOEFF_NORMED)
    evidence = []
    white = _white(frame[y0:y1, x0:x1])
    mass = int(np.count_nonzero(core))
    for dy, dx in np.ndindex(response.shape):
        score = float(response[dy, dx])
        if not math.isfinite(score):
            continue
        fraction = float(np.count_nonzero(white[dy:dy+height, dx:dx+width] & core))/mass
        textured = float(np.std(gray[dy:dy+height, dx:dx+width])) > 1.
        reason = ('flat_candidate' if not textured else 'structure_mismatch' if score < .8
                  else 'white_core_missing' if fraction < .8 else 'structure_and_white_core')
        evidence.append(WorldHudEvidence(reason == 'structure_and_white_core', score, fraction,
                                         (x0+dx, y0+dy), reason))
    return max(evidence, key=lambda value: (value.accepted, value.gray_score), default=empty)


WORLD_ESC_ICON_BBOX = (40, 31, 24, 24)
WORLD_ESC_ICON_REL = 'images/world_esc_icon_core.png'


def load_world_esc_template(assets_dir):
    """加载公测大世界左上角菜单图标局部核心模板；缺失时返回 (None, None)。"""
    from pathlib import Path
    path = Path(assets_dir) / WORLD_ESC_ICON_REL
    if not path.is_file():
        return None, None
    data = np.fromfile(str(path), dtype=np.uint8)
    tpl = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if tpl is None or tpl.shape[:2] != (WORLD_ESC_ICON_BBOX[3], WORLD_ESC_ICON_BBOX[2]):
        return None, None
    return tpl, WORLD_ESC_ICON_BBOX


def has_world_esc_text(texts) -> bool:
    """左上角 OCR 文本中是否包含 Esc 提示字样（兼容大小写与轻微粘连）。"""
    for item in texts or ():
        raw = item[0] if isinstance(item, (tuple, list)) and item else item
        if isinstance(raw, str) and 'esc' in ''.join(raw.split()).casefold():
            return True
    return False


def check_world_esc_hud(frame, template, bbox=WORLD_ESC_ICON_BBOX, texts=()):
    """公测大世界界面判定：左上角图标局部核心 + 左上角 Esc 字样双门复核。"""
    ev = check_world_hud(frame, template, bbox)
    if not ev.accepted:
        return ev
    if texts is not None and not has_world_esc_text(texts):
        return WorldHudEvidence(False, ev.gray_score, ev.white_core_fraction, ev.position, 'esc_text_missing')
    return WorldHudEvidence(True, ev.gray_score, ev.white_core_fraction, ev.position, 'esc_icon_and_text')


def world_frame_allowed(screen_kind, screen_source, ocr_last_call, white_score, structure):
    """保留原OCR界面与白色模板成功路径；仅在白色背景污染时增加结构复核。"""
    if screen_kind != 'world' or screen_source != 'ocr' or ocr_last_call not in ('ok', 'empty'):
        return False
    white_ok = (type(white_score) in (int, float) and math.isfinite(white_score) and white_score >= .8)
    return white_ok or (isinstance(structure, WorldHudEvidence) and structure.accepted)
