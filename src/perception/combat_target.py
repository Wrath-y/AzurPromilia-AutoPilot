"""视觉索敌与战斗血条追踪（零 OCR 亚毫秒级定位 + 可选极小 ROI 微 OCR 名字筛选）。

基于 1080p 实机头顶 UI 标定：
1. 未进战奇波头顶：右侧高亮青蓝圆环（HSV H∈[92,106], S≥145, V≥160，近处 63×63px，远处可小至 16~22px）
   + 环内白色缺口卡片模板匹配（圆形掩膜 TM_CCOEFF_NORMED，远处 22px 实测 0.825）；
2. 进战敌方血条：高亮珊瑚红水平长条（H∈[0,9]∪[171,180]）+ 下方紧贴细白破防条，
   同时输出血条中心坐标与剩余血量比例（红条宽度 / 破防条总宽）；
3. 若指定目标物种名，仅在命中青蓝环后裁出其左下方极小文字框做 2× 放大微 OCR。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import cv2
import numpy as np


_RING_TMPL_CACHE: tuple[np.ndarray, np.ndarray] | None = None


@dataclass(frozen=True)
class NameplateHit:
    cx: float
    cy: float
    diameter: float
    score: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in full frame


@dataclass(frozen=True)
class HpBarHit:
    cx: float
    cy: float
    width: int
    total_width: int
    hp_ratio: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in full frame


def _load_ring_template() -> tuple[np.ndarray, np.ndarray] | None:
    global _RING_TMPL_CACHE
    if _RING_TMPL_CACHE is not None:
        return _RING_TMPL_CACHE
    candidates = [
        Path.cwd() / 'assets' / 'map' / 'kibo_nameplate_ring.png',
        Path(__file__).resolve().parents[2] / 'assets' / 'map' / 'kibo_nameplate_ring.png',
    ]
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        candidates.insert(0, Path(meipass) / 'assets' / 'map' / 'kibo_nameplate_ring.png')
    for p in candidates:
        if p.is_file():
            raw = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is not None and raw.ndim == 3 and raw.shape[2] == 4:
                bgr = raw[:, :, :3].copy()
                mask = (raw[:, :, 3] >= 128).astype(np.uint8) * 255
                _RING_TMPL_CACHE = (bgr, mask)
                return _RING_TMPL_CACHE
    return None


def detect_kibo_nameplates(
    frame: np.ndarray,
    *,
    roi: tuple[float, float, float, float] | None = (0.18, 0.08, 0.82, 0.84),
    min_score: float = 0.56,
    min_diameter: int = 15,
    max_diameter: int = 84,
) -> list[NameplateHit]:
    """检测画面中未进战奇波头顶的青蓝圆环名牌（按距离屏幕中心由近到远排序）。"""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return []
    tmpl_pair = _load_ring_template()
    if tmpl_pair is None:
        return []
    tmpl_bgr, tmpl_mask = tmpl_pair
    fh, fw = frame.shape[:2]
    if roi is not None and fw >= 640 and fh >= 360:
        x0 = max(0, int(round(fw * roi[0])))
        y0 = max(0, int(round(fh * roi[1])))
        x1 = min(fw, int(round(fw * roi[2])))
        y1 = min(fh, int(round(fh * roi[3])))
    else:
        x0, y0, x1, y1 = 0, 0, fw, fh
    sub = frame[y0:y1, x0:x1]
    if sub.size == 0:
        return []

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, (92, 145, 160), (106, 255, 255))
    # 轻微闭运算弥合远处细圆环 1px 断点
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cyan_closed = cv2.morphologyEx(cyan, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(cyan_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    hits: list[NameplateHit] = []
    sh, sw = sub.shape[:2]
    for c in cnts:
        bx, by, bw, bh = cv2.boundingRect(c)
        d = max(bw, bh)
        if not (min_diameter <= d <= max_diameter):
            continue
        aspect = bw / max(1.0, float(bh))
        if not (0.72 <= aspect <= 1.38):
            continue
        # 局部裁窗留 3px 边距以允许亚像素平移对齐
        pad = max(2, d // 8)
        px0 = max(0, bx - pad)
        py0 = max(0, by - pad)
        px1 = min(sw, bx + bw + pad)
        py1 = min(sh, by + bh + pad)
        patch = sub[py0:py1, px0:px1]
        if patch.shape[0] < d or patch.shape[1] < d:
            continue
        rt = cv2.resize(tmpl_bgr, (d, d), interpolation=cv2.INTER_AREA)
        rm = cv2.resize(tmpl_mask, (d, d), interpolation=cv2.INTER_NEAREST)
        res = cv2.matchTemplate(patch, rt, cv2.TM_CCOEFF_NORMED, mask=rm)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if not np.isfinite(mx) or float(mx) < min_score:
            continue
        fx = x0 + px0 + loc[0]
        fy = y0 + py0 + loc[1]
        hits.append(NameplateHit(
            cx=fx + d * 0.5,
            cy=fy + d * 0.5,
            diameter=float(d),
            score=round(float(mx), 3),
            bbox=(int(fx), int(fy), int(d), int(d)),
        ))

    center_x = fw * 0.5
    hits.sort(key=lambda h: (abs(h.cx - center_x), -h.diameter, -h.score))
    return hits


def detect_enemy_hp_bars(
    frame: np.ndarray,
    *,
    roi: tuple[float, float, float, float] | None = (0.12, 0.06, 0.88, 0.86),
) -> list[HpBarHit]:
    """检测进战后的敌方珊瑚红血条 + 下方白色破防条，返回坐标与剩余血量比。"""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return []
    fh, fw = frame.shape[:2]
    if roi is not None and fw >= 640 and fh >= 360:
        x0 = max(0, int(round(fw * roi[0])))
        y0 = max(0, int(round(fh * roi[1])))
        x1 = min(fw, int(round(fw * roi[2])))
        y1 = min(fh, int(round(fh * roi[3])))
    else:
        x0, y0, x1, y1 = 0, 0, fw, fh
    sub = frame[y0:y1, x0:x1]
    if sub.size == 0:
        return []

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0, 140, 165), (9, 255, 255))
    red2 = cv2.inRange(hsv, (171, 140, 165), (180, 255, 255))
    red = cv2.bitwise_or(red1, red2)
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, h_kern)
    cnts, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    sh, sw = sub.shape[:2]
    white_mask = cv2.inRange(hsv, (0, 0, 200), (180, 52, 255))
    hits: list[HpBarHit] = []
    for c in cnts:
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw < 16 or not (2 <= bh <= 18):
            continue
        aspect = bw / max(1.0, float(bh))
        if aspect < 3.0:
            continue
        fill = cv2.contourArea(c) / max(1.0, float(bw * bh))
        if fill < 0.42:
            continue
        # 1) 精英怪：下方紧贴白色破防条（同时可量出满血总宽）
        wy0 = min(sh, by + bh + 2)
        wy1 = min(sh, by + bh + max(18, bh * 3))
        wx0 = max(0, bx - 12)
        wx1 = min(sw, bx + max(bw + 12, int(round(bw * 3.5))))
        has_stagger = False
        total_w = bw
        if wy1 > wy0 and wx1 > wx0:
            strip = white_mask[wy0:wy1, wx0:wx1]
            white_cols = np.where(np.any(strip > 0, axis=0))[0]
            if white_cols.size >= max(16, int(bw * 0.55)):
                has_stagger = True
                total_w = max(bw, int(white_cols.max() - white_cols.min() + 1))

        # 2) 普通怪（含最远距离 88×3px 血条）：无下方白条，验证极细长红条 + 上方白色 Lv.NN 文字像素
        if not has_stagger:
            if not (bw >= 30 and aspect >= 6.0):
                continue
            ty0 = max(0, by - max(24, bh * 6))
            ty1 = max(0, by - 2)
            tx0 = max(0, bx - 8)
            tx1 = min(sw, bx + bw + 8)
            if ty1 <= ty0 or tx1 <= tx0:
                continue
            text_white = int(np.count_nonzero(white_mask[ty0:ty1, tx0:tx1]))
            if text_white < 18:
                continue

        ratio = max(0.0, min(1.0, float(bw) / float(max(1, total_w))))
        fx = x0 + bx
        fy = y0 + by
        hits.append(HpBarHit(
            cx=fx + total_w * 0.5,
            cy=fy + bh * 0.5,
            width=int(bw),
            total_width=int(total_w),
            hp_ratio=round(ratio, 3),
            bbox=(int(fx), int(fy), int(bw), int(bh)),
        ))
    center_x = fw * 0.5
    hits.sort(key=lambda h: (abs(h.cx - center_x), -h.total_width))
    return hits


def read_nameplate_species_ocr(frame: np.ndarray, hit: NameplateHit, ocr_engine) -> str:
    """按需极小 ROI 微 OCR：仅对青蓝环左下方名字区域做 2× 放大识别，单次 ~5-8ms。"""
    if frame is None or ocr_engine is None or hit.diameter < 18:
        return ''
    fh, fw = frame.shape[:2]
    d = hit.diameter
    x0 = max(0, int(round(hit.cx - 2.6 * d)))
    x1 = min(fw, int(round(hit.cx + 0.35 * d)))
    y0 = max(0, int(round(hit.cy + 0.45 * d)))
    y1 = min(fh, int(round(hit.cy + 1.45 * d)))
    if x1 - x0 < 16 or y1 - y0 < 10:
        return ''
    crop = frame[y0:y1, x0:x1]
    up = cv2.resize(crop, (crop.shape[1] * 2, crop.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    try:
        boxes = ocr_engine.ocr(up, box=None) or []
    except Exception:
        return ''
    parts = [str(getattr(b, 'name', '') or '').strip() for b in boxes if float(getattr(b, 'confidence', 0) or 0) >= 0.5]
    return ''.join(parts)
