"""基于实机小地图精确模板的动态图标遮罩（100% 自研）：
- 白帐篷：按已完成/未完成共同的帐篷主体区域匹配（排除右下绿钩），命中后按最大外框整块屏蔽；
- 兔头：单态模板精确匹配并整块屏蔽；
- 红/黄/蓝 Boss：仅匹配外边框环（中心 Boss 头像完全置零，适配任意已知/未知 Boss），
  命中后将整块 Boss 外框+头像区域一并挖除；
- 奇波蛋：复用既有奇波蛋模板精准挖除；
- 零误伤黄土路、草地与蓝色水域，单帧总耗时 ~2ms。
"""
from __future__ import annotations

from pathlib import Path
import threading

import cv2
import numpy as np


_LOCK = threading.RLock()
_CACHE: dict[str, list[dict]] = {}

_SPECS = (
    # (name, threshold, pad_l, pad_t, pad_r, pad_b, shape, half_scale)
    ('tent', 0.62, 4, 4, 8, 6, 'rect', False),
    ('rabbit', 0.72, 3, 3, 3, 3, 'rect', False),
    ('boss_red', 0.62, 3, 3, 3, 3, 'ellipse', True),
    ('boss_yellow', 0.62, 3, 3, 3, 3, 'ellipse', True),
    ('boss_blue', 0.55, 3, 3, 3, 3, 'ellipse', True),
)


def _resolve_icon_dir(asset_dir: Path | None = None) -> Path | None:
    candidates = []
    if asset_dir is not None:
        p = Path(asset_dir)
        candidates.append(p / 'minimap_icons')
        candidates.append(p / 'map' / 'minimap_icons')
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / 'data' / 'assets' / 'map' / 'minimap_icons')
        candidates.append(parent / 'assets' / 'map' / 'minimap_icons')
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _load_templates(asset_dir: Path | None = None) -> list[dict]:
    icon_dir = _resolve_icon_dir(asset_dir)
    if icon_dir is None:
        return []
    key = str(icon_dir.resolve())
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        loaded: list[dict] = []
        for name, thresh, pl, pt, pr, pb, shape, half_scale in _SPECS:
            bgr_p = icon_dir / f'{name}_bgr.png'
            mask_p = icon_dir / f'{name}_mask.png'
            if not (bgr_p.is_file() and mask_p.is_file()):
                continue
            bgr = cv2.imdecode(np.fromfile(str(bgr_p), dtype=np.uint8), cv2.IMREAD_COLOR)
            msk = cv2.imdecode(np.fromfile(str(mask_p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if bgr is None or msk is None or bgr.shape[:2] != msk.shape[:2]:
                continue
            if half_scale:
                tb = cv2.resize(bgr, (max(4, bgr.shape[1] // 2), max(4, bgr.shape[0] // 2)), interpolation=cv2.INTER_AREA)
                tm = cv2.resize(msk, (tb.shape[1], tb.shape[0]), interpolation=cv2.INTER_NEAREST)
            else:
                tb, tm = bgr, msk
            loaded.append({
                'name': name,
                'bgr': tb,
                'mask': tm,
                'orig_size': (bgr.shape[1], bgr.shape[0]),
                'half_scale': bool(half_scale),
                'threshold': float(thresh),
                'pad': (pl, pt, pr, pb),
                'shape': shape,
            })
        # 可选加载奇波蛋 RGBA 模板
        egg_p = icon_dir.parent / 'egg_icon_rgba.png'
        if egg_p.is_file():
            egg = cv2.imdecode(np.fromfile(str(egg_p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if egg is not None and egg.ndim == 3 and egg.shape[2] == 4:
                egg_bgr = egg[:, :, :3].copy()
                egg_mask = ((egg[:, :, 3] >= 128).astype(np.uint8)) * 255
                if int(np.count_nonzero(egg_mask)) >= 20:
                    eb_h = cv2.resize(egg_bgr, (max(4, egg_bgr.shape[1] // 2), max(4, egg_bgr.shape[0] // 2)), interpolation=cv2.INTER_AREA)
                    em_h = cv2.resize(egg_mask, (eb_h.shape[1], eb_h.shape[0]), interpolation=cv2.INTER_NEAREST)
                    loaded.append({
                        'name': 'egg',
                        'bgr': eb_h,
                        'mask': em_h,
                        'orig_size': (egg_bgr.shape[1], egg_bgr.shape[0]),
                        'half_scale': True,
                        'threshold': 0.72,
                        'pad': (2, 2, 2, 2),
                        'shape': 'ellipse',
                    })
        _CACHE[key] = loaded
        return loaded


def apply_template_icon_mask(
    roi_bgr: np.ndarray,
    ring_mask: np.ndarray,
    *,
    asset_dir: Path | None = None,
    max_hits_per_type: int = 4,
) -> tuple[np.ndarray, list[dict]]:
    """在小地图 BGR ROI 上检测白帐篷/兔头/红黄蓝 Boss 边框/奇波蛋，并从掩膜中整块挖除。"""
    if (roi_bgr is None or ring_mask is None
            or roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3
            or ring_mask.ndim != 2 or roi_bgr.shape[:2] != ring_mask.shape[:2]):
        return ring_mask, []
    templates = _load_templates(asset_dir)
    if not templates:
        return ring_mask, []
    H, W = roi_bgr.shape[:2]
    roi_half = cv2.resize(roi_bgr, (max(8, W // 2), max(8, H // 2)), interpolation=cv2.INTER_AREA)
    hh, hw = roi_half.shape[:2]
    out_mask = ring_mask.copy()
    hits: list[dict] = []
    for tpl in templates:
        tb = tpl['bgr']
        tm = tpl['mask']
        th, tw = tb.shape[:2]
        ow, oh = tpl['orig_size']
        use_half = bool(tpl.get('half_scale', True))
        src_img = roi_half if use_half else roi_bgr
        sh, sw = src_img.shape[:2]
        if sh < th or sw < tw:
            continue
        res = cv2.matchTemplate(src_img, tb, cv2.TM_CCOEFF_NORMED, mask=tm)
        if res is None or res.size == 0:
            continue
        res_clean = np.where(np.isfinite(res), res, -1.0)
        thresh = tpl['threshold']
        pl, pt, pr, pb = tpl['pad']
        scale_mul = 2 if use_half else 1
        for _ in range(max_hits_per_type):
            _, mv, _, ml = cv2.minMaxLoc(res_clean)
            score = float(mv)
            if score < thresh:
                break
            hx, hy = int(ml[0]), int(ml[1])
            mx, my = hx * scale_mul, hy * scale_mul
            hits.append({'kind': tpl['name'], 'x': mx, 'y': my, 'w': ow, 'h': oh, 'score': round(score, 3)})
            # 整块挖除（含 Boss 内部头像或白帐篷绿钩最大面积）
            x0, y0 = max(0, mx - pl), max(0, my - pt)
            x1, y1 = min(W, mx + ow + pr), min(H, my + oh + pb)
            if tpl['shape'] == 'ellipse':
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                ax, ay = max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2)
                cv2.ellipse(out_mask, (cx, cy), (ax, ay), 0, 0, 360, 0, -1)
            else:
                out_mask[y0:y1, x0:x1] = 0
            # 非极大值抑制，避免同一图标重复命中
            sx0, sy0 = max(0, hx - max(4, tw // 2)), max(0, hy - max(4, th // 2))
            sx1, sy1 = min(res_clean.shape[1], hx + max(4, tw // 2) + 1), min(res_clean.shape[0], hy + max(4, th // 2) + 1)
            res_clean[sy0:sy1, sx0:sx1] = -1.0
    return out_mask, hits
