"""N3 离线 CPU 候选：原 SIFT → 局部梯度复核；有先验时才允许两层建议再验 SIFT。

不注册生产后端，不产生绝对真值资格。掩膜仅用于梯度路径，原 SIFT 门限保持不变。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .geometry import MinimapRoi, crop_minimap, ring_mask
from .localizer import (CorridorImage, Fix, QUERY_HALF, QUERY_R_IN, QUERY_R_OUT,
                        SiftCorridorLocalizer, TILE, TILE_PAD)
from src.image.minimap_local import grad_domain, _masked_ncc, _top_peaks


@dataclass(frozen=True)
class AALayeredConfig:
    """独立、固定默认值；预算在分配响应图/调用 SIFT 前检查，不截断后冒充全搜索。"""
    refine_radius_px: int = 4
    max_refine_delta_px: float = 2.0
    min_peak: float = 0.60
    min_peak_gap: float = 0.08
    min_texture_std: float = 4.0
    min_edge_ratio: float = 0.08
    max_prior_radius_px: float = 64.0
    max_candidates: int = 4
    max_window_pixels: int = 100_000
    max_response_pixels: int = 5_000
    max_ncc_pixels: int = 2_500_000
    max_sift_pixels: int = 1_000_000
    max_corridor_pixels: int = 16_000_000
    prepare_tiles: int = 2


def _finite(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_)) and math.isfinite(value))


class AALayeredLocalizer:
    backend = "aa_layered"

    def __init__(self, corridor: CorridorImage, *, config=None, mask_builder=None):
        self.corridor, self.config = corridor, config if config is not None else AALayeredConfig()
        self.mask_builder = mask_builder
        c = self.config
        integers = (c.refine_radius_px, c.max_candidates, c.max_window_pixels, c.max_response_pixels,
                    c.max_ncc_pixels, c.max_sift_pixels, c.max_corridor_pixels, c.prepare_tiles)
        if (not all(_finite(v) and v > 0 for v in vars(c).values())
                or not all(type(v) is int for v in integers)
                or not (1 <= c.refine_radius_px <= 4 and 2 <= c.max_candidates <= 8)
                or c.max_refine_delta_px > c.refine_radius_px or c.min_peak > 1.
                or c.min_edge_ratio > 1.):
            raise ValueError("候选参数必须有限正数，预算为整数、精细半径不超过4、候选数为2至8")
        image = corridor.image
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
                or image.shape[2] != 3 or min(image.shape[:2]) < 2*QUERY_HALF+1
                or not all(_finite(v) for v in (corridor.scale, corridor.ox, corridor.oy))
                or corridor.scale <= 0 or image.shape[0]*image.shape[1] > c.max_corridor_pixels):
            raise ValueError("走廊图像/仿射无效或超过候选像素预算")
        self.sift = SiftCorridorLocalizer(corridor)
        self._ring = ring_mask(2 * QUERY_HALF + 1, (QUERY_HALF + .5, float(QUERY_HALF)),
                               QUERY_R_IN, QUERY_R_OUT)
        self.last_diagnostics = {}

    def prepare(self, max_tiles=None):
        """复用原索引；每次预热有正面的瓦片/像素上限。"""
        count = min(self.config.prepare_tiles, self.config.max_sift_pixels // (TILE + 2*TILE_PAD)**2)
        if max_tiles is not None:
            if type(max_tiles) is not int or max_tiles < 0:
                raise ValueError("预热瓦片预算必须为非负整数")
            count = min(count, max_tiles)
        return self.sift.prepare(max_tiles=count) if count > 0 else 0

    def locate(self, frame, captured_at, *, prior=None, search_radius=None):
        fix = self.locate_roi(crop_minimap(frame, QUERY_HALF), captured_at,
                              prior=prior, search_radius=search_radius)
        self.last_diagnostics["source_scope"] = "full_frame"
        return fix

    def _sift_budget(self, prior, radius):
        h, w = self.corridor.image.shape[:2]
        x0, y0, x1, y1 = 0., 0., float(w-1), float(h-1)
        if prior is not None:
            u, v = self.corridor.to_pixel(*prior)
            reach = radius * self.corridor.scale + QUERY_R_OUT + 4.
            x0, y0, x1, y1 = max(0., u-reach), max(0., v-reach), min(w-1., u+reach), min(h-1., v+reach)
        # 惰性 SIFT 实际提取的是带边沿瓦片，不只统计可达矩形。
        pixels = sum((min(w, (tx+1)*TILE+TILE_PAD)-max(0, tx*TILE-TILE_PAD)) *
                     (min(h, (ty+1)*TILE+TILE_PAD)-max(0, ty*TILE-TILE_PAD))
                     for ty in range(int(y0//TILE), int(y1//TILE)+1)
                     for tx in range(int(x0//TILE), int(x1//TILE)+1)) if x1 > x0 and y1 > y0 else 0
        return pixels <= self.config.max_sift_pixels

    def _search(self, gray, mask, center, radius, prior_px, prior_radius, *, coarse=False):
        """两层都从同一 CorridorImage 取样；粗层平滑后隔点，精层逐格掩膜 NCC。"""
        c, side, step = self.config, gray.shape[0], 2 if coarse else 1
        cu, cv = QUERY_HALF + .5, float(QUERY_HALF)
        h, w = self.corridor.image.shape[:2]
        ox, oy = round(center[0]-cu), round(center[1]-cv)
        x0, y0 = max(0, ox-radius), max(0, oy-radius)
        x1, y1 = min(w-side, ox+radius), min(h-side, oy+radius)
        if x1 <= x0 or y1 <= y0:
            return None, "window_boundary"
        rows, cols = (y1-y0)//step+1, (x1-x0)//step+1
        ncc_count = min(c.max_candidates, rows*cols) if coarse else rows*cols
        if ((y1-y0+side)*(x1-x0+side) > c.max_window_pixels
                or rows*cols > c.max_response_pixels
                or ncc_count * ((side+step-1)//step)**2 > c.max_ncc_pixels):
            return None, "budget"
        source = cv2.cvtColor(self.corridor.image[y0:y1+side, x0:x1+side], cv2.COLOR_BGR2GRAY)
        query = gray
        if coarse:
            source = cv2.GaussianBlur(source, (0, 0), 1.2)
            query = cv2.GaussianBlur(query, (0, 0), 1.2)
        source, query = grad_domain(source)[::step, ::step], grad_domain(query)[::step, ::step]
        weights = (mask[::step, ::step] > 0).astype(np.float64)
        qh, qw = query.shape
        yy, xx = np.mgrid[:rows, :cols]
        reachable = np.ones((rows, cols), bool)
        if prior_px is not None:
            reachable = np.hypot(x0+xx*step+cu-prior_px[0], y0+yy*step+cv-prior_px[1]) <= prior_radius
        if coarse:
            response = cv2.matchTemplate(source, query, cv2.TM_CCORR_NORMED,
                                         mask=weights.astype(np.uint8))
            response[~reachable] = -1.
            peaks = _top_peaks(response, c.max_candidates, 4)
            scored = [(_masked_ncc(source[y:y+qh, x:x+qw], query, weights), x, y)
                      for x, y, _ in peaks]
        else:
            response = np.full((rows, cols), -1., np.float32)
            for y, x in zip(*np.nonzero(reachable)):
                response[y, x] = _masked_ncc(source[y:y+qh, x:x+qw], query, weights)
            scored = [(value, x, y) for x, y, value in _top_peaks(response, 2, 2)]
        scored = sorted((item for item in scored if math.isfinite(item[0])), reverse=True)
        if not scored:
            return None, "texture"
        peak, x, y = scored[0]
        second = scored[1][0] if len(scored) > 1 else -1.
        self.last_diagnostics.update(peak=float(peak), second=float(second))
        if peak < c.min_peak:
            return None, "low_peak"
        if peak-second < c.min_peak_gap:
            return None, "multipeak"
        if x == 0 or y == 0 or x == cols-1 or y == rows-1:
            return None, "window_boundary"
        if not reachable[y-1:y+2, x-1:x+2].all():
            return None, "window_boundary"
        offset = np.zeros(2)
        if not coarse:
            # 对完整 3x3 邻域拟合二维二次曲面，拒绝鞍点/平峰/格外极值。
            z = response[y-1:y+2, x-1:x+2].ravel()
            if not np.isfinite(z).all():
                return None, "refine_disagreement"
            fy, fx = np.mgrid[-1:2, -1:2]
            design = np.column_stack([fx.ravel()**2, fy.ravel()**2, (fx*fy).ravel(),
                                      fx.ravel(), fy.ravel(), np.ones(9)])
            a, b, cross, dx, dy, _ = np.linalg.lstsq(design, z, rcond=None)[0]
            hessian = np.array([[2*a, cross], [cross, 2*b]])
            if np.linalg.eigvalsh(hessian).max() >= -1e-5:
                return None, "refine_disagreement"
            offset = -np.linalg.solve(hessian, [dx, dy])
            if not np.isfinite(offset).all() or np.max(np.abs(offset)) > 1.:
                return None, "refine_disagreement"
        return (float(x0+(x+offset[0])*step+cu), float(y0+(y+offset[1])*step+cv)), ""

    def locate_roi(self, roi: MinimapRoi | None, captured_at, *, prior=None,
                   search_radius=None, mask=None) -> Fix:
        """直接消费167或Recorder 193像素ROI；mask同输入尺寸，builder可返回(mask, diag)。"""
        started, c = time.perf_counter(), self.config
        self.last_diagnostics = dict(stage="input", raw_sift="not_run", peak=None, second=None,
                                     texture=None, delta=None, elapsed=0., reason="",
                                     source_scope="minimap_roi")

        def finish(reason, raw=None, position=None):
            elapsed = time.perf_counter()-started
            self.last_diagnostics.update(reason=reason or "accepted", elapsed=float(elapsed))
            raw = raw if raw is not None else Fix(None, math.inf, captured_at)
            return replace(raw, position=position if position is not None else raw.position,
                           captured_at=captured_at, accepted=not reason, backend=self.backend,
                           reason=reason, elapsed=elapsed)

        side = 2*QUERY_HALF+1
        if not _finite(captured_at):
            return finish("captured_at_invalid")
        if (not isinstance(roi, MinimapRoi) or not isinstance(roi.image, np.ndarray) or roi.image.dtype != np.uint8
                or roi.image.ndim != 3 or roi.image.shape[2] != 3):
            return finish("roi_invalid")
        n, width = roi.image.shape[:2]
        if n != width or n not in (side, 193):
            return finish("budget" if n*width > 193**2 else "roi_invalid")
        if (not _finite(roi.scale) or roi.scale <= 0
                or not isinstance(roi.center, (tuple, list)) or len(roi.center) != 2
                or not all(_finite(v) for v in roi.center)
                or not np.allclose(roi.center, (n/2., (n-1)/2.), rtol=0., atol=1e-6)):
            return finish("roi_geometry")
        trim = (n-side)//2
        query = MinimapRoi(roi.image[trim:trim+side, trim:trim+side],
                           (roi.center[0]-trim, roi.center[1]-trim), roi.scale)
        if mask is not None:
            if not isinstance(mask, np.ndarray) or mask.shape != (n, n) or mask.dtype != np.uint8:
                return finish("mask_invalid")
            mask = mask[trim:trim+side, trim:trim+side]
        elif self.mask_builder is not None:
            try:
                built = self.mask_builder(query.image.copy(), self._ring.copy())
            except Exception:
                return finish("mask_invalid")
            if isinstance(built, tuple):
                if (len(built) != 2 or not isinstance(built[1], dict)
                        or type(built[1].get("reject_query", False)) is not bool):
                    return finish("mask_invalid")
                if built[1].get("reject_query") is True:
                    return finish("mask_rejected")
                built = built[0]
            mask = built
            if mask is None:
                return finish("mask_invalid")
        if mask is None:
            mask = self._ring
        if not isinstance(mask, np.ndarray) or mask.shape != (side, side) or mask.dtype != np.uint8:
            return finish("mask_invalid")
        # 防止外部mask扩大固定环；侵蚀一像素让梯度支持区也处在有效区域内。
        mask = cv2.erode(((mask > 0) & (self._ring > 0)).astype(np.uint8)*255,
                         np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if np.count_nonzero(mask) < .5*np.count_nonzero(self._ring):
            return finish("texture")
        prior_px, radius_px = None, None
        if prior is not None or search_radius is not None:
            if (not isinstance(prior, (tuple, list)) or len(prior) != 2
                    or not all(_finite(v) for v in prior)
                    or not _finite(search_radius) or search_radius <= 0):
                return finish("prior_invalid")
            prior_px = self.corridor.to_pixel(*prior)
            radius_px = search_radius*self.corridor.scale
            if radius_px > c.max_prior_radius_px:
                return finish("budget")
        if not self._sift_budget(prior, search_radius):
            return finish("budget")
        self.last_diagnostics["stage"] = "sift"
        raw = self.sift.locate_roi(query, captured_at, prior=prior, search_radius=search_radius)
        self.last_diagnostics["raw_sift"] = "accepted" if raw.accepted else raw.reason
        # 原竞争簇不能通过缩窗抹去；只让证据不足的失败进入有界建议路径。
        if not raw.accepted and raw.reason not in ("few_query_keypoints", "few_matches", "few_inliers"):
            return finish(raw.reason or "sift_rejected", raw)
        gray = cv2.cvtColor(query.image, cv2.COLOR_BGR2GRAY)
        valid = mask > 0
        texture = float(gray[valid].std())
        self.last_diagnostics["texture"] = texture
        if texture < c.min_texture_std or float(np.mean(grad_domain(gray)[valid] > 8.)) < c.min_edge_ratio:
            return finish("texture", raw)
        if raw.accepted and raw.position is not None:
            self.last_diagnostics["stage"] = "refine"
            center = self.corridor.to_pixel(*raw.position)
        else:
            if prior_px is None:
                return finish("no_prior", raw)
            self.last_diagnostics["stage"] = "coarse"
            center, reason = self._search(gray, mask, prior_px, int(math.ceil(radius_px)),
                                           prior_px, radius_px, coarse=True)
            if reason:
                return finish(reason, raw)
            self.last_diagnostics["stage"] = "fine"
        refined, reason = self._search(gray, mask, center, c.refine_radius_px, prior_px, radius_px)
        if reason:
            return finish(reason, raw)
        if not raw.accepted:
            self.last_diagnostics["stage"] = "sift_recheck"
            proposal = self.corridor.to_world(*refined)
            radius = c.refine_radius_px/self.corridor.scale
            if not self._sift_budget(proposal, radius):
                return finish("budget", raw)
            raw = self.sift.locate_roi(query, captured_at, prior=proposal, search_radius=radius)
            if not raw.accepted or raw.position is None:
                return finish("sift_recheck", raw)
        delta = math.dist(refined, self.corridor.to_pixel(*raw.position))
        self.last_diagnostics["delta"] = float(delta)
        if (delta > c.max_refine_delta_px
                or (prior_px is not None and (math.dist(refined, prior_px) > radius_px
                    or math.dist(self.corridor.to_pixel(*raw.position), prior_px) > radius_px))):
            return finish("refine_disagreement", raw)
        # 亚像素拟合只调均值，不把拟合精度冒充独立定位置信度。
        raw = replace(raw, sigma=max(raw.sigma, delta/self.corridor.scale))
        return finish("", raw, self.corridor.to_world(*refined))


class AAPatchLocalizer(AALayeredLocalizer):
    """独立的一次性四区共识实验；整环候选不变，不按相关分数选择区域。"""

    backend = "aa_patch_consensus"
    # 167像素ROI内的固定左上角，33x33完整落在环内且互不重叠。
    PATCHES = ((67, 16), (118, 67), (67, 118), (16, 67))
    PATCH_SIDE = 33
    CONSENSUS_PX = 1.0

    def _search(self, gray, mask, center, radius, prior_px, prior_radius, *, coarse=False):
        if coarse:
            return super()._search(gray, mask, center, radius, prior_px, prior_radius, coarse=True)
        c, side, count = self.config, self.PATCH_SIDE, len(self.PATCHES)
        span = 2*radius+1
        diag = self.last_diagnostics
        diag.update(refine_mode="patch_consensus", patch_accepted=0, patch_spread=None)
        if (count > c.max_candidates or count*(side+2*radius+2)**2 > c.max_window_pixels
                or count*span**2 > c.max_response_pixels
                or count*span**2*side**2 > c.max_ncc_pixels):
            return None, "budget"
        cu, cv = QUERY_HALF+.5, float(QUERY_HALF)
        ox, oy = round(center[0]-cu), round(center[1]-cv)
        x0, y0 = ox-radius, oy-radius
        yy, xx = np.mgrid[:span, :span]
        reachable = np.ones((span, span), bool)
        if prior_px is not None:
            reachable = np.hypot(x0+xx+cu-prior_px[0], y0+yy+cv-prior_px[1]) <= prior_radius
        gradient = grad_domain(gray)
        h, w = self.corridor.image.shape[:2]
        good, peaks, seconds = [], [], []
        for index, (px, py) in enumerate(self.PATCHES):
            key = f"patch{index}_"
            diag.update({key+"peak": None, key+"second": None, key+"dx": None,
                         key+"dy": None, key+"reason": "texture"})
            valid = mask[py:py+side, px:px+side] > 0
            query = gradient[py:py+side, px:px+side]
            if (np.count_nonzero(valid) < .5*side**2
                    or float(gray[py:py+side, px:px+side][valid].std()) < c.min_texture_std
                    or float(np.mean(query[valid] > 8.)) < c.min_edge_ratio):
                continue
            # 同一底图、整数格取样；一像素halo让patch梯度与完整图的内部梯度一致。
            sx, sy = x0+px-1, y0+py-1
            extent = side+2*radius+2
            if sx < 0 or sy < 0 or sx+extent > w or sy+extent > h:
                diag[key+"reason"] = "window_boundary"
                continue
            source = grad_domain(cv2.cvtColor(self.corridor.image[sy:sy+extent, sx:sx+extent],
                                              cv2.COLOR_BGR2GRAY))[1:-1, 1:-1]
            response = np.full((span, span), -1., np.float32)
            weights = valid.astype(np.float64)
            for y, x in zip(*np.nonzero(reachable)):
                response[y, x] = _masked_ncc(source[y:y+side, x:x+side], query, weights)
            ranked = _top_peaks(response, 2, 2)
            if not ranked:
                continue
            x, y, peak = ranked[0]
            second = ranked[1][2] if len(ranked) > 1 else -1.
            peaks.append(peak)
            seconds.append(second)
            # 分数/唯一峰/边界门之前留下整数峰相对SIFT位置，失败不再只剩delta=null。
            diag.update({key+"peak": float(peak), key+"second": float(second),
                         key+"dx": float(x0+x+cu-center[0]), key+"dy": float(y0+y+cv-center[1])})
            if peak < c.min_peak:
                diag[key+"reason"] = "low_peak"
                continue
            if peak-second < c.min_peak_gap:
                diag[key+"reason"] = "multipeak"
                continue
            if (x == 0 or y == 0 or x == span-1 or y == span-1
                    or not reachable[y-1:y+2, x-1:x+2].all()):
                diag[key+"reason"] = "window_boundary"
                continue
            z = response[y-1:y+2, x-1:x+2].ravel()
            if not np.isfinite(z).all():
                diag[key+"reason"] = "refine_disagreement"
                continue
            fy, fx = np.mgrid[-1:2, -1:2]
            design = np.column_stack([fx.ravel()**2, fy.ravel()**2, (fx*fy).ravel(),
                                      fx.ravel(), fy.ravel(), np.ones(9)])
            a, b, cross, dx, dy, _ = np.linalg.lstsq(design, z, rcond=None)[0]
            hessian = np.array([[2*a, cross], [cross, 2*b]])
            if np.linalg.eigvalsh(hessian).max() >= -1e-5:
                diag[key+"reason"] = "refine_disagreement"
                continue
            offset = -np.linalg.solve(hessian, [dx, dy])
            if not np.isfinite(offset).all() or np.max(np.abs(offset)) > 1.:
                diag[key+"reason"] = "refine_disagreement"
                continue
            good.append((float(x0+x+offset[0]+cu), float(y0+y+offset[1]+cv)))
            diag[key+"reason"] = "accepted"
        # 主分数仅展示最弱主峰/最大次峰，不把四块揉成一个可提高的平均分。
        diag.update(peak=float(min(peaks)) if peaks else None,
                    second=float(max(seconds)) if seconds else None, patch_accepted=len(good))
        spread = max((math.dist(a, b) for a in good for b in good), default=0.)
        diag["patch_spread"] = float(spread) if good else None
        if spread > self.CONSENSUS_PX:
            return None, "patch_conflict"
        if len(good) < 3:
            return None, "patch_insufficient"
        location = np.median(good, axis=0)
        return (float(location[0]), float(location[1])), ""
