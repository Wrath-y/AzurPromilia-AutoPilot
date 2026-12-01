"""离线岸线/梯度局部候选；不返回Fix，不接导航或发现测量。"""
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

from src.image.minimap_local import grad_domain
from .geometry import MinimapRoi, ring_mask


@dataclass(frozen=True)
class ShorelineBudget:
    max_response_pixels: int = 16384
    max_search_radius_px: float = 56.
    max_seconds: float = .04
    minimum_score: float = .65
    minimum_peak_margin: float = .08


class ShorelineShadow:
    """窄窗一次相关，失败保持未知；相关分数不是SIFT精度。"""
    def __init__(self, corridor, *, budget=ShorelineBudget(), clock=time):
        if (not isinstance(budget, ShorelineBudget)
                or type(budget.max_response_pixels) is not int or not 1 <= budget.max_response_pixels <= 16384
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in (budget.max_search_radius_px, budget.max_seconds,
                              budget.minimum_score, budget.minimum_peak_margin))
                or not 0 < budget.max_search_radius_px <= 56 or not 0 < budget.max_seconds <= 1.
                or not 0 < budget.minimum_score <= 1 or not 0 < budget.minimum_peak_margin <= 1):
            raise ValueError('invalid_shoreline_budget')
        self.corridor, self.budget, self.clock = corridor, budget, clock
        self._search = None
        self._mask = ring_mask(167, (83.5, 83.), 30., 82.8)

    def locate_roi(self, roi, captured_at, *, prior, search_radius):
        started = self.clock.perf_counter()
        diagnostic = dict(accepted=False, reason='invalid_geometry', position=None,
            source='shoreline_gradient_shadow', absolute_verified=False,
            navigation_enabled=False, captured_at=captured_at, elapsed_ms=0.)

        def finish(reason, **values):
            diagnostic.update(reason=reason, **values)
            diagnostic['elapsed_ms'] = max(0., self.clock.perf_counter()-started)*1000
            if self.clock.perf_counter()-started > self.budget.max_seconds:
                diagnostic.update(accepted=False, position=None, reason='time_budget')
            return diagnostic

        if (not isinstance(roi, MinimapRoi) or roi.image.shape != (167, 167, 3)
                or roi.image.dtype != np.uint8
                or not np.allclose(roi.center, (83.5, 83.), atol=1e-6, rtol=0.)):
            return finish('invalid_geometry')
        try:
            valid = (len(prior) == 2 and all(math.isfinite(v) for v in (*prior, captured_at, search_radius))
                     and 0 < search_radius and 0 < self.corridor.scale)
        except (TypeError, ValueError):
            valid = False
        if not valid:
            return finish('invalid_prior')
        radius = search_radius*self.corridor.scale
        if radius > self.budget.max_search_radius_px:
            return finish('search_budget')
        gray = cv2.GaussianBlur(cv2.cvtColor(roi.image, cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
        query = grad_domain(gray)
        valid_pixels = self._mask != 0
        contrast = float(gray[valid_pixels].std())
        edge_ratio = float(np.mean(query[valid_pixels] > 8.))
        diagnostic.update(texture_std=contrast, edge_ratio=edge_ratio)
        if contrast < 4. or edge_ratio < .08:
            return finish('textureless')
        pu, pv = self.corridor.to_pixel(*prior)
        h, w = self.corridor.image.shape[:2]
        x0, y0 = max(0, math.ceil(pu-83.5-radius)), max(0, math.ceil(pv-83.-radius))
        x1, y1 = min(w-167, math.floor(pu-83.5+radius)), min(h-167, math.floor(pv-83.+radius))
        if x1 < x0 or y1 < y0:
            return finish('prior_outside_corridor')
        pixels = (x1-x0+1)*(y1-y0+1)
        if pixels > self.budget.max_response_pixels:
            return finish('response_budget', response_pixels=pixels)
        # 缓存只在离线对象构造后第一次请求准备，不在生产线程插入全走廊处理。
        if self._search is None:
            self._search = grad_domain(cv2.GaussianBlur(
                cv2.cvtColor(self.corridor.image, cv2.COLOR_BGR2GRAY), (0, 0), 1.2))
        response = cv2.matchTemplate(self._search[y0:y1+167, x0:x1+167], query,
                                    cv2.TM_CCORR_NORMED, mask=self._mask)
        yy, xx = np.ogrid[:response.shape[0], :response.shape[1]]
        allowed = ((xx+x0+83.5-pu)**2+(yy+y0+83.-pv)**2 <= radius**2)
        response = np.where(allowed & np.isfinite(response), response, -1.)
        _, peak, _, location = cv2.minMaxLoc(response.astype(np.float32))
        independent = allowed & ((xx-location[0])**2+(yy-location[1])**2 > 12.**2)
        second = float(response[independent].max()) if independent.any() else -1.
        margin = peak-second
        diagnostic.update(response_pixels=pixels, score=float(peak), second_score=second, peak_margin=margin)
        if peak < self.budget.minimum_score:
            return finish('score')
        if margin < self.budget.minimum_peak_margin:
            return finish('competing_peak')
        position = self.corridor.to_world(location[0]+x0+83.5, location[1]+y0+83.)
        if not all(math.isfinite(v) for v in position) or math.dist(position, prior) > search_radius:
            return finish('outside_prior')
        return finish('offline_candidate_only', accepted=True, position=list(position))
