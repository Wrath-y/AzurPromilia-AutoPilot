"""仅离线对照的结构掩膜SIFT；A默认路径及匹配门限不变。"""
from __future__ import annotations

from dataclasses import replace
import math
import time

import numpy as np

from .aa_icon_mask import build_structural_mask
from .geometry import MinimapRoi, crop_minimap
from .localizer import Fix, QUERY_HALF, SiftCorridorLocalizer


class StructuralSiftLocalizer(SiftCorridorLocalizer):
    backend = 'aa_structural_sift'

    def locate(self, frame, captured_at, *, prior=None, search_radius=None):
        started = time.perf_counter()
        fix = self.locate_roi(crop_minimap(frame, QUERY_HALF), captured_at,
                              prior=prior, search_radius=search_radius)
        return replace(fix, elapsed=time.perf_counter()-started)

    def locate_roi(self, roi, captured_at, *, prior=None, search_radius=None):
        started = time.perf_counter()
        self.last_diagnostics = {'scope': 'same_frame_structural_query_mask', 'reason': 'roi_invalid'}
        def rejected(reason):
            self.last_diagnostics['reason'] = reason
            return Fix(None, math.inf, captured_at, backend=self.backend, reason=reason,
                       elapsed=time.perf_counter()-started)
        if (not isinstance(roi, MinimapRoi) or not isinstance(roi.image, np.ndarray)
                or roi.image.dtype != np.uint8 or roi.image.ndim != 3 or roi.image.shape[2] != 3
                or roi.image.shape[0] != roi.image.shape[1] or roi.image.shape[0] not in (167, 193)):
            return rejected('roi_invalid')
        side = roi.image.shape[0]
        if (not np.allclose(roi.center, (side/2., (side-1)/2.), atol=1e-6, rtol=0.)
                or type(captured_at) not in (int, float) or not math.isfinite(captured_at)):
            return rejected('source_or_geometry_invalid')
        trim = (side-167)//2
        query = MinimapRoi(roi.image[trim:trim+167, trim:trim+167], (83.5,83.), roi.scale)
        mask, diagnostic = build_structural_mask(query.image, self._mask)
        self.last_diagnostics = diagnostic
        if diagnostic['reject_query']:
            return rejected('structural_mask_rejected')
        result = self._locate_roi(query, captured_at, started, prior=prior,
                                  search_radius=search_radius, query_mask=mask)
        return replace(result, backend=self.backend)
