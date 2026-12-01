"""仅由原接受帧建立的短期几何尺度档案；不是新的位置证据。"""
from collections import deque
import math
import time

import cv2
import numpy as np

from .scale_geometry import _fit, _support


class ScaleProfile:
    MAX_AGE = 12.
    PROBE_SCALE = (.94, 1.12)

    def __init__(self, identity):
        if not isinstance(identity, str) or not identity:
            raise ValueError('missing_scale_source_identity')
        self.identity = identity
        self._samples = deque(maxlen=8)
        self._watermark = -math.inf

    def observe(self, query, target, captured_at, *, identity, legacy_accepted,
                legacy_position_px=None, center=(83.5, 83.)):
        begun = time.perf_counter()
        if (not legacy_accepted or identity != self.identity
                or isinstance(captured_at, bool) or not isinstance(captured_at, (int, float))
                or not math.isfinite(captured_at) or captured_at <= self._watermark):
            return False
        self._watermark = float(captured_at)
        q, t = np.asarray(query, dtype=float), np.asarray(target, dtype=float)
        anchor, c = np.asarray(legacy_position_px, dtype=float), np.asarray(center, dtype=float)
        if anchor.shape != (2,) or c.shape != (2,) or not np.isfinite(anchor).all() or not np.isfinite(c).all():
            return False
        if (q.ndim != 2 or q.shape[1:] != (2,) or t.shape != q.shape or len(q) > 96
                or not np.isfinite(q).all() or not np.isfinite(t).all()):
            return False
        keep = []
        for i in range(len(q)):
            if all(np.linalg.norm(q[i]-q[j]) > 2. and np.linalg.norm(t[i]-t[j]) > 2. for j in keep):
                keep.append(i)
        q, t = q[keep], t[keep]
        if len(q) < 12:
            return False
        # 宽probe仅用于原接受帧内剔除错对应；后续仍需空间留出与跨帧窄档案。
        matrix, inside = cv2.estimateAffinePartial2D(q, t, method=cv2.RANSAC,
            ransacReprojThreshold=2.5, maxIters=192, confidence=.99, refineIters=5)
        if matrix is None or inside is None:
            return False
        if np.linalg.norm(matrix[:, :2]@c+matrix[:, 2]-anchor) > 3.:
            return False
        select = inside.ravel() != 0
        q, t = q[select], t[select]
        if len(q) < 12:
            return False
        split = float(np.median(q[:, 0]))
        sides = (q[:, 0] < split-4., q[:, 0] > split+4.)
        estimates = []
        for a, b in (sides, sides[::-1]):
            if a.sum() < 6 or b.sum() < 6 or not _support(q[a])[0] or not _support(q[b])[0]:
                return False
            model = _fit(q[a], t[a])
            if model is None:
                return False
            matrix, offset = model
            scale = math.hypot(matrix[0, 0], matrix[1, 0])
            rotation = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
            residual = np.linalg.norm(q[b]@matrix.T+offset-t[b], axis=1)
            if not self.PROBE_SCALE[0] <= scale <= self.PROBE_SCALE[1] or abs(rotation) > 1.:
                self._samples.clear()
                return False
            if np.sqrt(np.mean(residual**2)) > 1.5 or residual.max() > 2.5:
                return False
            estimates.append((scale, rotation))
        if abs(estimates[0][0]-estimates[1][0]) > .01 or abs(estimates[0][1]-estimates[1][1]) > .4:
            return False
        scale, rotation = np.mean(estimates, axis=0)
        if time.perf_counter()-begun > .01:
            return False
        if not self._samples or captured_at-self._samples[-1][0] >= .4:
            self._samples.append((float(captured_at), float(scale), float(rotation)))
        return True

    def bounds(self, captured_at, *, identity):
        if (identity != self.identity or isinstance(captured_at, bool)
                or not isinstance(captured_at, (int, float)) or not math.isfinite(captured_at)):
            return None
        samples = [r for r in self._samples if 0 <= captured_at-r[0] <= self.MAX_AGE]
        if len(samples) < 3 or samples[-1][0]-samples[0][0] < 1.:
            return None
        scales = np.array([r[1] for r in samples])
        rotation = np.array([r[2] for r in samples])
        median = float(np.median(scales))
        mad = float(np.median(np.abs(scales-median)))
        if np.ptp(scales) > .012 or mad > .003 or np.ptp(rotation) > .4:
            return None
        width = max(.004, 3.*mad)
        low, high = max(self.PROBE_SCALE[0], median-width), min(self.PROBE_SCALE[1], median+width)
        return dict(identity=self.identity, source='legacy_accepted_spatial_cross_validation',
                    scale_range=(low, high), rotation_limit_deg=min(1., max(.3, float(np.max(np.abs(rotation)))+.2)),
                    sample_count=len(samples), first_at=samples[0][0], last_at=samples[-1][0],
                    absolute_verified=False, scale_median=median,
                    rotation_median_deg=float(np.median(rotation)))
