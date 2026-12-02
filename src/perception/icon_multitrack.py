"""可选多目标连续识别：分开的同类目标不因18px近邻门全部丢失。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math

import numpy as np

from .icon_tracking import SharedIconTracker, TrackingResult, TrackedSpecialObservation
from src.image.minimap_special_icon import minimap_icon_rejection

VERSION = 'shared-icon-multi-v2-neutral'


@dataclass(frozen=True)
class TrackedEggObservation:
    """来源身份随当前测量进入记录链；不借track_id生成位置。"""
    center: tuple
    white_area: float
    gold_area: float
    tracking_evidence: dict

    def __getitem__(self, index):
        return (self.center, self.white_area, self.gold_area)[index]


@dataclass(frozen=True)
class IdentifiedSpecialObservation(TrackedSpecialObservation):
    tracking_evidence: dict = field(default_factory=dict)


class MultiIconTracker(SharedIconTracker):
    VERSION = VERSION
    # 与旧提案8px去重界限一致；不把不可分离的重叠光斑拆成多个目标。
    NEIGHBOR_GATE = 8.
    ASSOCIATION_GATE = 6.

    @staticmethod
    def _plausible(center):
        return minimap_icon_rejection(center, (1080, 1920, 3)) is None

    def _candidates(self, specials, eggs):
        candidates, all_candidates, ambiguous, rejected = super()._candidates(specials, eggs)
        # 同类按8px保持可分离；异类仍使用原18px冲突门，防一个光斑两种解释。
        conflicts = {i for i, item in enumerate(all_candidates) for j, other in enumerate(all_candidates)
                     if i != j and item[0] != other[0] and math.dist(item[1], other[1]) <= 18.}
        ambiguous = ambiguous | conflicts
        return ([item for i, item in enumerate(all_candidates) if i not in ambiguous],
                all_candidates, ambiguous, rejected)

    def _corners(self, gray, center, observation=None):
        points = super()._corners(gray, center, observation)
        if points is None:
            return None
        # 角点须更接近本目标；不从邻近图标借纹理来续票。
        current = points[:, 0] + self._origin
        own = np.linalg.norm(current - center, axis=1)
        valid = np.ones(len(points), dtype=bool)
        for other in getattr(self, '_current_centers', ()):
            if math.dist(center, other) <= 1.:
                continue
            valid &= own + 1. < np.linalg.norm(current - other, axis=1)
        points = points[valid]
        return points if len(points) >= self.MIN_CORNERS else None

    def update(self, frame, *, frame_id, captured_at, context, specials, eggs, neutral=()):
        self._current_centers = []
        for label, values in (('special', specials), ('egg', eggs)):
            for item in values[:64]:
                try:
                    center = tuple(map(float, item.center if label == 'special' else item[0]))
                    if len(center) == 2 and all(math.isfinite(v) for v in center):
                        self._current_centers.append(center)
                except (TypeError, ValueError, IndexError, AttributeError):
                    continue
        for row in list(neutral)[:24]:
            try:
                center = tuple(map(float, row['center']))
                if (len(center) == 2 and self._plausible(center) and row.get('frame_id') == frame_id
                        and row.get('captured_at') == captured_at):
                    self._current_centers.append(center)
            except (TypeError, ValueError, KeyError, OverflowError):
                continue
        result = super().update(frame, frame_id=frame_id, captured_at=captured_at,
                                context=context, specials=specials, eggs=eggs, neutral=neutral)
        result.diagnostics['version'] = VERSION
        result.diagnostics['same_class_separation_px'] = self.NEIGHBOR_GATE
        result.diagnostics['association_gate_px'] = self.ASSOCIATION_GATE
        for entries in result.evidence.values():
            for entry in entries:
                entry['tracking_context'] = list(context)
        observations = [TrackedEggObservation(tuple(item[0]), float(item[1]), float(item[2]), deepcopy(entry))
                        for item, entry in zip(result.eggs, result.evidence['egg'])]
        specials = [IdentifiedSpecialObservation(item.center, item.bbox, item.confidence,
            item.edge_clamped, item.pixel_offset, item.bearing_deg, getattr(item, 'mode', 'clear'), deepcopy(entry))
            for item, entry in zip(result.specials, result.evidence['special'])]
        return TrackingResult(specials, observations, result.evidence, result.diagnostics)
