"""本次TP完成后的新鲜小地图接手；历史缓存只负责搜索先验。"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MinimapArrival:
    map_id: str
    tp_xy: tuple[float, float]
    frame_id: str
    captured_at: float
    world_captured_at: float
    heading: float
    phase: str
    cache_timestamp: float

    def to_dict(self):
        return dict(version=1, source='minimap_tp_arrival', map_id=self.map_id,
            tp_xy=list(self.tp_xy), frame_id=self.frame_id, captured_at=self.captured_at,
            world_captured_at=self.world_captured_at, heading=self.heading, phase=self.phase,
            cache_timestamp=self.cache_timestamp, historical_cache_verified=False)


def matches(task, origin, error, *, now=None):
    row = task._first_report.get('teleport', {})
    registration = row.get('minimap_registration', {})
    target = row.get('target', {})
    current = origin.source == 'minimap_tp_arrival' and origin.context == task._wasd_context
    fields = (registration.get('captured_at'), registration.get('world_captured_at'), error,
              registration.get('heading'))
    if not current or any(type(v) not in (int, float) or not math.isfinite(v) for v in fields):
        return False
    return (registration.get('version') == 1 and registration.get('source') == origin.source
        and registration.get('world_captured_at') <= registration.get('captured_at')
        and registration.get('map_id') == task._patrol_map_id
        and registration.get('tp_xy') == [target.get('x'), target.get('y')]
        and registration.get('frame_id') == origin.frame_id
        and registration.get('captured_at') == origin.captured_at
        and registration.get('phase') in ('ground', 'air')
        and registration.get('historical_cache_verified') is False
        and 0 <= error <= 6 * task._patrol_units
        and (now is None or 0 <= now - registration['captured_at'] <= 2.))
