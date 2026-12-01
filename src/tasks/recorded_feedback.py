"""派生路线按有序空间进度发升降；原始相对鼠标不进入此执行器。"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

from src.map.recorded_route_edit import FeedbackLeg


@dataclass
class LegClock:
    leg: FeedbackLeg
    started: float
    progress: float = 0.
    delivered: dict = field(default_factory=lambda: {'Space': 0., 'Ctrl': 0.})

    def observe(self, position):
        a, b = self.leg.start, self.leg.end
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy
        if length2 > 1e-12:
            fraction = ((position[0] - a[0]) * dx + (position[1] - a[1]) * dy) / length2
            self.progress = max(self.progress, min(1., max(0., fraction)))
        return self.progress

    def due(self, now, *, endpoint=False):
        progress = 1. if endpoint and self.leg.length > 1e-7 else self.progress
        return self.leg.vertical_due(progress, max(0., now - self.started))

    def deficits(self, now, *, endpoint=False):
        due = self.due(now, endpoint=endpoint)
        return {key: max(0., amount - self.delivered[key]) for key, amount in due.items()}

    def complete(self, now):
        if self.leg.length < 1e-7 and now - self.started < self.leg.end_t - self.leg.start_t:
            return False
        desired = self.leg.vertical_due(1., math.inf)
        return all(self.delivered[key] + .005 >= seconds for key, seconds in desired.items())

    def credit(self, key, seconds):
        if key not in self.delivered or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('派生动作回执无效。')
        self.delivered[key] += seconds
