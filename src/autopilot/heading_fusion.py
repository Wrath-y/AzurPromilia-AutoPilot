"""录制跟飞轻量航向融合估计器：转向指令预测 + SIFT 航迹角修正 + 箭头强校准。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

from src.autopilot.geometry import angle_diff, bearing


@dataclass
class HeadingEstimate:
    heading: float
    sigma_deg: float
    source: str
    age_since_arrow: float
    age_since_update: float


@dataclass
class HeadingFusion:
    """在按住 W 巡航时维持连续航向估计，避免单帧箭头遮挡直接中断飞行。"""

    max_sigma_deg: float = 12.0
    max_no_arrow_seconds: float = 2.5
    max_stale_seconds: float = 1.2
    drift_deg_per_sec: float = 2.0
    heading: float | None = None
    sigma_deg: float = 180.0
    last_arrow_at: float = -math.inf
    last_update_at: float = -math.inf
    source: str = 'uninitialized'
    _fixes: deque = field(default_factory=lambda: deque(maxlen=8), repr=False)
    arrow_updates: int = 0
    cog_updates: int = 0
    yaw_predictions: int = 0
    fused_fallbacks: int = 0

    def reset(self, heading: float, sigma_deg: float, stamp: float, *, xy=None, xy_sigma: float = 0.0):
        self.heading = float(heading) % 360.0
        self.sigma_deg = max(0.5, float(sigma_deg))
        self.last_arrow_at = float(stamp)
        self.last_update_at = float(stamp)
        self.source = 'arrow'
        self._fixes.clear()
        if xy is not None:
            self._fixes.append((float(stamp), (float(xy[0]), float(xy[1])), max(0.0, float(xy_sigma))))

    def clear(self):
        self.heading = None
        self.sigma_deg = 180.0
        self.last_arrow_at = -math.inf
        self.last_update_at = -math.inf
        self.source = 'uninitialized'
        self._fixes.clear()

    def predict_yaw(self, delta_deg: float, stamp: float):
        """已确认回执的鼠标转向按标定灵敏度前推航向，同时适度放大不确定度。"""
        if self.heading is None or not math.isfinite(delta_deg):
            return
        self.heading = (self.heading + float(delta_deg)) % 360.0
        step_sigma = max(1.2, 0.18 * abs(float(delta_deg)))
        self.sigma_deg = min(25.0, math.hypot(self.sigma_deg, step_sigma))
        self.last_update_at = max(self.last_update_at, float(stamp))
        self.source = 'yaw_predicted'
        self.yaw_predictions += 1

    def update_arrow(self, heading: float, heading_sigma: float, stamp: float):
        """高置信小地图箭头强校准。"""
        if not (math.isfinite(heading) and math.isfinite(heading_sigma) and heading_sigma > 0.0):
            return
        h = float(heading) % 360.0
        s = max(0.5, float(heading_sigma))
        if self.heading is None or stamp - self.last_update_at > 0.6:
            self.heading = h
        else:
            delta = angle_diff(h, self.heading)
            alpha = 0.85 if abs(delta) <= 25.0 else 1.0
            self.heading = (self.heading + alpha * delta) % 360.0
        self.sigma_deg = min(s, 5.0)
        self.last_arrow_at = float(stamp)
        self.last_update_at = float(stamp)
        self.source = 'arrow'
        self.arrow_updates += 1

    def update_position(self, xy, xy_sigma: float, stamp: float, *, units: float, moving_forward: bool) -> bool:
        """持 W 前进期间，用连续高置信 SIFT 位移航迹角（COG）融合修正航向。"""
        if not (all(math.isfinite(v) for v in xy) and math.isfinite(xy_sigma) and math.isfinite(stamp)):
            return False
        pt = (float(xy[0]), float(xy[1]))
        sig = max(0.0, float(xy_sigma))
        t = float(stamp)
        updated = False
        if moving_forward and self.heading is not None and units > 0.0:
            for prev_t, prev_xy, prev_sig in reversed(self._fixes):
                dt = t - prev_t
                if dt < 0.08:
                    continue
                if dt > 0.65:
                    break
                dx, dy = pt[0] - prev_xy[0], pt[1] - prev_xy[1]
                moved = math.hypot(dx, dy)
                min_move = max(1.2 * units, 2.0 * math.hypot(sig, prev_sig))
                max_move = (1.5 + 22.0 * dt) * units
                if not (min_move <= moved <= max_move):
                    continue
                cog = bearing(dx, dy)
                diff = angle_diff(cog, self.heading)
                if abs(diff) <= 40.0:
                    alpha = 0.45 if self.source != 'arrow' else 0.25
                    self.heading = (self.heading + alpha * diff) % 360.0
                    self.sigma_deg = min(max(self.sigma_deg * 0.85, 4.0), 7.5)
                    self.last_update_at = t
                    self.source = 'cog_fused'
                    self.cog_updates += 1
                    updated = True
                break
        if not self._fixes or t > self._fixes[-1][0]:
            self._fixes.append((t, pt, sig))
        return updated

    def estimate(self, now: float) -> HeadingEstimate | None:
        """在箭头缺失时返回融合航向；超过不确定度或无箭头时长上限则返回 None。"""
        if self.heading is None:
            return None
        age_arrow = max(0.0, float(now) - self.last_arrow_at)
        age_update = max(0.0, float(now) - self.last_update_at)
        eff_sigma = self.sigma_deg + self.drift_deg_per_sec * age_update
        if (age_arrow > self.max_no_arrow_seconds
                or age_update > self.max_stale_seconds
                or eff_sigma > self.max_sigma_deg):
            return None
        self.fused_fallbacks += 1
        return HeadingEstimate(self.heading, eff_sigma, self.source, age_arrow, age_update)

    def summary(self) -> dict:
        return dict(
            arrow_updates=self.arrow_updates,
            cog_updates=self.cog_updates,
            yaw_predictions=self.yaw_predictions,
            fused_fallbacks=self.fused_fallbacks,
            last_source=self.source,
            last_sigma_deg=round(self.sigma_deg, 2) if math.isfinite(self.sigma_deg) else None,
        )
