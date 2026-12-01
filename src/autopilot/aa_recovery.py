"""AA离线搜索先验恢复；隔离跳变，不把旧位置重打时间当成新定位。"""
from __future__ import annotations

from dataclasses import dataclass
import math

from src.inference.contracts import FrameContext
from src.map.wasd_navigation import Context, Measurement
from .localizer import Fix


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _position(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(_number(v) for v in value))


@dataclass(frozen=True)
class RecoveryConfig:
    units_per_meter: float = 3.2768
    max_source_age: float = .75
    max_anchor_age: float = 3.
    max_speed_m_s: float = 15.
    residual_m: float = 10.
    max_sigma_m: float = 10.
    local_radius_m: float = 45.
    expanded_radius_m: float = 90.
    max_attempts: int = 4

    def __post_init__(self):
        for name in ('units_per_meter', 'max_source_age', 'max_anchor_age', 'max_speed_m_s',
                     'residual_m', 'max_sigma_m', 'local_radius_m', 'expanded_radius_m'):
            if not _number(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name}须为有限正数')
        if (type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 8
                or self.expanded_radius_m < self.local_radius_m):
            raise ValueError('恢复次数或搜索半径无效')


@dataclass(frozen=True)
class RecoveryDecision:
    accepted: bool
    reason: str
    captured_at: float | None
    frame_id: str
    residual_m: float | None = None
    reachable_m: float | None = None
    absolute_verified: bool = False


@dataclass(frozen=True)
class SearchRequest:
    prior: tuple[float, float] | None
    radius: float | None
    stage: str
    reference_frame_id: str | None
    reference_captured_at: float | None
    is_measurement: bool = False


class SearchPriorRecovery:
    """仅输出搜索请求/当前Fix准入，不修改估计器或生产运行配置。

    重复远处假峰永远不会因次数变成可信位置。恢复必须得到当前可达且符合
    预测包络的新Fix，或由调用方显式提供新的独立verified Measurement。
    """
    def __init__(self, context: Context, *, run_id: str, route_id: str, epoch: int,
                 config: RecoveryConfig | None = None):
        if (not isinstance(context, Context) or type(run_id) is not str or not run_id
                or type(route_id) is not str or not route_id or type(epoch) is not int or epoch < 0
                or config is not None and not isinstance(config, RecoveryConfig)):
            raise ValueError('恢复上下文必须明确地图/运行/航线/epoch')
        self.context, self.run_id, self.route_id, self.epoch = context, run_id, route_id, epoch
        self.config = config or RecoveryConfig()
        self._anchor = None
        self._last_stamp = None
        self._last_sequence = None
        self._frames = set()
        self._attempts = 0
        self._misses = 0

    def seed(self, measurement: Measurement, *, frame: FrameContext):
        if (not isinstance(measurement, Measurement) or measurement.context != self.context
                or measurement.verified is not True
                or measurement.source != 'bigmap_player_marker'):
            raise ValueError('初始/恢复锚必须为同上下文明确的独立验证测量')
        if (not self._matches(frame, self.context, self.epoch)
                or frame.frame_id != measurement.frame_id or frame.captured_at != measurement.captured_at):
            raise ValueError('独立锚需要同一原始帧与显式perf_counter时钟，不猜跨时钟偏移')
        if self._last_stamp is not None and measurement.captured_at <= self._last_stamp:
            raise ValueError('新的独立锚不能回退或复用旧采集时间')
        self._anchor = (measurement.position.as_tuple(), measurement.captured_at, measurement.frame_id, 0.)
        self._last_stamp = measurement.captured_at
        self._last_sequence = None
        self._frames = {measurement.frame_id}
        self._attempts = self._misses = 0

    def _matches(self, frame, context, epoch):
        return (isinstance(frame, FrameContext) and frame.run_id == self.run_id
                and frame.route_id == self.route_id and frame.clock_domain == 'perf_counter'
                and context == self.context and epoch == self.epoch)

    def offer(self, fix: Fix, frame: FrameContext, *, context: Context, epoch: int,
              predicted, now: float, predicted_at: float | None = None) -> RecoveryDecision:
        frame_id = frame.frame_id if isinstance(frame, FrameContext) else ''
        stamp = getattr(frame, 'captured_at', None)
        def reject(reason, residual=None, reachable=None):
            return RecoveryDecision(False, reason, stamp, frame_id, residual, reachable)
        if not self._matches(frame, context, epoch):
            return reject('context_mismatch')
        if (not isinstance(fix, Fix) or not _number(now) or not _number(stamp)
                or fix.captured_at != stamp or not 0 <= now-stamp <= self.config.max_source_age):
            return reject('source_stale_or_mismatch')
        if (frame_id in self._frames or self._last_stamp is not None and stamp <= self._last_stamp
                or frame.sequence is not None and self._last_sequence is not None
                and frame.sequence <= self._last_sequence):
            return reject('duplicate_or_out_of_order')
        self._last_stamp = stamp
        if frame.sequence is not None:
            self._last_sequence = frame.sequence
        self._frames.add(frame_id)
        if len(self._frames) > 256:
            self._frames = {frame_id}  # 单调source时刻仍阻止任何旧帧重新投票。
        self._misses += 1
        if self._anchor is None:
            return reject('anchor_required')
        position, anchor_stamp, _, anchor_sigma = self._anchor
        if not 0 <= stamp-anchor_stamp <= self.config.max_anchor_age:
            return reject('anchor_expired')
        if fix.accepted is not True or not _position(fix.position):
            return reject('localizer_rejected')
        units = self.config.units_per_meter
        if not _number(fix.sigma) or not 0 < fix.sigma <= self.config.max_sigma_m*units:
            return reject('position_uncertain')
        if not _position(predicted) or not _number(predicted_at) or predicted_at != stamp:
            return reject('same_source_prediction_required')
        residual = math.dist(fix.position, predicted)/units
        tolerance = self.config.residual_m + min(fix.sigma/units, self.config.max_sigma_m)
        reachable = (self.config.max_speed_m_s*(stamp-anchor_stamp)
                     + self.config.residual_m + min((anchor_sigma+fix.sigma)/units, self.config.max_sigma_m))
        if residual > tolerance:
            return reject('innovation_quarantined', residual, reachable)
        if math.dist(position, fix.position)/units > reachable:
            return reject('jump_quarantined', residual, reachable)
        self._anchor = (tuple(fix.position), stamp, frame_id, fix.sigma)
        self._misses = self._attempts = 0
        return RecoveryDecision(True, 'fresh_reachable_fix', stamp, frame_id, residual, reachable)

    def next_search(self, *, predicted, now: float) -> SearchRequest:
        anchor = self._anchor
        if (anchor is None or not _number(now) or not 0 <= now-anchor[1] <= self.config.max_anchor_age
                or self._attempts >= self.config.max_attempts):
            return SearchRequest(None, None, 'independent_anchor_required',
                                 None if anchor is None else anchor[2],
                                 None if anchor is None else anchor[1])
        position, stamp, frame_id, _ = anchor
        units = self.config.units_per_meter
        self._attempts += 1
        if self._misses == 0 and _position(predicted):
            reachable = self.config.max_speed_m_s*(now-stamp)+self.config.residual_m
            if math.dist(predicted, position)/units <= reachable:
                return SearchRequest(tuple(predicted), self.config.local_radius_m*units,
                                     'predicted_local', frame_id, stamp)
        radius = self.config.local_radius_m if self._attempts <= 2 else self.config.expanded_radius_m
        return SearchRequest(position, radius*units,
                             'last_good_local' if self._attempts <= 2 else 'last_good_expanded', frame_id, stamp)
