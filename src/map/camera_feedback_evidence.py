"""未来适配的纯内存证据；不读时钟、不发输入、不导入 core/flight/sim。

时间为显式同域单调秒；距离、速度、加速度须同单位。区间为 [start,end)。
缺记录不等于松键；域标签不能识别被调用者错误标注的时钟。只支持串行调用。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Protocol


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError('数值必须有限')


@dataclass(frozen=True)
class MotionInterval:
    """实际覆盖；key='' 是明确观测的空闲。裁剪不改变真实 epoch 起止。

    completed_at 只表示方向 epoch 结束，不保证所有物理键已松开。
    """
    start: float
    end: float
    key: str
    epoch: int | None
    started_at: float
    completed_at: float | None = None
    released_at: float | None = None
    release_confirmed: bool = False


@dataclass(frozen=True)
class BrakeReceipt:
    epoch: int
    started_at: float
    completed_at: float | None
    released_at: float | None
    release_confirmed: bool


@dataclass(frozen=True)
class ExposureQuery:
    start: float
    end: float
    time_domain: str
    w_intervals: tuple[MotionInterval, ...]
    w_seconds: float
    brakes: tuple[BrakeReceipt, ...]
    unknown_intervals: tuple[tuple[float, float], ...]
    complete: bool
    watermark: float

    @property
    def conservative_w_seconds(self) -> float:
        return self.w_seconds + sum(b - a for a, b in self.unknown_intervals)


class DirectionMotionLike(Protocol):
    """结构契约避免导入真实输入模块；传入对象只读。"""
    key: str
    epoch: int
    pressed_at: float
    sampled_at: float
    elapsed_before: float
    elapsed_after: float
    held_seconds: float
    ended_at: float | None
    released_at: float | None
    release_confirmed: bool


class MotionExposureLedger:
    """有界实际历史；相同 epoch 可合并/补缺/重放，不同 epoch 重叠拒绝。

    只覆盖实际片段，不自动补齐 pressed_at 到片段起点的缺段。容量/时间
    淘汰推进 watermark；水位前永久 incomplete，查询不会推进水位或消费。
    """
    def __init__(self, *, max_records: int = 256, retention_seconds: float = 60.,
                 time_domain: str = 'monotonic'):
        _finite(retention_seconds)
        if (type(max_records) is not int or max_records < 1
                or retention_seconds <= 0. or not time_domain):
            raise ValueError('容量、保留时间或时间域无效')
        self.max_records, self.retention_seconds = max_records, retention_seconds
        self.time_domain = time_domain
        self._records: tuple[MotionInterval, ...] = ()
        self._watermark = self._now = -math.inf

    @property
    def record_count(self) -> int:
        return len(self._records)

    @property
    def watermark(self) -> float:
        return self._watermark

    def _domain(self, time_domain: str) -> None:
        if time_domain != self.time_domain:
            raise ValueError('时间域不一致')

    def append_motion(self, motion: DirectionMotionLike, *, now: float,
                      time_domain: str = 'monotonic') -> None:
        """复制实际 DirectionMotion 区间，不 drain、不读取设备。"""
        m = motion
        _finite(m.pressed_at, m.sampled_at, m.elapsed_before, m.elapsed_after, m.held_seconds)
        if (m.elapsed_before < 0. or m.elapsed_after < m.elapsed_before
                or not math.isclose(m.held_seconds, m.elapsed_after - m.elapsed_before,
                                    rel_tol=0., abs_tol=1e-7)
                or not math.isclose(m.sampled_at, m.pressed_at + m.elapsed_after,
                                    rel_tol=0., abs_tol=1e-7)):
            raise ValueError('DirectionMotion 实际区间不一致')
        self.append(MotionInterval(m.pressed_at + m.elapsed_before, m.sampled_at,
                                   m.key, m.epoch, m.pressed_at, m.ended_at,
                                   m.released_at, m.release_confirmed),
                    now=now, time_domain=time_domain)

    def append(self, interval: MotionInterval, *, now: float,
               time_domain: str = 'monotonic') -> None:
        """仅 started 的事件可用零长度片段；不能据此制造后续覆盖。"""
        self._domain(time_domain)
        r = interval
        _finite(now, r.start, r.end, r.started_at)
        if (now < self._now or r.start < self._watermark
                or not r.started_at <= r.start <= r.end <= now):
            raise ValueError('倒退、已裁剪或未来区间')
        if r.key not in ('', 'W', 'A', 'S', 'D', 'WA', 'WD', 'SA', 'SD'):
            raise ValueError('未知方向')
        if r.key and (type(r.epoch) is not int or r.epoch < 0):
            raise ValueError('实际方向需要非负整数 epoch')
        if not r.key and (r.epoch is not None or r.completed_at is not None
                          or r.released_at is not None or r.release_confirmed):
            raise ValueError('空闲片段不能伪造 epoch/松键回执')
        for stamp in (r.completed_at, r.released_at):
            if stamp is not None:
                _finite(stamp)
                if not r.end <= stamp <= now:
                    raise ValueError('结束/松键时间错误')
        if (type(r.release_confirmed) is not bool
                or r.release_confirmed != (r.released_at is not None)
                or r.released_at is not None and (r.completed_at is None
                                                 or r.released_at < r.completed_at)):
            raise ValueError('松键确认与实际回执矛盾')
        records = list(self._records)
        peers = [p for p in records if r.epoch is not None and p.epoch == r.epoch]
        for p in peers:
            if p.key != r.key or p.started_at != r.started_at:
                raise ValueError('同 epoch 方向/起点矛盾')
            for name in ('completed_at', 'released_at'):
                a, b = getattr(p, name), getattr(r, name)
                if a is not None and b is not None and a != b:
                    raise ValueError('同 epoch 回执矛盾')
        completed = next((p.completed_at for p in peers if p.completed_at is not None), r.completed_at)
        released = next((p.released_at for p in peers if p.released_at is not None), r.released_at)
        if completed is not None and any(p.end > completed for p in (*peers, r)):
            raise ValueError('采样越过已知 epoch 结束')
        if released is not None and (completed is None or released < completed):
            raise ValueError('epoch 松键回执矛盾')
        r = replace(r, completed_at=completed, released_at=released,
                    release_confirmed=released is not None)
        records = [replace(p, completed_at=completed, released_at=released,
                           release_confirmed=released is not None) if p in peers else p for p in records]
        for p in records:
            overlap = max(p.start, r.start) < min(p.end, r.end)
            inside = p.start < r.start == r.end < p.end or r.start < p.start == p.end < r.end
            if (overlap or inside) and (p.epoch != r.epoch or p.key != r.key):
                raise ValueError('不同方向/epoch 实际覆盖重叠')
        merged: list[MotionInterval] = []
        for p in sorted((*records, r), key=lambda p: (p.start, p.end)):
            if merged and merged[-1].end >= p.start and (merged[-1].key, merged[-1].epoch) == (p.key, p.epoch):
                previous = merged.pop()
                merged.append(replace(previous, end=max(previous.end, p.end)))
            else:
                merged.append(p)
        # 所有校验成功后才写状态，拒绝追加不会改变账本。
        self._records = tuple(merged)
        self.prune(now=now, time_domain=time_domain)

    def prune(self, *, now: float, time_domain: str = 'monotonic') -> None:
        self._domain(time_domain)
        _finite(now)
        if now < self._now:
            raise ValueError('now 不得倒退')
        self._now = now
        cutoff = max(self._watermark, now - self.retention_seconds)
        kept = [r for r in self._records if r.end >= cutoff]
        while len(kept) > self.max_records:
            cutoff = max(cutoff, kept.pop(0).end)
        self._watermark = cutoff
        self._records = tuple(replace(r, start=max(r.start, cutoff)) for r in kept)

    def query(self, start: float, end: float, *, time_domain: str = 'monotonic') -> ExposureQuery:
        self._domain(time_domain)
        _finite(start, end)
        if end < start:
            raise ValueError('查询终点早于起点')
        clipped = [replace(r, start=max(start, r.start), end=min(end, r.end))
                   for r in self._records if r.start < end and r.end > start]
        unknown, cursor = [], start
        for r in clipped:
            if r.start > cursor:
                unknown.append((cursor, r.start))
            cursor = max(cursor, r.end)
        if cursor < end:
            unknown.append((cursor, end))
        w = tuple(r for r in clipped if 'W' in r.key)
        brakes = {r.epoch: BrakeReceipt(r.epoch, r.started_at, r.completed_at,
                                       r.released_at, r.release_confirmed)
                  for r in self._records if 'S' in r.key and r.started_at <= end
                  and (r.completed_at is None or r.completed_at >= start)}
        return ExposureQuery(start, end, self.time_domain, w, sum(r.end - r.start for r in w),
                             tuple(sorted(brakes.values(), key=lambda b: b.started_at)),
                             tuple(unknown), not unknown and start >= self._watermark, self._watermark)


@dataclass(frozen=True)
class VelocityEvidence:
    """窗口均速不是瞬时真值；残差、8m/20m位置误差不能自行变为认证。

    residual_estimate 仅供诊断。certified 必须由外部独立证明 effective_at
    瞬时向量误差 <= error，并显式 measurement_kind='instantaneous'；本层
    不提供 OLS 认证/拟合器，不验证调用者的物理证明或误差校准。
    """
    vx: float
    vy: float
    window_start: float
    window_end: float
    effective_at: float
    error: float
    quality: str
    source: str
    time_domain: str = 'monotonic'
    measurement_kind: str = 'window_average'

    def __post_init__(self):
        _finite(self.vx, self.vy, self.window_start, self.window_end, self.effective_at)
        if not self.window_start <= self.effective_at <= self.window_end:
            raise ValueError('有效时刻必须在窗口内')
        if (self.quality not in ('invalid', 'residual_estimate', 'certified')
                or self.measurement_kind not in ('window_average', 'instantaneous')
                or not self.source or not self.time_domain or self.error < 0. or math.isnan(self.error)):
            raise ValueError('速度质量、来源、时间域或误差无效')
        if self.quality == 'certified' and (self.measurement_kind != 'instantaneous' or not math.isfinite(self.error)):
            raise ValueError('认证需要明确的瞬时误差证明，不能只用窗口残差')


@dataclass(frozen=True)
class SpeedSafetyEvidence:
    speed_upper: float
    quality: str
    source: str
    effective_at: float
    now: float
    exposure: ExposureQuery


def infer_speed_upper(velocity: VelocityEvidence, ledger: MotionExposureLedger, *,
                      acceleration_bound: float, acceleration_source: str, now: float,
                      time_domain: str = 'monotonic') -> SpeedSafetyEvidence:
    """认证瞬时起点：norm + error + a*(实际W + 全部未知时间)。

    非认证/仅残差输入返回 unknown/inf，不输出冒充安全上界的拟合估计值。
    模型前提：速度模长增长只来自 W 且 <= 声明加速度界；有其他外力时
    应记为未知或另用全时模型。A/D、地形或外力若能加速，该前提不成立。
    返回 conditional_bound 仅代表调用者声明模型下的条件界，不是生产校准
    认证；acceleration_source 字符串本身不是物理证明。S 完成也不重置速度。
    """
    _finite(now, acceleration_bound)
    if acceleration_bound < 0. or not acceleration_source:
        raise ValueError('加速度界须非负且有来源')
    if velocity.time_domain != time_domain or velocity.window_end > now:
        raise ValueError('速度时间域或未来时间错误')
    exposure = ledger.query(velocity.effective_at, now, time_domain=time_domain)
    certified = velocity.quality == 'certified'
    upper = (math.hypot(velocity.vx, velocity.vy) + velocity.error
             + acceleration_bound * exposure.conservative_w_seconds) if certified else math.inf
    return SpeedSafetyEvidence(upper, 'conditional_bound' if certified else 'unknown',
                               f'{velocity.source}; acceleration={acceleration_source}; '
                               'assumption=W-only speed growth, caller-declared bound',
                               velocity.effective_at, now, exposure)
