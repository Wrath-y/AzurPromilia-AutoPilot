"""固定镜头 WASD 的方案 A 观测适配；只做感知，不持有控制器或输入接口。

主线程读取箭头；SIFT（含冷瓦片提取）只在一个 LatestWorker 中运行。
每次只允许一张在途帧，保留原始采集时刻、帧身份和会话/航线/重锚代次。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math
import time

from . import SCHEME_DEFAULT, SCHEME_LABEL_VERSION, scheme_id, scheme_label, scheme_letter
from .localizer import Fix
from .pipeline import LatestWorker


@dataclass(frozen=True)
class _FrameJob:
    epoch: int
    session_id: str
    route_id: str
    frame_id: object
    captured_at: float
    source_frame: object
    image: object
    prior: tuple[float, float]
    search_radius: float


@dataclass(frozen=True)
class WasdFix:
    job: _FrameJob
    fix: Fix

    @property
    def frame(self):
        return self.job.source_frame

    @property
    def frame_id(self):
        return self.job.frame_id


class WasdBPerception:
    """有容量才复制，结果只消费一次；reset 不等待正在计算的旧代次。"""

    def __init__(self, localizer, *, session_id, route_id, worker_factory=LatestWorker,
                 clock=time, max_age=.75):
        self.localizer = localizer
        self.session_id = session_id
        self.route_id = route_id
        self.clock = clock
        self.max_age = float(max_age)
        self.worker = worker_factory('wasd-sift')
        self.epoch = 0
        self.cutoff = -math.inf
        self._pending = None
        self._last_submitted = -math.inf
        self._last_consumed = -math.inf
        self.closed = False
        self.stopped = False
        self.submitted = 0
        self.consumed = 0
        self.accepted = 0
        self.drops = Counter()
        self.last_reason = ''
        self.last_fix = None

    def reject(self, reason):
        self.drops[reason] += 1
        self.last_reason = reason

    def reset(self, *, after=None):
        """TP/大地图锚定后使旧任务失效，不等待或并发调用 localizer。"""
        self.epoch += 1
        self.cutoff = self.clock.perf_counter() if after is None else float(after)
        self._pending = None
        self._last_submitted = self._last_consumed = self.cutoff
        self.last_reason = 'reset'

    def submit(self, frame, captured_at, *, frame_id, prior, search_radius, now=None):
        if self.closed:
            self.reject('closed')
            return False
        # 无容量时不做截图复制；也不把 pending 当作定位失败票。
        if self._pending is not None or not self.worker.idle:
            self.reject('busy')
            return False
        now = self.clock.perf_counter() if now is None else now
        if (captured_at is None or not math.isfinite(captured_at)
                or not 0 <= now - captured_at <= self.max_age):
            self.reject('stale_frame')
            return False
        if captured_at <= self._last_submitted:
            self.reject('duplicate_or_old_frame')
            return False
        if (frame_id is None or frame is None or getattr(frame, 'ndim', 0) < 2
                or not getattr(frame, 'size', 0)):
            self.reject('frame_identity')
            return False
        if (prior is None or len(prior) != 2 or not all(math.isfinite(v) for v in prior)
                or not math.isfinite(search_radius) or search_radius <= 0):
            self.reject('invalid_prior')
            return False
        job = _FrameJob(self.epoch, self.session_id, self.route_id, frame_id, captured_at,
                        frame, frame.copy(), tuple(prior), float(search_radius))
        if not self.worker.submit(self._locate, job):
            self.reject('worker_unavailable')
            return False
        self._pending = job
        self._last_submitted = captured_at
        self.submitted += 1
        return True

    def _locate(self, job):
        fix = self.localizer.locate(job.image, job.captured_at,
                                    prior=job.prior, search_radius=job.search_radius)
        # 主线程会直接采纳 fix 并写轨迹，不能只转换舍入后的 last_fix 报告。
        # 保留原精度和无效 sigma，后续门控仍拒绝无效观测；JSON 才用 null。
        fix = replace(fix,
            position=None if fix.position is None else tuple(float(v) for v in fix.position),
            sigma=float(fix.sigma), captured_at=float(fix.captured_at),
            inliers=int(fix.inliers), second=int(fix.second), matches=int(fix.matches),
            keypoints=int(fix.keypoints), accepted=bool(fix.accepted), elapsed=float(fix.elapsed))
        return WasdFix(job, fix)

    def take(self, *, now=None):
        """先于提交节流调用；异常照常交给主线程，绝不降级为旧版 C/NCC。"""
        result = self.worker.take()
        if result is None:
            return None
        now = self.clock.perf_counter() if now is None else now
        if not isinstance(result, WasdFix):
            self.reject('invalid_result')
            return None
        job, fix = result.job, result.fix
        pending = self._pending
        if job is pending:
            self._pending = None
        if self.closed or (job.epoch, job.session_id, job.route_id) != (
                self.epoch, self.session_id, self.route_id):
            self.reject('old_epoch')
            return None
        if job.captured_at <= self._last_consumed:
            self.reject('duplicate_or_out_of_order')
            return None
        if job is not pending:
            self.reject('frame_identity')
            return None
        self._last_consumed = job.captured_at
        if fix.captured_at != job.captured_at:
            self.reject('fix_timestamp_mismatch')
            return None
        if not 0 <= now - fix.captured_at <= self.max_age:
            self.reject('stale_result')
            return None
        if fix.backend not in ('sift', 'dense_ncc', 'spectral_dense'):
            self.reject('wrong_backend')
            return None
        if fix.accepted and (fix.position is None or len(fix.position) != 2
                or not all(math.isfinite(v) for v in fix.position)
                or not math.isfinite(fix.sigma) or fix.sigma <= 0):
            self.reject('invalid_native_fix')
            return None
        if fix.accepted and math.dist(fix.position, job.prior) > job.search_radius:
            self.reject('outside_prediction_window')
            return None
        self.consumed += 1
        self.accepted += int(fix.accepted)
        self.last_fix = fix.to_dict()
        self.last_reason = '' if fix.accepted else (fix.reason or 'native_rejected')
        return result

    def close(self, timeout=.5):
        """有界停止；失败仍保留实例，调用方不得另建并行 localizer。"""
        self.closed = True
        self._pending = None
        self.stopped = bool(self.worker.stop(timeout=min(.5, max(0., timeout))))
        if not self.stopped:
            self.last_reason = 'close_timeout'
        return self.stopped

    def diagnostics(self):
        return {'scheme': scheme_letter(SCHEME_DEFAULT), 'scheme_raw': SCHEME_DEFAULT,
                'scheme_id': scheme_id(SCHEME_DEFAULT), 'scheme_label': scheme_label(SCHEME_DEFAULT),
                'label_version': SCHEME_LABEL_VERSION, 'source': 'minimap_sift', 'session_id': self.session_id,
                'route_id': self.route_id, 'epoch': self.epoch,
                'submitted': self.submitted, 'consumed': self.consumed, 'accepted': self.accepted,
                'async_drops': dict(self.drops), 'worker_dropped': self.worker.dropped,
                'pending': self._pending is not None, 'reason': self.last_reason,
                'last_fix': self.last_fix, 'closed': self.closed, 'stopped': self.stopped}
