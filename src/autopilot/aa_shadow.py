"""AA独立影子消费：单槽、总计不超过1Hz，只返回报告，不写导航或发现。

每次只轮转一个开启模块；冷创建/单瓦片准备也占一个任务。150ms为协作截止，
OpenCV原生调用不能在线程里强抢占，实际超时明确报告且不认收益，不继续追加工作。
"""
from __future__ import annotations

from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Mapping

import numpy as np

from src.experiment_registry import (BY_ID, SHELL_TEMPLATE_RELATIVE, SHELL_MANIFEST_MAX_BYTES,
    SHELL_MAX_ASSETS, SHELL_MAX_ASSET_BYTES, SHELL_MAX_TOTAL_BYTES, validate_value)
from src.image.minimap_special_icon import _egg_shells
from src.inference.contracts import FrameContext
from src.map.geometry import Point
from src.map.wasd_navigation import Context, Measurement
from src.perception.icons.baseline import load_template
from src.perception.icons.local_verify import verify_candidates
from .aa_feature_cache import FeatureCachedSiftLocalizer
from .aa_localizer import AALayeredLocalizer, AAPatchLocalizer
from .aa_recovery import RecoveryConfig, RecoveryDecision, SearchPriorRecovery
from .aa_structural_sift import StructuralSiftLocalizer
from .geometry import MinimapRoi
from .localizer import CorridorImage, Fix, QUERY_R_OUT, TILE, TILE_PAD
from .pipeline import LatestWorker

VERSION = 'aa-shadow-worker-v1'
MODULES = ('localization_shadow', 'icon_mask_shadow', 'recovery_shadow', 'shell_shadow')
INTERVAL = 1.0
JOB_SECONDS = .150
MAX_SOURCE_AGE = .75
MAX_SAMPLES = 32
MAX_CORRIDOR_PIXELS = 16_000_000
MAX_TILE_PIXELS = 1_000_000
MAX_DESCRIPTORS = 12_000
MAX_CACHED_TILES = 16


def _number(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_)) and math.isfinite(float(value)))


def _position(value):
    return (isinstance(value, (tuple, list)) and len(value) == 2
            and all(_number(v) for v in value))


def _safe(value, depth=0):
    """只投影有限JSON，异常原文/对象/图片与绝对路径不能进入发布报告。"""
    if depth > 8:
        return None
    if value is None or type(value) in (bool, int):
        return value
    if _number(value):
        return float(value)
    if isinstance(value, str):
        if re.search(r'(?:[A-Za-z]:[\\/]|\\\\|(?:^|\s)/(?:[^\s/]+/))', value):
            return '[redacted_path]'
        return value[:200]
    if isinstance(value, (list, tuple)):
        return [_safe(item, depth+1) for item in value[:32]]
    if isinstance(value, dict):
        return {str(key)[:80]: _safe(item, depth+1) for key, item in list(value.items())[:64]
                if type(key) is str}
    return None


def _copy_roi(frame, half):
    """仅一份原几何ROI；只接受1080p或调用方明确提交的167/193归一ROI。"""
    h, w = frame.shape[:2]
    if h == w and h in (167, 193):
        image = frame.copy(order='C')
        roi = MinimapRoi(image, (w/2., (h-1)/2.), 1.)
    elif (h, w) == (1080, 1920):
        image = frame[123-half:124+half, 144-half:145+half].copy(order='C')
        roi = MinimapRoi(image, (half+.5, float(half)), 1.)
    else:
        raise ValueError('roi_geometry')
    image.setflags(write=False)
    return roi


def _frame_snapshot(frame):
    return FrameContext(frame.frame_id, frame.captured_at, frame.clock_domain, frame.sequence,
                        frame.run_id, frame.route_id, tuple(frame.original_size))


def _identity(frame, context, epoch):
    return (frame.run_id, frame.route_id, context, epoch)


@dataclass(frozen=True)
class _Job:
    module: str
    variant: str
    generation: int
    captured_at: float
    submitted_at: float
    frame_context: FrameContext
    context: Context
    epoch: int
    original_fix: Fix | None
    predicted: tuple[float, float] | None
    predicted_at: float | None
    anchor: Measurement | None
    anchor_frame: FrameContext | None
    visible_world: bool
    roi: MinimapRoi | None = None
    copy_ms: float = 0.


class AAShadowWorker:
    """runner传原始同源数据，主线程poll合并有限报告，绝不回写控制。

    selections使用registry.selection的四个id键。captured_at与FrameContext必须一致，
    predicted_at只能是该源帧时刻；原SIFT若非同帧只视为缺失基线，不伪造配对。
    pause失败禁止resume；close失败保留worker/模型引用，确认退出后才解除下次启动屏障。
    """
    _residual_lock = threading.Lock()
    _unclosed = set()  # 仅close尚未确认的资源；普通运行实例不实行全局单例。

    def __init__(self, corridor: CorridorImage | None, selections: Mapping[str, str], *,
                 data_root, epoch: int, units_per_meter: float = 3.2768,
                 clock=time, worker_factory=None):
        if type(epoch) is not int or epoch < 0:
            raise ValueError('影子epoch必须为非负整数')
        if not _number(units_per_meter) or units_per_meter <= 0:
            raise ValueError('影子地图单位比例必须为有限正数')
        self.units_per_meter = float(units_per_meter)
        self.selections = {key: validate_value(BY_ID[key]['key'], selections.get(key, 'off'))
                           for key in MODULES}
        self._active = tuple(key for key in MODULES if self.selections[key] != 'off')
        self.epoch, self.clock = epoch, clock
        self._lock = threading.RLock()
        self._worker = None
        self._models, self._unavailable = {}, {}
        self._template = self._recovery = self._seeded_anchor = None
        self._corridor = None
        self._identity = self._pending = None
        self._generation = self._cursor = 0
        self._last_stamp = self._last_sequence = None
        self._last_submit = -math.inf
        self._paused = self._pause_ok = self._closing = self._closed = False
        self._status = 'active' if self.enabled else 'off'
        self._counts = Counter()
        self._samples = deque(maxlen=MAX_SAMPLES)
        self._dirty = self.enabled
        self._last_rejection = None
        self._module_reports = {}
        for key in self._active:
            variant = next(v for v in BY_ID[key]['variants'] if v['value'] == self.selections[key])
            self._module_reports[key] = dict(selection=self.selections[key], version=variant['version'],
                status='pending', reason='not_sampled', counts={},
                computation_ms=dict(total=0., maximum=0., cold_total=0.))
        if not self.enabled:
            return
        self._manifest = Path(data_root) / SHELL_TEMPLATE_RELATIVE
        # 独立仿射对象、只读视图；SIFT/灰度/惰性瓦片在后台独立创建，不借生产对象。
        if isinstance(corridor, CorridorImage):
            image = corridor.image
            if (isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3
                    and image.shape[2] == 3 and min(image.shape[:2]) >= 167
                    and image.shape[0]*image.shape[1] <= MAX_CORRIDOR_PIXELS
                    and all(_number(v) for v in (corridor.scale, corridor.ox, corridor.oy))
                    and corridor.scale > 0):
                readonly = image.view()
                readonly.setflags(write=False)
                self._corridor = CorridorImage(readonly, float(corridor.scale),
                                                float(corridor.ox), float(corridor.oy))
        with self._residual_lock:
            if self._unclosed:
                self._status = 'owner_unavailable'
                self._last_rejection = 'previous_close_unconfirmed'
                return
            try:
                self._worker = (worker_factory or LatestWorker)('aa-shadow')
            except Exception:
                self._status = 'owner_unavailable'
                self._last_rejection = 'worker_unavailable'

    @property
    def enabled(self):
        return bool(self._active)

    def _reject(self, reason):
        self._counts[reason] += 1
        self._last_rejection, self._dirty = reason, True
        return False

    def _freeze(self, frame, captured_at, frame_context, context, epoch, original_fix,
                predicted, predicted_at, anchor, anchor_frame, visible_world, now):
        if (not isinstance(frame_context, FrameContext) or not isinstance(context, Context)
                or frame_context.clock_domain != 'perf_counter'
                or not all(type(v) is str and 0 < len(v) <= 160 for v in
                           (frame_context.frame_id, frame_context.run_id, frame_context.route_id))
                or not _number(captured_at) or frame_context.captured_at != captured_at
                or not _number(now) or not 0 <= now-captured_at <= MAX_SOURCE_AGE):
            return None, 'source_rejected'
        frozen_frame = _frame_snapshot(frame_context)
        frozen_context = Context(context.map_id, context.camera_id, context.speed_id, context.calibration_id)
        identity = _identity(frozen_frame, frozen_context, epoch)
        if (type(epoch) is not int or epoch != self.epoch
                or self._identity is not None and identity != self._identity):
            return None, 'context_rejected'
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
                or frame.dtype != np.uint8 or frame.shape[:2] not in ((1080, 1920), (167, 167), (193, 193))
                or frozen_frame.original_size not in ((0, 0), (frame.shape[1], frame.shape[0]))):
            return None, 'source_rejected'
        if (self._last_stamp is not None and captured_at <= self._last_stamp
                or frozen_frame.sequence is not None and self._last_sequence is not None
                and frozen_frame.sequence <= self._last_sequence):
            return None, 'source_rejected'
        if predicted is not None or predicted_at is not None:
            if not _position(predicted) or not _number(predicted_at) or predicted_at != captured_at:
                return None, 'source_rejected'
            predicted = tuple(float(v) for v in predicted)
        # 不接受fused结果冒充原SIFT；不同帧结果保持缺失，禁止挪用其位置作prior。
        raw = None
        if (isinstance(original_fix, Fix) and original_fix.backend == 'sift'
                and original_fix.captured_at == captured_at and type(original_fix.accepted) is bool
                and (original_fix.position is None or _position(original_fix.position))
                and isinstance(original_fix.sigma, (int, float))
                and not math.isnan(original_fix.sigma) and original_fix.sigma > 0
                and _number(original_fix.elapsed) and original_fix.elapsed >= 0
                and all(type(getattr(original_fix, key)) is int and getattr(original_fix, key) >= 0
                        for key in ('inliers', 'second', 'matches', 'keypoints'))
                and type(original_fix.reason) is str):
            raw = replace(original_fix, position=None if original_fix.position is None
                          else tuple(float(v) for v in original_fix.position))
        trusted, trusted_frame = None, None
        if (isinstance(anchor, Measurement) and isinstance(anchor_frame, FrameContext)
                and anchor.verified is True and anchor.source == 'bigmap_player_marker'
                and anchor.context == frozen_context and anchor_frame.clock_domain == 'perf_counter'
                and _identity(anchor_frame, frozen_context, epoch) == identity
                and anchor.frame_id == anchor_frame.frame_id
                and anchor.captured_at == anchor_frame.captured_at
                and 0 <= captured_at-anchor.captured_at <= 3.):
            trusted_frame = _frame_snapshot(anchor_frame)
            trusted = Measurement(Point(float(anchor.position.x), float(anchor.position.y)),
                anchor.captured_at, anchor.frame_id, frozen_context, True, 'bigmap_player_marker')
        module = self._active[self._cursor % len(self._active)]
        return _Job(module, self.selections[module], self._generation, captured_at, now,
            frozen_frame, frozen_context, epoch, raw, predicted, predicted_at,
            trusted, trusted_frame, visible_world is True), None

    def submit(self, frame: np.ndarray, *, captured_at: float, frame_context: FrameContext,
               context: Context, epoch: int, original_fix: Fix | None = None,
               predicted: tuple | None = None, predicted_at: float | None = None,
               anchor: Measurement | None = None, anchor_frame: FrameContext | None = None,
               visible_world: bool = False) -> bool:
        if not self.enabled:
            return False
        with self._lock:
            if self._closing or self._closed:
                return self._reject('closed_rejected')
            if self._worker is None:
                return self._reject('owner_unavailable')
            if self._paused:
                return self._reject('paused_rejected')
            # 不能使用LatestWorker自带的覆盖排队：忙时先拒绝，才会碰图像。
            if not self._worker.idle:
                return self._reject('busy')
            now = self.clock.perf_counter()
            try:
                job, rejection = self._freeze(frame, captured_at, frame_context, context, epoch,
                    original_fix, predicted, predicted_at, anchor, anchor_frame, visible_world, now)
            except Exception:
                return self._reject('source_rejected')
            if rejection:
                return self._reject(rejection)
            # 先领取上一任务，避免LatestWorker的唯一结果槽被下一次完成覆盖。
            self._collect(job.frame_context, job.context, job.epoch)
            if now-self._last_submit < INTERVAL:
                return self._reject('rate_limited')
            try:
                needs_image = (job.module in ('localization_shadow', 'icon_mask_shadow')
                    or job.module == 'shell_shadow' and job.visible_world)
                if needs_image:
                    start = self.clock.perf_counter()
                    roi = _copy_roi(frame, 96 if job.module == 'shell_shadow' else 83)
                    job = replace(job, roi=roi, copy_ms=max(0., self.clock.perf_counter()-start)*1000.)
                    self._counts['roi_copies'] += 1
                if not self._worker.submit(self._execute, job):
                    return self._reject('worker_rejected')
            except Exception:
                return self._reject('submit_error')
            self._identity = _identity(job.frame_context, job.context, job.epoch)
            self._last_stamp, self._last_sequence = job.captured_at, job.frame_context.sequence
            self._last_submit, self._pending = now, job
            self._cursor += 1
            self._counts['submitted'] += 1
            self._dirty = True
            return True

    def _sample(self, job, *, status, reason, rawresult, started, completed, cold_ms=0.):
        baseline = job.original_fix.to_dict() if job.original_fix is not None else None
        computation_ms = max(0., completed-started)*1000.
        candidate = rawresult.get('fix') if isinstance(rawresult, dict) else None
        comparison = dict(baseline_available=baseline is not None, baseline=baseline,
            reason='same_frame_raw_sift_only' if baseline is not None else 'same_frame_original_fix_unavailable',
            position_delta_units=None, computation_delta_ms=None)
        if isinstance(candidate, dict) and baseline is not None:
            if (candidate.get('accepted') is True and baseline.get('accepted') is True
                    and _position(candidate.get('position')) and _position(baseline.get('position'))):
                comparison['position_delta_units'] = math.dist(candidate['position'], baseline['position'])
            if _number(baseline.get('elapsed_ms')):
                comparison['computation_delta_ms'] = computation_ms-baseline['elapsed_ms']
        benefit = ('same_frame_cost_only_no_ground_truth' if baseline is not None
                   else 'candidate_only_no_ground_truth_same_frame_original_fix_unavailable')
        if job.module == 'localization_shadow' and job.variant == 'feature_cache':
            comparison.update(computation_delta_ms=None, same_candidate_set_verified=False,
                              reason='independent_search_window_not_cache_ab')
            benefit = 'cache_toggle_cost_requires_offline_same_window_comparison'
        if status in ('error', 'stale', 'budget_exceeded', 'warming', 'unavailable', 'cancelled'):
            benefit = reason
        return _safe(dict(module=job.module, selection=job.variant,
            version=self._module_reports[job.module]['version'], status=status, reason=reason,
            context=dict(frame=job.frame_context.to_dict(), navigation=asdict(job.context),
                         epoch=job.epoch, generation=job.generation),
            time=dict(captured_at=job.captured_at, submitted_at=job.submitted_at, started_at=started,
                      completed_at=completed, queue_ms=max(0., started-job.submitted_at)*1000.,
                      copy_ms=job.copy_ms, computation_ms=computation_ms, cold_ms=cold_ms,
                      source_age_ms=max(0., completed-job.captured_at)*1000.,
                      job_ms=max(0., completed-job.submitted_at)*1000., budget_ms=150.),
            source=dict(predicted=job.predicted, predicted_at=job.predicted_at,
                        original_fix_captured_at=None if baseline is None else baseline['captured_at']),
            rawresult=rawresult, comparison=comparison, benefit_claimed=False, benefit_reason=benefit))

    def _execute(self, job):
        started = self.clock.perf_counter()
        cold_ms = 0.
        try:
            if self._paused or self._closing or job.generation != self._generation:
                status, reason, raw = 'cancelled', 'generation_changed', {}
            elif not 0 <= started-job.captured_at <= MAX_SOURCE_AGE:
                status, reason, raw = 'stale', 'source_expired', {}
            elif started-job.submitted_at >= JOB_SECONDS:
                status, reason, raw = 'budget_exceeded', 'job_budget_exceeded', {}
            else:
                status, reason, raw, cold_ms = self._run_module(job, job.submitted_at+JOB_SECONDS)
        except BaseException as exc:  # 后台故障仅作为影子报告；不交LatestWorker.take重抛控制线程。
            status, reason, raw = 'error', 'candidate_error', {'error_type': type(exc).__name__}
        completed = self.clock.perf_counter()
        if completed-job.submitted_at > JOB_SECONDS:
            raw = dict(raw, candidate_reason=reason)
            status, reason = 'budget_exceeded', 'job_budget_exceeded'
        elif not 0 <= completed-job.captured_at <= MAX_SOURCE_AGE:
            raw = dict(raw, candidate_reason=reason)
            status, reason = 'stale', 'source_expired'
        return self._sample(job, status=status, reason=reason, rawresult=raw,
                            started=started, completed=completed, cold_ms=cold_ms)

    def _run_module(self, job, deadline):
        if job.module == 'recovery_shadow':
            return self._run_recovery(job)
        if job.module == 'shell_shadow':
            return self._run_shell(job, deadline)
        return self._run_localizer(job, deadline)

    def _tile_plan(self, prior, radius):
        corridor = self._corridor
        h, w = corridor.image.shape[:2]
        u, v = corridor.to_pixel(*prior)
        # layered失败后的±4px复核也必须落在已准备瓦片里。
        reach = radius*corridor.scale+QUERY_R_OUT+8.
        x0, x1 = max(0., u-reach), min(w-1., u+reach)
        y0, y1 = max(0., v-reach), min(h-1., v+reach)
        if x1 <= x0 or y1 <= y0:
            return (), 'outside_corridor'
        nx, ny = int(x1//TILE)-int(x0//TILE)+1, int(y1//TILE)-int(y0//TILE)+1
        if nx*ny > 4:
            return (), 'tile_budget'
        keys = tuple((tx, ty) for ty in range(int(y0//TILE), int(y1//TILE)+1)
                     for tx in range(int(x0//TILE), int(x1//TILE)+1))
        pixels = sum((min(w, (tx+1)*TILE+TILE_PAD)-max(0, tx*TILE-TILE_PAD)) *
                     (min(h, (ty+1)*TILE+TILE_PAD)-max(0, ty*TILE-TILE_PAD)) for tx, ty in keys)
        return ((), 'tile_budget') if pixels > MAX_TILE_PIXELS else (keys, None)

    def _run_localizer(self, job, deadline):
        if self._corridor is None:
            return 'unavailable', 'corridor_unavailable_or_budget', {}, 0.
        prior = job.predicted
        if prior is None and job.original_fix is not None and job.original_fix.accepted:
            prior = job.original_fix.position
        if prior is None:
            return 'diagnostic', 'source_prior_required', {}, 0.
        radius = min(45.*self.units_per_meter, 60./self._corridor.scale)
        keys, rejection = self._tile_plan(prior, radius)
        if rejection:
            return 'diagnostic', rejection, {}, 0.
        if job.module not in self._models:
            started = self.clock.perf_counter()
            cls = (StructuralSiftLocalizer if job.module == 'icon_mask_shadow' else
                   FeatureCachedSiftLocalizer if job.variant == 'feature_cache' else
                   AAPatchLocalizer if job.variant == 'patch' else AALayeredLocalizer)
            self._models[job.module] = cls(self._corridor)
            return 'warming', 'cold_initialization', {'prepared_tiles': 0}, max(0., self.clock.perf_counter()-started)*1000.
        model = self._models[job.module]
        sift = (model.sift if job.module == 'localization_shadow'
                and job.variant != 'feature_cache' else model)
        missing = next((key for key in keys if key not in sift._tiles), None)
        if missing is not None:
            # 精确为本次先验所需瓦片预热；每任务最多一块，不每tick扫描整走廊。
            started = self.clock.perf_counter()
            if started >= deadline:
                return 'budget_exceeded', 'job_budget_exceeded', {}, 0.
            if len(sift._tiles) >= MAX_CACHED_TILES:
                expired = next((key for key in sift._tiles if key not in keys), None)
                if expired is not None:
                    if isinstance(sift, FeatureCachedSiftLocalizer):
                        sift.clear_cache()
                    del sift._tiles[expired]
            sift._tile(*missing)
            return 'warming', 'cold_tile', {'prepared_tiles': 1}, max(0., self.clock.perf_counter()-started)*1000.
        if sum(len(sift._tiles[key].descriptors) for key in keys) > MAX_DESCRIPTORS:
            return 'diagnostic', 'descriptor_budget', {}, 0.
        if self.clock.perf_counter() >= deadline:
            return 'budget_exceeded', 'job_budget_exceeded', {}, 0.
        roi = job.roi
        if job.variant == 'feature_cache' and roi.image.shape[:2] == (193, 193):
            roi = MinimapRoi(roi.image[13:180, 13:180], (83.5, 83.), roi.scale)
        result = model.locate_roi(roi, job.captured_at, prior=prior, search_radius=radius)
        if not isinstance(result, Fix) or result.captured_at != job.captured_at:
            return 'error', 'candidate_source_mismatch', {}, 0.
        return ('candidate', result.reason or 'accepted',
                {'fix': result.to_dict(), 'diagnostics': getattr(model, 'last_diagnostics', {}),
                 'prior': prior, 'search_radius': radius}, 0.)

    def _run_recovery(self, job):
        if self._recovery is None:
            self._recovery = SearchPriorRecovery(job.context, run_id=job.frame_context.run_id,
                route_id=job.frame_context.route_id, epoch=job.epoch,
                config=RecoveryConfig(units_per_meter=self.units_per_meter))
        recovery = self._recovery
        anchor_key = None if job.anchor is None else (job.anchor.frame_id, job.anchor.captured_at)
        if anchor_key is not None and anchor_key != self._seeded_anchor:
            try:
                recovery.seed(job.anchor, frame=job.anchor_frame)
                self._seeded_anchor = anchor_key
            except ValueError:
                pass  # 旧锚不重打时间，也不能推翻已经更新的可信链。
        if self._seeded_anchor is None:
            decision = RecoveryDecision(False, 'anchor_required', job.captured_at, job.frame_context.frame_id)
        elif job.original_fix is None:
            decision = RecoveryDecision(False, 'same_frame_original_fix_required',
                                        job.captured_at, job.frame_context.frame_id)
        else:
            decision = recovery.offer(job.original_fix, job.frame_context, context=job.context,
                epoch=job.epoch, predicted=job.predicted, predicted_at=job.predicted_at,
                now=self.clock.perf_counter())
        search = recovery.next_search(predicted=job.predicted, now=self.clock.perf_counter())
        return 'diagnostic', decision.reason, {'decision': asdict(decision), 'search': asdict(search)}, 0.

    def _load_shell(self):
        path = self._manifest
        if not path.is_file():
            return 'template_missing'
        # 只核清单明确列出的素材；读盘和解码有大小上限，绝不扫描未知目录或安装。
        if path.stat().st_size > SHELL_MANIFEST_MAX_BYTES:
            return 'template_budget'
        manifest = json.loads(path.read_text(encoding='utf-8'))
        assets = manifest.get('assets')
        if not isinstance(assets, dict) or len(assets) > SHELL_MAX_ASSETS:
            return 'template_budget'
        total = 0
        root = path.parent.resolve()
        for record in assets.values():
            relative = Path(record['path'])
            if relative.is_absolute() or relative.drive or '..' in relative.parts:
                return 'template_invalid'
            asset = (root/relative).resolve()
            if not asset.is_relative_to(root):
                return 'template_invalid'
            size = asset.stat().st_size
            total += size
            if size > SHELL_MAX_ASSET_BYTES or total > SHELL_MAX_TOTAL_BYTES:
                return 'template_budget'
        template = load_template(path)
        if max(template.mask.shape) > 64:
            return 'template_budget'
        self._template = template
        return None

    def _run_shell(self, job, deadline):
        if not job.visible_world:
            return 'diagnostic', 'visibility_unknown', {}, 0.
        if 'shell_shadow' in self._unavailable:
            return 'unavailable', self._unavailable['shell_shadow'], {}, 0.
        cold_ms = 0.
        if self._template is None:
            started = self.clock.perf_counter()
            try:
                reason = self._load_shell()
            except FileNotFoundError:
                reason = 'template_missing'
            except Exception:
                reason = 'template_invalid'
            cold_ms = max(0., self.clock.perf_counter()-started)*1000.
            if reason:
                self._unavailable['shell_shadow'] = reason
                return 'unavailable', reason, {}, cold_ms
            if job.variant != 'local_same_frame':
                return 'warming', 'cold_template', {'template_id': self._template.template_id}, cold_ms
            now = self.clock.perf_counter()
            if now >= deadline:
                return 'budget_exceeded', 'job_budget_exceeded', {}, cold_ms
            if not 0 <= now-job.captured_at <= MAX_SOURCE_AGE:
                return 'stale', 'source_expired', {}, cold_ms
            if self._paused or self._closing or job.generation != self._generation:
                return 'cancelled', 'generation_changed', {}, cold_ms
        # world是屏幕门；ROI仍是小地图，旧提案器必须用world=False的原小地图几何。
        proposals = _egg_shells(job.roi.image, 1., world=False)
        centers = []
        for item in proposals:
            center = tuple(float(v) for v in item[0])
            if center not in centers:
                centers.append(center)
            if len(centers) > 8:
                return 'diagnostic', 'proposal_budget', {'proposal_count': len(proposals)}, cold_ms
        raw = {'proposal_count': len(proposals), 'proposal_centers': centers,
               'template_id': self._template.template_id}
        if self.clock.perf_counter() >= deadline:
            return 'budget_exceeded', 'job_budget_exceeded', raw, cold_ms
        verified = verify_candidates(job.roi.image, [self._template], centers,
                                     radius_px=3, max_candidates=8, visibility='visible')
        raw['verification'] = verified
        return 'candidate' if verified['status'] == 'candidate' else 'diagnostic', verified['reason'], raw, cold_ms

    def _collect(self, frame_context, context, epoch):
        if self._worker is None:
            return
        matches = (isinstance(frame_context, FrameContext) and isinstance(context, Context)
            and type(epoch) is int and epoch == self.epoch
            and (self._identity is None or _identity(frame_context, context, epoch) == self._identity))
        try:
            sample = self._worker.take()
        except BaseException as exc:
            job = self._pending
            now = self.clock.perf_counter()
            sample = None if job is None else self._sample(job, status='error', reason='worker_error',
                rawresult={'error_type': type(exc).__name__}, started=now, completed=now)
        if not matches:
            self._pending = None
            self._counts['context_rejected'] += 1
            self._dirty = True
            return
        if sample is None:
            return
        job, self._pending = self._pending, None
        if (job is None or job.generation != self._generation or self._paused or self._closing
                or sample['context']['generation'] != job.generation):
            self._counts['discarded_results'] += 1
            self._dirty = True
            return
        now = self.clock.perf_counter()
        if not 0 <= now-job.captured_at <= MAX_SOURCE_AGE:
            sample.update(status='stale', reason='result_expired', benefit_claimed=False,
                          benefit_reason='result_expired')
        sample['time']['consumed_at'] = now
        sample['time']['consumed_source_age_ms'] = max(0., now-job.captured_at)*1000.
        self._counts['completed'] += 1
        self._counts[sample['status']] += 1
        module = self._module_reports[job.module]
        module.update(status=sample['status'], reason=sample['reason'])
        counts = module['counts']
        counts['completed'] = counts.get('completed', 0)+1
        counts[sample['status']] = counts.get(sample['status'], 0)+1
        timing = module['computation_ms']
        timing['total'] += sample['time']['computation_ms']
        timing['maximum'] = max(timing['maximum'], sample['time']['computation_ms'])
        timing['cold_total'] += sample['time']['cold_ms']
        if len(self._samples) == MAX_SAMPLES:
            self._counts['samples_dropped'] += 1
        self._samples.append(sample)
        self._dirty = True

    def poll(self, *, frame_context: FrameContext, context: Context, epoch: int) -> dict | None:
        """主线程读取；返回完整有界快照（无变化None），直接替换报告aa_shadow字段。"""
        if not self.enabled:
            return None
        with self._lock:
            matches = (isinstance(frame_context, FrameContext) and isinstance(context, Context)
                and type(epoch) is int and epoch == self.epoch
                and (self._identity is None or _identity(frame_context, context, epoch) == self._identity))
            self._collect(frame_context, context, epoch)
            if not matches or not self._dirty:
                return None
            self._dirty = False
            return deepcopy(dict(version=VERSION, selections=self.selections, status=self._status,
                epoch=self.epoch, generation=self._generation, counts=dict(self._counts),
                last_rejection=self._last_rejection, modules=self._module_reports, samples=list(self._samples)))

    def pause(self, timeout=0.) -> bool:
        with self._lock:
            if not self.enabled or self._closed:
                return True
            if self._worker is None or self._closing:
                return False
            if not self._paused:
                self._paused = True
                self._generation += 1
            self._pause_ok = False
            self._dirty = True
            try:
                ok = self._worker.quiesce(max(0., float(timeout)))
            except Exception:
                ok = False
            if not ok:
                self._status = 'pause_unconfirmed'
                return False
            try:
                self._worker.take()
            except BaseException:
                self._counts['error'] += 1
            self._pending = self._recovery = self._seeded_anchor = None
            for model in self._models.values():
                if isinstance(model, FeatureCachedSiftLocalizer):
                    model.clear_cache()
            self._last_stamp = self._last_sequence = None
            self._pause_ok, self._status = True, 'paused'
            return True

    def resume(self) -> bool:
        with self._lock:
            if not self.enabled:
                return True
            if self._worker is None or self._closing or self._closed:
                return False
            if not self._paused:
                return True
            if not self._pause_ok:
                return False
            self._worker.resume()
            self._paused, self._pause_ok, self._status, self._dirty = False, False, 'active', True
            return True

    def close(self, timeout=1.) -> bool:
        with self._lock:
            if self._closed or not self.enabled:
                return True
            self._closing = self._paused = True
            self._generation += 1
            with self._residual_lock:
                self._unclosed.add(self)
            try:
                stopped = self._worker is None or self._worker.stop(max(0., float(timeout)))
            except Exception:
                stopped = False
            self._dirty = True
            if not stopped:
                self._status = 'close_unconfirmed'
                return False
            self._worker = self._pending = self._recovery = self._template = self._corridor = None
            self._models.clear()
            self._closed, self._status = True, 'closed'
            with self._residual_lock:
                self._unclosed.discard(self)
            return True


__all__ = ['AAShadowWorker']
