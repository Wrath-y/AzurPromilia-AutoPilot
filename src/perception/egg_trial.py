"""蛋模型试用的纯帧处理与单槽后台准入；不截图、不控制、不写发现或文件。

captured_at 使用来源的 perf_counter 秒，observation_time 必须由主线程一次映射。
initialize 显式决定模型可用性；运行时错误锁存，由session明确降级规则识别。
"""
from __future__ import annotations

from collections import Counter, OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass, field, replace
import math
import threading
import time
from types import MappingProxyType

import numpy as np

from src.autopilot.pipeline import LatestWorker
from src.image.minimap_special_icon import (
    CENTER, MINIMAP_RADIUS_PX, classify_minimap_candidate, minimap_icon_edge_clamped,
)
from src.inference.contracts import FrameContext
from src.inference.manifest import load_manifest
from src.perception.preprocess import ModelPreprocessor, PREPROCESSING
from src.perception.proposals import icon_proposals
from src.perception.egg_structure import egg_candidate_evidence
from src.perception.selection import POLICY

CROP = (34, 13, 254, 233)  # 左、上、右、下；仅支持完整 1920×1080 BGR 帧。
ORIGINAL_SIZE = (1920, 1080)
METHODS = {
    'processor': 'egg-trial-processor-v2',
    'proposal': 'icon-proposals-components-32-38-v1',
    'preprocessing': PREPROCESSING,
    'nms': 'egg-center-iou-nms-v1',
    'visual_conflict': 'shell-witness-portrait-conflict-v2',
    'tracking': 'egg-multitrack-shell-witness-v2',
    'comparison': 'legacy-vs-model-raw-nms-v1',
}
SEEN_LIMIT = 256
HISTORY_LIMIT = 16
LEGACY_LIMIT = 128
NMS_CENTER_PX = 6.
NMS_IOU = .45
BEARING_GATE_DEG = 12.
ASSOCIATION_AMBIGUITY = .10  # 两个归一化代价相差不足门限的十分之一，不猜身份。


def OpenVINOModelCPU(manifest_path):
    """延迟构造现有适配器；固定 CPU，禁止自动回退或安装运行时。"""
    from src.inference.adapters.openvino import OpenVINOModel
    return OpenVINOModel(manifest_path, device='CPU', allow_cpu_fallback=False)


def _number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} 必须为有限数值')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f'{name} 必须为有限数值')
    return result


def _identity(value, name):
    if not ((type(value) is str and 0 < len(value) <= 256)
            or (type(value) is int and 0 <= value <= 2**53-1)):
        raise ValueError(f'{name} 必须为有界的来源标识')
    return value


def _epoch_number(value):
    if type(value) is not int or not 0 <= value <= 2**53-1:
        raise ValueError('epoch 必须为非负整数')
    return value


def _point(value, name):
    if len(value) != 2:
        raise ValueError(f'{name} 必须为二元坐标')
    return tuple(_number(v, name) for v in value)


def _remember(seen, identity):
    seen[identity] = None
    if len(seen) > SEEN_LIMIT:
        seen.popitem(last=False)


def _frame_valid(frame):
    return (isinstance(frame, np.ndarray) and frame.dtype == np.uint8
            and frame.shape == (1080, 1920, 3))


def _copy_frame(frame):
    # bytes 为唯一完整副本；frombuffer 的只读底层不能通过 setflags 恢复可写。
    return np.frombuffer(frame.tobytes(order='C'), dtype=np.uint8).reshape(frame.shape)


def _legacy_centers(eggs):
    centers = []
    for egg in eggs:
        if len(centers) >= LEGACY_LIMIT:
            raise ValueError('旧蛋候选数量超过比较上限')
        center = egg.get('center') if isinstance(egg, dict) else getattr(egg, 'center', egg)
        centers.append(_point(center, 'legacy_center'))
    return tuple(centers)


def _policy(overrides):
    policy = dict(POLICY)
    if overrides is not None:
        if not isinstance(overrides, dict) or set(overrides) - set(policy):
            raise ValueError('试用策略字段无效')
        policy.update(overrides)
    for name, lower, upper in (
            ('min_score', .8, 1.), ('min_margin', .1, 1.),
            ('max_source_age', .001, .75), ('confirmation_window', .001, 3.),
            ('association_radius_px', .001, 12.), ('max_job_seconds', .001, .15),
            ('cadence_seconds', 0., 60.)):
        policy[name] = _number(policy[name], name)
        if not lower <= policy[name] <= upper:
            raise ValueError(f'{name} 超出批准的策略范围')
    for name, lower, upper in (
            ('max_candidates', 1, 32), ('max_tracks', 1, 32), ('max_events', 1, 256),
            ('max_evidence_images', 0, 12), ('min_unique_frames', 2, HISTORY_LIMIT)):
        if type(policy[name]) is not int or not lower <= policy[name] <= upper:
            raise ValueError(f'{name} 超出批准的策略范围')
    if (policy['backend'] != 'openvino' or policy['device'] != 'CPU'
            or policy['calibrated'] is not False or policy['version'] != POLICY['version']):
        raise ValueError('后端、设备和策略版本必须保持已批准的声明')
    return policy


@dataclass(frozen=True)
class TrialJob:
    image: np.ndarray = field(repr=False, compare=False)
    frame_id: str | int
    captured_at: float
    observation_time: float
    pose: tuple[float, float] | None
    pose_error: float | None
    pose_verified: bool
    route_id: str | int
    map_id: str | int
    epoch: int
    run_id: str | int
    original_size: tuple[int, int]
    legacy_eggs: tuple[tuple[float, float], ...]
    units_per_meter: float
    radius_m: float
    submitted_at: float


@dataclass(frozen=True)
class EggObservation:
    center: tuple[float, float]
    edge_clamped: bool
    score: float
    model_evidence: dict


@dataclass(frozen=True)
class TrialResult:
    job: TrialJob
    candidates: tuple[dict, ...] = ()
    confirmed: tuple[EggObservation, ...] = ()
    comparison: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    status: str = 'complete'
    reason: str | None = None


@dataclass
class _Pending:
    job: TrialJob | None
    result: TrialResult | None = None

    def release(self):
        self.job = self.result = None


def _process_pending(processor, pending):
    # LatestWorker 会在局部变量里保留上次 args/result；只留下可清空的槽和小事件。
    try:
        pending.result = processor.process(pending.job)
    except BaseException as exc:  # worker 的终止型异常也只报告，不能传入导航线程。
        processor._disable('worker_processing_failed', exc)
        pending.result = TrialResult(pending.job, status='error', reason='worker_processing_failed',
                                     timings={'complete': False})
    return True


class _Diagnostics:
    def __init__(self, capacity):
        self._lock = threading.Lock()
        self._counts = Counter()
        self._events = deque(maxlen=capacity)

    def note(self, kind, **fields):
        with self._lock:
            self._counts[kind] = min(2**53-1, self._counts[kind] + 1)
            self._events.append(dict(event=kind, **fields))

    def snapshot(self, *, full=True):
        with self._lock:
            result = {'counts': dict(self._counts)}
            if full:
                result['events'] = deepcopy(list(self._events))
            return result


@dataclass(frozen=True)
class _Hit:
    frame_id: str | int
    captured_at: float
    center: tuple[float, float]
    pose: tuple[float, float] | None
    pose_error: float | None
    pose_verified: bool
    edge_clamped: bool
    score: float
    shell_witness: bool = False

    def evidence(self):
        return dict(frame_id=self.frame_id, captured_at=self.captured_at, center=self.center,
                    pose=self.pose, pose_error=self.pose_error, pose_verified=self.pose_verified,
                    edge_clamped=self.edge_clamped, score=self.score, shell_witness=self.shell_witness)


@dataclass(frozen=True)
class _Track:
    track_id: int
    hits: tuple[_Hit, ...]


class _Discard(Exception):
    pass


def _iou(first, second):
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    intersection = max(0, min(ax+aw, bx+bw)-max(ax, bx)) * max(0, min(ay+ah, by+bh)-max(ay, by))
    return intersection / (aw*ah + bw*bh - intersection)


def _nms(rows):
    """只合并同一模型正候选的近中心/重叠尺度；保留全部原始行。"""
    kept = []
    order = sorted((i for i, row in enumerate(rows) if row['model_positive']),
                   key=lambda i: (-rows[i]['score'], -rows[i]['margin'],
                                  rows[i]['bbox'][2]*rows[i]['bbox'][3], i))
    for index in order:
        row = rows[index]
        duplicate = None
        for old in kept:
            distance = math.dist(row['center'], rows[old]['center'])
            if distance <= 3. or (distance <= NMS_CENTER_PX and _iou(row['bbox'], rows[old]['bbox']) >= NMS_IOU):
                duplicate = old
                break
        if duplicate is None:
            row['nms_kept'] = True
            kept.append(index)
        else:
            row.update(reason='nms_duplicate', suppressed_by=duplicate)
    return kept


def _comparison(old, rows, gate, *, complete):
    new = [row['center'] for row in rows if row.get('nms_kept')]
    pairs = sorted((math.dist(a, b), i, j) for i, a in enumerate(old) for j, b in enumerate(new)
                   if math.dist(a, b) <= gate)
    used_old, used_new, both = set(), set(), []
    for distance, i, j in pairs:
        if i not in used_old and j not in used_new:
            used_old.add(i)
            used_new.add(j)
            both.append(dict(old=old[i], new=new[j], distance_px=distance))
    return dict(new_source='model_raw_nms', complete=complete, both=tuple(both),
                old_only=tuple(center for i, center in enumerate(old) if i not in used_old),
                new_only=tuple(center for i, center in enumerate(new) if i not in used_new))


def _bearing(center):
    return math.degrees(math.atan2(center[0]-CENTER[0], -(center[1]-CENTER[1]))) % 360


def fusion_eggs(result):
    """共享跟踪只收有蛋壳 witness 的蛋类；不借 softmax 将 other_icon 当特殊。"""
    if result.status != 'complete':
        return ()
    confirmed = list(result.confirmed)
    output = []
    for row in result.candidates:
        if (row.get('accepted') is not True or row.get('model_positive') is not True
                or row.get('nms_kept') is not True or row.get('label') != 'egg'
                or (row.get('structure') or {}).get('conflict') is not None):
            continue
        known = next((egg for egg in confirmed if math.dist(egg.center, row['center']) <= 3.), None)
        if (row.get('structure') or {}).get('shell') is not True and known is None:
            continue
        output.append(known or EggObservation(tuple(row['center']), bool(row.get('edge_clamped')),
            float(row['score']), dict(source=dict(frame_id=result.job.frame_id,
            captured_at=result.job.captured_at), structure=deepcopy(row['structure']))))
    for egg in confirmed:
        if not any(math.dist(egg.center, old.center) <= 6. for old in output):
            output.append(egg)
    return tuple(output)


class EggTrialProcessor:
    """单个工作线程拥有模型与轨迹；主线程只读有界快照。"""
    def __init__(self, manifest_path, *, policy=None, model_factory=OpenVINOModelCPU, clock=time):
        self._manifest_path = manifest_path
        self._factory, self.clock = model_factory, clock
        self._configuration_error = None
        try:
            self.policy = MappingProxyType(_policy(policy))
        except Exception as exc:
            self.policy = MappingProxyType(dict(POLICY))
            self._configuration_error = str(exc)[:512]
        self._diag = _Diagnostics(self.policy['max_events'])
        self._state_lock = threading.Lock()
        self._processing = threading.Lock()
        self._state, self._reason = 'not_initialized', None
        self._manifest_hash = self._model_identity = self._model_status = None
        self._model = self._preprocessor = None
        self._classes = ()
        self._epoch, self._context = -1, None
        self._tracks = {}
        self._next_track = 1
        self._seen = OrderedDict()
        self._last_source_at = -math.inf
        self._track_count = 0

    @property
    def ready(self):
        with self._state_lock:
            return self._state == 'ready'

    @property
    def status(self):
        return self.snapshot()

    def snapshot(self, *, full=True):
        # 不读取模型.status：适配器推理时持锁，主导航线程不得在此等待推理。
        with self._state_lock:
            state = dict(state=self._state, ready=self._state == 'ready',
                         disabled=self._state == 'disabled' or self._reason is not None,
                         reason=self._reason, manifest_hash=self._manifest_hash,
                         manifest_sha256=self._manifest_hash, model_identity=deepcopy(self._model_identity),
                         model_status=deepcopy(self._model_status), tracks=self._track_count)
        state.update(policy=dict(self.policy), methods=dict(METHODS), diagnostics=self._diag.snapshot(full=full))
        return state

    def _disable(self, reason, error=None):
        message = None if error is None else f'{type(error).__name__}: {error}'[:512]
        with self._state_lock:
            if self._reason is None:
                self._reason = reason
            if self._state != 'closed':
                self._state = 'disabled'
        self._diag.note('disabled', reason=reason, error=message)

    def initialize(self) -> bool:
        if not self._processing.acquire(blocking=False):
            return False
        try:
            with self._state_lock:
                if self._state != 'not_initialized':
                    return self._state == 'ready'
            if self._configuration_error:
                raise ValueError(self._configuration_error)
            manifest = load_manifest(self._manifest_path)
            classes = tuple(manifest.document['classes'])
            if (manifest.document['adapter'] != 'icon_classifier' or 'egg' not in classes
                    or len(classes) < 2):
                raise ValueError('蛋模型须为包含 egg 与竞争类别的 icon_classifier')
            with self._state_lock:
                self._manifest_hash = manifest.digest
                self._model_identity = dict(model_id=manifest.document['model_id'],
                                           version=manifest.document['version'], manifest_sha256=manifest.digest)
            self._preprocessor = ModelPreprocessor(manifest)
            self._classes = classes
            self._model = self._factory(self._manifest_path)
            initialized = self._model.initialize()
            model_status = deepcopy(self._model.status)
            with self._state_lock:
                self._model_status = model_status
            if not initialized:
                raise RuntimeError(str(model_status)[:512])
            identity = model_status.get('model_identity') or {}
            if identity.get('manifest_sha256', manifest.digest) != manifest.digest:
                raise ValueError('初始化期间模型清单身份改变')
            with self._state_lock:
                self._state = 'ready'
            self._diag.note('initialized', manifest_sha256=manifest.digest)
            return True
        except Exception as exc:
            self._disable('initialization_failed', exc)
            return False
        finally:
            self._processing.release()

    def _guard(self, job, started):
        now = self.clock.perf_counter()
        if not 0 <= now-job.captured_at <= self.policy['max_source_age']:
            raise _Discard('stale_source')
        if now-started > self.policy['max_job_seconds']:
            raise _Discard('budget_exceeded')
        return now

    def _job_context(self, job):
        if (not isinstance(job, TrialJob) or not _frame_valid(job.image) or job.image.flags.writeable
                or job.original_size != ORIGINAL_SIZE):
            raise ValueError('任务必须持有只读完整 1920×1080 来源帧')
        _identity(job.frame_id, 'frame_id')
        _epoch_number(job.epoch)
        _number(job.captured_at, 'captured_at')
        _number(job.observation_time, 'observation_time')
        for name in ('run_id', 'route_id', 'map_id'):
            _identity(getattr(job, name), name)
        if job.pose is not None:
            if not isinstance(job.pose, tuple):
                raise ValueError('任务位姿必须已冻结')
            _point(job.pose, 'pose')
        if job.pose_error is not None and _number(job.pose_error, 'pose_error') < 0:
            raise ValueError('位姿误差必须非负')
        if type(job.pose_verified) is not bool or (job.pose is None and job.pose_verified):
            raise ValueError('位姿验证证据无效')
        if (_number(job.units_per_meter, 'units_per_meter') <= 0
                or _number(job.radius_m, 'radius_m') <= 0):
            raise ValueError('地图比例必须为正')
        context = (job.run_id, job.route_id, job.map_id, job.units_per_meter, job.radius_m)
        if job.epoch < self._epoch:
            raise _Discard('old_epoch')
        if job.epoch == self._epoch and context != self._context:
            raise _Discard('context_mismatch')
        if job.frame_id in self._seen or job.captured_at <= self._last_source_at:
            raise _Discard('duplicate_source')
        if job.epoch > self._epoch:
            # reset 只通过新任务传递；主线程从不清理工作线程正在使用的轨迹。
            self._tracks.clear()
            self._epoch, self._context = job.epoch, context
            with self._state_lock:
                self._track_count = 0
            self._diag.note('epoch_changed', route_id=job.route_id, epoch=job.epoch)
        _remember(self._seen, job.frame_id)
        self._last_source_at = job.captured_at

    def _proposals(self, job):
        left, top, right, bottom = CROP
        roi = job.image[top:bottom, left:right]
        yy, xx = np.ogrid[top:bottom, left:right]
        squared = (xx-CENTER[0])**2 + (yy-CENTER[1])**2
        valid = ((squared >= 9.**2) & (squared <= MINIMAP_RADIUS_PX**2)).astype(np.uint8)*255
        proposals = icon_proposals(roi, max_candidates=self.policy['max_candidates'], valid_mask=valid)
        if len(proposals) > self.policy['max_candidates']:
            raise ValueError('候选生成器超过预算')
        rows = []
        for proposal in proposals:
            cx, cy = _point(proposal['center'], 'candidate_center')
            x, y, width, height = proposal['bbox']
            if (any(type(value) is not int for value in (x, y, width, height)) or width <= 0 or height <= 0
                    or x < 0 or y < 0 or x+width > roi.shape[1] or y+height > roi.shape[0]):
                raise ValueError('候选框越出小地图 ROI')
            center = (cx+left, cy+top)
            in_ring = 9. <= math.dist(center, CENTER) <= MINIMAP_RADIUS_PX
            rows.append(dict(center=center, bbox=(x+left, y+top, width, height),
                             roi_bbox=(x, y, width, height), source=str(proposal['source'])[:64],
                             status='not_evaluated' if in_ring else 'rejected',
                             reason=None if in_ring else 'outside_valid_ring',
                             model_positive=False, nms_kept=False, accepted=False,
                             edge_clamped=minimap_icon_edge_clamped((center[0]-CENTER[0], center[1]-CENTER[1]))))
        return roi, rows

    def _classify(self, row, roi, context, timings, job, started):
        x, y, width, height = row['roi_bbox']
        start = self.clock.perf_counter()
        tensor, transform, _ = self._preprocessor(roi[y:y+height, x:x+width])
        prepared = self.clock.perf_counter()
        timings['preprocess_ms'] += max(0., prepared-start)*1000
        self._guard(job, started)
        try:
            result = self._model.infer(tensor, context)
        finally:
            timings['infer_ms'] += max(0., self.clock.perf_counter()-prepared)*1000
        if result.status != 'ok':
            raise RuntimeError(f'{result.status}: {result.error}')
        if result.context != context:
            raise ValueError('模型返回了其他来源帧的结果')
        payload = result.payload or {}
        if tuple(payload.get('classes', ())) != self._classes:
            raise ValueError('模型输出类别顺序与清单不同')
        scores = tuple(_number(value, 'score') for value in payload.get('scores', ()))
        if (len(scores) != len(self._classes) or any(not 0 <= value <= 1 for value in scores)
                or abs(sum(scores)-1.) > .001):
            raise ValueError('模型输出不是声明的 softmax 分数')
        index = max(range(len(scores)), key=scores.__getitem__)
        classification = payload.get('classification') or {}
        if classification.get('label') != self._classes[index] or classification.get('class_id') != index:
            raise ValueError('模型类别与分数矛盾')
        egg_index = self._classes.index('egg')
        score = scores[egg_index]
        margin = score-max(value for i, value in enumerate(scores) if i != egg_index)
        positive = (index == egg_index and score >= self.policy['min_score']
                    and margin >= self.policy['min_margin'])
        row.update(status='classified', model_positive=positive, score=score, margin=margin,
                   label=self._classes[index], scores=dict(zip(self._classes, scores)),
                   transform=transform, backend=result.backend.to_dict(),
                   reason=None if positive else 'model_rejected')

    def _association(self, track, row, job):
        last = track.hits[-1]
        if last.edge_clamped or row['edge_clamped']:
            error = abs((_bearing(row['center'])-_bearing(last.center)+180) % 360-180)
            return (error/BEARING_GATE_DEG, dict(method='bearing', error_deg=error)) if error <= BEARING_GATE_DEG else None
        expected = last.center
        compensated = job.pose is not None and last.pose is not None
        if compensated:
            scale = MINIMAP_RADIUS_PX/(job.radius_m*job.units_per_meter)
            expected = (last.center[0]-(job.pose[0]-last.pose[0])*scale,
                        last.center[1]+(job.pose[1]-last.pose[1])*scale)
        error = math.dist(expected, row['center'])
        gate = self.policy['association_radius_px']
        return ((error/gate, dict(method='pose_compensated' if compensated else 'pixel_only',
                                 expected_center=expected, error_px=error)) if error <= gate else None)

    def _track(self, rows, job):
        window = self.policy['confirmation_window']
        tracks = {}
        for track_id, track in self._tracks.items():
            hits = tuple(hit for hit in track.hits if 0 <= job.captured_at-hit.captured_at <= window)
            if hits:
                tracks[track_id] = replace(track, hits=hits)
        eligible = [i for i, row in enumerate(rows) if row['accepted']]
        choices, reverse, details = {}, {}, {}
        for index in eligible:
            choices[index] = []
            for track_id, track in tracks.items():
                match = self._association(track, rows[index], job)
                if match is not None:
                    cost, evidence = match
                    choices[index].append((cost, track_id))
                    reverse.setdefault(track_id, []).append((cost, index))
                    details[index, track_id] = evidence
        for values in (*choices.values(), *reverse.values()):
            values.sort()
        conflicts = {index for index, values in choices.items()
                     if len(values) > 1 and values[1][0]-values[0][0] <= ASSOCIATION_AMBIGUITY}
        for values in reverse.values():
            if len(values) > 1 and values[1][0]-values[0][0] <= ASSOCIATION_AMBIGUITY:
                conflicts.update(index for cost, index in values if cost-values[0][0] <= ASSOCIATION_AMBIGUITY)
        assigned = {}
        for index, values in choices.items():
            if index in conflicts or not values:
                continue
            track_id = values[0][1]
            if reverse[track_id][0][1] == index:
                assigned[index] = track_id
            else:
                conflicts.add(index)
        used = set(assigned.values())
        next_track, confirmed = self._next_track, []
        for index in eligible:
            row = rows[index]
            if index in conflicts:
                row.update(reason='association_conflict', temporal_status='conflict')
                continue
            track_id = assigned.get(index)
            association = details.get((index, track_id), dict(method='new_track'))
            if track_id is None:
                if len(tracks) >= self.policy['max_tracks']:
                    evictable = [track for track in tracks.values() if track.track_id not in used]
                    if not evictable:
                        row.update(reason='track_capacity', temporal_status='conflict')
                        continue
                    oldest = min(evictable, key=lambda track: (track.hits[-1].captured_at, track.track_id))
                    del tracks[oldest.track_id]
                track_id, next_track = next_track, next_track+1
                tracks[track_id] = _Track(track_id, ())
            used.add(track_id)
            hit = _Hit(job.frame_id, job.captured_at, row['center'], job.pose,
                       job.pose_error, job.pose_verified, row['edge_clamped'], row['score'],
                       row.get('structure', {}).get('shell') is True)
            hits = (tracks[track_id].hits + (hit,))[-HISTORY_LIMIT:]
            tracks[track_id] = _Track(track_id, hits)
            votes = len({hit.frame_id for hit in hits})
            shell_ids = [hit.frame_id for hit in hits if hit.shell_witness]
            ready = votes >= self.policy['min_unique_frames'] and bool(shell_ids)
            row.update(track_id=track_id, unique_frames=votes, association=association,
                       shell_witness_frames=len(shell_ids),
                       temporal_status='confirmed' if ready else 'pending')
            if not shell_ids:
                row['reason'] = 'shell_witness_missing'
            elif row.get('structure', {}).get('color_conflict'):
                row['reason'] = 'color_conflict_with_recent_shell'
            if ready:
                evidence = dict(
                    method_version=METHODS['processor'], methods=dict(METHODS),
                    manifest_sha256=self._manifest_hash, model_identity=deepcopy(self._model_identity),
                    policy=dict(self.policy), score_type='softmax_uncalibrated',
                    score=row['score'], margin=row['margin'], scores=dict(row['scores']),
                    backend=deepcopy(row['backend']), transform=deepcopy(row['transform']),
                    geometry=dict(original_size=job.original_size, crop=CROP, minimap_center=CENTER,
                                  valid_radius=(9., MINIMAP_RADIUS_PX)),
                    source=dict(frame_id=job.frame_id, captured_at=job.captured_at,
                                observation_time=job.observation_time, clock_domain='perf_counter',
                                run_id=job.run_id, route_id=job.route_id, map_id=job.map_id, epoch=job.epoch,
                                pose=job.pose, pose_error=job.pose_error, pose_verified=job.pose_verified),
                    nms=dict(center_px=NMS_CENTER_PX, iou=NMS_IOU),
                    visual_class=row.get('visual_class'), structure=deepcopy(row.get('structure')),
                    temporal=dict(track_id=track_id, unique_frames=votes, window_seconds=window,
                                  shell_witness_frame_ids=tuple(shell_ids),
                                  association=association, history=tuple(hit.evidence() for hit in hits)))
                confirmed.append(EggObservation(row['center'], row['edge_clamped'], row['score'], evidence))
        return tracks, next_track, tuple(confirmed)

    def process(self, job) -> TrialResult:
        started = self.clock.perf_counter()
        rows, confirmed = [], ()
        timings = dict(proposal_ms=0., preprocess_ms=0., infer_ms=0., postprocess_ms=0.)
        status, reason = 'complete', None
        acquired = self._processing.acquire(blocking=False)
        try:
            if not acquired:
                raise RuntimeError('处理器只能由一个工作线程调用')
            if not self.ready:
                raise _Discard('processor_unavailable')
            self._guard(job, started)
            self._job_context(job)
            start = self.clock.perf_counter()
            roi, rows = self._proposals(job)
            timings['proposal_ms'] = max(0., self.clock.perf_counter()-start)*1000
            self._guard(job, started)
            context = FrameContext(str(job.frame_id), job.captured_at, clock_domain='perf_counter',
                                   run_id=str(job.run_id), route_id=str(job.route_id), original_size=job.original_size)
            for row in rows:
                self._guard(job, started)
                if row['status'] == 'rejected':
                    continue
                try:
                    self._classify(row, roi, context, timings, job, started)
                except _Discard:
                    row.update(status='discarded', reason='incomplete_job')
                    raise
                except Exception as exc:
                    row.update(status='error', reason='candidate_inference_failed',
                               error=f'{type(exc).__name__}: {exc}'[:512])
                    raise
                self._guard(job, started)
            start = self.clock.perf_counter()
            kept = _nms(rows)
            for index in kept:
                self._guard(job, started)
                row = rows[index]
                try:
                    kind = classify_minimap_candidate(job.image, row['center'], world_visible=True)
                    if kind not in ('egg', 'unknown', 'boss', 'puzzle', 'special'):
                        raise ValueError('视觉分类器返回未知类型')
                except Exception as exc:
                    row.update(status='error', reason='candidate_visual_failed',
                               error=f'{type(exc).__name__}: {exc}'[:512])
                    raise
                row['visual_class'] = kind
                structure = egg_candidate_evidence(job.image, row['center'], kind)
                row['structure'] = structure
                # 颜色圈只能形成疑点；完整Boss头像/兔头仍拒绝，未知帧不独自证明蛋。
                row['accepted'] = structure['conflict'] is None
                if not row['accepted']:
                    row['reason'] = f"visual_{structure['conflict']}_conflict"
            self._guard(job, started)
            tracks, next_track, confirmed = self._track(rows, job)
            comparison = _comparison(job.legacy_eggs, rows, self.policy['association_radius_px'], complete=True)
            result = TrialResult(job, tuple(rows), confirmed, comparison, timings)
            completed = self._guard(job, started)
            timings['postprocess_ms'] = max(0., completed-start)*1000
            timings.update(complete=True, total_ms=max(0., completed-started)*1000,
                           queue_wait_ms=max(0., started-job.submitted_at)*1000,
                           source_age_start_ms=(started-job.captured_at)*1000,
                           source_age_end_ms=(completed-job.captured_at)*1000)
            # 候选全批、NMS、关联、结果装配都完成且源帧仍新鲜时，才提交本帧正票。
            self._tracks, self._next_track = tracks, next_track
            with self._state_lock:
                self._track_count = len(tracks)
            self._diag.note('processed', frame_id=job.frame_id, captured_at=job.captured_at,
                            candidates=len(rows), raw_positive=len(kept), confirmed=len(confirmed))
            return result
        except _Discard as exc:
            status, reason = 'discarded', str(exc)
            self._diag.note('discarded', reason=reason, frame_id=getattr(job, 'frame_id', None))
        except Exception as exc:
            status, reason = 'error', 'processing_failed'
            self._disable(reason, exc)
        finally:
            if acquired:
                self._processing.release()
        for row in rows:
            if 'temporal_status' in row:
                row['temporal_status'] = 'discarded_job'
        comparison = _comparison(getattr(job, 'legacy_eggs', ()), rows,
                                 self.policy['association_radius_px'], complete=False)
        completed = self.clock.perf_counter()
        timings.update(complete=False, total_ms=max(0., completed-started)*1000,
                       queue_wait_ms=max(0., started-getattr(job, 'submitted_at', started))*1000,
                       source_age_start_ms=(started-getattr(job, 'captured_at', started))*1000,
                       source_age_end_ms=(completed-getattr(job, 'captured_at', completed))*1000)
        return TrialResult(job, tuple(rows), (), comparison, timings, status, reason)

    def close(self):
        if not self._processing.acquire(blocking=False):
            self._diag.note('processor_close_busy')
            return False
        try:
            with self._state_lock:
                if self._state == 'closed':
                    return True
            if self._model is not None:
                self._model.close()
            self._model = self._preprocessor = None
            self._tracks.clear()
            self._seen.clear()
            with self._state_lock:
                self._state, self._track_count = 'closed', 0
            self._diag.note('processor_closed')
            return True
        except Exception as exc:
            self._disable('processor_close_failed', exc)
            return False
        finally:
            self._processing.release()


class EggTrialProvider:
    """主线程持有的一槽准入器；满槽/过期时先拒绝，绝不先拷贝完整帧。"""
    def __init__(self, processor, *, run_id, worker_factory=LatestWorker, clock=time):
        self.processor, self.run_id = processor, run_id
        self.clock, self._worker_factory = clock, worker_factory
        self._worker = None
        self._lock = threading.RLock()
        self._inflight = None
        self._route_id = self._epoch = self._map_id = None
        self._after, self._last_source_at, self._last_submit = -math.inf, -math.inf, -math.inf
        self._seen = OrderedDict()
        self._closed = self._stopped = self._processor_closed = False
        self._disabled, self._reason = False, None

    @property
    def status(self):
        return self.snapshot()

    def snapshot(self, *, full=True):
        with self._lock:
            result = self.processor.snapshot(full=full)
            result.update(ready=result['ready'] and not self._closed and not self._disabled,
                          disabled=result['disabled'] or self._disabled,
                          reason=self._reason or result['reason'], closed=self._closed,
                          worker_stopped=self._stopped, processor_closed=self._processor_closed,
                          inflight=self._inflight is not None, route_id=self._route_id, epoch=self._epoch,
                          run_id=self.run_id, seen_frames=len(self._seen))
            return result

    def _note(self, event, **fields):
        self.processor._diag.note(event, **fields)

    def _disable(self, reason, exc):
        self._disabled = True
        self._reason = self._reason or reason
        self._note('provider_disabled', reason=reason, error=f'{type(exc).__name__}: {exc}'[:512])

    def reset(self, route_id, epoch, after=None):
        """航线或位姿上下文改变须递增 epoch；旧槽保留到 take 消费，不能并行开新槽。"""
        with self._lock:
            try:
                if self._closed or self._disabled:
                    return False
                route_id, epoch = _identity(route_id, 'route_id'), _epoch_number(epoch)
                cutoff = _number(self.clock.perf_counter() if after is None else after, 'after')
                if self._epoch is not None and epoch <= self._epoch:
                    # 相同上下文允许幂等调用，但不冒充一次真正的重置。
                    if epoch == self._epoch and route_id == self._route_id:
                        return True
                    self._note('reset_rejected', route_id=route_id, epoch=epoch)
                    return False
                self._route_id, self._epoch, self._map_id = route_id, epoch, None
                self._after = max(self._after, cutoff)
                self._last_submit = -math.inf
                self._note('reset', route_id=route_id, epoch=epoch, after=self._after)
                return True
            except Exception as exc:
                self._disable('reset_failed', exc)
                return False

    def submit(self, frame, *, frame_id, captured_at, route_id, map_id, epoch, pose,
               pose_error, pose_verified, observation_time, legacy_eggs=(),
               units_per_meter, radius_m, now=None) -> bool:
        with self._lock:
            try:
                if self._closed or self._disabled or not self.processor.ready:
                    self._note('admission_unavailable')
                    return False
                # 未消费的已完成结果也占用槽；LatestWorker 本身会覆盖排队项，不可直接使用。
                if self._inflight is not None or (self._worker is not None and not self._worker.idle):
                    self._note('admission_busy')
                    return False
                source_id = _identity(frame_id, 'frame_id')
                route_id, map_id = _identity(route_id, 'route_id'), _identity(map_id, 'map_id')
                run_id, epoch = _identity(self.run_id, 'run_id'), _epoch_number(epoch)
                sampled = _number(self.clock.perf_counter() if now is None else now, 'now')
                captured_at = _number(captured_at, 'captured_at')
                if not 0 <= sampled-captured_at <= self.processor.policy['max_source_age']:
                    self._note('admission_stale', frame_id=source_id)
                    return False
                if source_id in self._seen or captured_at <= self._last_source_at:
                    self._note('admission_duplicate', frame_id=source_id)
                    return False
                if self._epoch is not None and (epoch != self._epoch or route_id != self._route_id
                        or (self._map_id is not None and map_id != self._map_id)):
                    self._note('admission_context', frame_id=source_id)
                    return False
                if captured_at <= self._after:
                    self._note('admission_before_reset', frame_id=source_id)
                    return False
                if sampled-self._last_submit < self.processor.policy['cadence_seconds']:
                    self._note('admission_cadence')
                    return False
                if not _frame_valid(frame):
                    self._note('admission_resolution')
                    return False
                frozen_pose = None if pose is None else _point(pose, 'pose')
                error = None if pose_error is None else _number(pose_error, 'pose_error')
                if error is not None and error < 0:
                    raise ValueError('pose_error 必须非负')
                if type(pose_verified) is not bool or (frozen_pose is None and pose_verified):
                    raise ValueError('pose_verified 需要同帧位姿')
                observation_time = _number(observation_time, 'observation_time')
                units, radius = _number(units_per_meter, 'units_per_meter'), _number(radius_m, 'radius_m')
                if units <= 0 or radius <= 0:
                    raise ValueError('地图比例必须为正')
                legacy = _legacy_centers(legacy_eggs)
                if self._worker is None:
                    self._worker = self._worker_factory('egg-trial')
                if not self._worker.idle:
                    self._note('admission_busy')
                    return False
                image = _copy_frame(frame)
                ready_at = self.clock.perf_counter()
                if not 0 <= ready_at-captured_at <= self.processor.policy['max_source_age']:
                    self._note('admission_copy_stale', frame_id=source_id)
                    return False
                job = TrialJob(image, source_id, captured_at, observation_time, frozen_pose, error,
                               pose_verified, route_id, map_id, epoch, run_id, ORIGINAL_SIZE,
                               legacy, units, radius, sampled)
                pending = _Pending(job)
                self._inflight = pending
                if not self._worker.submit(_process_pending, self.processor, pending):
                    pending.release()
                    self._inflight = None
                    self._note('admission_worker_rejected')
                    return False
                self._route_id, self._epoch, self._map_id = route_id, epoch, map_id
                self._last_source_at, self._last_submit = captured_at, sampled
                _remember(self._seen, source_id)
                self._note('submitted', frame_id=source_id, captured_at=captured_at, epoch=epoch)
                return True
            except Exception as exc:
                self._disable('submission_failed', exc)
                return False

    def take(self, *, route_id, epoch, now=None) -> TrialResult | None:
        with self._lock:
            try:
                if (self._closed or self._worker is None or self._inflight is None
                        or route_id != self._route_id or epoch != self._epoch or not self._worker.idle):
                    return None
                try:
                    completed = self._worker.take()
                except BaseException as exc:  # LatestWorker.take 可重新抛出工作线程的终止型异常。
                    self._inflight.release()
                    self._inflight = None
                    self._disable('worker_failed', exc)
                    return None
                pending, self._inflight = self._inflight, None
                job, result = pending.job, pending.result
                pending.release()
                if completed is not True or not isinstance(result, TrialResult) or result.job is not job:
                    raise ValueError('工作线程未返回本槽的来源结果')
                sampled = _number(self.clock.perf_counter() if now is None else now, 'now')
                if (job.route_id != self._route_id or job.epoch != self._epoch
                        or (self._map_id is not None and job.map_id != self._map_id)
                        or job.captured_at <= self._after):
                    self._note('result_old_context', frame_id=job.frame_id)
                    return None
                if not 0 <= sampled-job.captured_at <= self.processor.policy['max_source_age']:
                    self._note('result_stale', frame_id=job.frame_id)
                    return None
                self._note('result_consumed', frame_id=job.frame_id, status=result.status)
                return result
            except Exception as exc:
                if self._inflight is not None:
                    self._inflight.release()
                    self._inflight = None
                self._disable('worker_failed', exc)
                return None

    def close(self, timeout=.5) -> bool:
        with self._lock:
            self._closed = True
            try:
                timeout = max(0., min(.5, _number(timeout, 'timeout')))
                if not self._stopped:
                    self._stopped = self._worker is None or bool(self._worker.stop(timeout=timeout))
                if not self._stopped:
                    self._note('worker_close_busy')
                    return False
                if self._inflight is not None:
                    self._inflight.release()
                    self._inflight = None
                if not self._processor_closed:
                    self._processor_closed = self.processor.close() is not False
                return self._processor_closed
            except Exception as exc:
                self._disable('close_failed', exc)
                return False


__all__ = ['EggTrialProcessor', 'EggTrialProvider', 'EggObservation', 'TrialJob', 'TrialResult', 'OpenVINOModelCPU']
