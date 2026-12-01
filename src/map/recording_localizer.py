"""录制专用尺度几何。只用同帧对应点与图像尺度档案，不读路线/输入或改普通定位。"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
import time

import numpy as np

from src.autopilot.localizer import SiftCorridorLocalizer
from src.autopilot.scale_geometry import _fit, _support

VERSION = 'recording-steady-similarity-v27'
PROBE_SCALE = (.94, 1.12)
MAX_ROTATION = 1.5
PROFILE_AGE = 2.
PROFILE_GAP = .04
PROFILE_SPAN = .12
FOLLOW_PROFILE_RECHECK_SECONDS = .35
GEOMETRY_SECONDS = .025
RESIDUAL_PX = 2.5


def _independent(query, target, center):
    q, t = np.asarray(query, dtype=float), np.asarray(target, dtype=float)
    c = np.asarray(center, dtype=float)
    if (q.ndim != 2 or q.shape[1:] != (2,) or q.shape != t.shape or not 12 <= len(q) <= 96
            or c.shape != (2,) or not np.isfinite(q).all() or not np.isfinite(t).all() or not np.isfinite(c).all()):
        return None
    qd = np.linalg.norm(q[:, None]-q[None, :], axis=2)
    td = np.linalg.norm(t[:, None]-t[None, :], axis=2)
    keep = []
    for i in range(len(q)):
        if not keep or (np.all(qd[i, keep] > 2.) and np.all(td[i, keep] > 2.)):
            keep.append(i)
    q, t = q[keep], t[keep]
    return (q, t, c) if len(q) >= 12 and _support(q)[0] else None


def _describe(matrix):
    return math.hypot(matrix[0, 0], matrix[1, 0]), math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))


def _holdout(q, t, matrix, center, *, fixed):
    """训练不看验证点；仅返回验证中不满足原残差门的原点索引，供一次有界剔除。"""
    n = len(q)
    angular = np.argsort(np.arctan2(*(q-q.mean(axis=0))[:, ::-1].T), kind='stable')
    horizontal = np.argsort(q[:, 0], kind='stable')
    splits = ((angular[::2], angular[1::2]), (horizontal[:n//2], horizontal[n//2:]))
    scale, rotation = _describe(matrix)
    centers, validations, bad = [], [], set()
    for left, right in splits:
        for train, test in ((left, right), (right, left)):
            if min(len(train), len(test)) < 6:
                return 'few_validation_points', validations, bad
            if any(np.linalg.svd(g-g.mean(axis=0), compute_uv=False)[-1]/math.sqrt(len(g)) < 3.
                   for g in (q[train], q[test])):
                return 'validation_support', validations, bad
            a, b = ((matrix, np.median(t[train]-q[train]@matrix.T, axis=0)) if fixed
                    else _fit(q[train], t[train]))
            errors = np.linalg.norm(q[test]@a.T+b-t[test], axis=1)
            held_scale, held_rotation = _describe(a)
            if abs(held_scale-scale) > .01 or abs(held_rotation-rotation) > .4:
                return 'held_out_model_disagreement', validations, bad
            bad.update(int(i) for i in test[errors > RESIDUAL_PX])
            centers.append(a@center+b)
            validations.append(dict(rms_px=float(np.sqrt(np.mean(errors**2))), max_px=float(errors.max())))
    if bad or any(row['rms_px'] > 1.5 for row in validations):
        return 'held_out_disagreement', validations, bad
    if max(np.linalg.norm(a-b) for a in centers for b in centers) > 1.5:
        return 'held_out_center_disagreement', validations, bad
    return '', validations, bad


def _validated_support(q, t, center, model, inside, *, fixed):
    """只允许一次、最多2点且不超过10%的留出异常剔除；原竞争票总数不减少。"""
    matrix, offset = model
    indices = np.flatnonzero(inside)
    reason, validation, bad = _holdout(q[indices], t[indices], matrix, center, fixed=fixed)
    trimmed = []
    if reason == 'held_out_disagreement' and bad and len(bad) <= min(2, len(indices)//10):
        trimmed = [int(indices[i]) for i in sorted(bad)]
        inside = inside.copy()
        inside[trimmed] = False
        if fixed:
            offset = np.median(t[inside]-q[inside]@matrix.T, axis=0)
        else:
            matrix, offset = _fit(q[inside], t[inside])
        reason, validation, _ = _holdout(q[inside], t[inside], matrix, center, fixed=fixed)
    return matrix, offset, inside, reason, validation, trimmed


def geometry_probe(query, target, center, *, max_seconds=GEOMETRY_SECONDS):
    """宽范围只建立图像尺度档案；当前帧不会用自己的尺度授权位置。"""
    started = time.perf_counter()
    result = dict(accepted=False, reason='invalid_correspondences', version=VERSION)

    def finish(reason, **values):
        result.update(reason=reason, **values, elapsed_ms=(time.perf_counter()-started)*1000)
        if result['elapsed_ms'] > max_seconds*1000:
            result.update(accepted=False, reason='geometry_budget')
        return result

    points = _independent(query, target, center)
    if points is None:
        return finish('independent_support')
    q, t, c = points
    distance = np.linalg.norm(q[:, None]-q[None, :], axis=2)
    pairs = np.argwhere(np.triu(distance >= 24., 1))
    if not len(pairs):
        return finish('independent_support')
    models, seen = [], set()
    for k in np.linspace(0, len(pairs)-1, min(32, len(pairs)), dtype=int):
        if time.perf_counter()-started > max_seconds:
            return finish('geometry_budget')
        a, b = pairs[k]
        model = _fit(q[[a, b]], t[[a, b]])
        if model is None:
            continue
        matrix, offset = model
        scale, rotation = _describe(matrix)
        if not .85 <= scale <= 1.2 or abs(rotation) > 5.:
            continue
        for _ in range(2):
            residual = np.linalg.norm(q@matrix.T+offset-t, axis=1)
            inside = residual <= RESIDUAL_PX
            if inside.sum() < 6:
                break
            matrix, offset = _fit(q[inside], t[inside])
        residual = np.linalg.norm(q@matrix.T+offset-t, axis=1)
        inside = residual <= RESIDUAL_PX
        key = inside.tobytes()
        if inside.sum() < 6 or key in seen:
            continue
        seen.add(key)
        models.append((int(inside.sum()), float(np.sqrt(np.mean(residual[inside]**2))), matrix, offset, inside))
    if not models:
        return finish('no_model')
    models.sort(key=lambda item: (-item[0], item[1]))
    _, _, matrix, offset, inside = models[0]
    matrix, offset, inside, reason, validation, trimmed = _validated_support(q, t, c, (matrix, offset), inside, fixed=False)
    n = int(inside.sum())
    scale, rotation = _describe(matrix)
    if not PROBE_SCALE[0] <= scale <= PROBE_SCALE[1] or abs(rotation) > MAX_ROTATION:
        return finish('geometry_outside_supported_range')
    second = len(q)-n
    for count, _, other, shift, _ in models:
        disagreement = np.linalg.norm(q[inside]@(matrix-other).T+offset-shift, axis=1)
        if np.linalg.norm(matrix@c+offset-(other@c+shift)) > 4. or disagreement.max() > 4.:
            second = max(second, count)
    residual = np.linalg.norm(q[inside]@matrix.T+offset-t[inside], axis=1)
    rms = float(np.sqrt(np.mean(residual**2)))
    if (n < max(12, math.ceil(.6*len(q)), 2*second+2) or rms > 1.5
            or residual.max() > RESIDUAL_PX or not _support(q[inside])[0]):
        return finish('competing_or_weak_geometry', inliers=n, second=second)
    details = dict(inliers=n, second=second, unique_matches=len(q), trimmed_indices=trimmed,
                   held_out_rms_px=[row['rms_px'] for row in validation], held_out=validation)
    if reason:
        return finish(reason, **details)
    return finish('spatially_validated_probe', accepted=True, scale=scale, rotation_deg=rotation,
                  matrix=matrix.tolist(), offset=offset.tolist(), center=(matrix@c+offset).tolist(),
                  residual_rms_px=rms, query_points=q[inside], target_points=t[inside], **details)


def fixed_geometry(query, target, center, matrix, *, max_seconds=GEOMETRY_SECONDS):
    """已校准sR只解本帧平移；独立票、竞争、空间验证及尺度反证均须重新通过。"""
    started = time.perf_counter()
    result = dict(accepted=False, version=VERSION, reason='invalid_fixed_geometry')

    def finish(reason, **values):
        result.update(reason=reason, **values, elapsed_ms=(time.perf_counter()-started)*1000)
        if result['elapsed_ms'] > max_seconds*1000:
            result.update(accepted=False, reason='geometry_budget')
        return result

    points = _independent(query, target, center)
    matrix = np.asarray(matrix, dtype=float)
    if points is None or matrix.shape != (2, 2) or not np.isfinite(matrix).all():
        return finish('independent_support')
    scale, rotation = _describe(matrix)
    if (not np.allclose(matrix, ((matrix[0, 0], -matrix[1, 0]), (matrix[1, 0], matrix[0, 0])))
            or not PROBE_SCALE[0] <= scale <= PROBE_SCALE[1] or abs(rotation) > MAX_ROTATION):
        return finish('invalid_fixed_transform')
    q, t, c = points
    offsets = t-q@matrix.T
    support = np.linalg.norm(offsets[:, None]-offsets[None, :], axis=2) <= RESIDUAL_PX
    seeds = support[np.count_nonzero(support, axis=1) >= 6]
    # 同一批投票通常产生重复内点集；批量去重，按原首见顺序保留所有竞争模型。
    first = np.unique(np.packbits(seeds,axis=1),axis=0,return_index=True)[1]
    models = []
    for index in np.sort(first):
        if time.perf_counter()-started > max_seconds:
            return finish('geometry_budget')
        inside = seeds[index]
        for _ in range(2):
            offset = np.median(offsets[inside], axis=0)
            residual = np.linalg.norm(offsets-offset, axis=1)
            updated = residual <= RESIDUAL_PX
            if updated.sum() < 6 or np.array_equal(updated, inside):
                break
            inside = updated
        offset = np.median(offsets[inside], axis=0)
        residual = np.linalg.norm(offsets-offset, axis=1)
        models.append((int(inside.sum()), float(np.sqrt(np.mean(residual[inside]**2))), offset, inside))
    if not models:
        return finish('no_fixed_model')
    models.sort(key=lambda row: (-row[0], row[1]))
    _, _, offset, inside = models[0]
    _, offset, inside, reason, validation, trimmed = _validated_support(q, t, c, (matrix, offset), inside, fixed=True)
    n = int(inside.sum())
    second = max([len(q)-n]+[count for count, _, shift, _ in models if np.linalg.norm(offset-shift) > 4.])
    residual = np.linalg.norm(offsets[inside]-offset, axis=1)
    rms = float(np.sqrt(np.mean(residual**2)))
    if (n < max(12, math.ceil(.6*len(q)), 2*second+2) or rms > 1.5
            or residual.max() > RESIDUAL_PX or not _support(q[inside])[0]):
        return finish('competing_or_weak_geometry', inliers=n, second=second)
    details = dict(inliers=n, second=second, unique_matches=len(q), trimmed_indices=trimmed,
                   residual_rms_px=rms, held_out=validation)
    if reason:
        return finish(reason, **details)
    current, shift = _fit(q[inside], t[inside])
    current_scale, current_rotation = _describe(current)
    position = matrix@c+offset
    details.update(scale=scale, rotation_deg=rotation, current_scale=current_scale,
                   current_rotation_deg=current_rotation, scale_delta=current_scale-scale,
                   rotation_delta=current_rotation-rotation,
                   center_delta_px=float(np.linalg.norm(current@c+shift-position)))
    if (abs(details['scale_delta']) > .004 or abs(details['rotation_delta']) > .4
            or details['center_delta_px'] > 1.5):
        return finish('profile_current_geometry_disagreement', **details)
    return finish('validated_fixed_geometry', accepted=True, center=position.tolist(), **details)


class RecordingSiftLocalizer(SiftCorridorLocalizer):
    """原点建档后冻结尺度；每个位置仍由本帧纹理验证，不因旧档案续位置租期。"""
    fixed_geometry_seconds = GEOMETRY_SECONDS
    follow_profile_retry = False

    def __post_init__(self):
        super().__post_init__()
        self._geometry_samples = deque(maxlen=6)
        self._geometry_stamp = -math.inf
        self._active_profile = self._profile_retry = None
        self.geometry = dict(version=VERSION, accepted=False, reason='warming')

    def reset_geometry(self):
        self._geometry_samples.clear()
        self._active_profile = self._profile_retry = None

    def _profile(self, stamp):
        active = self._active_profile
        if active is not None and 0 < stamp-active['validated_at'] <= PROFILE_AGE:
            return active
        samples = [row for row in self._geometry_samples if 0 < stamp-row[0] <= PROFILE_AGE]
        if len(samples) < 3 or samples[-1][0]-samples[0][0] < PROFILE_SPAN:
            return None
        scales = np.array([r[1] for r in samples])
        rotations = np.array([r[2] for r in samples])
        if np.ptp(scales) > .012 or np.ptp(rotations) > .4:
            return None
        scale, rotation = float(np.median(scales)), float(np.median(rotations))
        angle = math.radians(rotation)
        matrix = scale*np.array(((math.cos(angle), -math.sin(angle)), (math.sin(angle), math.cos(angle))))
        return dict(matrix=matrix, first_stamp=samples[0][0], last_stamp=samples[-1][0],
                    samples=len(samples), validated_at=samples[-1][0], validations=0)

    def _locate_roi(self, roi, captured_at, started, *, prior=None, search_radius=None, query_mask=None):
        correspondences = []
        legacy = self._locate_legacy_roi(roi, captured_at, started, prior=prior, search_radius=search_radius,
                                         query_mask=query_mask, calibration_sink=correspondences)
        self.geometry = dict(version=VERSION, accepted=False, reason='missing_correspondences',
                             raw=legacy.to_dict(), sigma_role='uncalibrated_conservative_not_accuracy')
        if (roi is None or not math.isfinite(captured_at) or captured_at <= self._geometry_stamp
                or prior is None or search_radius is None):
            return replace(legacy, accepted=False, reason='recording_geometry_missing')
        if self._profile_retry is not None:
            saved, disputed_at = self._profile_retry
            if (not self.follow_profile_retry
                    or captured_at-saved['validated_at'] > FOLLOW_PROFILE_RECHECK_SECONDS):
                self._profile_retry = None
            else:
                self.geometry.update(profile_retry='waiting', profile_retry_at=disputed_at)
        def _fallback_or_reject(reason):
            # 录制专用几何建档未就绪/超预算/少特征点时，若标准 SIFT（含低纹理兜底）本身已通过常规门控，
            # 直接放行标准定位结果，避免关闭大地图后反复提示“小地图未定位”。
            if legacy.accepted and legacy.position is not None:
                self.geometry.update(accepted=True, reason=f'legacy_fallback:{reason}',
                                     position_world=list(map(float, legacy.position)),
                                     sigma_world=float(legacy.sigma))
                return legacy
            return replace(legacy, accepted=False, reason=reason)

        if not correspondences:
            return _fallback_or_reject('recording_geometry_missing')
        geometry_started = time.perf_counter()
        self._geometry_stamp = captured_at

        def remaining(budget):
            return budget-(time.perf_counter()-geometry_started)

        def over_budget(path):
            self.geometry.update(path=path, reason='geometry_budget')
            return _fallback_or_reject('recording_geometry_budget')

        profile = self._profile(captured_at)
        q, t = correspondences[0]
        pu, pv = self.corridor.to_pixel(*prior)
        votes = t-(q-np.asarray(roi.center))
        reachable = np.linalg.norm(votes-(pu, pv), axis=1) <= float(search_radius)*self.corridor.scale+3.
        q, t = q[reachable], t[reachable]
        if profile is not None and self._profile_retry is not None:
            self._profile_retry = None
            self.geometry['profile_retry'] = 'invalidated'
        retry = self._profile_retry
        if retry is not None:
            # 固定复核和建档共用同一份预算；准备已超支时不再启动求解。
            if (left := remaining(GEOMETRY_SECONDS)) <= 0.:
                return over_budget('calibrated_translation')
            fixed = fixed_geometry(q, t, roi.center, retry[0]['matrix'], max_seconds=left)
            self.geometry['profile_retry_reason'] = fixed['reason']
            if remaining(GEOMETRY_SECONDS) < 0.:
                return over_budget('calibrated_translation')
            if fixed['accepted']:
                profile = retry[0]
            elif fixed['reason'] not in ('independent_support', 'geometry_budget'):
                self._profile_retry = None
                self.geometry['profile_retry'] = 'invalidated'
        if profile is None:
            if (left := remaining(GEOMETRY_SECONDS)) <= 0.:
                return over_budget('scale_calibration')
            probe = geometry_probe(q, t, roi.center, max_seconds=left)
            probe.pop('query_points', None); probe.pop('target_points', None)
            self.geometry.update(path='scale_calibration', probe=probe, reason=probe['reason'])
            if not probe['accepted']:
                return _fallback_or_reject('recording_geometry_'+probe['reason'])
            if remaining(GEOMETRY_SECONDS) < 0.:
                return over_budget('scale_calibration')
            if self._geometry_samples and (abs(probe['scale']-self._geometry_samples[-1][1]) > .012
                    or abs(probe['rotation_deg']-self._geometry_samples[-1][2]) > .4):
                self._geometry_samples.clear()
            if not self._geometry_samples or captured_at-self._geometry_samples[-1][0] >= PROFILE_GAP:
                self._geometry_samples.append((captured_at, probe['scale'], probe['rotation_deg']))
            self.geometry['reason'] = 'warming_independent_scale_profile'
            return _fallback_or_reject('recording_geometry_warming')
        budget = GEOMETRY_SECONDS if retry is not None else self.fixed_geometry_seconds
        if retry is None:
            if (left := remaining(budget)) <= 0.:
                return over_budget('calibrated_translation')
            fixed = fixed_geometry(q, t, roi.center, profile['matrix'], max_seconds=left)
        self.geometry.update(path='calibrated_translation', fixed=fixed, reason=fixed['reason'])
        if not fixed['accepted']:
            if fixed['reason'] == 'profile_current_geometry_disagreement':
                if remaining(budget) < 0.:
                    return over_budget('calibrated_translation')
                # 冲突帧始终拒绝、原尺度不随它改动。持续变化仍须用三张独立帧重建。
                was_active = profile is self._active_profile
                self.reset_geometry()
                if self.follow_profile_retry and was_active and 0. < captured_at-profile['validated_at'] <= .18:
                    self._profile_retry = profile, captured_at
                    self.geometry.update(profile_retry='waiting', profile_retry_at=captured_at)
            return _fallback_or_reject('recording_geometry_'+fixed['reason'])
        if not math.isfinite(legacy.sigma):
            return replace(legacy, accepted=False, reason='recording_geometry_uncertainty_missing')
        center = np.asarray(fixed['center'])
        if np.linalg.norm(center-(pu, pv)) > float(search_radius)*self.corridor.scale:
            return replace(legacy, accepted=False, reason='recording_geometry_prior_unreachable')
        n, rms = fixed['inliers'], fixed['residual_rms_px']
        sigma = max(legacy.sigma, (1.5+2*rms/math.sqrt(n)+6/n)/self.corridor.scale)
        xy = self.corridor.to_world(*center)
        if remaining(budget) < 0.:
            return over_budget('calibrated_translation')
        # 只续“此sR仍被当前纹理支持”的时刻；尺度值/建档帧与位置的源时刻各自保留。
        if retry is not None:
            self.geometry['profile_retry'] = 'confirmed'
            self._geometry_samples.clear()
            self._profile_retry = None
        self._active_profile = dict(profile, validated_at=captured_at, validations=profile['validations']+1)
        self.geometry.update(accepted=True, reason='current_frame_fixed_geometry',
            position_world=list(map(float, xy)), sigma_world=sigma,
            profile=dict(first_stamp=profile['first_stamp'], last_stamp=profile['last_stamp'],
                         samples=profile['samples'], validated_at=captured_at,
                         validations=self._active_profile['validations']))
        return replace(legacy, position=tuple(map(float, xy)), sigma=sigma, inliers=n,
                       second=fixed['second'], accepted=True, reason='', elapsed=time.perf_counter()-started)
