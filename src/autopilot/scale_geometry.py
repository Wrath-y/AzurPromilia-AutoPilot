"""有界相似几何复核；只消费对应点，不授予绝对位置真值或刷新锚点。"""
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class SimilarityBudget:
    max_matches: int = 96
    max_models: int = 192
    max_seconds: float = .02
    residual_px: float = 2.5
    minimum_inliers: int = 6


def _fit(q, t):
    a, b = q.mean(axis=0), t.mean(axis=0)
    x, y = q-a, t-b
    denominator = float(np.sum(x*x))
    if denominator <= 1e-8:
        return None
    real = float(np.sum(x*y))/denominator
    imag = float(np.sum(x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0]))/denominator
    matrix = np.array([[real, -imag], [imag, real]])
    return matrix, b-matrix@a


def _support(q):
    if len(q) < 3:
        return False, {}
    singular = np.linalg.svd(q-q.mean(axis=0), compute_uv=False)
    minor = float(singular[-1]/math.sqrt(len(q)))
    hull = float(cv2.contourArea(cv2.convexHull(q.astype(np.float32))))
    cells = len(np.unique(np.floor(q/24.).astype(int), axis=0))
    return cells >= 4 and hull >= 400. and minor >= 4., dict(
        occupied_cells=cells, hull_area_px2=hull, minor_rms_px=minor)


def bounded_similarity(query, target, center, *, scale_range, rotation_limit_deg,
                       prior_px, search_radius_px, fixed_transform=None,
                       budget=SimilarityBudget(), clock=time):
    """固定边界内估计 sR 与 t；空间分离点交叉复核，输出仍需调用方验证来源。

    scale_range 必须由调用方的独立尺度校验提供，不从当前失败帧反推边界。
    参数边界错误显式报错；无信息、退化、竞争或超预算则不发布候选中心。
    """
    if (not isinstance(budget, SimilarityBudget) or type(budget.max_matches) is not int
            or not 6 <= budget.max_matches <= 256 or type(budget.max_models) is not int
            or not 1 <= budget.max_models <= 512 or type(budget.minimum_inliers) is not int
            or not 6 <= budget.minimum_inliers <= budget.max_matches
            or not math.isfinite(budget.max_seconds) or not 0 < budget.max_seconds <= .1
            or not math.isfinite(budget.residual_px) or not 0 < budget.residual_px <= 3.):
        raise ValueError('invalid_similarity_budget')
    limits = np.asarray(scale_range, dtype=float)
    if (limits.shape != (2,) or not np.isfinite(limits).all() or not 0 < limits[0] <= limits[1]
            or limits[1]-limits[0] > .1 or not math.isfinite(rotation_limit_deg)
            or not 0 <= rotation_limit_deg <= 5.):
        raise ValueError('unvalidated_similarity_bounds')
    begun = clock.perf_counter()
    result = dict(accepted=False, reason='invalid_correspondences', position=None,
                  absolute_verified=False, models=0, inliers=0, second=0)

    def finish(reason, **values):
        result.update(reason=reason, **values)
        elapsed = max(0., clock.perf_counter()-begun)
        result['elapsed_ms'] = elapsed*1000.
        if elapsed > budget.max_seconds:
            result.update(accepted=False, position=None, reason='time_budget')
        return result

    q, t = np.asarray(query, dtype=float), np.asarray(target, dtype=float)
    c, prior = np.asarray(center, dtype=float), np.asarray(prior_px, dtype=float)
    if (q.ndim != 2 or q.shape[1:] != (2,) or t.shape != q.shape
            or c.shape != (2,) or prior.shape != (2,) or not np.isfinite(q).all()
            or not np.isfinite(t).all() or not np.isfinite(c).all() or not np.isfinite(prior).all()
            or not math.isfinite(search_radius_px) or not 0 < search_radius_px <= 128.):
        return finish('invalid_correspondences')
    if len(q) > budget.max_matches:
        return finish('match_budget')
    # 两端均按实际位置去重，不把同点多方向描述子或跨tile重复参考点充票。
    keep = []
    for i in range(len(q)):
        if all(np.linalg.norm(q[i]-q[j]) > 2. and np.linalg.norm(t[i]-t[j]) > 2. for j in keep):
            keep.append(i)
    q, t = q[keep], t[keep]
    result['unique_matches'] = len(q)
    if len(q) < budget.minimum_inliers:
        return finish('few_independent_matches')
    valid, diagnostic = _support(q)
    if not valid:
        return finish('query_support_degenerate', **diagnostic)

    def allowed(model, *, diagnostic=False):
        if model is None:
            return False
        matrix, _ = model
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        angle = abs(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
        if diagnostic:
            return .85 <= scale <= 1.2 and angle <= 5.
        return limits[0] <= scale <= limits[1] and angle <= rotation_limit_deg

    # 全部对应点先生成确定的、空间分离的两点假设；数目超限均匀抽取而非无界RANSAC。
    pairs = [(i, j) for i in range(len(q)) for j in range(i+1, len(q))
             if np.linalg.norm(q[i]-q[j]) >= 24.]
    if not pairs:
        return finish('query_support_degenerate')
    indices = np.linspace(0, len(pairs)-1, min(len(pairs), budget.max_models), dtype=int)
    hypotheses = []
    seen_support = set()
    for k in indices:
        if clock.perf_counter()-begun > budget.max_seconds:
            return finish('time_budget')
        model = _fit(q[list(pairs[k])], t[list(pairs[k])])
        if not allowed(model, diagnostic=True):
            continue
        matrix, offset = model
        residual = np.linalg.norm(q@matrix.T+offset-t, axis=1)
        inside = residual <= budget.residual_px
        n = int(inside.sum())
        if n < 3:
            continue
        support_key = inside.tobytes()
        if support_key in seen_support:
            continue
        seen_support.add(support_key)
        model = _fit(q[inside], t[inside])
        if not allowed(model, diagnostic=True):
            continue
        matrix, offset = model
        residual = np.linalg.norm(q@matrix.T+offset-t, axis=1)
        inside = residual <= budget.residual_px
        n = int(inside.sum())
        if n < 3:
            continue
        rms = float(np.sqrt(np.mean(residual[inside]**2)))
        hypotheses.append((n, rms, matrix, offset, inside))
    if fixed_transform is not None:
        fixed = np.asarray(fixed_transform, dtype=float)
        if (fixed.shape != (2, 2) or not np.isfinite(fixed).all()
                or not np.allclose(fixed, ((fixed[0, 0], -fixed[1, 0]),
                                          (fixed[1, 0], fixed[0, 0])))
                or not allowed((fixed, np.zeros(2)))):
            return finish('invalid_fixed_transform')
        offsets = t-q@fixed.T
        distances = np.linalg.norm(offsets[:, None]-offsets[None, :], axis=2)
        seen_offsets = set()
        for seed in range(len(offsets)):
            inside = distances[seed] <= budget.residual_px
            support_key = inside.tobytes()
            if support_key in seen_offsets:
                continue
            seen_offsets.add(support_key)
            if inside.sum() < 3:
                continue
            offset = np.median(offsets[inside], axis=0)
            residual = np.linalg.norm(offsets-offset, axis=1)
            inside = residual <= budget.residual_px
            if inside.sum() >= 3:
                hypotheses.append((int(inside.sum()), float(np.sqrt(np.mean(residual[inside]**2))),
                                   fixed, offset, inside))
    result['models'] = len(hypotheses)
    if not hypotheses:
        return finish('no_bounded_model')
    hypotheses.sort(key=lambda h: (-h[0], h[1]))
    eligible = [h for h in hypotheses if allowed((h[2], h[3]))
                and (fixed_transform is None or h[2] is fixed)]
    if not eligible:
        return finish('no_bounded_model')
    n, rms, matrix, offset, inside = eligible[0]
    position = matrix@c+offset
    # 位置相近但尺度/角度不兼容的模型也算竞争，而非只看中心位置第二峰。
    second = 0
    for count, _, other, shift, _ in hypotheses:
        disagreement = np.linalg.norm(q[inside]@(matrix-other).T+offset-shift, axis=1)
        if np.linalg.norm(position-(other@c+shift)) > 4. or disagreement.max() > 4.:
            second = max(second, count)
    result.update(inliers=n, second=second, residual_rms_px=rms)
    if n < budget.minimum_inliers:
        return finish('few_inliers')
    if n < 2*second+2:
        return finish('competing_model')
    valid, diagnostic = _support(q[inside])
    result.update(diagnostic)
    if not valid:
        return finish('query_support_degenerate')
    if rms > 1.5:
        return finish('similarity_residual')
    support_q, support_t = q[inside], t[inside]
    # 按空间角排序交替留出，训练和验证都覆盖不同区域，不用同点自证拟合。
    order = np.argsort(np.arctan2(*(support_q-support_q.mean(axis=0))[:, ::-1].T), kind='stable')
    center_checks, validation = [], []
    for parity in (0, 1):
        train, test = order[parity::2], order[1-parity::2]
        if len(train) < 3 or len(test) < 3:
            return finish('few_validation_points')
        for points in (support_q[train], support_q[test]):
            singular = np.linalg.svd(points-points.mean(axis=0), compute_uv=False)
            if singular[-1]/math.sqrt(len(points)) < 3.:
                return finish('validation_support_degenerate')
        held = (_fit(support_q[train], support_t[train]) if fixed_transform is None else
                (matrix, np.median(support_t[train]-support_q[train]@matrix.T, axis=0)))
        if not allowed(held):
            return finish('validation_model_outside_bounds')
        a, b = held
        errors = np.linalg.norm(support_q[test]@a.T+b-support_t[test], axis=1)
        validation.append(float(np.sqrt(np.mean(errors**2))))
        center_checks.append(a@c+b)
        if validation[-1] > 1.5 or errors.max() > budget.residual_px:
            return finish('held_out_residual')
    if np.linalg.norm(center_checks[0]-center_checks[1]) > 1.5:
        return finish('held_out_center_disagreement')
    if np.linalg.norm(position-prior) > search_radius_px:
        return finish('prior_unreachable')
    return finish('bounded_geometry_only', accepted=True, position=position.tolist(),
                  scale=float(math.hypot(matrix[0, 0], matrix[1, 0])),
                  rotation_deg=float(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))),
                  held_out_rms_px=validation, matrix=matrix.tolist(), offset=offset.tolist())
