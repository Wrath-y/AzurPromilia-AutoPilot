"""D 首阶段离线候选：原始小地图地形的有界 SIFT 相似配准。"""

from __future__ import annotations

import hashlib
import math
import time

import cv2
import numpy as np

from ..geometry import crop_minimap
from ..icon_mask import build_icon_query_mask
from ..localizer import QUERY_HALF, QUERY_R_OUT, TILE, SiftCorridorLocalizer
from .contracts import CameraUpFix, FrameIdentity
from .geometry import pose_from_matrix, transform_point, validate_similarity

CENTER = (83.5, 83.0)
MIN_INLIERS = 8
MIN_VALID_PIXELS = 6000
MIN_VALID_FRACTION = 0.50
MAX_QUERY_KEYPOINTS = 600
MAX_TRAIN_KEYPOINTS = 16000
MAX_CORRIDOR_SIDE = 1536
MAX_CORRIDOR_PIXELS = 1_600_000
MAX_TILES = 16
MAX_FRAME_PIXELS = 9_000_000
MAX_FRAME_SIDE = 4096
BUDGET_SECONDS = 2.0
DEFAULT_RADIUS_PX = 160.0
SCALE_RANGE = (0.75, 1.30)
RANSAC_THRESHOLD = 2.5
RANSAC_ITERATIONS = 2000


class _Incomplete(RuntimeError):
    pass


def _identity_error(identity):
    if not isinstance(identity, FrameIdentity):
        return "identity_invalid"
    if identity.orientation_mode != "camera_up":
        return "orientation_mode"
    if not all(isinstance(getattr(identity, name), str) and getattr(identity, name)
               for name in ("frame_id", "run_id", "route_id", "map_id")):
        return "identity_invalid"
    if (isinstance(identity.epoch, bool) or not isinstance(identity.epoch, int)
            or identity.epoch < 0 or not math.isfinite(identity.captured_at)):
        return "identity_invalid"
    return ""


def _frame_digest(frame):
    """完整源帧身份；不把可改写的视图/源帧放进诊断或跟踪状态。"""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
            or frame.shape[2] != 3 or min(frame.shape[:2]) < 1):
        raise ValueError("frame_invalid")
    if (frame.shape[0] * frame.shape[1] > MAX_FRAME_PIXELS
            or max(frame.shape[:2]) > MAX_FRAME_SIDE):
        raise ValueError("frame_budget")
    digest = hashlib.sha256()
    digest.update(f"{frame.shape}:{frame.dtype}".encode("ascii"))
    digest.update(memoryview(np.ascontiguousarray(frame)).cast("B"))
    return digest.hexdigest()


def _matrix_tuple(matrix):
    return tuple(tuple(float(value) for value in row) for row in matrix)


def _distribution(points, center=CENTER):
    """位置去重后检查分布，SIFT 同一位置的多个方向不能充数。"""
    points = np.asarray(points, np.float32).reshape(-1, 2)
    unique = np.unique(np.rint(points * 2.0).astype(np.int32), axis=0)
    if len(points) < 3:
        return dict(unique=len(unique), span=(0.0, 0.0), hull_area=0.0, quadrants=0)
    span = np.ptp(points, axis=0)
    quadrants = ((points[:, 0] >= center[0]).astype(np.uint8)
                 + 2 * (points[:, 1] >= center[1]).astype(np.uint8))
    return dict(unique=int(len(unique)), span=tuple(float(v) for v in span),
                hull_area=float(cv2.contourArea(cv2.convexHull(points))),
                quadrants=int(len(np.unique(quadrants))))


def _distributed(info, minimum=MIN_INLIERS):
    return (info["unique"] >= minimum and min(info["span"]) >= 42.0
            and info["hull_area"] >= 1200.0 and info["quadrants"] >= 3)


def _fit_similarity(query, target, *, threshold=RANSAC_THRESHOLD, iterations=RANSAC_ITERATIONS):
    """只求 q→t，无反射；调用方另做空间覆盖、先验及竞争模型门控。"""
    if len(query) < MIN_INLIERS:
        return None
    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(query, np.float32), np.asarray(target, np.float32),
        method=cv2.RANSAC, ransacReprojThreshold=threshold, maxIters=iterations,
        confidence=0.995, refineIters=10)
    if matrix is None:
        return None
    try:
        scale, rotation = validate_similarity(matrix)
    except ValueError:
        return None
    errors = np.linalg.norm(query @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)
    inside = np.isfinite(errors) & (errors <= threshold)
    return dict(matrix=_matrix_tuple(matrix), scale=float(scale), rotation=float(rotation),
                inside=inside, errors=errors)


def _geometry_sigma(query, model, corridor_scale):
    """回归几何近似，未标定；不代表真实地图的绝对定位精度。"""
    points = np.asarray(query)[model["inside"]]
    residual = float(np.sqrt(np.mean(model["errors"][model["inside"]] ** 2)))
    mean = points.mean(axis=0)
    radius = float(np.sqrt(np.mean(np.sum((points - mean) ** 2, axis=1))))
    noise = max(0.35, residual)
    leverage = 1.0 + float(np.linalg.norm(mean - CENTER)) / max(radius, 1.0)
    position_sigma = (0.5 + noise * leverage / math.sqrt(len(points))) / corridor_scale
    angle_sigma = max(0.15, math.degrees(noise / max(radius, 1.0) / math.sqrt(len(points))))
    return float(position_sigma), float(angle_sigma), residual


class SiftCameraUpLocalizer:
    """只产离线候选；构造与 locate 不写盘、不加载任务/输入运行时。"""

    def __init__(self, corridor, *, clock=time, icon_mask_enabled=True):
        self.corridor = corridor
        self._now = clock.perf_counter
        self.icon_mask_enabled = bool(icon_mask_enabled)
        self._base = None
        self._corridor_error = ""
        image = corridor.image
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
                or image.shape[2] != 3 or min(image.shape[:2]) < 1
                or not math.isfinite(corridor.scale) or corridor.scale <= 0
                or not math.isfinite(corridor.ox) or not math.isfinite(corridor.oy)):
            self._corridor_error = "corridor_invalid"
        elif max(image.shape[:2]) > MAX_CORRIDOR_SIDE or image.shape[0] * image.shape[1] > MAX_CORRIDOR_PIXELS:
            self._corridor_error = "corridor_budget"

    def locate(self, frame, identity, *, prior=None, search_radius=None):
        started = float(self._now())
        diagnostics = dict(compute_complete=True, uncertainty_kind="geometry_estimate",
                           absolute_calibration=False, icon_mask_enabled=self.icon_mask_enabled,
                           query_budget=MAX_QUERY_KEYPOINTS, train_budget=MAX_TRAIN_KEYPOINTS,
                           tile_budget=MAX_TILES, budget_seconds=BUDGET_SECONDS,
                           searched_windows=0, tiles=0)
        matches = inliers = 0

        def check():
            if float(self._now()) - started >= BUDGET_SECONDS:
                raise _Incomplete("deadline")

        def finish(reason="", *, model=None, query=None):
            elapsed = max(0.0, float(self._now()) - started)
            if elapsed >= BUDGET_SECONDS:
                reason = "incomplete"
                diagnostics.update(compute_complete=False, incomplete_reason="deadline")
            position = yaw = matrix = psigma = asigma = residual = None
            if model is not None and not reason:
                matrix = model["matrix"]
                position, yaw = pose_from_matrix(matrix, CENTER, self.corridor)
                psigma, asigma, residual = _geometry_sigma(query, model, self.corridor.scale)
            return CameraUpFix(identity=identity, position=position, camera_yaw=yaw, matrix=matrix,
                               position_sigma=psigma, angle_sigma=asigma, accepted=not reason,
                               method="sift_similarity", reason=reason, inliers=inliers, matches=matches,
                               residual_px=residual, elapsed=elapsed, absolute_verified=False,
                               reference_frame_id=None, diagnostics=dict(diagnostics))

        reason = _identity_error(identity)
        if reason:
            return finish(reason)
        if self._corridor_error:
            if self._corridor_error.endswith("budget"):
                diagnostics.update(compute_complete=False, incomplete_reason=self._corridor_error)
                return finish("incomplete")
            return finish(self._corridor_error)
        try:
            fingerprint = _frame_digest(frame)
            diagnostics["frame_sha256"] = fingerprint
            roi = crop_minimap(frame, QUERY_HALF)
            if roi is None:
                return finish("frame_invalid")
            image = roi.image.copy()
            check()
            if self._base is None:
                self._base = SiftCorridorLocalizer(self.corridor)
                # 此实例仅属于D且尚无缓存；精确上采样去掉默认SIFT的方向相关亚像素偏置。
                self._base._sift = cv2.SIFT_create(contrastThreshold=0.01, edgeThreshold=12,
                                                 enable_precise_upscale=True)
            check()
            ring = self._base._mask
            mask = build_icon_query_mask(image, ring) if self.icon_mask_enabled else ring
            valid_pixels = int(np.count_nonzero(mask))
            ring_pixels = int(np.count_nonzero(ring))
            diagnostics.update(valid_pixels=valid_pixels, ring_pixels=ring_pixels,
                               excluded_pixels=ring_pixels - valid_pixels)
            if valid_pixels < max(MIN_VALID_PIXELS, MIN_VALID_FRACTION * ring_pixels):
                return finish("query_mask_too_small")
            keypoints, descriptors = self._base._sift.detectAndCompute(self._base._gray(image), mask)
            check()
            diagnostics["query_keypoints_raw"] = len(keypoints)
            if descriptors is None or len(keypoints) < MIN_INLIERS:
                return finish("few_query_keypoints")
            selected = sorted(range(len(keypoints)), key=lambda i: keypoints[i].response, reverse=True)
            selected = selected[:MAX_QUERY_KEYPOINTS]
            query_points = np.asarray([keypoints[i].pt for i in selected], np.float32)
            descriptors = np.ascontiguousarray(descriptors[selected], np.float32)
            diagnostics["query_keypoints"] = len(selected)
            if search_radius is not None and prior is None:
                return finish("prior_required")
            if prior is not None:
                prior_array = np.asarray(prior, dtype=float)
                if prior_array.shape != (2,) or not np.isfinite(prior_array).all():
                    return finish("prior_invalid")
                pu, pv = self.corridor.to_pixel(*prior_array)
                radius = DEFAULT_RADIUS_PX * 2.0 if search_radius is None else float(search_radius) * self.corridor.scale
                if not math.isfinite(radius) or radius <= 0:
                    return finish("search_radius_invalid")
                radii = sorted(set((min(DEFAULT_RADIUS_PX, radius), radius)))
            else:
                pu = pv = 0.0
                radii = [None]
            visited = set()
            last_reason = "few_matches"
            for radius in radii:
                check()
                h, w = self.corridor.image.shape[:2]
                reach = QUERY_R_OUT * SCALE_RANGE[1] + RANSAC_THRESHOLD
                window = ((0.0, 0.0, w - 1.0, h - 1.0) if radius is None else
                          (max(0.0, pu - radius - reach), max(0.0, pv - radius - reach),
                           min(w - 1.0, pu + radius + reach), min(h - 1.0, pv + radius + reach)))
                diagnostics["searched_windows"] += 1
                points, train = self._gather_bounded(window, visited, check)
                diagnostics.update(tiles=len(visited), train_keypoints=len(points))
                check()
                if len(points) < MIN_INLIERS:
                    last_reason = "outside_corridor"
                    continue
                pairs = self._base._matcher.knnMatch(descriptors, train, k=2)
                check()
                good = [row[0] for row in pairs if len(row) == 2 and row[0].distance < 0.78 * row[1].distance]
                used_q, used_t, unique = set(), set(), []
                for match in sorted(good, key=lambda item: item.distance):
                    qkey = tuple(np.rint(query_points[match.queryIdx] * 2.0).astype(int))
                    tkey = tuple(np.rint(points[match.trainIdx] * 2.0).astype(int))
                    if qkey not in used_q and tkey not in used_t:
                        used_q.add(qkey)
                        used_t.add(tkey)
                        unique.append(match)
                matches = len(unique)
                inliers = 0
                if matches < MIN_INLIERS:
                    last_reason = "few_unique_matches"
                    continue
                query = np.asarray([query_points[m.queryIdx] for m in unique], np.float32)
                target = np.asarray([points[m.trainIdx] for m in unique], np.float32)
                model = _fit_similarity(query, target)
                check()
                if model is None:
                    last_reason = "no_similarity"
                    continue
                inside = model["inside"]
                inliers = int(inside.sum())
                diagnostics.update(scale=model["scale"], inlier_fraction=inliers / matches)
                if not SCALE_RANGE[0] <= model["scale"] <= SCALE_RANGE[1]:
                    last_reason = "scale"
                    continue
                if inliers < MIN_INLIERS or inliers / matches < 0.40:
                    last_reason = "few_inliers"
                    continue
                coverage = _distribution(query[inside])
                diagnostics["coverage"] = coverage
                if not _distributed(coverage):
                    last_reason = "inlier_distribution"
                    continue
                rms = float(np.sqrt(np.mean(model["errors"][inside] ** 2)))
                if rms > 1.5 or float(np.quantile(model["errors"][inside], 0.90)) > 2.2:
                    last_reason = "residual"
                    continue
                u, v = transform_point(model["matrix"], CENTER)
                if not (0 <= u < w and 0 <= v < h):
                    last_reason = "center_outside_corridor"
                    continue
                if radius is not None and math.hypot(u - pu, v - pv) > radius:
                    last_reason = "center_outside_prior"
                    continue
                # 已有主解以外再求一次；不能把足够强的另一解吞进外点。
                rest_q, rest_t = query[~inside], target[~inside]
                second = _fit_similarity(rest_q, rest_t)
                check()
                second_count = 0 if second is None else int(second["inside"].sum())
                diagnostics["second_inliers"] = second_count
                if (second is not None and SCALE_RANGE[0] <= second["scale"] <= SCALE_RANGE[1]
                        and second_count >= max(MIN_INLIERS, math.ceil(0.65 * inliers))
                        and _distributed(_distribution(rest_q[second["inside"]]))):
                    su, sv = transform_point(second["matrix"], CENTER)
                    angle_delta = abs((second["rotation"] - model["rotation"] + 180.0) % 360.0 - 180.0)
                    if math.hypot(su - u, sv - v) > 5.0 or angle_delta > 8.0:
                        return finish("ambiguous")
                if _frame_digest(frame) != fingerprint:
                    return finish("source_changed")
                check()
                return finish(model=model, query=query)
            return finish(last_reason)
        except _Incomplete as exc:
            diagnostics.update(compute_complete=False, incomplete_reason=str(exc))
            return finish("incomplete")
        except (ValueError, TypeError, cv2.error) as exc:
            diagnostics["failure_type"] = type(exc).__name__
            reason = str(exc) if str(exc) in ("frame_invalid", "frame_budget") else "invalid_input_or_geometry"
            if reason == "frame_budget":
                diagnostics.update(compute_complete=False, incomplete_reason=reason)
                reason = "incomplete"
            return finish(reason)

    def _gather_bounded(self, window, visited, check):
        """逐瓦片调旧只读缓存，每个原生计算调用后检查总截止时间。"""
        u0, v0, u1, v1 = window
        if u1 <= u0 or v1 <= v0:
            return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
        parts, descriptors, total = [], [], 0
        for ty in range(int(v0 // TILE), int(v1 // TILE) + 1):
            for tx in range(int(u0 // TILE), int(u1 // TILE) + 1):
                check()
                visited.add((tx, ty))
                if len(visited) > MAX_TILES:
                    raise _Incomplete("tile_budget")
                points, desc = self._base._gather(
                    max(u0, tx * TILE), max(v0, ty * TILE),
                    min(u1, (tx + 1) * TILE - 0.001), min(v1, (ty + 1) * TILE - 0.001))
                check()
                total += len(points)
                if total > MAX_TRAIN_KEYPOINTS:
                    raise _Incomplete("train_keypoint_budget")
                if len(points):
                    parts.append(points)
                    descriptors.append(desc)
        if not parts:
            return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
        return np.concatenate(parts).astype(np.float32), np.concatenate(descriptors).astype(np.float32)


__all__ = ["SiftCameraUpLocalizer"]
