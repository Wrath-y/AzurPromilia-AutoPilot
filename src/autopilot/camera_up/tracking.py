"""短时地形 LK 跟踪；只从同原帧绝对候选起步，失败立即清空资格。"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

from ..geometry import crop_minimap, ring_mask
from ..icon_mask import build_icon_query_mask
from ..localizer import QUERY_HALF, QUERY_R_IN, QUERY_R_OUT
from .contracts import CameraUpFix, FrameIdentity
from .geometry import compose_transform, pose_from_matrix, transform_point, validate_similarity
from .localizer import (CENTER, MIN_VALID_PIXELS, SCALE_RANGE, _distribution, _distributed,
                        _fit_similarity, _frame_digest, _geometry_sigma, _identity_error, _matrix_tuple)

MAX_DT = 0.75
MAX_ANCHOR_AGE = 3.0
MAX_STEPS = 24
MAX_CORNERS = 180
MIN_TRACKS = 12
MAX_ROTATION_DEG = 18.0
MAX_CENTER_SHIFT_PX = 18.0
MAX_FORWARD_BACKWARD_PX = 0.8
BUDGET_SECONDS = 0.5


@dataclass
class _TrackState:
    identity: FrameIdentity
    gray: np.ndarray
    mask: np.ndarray
    matrix: tuple
    position_sigma: float
    angle_sigma: float
    anchor_identity: FrameIdentity
    anchor_received_at: float
    received_at: float
    steps: int
    frame_ids: frozenset


class CameraUpTracker:
    """顺序调用；相对结果的 absolute_verified 永远为 False。"""

    def __init__(self, corridor, *, clock=time):
        self.corridor = corridor
        self._now = clock.perf_counter
        self._ring = ring_mask(2 * QUERY_HALF + 1, CENTER, QUERY_R_IN, QUERY_R_OUT)
        self._support_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._state = None

    def reset(self):
        self._state = None

    def update(self, frame, identity, *, absolute_fix=None):
        started = float(self._now())
        diagnostics = dict(compute_complete=True, uncertainty_kind="geometry_estimate",
                           absolute_calibration=False, budget_seconds=BUDGET_SECONDS,
                           max_dt=MAX_DT, max_anchor_age=MAX_ANCHOR_AGE, max_steps=MAX_STEPS,
                           corner_budget=MAX_CORNERS, icon_mask_enabled=True)
        state = self._state
        reference = None if state is None else state.anchor_identity.frame_id
        matches = inliers = 0

        def reject(reason):
            self.reset()
            elapsed = max(0.0, float(self._now()) - started)
            if elapsed >= BUDGET_SECONDS:
                reason = "incomplete"
                diagnostics.update(compute_complete=False, incomplete_reason="deadline")
            return CameraUpFix(identity=identity, position=None, camera_yaw=None, matrix=None,
                               position_sigma=None, angle_sigma=None, accepted=False,
                               method="relative_flow", reason=reason, matches=matches, inliers=inliers,
                               elapsed=elapsed, absolute_verified=False, reference_frame_id=reference,
                               diagnostics=dict(diagnostics))

        def expired():
            return float(self._now()) - started >= BUDGET_SECONDS

        reason = _identity_error(identity)
        if reason:
            return reject(reason)
        if (not math.isfinite(self.corridor.scale) or self.corridor.scale <= 0
                or not math.isfinite(self.corridor.ox) or not math.isfinite(self.corridor.oy)):
            return reject("corridor_invalid")
        if state is not None:
            if identity.context != state.identity.context:
                self.reset()
                state = None
                if absolute_fix is None:
                    return reject("context_changed")
            elif identity.frame_id in state.frame_ids or identity.captured_at <= state.identity.captured_at:
                return reject("non_monotonic_source")
        try:
            fingerprint = _frame_digest(frame)
            diagnostics["frame_sha256"] = fingerprint
            roi = crop_minimap(frame, QUERY_HALF)
            if roi is None:
                return reject("frame_invalid")
            raw_roi = roi.image.copy()
            mask = build_icon_query_mask(raw_roi, self._ring)
            valid_pixels = int(np.count_nonzero(mask))
            diagnostics.update(valid_pixels=valid_pixels, ring_pixels=int(np.count_nonzero(self._ring)))
            if valid_pixels < max(MIN_VALID_PIXELS, 0.5 * np.count_nonzero(self._ring)):
                return reject("query_mask_too_small")
            gray = cv2.cvtColor(raw_roi, cv2.COLOR_BGR2GRAY)
            support = cv2.erode(mask, self._support_kernel)
            if expired():
                return reject("incomplete")
            if absolute_fix is not None:
                if not isinstance(absolute_fix, CameraUpFix) or absolute_fix.identity != identity:
                    return reject("anchor_identity_mismatch")
                if (not absolute_fix.accepted or absolute_fix.matrix is None
                        or absolute_fix.method == "relative_flow" or absolute_fix.reference_frame_id is not None
                        or not absolute_fix.diagnostics.get("compute_complete", True)):
                    return reject("anchor_not_absolute")
                if absolute_fix.diagnostics.get("frame_sha256") != fingerprint:
                    return reject("anchor_source_mismatch")
                scale, _ = validate_similarity(absolute_fix.matrix)
                if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
                    return reject("anchor_scale")
                position, yaw = pose_from_matrix(absolute_fix.matrix, CENTER, self.corridor)
                expected_position = np.asarray(absolute_fix.position, dtype=float)
                if (expected_position.shape != (2,) or not np.isfinite(expected_position).all()
                        or np.linalg.norm(expected_position - position) > 1e-5
                        or absolute_fix.camera_yaw is None or not math.isfinite(absolute_fix.camera_yaw)
                        or abs((absolute_fix.camera_yaw - yaw + 180.0) % 360.0 - 180.0) > 1e-5):
                    return reject("anchor_geometry_mismatch")
                sigmas = (absolute_fix.position_sigma, absolute_fix.angle_sigma)
                if any(value is None or not math.isfinite(value) or value < 0 for value in sigmas):
                    return reject("anchor_uncertainty_invalid")
                corners = self._corners(gray, support)
                if corners is None or not _distributed(_distribution(corners), MIN_TRACKS):
                    return reject("few_anchor_features")
                if not self._inside_corridor(absolute_fix.matrix):
                    return reject("center_outside_corridor")
                if _frame_digest(frame) != fingerprint:
                    return reject("source_changed")
                if expired():
                    return reject("incomplete")
                received = float(self._now())
                self._state = _TrackState(identity, gray, mask, _matrix_tuple(absolute_fix.matrix),
                                          float(sigmas[0]), float(sigmas[1]), identity, received,
                                          received, 0, frozenset((identity.frame_id,)))
                # 原始绝对候选可原样交回；仅新相对观测使用 relative_flow。
                return absolute_fix
            if state is None:
                return reject("no_anchor")
            dt = identity.captured_at - state.identity.captured_at
            source_age = identity.captured_at - state.anchor_identity.captured_at
            host_age = started - state.anchor_received_at
            diagnostics.update(dt=dt, anchor_age=source_age, host_anchor_age=host_age, steps=state.steps + 1)
            if dt > MAX_DT or started - state.received_at > MAX_DT:
                return reject("stale_interval")
            if source_age > MAX_ANCHOR_AGE or host_age > MAX_ANCHOR_AGE:
                return reject("anchor_expired")
            if state.steps >= MAX_STEPS:
                return reject("step_limit")
            previous_support = cv2.erode(state.mask, self._support_kernel)
            previous = self._corners(state.gray, previous_support)
            if previous is None or len(previous) < MIN_TRACKS:
                return reject("few_track_features")
            lk_options = dict(winSize=(21, 21), maxLevel=2,
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                              minEigThreshold=0.0001)
            current, status, errors = cv2.calcOpticalFlowPyrLK(state.gray, gray, previous, None, **lk_options)
            if expired():
                return reject("incomplete")
            if current is None or status is None or errors is None:
                return reject("flow_failed")
            backward, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, state.gray, current, None, **lk_options)
            if expired():
                return reject("incomplete")
            if backward is None or back_status is None:
                return reject("flow_failed")
            p = previous.reshape(-1, 2)
            q = current.reshape(-1, 2)
            backward = backward.reshape(-1, 2)
            finite = np.isfinite(q).all(axis=1) & np.isfinite(backward).all(axis=1)
            indices = np.rint(np.where(np.isfinite(q), q, -1000)).astype(np.int32)
            inside = ((indices[:, 0] >= 0) & (indices[:, 0] < support.shape[1])
                      & (indices[:, 1] >= 0) & (indices[:, 1] < support.shape[0]))
            allowed = np.zeros(len(p), dtype=bool)
            allowed[inside] = support[indices[inside, 1], indices[inside, 0]] > 0
            fb = np.linalg.norm(backward - p, axis=1)
            good = (finite & allowed & status.ravel().astype(bool) & back_status.ravel().astype(bool)
                    & (fb <= MAX_FORWARD_BACKWARD_PX) & (errors.ravel() <= 22.0))
            p, q = p[good], q[good]
            matches = len(p)
            diagnostics.update(tracked_corners=len(previous), valid_tracks=matches,
                               forward_backward_max=None if not matches else float(fb[good].max()))
            if matches < MIN_TRACKS:
                return reject("few_tracks")
            model = _fit_similarity(p, q, threshold=1.4, iterations=1000)
            if expired():
                return reject("incomplete")
            if model is None:
                return reject("flow_similarity")
            inliers = int(model["inside"].sum())
            if inliers < MIN_TRACKS or inliers < 0.65 * matches:
                return reject("few_flow_inliers")
            coverage = _distribution(p[model["inside"]])
            target_coverage = _distribution(q[model["inside"]])
            diagnostics.update(coverage=coverage, target_coverage=target_coverage,
                               flow_scale=model["scale"], rotation_deg=model["rotation"])
            if not _distributed(coverage, MIN_TRACKS) or not _distributed(target_coverage, MIN_TRACKS):
                return reject("flow_distribution")
            if not 0.97 <= model["scale"] <= 1.03:
                return reject("flow_scale")
            if abs(model["rotation"]) > MAX_ROTATION_DEG:
                return reject("flow_rotation")
            moved_center = transform_point(model["matrix"], CENTER)
            center_shift = math.dist(moved_center, CENTER)
            diagnostics["center_shift_px"] = center_shift
            if center_shift > MAX_CENTER_SHIFT_PX:
                return reject("flow_translation")
            # curr→corridor = prev→corridor @ inverse(prev→curr)，不能直接累加平移项。
            inverse = cv2.invertAffineTransform(np.asarray(model["matrix"], dtype=np.float64))
            matrix = compose_transform(state.matrix, inverse)
            scale, _ = validate_similarity(matrix)
            if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1] or not self._inside_corridor(matrix):
                return reject("tracked_geometry")
            position, yaw = pose_from_matrix(matrix, CENTER, self.corridor)
            step_position_sigma, step_angle_sigma, residual = _geometry_sigma(p, model, self.corridor.scale)
            if residual > 0.85:
                return reject("flow_residual")
            # 累积几何不确定度，禁止把链长增加伪装成独立观测变精确。
            position_sigma = math.hypot(state.position_sigma, step_position_sigma * scale)
            angle_sigma = math.hypot(state.angle_sigma, step_angle_sigma)
            if _frame_digest(frame) != fingerprint:
                return reject("source_changed")
            elapsed = max(0.0, float(self._now()) - started)
            if elapsed >= BUDGET_SECONDS:
                return reject("incomplete")
            self._state = _TrackState(identity, gray, mask, matrix, position_sigma, angle_sigma,
                                      state.anchor_identity, state.anchor_received_at, started,
                                      state.steps + 1, state.frame_ids | {identity.frame_id})
            return CameraUpFix(identity=identity, position=position, camera_yaw=yaw, matrix=matrix,
                               position_sigma=position_sigma, angle_sigma=angle_sigma, accepted=True,
                               method="relative_flow", reason="", inliers=inliers, matches=matches,
                               residual_px=residual, elapsed=elapsed, absolute_verified=False,
                               reference_frame_id=state.anchor_identity.frame_id, diagnostics=diagnostics)
        except (ValueError, TypeError, cv2.error) as exc:
            diagnostics["failure_type"] = type(exc).__name__
            return reject("invalid_input_or_geometry")

    @staticmethod
    def _corners(gray, mask):
        points = cv2.goodFeaturesToTrack(gray, maxCorners=MAX_CORNERS, qualityLevel=0.015,
                                        minDistance=5.0, mask=mask, blockSize=5)
        return points

    def _inside_corridor(self, matrix):
        u, v = transform_point(matrix, CENTER)
        height, width = self.corridor.image.shape[:2]
        return 0 <= u < width and 0 <= v < height


__all__ = ["CameraUpTracker"]
