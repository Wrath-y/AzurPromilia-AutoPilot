"""共享小地图图标时序证据；只消费调用方已严格检测及排除的类别 witness。

不加载模型、模板或目录，不推断物种，不处理实时墙钟鲜度。specials/eggs 仅返回
确认输出；首帧及失轨详情在 diagnostics，evidence 的 special/egg 与输出逐项对应。
第二个独立源帧的严格测量或双向光流可确认轨迹；光流永不刷新类别 witness。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.image.actual_special_kibo import IconObservation
from src.image.minimap_special_icon import minimap_icon_edge_clamped, minimap_icon_geometry


VERSION = "shared-icon-lk-v2"


@dataclass(frozen=True)
class TrackedSpecialObservation(IconObservation):
    """保留原观察合同；bbox 平移至新测量中心，尺寸不变。"""

    mode: str = "tracked"


@dataclass(frozen=True)
class TrackingResult:
    specials: list[IconObservation]
    eggs: list[tuple]
    evidence: dict
    diagnostics: dict


@dataclass
class _Track:
    track_id: int
    label: str
    center: tuple
    observation: object
    points: np.ndarray | None
    witness_frame_id: str
    witness_captured_at: float
    source_history: list = field(default_factory=list)
    confirmed: bool = False
    dormant: bool = False
    strong_witness: bool = True


class SharedIconTracker:
    """单 owner 的有界 CPU 跟踪器；frame 必须是只读消费的 1920×1080 uint8 BGR。

    最多八轨，每轨最多十二个内部角点。无当前图像支持时保留短暂 dormant 身份，
    不输出、不刷新 witness、不跨 dormant 用旧图做 LK；当前 strict 可唯一重获。
    严格候选沿用上游置信度及形状判据，不另立一套类别阈值。
    """

    VERSION = VERSION
    MAX_TRACKS = 8
    MAX_CORNERS = 12
    MIN_CORNERS = 4
    CORE_RADIUS = 8
    MAX_SOURCE_GAP = .9
    WITNESS_TTL = 3.
    MAX_STEP = 24.
    FB_LIMIT = 1.5
    ASSOCIATION_GATE = 10.
    NEIGHBOR_GATE = 18.
    HISTORY_LIMIT = 16
    ROI_SIZE = 220

    def __init__(self):
        self.reset()

    def reset(self):
        """清空上下文、源身份及图像；不读文件，不触及调用方数组。"""
        self._context = None
        self._gray = None
        self._tracks = []
        self._last_stamp = None
        self._last_frame_id = None
        self._seen_ids = deque(maxlen=256)
        self._next_id = getattr(self, "_next_id", 1)
        self._origin = (0, 0)

    def _special(self, center, original, *, tracked):
        map_center, _ = minimap_icon_geometry(1920, 1080)
        offset = (center[0] - map_center[0], center[1] - map_center[1])
        bbox = getattr(original, "bbox", None)
        if bbox is None:
            bbox = (round(center[0] - 8), round(center[1] - 8), 16, 16)
        elif tracked:
            dx, dy = center[0] - original.center[0], center[1] - original.center[1]
            bbox = (round(bbox[0] + dx), round(bbox[1] + dy), bbox[2], bbox[3])
        return TrackedSpecialObservation(
            center=center, bbox=tuple(bbox), confidence=float(original.confidence),
            edge_clamped=bool(minimap_icon_edge_clamped(offset, scale=1.)),
            pixel_offset=offset, bearing_deg=math.degrees(math.atan2(offset[0], -offset[1])) % 360,
            mode="tracked" if tracked else str(getattr(original, "mode", "strict")),
        )

    def _core(self, gray, center):
        x, y = center[0] - self._origin[0], center[1] - self._origin[1]
        r = self.CORE_RADIUS
        ix, iy = round(x), round(y)
        if ix-r < 0 or iy-r < 0 or ix+r >= gray.shape[1] or iy+r >= gray.shape[0]:
            return None
        return gray[iy-r:iy+r+1, ix-r:ix+r+1]

    def _corners(self, gray, center, observation=None):
        patch = self._core(gray, center)
        if patch is None or float(patch.std()) < 5.:
            return None
        # 掩膜限制在图标核心，不从整个小地图或大片背景借角点。
        mask = np.zeros(gray.shape, np.uint8)
        local = np.asarray(center) - self._origin
        cv2.circle(mask, tuple(np.rint(local).astype(int)), self.CORE_RADIUS, 255, -1)
        bbox = getattr(observation, "bbox", None)
        if bbox is not None:
            x, y, w, h = bbox
            yy, xx = np.ogrid[:gray.shape[0], :gray.shape[1]]
            mask[(xx+self._origin[0] < x) | (xx+self._origin[0] >= x+w)
                 | (yy+self._origin[1] < y) | (yy+self._origin[1] >= y+h)] = 0
        points = cv2.goodFeaturesToTrack(gray, maxCorners=self.MAX_CORNERS,
                                        qualityLevel=.025, minDistance=2., mask=mask,
                                        blockSize=3)
        if points is None or len(points) < self.MIN_CORNERS:
            return None
        # 亚像素检测仍以实际半径复核，不接受掩膜栅格舍入外的点。
        points = points[np.linalg.norm(points[:, 0] - local, axis=1) <= self.CORE_RADIUS]
        return points if len(points) >= self.MIN_CORNERS else None

    def _flow(self, track, gray):
        points = track.points
        if points is None or len(points) < self.MIN_CORNERS:
            return None
        opts = dict(winSize=(11, 11), maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .02),
                    minEigThreshold=1e-4)
        try:
            forward, ok1, _ = cv2.calcOpticalFlowPyrLK(self._gray, gray, points, None, **opts)
            if forward is None or ok1 is None or not np.isfinite(forward).all():
                return None
            backward, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, self._gray, forward, None, **opts)
        except cv2.error:
            return None
        if backward is None or ok2 is None or not np.isfinite(backward).all():
            return None
        a, b = points[:, 0], forward[:, 0]
        fb = np.linalg.norm(backward[:, 0] - a, axis=1)
        valid = (ok1.ravel() != 0) & (ok2.ravel() != 0) & (fb <= self.FB_LIMIT)
        delta = b-a
        if int(valid.sum()) < self.MIN_CORNERS:
            return None
        movement = np.median(delta[valid], axis=0)
        valid &= np.linalg.norm(delta-movement, axis=1) <= 1.5
        if int(valid.sum()) < max(self.MIN_CORNERS, math.ceil(.6*len(points))):
            return None
        movement = np.median(delta[valid], axis=0)
        if float(np.linalg.norm(movement)) > self.MAX_STEP:
            return None
        # 核心内部的点对距离限制局部缩放，不用地图背景的全局仿射兜底。
        av, bv = a[valid], b[valid]
        da = np.linalg.norm(av[:, None]-av[None, :], axis=2)
        db = np.linalg.norm(bv[:, None]-bv[None, :], axis=2)
        pairs = np.triu(da >= 3., k=1)
        if not np.any(pairs):
            return None
        ratios = db[pairs]/da[pairs]
        if np.median(ratios) < .8 or np.median(ratios) > 1.25 or np.max(np.abs(db[pairs]-da[pairs])) > 2.5:
            return None
        center = tuple(float(v) for v in np.asarray(track.center)+movement)
        if not self._plausible(center):
            return None
        old, new = self._core(self._gray, track.center), self._core(gray, center)
        if old is None or new is None or float(new.std()) < 5.:
            return None
        # 去均值相关允许整体发光调制；只辅助验证纹理，不用于建立或刷新类别。
        va, vb = old.astype(np.float32).ravel(), new.astype(np.float32).ravel()
        va, vb = va-va.mean(), vb-vb.mean()
        corr = float(np.dot(va, vb)/max(1., float(np.linalg.norm(va)*np.linalg.norm(vb))))
        if corr < .55:
            return None
        return center, {"kind": "lk", "corners": int(valid.sum()),
                        "fb_max_px": float(fb[valid].max()),
                        "step_px": float(np.linalg.norm(movement)),
                        "scale": float(np.median(ratios)), "texture_correlation": corr}

    def _patch_peak(self, reference, image, center):
        """只搜索当前测量核心附近，独立第二峰须在主峰五像素之外。"""
        if reference is None or float(reference.std()) < 5.:
            return None, {"reason": "reference_texture"}
        r, step = self.CORE_RADIUS, int(self.MAX_STEP)
        lx, ly = (round(center[i]-self._origin[i]) for i in (0, 1))
        x0, y0 = max(0, lx-step-r), max(0, ly-step-r)
        x1, y1 = min(image.shape[1], lx+step+r+1), min(image.shape[0], ly+step+r+1)
        search = image[y0:y1, x0:x1]
        if min(search.shape) < 2*r+1:
            return None, {"reason": "search_bounds"}
        response = cv2.matchTemplate(search, reference, cv2.TM_CCOEFF_NORMED)
        yy, xx = np.ogrid[:response.shape[0], :response.shape[1]]
        allowed = (xx+x0+r-lx)**2+(yy+y0+r-ly)**2 <= self.MAX_STEP**2
        response = np.where(allowed & np.isfinite(response), response, -1.)
        _, peak, _, loc = cv2.minMaxLoc(response.astype(np.float32))
        independent = allowed & ((xx-loc[0])**2+(yy-loc[1])**2 > 25)
        second = float(response[independent].max()) if np.any(independent) else 1.
        margin = float(peak-second)
        metrics = {"peak": float(peak), "second_peak": second, "margin": margin}
        if peak < .80 or margin < .12:
            return None, {**metrics, "reason": "peak_or_uniqueness"}
        measured = (float(loc[0]+x0+r+self._origin[0]),
                    float(loc[1]+y0+r+self._origin[1]))
        return measured, metrics

    def _patch_flow(self, track, gray):
        """仅相邻实际支持源可参考；旧中心只限定搜索，不作当前测量。"""
        previous = self._core(self._gray, track.center)
        center, forward = self._patch_peak(previous, gray, track.center)
        if center is None:
            return None, {"forward": forward}
        current = self._core(gray, center)
        if current is None or float(current.std()) < 5. or not self._plausible(center):
            return None, {"reason": "current_texture_or_bounds", "forward": forward}
        back, reverse = self._patch_peak(current, self._gray, center)
        if back is None:
            return None, {"forward": forward, "reverse": reverse}
        fb = math.dist(back, track.center)
        step = math.dist(center, track.center)
        metrics = {"forward": forward, "reverse": reverse, "fb_max_px": fb, "step_px": step}
        if fb > self.FB_LIMIT or step > self.MAX_STEP:
            return None, {**metrics, "reason": "reverse_or_step"}
        return (center, {"kind": "patch", **metrics}), metrics

    @staticmethod
    def _plausible(center):
        map_center, radius = minimap_icon_geometry(1920, 1080)
        return all(math.isfinite(v) for v in center) and 9. <= math.dist(center, map_center) <= radius+5.

    def _candidates(self, specials, eggs):
        candidates = []
        rejected = 0
        # 超长候选列表只做有界前缀处理；明确记录截断，不能扩大 LK 预算。
        for label, values in (("special", specials), ("egg", eggs)):
            rejected += max(0, len(values)-64)
            for original in values[:64]:
                try:
                    center = tuple(map(float, original.center if label == "special" else original[0]))
                    if len(center) != 2 or not self._plausible(center):
                        raise ValueError
                    if label == "special":
                        confidence = float(original.confidence)
                        if not math.isfinite(confidence) or not 0. <= confidence <= 1.:
                            raise ValueError
                        bbox = getattr(original, "bbox", None)
                        if bbox is not None and (len(bbox) != 4 or not all(math.isfinite(float(v)) for v in bbox)
                                                 or bbox[2] <= 0 or bbox[3] <= 0):
                            raise ValueError
                    else:
                        area, gold = float(original[1]), float(original[2])
                        if not all(math.isfinite(v) and v >= 0 for v in (area, gold)):
                            raise ValueError
                        original = (center, area, gold)
                except (TypeError, ValueError, AttributeError, IndexError, OverflowError):
                    rejected += 1
                    continue
                candidates.append((label, center, original))
        # 同类近邻及异类冲突一律拒绝双方；不依靠输入顺序或置信度选赢家。
        ambiguous = {i for i, item in enumerate(candidates) for j, other in enumerate(candidates)
                     if i != j and math.dist(item[1], other[1]) <= self.NEIGHBOR_GATE}
        return [c for i, c in enumerate(candidates) if i not in ambiguous], candidates, ambiguous, rejected

    @staticmethod
    def _entry(track, frame_id, stamp, support, status):
        return {"track_id": track.track_id, "label": track.label, "status": status,
                "class_confirmed": track.confirmed, "flow_supported": support["kind"] == "lk",
                "patch_supported": support["kind"] == "patch",
                "image_supported": support["kind"] in ("strict", "lk", "patch"),
                "identity_retained": track.dormant, "weak_only": not track.strong_witness,
                "witness_strength": "strong" if track.strong_witness else "weak",
                "measurement_frame_id": track.source_history[-1]["frame_id"],
                "measurement_captured_at": track.source_history[-1]["captured_at"],
                "frame_id": frame_id, "captured_at": stamp, "center": list(track.center),
                "witness_frame_id": track.witness_frame_id,
                "witness_captured_at": track.witness_captured_at,
                "source_history": [{**v, "center": list(v["center"])} for v in track.source_history],
                "support": dict(support)}

    def update(self, frame, *, frame_id: str, captured_at: float, context: tuple,
               specials: list, eggs: list) -> TrackingResult:
        """用源 ID/时间去重及拒绝倒退；实时 stale 由生产 Journal 在调用前把关。"""
        if not isinstance(context, tuple):
            raise TypeError("context 必须是 tuple")
        changed = self._context is not None and context != self._context
        if changed:
            self.reset()
        self._context = context
        diagnostics = {"version": VERSION, "accepted": False, "context_reset": changed, "pending": [], "lost": [],
                       "active_tracks": 0, "lk_tracks": 0, "patch_tracks": 0,
                       "dormant": [], "flow_attempts": [], "rejected_candidates": 0,
                       "ambiguous_candidates": 0, "budget_dropped": 0}
        result = TrackingResult([], [], {"special": [], "egg": []}, diagnostics)
        try:
            stamp = float(captured_at)
        except (TypeError, ValueError, OverflowError):
            diagnostics["reason"] = "invalid_source"
            return result
        if not isinstance(frame_id, str) or not frame_id or not math.isfinite(stamp):
            diagnostics["reason"] = "invalid_source"
            return result
        if frame_id in self._seen_ids or (self._last_stamp is not None and stamp <= self._last_stamp):
            diagnostics["reason"] = "duplicate_or_reversed_source"
            return result
        if not isinstance(frame, np.ndarray) or frame.shape != (1080, 1920, 3) or frame.dtype != np.uint8:
            diagnostics["reason"] = "invalid_frame"
            # 无图像支持不允许旧轨迹越过本次源时间继续。
            for track in self._tracks:
                entry = self._entry(track, frame_id, stamp, {"kind": "none"}, "lost")
                entry["reason"] = "invalid_frame"
                diagnostics["lost"].append(entry)
            self._tracks = []
            self._gray = None
            self._last_stamp = stamp
            self._seen_ids.append(frame_id)
            return result
        map_center, _ = minimap_icon_geometry(1920, 1080)
        x, y = (math.floor(v-self.ROI_SIZE/2) for v in map_center)
        self._origin = (x, y)
        gray = cv2.cvtColor(frame[y:y+self.ROI_SIZE, x:x+self.ROI_SIZE], cv2.COLOR_BGR2GRAY)
        diagnostics.update(accepted=True, reason="ok", roi_xywh=[x, y, self.ROI_SIZE, self.ROI_SIZE])
        candidates, all_candidates, ambiguous, rejected = self._candidates(specials, eggs)
        diagnostics["rejected_candidates"] = rejected
        diagnostics["ambiguous_candidates"] = len(ambiguous)
        flows, lost = {}, {}
        for track in self._tracks:
            if stamp-track.witness_captured_at > self.WITNESS_TTL:
                lost[track.track_id] = "witness_expired"
            elif not track.strong_witness:
                lost[track.track_id] = "weak_requires_strict"
            elif track.dormant:
                lost[track.track_id] = "dormant_requires_strict"
            elif self._last_stamp is None or stamp-self._last_stamp > self.MAX_SOURCE_GAP:
                lost[track.track_id] = "source_gap"
            else:
                diagnostics["lk_tracks"] += 1
                flow = self._flow(track, gray) if self._gray is not None else None
                attempt = {"track_id": track.track_id, "lk_supported": flow is not None}
                if flow is None and self._gray is not None:
                    diagnostics["patch_tracks"] += 1
                    flow, patch_metrics = self._patch_flow(track, gray)
                    attempt["patch"] = patch_metrics
                    attempt["patch_supported"] = flow is not None
                diagnostics["flow_attempts"].append(attempt)
                if flow is None:
                    lost[track.track_id] = "no_current_image_support"
                else:
                    flows[track.track_id] = flow
        # 严格候选是独立的当前测量；三秒内可在无光流时唯一重获原身份。
        # 不用 dormant 保存的旧图继续 LK，也不靠旧中心冒充当前测量。
        for track in self._tracks:
            if lost.get(track.track_id) not in ("no_current_image_support", "source_gap",
                                               "dormant_requires_strict", "weak_requires_strict"):
                continue
            nearby = [c for c in candidates if math.dist(track.center, c[1]) <= self.ASSOCIATION_GATE]
            if len(nearby) != 1 or nearby[0][0] != track.label:
                continue
            candidate = nearby[0]
            if sum(math.dist(t.center, candidate[1]) <= self.ASSOCIATION_GATE
                   for t in self._tracks) != 1:
                continue
            if any(math.dist(candidate[1], c[1]) <= self.NEIGHBOR_GATE
                   and (i in ambiguous or c[0] != track.label)
                   for i, c in enumerate(all_candidates)):
                continue
            flows[track.track_id] = (candidate[1], {"kind": "strict", "association": "strict"})
            del lost[track.track_id]
        # 两条轨迹核心靠近，或光流落向任意冲突候选，都不能串轨续票。
        for track in self._tracks:
            flow = flows.get(track.track_id)
            if flow is None:
                if lost.get(track.track_id) != "witness_expired" and any(
                        math.dist(track.center, c[1]) <= self.NEIGHBOR_GATE
                        and (i in ambiguous or c[0] != track.label)
                        for i, c in enumerate(all_candidates)):
                    lost[track.track_id] = "class_or_candidate_conflict"
                continue
            center = flow[0]
            if any(other.track_id != track.track_id and other.track_id in flows
                   and math.dist(center, flows[other.track_id][0]) <= self.NEIGHBOR_GATE
                   for other in self._tracks):
                lost[track.track_id] = "neighbor_ambiguity"
            if any(math.dist(center, c[1]) <= self.NEIGHBOR_GATE
                   and (i in ambiguous or c[0] != track.label)
                   for i, c in enumerate(all_candidates)):
                lost[track.track_id] = "class_or_candidate_conflict"
        # 关联必须双向唯一；禁止最近邻贪心把一个候选分配给两条轨迹。
        links = {tid: [i for i, c in enumerate(candidates)
                       if math.dist(center, c[1]) <= self.ASSOCIATION_GATE]
                 for tid, (center, _) in flows.items() if tid not in lost}
        for tid, indices in links.items():
            if len(indices) > 1 or any(sum(i in v for v in links.values()) > 1 for i in indices):
                lost[tid] = "association_ambiguity"
        active, used, blocked = [], set(), set()
        for track in self._tracks:
            tid = track.track_id
            if tid in lost:
                entry = self._entry(track, frame_id, stamp, {"kind": "none"}, "lost")
                entry["reason"] = lost[tid]
                if lost[tid] in ("no_current_image_support", "source_gap", "dormant_requires_strict",
                                 "weak_requires_strict"):
                    track.dormant, track.points = True, None
                    active.append(track)
                    entry["identity_retained"] = True
                    diagnostics["dormant"].append(entry)
                diagnostics["lost"].append(entry)
                # 歧义附近的严格候选本帧也不建立任意新身份。
                if "ambiguity" in lost[tid] or "conflict" in lost[tid]:
                    old_center = flows[tid][0] if tid in flows else track.center
                    blocked.update(i for i, c in enumerate(candidates)
                                   if math.dist(c[1], old_center) <= self.NEIGHBOR_GATE)
                continue
            center, support = flows[tid]
            indices = links[tid]
            if indices:
                i = indices[0]
                used.add(i)
                label, center, observation = candidates[i]
                strong = label == "egg" or getattr(observation, "mode", "clear") == "clear"
                if strong or not track.strong_witness:
                    track.witness_frame_id, track.witness_captured_at = frame_id, stamp
                track.strong_witness = track.strong_witness or strong
                support = ({"kind": "strict", "association": support["kind"],
                            "image_support": support}
                           if support["kind"] in ("lk", "patch") else support)
            else:
                observation = (self._special(center, track.observation, tracked=True)
                               if track.label == "special" else (center, *track.observation[1:]))
            track.center, track.observation = center, observation
            track.dormant = False
            track.confirmed = True
            self._record(track, frame_id, stamp, support)
            track.points = self._corners(gray, center, observation)
            active.append(track)
            output = observation
            if track.label == "special" and not isinstance(output, IconObservation):
                output = self._special(center, output, tracked=False)
            (result.specials if track.label == "special" else result.eggs).append(output)
            result.evidence[track.label].append(self._entry(
                track, frame_id, stamp, support,
                "flow_supported" if support["kind"] in ("lk", "patch") else "class_confirmed"))
        for i, (label, center, observation) in enumerate(candidates):
            if i in used or i in blocked:
                continue
            if any(math.dist(center, other.center) <= self.NEIGHBOR_GATE for other in active):
                diagnostics["ambiguous_candidates"] += 1
                continue
            if len(active) >= self.MAX_TRACKS:
                diagnostics["budget_dropped"] += 1
                continue
            track = _Track(self._next_id, label, center, observation,
                           self._corners(gray, center, observation), frame_id, stamp)
            track.strong_witness = label == "egg" or getattr(observation, "mode", "clear") == "clear"
            self._next_id += 1
            self._record(track, frame_id, stamp, {"kind": "strict"})
            active.append(track)
            diagnostics["pending"].append(self._entry(track, frame_id, stamp, {"kind": "strict"}, "pending"))
        self._tracks, self._gray = active, gray
        self._last_stamp, self._last_frame_id = stamp, frame_id
        self._seen_ids.append(frame_id)
        diagnostics["active_tracks"] = len(active)
        diagnostics["stored_corners"] = sum(0 if t.points is None else len(t.points) for t in active)
        return result

    def _record(self, track, frame_id, stamp, support):
        track.source_history.append({"frame_id": frame_id, "captured_at": stamp,
                                     "center": list(track.center), "kind": support["kind"]})
        track.source_history[:] = track.source_history[-self.HISTORY_LIMIT:]
