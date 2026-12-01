"""独立离线时间证据累积；不接收 tracker mode，不访问历史日志或输入服务。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from .baseline import MatchCalibration

MAX_CONFIRMATION_FRAMES = 128
MAX_SOURCE_FRAMES = 10_000


@dataclass(frozen=True)
class TemporalPolicy:
    """时间和分数门槛全部显式传入；不以本批同一遭遇帧推定生产精度。"""

    calibration: MatchCalibration
    min_unique_frames: int
    max_gap_seconds: float
    association_radius_pixels: float

    def __post_init__(self):
        if not isinstance(self.calibration, MatchCalibration):
            raise ValueError("时间确认需要显式 MatchCalibration")
        if (isinstance(self.min_unique_frames, bool) or not isinstance(self.min_unique_frames, int)
                or not 2 <= self.min_unique_frames <= MAX_CONFIRMATION_FRAMES):
            raise ValueError(f"确认所需不同源帧数必须在 2..{MAX_CONFIRMATION_FRAMES}")
        for value in (self.max_gap_seconds, self.association_radius_pixels):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("时间间隔和关联半径必须是有限正数")


class TemporalConfirmer:
    """单候选的保守确认器；多个独立标记/相互矛盾标签时报告 conflict。

    一个 source_frame_id 在同一 route_epoch 只使用一次。调用方必须提供真实
    源帧标识/时间戳；重复送帧不能增加计数。不可见/不明帧不投正票或负票，
    但客观时间间隔仍会使旧证据失效。没有 tracker.mode 快捷确认入口。
    仅保存最近 min_unique_frames 个正证据；同路线源帧预算达到 10000 时
    清空当前证据并停止确认，直到显式 reset 或 epoch 变化。绝不淘汰旧 ID
    后将重复帧当作新证据；预算耗尽优先于重复帧/可见性等单帧结果。
    """

    def __init__(self, policy: TemporalPolicy):
        self.policy = policy
        self._epoch: str | int | None = None
        self._seen: set[str] = set()
        self._last_timestamp: float | None = None
        self._clear_evidence()

    def _clear_evidence(self):
        self._label: str | None = None
        self._center: tuple[float, float] | None = None
        self._frames: list[str] = []
        self._last_positive_at: float | None = None

    def reset(self):
        self._epoch = None
        self._seen.clear()
        self._last_timestamp = None
        self._clear_evidence()

    def update(
        self, candidates: Iterable[dict], *, source_frame_id: str, timestamp: float,
        route_epoch: str | int, visibility: str = "visible",
    ) -> dict:
        if not isinstance(source_frame_id, str) or not source_frame_id.strip():
            raise ValueError("source_frame_id 必须明确标识源帧")
        if isinstance(route_epoch, bool) or not isinstance(route_epoch, (str, int)) or route_epoch == "":
            raise ValueError("route_epoch 必须是非空字符串或整数")
        if isinstance(timestamp, bool) or not math.isfinite(timestamp):
            raise ValueError("timestamp 必须是有限源帧时间")
        if visibility not in ("visible", "unknown", "hidden"):
            raise ValueError("visibility 只允许 visible/unknown/hidden")
        epoch_changed = self._epoch != route_epoch
        if epoch_changed:
            self.reset()
            self._epoch = route_epoch

        def result(status, reason, candidate=None):
            return {
                "status": status, "reason": reason, "unique_frames": len(self._frames),
                "evidence_frame_ids": list(self._frames), "source_frame_id": source_frame_id,
                "timestamp": float(timestamp), "route_epoch": route_epoch,
                "label": self._label, "center": list(self._center) if self._center else None,
                "candidate": dict(candidate) if candidate is not None else None,
                "calibration_id": self.policy.calibration.calibration_id,
                "coordinate_space": "input_roi_pixels",
            }

        if len(self._seen) < MAX_SOURCE_FRAMES:
            if source_frame_id in self._seen:
                return result("unknown", "duplicate_source_frame")
            self._seen.add(source_frame_id)
        if len(self._seen) >= MAX_SOURCE_FRAMES:
            self._clear_evidence()
            return result("unknown", "source_budget_exhausted")
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            # 乱序帧不倒退状态，也不算新证据。
            return result("unknown", "non_increasing_source_timestamp")
        self._last_timestamp = timestamp
        gap = (self._last_positive_at is not None
               and timestamp - self._last_positive_at > self.policy.max_gap_seconds)
        if gap:
            self._clear_evidence()
        if visibility != "visible":
            return result("unknown", "visibility_unknown_after_gap" if gap else "visibility_unknown")
        qualified = []
        for candidate in candidates:
            if not isinstance(candidate, dict) or not self.policy.calibration.accepts(candidate):
                continue
            if candidate.get("coordinate_space") != "input_roi_pixels":
                continue
            if not isinstance(candidate.get("label"), str) or not candidate["label"]:
                continue
            center = candidate.get("center")
            if (not isinstance(center, (tuple, list)) or len(center) != 2
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in center)):
                continue
            qualified.append(candidate)
        if not qualified:
            self._clear_evidence()
            return result("no_candidate", "no_qualified_visible_evidence")
        qualified.sort(key=lambda item: -float(item["score"]))
        first = qualified[0]
        radius = self.policy.association_radius_pixels
        # 同位置同标签的多个模板可合并；不在两个标记之间按最高分任意选一个。
        if any(a["label"] != b["label"] or math.dist(a["center"], b["center"]) > radius
               for index, a in enumerate(qualified) for b in qualified[index + 1:]):
            self._clear_evidence()
            return result("conflict", "multiple_markers_or_labels")
        same_marker = (self._label == first["label"] and self._center is not None
                       and math.dist(first["center"], self._center) <= radius)
        if not same_marker:
            self._clear_evidence()
        self._label = first["label"]
        self._center = tuple(float(v) for v in first["center"])
        if len(self._frames) >= self.policy.min_unique_frames:
            self._frames.pop(0)
        self._frames.append(source_frame_id)
        self._last_positive_at = timestamp
        confirmed = len(self._frames) >= self.policy.min_unique_frames
        reason = ("independent_source_frames" if confirmed else
                  "route_epoch_reset" if epoch_changed else
                  "gap_reset" if gap else "accumulating" if same_marker else "new_marker")
        return result("confirmed" if confirmed else "candidate", reason, first)
