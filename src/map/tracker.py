"""图标观测 → 世界坐标；跨帧去重与确认。

两部分职责分开：

1. :func:`project_minimap_icon` / :func:`icon_offset_to_world` —— 两类图标共用
   保守的 45m 近中心门禁及玩家位姿质量门禁，再换算世界坐标。边缘图标只有
   方位；50m 出现、远离约 180m 消失的显示滞回不构成距离证据。
2. :class:`KiboTracker` —— 去重与确认。同一次经过会连续多帧看到同一只奇波，
   而且可能反复经过同一区域；因此按**世界距离聚类**合并观测，达到最少观测次数
   后标记为「已确认」，供任务逐条落定。

为什么按世界距离而不是像素聚类：像素偏移随玩家移动而变，同一只奇波在相邻帧的
像素位置完全不同；只有换算到世界坐标后，同一目标才会稳定地落在同一个簇里。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.map.map_data import DEFAULT_MINIMAP_RADIUS_M, MinimapSpec
from src.map.registration import DEFAULT_CONFIDENCE_THRESHOLD, PlayerPose

# Both special-kibo and egg glyphs share display hysteresis. These distances are
# NOT a range measurement: only the near-centre disc can project. 45m stays below
# the ~47.3m rim-clamp detection threshold, so an unclamped 48m icon can never be
# confused with a clamped 52m one: everything past 45m is bearing/sensing only.
ICON_TRUSTED_RADIUS_M = 45.0
ICON_MAX_POSE_ERROR_M = 10.0
ICON_DISCOVER_M = 50.0
ICON_PERSISTENCE_M = 180.0
ICON_COORDINATE_POLICY_VERSION = 1


@dataclass(frozen=True)
class MinimapIconProjection:
    """Current-frame evidence; a sensed glyph deliberately has no position."""

    position: tuple[float, float] | None
    uncertainty_units: float | None
    apparent_distance_m: float | None
    coordinate_status: str
    reason: str
    player_pose: tuple[float, float] | None
    pose_error: float | None
    pose_usable: bool
    edge_clamped: bool

    @property
    def coordinate_eligible(self) -> bool:
        return self.position is not None


def project_minimap_icon(
    pixel_offset: tuple[float, float],
    *,
    pixel_radius: float,
    radius_m: float = DEFAULT_MINIMAP_RADIUS_M,
    units_per_meter: float = 1.0,
    pose: tuple[float, float] | None = None,
    pose_error: float = 0.0,
    pose_verified: bool = False,
    edge_clamped: bool = False,
    rotate_with_player: bool = False,
    heading_deg: float | None = None,
) -> MinimapIconProjection:
    """Project only <=45m, unclamped icons with a usable measured player pose.

    ``pose_verified`` must mean a fresh, independently measured player position
    (e.g. trusted map registration), never dead reckoning or another edge icon.
    The caller owns capture timestamps/freshness. ``pose_error`` is in world
    units and must be finite, nonnegative and <=10m. The apparent icon radius is
    gate metadata, NOT a range for sensed/edge observations. Coordinates retain
    the historical uncalibrated scale uncertainty; they are not creature proof.
    """
    pixel_radius, radius_m, units = map(float, (pixel_radius, radius_m, units_per_meter))
    if not all(math.isfinite(v) and v > 0 for v in (pixel_radius, radius_m, units)):
        raise ValueError("小地图半径和每米世界单位必须是正的有限数值")
    try:
        origin = tuple(map(float, pose)) if pose is not None else None
        if origin is not None and (len(origin) != 2 or not all(map(math.isfinite, origin))):
            origin = None
    except (TypeError, ValueError, OverflowError):
        origin = None
    try:
        error = float(pose_error)
        if not math.isfinite(error) or error < 0:
            error = None
    except (TypeError, ValueError, OverflowError):
        error = None
    usable = (origin is not None and bool(pose_verified) and error is not None
              and error <= ICON_MAX_POSE_ERROR_M * units)
    apparent = None
    try:
        ox, oy = map(float, pixel_offset)
        if math.isfinite(ox) and math.isfinite(oy):
            apparent = math.hypot(ox, oy) / pixel_radius * radius_m
            if not math.isfinite(apparent):
                apparent = None
    except (TypeError, ValueError, OverflowError):
        pass
    status = "edge_bearing_only" if edge_clamped else "sensed_only"
    if apparent is None:
        reason = "invalid_pixel_offset"
    elif edge_clamped:
        reason = "edge_clamped"
    elif apparent > ICON_TRUSTED_RADIUS_M:
        reason = "outside_trusted_radius"
    elif origin is None:
        reason = "pose_unavailable"
    elif not pose_verified:
        reason = "pose_unverified"
    elif not usable:
        reason = "pose_uncertain"
    else:
        right = ox / pixel_radius * radius_m * units
        forward = -oy / pixel_radius * radius_m * units
        if rotate_with_player:
            try:
                heading = float(heading_deg)
            except (TypeError, ValueError, OverflowError):
                heading = math.nan
            if not math.isfinite(heading):
                return MinimapIconProjection(None, None, apparent, status,
                    "heading_unavailable", origin, error, usable, bool(edge_clamped))
            angle = math.radians(heading)
            dx = forward * math.cos(angle) + right * math.sin(angle)
            dy = forward * math.sin(angle) - right * math.cos(angle)
        else:
            dx, dy = right, forward
        position = (origin[0] + dx, origin[1] + dy)
        uncertainty = error + (15.0 + apparent * .35) * units
        if all(math.isfinite(v) for v in (*position, uncertainty)):
            return MinimapIconProjection(position, uncertainty, apparent,
                "near_center_anchor", "trusted_near_center", origin, error, True, False)
        reason = "nonfinite_projection"
    return MinimapIconProjection(None, None, apparent, status, reason,
        origin, error, usable, bool(edge_clamped))

#: 默认聚类半径（米）。同一只奇波的多帧观测应落在此半径内。
DEFAULT_CLUSTER_RADIUS_M = 30.0

#: 默认确认所需最少观测次数（过滤单帧误检）。
DEFAULT_MIN_OBSERVATIONS = 2


@dataclass(frozen=True)
class KiboObservation:
    """一次图标观测换算到世界坐标后的结果。"""

    x: float
    y: float
    confidence: float = 1.0
    timestamp: float = 0.0
    source: str = ""

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class KiboRecord:
    """一只（推定）特殊奇波的聚合记录。"""

    record_id: int
    x: float
    y: float
    observations: int = 1
    confidence: float = 1.0
    first_seen: float = 0.0
    last_seen: float = 0.0
    confirmed: bool = False
    sources: set[str] = field(default_factory=set)

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)

    def distance_to(self, other: tuple[float, float]) -> float:
        return math.hypot(self.x - other[0], self.y - other[1])

    def to_dict(self) -> dict:
        return {
            "id": self.record_id,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "observations": self.observations,
            "confidence": round(self.confidence, 3),
            "confirmed": self.confirmed,
            "first_seen": round(self.first_seen, 3),
            "last_seen": round(self.last_seen, 3),
            "sources": sorted(self.sources),
        }


def icon_offset_to_world(
    pose: PlayerPose,
    offset_x_px: float,
    offset_y_px: float,
    pixel_radius: float,
    spec: MinimapSpec,
    *,
    units_per_meter: float = 1.0,
    pose_error: float = 0.0,
    pose_verified: bool | None = None,
    edge_clamped: bool = False,
) -> tuple[float, float] | None:
    """Compatibility entry point using the SAME near-centre rule as both stores.

    A rejected observation returns None and MUST NOT enter KiboTracker. Legacy
    PlayerPose callers require valid registration and finite confidence >= the
    registrar's default threshold; other callers explicitly supply freshness /
    quality via ``pose_verified``. World-map units may differ from metres.
    """
    if pose_verified is None:
        try:
            confidence = float(getattr(pose, "confidence", math.nan))
        except (TypeError, ValueError, OverflowError):
            confidence = math.nan
        pose_verified = (bool(getattr(pose, "valid", False)) and math.isfinite(confidence)
                         and confidence >= DEFAULT_CONFIDENCE_THRESHOLD)
    origin = None if pose is None else (pose.x, pose.y)
    return project_minimap_icon((offset_x_px, offset_y_px), pixel_radius=pixel_radius,
        radius_m=spec.radius_m, units_per_meter=units_per_meter, pose=origin,
        pose_error=pose_error, pose_verified=pose_verified, edge_clamped=edge_clamped,
        rotate_with_player=spec.rotate_with_player,
        heading_deg=getattr(pose, "heading_deg", None)).position


class KiboTracker:
    """跨帧聚合与去重特殊奇波观测。"""

    def __init__(
        self,
        cluster_radius_m: float = DEFAULT_CLUSTER_RADIUS_M,
        min_observations: int = DEFAULT_MIN_OBSERVATIONS,
    ):
        if cluster_radius_m <= 0:
            raise ValueError(f"cluster_radius_m 必须为正，得到 {cluster_radius_m}")
        self.cluster_radius_m = float(cluster_radius_m)
        self.min_observations = max(1, int(min_observations))
        self._records: list[KiboRecord] = []
        self._next_id = 1

    # ── 观测 ──────────────────────────────────────────────

    def observe(self, observation: KiboObservation) -> KiboRecord:
        """记录一次观测，返回被合并或新建的记录。"""
        target = (observation.x, observation.y)
        record = self._nearest(target)
        if record is None:
            record = KiboRecord(
                record_id=self._next_id,
                x=observation.x,
                y=observation.y,
                observations=1,
                confidence=observation.confidence,
                first_seen=observation.timestamp,
                last_seen=observation.timestamp,
                sources={observation.source} if observation.source else set(),
            )
            self._next_id += 1
            self._records.append(record)
            if record.observations >= self.min_observations:
                record.confirmed = True
            return record

        # 累计平均：观测越多，单帧误差影响越小
        count = record.observations
        record.x = (record.x * count + observation.x) / (count + 1)
        record.y = (record.y * count + observation.y) / (count + 1)
        record.observations = count + 1
        record.confidence = max(record.confidence, observation.confidence)
        record.last_seen = max(record.last_seen, observation.timestamp)
        if observation.source:
            record.sources.add(observation.source)
        if record.observations >= self.min_observations:
            record.confirmed = True
        return record

    def _nearest(self, target: tuple[float, float]) -> KiboRecord | None:
        best = None
        best_distance = self.cluster_radius_m
        for record in self._records:
            distance = record.distance_to(target)
            if distance <= best_distance:
                best_distance = distance
                best = record
        return best

    # ── 查询 ──────────────────────────────────────────────

    def records(self, confirmed_only: bool = False) -> list[KiboRecord]:
        """返回记录列表，可按「已确认」过滤。"""
        if confirmed_only:
            return [record for record in self._records if record.confirmed]
        return list(self._records)

    def clear(self) -> None:
        """清空全部记录。"""
        self._records = []
        self._next_id = 1

    def __len__(self) -> int:
        return len(self._records)

    def to_dict(self) -> dict:
        """导出为可序列化结构（供任务写出坐标清单）。"""
        return {
            "cluster_radius_m": self.cluster_radius_m,
            "min_observations": self.min_observations,
            "total": len(self._records),
            "confirmed": len([r for r in self._records if r.confirmed]),
            "points": [record.to_dict() for record in self._records],
        }


__all__ = [
    "DEFAULT_CLUSTER_RADIUS_M",
    "DEFAULT_MIN_OBSERVATIONS",
    "ICON_TRUSTED_RADIUS_M",
    "ICON_MAX_POSE_ERROR_M",
    "ICON_DISCOVER_M",
    "ICON_PERSISTENCE_M",
    "ICON_COORDINATE_POLICY_VERSION",
    "MinimapIconProjection",
    "project_minimap_icon",
    "KiboObservation",
    "KiboRecord",
    "KiboTracker",
    "icon_offset_to_world",
]
