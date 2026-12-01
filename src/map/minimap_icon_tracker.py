"""小地图特殊奇波候选的多帧跟踪：k-of-n 确认 + 位姿补偿关联 + 方位线历史。

只做“同一个图标在连续帧里是不是同一个、够不够可信”，不做世界坐标。确认后的命中
才交给 ``SpecialKiboSightings``；每条轨迹保留 (时间, 方位, 像素偏移, 位姿) 历史，
供以后用多帧方位线交会估计大致位置（贴边图标没有距离，只有方位）。

确认规则（召回优先，特殊奇波是核心目标）：
- ``occluded`` 模式（白核+暖环+紫残迹，最容易被圈边水波/光晕骗到）需要
  ``OCCLUDED_CONFIRM_HITS`` 次命中且落在 ``CONFIRM_WINDOW_SECONDS`` 内；
- 其他模式（``clear`` 紫体+底座、8x8 模板）单帧即确认；
- 同帧世界 3D 浮标确认（``world_confirmed``）直接确认。
未确认就过期的轨迹不会进 sightings，但会作为候选快照留档，供人工复查。

小地图北向朝上（与 ``project_minimap_icon`` 的 north_up 假设一致）：玩家世界位移
(dX, dY) 使图标像素偏移变化 (-dX, +dY)·px_per_unit。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.image.minimap_special_icon import minimap_icon_edge_clamped

#: occluded 候选两次命中必须落在该时间窗内（采样间隔 0.35s，呼吸闪烁周期内可见多帧）。
CONFIRM_WINDOW_SECONDS = 3.
#: occluded 候选所需命中次数。
OCCLUDED_CONFIRM_HITS = 2
#: 轨迹最后一次命中后超过该时长即结束。
TRACK_TIMEOUT_SECONDS = 4.
#: 内部（非贴边）图标：位姿补偿后预测位置与观测的最大像素距离（1080p）。
GATE_PX = 12.
#: 位姿不可用时放宽的像素门限（1080p）。
GATE_PX_NO_POSE = 16.
#: 贴边图标只有方位：允许的方位差（度）。
GATE_BEARING_DEG = 12.
#: 每条轨迹保留的方位线历史上限（保留最早和最近的，基线越长交会越准）。
HISTORY_LIMIT = 48


def _angle(a, b):
    return abs((a - b + 180) % 360 - 180)


def _finite_pose(pose):
    try:
        x, y = map(float, pose)
    except (TypeError, ValueError):
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


@dataclass
class IconTrack:
    track_id: int
    first_seen: float
    last_seen: float
    hits: list = field(default_factory=list)      # 命中时间戳
    modes: set = field(default_factory=set)
    confirmed: bool = False
    last_offset: tuple = (0., 0.)
    last_edge: bool = False
    last_bearing: float = 0.
    last_pose: tuple | None = None
    history: list = field(default_factory=list)

    def summary(self):
        return {"track_id": self.track_id, "hits": len(self.hits), "confirmed": self.confirmed,
                "modes": sorted(self.modes), "first_seen": self.first_seen, "last_seen": self.last_seen}


@dataclass(frozen=True)
class TrackerUpdate:
    confirmed: list        # [(icon, track)]：本帧应交给 sightings 的命中
    pending: list          # [(icon, track)]：本帧命中但尚未确认
    started: list          # 本帧新开的轨迹
    expired: list          # 本帧结束且从未确认的轨迹


class MinimapIconTracker:
    def __init__(self, *, map_center, pixel_radius, radius_m, units_per_meter):
        self.map_center = tuple(map(float, map_center))
        self.px_per_unit = float(pixel_radius) / (float(radius_m) * float(units_per_meter))
        self.units = float(units_per_meter)
        self.tracks: list[IconTrack] = []
        self._next_id = 1
        self._scale = 1.

    def _predict(self, track, pose):
        pose = _finite_pose(pose)
        if pose is None or track.last_pose is None:
            return track.last_offset, False
        dx = (pose[0] - track.last_pose[0]) * self.px_per_unit
        dy = (pose[1] - track.last_pose[1]) * self.px_per_unit
        return (track.last_offset[0] - dx, track.last_offset[1] + dy), True

    def _offset(self, icon):
        """像素偏移/贴边一律由 center 和小地图几何算，不依赖各检测器各自的字段。"""
        cx, cy = map(float, icon.center)
        ox, oy = cx - self.map_center[0], cy - self.map_center[1]
        edge = bool(getattr(icon, "edge_clamped", False)
                    or minimap_icon_edge_clamped((ox, oy), scale=self._scale))
        return ox, oy, math.degrees(math.atan2(ox, -oy)) % 360, edge

    def _cost(self, track, icon, pose, scale):
        ox, oy, bearing, edge = self._offset(icon)
        if edge or track.last_edge:
            # 贴边图标被画在圈边，距离未知：只比方位，位姿补偿无从做起。
            error = _angle(bearing, track.last_bearing)
            return error / GATE_BEARING_DEG if error <= GATE_BEARING_DEG else None
        predicted, compensated = self._predict(track, pose)
        gate = (GATE_PX if compensated else GATE_PX_NO_POSE) * scale
        error = math.dist(predicted, (ox, oy))
        return error / gate if error <= gate else None

    def update(self, icons, *, frame_height, pose=None, timestamp, world_confirmed=False,
               pose_error=None, pose_verified=False):
        """``pose`` 只用于关联补偿（可以是未验证估计）；``world_confirmed`` 由调用方
        只在本帧恰好一个候选、且世界 3D 浮标恰好一个时传 True。"""
        scale = self._scale = frame_height / 1080.
        now = float(timestamp)
        expired = [t for t in self.tracks if now - t.last_seen > TRACK_TIMEOUT_SECONDS]
        self.tracks = [t for t in self.tracks if t not in expired]
        expired = [t for t in expired if not t.confirmed]
        pairs = []
        for i, icon in enumerate(icons):
            for track in self.tracks:
                cost = self._cost(track, icon, pose, scale)
                if cost is not None:
                    pairs.append((cost, i, track.track_id, track))
        assigned, used = {}, set()
        for cost, i, track_id, track in sorted(pairs, key=lambda p: (p[0], p[1], p[2])):
            if i in assigned or track_id in used:
                continue
            assigned[i] = track
            used.add(track_id)
        confirmed, pending, started = [], [], []
        for i, icon in enumerate(icons):
            track = assigned.get(i)
            if track is None:
                track = IconTrack(self._next_id, now, now)
                self._next_id += 1
                self.tracks.append(track)
                started.append(track)
            self._record(track, icon, pose, now, pose_error, pose_verified)
            if not track.confirmed:
                recent = [stamp for stamp in track.hits if now - stamp <= CONFIRM_WINDOW_SECONDS]
                # 只要出现过一次非 occluded 证据（紫体+底座 / 模板）就算确认。
                track.confirmed = bool(world_confirmed or track.modes != {"occluded"}
                                       or len(recent) >= OCCLUDED_CONFIRM_HITS)
            (confirmed if track.confirmed else pending).append((icon, track))
        return TrackerUpdate(confirmed, pending, started, expired)

    def _record(self, track, icon, pose, now, pose_error=None, pose_verified=False):
        ox, oy, bearing, edge = self._offset(icon)
        track.hits.append(now)
        track.hits = track.hits[-16:]
        track.last_seen = now
        track.modes.add(str(getattr(icon, "mode", "unknown")))
        track.last_offset, track.last_edge, track.last_bearing = (ox, oy), edge, bearing
        pose = _finite_pose(pose)
        track.last_pose = pose
        error = float(pose_error) if pose_error is not None and math.isfinite(float(pose_error)) else None
        # sightings.json 用 allow_nan=False 落盘：历史里不能出现 NaN/inf。
        track.history.append({"t": now, "bearing_deg": round(bearing, 2) if math.isfinite(bearing) else None,
            "pixel_offset": [round(ox, 2), round(oy, 2)], "edge_clamped": edge,
            # 图上半径换成米；贴边时它只是“至少这么远”，不是距离。
            "apparent_m": round(math.hypot(ox, oy) / self.px_per_unit / self.units, 2),
            "mode": str(getattr(icon, "mode", "unknown")),
            "player_pose": list(pose) if pose is not None else None,
            "player_pose_uncertainty_units": error,
            "player_pose_verified": bool(pose is not None and pose_verified)})
        if len(track.history) > HISTORY_LIMIT:
            # 保留最早一半和最近一半：交会需要长基线。
            half = HISTORY_LIMIT // 2
            track.history = track.history[:half] + track.history[-half:]
