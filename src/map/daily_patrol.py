"""Short, daily spawn-point patrol core. No input, detector, or runtime config I/O.

All geometry is in map units (bwiki maps use 3.275 units/metre, as WASD).
Visited means the spawn location was within a conservatively bounded *executed*
scan, not that a creature or special icon was detected. Observations are never
joined automatically: teleports, loading, missing fixes and drift break paths.
The caller must attest actual continuous motion for an inferred segment; planned
endpoints or a speed prior alone are NOT valid evidence. Store is single-writer.
"""
from __future__ import annotations

import copy
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import quote

from src.map.geometry import point_in_polygon
from src.map.map_data import WorldMap
from src.map.planner import distance_to_path, nearest_neighbor_order

SCHEMA_VERSION = 1
ROUTE_CONFIG_VERSION = "daily-short-v1"
UNITS_PER_METER = 3.2768
SCAN_RADIUS_METERS = 45.0
DEFAULT_SCAN_RADIUS_UNITS = SCAN_RADIUS_METERS * UNITS_PER_METER
SPAWN_CATEGORIES = frozenset(("奇波", "奇波-完全体", "奇波-可星结"))
XY = tuple[float, float]
#: 游戏每日刷新：北京时间 04:00。与本机时区无关。
BEIJING = timezone(timedelta(hours=8))
DAILY_RESET_HOUR = 4


def kibo_day(now: float | None = None) -> date:
    """当前“游戏日”：北京时间 04:00 之前仍算前一天（与 viewer.kibo_cycle_start 同一边界）。"""
    moment = datetime.fromtimestamp(time.time() if now is None else now, BEIJING)
    return (moment - timedelta(hours=DAILY_RESET_HOUR)).date()


class PatrolError(ValueError):
    """Invalid data/evidence; callers must report, not silently reset progress."""


def _number(value, *, positive=False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PatrolError("需要有限数值")
    if value < 0 or (positive and value == 0):
        raise PatrolError("需要正数" if positive else "expected nonnegative number")
    return float(value)


def _xy(value) -> XY:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise PatrolError("需要地图单位坐标对")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise PatrolError("坐标无效")
    return float(value[0]), float(value[1])


def _text(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PatrolError("标识不能为空")
    return value


@dataclass(frozen=True)
class PatrolPoint:
    """Exact source position; co-located source identities remain separate IDs."""
    point_id: str
    position: XY
    source_id: str = ""
    category: str = ""
    z: float | None = None

    def __post_init__(self):
        _text(self.point_id)
        object.__setattr__(self, "position", _xy(self.position))
        if self.z is not None:
            try:
                zv = float(self.z)
                object.__setattr__(self, "z", zv if math.isfinite(zv) else None)
            except (TypeError, ValueError):
                object.__setattr__(self, "z", None)


@dataclass(frozen=True)
class PatrolCatalog:
    points: tuple[PatrolPoint, ...]
    excluded: tuple[dict, ...] = ()


@dataclass(frozen=True)
class ShortPatrol:
    teleport: dict | None
    selected_points: tuple[PatrolPoint, ...]
    waypoints: tuple[XY, ...]
    deferred_ids: tuple[str, ...] = ()



def map_identity(world_map: WorldMap) -> str:
    return world_map.source_path.stem if world_map.source_path else world_map.name


def _inside(position: XY, world_map: WorldMap) -> bool:
    # Authoritative outer stroke is excluded, not a drivable boundary lane.
    on_outer_edge = distance_to_path(position, [*world_map.boundary, world_map.boundary[0]]) <= 1e-8
    return not on_outer_edge and point_in_polygon(position, world_map.boundary) and not any(
        point_in_polygon(position, hole) for hole in world_map.holes)


def segment_allowed(a: XY, b: XY, world_map: WorldMap) -> bool:
    """Exact edge-intersection partition; rejects even narrow holes/concavities.

    Boundary containment is not terrain traversability. No speculative detours.
    Hole-edge and outer-boundary contact are rejected.
    """
    a, b = _xy(a), _xy(b)
    if not _inside(a, world_map) or not _inside(b, world_map):
        return False
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 == 0:
        return True
    cuts = {0.0, 1.0}
    for ring in [world_map.boundary, *world_map.holes]:
        for c, d in zip(ring, ring[1:] + ring[:1]):
            ex, ey = d[0] - c[0], d[1] - c[1]
            cx, cy = c[0] - a[0], c[1] - a[1]
            cross = dx * ey - dy * ex
            if abs(cross) > 1e-12:
                t = (cx * ey - cy * ex) / cross
                u = (cx * dy - cy * dx) / cross
                if 0 <= t <= 1 and 0 <= u <= 1:
                    cuts.add(t)
            elif abs(cx * dy - cy * dx) <= 1e-9:
                for p in (c, d):
                    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2
                    if 0 <= t <= 1:
                        cuts.add(t)
    ordered = sorted(cuts)
    samples = ordered + [(left + right) / 2 for left, right in zip(ordered, ordered[1:])]
    return all(_inside((a[0] + t * dx, a[1] + t * dy), world_map) for t in samples)


def import_spawn_points(records: Iterable[dict], world_map: WorldMap, *,
                        category_names: dict | None = None) -> PatrolCatalog:
    """Normalize raw id/markType/x/y records, retaining every rejected record.

    Numeric markType requires an authoritative id->exact-category-name mapping.
    No substring guessing or cluster-centroid substitution. Exact duplicate source
    IDs collapse only if coordinates/category agree; different IDs are retained.
    """
    points, excluded = {}, []
    for record in records:
        if not isinstance(record, dict):
            excluded.append({"reason": "invalid_record", "source": record})
            continue
        category = (category_names or {}).get(
            str(record.get("markType")),
            record.get("category") or record.get("markType"),
        )
        if not isinstance(category, str) or category not in SPAWN_CATEGORIES:
            excluded.append({"reason": "unknown_or_non_spawn_category", "source": record})
            continue
        try:
            source_id = record["id"]
            if isinstance(source_id, bool) or not isinstance(source_id, (str, int)):
                raise PatrolError("来源 ID 无效")
            source_id = _text(str(source_id))
            position = _xy((record["x"], record["y"]))
        except (KeyError, PatrolError):
            excluded.append({"reason": "missing_identity_or_coordinates", "source": record})
            continue
        identity = f"{quote(str(record['markType']), safe='')}:{quote(source_id, safe='')}"
        raw_z = record.get("z")
        point = PatrolPoint(identity, position, source_id, category, z=raw_z)
        if identity in points and points[identity] != point:
            raise PatrolError(f"来源标识 {identity} 的坐标冲突")
        if not _inside(position, world_map):
            excluded.append({"reason": "outside_authoritative_boundary_or_in_hole", "source": record})
            continue
        points[identity] = point
    return PatrolCatalog(tuple(sorted(points.values(), key=lambda p: p.point_id)), tuple(excluded))




def load_patrol_point_asset(world_map: WorldMap, path: str | Path | None = None) -> dict:
    """读取与该底图绑定的点位目录；不计算刷新点几何。"""
    if path is None:
        directory = world_map.source_path.parent if world_map.source_path else Path(__file__).resolve().parents[2] / "assets/map"
        path = directory / f"patrol_points_{map_identity(world_map)}.json"
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION
                or data.get("map_id") != map_identity(world_map) or data.get("coordinate_units") != "map"
                or not isinstance(data.get("points"), list) or not isinstance(data.get("excluded", []), list)
                or not isinstance(data.get("category_names", {}), dict)):
            raise PatrolError("巡航资源的数据结构/地图/单位无效")
        return data
    except (OSError, ValueError) as exc:
        raise PatrolError(f"无法从 {path} 读取真实刷新点：{exc}") from exc


def load_patrol_points(world_map: WorldMap, path: str | Path | None = None) -> PatrolCatalog:
    """从原始点位目录加载实际刷新点；不使用有损的巡航站位。"""
    data = load_patrol_point_asset(world_map, path)
    catalog = import_spawn_points(data["points"], world_map, category_names=data.get("category_names"))
    return PatrolCatalog(catalog.points, tuple(data.get("excluded", [])) + catalog.excluded)


def plan_short_patrol(world_map: WorldMap, pending_points: Iterable[PatrolPoint], *,
                      max_points: int = 3, max_leg_units: float = 500 * UNITS_PER_METER,
                      current_position: XY | None = None) -> ShortPatrol:
    """One authorized ordinary/complete TP and at most three nearby stations.

    Exact co-located identities share one station, never a rounded cluster. Greedy
    nearest-neighbour legs remain within boundary/holes and a finite leg budget.
    Unreachable or unselected IDs remain pending for later per-TP batches.
    Optional current_position prefers nearby-region TPs among usable candidates;
    it is never treated as trajectory evidence or inserted as a flown leg.
    """
    if isinstance(max_points, bool) or not isinstance(max_points, int) or max_points < 1:
        raise PatrolError("max_points 必须是正整数")
    _number(max_leg_units, positive=True)
    if current_position is not None:
        current_position = _xy(current_position)
    points = sorted(pending_points, key=lambda p: p.point_id)
    stations: dict[XY, list[PatrolPoint]] = {}
    for point in points:
        if _inside(point.position, world_map):
            stations.setdefault(point.position, []).append(point)
    candidates = []
    for tp in [*world_map.teleports, *world_map.bosses]:
        position = _xy((tp["x"], tp["y"]))
        for station in stations:
            distance = math.dist(position, station)
            if distance <= max_leg_units and segment_allowed(position, station, world_map):
                candidates.append((distance, str(tp.get("name", "")), position, station, tp))
    if not candidates:
        return ShortPatrol(None, (), (), tuple(p.point_id for p in points))
    _, _, start, first, tp = min(candidates, key=lambda v: (
        (math.dist(current_position, v[2]), *v[:4]) if current_position is not None else v[:4]))
    route, selected, remaining = [start], [], dict(stations)
    current = start
    for _ in range(max_points):
        reachable = [s for s in remaining if math.dist(current, s) <= max_leg_units
                     and segment_allowed(current, s, world_map)]
        if not reachable:
            break
        # Reuse planner's deterministic nearest-neighbour primitive, anchored at
        # the current position; only the next safe station is selected.
        coords = [current, *sorted(reachable)]
        target = coords[nearest_neighbor_order(coords)[1]]
        selected.extend(remaining.pop(target))
        if target != route[-1]:
            route.append(target)
        current = target
    selected_ids = {p.point_id for p in selected}
    return ShortPatrol(dict(tp), tuple(selected), tuple(route),
                       tuple(p.point_id for p in points if p.point_id not in selected_ids))


class DailyPatrolStore:
    """Atomic, local-calendar-day/map/config history; corrupt files fail closed.

    A store instance is a single writer. All operations reload/validate the file;
    never cache yesterday's date, and never replace malformed history. Planned and
    unbounded estimates are diagnostics only. Special discoveries stay empty until
    a real detector is implemented elsewhere.
    """
    def __init__(self, path: str | Path, *, date_provider: Callable[[], date] = kibo_day,
                 route_config_version: str = ROUTE_CONFIG_VERSION,
                 radius_units: float = DEFAULT_SCAN_RADIUS_UNITS):
        self.path = Path(path)
        self.date_provider = date_provider
        self.route_config_version = _text(route_config_version)
        self.radius_units = _number(radius_units, positive=True)
        self._read()

    def _read(self) -> dict:
        if not self.path.exists():
            return {"schema_version": SCHEMA_VERSION, "days": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._validate(data)
            return data
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise PatrolError(f"每日进度无效，已保留原文件 {self.path}：{exc}") from exc

    @staticmethod
    def _validate(data):
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("days"), dict):
            raise PatrolError("不支持的每日进度数据结构")
        for day, maps in data["days"].items():
            if date.fromisoformat(day).isoformat() != day or not isinstance(maps, dict):
                raise PatrolError("日期/地图历史无效")
            for map_id, versions in maps.items():
                _text(map_id)
                if not isinstance(versions, dict):
                    raise PatrolError("航线版本无效")
                for version, state in versions.items():
                    _text(version)
                    _number(state["radius_units"], positive=True)
                    if not isinstance(state["confirmed"], dict) or not isinstance(state["estimated"], list) or state["special_discoveries"] != []:
                        raise PatrolError("每日记录无效")
                    for point_id, evidence in state["confirmed"].items():
                        _text(point_id)
                        if evidence["status"] != "visited" or evidence["kind"] not in ("verified_position", "bounded_inferred_segment"):
                            raise PatrolError("到访确认记录无效")
                        _text(evidence["evidence_id"])
                        _number(evidence["uncertainty_units"])  # 仍须是合法证据字段
                        path = evidence["path"]
                        if not isinstance(path, list) or len(path) != (1 if evidence["kind"] == "verified_position" else 2):
                            raise PatrolError("证据路径无效")
                        for p in path:
                            _xy(p)
                        position = _xy(evidence["point_position"])
                        # 校验与 _record 同语义：实际覆盖带内即访问（G54 起不再减误差）。
                        # 旧记录按“半径 - 误差”写入，自然也在整条覆盖带内。
                        if distance_to_path(position, path) > state["radius_units"] + 1e-9:
                            raise PatrolError("到访确认超出保守覆盖范围")
                    for estimate in state["estimated"]:
                        if not isinstance(estimate, dict) or estimate.get("kind") != "planned_or_unbounded":
                            raise PatrolError("估计位置无效")
                        _xy(estimate["position"])
                        _text(estimate["evidence_id"])

    def _state(self, data, map_id):
        _text(map_id)
        day = self.date_provider().isoformat()
        state = data["days"].setdefault(day, {}).setdefault(map_id, {}).setdefault(
            self.route_config_version, {"radius_units": self.radius_units, "confirmed": {},
                                        "estimated": [], "special_discoveries": []})
        if state["radius_units"] != self.radius_units:
            if not state["confirmed"] and not state["estimated"] and not state["special_discoveries"]:
                state["radius_units"] = self.radius_units
            else:
                raise PatrolError("扫描半径已变更：请使用新的 route_config_version")
        return state

    def snapshot(self, map_id: str) -> dict:
        return copy.deepcopy(self._state(self._read(), map_id))

    def pending(self, map_id: str, points: Iterable[PatrolPoint]) -> list[PatrolPoint]:
        confirmed = self.snapshot(map_id)["confirmed"]
        # A corrected raw position is pending even if its source ID is unchanged.
        return [p for p in points if p.point_id not in confirmed
                or tuple(confirmed[p.point_id]["point_position"]) != p.position]

    def _save(self, data):
        self._validate(data)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.path.parent,
                                             prefix=self.path.name + ".", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            # 网页轮询读取期间 os.replace 可能被拒：重试消化瞬时读锁。
            for attempt in range(6):
                try:
                    os.replace(temporary, self.path)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(.05 * (2 ** attempt))
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def record_estimated_position(self, map_id: str, position: XY, *, evidence_id: str) -> None:
        data = self._read()
        state = self._state(data, map_id)
        state["estimated"].append({"kind": "planned_or_unbounded", "position": _xy(position),
                                    "evidence_id": _text(evidence_id)})
        state["estimated"] = state["estimated"][-256:]
        self._save(data)

    def record_verified_position(self, map_id: str, points: Iterable[PatrolPoint], position: XY, *,
                                 verified: bool, evidence_id: str, uncertainty_units: float = 0) -> list[str]:
        if verified is not True:
            raise PatrolError("角色绝对位置必须经过验证")
        return self._record(map_id, points, [_xy(position)], uncertainty_units,
                            "verified_position", evidence_id)

    def record_inferred_segment(self, map_id: str, points: Iterable[PatrolPoint], start: XY, end: XY, *,
                                uncertainty_units: float, continuous: bool, evidence_id: str,
                                interruption: str | None = None) -> list[str]:
        """Explicit bound covers the WHOLE executed segment, not only endpoints.

        uncertainty_units must include localization + motion/drift error. Passing
        continuous=True attests no teleport/loading/missing observation/unknown
        drift; on any such interruption call position-only API after re-verifying.
        """
        if continuous is not True or interruption is not None:
            raise PatrolError("轨迹不连续，不能确认途经点位")
        return self._record(map_id, points, [_xy(start), _xy(end)], uncertainty_units,
                            "bounded_inferred_segment", evidence_id)

    def record_inferred_path(self, map_id: str, points: Iterable[PatrolPoint], path, *,
                             uncertainty_units: float, evidence_id: str) -> list[str]:
        """连续轨迹折线一次写入：语义同 ``record_inferred_segment``，但只读写文件一次。

        每个新确认点记下离它最近的那一小段（仍是两点证据，校验与查看器不变）；
        已确认的点不覆盖（保留更早/更强的证据）。调用方保证折线连续、不跨传送或重锚跳变。
        """
        line = [_xy(p) for p in path]
        if len(line) < 2:
            return []
        uncertainty = _number(uncertainty_units)
        _text(evidence_id)
        data = self._read()
        state = self._state(data, map_id)
        # 实际覆盖带（与地图上画的 45m 带同宽）扫到即访问；误差只作证据记录。
        effective = self.radius_units
        segments = list(zip(line, line[1:]))
        # 先按折线外包框粗筛：巡航中每几秒调用一次，不能逐点算全图 1000+ 刷新点的线段距离。
        low_x = min(p[0] for p in line) - effective
        high_x = max(p[0] for p in line) + effective
        low_y = min(p[1] for p in line) - effective
        high_y = max(p[1] for p in line) + effective
        visited = []
        for point in points:
            x, y = point.position
            if not (low_x <= x <= high_x and low_y <= y <= high_y):
                continue
            existing = state["confirmed"].get(point.point_id)
            if existing is not None and tuple(existing["point_position"]) == point.position:
                continue
            distance, segment = min(((distance_to_path(point.position, list(s)), s) for s in segments),
                                    key=lambda item: item[0])
            if distance <= effective + 1e-9:
                state["confirmed"][point.point_id] = {
                    "status": "visited", "kind": "bounded_inferred_segment", "evidence_id": evidence_id,
                    "path": [list(p) for p in segment], "uncertainty_units": uncertainty,
                    "point_position": list(point.position)}
                visited.append(point.point_id)
        if visited:
            self._save(data)
        return visited

    def _record(self, map_id, points, path, uncertainty, kind, evidence_id):
        """把一条执行路径确认到每日访问记录。

        确认语义（用户 2026-10-27 定案）：**已访问 = 航线走廊扫过**。
        ``uncertainty`` 描述"这条路径在哪"的置信度，只影响走廊的
        **有效宽度**（半径 - 误差），绝不决定"写不写"——轨迹是连续的，
        上一帧在 A、这一帧在 B，速度上限保证中间是一条走廊，走廊内的
        刷新点就是被扫描到了。把误差与"是否确认"绑定是错误建模
        （实机 206：watch 档误差 156u > 147u 半径，266 点全被拒，
        全程绿点断供——那不是"没扫过"，是门槛把语义绑死了）。

        G54（用户 2026-11-01）：确认宽度就是实际覆盖带本身（与地图上画的
        45m 带同宽），不再减误差——旧做法“半径 - 误差”太保守，覆盖带明明
        扫到的点不变绿。误差仍随证据记录。
        """
        uncertainty = _number(uncertainty)
        _text(evidence_id)
        data = self._read()
        state = self._state(data, map_id)
        visited = []
        effective = self.radius_units
        for point in points:
            if distance_to_path(point.position, path) <= effective + 1e-9:
                state["confirmed"][point.point_id] = {
                    "status": "visited", "kind": kind, "evidence_id": evidence_id,
                    "path": [list(p) for p in path], "uncertainty_units": uncertainty,
                    "point_position": list(point.position)}
                visited.append(point.point_id)
        self._save(data)
        return visited
