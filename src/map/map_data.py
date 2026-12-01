"""地图定义与注册表。

地图数据是纯 JSON（``assets/map/*.json``），本模块负责读取、校验并暴露成
:class:`WorldMap`。新增地图 = 往目录里丢一个符合格式的 JSON（+ 可选底图），
不需要改代码。

数据格式（坐标使用底图单位；当前 bwiki 地图不是米）::

    {
      "name": "地图一",
      "base_image": "map_01.png",       // 可选，相对 assets/map/
      "world_size": [8192, 8192],       // [宽, 高] 底图坐标单位
      "boundary": [[x, y], ...],        // 同一坐标系的边界多边形，逆时针
      "start_point": [x, y],            // 可选，扫描起点
      "minimap": {
        "radius_m": 60,                 // 小地图半径（米）
        "discover_m": 50,               // 图标发现距离（米）
        "forget_m": 195,                // 图标消失距离（米，滞回）
        "rotate_with_player": false     // 小地图是否随玩家朝向旋转
      }
    }

缺省值来自项目实测：小地图半径 60m、发现 50m、远离 195m 消失、雷达朝上固定。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath


def _number(value, label: str) -> float:
    """统一数字错误；JSON 的 NaN/Infinity、布尔值也不是地图坐标。"""
    try:
        if isinstance(value, bool):
            raise ValueError('boolean')
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MapDataError(f'{label} 必须是有限数字：{value!r}') from exc
    if not math.isfinite(result):
        raise MapDataError(f'{label} 必须是有限数字：{value!r}')
    return result


def _point(value, label: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise MapDataError(f'{label} 必须是 [x, y]：{value!r}')
    return (_number(value[0], f'{label}.x'), _number(value[1], f'{label}.y'))


def _polygon(value, label: str) -> list[tuple[float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise MapDataError(f'{label} 至少需要 3 个顶点')
    points = [_point(p, f'{label}[{i}]') for i, p in enumerate(value)]
    ring = points[:-1] if points[0] == points[-1] else points
    if len(set(ring)) != len(ring) or len(ring) < 3:
        raise MapDataError(f'{label} 包含重复或退化顶点')
    # 相对首点计算面积，避免远离原点的小多边形发生大数抵消。
    ox, oy = ring[0]
    area = sum((a[0]-ox)*(b[1]-oy) - (b[0]-ox)*(a[1]-oy)
               for a, b in zip(ring, ring[1:] + ring[:1]))
    if not math.isfinite(area) or area == 0:
        raise MapDataError(f'{label} 面积必须有限且非零')

    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

    def on(a, b, c):
        return (min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
                and min(a[1], b[1]) <= c[1] <= max(a[1], b[1]))

    edges = list(zip(ring, ring[1:] + ring[:1]))
    for i, (a, b) in enumerate(edges):
        for j in range(i + 1, len(edges)):
            if j == i + 1 or (i == 0 and j == len(edges)-1):
                continue
            c, d = edges[j]
            ab_c, ab_d, cd_a, cd_b = cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)
            if ((ab_c * ab_d < 0 and cd_a * cd_b < 0)
                    or (ab_c == 0 and on(a, b, c)) or (ab_d == 0 and on(a, b, d))
                    or (cd_a == 0 and on(c, d, a)) or (cd_b == 0 and on(c, d, b))):
                raise MapDataError(f'{label} 不能自交')
    return points


def _image_path(base_image, directory: Path) -> Path | None:
    if base_image is None or base_image == '':
        return None
    if not isinstance(base_image, str) or '\x00' in base_image:
        raise MapDataError('base_image 必须是地图目录内的相对路径')
    # 同时拒绝 Windows 驱动器/UNC 和 POSIX 绝对路径，跨平台合约一致。
    relative = Path(base_image.replace('\\', '/'))
    win = PureWindowsPath(base_image)
    if relative.is_absolute() or win.drive or win.root:
        raise MapDataError('base_image 不能使用绝对路径')
    try:
        root = directory.resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path == root:
            raise MapDataError('base_image 不能越出地图目录')
    except (OSError, ValueError, RuntimeError) as exc:
        if isinstance(exc, MapDataError):
            raise
        raise MapDataError(f'base_image 路径非法：{base_image!r}') from exc
    return path

# ── 默认值（来自项目实测） ───────────────────────────────

DEFAULT_MINIMAP_RADIUS_M = 60.0
DEFAULT_DISCOVER_M = 50.0
DEFAULT_FORGET_M = 195.0

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAP_DIR = _REPO_ROOT / "assets" / "map"


class MapDataError(ValueError):
    """地图数据缺失或非法。"""


def default_map_dir() -> Path:
    """返回默认地图目录 ``assets/map``。"""
    return _MAP_DIR


@dataclass(frozen=True)
class MinimapSpec:
    """小地图显示参数（探测几何）。"""

    radius_m: float = DEFAULT_MINIMAP_RADIUS_M
    discover_m: float = DEFAULT_DISCOVER_M
    forget_m: float = DEFAULT_FORGET_M
    rotate_with_player: bool = False

    @classmethod
    def from_dict(cls, data: dict | None) -> MinimapSpec:
        data = {} if data is None else data
        if not isinstance(data, dict):
            raise MapDataError('minimap 必须是对象')
        radius = _number(data.get("radius_m", DEFAULT_MINIMAP_RADIUS_M), 'minimap.radius_m')
        discover = _number(data.get("discover_m", DEFAULT_DISCOVER_M), 'minimap.discover_m')
        forget = _number(data.get("forget_m", DEFAULT_FORGET_M), 'minimap.forget_m')
        if radius <= 0 or discover < 0 or forget < 0:
            raise MapDataError('minimap 半径必须为正，发现/消失距离不能为负')
        if forget < discover:
            raise MapDataError(
                f"minimap.forget_m({forget}) 不应小于 discover_m({discover})"
            )
        return cls(
            radius_m=radius,
            discover_m=discover,
            forget_m=forget,
            rotate_with_player=bool(data.get("rotate_with_player", False)),
        )


@dataclass(frozen=True)
class WorldMap:
    """一张大世界地图的完整定义。

    ``holes`` 是边界内部的禁区多边形列表（如湖泊）：航线规划会绕开它们。
    ``scan_grid`` 是方格扫描区块定义（``cell_size`` + ``cells`` 格坐标清单），
    ``teleports`` / ``bosses`` 是边界内的可传送点与完全体 Boss（世界坐标）。
    """

    name: str
    boundary: list[tuple[float, float]]
    minimap: MinimapSpec = field(default_factory=MinimapSpec)
    base_image: str | None = None
    world_size: tuple[float, float] | None = None
    start_point: tuple[float, float] | None = None
    holes: list[list[tuple[float, float]]] = field(default_factory=list)
    scan_grid: dict = field(default_factory=dict)
    teleports: list[dict] = field(default_factory=list)
    bosses: list[dict] = field(default_factory=list)
    source_path: Path | None = None

    def __post_init__(self):
        _polygon(self.boundary, f"地图 '{self.name}' boundary")
        if self.world_size is not None:
            size = _point(self.world_size, 'world_size')
            if min(size) <= 0:
                raise MapDataError('world_size 的宽和高必须为正')
        if self.start_point is not None:
            _point(self.start_point, 'start_point')
        _image_path(self.base_image, self.source_path.parent if self.source_path else _MAP_DIR)

    @property
    def base_image_path(self) -> Path | None:
        """底图的绝对路径；无底图或文件不存在时返回 ``None``。"""
        if not self.base_image:
            return None
        base = self.source_path.parent if self.source_path else _MAP_DIR
        path = _image_path(self.base_image, base)
        return path if path is not None and path.is_file() else None

    def bounds(self) -> tuple[float, float, float, float]:
        """边界包围盒 ``(min_x, min_y, max_x, max_y)``。"""
        xs = [p[0] for p in self.boundary]
        ys = [p[1] for p in self.boundary]
        return (min(xs), min(ys), max(xs), max(ys))


def _parse_map(data: dict, source_path: Path | None) -> WorldMap:
    if not isinstance(data, dict):
        raise MapDataError("地图 JSON 顶层必须是对象")

    name = str(data.get("name") or (source_path.stem if source_path else "未命名地图"))

    boundary = _polygon(data.get('boundary'), f"地图 '{name}' boundary")
    world_size = data.get('world_size')
    parsed_size = _point(world_size, 'world_size') if world_size is not None else None
    start = data.get('start_point')
    parsed_start = _point(start, 'start_point') if start is not None else None

    raw_holes = data.get('holes')
    raw_holes = [] if raw_holes is None else raw_holes
    if not isinstance(raw_holes, list):
        raise MapDataError('holes 必须是多边形列表')
    holes = [_polygon(hole, f'holes[{i}]') for i, hole in enumerate(raw_holes)]

    scan_grid = data.get('scan_grid')
    scan_grid = {} if scan_grid is None else dict(scan_grid) if isinstance(scan_grid, dict) else None
    if scan_grid is None:
        raise MapDataError('scan_grid 必须是对象')
    if 'cell_size' in scan_grid:
        scan_grid['cell_size'] = _number(scan_grid['cell_size'], 'scan_grid.cell_size')
        if scan_grid['cell_size'] <= 0:
            raise MapDataError('scan_grid.cell_size 必须为正')
    if 'cells' in scan_grid:
        if not isinstance(scan_grid['cells'], list):
            raise MapDataError('scan_grid.cells 必须是列表')
        for i, cell in enumerate(scan_grid['cells']):
            x, y = _point(cell, f'scan_grid.cells[{i}]')
            if not x.is_integer() or not y.is_integer():
                raise MapDataError('scan_grid.cells 必须是整数格坐标')

    if 'cruise_stations' in scan_grid:
        if not isinstance(scan_grid['cruise_stations'], list):
            raise MapDataError('scan_grid.cruise_stations 必须是列表')
        for i, station in enumerate(scan_grid['cruise_stations']):
            _point(station, f'scan_grid.cruise_stations[{i}]')

    def locations(key):
        raw = data.get(key)
        raw = [] if raw is None else raw
        if not isinstance(raw, list):
            raise MapDataError(f'{key} 必须是列表')
        points = []
        for i, p in enumerate(raw):
            if not isinstance(p, dict) or 'x' not in p or 'y' not in p:
                raise MapDataError(f'{key}[{i}] 必须包含 x/y')
            x, y = _point([p['x'], p['y']], f'{key}[{i}]')
            points.append({'name': str(p.get('name', '')), 'x': x, 'y': y})
        return points

    teleports = locations('teleports')
    bosses = locations('bosses')

    return WorldMap(
        name=name,
        boundary=boundary,
        minimap=MinimapSpec.from_dict(data.get("minimap")),
        base_image=data.get("base_image"),
        world_size=parsed_size,
        start_point=parsed_start,
        holes=holes,
        scan_grid=scan_grid,
        teleports=teleports,
        bosses=bosses,
        source_path=source_path,
    )


def load_map(path: str | Path) -> WorldMap:
    """从单个 JSON 文件读取地图。"""
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise MapDataError(f"地图文件不存在：{path}") from exc
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise MapDataError(f"地图文件不是合法 JSON：{path}（{exc}）") from exc
    except OSError as exc:
        raise MapDataError(f'无法读取地图文件：{path}（{exc}）') from exc
    return _parse_map(data, path)


def load_maps(directory: str | Path | None = None) -> list[WorldMap]:
    """扫描目录下所有 ``*.json`` 地图，按名称排序返回。

    单个文件损坏时跳过并继续，避免一张坏地图拖垮整个列表。
    """
    directory = Path(directory) if directory is not None else default_map_dir()
    if not directory.exists():
        return []

    maps: list[WorldMap] = []
    for path in sorted(directory.glob("*.json")):
        try:
            maps.append(load_map(path))
        except MapDataError:
            continue
    return sorted(maps, key=lambda item: item.name)


MAP_NAME_ALIASES: dict[str, str] = {
    "弗利斯": "弗利斯城邦",
}


class MapRegistry:
    """地图注册表：提供「名称 → 地图」查询，供任务下拉框使用。"""

    def __init__(self, directory: str | Path | None = None):
        self._directory = Path(directory) if directory is not None else default_map_dir()
        self._maps: dict[str, WorldMap] = {}
        self.reload()

    def reload(self) -> None:
        """重新扫描目录。"""
        self._maps = {world_map.name: world_map for world_map in load_maps(self._directory)}

    @property
    def directory(self) -> Path:
        return self._directory

    def names(self) -> list[str]:
        """所有地图名（已排序）。"""
        return sorted(self._maps)

    def get(self, name: str) -> WorldMap:
        """按名称取地图，不存在时抛 :class:`MapDataError`。"""
        canonical = MAP_NAME_ALIASES.get(name, name)
        if canonical not in self._maps:
            raise MapDataError(
                f"未找到地图 '{name}'；可用地图：{self.names() or '（无，请检查 assets/map）'}"
            )
        return self._maps[canonical]

    def first(self) -> WorldMap | None:
        """按名称取第一张已加载地图；无地图时返回 ``None``。"""
        names = self.names()
        return self._maps[names[0]] if names else None

    def first_run_candidates(self) -> list[WorldMap]:
        """无显式配置时按定义文件标识优先新芽山谷，其余保持旧名称排序。"""
        return sorted(self._maps.values(), key=lambda world: (
            world.source_path is None or world.source_path.stem != 'sprout_valley', world.name))

    def metadata_default(self) -> WorldMap | None:
        """展示默认值：优先已有原图文件，不解码；纯定义仍可用于演示。"""
        candidates = self.first_run_candidates()
        for world in candidates:
            try:
                if world.base_image_path is not None:
                    return world
            except (OSError, MapDataError):
                continue
        return candidates[0] if candidates else None

    def __contains__(self, name: object) -> bool:
        canonical = MAP_NAME_ALIASES.get(str(name), str(name))
        return canonical in self._maps

    def __len__(self) -> int:
        return len(self._maps)
