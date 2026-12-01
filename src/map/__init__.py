"""大世界地图领域模型：地图数据、覆盖航线规划、小地图配准、目标跟踪。

本包只做**纯几何与坐标运算**，不截屏、不碰键鼠、保持纯算法独立性，
因此可以脱离游戏与框架直接单测（见 ``tests/test_map_planner.py`` /
``test_map_registration.py``）。

模块职责：

| 模块 | 职责 |
|------|------|
| ``map_data`` | 地图定义与注册表（扫描 ``assets/map/*.json``） |
| ``planner`` | 不规则多边形的全覆盖航线规划（蛇形 / 螺旋） |
| ``registration`` | 小地图画面 → 世界坐标（位置 + 朝向） |
| ``tracker`` | 图标观测 → 世界坐标的去重与确认 |

坐标约定
--------
* **世界坐标**：米制，原点在地图左下角（或数据文件自定义），x 向右、y 向上。
* **航点**：``(x, y)`` 米制元组，与世界坐标同系。
* **朝向**：角度制，0° = 世界 +x 方向，逆时针为正（与数学惯例一致）。
"""

from src.map.map_data import (
    MapRegistry,
    MinimapSpec,
    WorldMap,
    default_map_dir,
    load_map,
    load_maps,
)
from src.map.map_source import (
    BWIKI_HOME,
    BWIKI_MAP_PAGES,
    DEFAULT_SOURCE,
    ImportResult,
    LocalFolderSource,
    MapSource,
    MapSourceEntry,
    source_for,
)
from src.map.planner import (
    DIRECTION_HORIZONTAL,
    DIRECTION_VERTICAL,
    STRATEGY_SERPENTINE,
    STRATEGY_SPIRAL,
    ScanPlan,
    coverage_gap,
    plan_coverage,
    point_in_polygon,
    polygon_area,
)
from src.map.registration import (
    PlayerPose,
    PoseConfidence,
    TemplateRegistrar,
    registration_for,
)
from src.map.tracker import KiboObservation, KiboRecord, KiboTracker

__all__ = [
    # 地图数据
    "MapRegistry",
    "MinimapSpec",
    "WorldMap",
    "default_map_dir",
    "load_map",
    "load_maps",
    # 地图来源（获取/导入）
    "BWIKI_HOME",
    "BWIKI_MAP_PAGES",
    "DEFAULT_SOURCE",
    "ImportResult",
    "LocalFolderSource",
    "MapSource",
    "MapSourceEntry",
    "source_for",
    # 航线规划
    "DIRECTION_HORIZONTAL",
    "DIRECTION_VERTICAL",
    "STRATEGY_SERPENTINE",
    "STRATEGY_SPIRAL",
    "ScanPlan",
    "coverage_gap",
    "plan_coverage",
    "point_in_polygon",
    "polygon_area",
    # 配准
    "PoseConfidence",
    "PlayerPose",
    "TemplateRegistrar",
    "registration_for",
    # 跟踪
    "KiboObservation",
    "KiboRecord",
    "KiboTracker",
]
