"""TP 落地朝向：写死优先，小地图兜底，大地图最后一道防线。

## 为什么写死

游戏里同一个传送点的落地朝向是**固定的**：传送到「简易星脉」永远是同一个
朝向，跟玩家传送前在干什么无关。所以第一次测出来之后就该记住，不必每次
落地都开一次大地图去识别箭头。

代价是"游戏改版后朝向变了"会失效。按用户要求（2026-10-27）：
**宁可写死，也要保留兜底链路**，改版时只需更新一个数字，不用改代码。

## 三层优先级

1. **配置写死值**（``TP落地朝向覆盖``）—— 用户实测后填进去，0 次识别开销
2. **历史实测缓存**（``TPObservationStore``）—— 上次跑通时记下来的
3. **现场识别**：小地图箭头（北向固定、箭头恒在圆心）→ 大地图箭头
   小地图在海上（纯蓝无纹理）时坐标识别不出来，但**箭头本身仍可能可见**，
   因为箭头是叠加在雷达上的 UI，不依赖底图纹理。

第 3 层的两级互为兜底：小地图拿不到就试大地图；大地图也拿不到才放弃。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

#: 朝向来源，按可信度从高到低。
SOURCE_PINNED = "pinned"          # 配置写死（实测后固定）
SOURCE_CACHE = "cache"            # 历史实测
SOURCE_MINIMAP = "minimap"        # 小地图箭头（北向固定）
SOURCE_BIGMAP = "bigmap"          # 大地图箭头
SOURCE_DEFAULT = "default"        # 都没有


@dataclass(frozen=True)
class HeadingResolution:
    heading: float | None
    source: str
    detail: str = ""

    @property
    def resolved(self) -> bool:
        return self.heading is not None


def normalize_heading(value) -> float | None:
    """把任意数值归一到 [0,360)；非法值返回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value) % 360.0


def pinned_heading(overrides, map_id: str, tp_xy) -> float | None:
    """查配置里的写死朝向。

    ``overrides`` 形如::

        {"felis": {"160.3,-83.2": 260.0}}

    键用「地图 id + TP 坐标」而不是 TP 名字，避免改版换名后失配。
    """
    if not isinstance(overrides, dict) or not map_id:
        return None
    try:
        xy = [float(tp_xy[0]), float(tp_xy[1])]
    except (TypeError, ValueError, IndexError):
        return None
    identity = ",".join(format(v, '.9g') for v in xy)
    per_map = overrides.get(map_id)
    if not isinstance(per_map, dict):
        return None
    return normalize_heading(per_map.get(identity))


def resolve_arrival_heading(*, overrides, map_id: str, tp_xy,
                            cached: float | None,
                            minimap_probe=None,
                            bigmap_probe=None) -> HeadingResolution:
    """按三层优先级解析 TP 落地朝向。

    Args:
        overrides: 配置写死表（见 ``pinned_heading``）。
        map_id: 地图标识。
        tp_xy: 传送点坐标。
        cached: 历史实测朝向；没有则 None。
        minimap_probe: 无参可调用，返回 float|None（小地图箭头）。
        bigmap_probe: 无参可调用，返回 float|None（大地图箭头）。

    任何一层抛异常都视为该层失败，继续往下一层，绝不让朝向解析拖垮任务。
    """
    pinned = pinned_heading(overrides, map_id, tp_xy)
    if pinned is not None:
        return HeadingResolution(pinned, SOURCE_PINNED, "配置中的实测固定值")

    cached_norm = normalize_heading(cached)
    if cached_norm is not None:
        return HeadingResolution(cached_norm, SOURCE_CACHE, "历史实测缓存")

    for source, probe in ((SOURCE_MINIMAP, minimap_probe),
                          (SOURCE_BIGMAP, bigmap_probe)):
        if probe is None:
            continue
        try:
            value = normalize_heading(probe())
        except Exception as exc:
            from src.map.wasd_navigation import NavigationError
            if isinstance(exc, (NavigationError, InterruptedError)):
                raise
            continue
        if value is not None:
            return HeadingResolution(value, source, f"{source} 现场识别")

    return HeadingResolution(None, SOURCE_DEFAULT, "写死/缓存/小地图/大地图均未取得朝向")
