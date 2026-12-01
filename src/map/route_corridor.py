"""航线走廊图存盘：从本地底图按航线 bbox 裁剪、落盘复用、飞前兜底检查。

动机（2026-10）：:class:`src.image.minimap_local.MinimapLocalMatcher` 每条航线
构造时都会从底图现裁走廊 bbox+margin（该机制早已存在，本模块**不改变**它的
几何），但裁图只在内存里，无法提前生成/检查，也没有留下诊断用的图片。用户
要求「网页保存航线时就截取走廊图存盘，飞行前兜底检查」。本模块提供：

* :func:`corridor_path` —— 走廊图的规范存放路径
  （``special_kibo_outputs/route_corridors/<map_id>/<route_id>.png``）。
* :func:`capture_corridor` —— 从底图裁 bbox+margin 存 PNG（**原始底图像素，
  不放大**：底图 2048px 对应 8192 世界单位，0.25 px/unit；匹配器自己在运行时
  做 INTER_CUBIC 放大，这里提前放大只占磁盘、不增加任何信息）。
  同时写 ``<route_id>.json`` 元数据（源底图 sha256/mtime、waypoints 摘要），
  供 :func:`check_corridor` 做新鲜度判定。
* :func:`check_corridor` —— 飞行前兜底：元数据存在、``source_sha256`` 与当前
  底图一致、waypoints 未大改（bbox 世界坐标漂移 < 阈值）才算 valid；否则返回
  ``missing`` / ``stale`` / ``route_changed``，调用方现场重裁一张再飞。

**升级路径（设计进去的）**：当前唯一底图源是 wiki z8 瓦片拼成的 2048px 图，
裁走廊再放大与直接放大是同一份数据——**本链路不提升匹配分数**。未来从 wiki
z9/z10 下载更高清底图替换（felis.png 同名覆盖即可，``assets/map`` 新增地图
零代码），本模块的 sha256 检查会发现底图更新并自动重新生成全部走廊图，
匹配器拿到的走廊裁图随之受益。

坐标约定与 :mod:`src.image.minimap_local` 一致：世界坐标原点在底图中心、
东 = +x、北 = +y；``px/unit = 底图宽 / world_size``。
本模块只依赖 numpy + cv2 + 标准库，不 import ``ok`` 框架，不发送游戏输入。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

import cv2

# 复用 minimap_local 的走廊 margin（400 单位 ≈ 一个多小地图视野），保证存盘
# 走廊图与 matcher 现裁的 bbox 语义一致。该模块刻意不依赖 ok 框架，import 安全。
from src.image.detection_assets import read_image, write_image
from src.image.minimap_local import DEFAULT_MARGIN_UNITS

#: 走廊图输出根目录（仓库根下，与任务 OUTPUT_DIR 同级的子目录名）。
CORRIDOR_DIR_NAME = "route_corridors"

#: 元数据 schema 版本；字段语义变化时 +1。
CORRIDOR_SCHEMA_VERSION = 1

#: 航线编辑判定阈值：存盘时与现在的走廊世界 bbox 中心漂移超过该值（单位）
#: 视为航线大改，走廊图 stale（只按中心不按角点：margin 固定时角点随 bbox
#: 尺寸一起动，中心漂移是"航线挪走"的鲁棒信号）。
ROUTE_MOVE_TOLERANCE_UNITS = 200.0

_CORRIDOR_ID = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")


class CorridorError(ValueError):
    """走廊图参数或文件非法（fail closed，不产出误导性图片）。"""


def corridor_path(output_dir, map_id: str, route_id: str) -> Path:
    """走廊图规范路径：``<output_dir>/route_corridors/<map_id>/<route_id>.png``。

    ``map_id`` / ``route_id`` 必须是受限字符集（字母/数字/下划线/点/横线），
    防止路径穿越；viewer 的 route_id 已是 ``^[A-Za-z0-9_-]{1,80}$``，
    map_id 来自地图 JSON 文件名（``Path.stem``）。
    """
    for name, value in (("map_id", map_id), ("route_id", route_id)):
        if not isinstance(value, str) or not _CORRIDOR_ID.fullmatch(value or ""):
            raise CorridorError(f"{name} 含非法字符或过长：{value!r}")
    return Path(output_dir) / CORRIDOR_DIR_NAME / map_id / f"{route_id}.png"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_waypoints(waypoints) -> tuple[tuple[float, float], ...]:
    """接受 ``[(x, y), ...]`` 或含 ``x``/``y`` 键的 dict 序列（matcher 同语义）。"""
    pts = []
    for entry in waypoints or ():
        if isinstance(entry, dict):
            x, y = entry.get("x"), entry.get("y")
        else:
            try:
                x, y = entry
            except (TypeError, ValueError):
                raise CorridorError(f"航点非法：{entry!r}") from None
        try:
            x, y = float(x), float(y)
        except (TypeError, ValueError):
            raise CorridorError(f"航点坐标非有限数值：{entry!r}") from None
        if not (math.isfinite(x) and math.isfinite(y)):
            raise CorridorError(f"航点坐标必须有限：{entry!r}")
        pts.append((x, y))
    if not pts:
        raise CorridorError("waypoints 不能为空")
    return tuple(pts)


def corridor_bbox_world(waypoints, margin_units: float = DEFAULT_MARGIN_UNITS) -> tuple:
    """走廊世界 bbox ``(x0, y0, x1, y1)``（含 margin，未裁到地图边界）。"""
    pts = _normalize_waypoints(waypoints)
    if not math.isfinite(margin_units) or margin_units < 0:
        raise CorridorError("margin_units 必须是非负有限数")
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs) - margin_units, min(ys) - margin_units,
            max(xs) + margin_units, max(ys) + margin_units)


def _world_to_base_px(wx: float, wy: float, base_w: int, base_h: int,
                      px_per_unit: float) -> tuple[float, float]:
    # 与 MinimapLocalMatcher._world_to_base_px 相同的约定（原点居中、北向上）。
    return wx * px_per_unit + base_w / 2.0, base_h / 2.0 - wy * px_per_unit


def capture_corridor(base_image_path, world_size, waypoints, units_per_meter,
                     out_path, *, margin_units: float = DEFAULT_MARGIN_UNITS) -> dict:
    """从底图裁航线走廊 bbox+margin 存 PNG + JSON 元数据；返回状态字典。

    只做几何裁剪（原始底图像素，**不放大**），``units_per_meter`` 仅写入元数据
    供诊断比对。返回 ``{path, json_path, bbox_world, source_sha256, source_mtime,
    created_at, width, height}``；底图缺失/不可读或 bbox 完全落在外面时抛
    :class:`CorridorError`（或底层 OSError），由调用方决定是否兜底。
    """
    base_path = Path(base_image_path)
    if not base_path.exists():
        raise CorridorError(f"底图不存在：{base_path}")
    size = world_size
    if isinstance(size, (list, tuple)):
        if len(size) != 2:
            raise CorridorError(f"world_size 必须是 [宽, 高]：{size!r}")
        width_units, height_units = float(size[0]), float(size[1])
    else:
        width_units = height_units = float(size)
    if not (math.isfinite(width_units) and math.isfinite(height_units)
            and width_units > 0 and height_units > 0):
        raise CorridorError(f"world_size 必须为正：{size!r}")
    pts = _normalize_waypoints(waypoints)

    base = read_image(base_path, cv2.IMREAD_COLOR)
    if base is None:
        raise CorridorError(f"底图不可读：{base_path}")
    base_h, base_w = base.shape[:2]
    # matcher 语义：px/unit 只由「底图宽 / world_size 宽」决定（felis 2048/8192
    # = 0.25），y 轴共用同一比例，保证与 MinimapLocalMatcher 裁出的 bbox 逐像素
    # 一致（_world_to_base_px 的 +base_w/2 也按同一约定）。
    px_per_unit = float(base_w) / width_units

    x0w, y0w, x1w, y1w = corridor_bbox_world(pts, margin_units)
    ax, ay = _world_to_base_px(x0w, y1w, base_w, base_h, px_per_unit)
    bx, by = _world_to_base_px(x1w, y0w, base_w, base_h, px_per_unit)
    left, right = sorted((ax, bx))
    top, bottom = sorted((ay, by))
    x0 = int(max(0.0, math.floor(left)))
    y0 = int(max(0.0, math.floor(top)))
    x1 = int(min(float(base_w), math.ceil(right)))
    y1 = int(min(float(base_h), math.ceil(bottom)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise CorridorError("走廊 bbox 落在底图外，检查 waypoints / world_size")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not write_image(out_path, base[y0:y1, x0:x1]):
        raise CorridorError(f"走廊图写入失败：{out_path}")

    created_at = time.time()
    meta = {
        "schema": CORRIDOR_SCHEMA_VERSION,
        "route_id": out_path.stem,
        "source": {"path": base_path.name, "sha256": _sha256(base_path),
                   "mtime": base_path.stat().st_mtime,
                   "width": int(base_w), "height": int(base_h)},
        "world_size": [width_units, height_units],
        "px_per_unit": px_per_unit,
        "units_per_meter": float(units_per_meter),
        "margin_units": float(margin_units),
        "bbox_world": [x0w, y0w, x1w, y1w],
        "bbox_px": [x0, y0, x1, y1],
        "waypoint_count": len(pts),
        "waypoints": [[x, y] for x, y in pts],
        "created_at": created_at,
    }
    json_path = out_path.with_suffix(".json")
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"path": out_path, "json_path": json_path, "bbox_world": (x0w, y0w, x1w, y1w),
            "source_sha256": meta["source"]["sha256"], "source_mtime": meta["source"]["mtime"],
            "created_at": created_at, "width": x1 - x0, "height": y1 - y0}


def check_corridor(out_path, base_image_path, waypoints, *,
                   margin_units: float = DEFAULT_MARGIN_UNITS) -> dict:
    """飞行前兜底检查：存盘走廊图是否可直接复用。

    返回 ``{status, path, json_path, reason}``；status ∈ ``valid`` / ``missing``
    （PNG 或元数据不存在）/ ``stale``（底图已更新）/ ``route_changed``（航线
    大改）。任一非 valid 状态调用方都应重新 :func:`capture_corridor`。
    """
    out_path = Path(out_path)
    json_path = out_path.with_suffix(".json")
    result = {"status": "missing", "path": out_path, "json_path": json_path,
              "reason": "corridor png or metadata missing"}
    if not out_path.exists() or not json_path.exists():
        return result
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result["reason"] = "corridor metadata unreadable"
        return result
    if not isinstance(meta, dict) or meta.get("schema") != CORRIDOR_SCHEMA_VERSION:
        result["reason"] = "unsupported corridor metadata schema"
        return result
    source = meta.get("source") or {}
    base_path = Path(base_image_path) if base_image_path else None
    if base_path is None or not base_path.exists():
        result["reason"] = "base image missing"
        return result
    digest = _sha256(base_path)
    if source.get("sha256") != digest:
        result["status"] = "stale"
        result["reason"] = "base image changed since capture"
        return result
    try:
        stored_bbox = meta.get("bbox_world")
        current = corridor_bbox_world(waypoints, margin_units)
        if not (isinstance(stored_bbox, list) and len(stored_bbox) == 4):
            raise CorridorError("已存的航线走廊范围无效")
        centers = ((stored_bbox[0] + stored_bbox[2]) / 2.0, (stored_bbox[1] + stored_bbox[3]) / 2.0), \
                  ((current[0] + current[2]) / 2.0, (current[1] + current[3]) / 2.0)
        drift = math.hypot(centers[0][0] - centers[1][0], centers[0][1] - centers[1][1])
    except (CorridorError, TypeError):
        result["status"] = "route_changed"
        result["reason"] = "stored waypoints unavailable or invalid"
        return result
    if drift > ROUTE_MOVE_TOLERANCE_UNITS:
        result["status"] = "route_changed"
        result["reason"] = f"route bbox center moved {drift:.0f} units"
        return result
    return {"status": "valid", "path": out_path, "json_path": json_path,
            "reason": "corridor matches current base image and route"}


def prune_corridors(output_dir, map_id: str, keep: int = 300) -> int:
    """按 mtime 保留每个地图最近 ``keep`` 张走廊图（PNG+JSON 成对删除）。

    只服务自动规划航线（route_id 缺失时任务用航点哈希当 ID，每天换图）；
    用户保存的航线数量由 route store 自带上限。返回删除的 PNG 张数。
    """
    directory = Path(output_dir) / CORRIDOR_DIR_NAME / str(map_id)
    if not directory.exists():
        return 0
    pngs = sorted((p for p in directory.glob('*.png') if not p.is_symlink()),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    removed = 0
    for stale in pngs[max(0, int(keep)):]:
        for victim in (stale, stale.with_suffix('.json')):
            try:
                victim.unlink()
            except OSError:
                continue
        removed += 1
    return removed
