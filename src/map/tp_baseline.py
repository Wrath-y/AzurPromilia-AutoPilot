"""只读 TP 固定落点与朝向先验：优先读取官方数据表提取的精确落点，缺失点位回退到大地图实测缓存。"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import sys

VERSION = 'tp-official-v2'
_OFFICIAL_CACHE: dict | None = None
_OFFICIAL_SOURCE: str = ''

_FALLBACK_SAMPLES = {
    'sprout_valley': {
        '1407.2,239.1': {
            'session_id': '623cd7ce10a742c99317216987c654cd',
            'timestamp': 1795266504.96103,
            'actual_player_xy': [1423.4821267162279, 208.71065924136383],
            'heading_deg': 70.0,
            'heading_quality': {'source': 'minimap', 'accepted': True, 'detail': '历史小地图朝向；与落点非同帧'},
            'context': {
                'map_id': 'sprout_valley', 'camera_id': 'manual-fixed-camera',
                'speed_id': 'manual-flight-no-sprint:907:3.2768',
                'calibration_id': '623cd7ce10a742c99317216987c654cd',
                'uncertainty_world': 13.999252848405213, 'capture_timestamp': 549020.9302982,
                'actual_teleport': True, 'route_id': 'rec-05843aad51af-all',
            },
        },
    },
}


def _find_official_tp_file() -> Path | None:
    candidates = [
        Path.cwd() / 'assets' / 'map' / 'official_tables' / 'map_scale_and_tp.json',
        Path(__file__).resolve().parents[2] / 'assets' / 'map' / 'official_tables' / 'map_scale_and_tp.json',
        Path(__file__).resolve().parents[3] / 'data' / 'assets' / 'map' / 'official_tables' / 'map_scale_and_tp.json',
    ]
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        candidates.insert(0, Path(meipass) / 'assets' / 'map' / 'official_tables' / 'map_scale_and_tp.json')
    for p in candidates:
        if p.is_file():
            return p
    return None


def _load_official() -> dict:
    global _OFFICIAL_CACHE, _OFFICIAL_SOURCE
    p = _find_official_tp_file()
    key = str(p) if p is not None else ''
    if _OFFICIAL_CACHE is not None and key == _OFFICIAL_SOURCE:
        return _OFFICIAL_CACHE
    _OFFICIAL_SOURCE = key
    if p is None:
        _OFFICIAL_CACHE = {}
        return _OFFICIAL_CACHE
    try:
        _OFFICIAL_CACHE = json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        _OFFICIAL_CACHE = {}
    return _OFFICIAL_CACHE


def _parse_identity(identity: str) -> tuple[float, float] | None:
    try:
        parts = str(identity).split(',')
        if len(parts) != 2:
            return None
        x, y = float(parts[0]), float(parts[1])
        return (x, y) if math.isfinite(x) and math.isfinite(y) else None
    except (TypeError, ValueError):
        return None


def sample(map_id: str, identity: str, *, camera_id: str = 'manual-fixed-camera'):
    """按 (map_id, tp_xy) 查找官方固定 TP 精确落点与朝向；未收录的新增 TP 返回 None 交由大地图缓存兜底。"""
    xy = _parse_identity(identity)
    if xy is not None:
        doc = _load_official()
        tps = doc.get('maps', {}).get(map_id, {}).get('teleports', [])
        best = None
        best_dist = 35.0  # 实测官方图标坐标与目录点偏差 <= 0.1px，35 单位留足容差且绝不跨点
        for tp in tps:
            if tp.get('cross_map'):
                continue
            ix, iy = tp.get('icon_map_x'), tp.get('icon_map_y')
            lx, ly = tp.get('landing_map_x'), tp.get('landing_map_y')
            yaw = tp.get('landing_yaw_deg')
            if None in (ix, iy, lx, ly, yaw):
                continue
            d = math.hypot(float(ix) - xy[0], float(iy) - xy[1])
            if d < best_dist:
                best_dist = d
                best = tp
        if best is not None:
            heading_deg = round((90.0 - float(best['landing_yaw_deg'])) % 360.0, 2)
            return {
                'session_id': f'official-tp-{best.get("mark_id")}',
                'timestamp': 1800000000.0,
                'actual_player_xy': [float(best['landing_map_x']), float(best['landing_map_y'])],
                'heading_deg': heading_deg,
                'heading_quality': {
                    'source': 'official_table',
                    'accepted': True,
                    'detail': f'官方表固定TP落点与朝向（{best.get("name", "")}）',
                },
                'context': {
                    'map_id': map_id,
                    'camera_id': camera_id,
                    'uncertainty_world': 3.0,
                    'actual_teleport': True,
                    'source': 'official_table_tp',
                    'tp_name': best.get('name', ''),
                    'landing_world_y_alt': best.get('landing_world_y_alt'),
                },
                'baseline': {
                    'version': VERSION,
                    'source_kind': 'official_table_tp',
                    'map_id': map_id,
                    'tp_id': identity,
                    'consistent': True,
                },
            }
    return deepcopy(_FALLBACK_SAMPLES.get(map_id, {}).get(identity))


# 兼容历史模块直接导入 SAMPLES（如记录页/诊断回溯）
SAMPLES = _FALLBACK_SAMPLES


def official_heading_for_departure_ref(departure_ref: dict | None) -> float | None:
    """按航线起点 departure_ref 查官方固定 TP 落地朝向（精确到 0.01°），未命中返回 None。"""
    if not isinstance(departure_ref, dict):
        return None
    map_id = departure_ref.get('map_id')
    x, y = departure_ref.get('x'), departure_ref.get('y')
    if not map_id or x is None or y is None:
        return None
    try:
        identity = f'{float(x):.1f},{float(y):.1f}'
    except (TypeError, ValueError):
        return None
    entry = sample(str(map_id), identity)
    if not isinstance(entry, dict):
        return None
    if (entry.get('heading_quality') or {}).get('source') != 'official_table':
        return None
    heading = entry.get('heading_deg')
    if isinstance(heading, (int, float)) and not isinstance(heading, bool) and math.isfinite(float(heading)):
        return float(heading)
    return None
