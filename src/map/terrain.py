"""游戏地形高度图加载与双线性插值查询（来自 terrain_heightmaps.json）。"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

_DEFAULT_WORLD_MAP_TRANSFORMS = {
    'sprout_valley': {'scale': 3.900952, 'ox': 11.0, 'oz': -44.0},
    'felis': {'scale': 3.2768, 'ox': 600.0, 'oz': 600.0},
}
_RAW_CACHE: dict[str, bytes] = {}


def _load_transform(root: Path, map_id: str) -> dict:
    scale_file = root / 'assets' / 'map' / 'official_tables' / 'map_scale_and_tp.json'
    if scale_file.is_file():
        try:
            m = json.loads(scale_file.read_text(encoding='utf-8')).get('maps', {}).get(map_id, {})
            sc = float(m.get('px_per_meter_x') or 0.0)
            off = m.get('map_offset_world') or ()
            if sc > 0 and len(off) >= 2:
                return {'scale': sc, 'ox': float(off[0]), 'oz': float(off[1])}
        except Exception:
            pass
    return dict(_DEFAULT_WORLD_MAP_TRANSFORMS.get(map_id, {'scale': 1.0, 'ox': 0.0, 'oz': 0.0}))


def _decode_raw(th: dict) -> bytes | None:
    d_str = th.get('d')
    if not d_str:
        return None
    mid = str(th.get('map_id', ''))
    cached = _RAW_CACHE.get(mid)
    if cached is not None and len(cached) >= int(th.get('w', 0)) * int(th.get('h', 0)):
        return cached
    raw = base64.b64decode(d_str)
    if mid:
        _RAW_CACHE[mid] = raw
    return raw


def load_terrain_heightmap(root: Path, map_id: str) -> dict | None:
    p = root / 'assets' / 'map' / 'official_tables' / 'terrain_heightmaps.json'
    if not p.is_file():
        return None
    try:
        t = json.loads(p.read_text(encoding='utf-8')).get('maps', {}).get(str(map_id))
        if not t or not t.get('d'):
            return None
        w, h = int(t['w']), int(t['h'])
        raw = base64.b64decode(t['d'])
        if len(raw) < w * h or w < 2 or h < 2:
            return None
        _RAW_CACHE[str(map_id)] = raw
        tf = _load_transform(root, str(map_id))
        return {
            'map_id': str(map_id),
            'x0': float(t['x0']),
            'z0': float(t['z0']),
            'cell': float(t['cell']),
            'w': w,
            'h': h,
            'min': float(t['min']),
            'step': float(t['step']),
            'd': t['d'],
            **tf,
        }
    except Exception:
        return None


def sample_terrain_world(th: dict | None, wx: float, wz: float) -> float | None:
    if not th:
        return None
    try:
        w, h = int(th['w']), int(th['h'])
        raw = _decode_raw(th)
        if not raw or len(raw) < w * h:
            return None
        fx = max(0.0, min(w - 1.0, (float(wx) - float(th['x0'])) / float(th['cell'])))
        fz = max(0.0, min(h - 1.0, (float(wz) - float(th['z0'])) / float(th['cell'])))
        c0 = min(w - 2, int(fx))
        r0 = min(h - 2, int(fz))
        tx, tz = fx - c0, fz - r0
        mn, st = float(th['min']), float(th['step'])
        v00 = mn + raw[c0 * h + r0] * st
        v10 = mn + raw[(c0 + 1) * h + r0] * st
        v01 = mn + raw[c0 * h + (r0 + 1)] * st
        v11 = mn + raw[(c0 + 1) * h + (r0 + 1)] * st
        v = (v00 * (1.0 - tx) + v10 * tx) * (1.0 - tz) + (v01 * (1.0 - tx) + v11 * tx) * tz
        return round(v, 1) if math.isfinite(v) else None
    except Exception:
        return None


def sample_terrain_map(th: dict | None, map_x: float, map_y: float) -> float | None:
    if not th:
        return None
    sc = float(th.get('scale', 1.0) or 1.0)
    wx = float(map_x) / sc + float(th.get('ox', 0.0))
    wz = float(map_y) / sc + float(th.get('oz', 0.0))
    return sample_terrain_world(th, wx, wz)
