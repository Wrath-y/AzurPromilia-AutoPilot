"""Full-map elevation field loader & point altitude (z) enrichment."""
from __future__ import annotations

import json
import math
from pathlib import Path

from src.map.terrain import load_terrain_heightmap, sample_terrain_map


def load_elevation_field(root: Path, map_id: str) -> dict | None:
    th = load_terrain_heightmap(root, map_id)
    p = root / 'assets' / 'map' / 'elevation' / f'{map_id}.json'
    field = None
    if p.exists():
        try:
            field = json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            field = None
    if th is not None:
        if field is None:
            field = {}
        field = {**field, 'terrain': th}
    return field


def sample_elevation(field: dict | None, x: float, y: float) -> float | None:
    if not field:
        return None
    use_grid_first = bool(field.get('fused')) or int(field.get('cols') or 0) >= 200
    if not use_grid_first and 'terrain' in field:
        v = sample_terrain_map(field['terrain'], x, y)
        if v is not None:
            return v
    try:
        x_min, y_min, x_max, y_max = field['bounds']
        cols, rows = int(field['cols']), int(field['rows'])
        grid = field['grid']
        if cols < 2 or rows < 2 or not grid:
            raise ValueError('empty grid')
        fx = max(0.0, min(cols - 1.0, ((float(x) - x_min) / (x_max - x_min)) * (cols - 1)))
        fy = max(0.0, min(rows - 1.0, ((y_max - float(y)) / (y_max - y_min)) * (rows - 1)))
        c0, r0 = int(fx), int(fy)
        c1, r1 = min(cols - 1, c0 + 1), min(rows - 1, r0 + 1)
        tx, ty = fx - c0, fy - r0
        v = (grid[r0][c0] * (1.0 - tx) + grid[r0][c1] * tx) * (1.0 - ty) + (grid[r1][c0] * (1.0 - tx) + grid[r1][c1] * tx) * ty
        return round(v, 1) if math.isfinite(v) else None
    except Exception:
        if 'terrain' in field:
            return sample_terrain_map(field['terrain'], x, y)
        return None


def enrich_points_with_z(points: list[dict], field: dict | None) -> list[dict]:
    if not field or not points:
        return points
    out = []
    for p in points:
        if not isinstance(p, dict) or 'x' not in p or 'y' not in p:
            out.append(p)
            continue
        z = sample_elevation(field, p['x'], p['y'])
        out.append({**p, 'z': z} if z is not None else p)
    return out
