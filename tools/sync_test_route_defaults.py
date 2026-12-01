"""从明确指定的上一轮试用数据根同步已有默认航线；不改用户库和活动选择。"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.map.map_data import MapRegistry
from src.map.daily_patrol import map_identity
from src.map.patrol_routes import validate_route

BASELINE = ROOT / 'special_kibo_outputs/patrol_routes_baseline.json'


def merge(base, saved, worlds):
    if base.get('schema_version') != 1 or saved.get('schema_version') != 1:
        raise ValueError('只支持 schema_version 1')
    merged = deepcopy(base)
    changes = {}
    for mid, state in merged['maps'].items():
        if mid not in worlds:
            raise ValueError(f'缺少配套地图定义：{mid}')
        updates = saved['maps'].get(mid, {}).get('routes', {})
        for rid, old in state['routes'].items():
            new = updates.get(rid, old)
            route = validate_route(new, worlds[mid])
            if route.route_id != rid:
                raise ValueError(f'航线键与 ID 不符：{mid}/{rid}')
            if new != old:
                # 只保留已知 schema 字段，不把实验日志/其他用户字段带进基线。
                canonical = route.to_dict()
                if canonical != validate_route(old, worlds[mid]).to_dict():
                    state['routes'][rid] = canonical
                    changes.setdefault(mid, []).append(rid)
    return merged, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-data-root', required=True, type=Path)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = args.from_data_root.resolve(strict=True)
    source = root / 'special_kibo_outputs/patrol_routes.json'
    if source.resolve() == BASELINE or not source.is_file():
        raise ValueError('必须指定已保存航线的测试副本，不能用空目录或基线代替')
    saved, before = source.read_bytes(), BASELINE.read_bytes()
    registry = MapRegistry(root / 'assets/map')
    worlds = {map_identity(world): world for name in registry.names() if (world := registry.get(name))}
    merged, changes = merge(json.loads(before), json.loads(saved), worlds)
    after = ((json.dumps(merged, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
             if changes else before)
    if args.apply and changes:
        with tempfile.NamedTemporaryFile(dir=BASELINE.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(after)
            f.flush()
            os.fsync(f.fileno())
        try:
            if source.read_bytes() != saved or BASELINE.read_bytes() != before:
                raise ValueError('校验期间航线发生变化；未替换基线，请重新读取')
            os.replace(temp, BASELINE)
        finally:
            temp.unlink(missing_ok=True)
    print(json.dumps(dict(changes=changes, source_sha256=sha256(saved).hexdigest(),
                          baseline_sha256=sha256(after).hexdigest(), applied=bool(changes and args.apply)),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
