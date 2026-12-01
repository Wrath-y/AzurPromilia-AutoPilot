"""为地图底图构建瓦片金字塔（cache/map_tiles/<map_id>/）。

用法::

    .venv\\Scripts\\python.exe tools\\build_map_tiles.py            # 全部地图
    .venv\\Scripts\\python.exe tools\\build_map_tiles.py felis      # 指定地图
    .venv\\Scripts\\python.exe tools\\build_map_tiles.py --force    # 强制重建

源图选取：
* 默认优先用原图（``felis.png`` 8192×8192，与 ``world_size`` 1:1）。
* ``--flat`` 模式用 ``<stem>_display.png``（4096），只切**单层**，默认 **PNG 无损**，
  拼起来正好是完整 4096，不降采样、不压缩。
画布按 ``world_size`` 归一化绘制，换源图不会改变世界坐标映射。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.map.map_data import load_maps                      # noqa: E402
from src.map.map_tiles import (TILE, TileIndex, build_tiles, needs_rebuild)  # noqa: E402


def source_size(path: Path) -> tuple[int, int]:
    """只读取图像尺寸，不解码整图。"""
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def level_for_source(width: int, height: int, tile: int = TILE) -> int:
    """按源图分辨率定最高层：256*2^z 刚好覆盖源图。"""
    import math
    return max(0, int(math.ceil(math.log2(max(width, height) / float(tile)))))


def pick_source(world_map, prefer_display: bool = False) -> Path | None:
    """选源图：默认优先原图；--flat 模式优先 4096 display 图。"""
    base = world_map.base_image_path
    if base is None:
        return None
    if prefer_display:
        thumb = base.with_name(f'{base.stem}_display.png')
        if thumb.is_file():
            return thumb
        return base if base.is_file() else None
    if base.is_file():
        return base
    thumb = base.with_name(f'{base.stem}_display.png')
    return thumb if thumb.is_file() else None


def main() -> int:
    ap = argparse.ArgumentParser(description='构建地图瓦片金字塔')
    ap.add_argument('map_id', nargs='*', help='地图 id（文件名去掉 .json）；省略=全部')
    ap.add_argument('--force', action='store_true', help='忽略指纹，强制重建')
    ap.add_argument('--display-output', type=Path, help='在新的独立目录生成512显示金字塔（低层先），不写旧cache')
    ap.add_argument('--quality', type=int, default=95,
                    help='JPEG/WebP 质量（默认 95；JPEG 另强制 4:4:4 色度采样）')
    ap.add_argument('--format', dest='fmt', default='jpg',
                    choices=['jpg', 'png', 'webp'], help='瓦片编码格式（默认 jpg）')
    ap.add_argument('--lossless', action='store_true',
                    help='webp 无损（quality=101）；png 本身即无损')
    ap.add_argument('--tile', type=int, default=512,
                    help='瓦片边长（默认 512）')
    ap.add_argument('--flat', action='store_true',
                    help='单层无损瓦片：用 4096 display 源、PNG 只切一层，'
                         '拼起来 = 完整 4096，不降采样、不压缩（性能优先可改用 --tile 256）')
    args = ap.parse_args()

    maps = load_maps(ROOT / 'assets' / 'map')
    if not maps:
        print('未找到任何地图定义')
        return 1

    targets = []
    for m in maps:
        mid = m.source_path.stem if m.source_path else (m.name or 'map')
        if args.map_id and mid not in args.map_id:
            continue
        targets.append((mid, m))

    if not targets:
        print(f'没有匹配的地图；可用：{[m.source_path.stem for _, m in [(a, b) for a, b in [(x.source_path.stem, x) for x in maps]]]}')
        return 1

    if args.display_output:
        from skibo.map_display import MapDisplay
        import json
        if args.display_output.exists():
            ap.error('--display-output必须是尚不存在的新目录')
        service = MapDisplay(ROOT, catalog=ROOT / 'resources/setup-catalog.json', output=args.display_output)
        jobs = []
        try:
            for mid, world in targets:
                source = pick_source(world)
                if source:
                    jobs.append(service.request(mid, source, world.world_size or [8192, 8192]))
            while any(service.status(job)['state'] == 'preparing' for job in jobs):
                time.sleep(.05)
            print(json.dumps(dict(maps=[service.status(job) for job in jobs], stats=service.stats), ensure_ascii=False))
            return 0 if jobs and all(service.status(job)['state'] == 'ready' for job in jobs) else 1
        finally:
            service.close()

    ok = 0
    tile = int(args.tile)
    use_flat = bool(args.flat)
    fmt = 'png' if use_flat and args.fmt == 'jpg' else args.fmt
    levels = 1 if use_flat else None
    for mid, m in targets:
        src = pick_source(m, prefer_display=use_flat)
        if src is None:
            print(f'[{mid}] 跳过：没有可用底图')
            continue
        ws = list(m.world_size or [8192, 8192])
        sw, sh = source_size(src)
        max_z = level_for_source(sw, sh, tile)
        index = TileIndex(ROOT, mid, ws, max_z=max_z, tile=tile)
        if not args.force and not needs_rebuild(index, src, fmt):
            print(f'[{mid}] 已是最新（{index.dir}），跳过')
            ok += 1
            continue
        t0 = time.time()
        print(f'[{mid}] 生成瓦片：源 {src.name}  world_size={ws}  max_z={index.max_z}')
        meta = build_tiles(src, index, quality=args.quality, fmt=fmt,
                           lossless=args.lossless, levels=levels,
                           log=lambda msg: print(f'    {msg}', flush=True))
        size = sum(p.stat().st_size for p in index.dir.rglob('*.*')
                   if p.suffix.lower() in ('.jpg', '.png', '.webp'))
        print(f'[{mid}] 完成：{meta["tiles"]} 块 / {size/1024/1024:.1f} MB / '
              f'{time.time()-t0:.1f}s → {index.dir}')
        ok += 1
    print(f'=== 完成 {ok}/{len(targets)} ===')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
