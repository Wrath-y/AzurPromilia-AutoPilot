"""在新目录只走目录内公开瓦片线路，验证生产下载、安装及两图解码。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
TILE_HOST = 'ap-tiles.csxylic.com'
MAPS = {'map-felis': 'felis', 'map-sprout-valley': 'sprout_valley'}


def public_catalog(raw):
    """仅隔离验证用投影；原目录与安装器默认来源顺序不变。"""
    from copy import deepcopy
    from urllib.parse import urlsplit
    from skibo.map_download import tile_urls

    catalog = deepcopy(raw)
    if len(catalog['packages']) != len(MAPS) or {p['id'] for p in catalog['packages']} != MAPS.keys():
        raise ValueError('不是预期的两图目录。')
    for package in catalog['packages']:
        entry, = package['files']
        if entry['kind'] != 'tile_recipe' or entry['path'] != f"assets/map/{MAPS[package['id']]}.png":
            raise ValueError('两图瓦片输出不符。')
        entry['tiles'].pop('archive', None)
        for tile in entry['tiles']['files']:
            for url in tile_urls(tile):
                u = urlsplit(url)
                if not (u.scheme == 'https' and u.hostname == TILE_HOST and not u.query
                        and u.username is None and u.password is None and not u.fragment):
                    raise ValueError('验证只允许既有公开瓦片源。')
    catalog['download_hosts'] = [TILE_HOST]
    return catalog


def verify(output, definitions, *, timeout):
    from skibo.resource_setup import ResourceSetup, safe_path

    output = output.resolve()
    output.relative_to(ROOT / 'out')
    if output == ROOT / 'out':
        raise ValueError('请在 out 下指定新的独立目录。')
    # 不跟随交付目录链接；只读两份定义，不复制任何底图或缓存。
    sources = {mid: safe_path(definitions, f'{mid}.json') for mid in MAPS.values()}
    raw = json.loads((ROOT/'resources/setup-catalog.json').read_bytes())
    catalog = public_catalog(raw)
    output.mkdir(exist_ok=False)
    data, program = output/'中文空地图数据', output/'验证程序资源'
    maps = data/'assets/map'
    maps.mkdir(parents=True)
    (program/'resources').mkdir(parents=True)
    (program/'resources/setup-catalog.json').write_text(json.dumps(catalog), encoding='utf-8')
    for mid, path in sources.items():
        (maps/f'{mid}.json').write_bytes(path.read_bytes())
    service = ResourceSetup(data, program, readonly=False)
    result = dict(scope='current_source_public_tiles_not_frozen_exe', game_io=False, archive_requested=False,
                  fresh_empty_cache=not (data/'resource_setup').exists(), actual_download_attempted=False,
                  maps=[], ok=False)
    started = time.monotonic()
    try:
        if service.status()['catalog_status'] != 'ready':
            raise ValueError('公开瓦片目录未通过生产校验。')
        service.start(list(MAPS))
        result['actual_download_attempted'] = True
        last = None
        while True:
            state = service.status()
            progress = state['progress']
            marker = (state['status'], progress.get('tiles_completed',0)//32, progress.get('phase'))
            if marker != last:
                print(f"{marker[0]} {progress.get('tiles_completed',0)}/512 {marker[2]}", flush=True)
                last = marker
            if state['status'] not in ('running','cancelling'):
                break
            if time.monotonic()-started >= timeout:
                service.cancel()
                result['timeout'] = True
                break
            time.sleep(.5)
        result.update(status=state['status'], error=state.get('error'), progress=progress)
        result['worker_closed'] = service.close(timeout=20.)
        if state['status'] == 'completed' and result['worker_closed']:
            # 拼图与 OpenCV 解码错开，避免同时保留两套编码器内存。
            from skibo.live_setup import navigation_image_shape
            from src.map.map_data import load_map

            for package in catalog['packages']:
                mid = MAPS[package['id']]
                entry, = package['files']
                path = safe_path(data,entry['path'])
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream,'sha256').hexdigest()
                shape = navigation_image_shape(load_map(maps/f'{mid}.json'))
                per_map = progress['packages'][package['id']]
                ok = (digest==entry['sha256'] and path.stat().st_size==entry['size'] and shape==(8192,8192,3)
                      and per_map.get('tiles_completed')==256 and per_map.get('network_bytes',0)>0)
                result['maps'].append(dict(id=mid, bytes=path.stat().st_size,sha256=digest,
                                            navigation_shape=shape,ok=ok))
            result['ok'] = len(result['maps']) == len(MAPS) and all(m['ok'] for m in result['maps'])
    finally:
        if 'worker_closed' not in result:
            result['worker_closed'] = service.close(timeout=20.)
        result['ok'] = result['ok'] and result['worker_closed']
        result['elapsed_seconds'] = round(time.monotonic()-started,2)
        (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--definitions', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=480.)
    args = parser.parse_args()
    if not 0 < args.timeout <= 1800:
        parser.error('timeout 必须在 0–1800 秒之间。')
    sys.path.insert(0,str(ROOT))
    from tools.offline_resources import limit_process_memory
    # 8192² RGB canvas + Pillow 分配余量与 OpenCV 解码；不修改程序本身的限制。
    if not limit_process_memory(1024)['enforced']:
        raise RuntimeError('无法启用资源复验内存限制。')
    return 0 if verify(args.output,args.definitions,timeout=args.timeout)['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
