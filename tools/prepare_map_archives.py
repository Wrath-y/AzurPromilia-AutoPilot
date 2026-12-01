"""纯离线校验网站瓦片清单并生成固定版本ZIP；不下载、不发布、不修改源目录。"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import stat
import sys
import zipfile

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skibo.map_archive import MAX_ARCHIVE_BYTES, _plain_path, archive_source
from skibo.map_download import validate_recipe, validated_tile

MAPS = ('felis', 'sprout_valley')
FIXED_TIME = (1980, 1, 1, 0, 0, 0)
SOURCE_URL = 'https://ap-map.csxylic.com/'


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode('utf-8')


def load_recipe(source, map_id, *, columns=16, rows=16, tile_size=512):
    """只读真实逐瓦片manifest；本地路径必须严格匹配坐标，不猜测缺失身份。"""
    source = _plain_path(source)
    if map_id not in MAPS:
        raise ValueError('地图身份无效')
    manifest_path = _plain_path(source / map_id / 'tiles-manifest.json')
    if manifest_path.stat().st_size > 1024 * 1024:
        raise ValueError('瓦片来源清单超限')
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or type(manifest.get('schema')) is not int
            or manifest['schema'] != 1 or manifest.get('source_url') != SOURCE_URL):
        raise ValueError('瓦片来源清单格式或来源无效')
    recipe = dict(width=columns * tile_size, height=rows * tile_size,
                  tile_size=tile_size, files=deepcopy(manifest.get('files')))
    validate_recipe({'tiles': recipe}, validate_url=lambda url: None, max_bytes=MAX_ARCHIVE_BYTES)
    recipe['files'].sort(key=lambda tile: (tile['y'], tile['x']))
    for tile in recipe['files']:
        if tile.get('path') != f"{map_id}/{tile['x']}_{tile['y']}.webp":
            raise ValueError('瓦片来源路径与地图坐标不符')
        _plain_path(source / tile['path'])
    provenance = dict(path=f'{map_id}/tiles-manifest.json', size=len(raw),
                      sha256=hashlib.sha256(raw).hexdigest(), source_url=manifest['source_url'])
    return recipe, provenance


def write_archive(recipe, source, destination):
    """按(y,x)顺序和固定时间写ZIP_STORED；逐块核SHA/WEBP，不创建整张图。"""
    validate_recipe({'tiles': recipe}, validate_url=lambda url: None, max_bytes=MAX_ARCHIVE_BYTES)
    source, destination = _plain_path(source), _plain_path(destination)
    try:
        with destination.open('xb') as handle:
            with zipfile.ZipFile(handle, 'w', compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
                for tile in sorted(recipe['files'], key=lambda item: (item['y'], item['x'])):
                    # load_recipe已核具体地图路径；独立调用此helper仍不可读任意路径。
                    relative = tile.get('path')
                    expected = {f"{map_id}/{tile['x']}_{tile['y']}.webp" for map_id in MAPS}
                    if not isinstance(relative, str) or relative not in expected:
                        raise ValueError('瓦片来源路径无效')
                    path = _plain_path(source / relative)
                    if path.stat().st_size != tile['size']:
                        raise ValueError('瓦片来源大小不符')
                    with path.open('rb') as tile_file:
                        raw = tile_file.read(tile['size'] + 1)
                    with validated_tile(raw, tile, recipe['tile_size']):
                        pass
                    info = zipfile.ZipInfo(f"tiles/{tile['x']}_{tile['y']}.webp", FIXED_TIME)
                    info.create_system = 3
                    info.external_attr = (stat.S_IFREG | 0o644) << 16
                    info.compress_type = zipfile.ZIP_STORED
                    archive.writestr(info, raw)
    except BaseException:
        # 只清理本次独占创建的文件，不动已有输出。
        if 'handle' in locals():
            destination.unlink(missing_ok=True)
        raise
    digest = hashlib.sha256()
    with destination.open('rb') as handle:
        for chunk in iter(lambda: handle.read(128 * 1024), b''):
            digest.update(chunk)
    identity = dict(size=destination.stat().st_size, sha256=digest.hexdigest(), urls=[])
    checked = deepcopy(recipe)
    checked['archive'] = identity
    with archive_source({'tiles': checked}, destination) as fetch:
        for tile in checked['files']:
            fetch(tile)
    return identity


def prepare(source, output, version, *, columns=16, rows=16, tile_size=512):
    """生产默认严格16×16/512；小网格参数仅供合成离线helper测试。"""
    if not isinstance(version, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}', version):
        raise ValueError('归档固定版本无效')
    source, output = _plain_path(source), _plain_path(output)
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('归档输出不能覆盖或包含来源目录')
    # 先读两图清单；输出必须全新，不复用失败产物或用户目录。
    recipes = {map_id: load_recipe(source, map_id, columns=columns, rows=rows, tile_size=tile_size)
               for map_id in MAPS}
    output.mkdir(parents=True, exist_ok=False)
    maps = []
    for map_id, (recipe, provenance) in recipes.items():
        name = f'apap-map-{map_id}-{version}.zip'
        identity = write_archive(recipe, source, output / name)
        recipe['archive'] = identity
        maps.append(dict(id=map_id, version=version, path=name, tiles=recipe,
                         source_manifest=provenance, origin='map_website', source_url=SOURCE_URL,
                         redistribution='not_approved', compatibility='requires_independent_validation'))
    manifest = dict(schema=1, version=version, maps=maps,
                    note='离线固定瓦片快照；ZIP内仅tiles，来源说明独立保存。urls为空，不代表可匿名下载或获再分发许可。')
    (output / 'archives-manifest.json').write_bytes(_json_bytes(manifest))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='website-maps-01根目录，只读')
    parser.add_argument('--output', required=True, type=Path, help='全新输出目录，不覆盖已有目录')
    parser.add_argument('--version', required=True, help='固定版本标识，进入ZIP文件名')
    args = parser.parse_args(argv)
    result = prepare(args.source, args.output, args.version)
    print(json.dumps(dict(output=str(args.output.absolute()), maps=[
        dict(id=item['id'], path=item['path'], **item['tiles']['archive']) for item in result['maps']
    ]), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
