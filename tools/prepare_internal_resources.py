"""按显式来源清单生成本机资源侧包，不自动搜集历史目录。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil


MAP_FILES = frozenset({
    'arrow_sprite_alpha.png', 'arrow_sprite_bgr.png',
    'bigmap_arrow_south.png', 'bigmap_arrow_south_mask.png',
    'minimap_arrow_south.png', 'egg_icon_rgba.png',
    'special_kibo_core8_source.png', 'patrol_species.json',
    *(f'{mid}{suffix}' for mid in ('felis', 'sprout_valley')
      for suffix in ('.json', '.png', '_display.png')),
    *(f'{folder}/{mid}.json' for folder in ('fixed_sites', 'habitats')
      for mid in ('felis', 'sprout_valley')),
    'patrol_points_felis.json', 'patrol_points_sprout_valley.json',
})
TEMPLATE_FILES = frozenset({'assets/coco_annotations.json', 'assets/images/char_button-1.png'})
OCR_FILES = frozenset({'det/det.onnx', 'rec/rec.onnx', 'ppocrv5_dict.txt'})
ORIGINS = frozenset({'project_generated', 'user_capture', 'map_website', 'third_party_ocr'})


def _file(root, relative):
    path = root
    for part in (None, *PurePosixPath(relative).parts):
        if part is not None:
            path /= part
        if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
            raise ValueError('不复制链接资源')
    if not path.is_file():
        raise ValueError('清单中的资源不存在')
    return path


def _digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _entry(item, source, models):
    if not isinstance(item, dict) or set(item) != {'path', 'sha256', 'size', 'origin', 'evidence'}:
        raise ValueError('资源项需要路径、大小、哈希、来源及制作证据')
    relative = item['path']
    if (not isinstance(relative, str) or not relative or '\\' in relative or ':' in relative
            or any(ord(char) < 32 for char in relative)
            or str(PurePosixPath(relative)) != relative
            or PurePosixPath(relative).is_absolute() or '..' in PurePosixPath(relative).parts):
        raise ValueError('资源路径无效')
    origin, evidence = item['origin'], item['evidence']
    if not isinstance(origin, str) or origin not in ORIGINS:
        raise ValueError('资源来源无效')
    if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 2048:
        raise ValueError('缺少资源制作或获取证据')
    if type(item['size']) is not int or not 0 < item['size'] <= 1024 ** 3:
        raise ValueError('资源大小无效')
    if not isinstance(item['sha256'], str) or not re.fullmatch('[a-f0-9]{64}', item['sha256']):
        raise ValueError('资源哈希无效')
    if relative.startswith('local-ocr/') and relative[10:] in OCR_FILES:
        if origin != 'third_party_ocr':
            raise ValueError('OCR资源必须保留第三方来源')
        path, group = _file(models, relative[10:]), 'ocr'
    elif relative in TEMPLATE_FILES:
        if origin not in ('user_capture', 'project_generated'):
            raise ValueError('界面模板必须来自明确授权的捕获或重建')
        path, group = _file(source, relative), 'templates'
    elif relative.startswith('assets/map/'):
        name = relative[11:]
        portrait = re.fullmatch(r'portraits/[A-Za-z0-9_-]+\.(?:png|webp)', name) or name == 'portraits/manifest.json'
        if name not in MAP_FILES and not portrait:
            raise ValueError('资源不在运行白名单中')
        if origin == 'third_party_ocr':
            raise ValueError('地图资源来源与类型不符')
        path = _file(source, relative)
        group = ('icons' if portrait else 'sprout_valley' if 'sprout_valley' in name
                 else 'felis' if 'felis' in name else 'map-common')
    else:
        raise ValueError('资源不在运行白名单中；界面模板必须独立重建后另行接入')
    identity = _identity(path)
    if identity[2] != item['size'] or _digest(path) != item['sha256'] or _identity(path) != identity:
        raise ValueError('资源大小或哈希不符，或校验期间发生变化')
    return path, group, identity


def prepare(source, models, output, *, manifest=None):
    if manifest is None:
        raise ValueError('必须提供逐文件来源清单，禁止自动收集目录')
    source, models, output = (Path(path).absolute() for path in (source, models, output))
    if output.exists():
        raise ValueError('资源测试输出已存在，拒绝覆盖')
    manifest = Path(manifest)
    if manifest.stat().st_size > 1024 * 1024:
        raise ValueError('资源清单过大')
    data = json.loads(manifest.read_text(encoding='utf-8'))
    if (not isinstance(data, dict) or set(data) != {'schema', 'files'}
            or type(data['schema']) is not int or data['schema'] != 1
            or not isinstance(data['files'], list) or not 0 < len(data['files']) <= 512):
        raise ValueError('资源清单格式无效')
    checked, seen = [], set()
    for item in data['files']:
        path, group, identity = _entry(item, source, models)
        key = item['path'].casefold()
        if key in seen:
            raise ValueError('资源路径重复')
        seen.add(key)
        checked.append((item, path, group, identity))
    labels = {'felis': '弗利斯地图与定位参考', 'sprout_valley': '新芽山谷地图与定位参考',
              'map-common': '地图通用识别参考', 'ocr': 'OCR文字识别模型', 'icons': '栖息地与发现图标',
              'templates': '界面与图标识别模板'}
    packages = {}
    output.mkdir(parents=True)
    for item, path, group, identity in checked:
        if _identity(path) != identity:
            raise ValueError('校验后的资源发生变化')
        bundled = f'resources/bundles/{group}/{len(packages.get(group, {}).get("files", []))}{path.suffix}'
        target = output / bundled
        target.parent.mkdir(parents=True, exist_ok=True)
        with path.open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        if _digest(target) != item['sha256'] or _identity(path) != identity:
            raise ValueError('复制期间资源发生变化，侧包不可使用')
        package = packages.setdefault(group, dict(
            id='internal-' + group, label=labels[group] + '（本机测试）', version='v2',
            kind='map' if group in ('felis', 'sprout_valley', 'map-common') else group,
            required=group not in ('icons', 'sprout_valley'), source_url='本机来源清单',
            license_note='来源声明不等于许可；仅本机测试，未批准公开再分发', files=[]))
        package['files'].append(dict(path=item['path'], size=item['size'], sha256=item['sha256'],
                                     bundled_path=bundled))
    for group, package in packages.items():
        if all(item['origin'] == 'map_website' for item, _, key, _ in checked if key == group):
            package['source_url'] = 'https://ap-map.csxylic.com/'
    catalog = dict(schema=1, version='internal-local-v2', download_hosts=[], packages=list(packages.values()),
                   notice='仅显式来源清单资源；未配置远程下载地址。')
    (output / 'resources/setup-catalog.json').write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / 'internal-resource-manifest.json').write_text(
        json.dumps(dict(redistribution='not_approved', files=data['files']), ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--ocr-model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resource-manifest', type=Path, required=True)
    args = parser.parse_args()
    catalog = prepare(args.source, args.ocr_model_dir, args.output, manifest=args.resource_manifest)
    print(json.dumps(dict(packages=len(catalog['packages'])), ensure_ascii=False))


if __name__ == '__main__':
    main()
