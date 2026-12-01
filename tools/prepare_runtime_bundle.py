"""新建通用资源随包、仅两图联网下载的本机验收副本。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.prepare_internal_test_bundle import (
    _absolute, _info, _json, _catalog, _manifest, _tree, _copy, _path,
    _directories_unchanged, _unchanged,
)

MAP_IMAGES = frozenset('assets/map/' + mid + suffix
                       for mid in ('felis', 'sprout_valley')
                       for suffix in ('.png', '_display.png'))


def prepare(bundle, sidecar, output):
    bundle, sidecar, output = map(_absolute, (bundle, sidecar, output))
    for root in (bundle, sidecar):
        _info(root)
        if output.is_relative_to(root) or root.is_relative_to(output):
            raise ValueError('输出不得与输入嵌套')
    if _info(output, missing=True) is not None:
        raise ValueError('输出已存在')
    catalog_file, catalog = _json(_path(sidecar, 'resources/setup-catalog.json'))
    entries = _catalog(catalog, sidecar)
    provenance_file, provenance = _json(_path(sidecar, 'internal-resource-manifest.json'))
    _manifest(provenance, sidecar, entries)
    resource_dirs, resource_files = _tree(_path(sidecar, 'resources/bundles'))
    expected = {entry['bundled_path'][len('resources/bundles/'):]: entry for entry in entries.values()}
    if set(resource_files) != set(expected):
        raise ValueError('侧包文件有缺项或额外内容')
    for relative, checked in resource_files.items():
        entry = expected[relative]
        if checked.size != entry['size'] or checked.sha256 != entry['sha256']:
            raise ValueError('侧包大小或哈希不符')
    builtin = [row for row in provenance['files'] if row['path'] not in MAP_IMAGES]
    dirs, files = _tree(bundle)
    required = {'AzurPromilia-AutoPilot.exe', 'APAP-实机.exe',
                '_internal/resources/setup-catalog.json', '_internal/assets/brand/apap.ico',
                '_internal/frontend/dist/apap-icon.png', '_internal/frontend/dist/apap.ico'}
    if not required <= set(files):
        raise ValueError('缺少程序入口或品牌资源')
    reserved = {'_internal/builtin-resource-manifest.json', 'runtime-bundle-manifest.json', '开始使用.txt',
                *[row['path'] for row in builtin]}
    if set(files) & reserved or any(path.startswith(('_internal/resources/bundles/', 'local-ocr/', 'configs/')) for path in files):
        raise ValueError('基础包包含重复资源或用户数据')
    _, downloads = _json(_path(bundle, '_internal/resources/setup-catalog.json'))
    if downloads.get('schema') != 1 or {row.get('id') for row in downloads.get('packages', [])} != {'map-felis', 'map-sprout-valley'}:
        raise ValueError('程序必须仅登记两张地图下载')
    checked_all = [catalog_file, provenance_file, *resource_files.values(), *files.values()]
    for checked in checked_all:
        _unchanged(checked)
    output.mkdir(parents=True, exist_ok=False)
    try:
        for relative in dirs:
            if relative:
                _path(output, relative).mkdir(exist_ok=True)
        for relative, checked in files.items():
            _copy(checked, _path(output, relative))
        for row in builtin:
            entry = entries[row['path'].casefold()]
            checked = resource_files[entry['bundled_path'][len('resources/bundles/'):]]
            target = _path(output, row['path'])
            target.parent.mkdir(parents=True, exist_ok=True)
            _copy(checked, target)
        manifest = _path(output, '_internal/builtin-resource-manifest.json')
        with manifest.open('x', encoding='utf-8') as handle:
            json.dump({'redistribution': 'not_approved', 'files': builtin}, handle, ensure_ascii=False, indent=2)
        _path(output, '开始使用.txt').write_text(
            '完整解压到可写目录，双击 APAP-实机.exe，允许管理员权限。\n'
            '模板、通用识别、栖息地/发现图标和OCR已随包提供，不需要另行下载。\n'
            '首次在运行资源页面选择弗利斯或新芽地图下载；至少一图完成后重启软件。\n'
            '选地图、勾选航线、点开始；设置自动保存，没有保存按钮。\n'
            '游戏1920×1080，小地图北向锁定。先验证一条短航线、暂停/继续/停止，再扩大连续测试。\n'
            'AzurPromilia-AutoPilot.exe仅演示；APAP-实机.exe才连接真实引擎，不自动开始任务。\n'
            '本包供本机测试，不代表真实巡航稳定性验收或资源公开分发批准。\n', encoding='utf-8')
        for checked in checked_all:
            _unchanged(checked)
        _directories_unchanged(resource_dirs)
        _directories_unchanged(dirs)
        _, copied = _tree(output)
        with _path(output, 'runtime-bundle-manifest.json').open('x', encoding='utf-8') as handle:
            json.dump({'schema': 1, 'redistribution': 'not_approved', 'builtin_files': len(builtin),
                       'download_maps': ['felis', 'sprout_valley'],
                       'files': [{'path': name, 'size': checked.size, 'sha256': checked.sha256}
                                 for name, checked in sorted(copied.items())]}, handle, ensure_ascii=False, indent=2)
        return {'files': len(copied), 'builtin_files': len(builtin), 'map_images_bundled': False}
    except Exception:
        shutil.rmtree(output)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('bundle', 'sidecar', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.bundle, args.sidecar, args.output), ensure_ascii=False))


if __name__ == '__main__':
    main()
