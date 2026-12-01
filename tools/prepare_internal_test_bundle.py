"""新建带资源侧包的本机测试副本，不修改原EXE制品或用户数据。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys

# 保持直接执行 tools/脚本.py 的命令行入口；仅导入纯函数，不构造资源服务。
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from skibo.resource_setup import IDENTITY, MAX_BYTES, install_path, safe_path
from tools.prepare_internal_resources import ORIGINS

CATALOG = 'resources/setup-catalog.json'
RESOURCE_MANIFEST = 'internal-resource-manifest.json'
INTERNAL_MANIFEST = '_internal/' + RESOURCE_MANIFEST
BUNDLES = 'resources/bundles'
TEST_MANIFEST = 'internal-test-manifest.json'
NOTICE = '本机资源测试说明.txt'


def _absolute(value):
    path = Path(value)
    if '..' in path.parts or any(ord(char) < 32 for char in str(path)):
        raise ValueError('目录路径无效')
    path = path.absolute()
    if path.drive.startswith('\\\\'):
        raise ValueError('不接受远程目录入口')
    return path


def _info(path, *, missing=False):
    """在任何resolve/open之前，从盘符到目标逐层lstat，拒绝所有reparse。"""
    current = Path(path.anchor)
    parts = path.parts[1:]
    for index, part in enumerate((None, *parts)):
        if part is not None:
            current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if missing:
                return None
            raise ValueError('组包输入路径不存在') from None
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or getattr(current, 'is_junction', lambda: False)()):
            raise ValueError('组包路径不可包含链接或reparse目录')
        if index < len(parts) and not stat.S_ISDIR(info.st_mode):
            raise ValueError('组包父路径不是目录')
    return info


def _identity(info):
    # Windows的lstat/fstat对ctime与EXE权限位语义不同，身份仅比较共同字段。
    return (info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode), info.st_size, info.st_mtime_ns)


def _path(root, relative):
    if (not isinstance(relative, str) or not relative
            or any(ord(char) < 32 or ord(char) == 127 for char in relative)):
        raise ValueError('资源路径无效')
    # safe_path内部会resolve根，故必须先检查根及其祖先；绝不先resolve再检查。
    _info(root)
    # 检查原拼写后再规范Windows短路径；不能先resolve再放过链接。
    canonical_root = root.resolve()
    path = safe_path(canonical_root, relative)
    if not path.is_relative_to(canonical_root) or path == canonical_root:
        raise ValueError('资源路径越界')
    _info(path, missing=True)
    return path


@dataclass(frozen=True)
class CheckedFile:
    path: Path
    identity: tuple
    size: int
    sha256: str


def _read_file(path, *, limit=None, capture=False):
    before = _info(path)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError('组包只接受普通文件')
    if limit is not None and before.st_size > limit:
        raise ValueError('资源清单过大')
    identity = _identity(before)
    digest, size, chunks = hashlib.sha256(), 0, []
    with path.open('rb') as handle:
        if _identity(os.fstat(handle.fileno())) != identity:
            raise ValueError('读取前文件身份发生变化')
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            size += len(chunk)
            if size > before.st_size:
                raise ValueError('读取期间文件大小发生变化')
            digest.update(chunk)
            if capture:
                chunks.append(chunk)
        if _identity(os.fstat(handle.fileno())) != identity:
            raise ValueError('读取期间文件身份发生变化')
    if size != before.st_size or _identity(_info(path)) != identity:
        raise ValueError('读取期间文件发生变化')
    return CheckedFile(path, identity, size, digest.hexdigest()), b''.join(chunks)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('JSON字段重复')
        result[key] = value
    return result


def _json(path):
    checked, raw = _read_file(path, limit=1_000_000, capture=True)
    try:
        data = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('资源清单JSON无效') from exc
    return checked, data


def _fields(entry, root):
    if not isinstance(entry, dict):
        raise ValueError('资源项格式无效')
    relative = entry.get('path')
    _path(root, relative)
    if not install_path(relative):
        raise ValueError('资源安装路径不允许')
    if type(entry.get('size')) is not int or not 0 < entry['size'] <= MAX_BYTES:
        raise ValueError('资源大小无效')
    if not isinstance(entry.get('sha256'), str) or not re.fullmatch('[a-f0-9]{64}', entry['sha256']):
        raise ValueError('资源哈希无效')
    return relative


def _catalog(data, root, *, empty=False):
    """局部验证内部侧包不变量；运行时目前没有可独立调用的catalog纯解析器。"""
    if (not isinstance(data, dict)
            or not {'schema', 'packages', 'download_hosts'} <= set(data)
            or set(data) - {'schema', 'version', 'download_hosts', 'packages', 'notice', 'source_url'}
            or type(data['schema']) is not int or data['schema'] != 1
            or data['download_hosts'] != []
            or not isinstance(data['packages'], list)
            or not (0 if empty else 1) <= len(data['packages']) <= 16):
        raise ValueError('内部资源清单无效或含远程入口')
    for field in ('version', 'notice', 'source_url'):
        if field in data and not isinstance(data[field], str):
            raise ValueError('资源清单说明无效')
    destinations, bundled, ids = {}, set(), set()
    for package in data['packages']:
        if (not isinstance(package, dict)
                or set(package) != {'id', 'label', 'version', 'kind', 'required', 'source_url', 'license_note', 'files'}):
            raise ValueError('资源包格式无效或含远程入口')
        for field in ('id', 'version'):
            if not isinstance(package[field], str) or not IDENTITY.fullmatch(package[field]):
                raise ValueError('资源包身份无效')
        if package['id'].casefold() in ids:
            raise ValueError('资源包身份重复')
        ids.add(package['id'].casefold())
        if (package['kind'] not in ('map', 'ocr', 'icons', 'templates')
                or type(package['required']) is not bool
                or any(not isinstance(package[f], str) or not package[f].strip()
                       for f in ('label', 'source_url', 'license_note'))
                or not isinstance(package['files'], list) or not 1 <= len(package['files']) <= 512):
            raise ValueError('资源包内容无效')
        for entry in package['files']:
            if not isinstance(entry, dict) or set(entry) != {'path', 'size', 'sha256', 'bundled_path'}:
                raise ValueError('内部资源必须只有本地bundled_path来源')
            relative = _fields(entry, root)
            bundled_path = entry['bundled_path']
            _path(root, bundled_path)
            if not bundled_path.startswith(BUNDLES + '/'):
                raise ValueError('内置资源路径无效')
            if relative.casefold() in destinations or bundled_path.casefold() in bundled:
                raise ValueError('资源目标或bundled_path重复')
            destinations[relative.casefold()] = entry
            bundled.add(bundled_path.casefold())
    if len(destinations) > 512 or sum(e['size'] for e in destinations.values()) > MAX_BYTES:
        raise ValueError('内部资源总量超限')
    return destinations


def _manifest(data, root, catalog):
    if (not isinstance(data, dict) or set(data) != {'redistribution', 'files'}
            or data['redistribution'] != 'not_approved'
            or not isinstance(data['files'], list) or not 1 <= len(data['files']) <= 512):
        raise ValueError('来源清单无效；必须保留not_approved')
    seen = set()
    for entry in data['files']:
        if not isinstance(entry, dict) or set(entry) != {'path', 'size', 'sha256', 'origin', 'evidence'}:
            raise ValueError('来源清单缺少来源或制作证据')
        relative = _fields(entry, root)
        if (not isinstance(entry['origin'], str) or entry['origin'] not in ORIGINS
                or not isinstance(entry['evidence'], str) or not entry['evidence'].strip()
                or len(entry['evidence']) > 2048):
            raise ValueError('来源或制作证据无效')
        key = relative.casefold()
        if key in seen:
            raise ValueError('来源清单资源重复')
        seen.add(key)
        expected = catalog.get(key)
        if expected is None or any(entry[f] != expected[f] for f in ('path', 'size', 'sha256')):
            raise ValueError('catalog与来源清单不一致')
    if seen != set(catalog):
        raise ValueError('catalog与来源清单有缺项')


def _tree(root):
    directories, files, seen = {}, {}, set()

    def visit(path, relative):
        info = _info(path)
        key = relative.casefold()
        if key in seen:
            raise ValueError('目录存在大小写重复路径')
        seen.add(key)
        if stat.S_ISDIR(info.st_mode):
            directories[relative] = (path, _identity(info))
            with os.scandir(path) as entries:
                names = sorted(entry.name for entry in entries)
            for name in names:
                child = name if not relative else relative + '/' + name
                visit(_path(root, child), child)
        elif stat.S_ISREG(info.st_mode):
            files[relative] = _read_file(path)[0]
        else:
            raise ValueError('目录包含非普通文件')

    visit(root, '')
    return directories, files


def _unchanged(checked):
    if _identity(_info(checked.path)) != checked.identity:
        raise ValueError('已校验文件身份发生变化')


def _directories_unchanged(directories):
    for path, identity in directories.values():
        if _identity(_info(path)) != identity:
            raise ValueError('已校验目录身份发生变化')


def _copy(checked, target):
    _unchanged(checked)
    _info(target.parent)
    digest, size = hashlib.sha256(), 0
    with checked.path.open('rb') as source, target.open('xb') as destination:
        if _identity(os.fstat(source.fileno())) != checked.identity:
            raise ValueError('复制前文件身份发生变化')
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            size += len(chunk)
            if size > checked.size:
                raise ValueError('复制期间文件大小发生变化')
            destination.write(chunk)
            digest.update(chunk)
        if _identity(os.fstat(source.fileno())) != checked.identity:
            raise ValueError('复制期间文件身份发生变化')
    _unchanged(checked)
    if size != checked.size or digest.hexdigest() != checked.sha256:
        raise ValueError('复制期间文件哈希发生变化')
    copied, _ = _read_file(target)
    if copied.size != checked.size or copied.sha256 != checked.sha256:
        raise ValueError('输出文件校验失败')


def prepare(bundle, sidecar, output):
    bundle, sidecar, output = map(_absolute, (bundle, sidecar, output))
    for root in (bundle, sidecar):
        if not stat.S_ISDIR(_info(root).st_mode):
            raise ValueError('组包输入必须是目录')
        if output.is_relative_to(root) or root.is_relative_to(output):
            raise ValueError('输出不得与输入目录嵌套')
    if _info(output, missing=True) is not None:
        raise ValueError('测试输出已存在，拒绝覆盖')

    catalog_file, catalog_data = _json(_path(sidecar, CATALOG))
    entries = _catalog(catalog_data, sidecar)
    manifest_file, manifest_data = _json(_path(sidecar, RESOURCE_MANIFEST))
    _manifest(manifest_data, sidecar, entries)
    resource_dirs, resource_files = _tree(_path(sidecar, BUNDLES))
    expected_files = {e['bundled_path'][len(BUNDLES) + 1:]: e for e in entries.values()}
    expected_dirs = {''}
    for relative in expected_files:
        expected_dirs.update(p.as_posix() for p in Path(relative).parents if p.as_posix() != '.')
    if set(resource_files) != set(expected_files) or set(resource_dirs) != expected_dirs:
        raise ValueError('bundles有缺项或多余内容')
    for relative, checked in resource_files.items():
        expected = expected_files[relative]
        if checked.size != expected['size'] or checked.sha256 != expected['sha256']:
            raise ValueError('本机资源大小或哈希校验失败')

    bundle_dirs, bundle_files = _tree(bundle)
    if 'AzurPromilia-AutoPilot.exe' not in bundle_files:
        raise ValueError('缺少内部EXE')
    # 只允许替换基础包的默认空catalog；其它输出碰撞必须在创建目录前拒绝。
    reserved = (INTERNAL_MANIFEST, TEST_MANIFEST, NOTICE, '_internal/' + BUNDLES,
                '1-准备运行资源.cmd', '2-启动巡航.cmd', '3-启动演示.cmd', '快速开始.txt')
    for relative in (*bundle_dirs, *bundle_files):
        if any(relative.casefold() == name.casefold() or relative.casefold().startswith(name.casefold() + '/')
               for name in reserved):
            raise ValueError('原EXE包包含内部资源或输出文件冲突')
    for relative in ('_internal', '_internal/resources'):
        if relative in bundle_files:
            raise ValueError('原EXE包资源父路径不是目录')
    placeholder = '_internal/' + CATALOG
    if placeholder in bundle_dirs:
        raise ValueError('原EXE包catalog不是普通文件')
    if placeholder in bundle_files:
        _, data = _json(bundle_files[placeholder].path)
        if _catalog(data, bundle, empty=True) or data['packages']:
            raise ValueError('只允许替换默认空catalog')
    # Windows路径不区分大小写，拒绝会与新增目录发生拼写歧义的父路径。
    for relative in (*bundle_dirs, *bundle_files):
        for fixed in ('_internal', '_internal/resources', placeholder):
            if relative.casefold() == fixed.casefold() and relative != fixed:
                raise ValueError('原EXE包资源路径大小写冲突')
    all_checked = [catalog_file, manifest_file, *resource_files.values(), *bundle_files.values()]
    _directories_unchanged(resource_dirs)
    _directories_unchanged(bundle_dirs)
    for checked in all_checked:
        _unchanged(checked)
    if _info(output, missing=True) is not None:
        raise ValueError('测试输出已存在，拒绝覆盖')

    output.mkdir(parents=True)
    output_identity = _identity(_info(output))[:2]
    try:
        for relative in bundle_dirs:
            if relative:
                _path(output, relative).mkdir(exist_ok=True)
        for relative, checked in bundle_files.items():
            if relative != placeholder:
                _copy(checked, _path(output, relative))
        for relative in ('_internal', '_internal/resources', '_internal/' + BUNDLES):
            _path(output, relative).mkdir(parents=True, exist_ok=True)
        _copy(catalog_file, _path(output, placeholder))
        _copy(manifest_file, _path(output, INTERNAL_MANIFEST))
        for relative in resource_dirs:
            if relative:
                _path(output, '_internal/' + BUNDLES + '/' + relative).mkdir(exist_ok=True)
        for relative, checked in resource_files.items():
            _copy(checked, _path(output, '_internal/' + BUNDLES + '/' + relative))
        _path(output, NOTICE).write_text(
            '仅供本机内部测试，不可公开分发。\n首次使用请运行“1-准备运行资源.cmd”，资源和首次配置写在EXE旁。'
            '确认准备完成后，双击“APAP-实机.exe”，选地图和航线直接开始；设置自动保存，不需要另按保存按钮。\n'
            '“3-启动演示.cmd”不连接游戏。自动验收仅用演示与只读自检，不执行真实入口。\n',
            encoding='utf-8')
        launchers = {
            '1-准备运行资源.cmd': (
                'start "" /wait "%~dp0AzurPromilia-AutoPilot.exe" --prepare-local-resources\n'
                'if errorlevel 1 (echo 资源准备未完成，请查看提示后重试。) else (echo 准备完成，下一步运行“2-启动巡航.cmd”。)\n'
                'pause\n'),
            '2-启动巡航.cmd': (
                'start "" /wait "%~dp0AzurPromilia-AutoPilot.exe" --preflight\n'
                'if errorlevel 1 (echo 自检未通过。请先运行“1-准备运行资源.cmd”，确认资源和配置完整。& pause & exit /b 1)\n'
                'echo 此入口将请求管理员权限并连接游戏；进入软件后仍需手动开始航线。\n'
                'choice /C YN /N /M "确认启动真实模式？[Y/N] "\n'
                'if errorlevel 2 exit /b 0\n'
                'set "APAP_PACKAGE_ROOT=%~dp0"\n'
                'powershell.exe -NoProfile -Command "Start-Process -FilePath (Join-Path $env:APAP_PACKAGE_ROOT \'AzurPromilia-AutoPilot-Admin.exe\') -WorkingDirectory $env:APAP_PACKAGE_ROOT -ArgumentList \'--real\' -Verb RunAs"\n'),
            '3-启动演示.cmd': 'start "" "%~dp0AzurPromilia-AutoPilot.exe"\n',
        }
        for name, body in launchers.items():
            _path(output, name).write_bytes(('@echo off\nchcp 65001 >nul\nsetlocal DisableDelayedExpansion\n' + body).replace('\n', '\r\n').encode('utf-8'))
        _path(output, '快速开始.txt').write_text(
            '完整解压到本机可写目录，不要只取出EXE。\n'
            '1. 双击“1-准备运行资源.cmd”：校验并安装包内资源，首次创建地图配置，无需联网或安装Python/Node。\n'
            '2. 双击“APAP-实机.exe”：允许管理员权限，打开后选地图、选航线、点开始；设置自动保存，没有保存按钮。游戏使用1920×1080，小地图北向锁定。\n'
            '3. 仅查看界面用“3-启动演示.cmd”，不会操作游戏。AzurPromilia-AutoPilot.exe和旧Admin入口仍为演示；实测请认准APAP-实机.exe。\n'
            '数据固定在EXE旁。不要放在Program Files等不可写目录。已有不同资源或损坏配置不会被覆盖；遇到冲突请用新的解压目录。\n'
            '本包仅供本机测试，真实巡航需用户验证；不是远程下载或公开资源发行包。\n', encoding='utf-8')
        _directories_unchanged(resource_dirs)
        _directories_unchanged(bundle_dirs)
        for checked in all_checked:
            _unchanged(checked)
        _, copied_files = _tree(output)
        rows = [dict(path=relative, size=checked.size, sha256=checked.sha256)
                for relative, checked in sorted(copied_files.items())]
        with _path(output, TEST_MANIFEST).open('x', encoding='utf-8') as handle:
            json.dump(dict(scope='本机测试复制品，含未获公开分发批准的资源',
                           redistribution='not_approved', files=rows), handle, ensure_ascii=False, indent=2)
            handle.write('\n')
        return dict(files=len(rows), bytes=sum(row['size'] for row in rows), redistribution='not_approved')
    except Exception:
        # 只清理本次新建且身份未替换的输出；输入始终只读。
        if _identity(_info(output))[:2] == output_identity:
            shutil.rmtree(output)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--sidecar', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.bundle, args.sidecar, args.output), ensure_ascii=False))


if __name__ == '__main__':
    main()
