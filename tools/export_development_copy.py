"""新建本地开发副本：源码、私有资源和校验身份分开，不覆盖或发布。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat

SOURCE_DIRS = ('src', 'skibo', 'viewer', 'tools', 'tests', 'docs', 'packaging', 'frontend', 'LICENSES')
ROOT_FILES = ('AGENTS.md', 'README.md', 'MAP_POLICY.md', 'OPTIMIZATION_TODO.md',
    '.gitignore', 'app_desktop.py', 'pyproject.toml', 'requirements.txt', 'uv.lock', 'release-policy.json',
    'LICENSE', 'NOTICE', 'LICENSE_SCOPE.md', 'CONTRIBUTING.md', 'SECURITY.md')
SKIP_PARTS = frozenset(('__pycache__', 'node_modules', '.git', '.venv', '.claude', '.zcode',
    '.playwright-cli', '.ruff_cache', 'out', 'cache', 'configs', 'checkpoints', 'logs',
    'special_kibo_outputs', 'screenshots', 'temp', 'output', 'outputs'))
SKIP_SUFFIXES = ('.pyc', '.pyo', '.tsbuildinfo', '.log', '.bak', '.tmp')
SECRET_NAMES = frozenset(('token.txt', '.env', 'credentials.json', 'servers.json', 'id_rsa', 'id_ed25519'))


def linked(path):
    attributes = getattr(path.lstat(), 'st_file_attributes', 0)
    return path.is_symlink() or bool(attributes & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0))


def _files(root, directory):
    folder = root / directory
    if not folder.is_dir():
        return
    if linked(folder):
        raise ValueError('目录不能为链接：'+directory)
    for parent, directories, filenames in os.walk(folder, followlinks=False):
        directories[:] = sorted(name for name in directories if name not in SKIP_PARTS)
        for name in directories:
            if linked(Path(parent)/name):
                raise ValueError('开发副本不能包含目录链接')
        for name in sorted(filenames):
            path = Path(parent)/name
            relative = path.relative_to(root)
            if linked(path):
                raise ValueError('开发副本不能包含链接：'+relative.as_posix())
            if path.name.lower() in SECRET_NAMES or path.name.lower().startswith('.env') or path.suffix.lower() in ('.pem', '.key', '.pfx'):
                raise ValueError('源码范围发现疑似凭据文件，停止复制：'+relative.as_posix())
            if path.name.endswith(SKIP_SUFFIXES):
                continue
            yield path


def inventory(root, *, private_resources=False):
    root = Path(root).resolve()
    result = [(root/name, name, 'source') for name in ROOT_FILES if (root/name).is_file()]
    for directory in SOURCE_DIRS:
        result.extend((path, path.relative_to(root).as_posix(), 'source') for path in _files(root, directory))
    if private_resources:
        for path in _files(root, 'assets'):
            relative = path.relative_to(root).as_posix()
            destination = relative if relative.startswith('assets/brand/') else 'private-resources/'+relative
            result.append((path, destination, 'private_resource'))
    for path, _, _ in result:
        if linked(path):
            raise ValueError('源码文件不能为链接')
    return result


def verify_copy(target):
    target = Path(target).absolute()
    if linked(target):
        raise ValueError('开发副本根目录不可为链接')
    manifest = json.loads((target/'development-manifest.json').read_text(encoding='utf-8'))
    expected = set()
    for row in manifest['files']:
        relative = PurePosixPath(row['path'])
        if (not row['path'] or relative.is_absolute() or relative.as_posix() != row['path']
                or any(part in ('', '.', '..') for part in relative.parts)
                or '\\' in row['path'] or ':' in row['path']):
            raise ValueError('清单路径无效')
        path = target.joinpath(*relative.parts)
        if any(linked(target.joinpath(*relative.parts[:i])) for i in range(1, len(relative.parts)+1)):
            raise ValueError('副本包含链接')
        if row['path'] in expected:
            raise ValueError('清单路径重复')
        expected.add(row['path'])
        raw = path.read_bytes()
        if len(raw) != row['bytes'] or hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('副本哈希不符：'+row['path'])
    actual = {path.relative_to(target).as_posix() for path in target.rglob('*') if path.is_file()}
    if actual != expected | {'development-manifest.json'}:
        raise ValueError('副本有清单外文件或缺失文件')
    rows = [dict(path=row['path'],sha256=row['sha256']) for row in manifest['files'] if row['category']=='source']
    digest = hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if digest != manifest['source_digest'] or manifest['redistribution'] != 'not_approved':
        raise ValueError('源码身份或副本范围声明不一致')
    return dict(ok=True, files=len(expected), bytes=sum(row['bytes'] for row in manifest['files']),
                source_digest=manifest['source_digest'], redistribution=manifest['redistribution'])


def export_copy(root, target, *, private_resources=False):
    root, target = Path(root).resolve(), Path(target).absolute()
    if target.exists() or target.is_symlink() or target.is_relative_to(root) or root.is_relative_to(target):
        raise ValueError('目标必须是源码目录外尚不存在的独立目录')
    if not target.parent.is_dir() or linked(target.parent):
        raise ValueError('目标父目录不存在或为链接')
    planned = inventory(root, private_resources=private_resources)
    target.mkdir()
    entries = []
    for source, relative, category in planned:
        destination = target/relative
        raw_before = source.read_bytes()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as handle:
            handle.write(raw_before)
        if source.read_bytes() != raw_before:
            raise RuntimeError('复制期间源文件变化，副本未完成：'+relative)
        entries.append(dict(path=relative, bytes=len(raw_before), sha256=hashlib.sha256(raw_before).hexdigest(), category=category))
    resource_policy = target/'private-resources/README.md'
    if private_resources:
        resource_policy.parent.mkdir(parents=True,exist_ok=True)
        resource_policy.write_text('仅本机私有开发资源，来源与许可未完成再分发审核；禁止整体公开。没有复制OCR权重、用户配置、路线、发现记录或凭据。\n',encoding='utf-8')
        raw=resource_policy.read_bytes()
        entries.append(dict(path='private-resources/README.md',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),category='handoff'))
    guide = ('# 独立开发副本\n\n此目录为当前源码快照，不是已发布版本或成功实机进程的精确重建。原项目未搬移，用户配置/历史/凭据/虚拟环境/node_modules/.git不复制。\n\n'
        '源码与测试直接位于本目录；原始开发文档保留，out链接仍指向旧目录证据，勿将缺失证据当作通过。\n\n'
        '准备环境：`uv sync --locked`；前端在frontend中`npm ci`后`npm run build`。默认`python app_desktop.py`仅Mock。\n\n'
        '私有资源若附带，位于private-resources/assets，仅供本机开发，全部保持再分发未批准；不得将本目录整体推送公开仓库。游戏实测仍用原入口，不自动改配置或发送输入。可显式--data-root指定私有数据根；不把凭据复制过来。\n\n'
        '新logo的公开分发权利尚未批准。为保构建路径，assets/brand保本机图标来源与ICO，frontend/public保UI图标；两者都不能自动公开，旧源码的来源与许可记录也必须保留。\n\n'
        '校验：`python -I tools/export_development_copy.py --verify .`。创建后的任何开发变更会导致原快照校验失败，这是预期行为；不要回写旧清单冒充原身份。\n')
    (target/'DEVELOPMENT_COPY.md').write_text(guide,encoding='utf-8')
    raw=(target/'DEVELOPMENT_COPY.md').read_bytes()
    entries.append(dict(path='DEVELOPMENT_COPY.md',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),category='handoff'))
    source_rows=[dict(path=row['path'],sha256=row['sha256']) for row in entries if row['category']=='source']
    digest=hashlib.sha256(json.dumps(source_rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    manifest=dict(schema=1,created_at=datetime.now(timezone.utc).isoformat(),source_digest=digest,
        scope='本机独立开发副本；非发布包、非成功实机源码重建',redistribution='not_approved',
        excluded=sorted(SKIP_PARTS),private_resources=private_resources,files=entries)
    (target/'development-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    result = verify_copy(target)
    hashes = {row['path']: row['sha256'] for row in entries}
    result['source_files_unchanged'] = all(
        hashlib.sha256(source.read_bytes()).hexdigest() == hashes[relative]
        for source, relative, _ in planned)
    if not result['source_files_unchanged']:
        raise RuntimeError('副本校验期间源文件再次变化，不能标记为当前源码快照')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--private-resources',action='store_true')
    parser.add_argument('--verify',type=Path)
    args=parser.parse_args()
    if args.verify is not None:
        if args.output or args.private_resources:
            parser.error('校验不能同时指定复制选项')
        result=verify_copy(args.verify)
    else:
        if args.output is None:
            parser.error('需要--output新目录')
        result=export_copy(args.root,args.output,private_resources=args.private_resources)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
