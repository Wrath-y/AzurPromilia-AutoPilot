"""R1一次性退役：新建可校验副本后移除明确旧UI，迁移共用后端。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
REMOVALS = ('app.py', 'app_web.py', 'skibo/ui', 'skibo/task_proxy.py',
    'src/icons.py', 'skibo/webui', 'tests/test_canvas_contracts.py',
    'tests/test_ui_contracts.py', 'tests/test_ui_polish.py')
MODULES = ('api', 'contract', 'mock_runtime')


def main():
    backup = ROOT / 'out/legacy-ui-retirement-20261113/source-backup'
    if backup.exists():
        raise SystemExit('退役副本已存在，拒绝重复覆盖')
    files = []
    for relative in REMOVALS:
        target = ROOT / relative
        if target.is_symlink() or target.is_junction():
            raise SystemExit('退役目标不可为链接：'+relative)
        files.extend([target] if target.is_file() else
            [path for path in target.rglob('*') if path.is_file() and '__pycache__' not in path.parts])
    for source in files:
        if source.is_symlink():
            raise SystemExit('副本不接受链接')
        destination = backup / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if source.read_bytes() != destination.read_bytes():
            raise SystemExit('副本核对失败')
    for name in MODULES:
        source = ROOT / f'skibo/webui/{name}.py'
        destination = ROOT / f'skibo/server/{name}.py'
        if destination.exists():
            raise SystemExit('迁移目标已存在，拒绝覆盖')
        shutil.copyfile(source, destination)
    changed = []
    active = [ROOT/'app_desktop.py']
    for directory in ('src', 'skibo', 'viewer', 'tools', 'tests'):
        active.extend(path for path in (ROOT/directory).rglob('*.py') if '__pycache__' not in path.parts)
    for path in active:
        if any(path == ROOT/relative or (ROOT/relative).is_dir() and path.is_relative_to(ROOT/relative)
               for relative in REMOVALS):
            continue
        text = path.read_text(encoding='utf-8')
        updated = text
        for name in MODULES:
            updated = updated.replace('skibo.webui.'+name, 'skibo.server.'+name)
        if updated != text:
            destination = backup / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            path.write_text(updated, encoding='utf-8')
            changed.append(path.relative_to(ROOT).as_posix())
    manifest = dict(schema=1, scope='用户明确授权R1；仅旧UI源码及迁移前副本，不含用户运行数据',
        removed=list(REMOVALS), migrated=[f'skibo/server/{name}.py' for name in MODULES],
        imports_updated=changed, files=[dict(path=path.relative_to(ROOT).as_posix(),
            sha256=hashlib.sha256((backup/path.relative_to(ROOT)).read_bytes()).hexdigest()) for path in files])
    (backup.parent/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    for relative in REMOVALS:
        target = ROOT/relative
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    print(json.dumps(dict(backed_up=len(files), removed=len(REMOVALS), imports_updated=len(changed)),ensure_ascii=False))


if __name__ == '__main__':
    main()
