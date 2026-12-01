"""检查独立开发源码的结构与锁文件，不安装依赖、不启动游戏。"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import tomllib


def inspect_source(root):
    root=Path(root).resolve()
    failures=[]
    for relative in ('app_desktop.py','pyproject.toml','uv.lock','requirements.txt','frontend/package.json',
        'frontend/package-lock.json','frontend/src/App.tsx','AGENTS.md','docs/PROJECT_RELEASE_PLAN.md',
        'skibo/server/api.py','skibo/server/contract.py','skibo/server/mock_runtime.py'):
        if not (root/relative).is_file():failures.append('缺少开发输入：'+relative)
    for relative in ('app.py','app_web.py','skibo/ui','skibo/webui','src/icons.py'):
        if (root/relative).exists():failures.append('包含已退役入口：'+relative)
    project=tomllib.loads((root/'pyproject.toml').read_text(encoding='utf-8'))
    lock=tomllib.loads((root/'uv.lock').read_text(encoding='utf-8'))
    if any('pyside' in value.lower() or 'shiboken' in value.lower() for value in project['project']['dependencies']):
        failures.append('声明仍含Qt依赖')
    if any(row['name'].lower() in ('pyside6','pyside6-essentials','shiboken6') for row in lock['package']):
        failures.append('锁文件仍含Qt依赖')
    parsed=0
    for directory in ('src','skibo','viewer','tools','tests'):
        for path in sorted((root/directory).rglob('*.py')):
            if '__pycache__' in path.parts:continue
            tree=ast.parse(path.read_bytes(),filename=str(path))
            parsed+=1
            if directory in ('src','skibo','viewer'):
                for node in ast.walk(tree):
                    names=([alias.name for alias in node.names] if isinstance(node,ast.Import) else
                           [node.module or ''] if isinstance(node,ast.ImportFrom) else [])
                    if any(name.startswith(('PySide6','shiboken6','skibo.webui','skibo.ui','src.icons')) for name in names):
                        failures.append('活跃代码引用旧UI：'+path.relative_to(root).as_posix())
    package=json.loads((root/'frontend/package.json').read_text(encoding='utf-8'))
    package_lock=json.loads((root/'frontend/package-lock.json').read_text(encoding='utf-8'))
    if package['name'] != package_lock['name'] or package['version'] != package_lock['version']:
        failures.append('前端声明与锁身份不一致')
    return dict(ok=not failures,failures=failures,python_files_parsed=parsed,
        version=project['project']['version'],no_game_io=True,
        scope='源码结构/静态语法/锁身份，不代表依赖已安装、完整构建或实际巡航通过')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    result=inspect_source(args.root)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(0 if result['ok'] else 1)


if __name__=='__main__':main()
