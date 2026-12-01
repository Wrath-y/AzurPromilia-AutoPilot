"""校验许可原文、元数据和通知哈希；不把工程核对当权利放行。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tomllib

AGPL_SHA256='0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0'


def verify(root):
    root=Path(root).resolve()
    errors=[]
    for name in ('LICENSE','NOTICE','LICENSE_SCOPE.md','LICENSES/collection-manifest.json'):
        if not (root/name).is_file():errors.append('缺少'+name)
    if errors:return dict(ok=False,errors=errors)
    if hashlib.sha256((root/'LICENSE').read_bytes()).hexdigest()!=AGPL_SHA256:
        errors.append('AGPL正文与记录的GNU官方原文不一致')
    project=tomllib.loads((root/'pyproject.toml').read_text(encoding='utf-8'))
    package=json.loads((root/'frontend/package.json').read_text(encoding='utf-8'))
    lock=json.loads((root/'frontend/package-lock.json').read_text(encoding='utf-8'))
    if any(value!='AGPL-3.0-only' for value in (project['project'].get('license'),package.get('license'),lock['packages'][''].get('license'))):
        errors.append('项目许可元数据不一致')
    manifest=json.loads((root/'LICENSES/collection-manifest.json').read_text(encoding='utf-8'))
    listed=set()
    for row in manifest['files']:
        relative=PurePosixPath(row['path'])
        if relative.is_absolute() or '..' in relative.parts or '\\' in row['path'] or ':' in row['path'] or relative.as_posix()!=row['path']:
            errors.append('许可清单路径无效');continue
        target=root/'LICENSES'/relative
        if target.is_symlink() or not target.resolve().is_relative_to(root/'LICENSES'):
            errors.append('许可文件越界或为链接');continue
        raw=target.read_bytes()
        if len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:
            errors.append('许可哈希不符：'+row['path'])
        listed.add(row['path'])
    native_components=manifest.get('native_components',[])
    for component in native_components:
        if (not isinstance(component,dict) or not component.get('name') or not component.get('version')
                or component.get('redistribution_approved') is not False):
            errors.append('原生组件证据无效或擅自标记批准');continue
        notices=component.get('files')
        if not isinstance(notices,list) or not notices or any(name not in listed for name in notices):
            errors.append('原生组件许可未登记：'+component['name'])
    for name,path in (('uv','uv.lock'),('npm','frontend/package-lock.json')):
        if manifest['locks'][name]!=hashlib.sha256((root/path).read_bytes()).hexdigest():
            errors.append('许可清单对应锁已变：'+path)
    extras=sorted(p.relative_to(root/'LICENSES').as_posix() for p in (root/'LICENSES').rglob('*')
        if p.is_file() and p.relative_to(root/'LICENSES').as_posix() not in listed|{'README.md','collection-manifest.json'})
    return dict(ok=not errors,errors=errors,official_agpl_sha256=AGPL_SHA256,
        packages=len(manifest['packages']),verified_license_files=len(listed),
        native_component_families=len(native_components),
        pending=manifest['pending'],additional_unindexed_texts=extras,
        release_ready=False,scope='许可正文与工程记录一致性；不代表上游、素材、模型或最终制品权利通过')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    result=verify(args.root)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(0 if result['ok'] else 1)


if __name__=='__main__':main()
