"""收集本机已安装且与锁版本一致的许可原文；不下载、不导入依赖或宣称清权。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import re
import tomllib


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def collect(root, python_site, npm_root, output):
    root, python_site, npm_root, output = map(lambda p: Path(p).resolve(), (root, python_site, npm_root, output))
    if output.exists():
        raise ValueError('目标已存在，拒绝覆盖许可原文')
    lock = tomllib.loads((root/'uv.lock').read_text(encoding='utf-8'))
    versions = {re.sub(r'[-_.]+','-',p['name'].lower()):p['version'] for p in lock['package']}
    rows, pending, files = [], [], []

    def save(source, relative):
        if source.is_symlink() or not source.resolve().is_relative_to(python_site if relative.startswith('python/') else npm_root):
            raise ValueError('许可文件越界或为链接')
        raw = source.read_bytes()
        if not raw or len(raw) > 8_000_000:
            raise ValueError('许可文件为空或超上限')
        target=output/relative
        if not target.resolve().is_relative_to(output):
            raise ValueError('许可输出路径越界')
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:handle.write(raw)
        files.append(dict(path=relative,bytes=len(raw),sha256=digest(raw)))
        return relative

    for distribution in metadata.distributions(path=[str(python_site)]):
        name=distribution.metadata.get('Name','')
        normalized=re.sub(r'[-_.]+','-',name.lower())
        if normalized not in versions:continue
        row=dict(ecosystem='python',name=name,version=distribution.version,
            license=distribution.metadata.get('License-Expression') or distribution.metadata.get('License') or 'NOASSERTION',
            files=[],scope='锁内本机环境组件；不等于最终二进制实际包含')
        if distribution.version != versions[normalized]:
            pending.append(dict(name=name,reason='本机版本与锁不符，不收为对应版本正文'))
            continue
        for item in distribution.files or []:
            parts=Path(item).parts
            if any(part.lower().startswith(('license','copying','notice','authors')) for part in parts):
                source=Path(distribution.locate_file(item))
                if source.is_file():
                    inside=Path(*parts[1:]) if parts[0].endswith('.dist-info') else Path(*parts)
                    relative=f'python/{normalized}-{distribution.version}/'+inside.as_posix()
                    row['files'].append(save(source,relative))
        if not row['files']:pending.append(dict(name=name,reason='安装元数据未附许可正文'))
        rows.append(row)

    npm_lock=json.loads((root/'frontend/package-lock.json').read_text(encoding='utf-8'))
    for relative, item in npm_lock['packages'].items():
        if not relative or item.get('dev') or item.get('optional'):continue
        package=npm_root/relative
        metadata_path=package/'package.json'
        if not metadata_path.is_file():
            pending.append(dict(name=relative,reason='本机未安装该锁定包'))
            continue
        document=json.loads(metadata_path.read_text(encoding='utf-8'))
        name=document.get('name',relative)
        row=dict(ecosystem='npm',name=name,version=item['version'],license=document.get('license','NOASSERTION'),files=[],
            scope='package-lock非dev/optional包；不等于逐项确认已进入bundle')
        if document.get('version') != item['version']:
            pending.append(dict(name=name,reason='本机npm包版本与锁不符'))
            continue
        candidates=[p for p in package.iterdir() if p.is_file() and p.name.lower().startswith(('license','copying','notice','authors'))]
        for folder in package.iterdir():
            if folder.is_dir() and folder.name.lower() in ('licenses','license','notices'):
                candidates.extend(p for p in folder.rglob('*') if p.is_file())
        for source in sorted(set(candidates)):
            destination='npm/'+name.replace('/','__')+'-'+item['version']+'/'+source.relative_to(package).as_posix()
            row['files'].append(save(source,destination))
        if not row['files']:pending.append(dict(name=name,reason='包未附许可正文，不能猜作者或年份'))
        rows.append(row)
    output.mkdir(parents=True,exist_ok=True)
    manifest=dict(schema=1,collected_at=datetime.now(timezone.utc).isoformat(),
        scope='已有锁定版本许可文本收集；无网络/依赖导入/最终制品清权',redistribution_approved=False,
        locks=dict(uv=digest((root/'uv.lock').read_bytes()),npm=digest((root/'frontend/package-lock.json').read_bytes())),
        packages=sorted(rows,key=lambda row:(row['ecosystem'],row['name'])),files=files,pending=pending)
    (output/'collection-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(packages=len(rows),license_files=len(files),pending=pending),ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--python-site',type=Path,required=True)
    parser.add_argument('--npm-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    collect(args.root,args.python_site,args.npm_root,args.output)


if __name__=='__main__':main()
