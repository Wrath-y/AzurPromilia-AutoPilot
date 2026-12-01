"""只读审查拟公开源码，输出文件清单和阻塞项；不创建仓库、不上传或修改通知。"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.check_release import PolicyError, checked_path

REQUIRED_FILES=('resources/setup-catalog.json','special_kibo_outputs/patrol_routes_baseline.json')
DIRECTORIES=('src','skibo','viewer','tools','tests','frontend','packaging','LICENSES','.github','docs')
ROOT_FILES=('app_desktop.py','README.md','AGENTS.md','LICENSE','NOTICE','LICENSE_SCOPE.md','CONTRIBUTING.md','SECURITY.md',
    'pyproject.toml','requirements.txt','uv.lock','.gitignore','.gitattributes','release-policy.json','MAP_POLICY.md')
PUBLIC_DOCS=('ASSET_SOURCES.md','RELEASE_READINESS.md','GITHUB_RELEASE_CHECKLIST.md',
    'ALPHA_RELEASE_NOTES.md','PUBLIC_SOURCE_QUICKSTART.md')
SKIP={'node_modules','dist','__pycache__','.git','.venv','out','cache'}
IMAGE_SUFFIXES={'.png','.jpg','.jpeg','.webp','.gif','.ico','.bmp','.onnx','.pt','.pth','.svg'}
PRIVATE_NAME=re.compile(r'^(?:token\.txt|\.env(?:\..*)?|credentials\.json|id_rsa|id_ed25519)$',re.I)
PERSONAL_PATH=re.compile(r'[A-Za-z]:[/\\]Users[/\\][^/\\\s]+')
SECRET_PATTERNS=(
    ('private_key',re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')),
    ('provider_token',re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|AKIA[A-Z0-9]{16})\b')),
)


def _safe_required(root, relative):
    try:
        return checked_path(root, relative)
    except (OSError, PolicyError) as exc:
        raise ValueError(f'公开候选必要文件不可安全读取: {relative}: {exc}') from exc


def _is_link(path):
    return (path.is_symlink() or getattr(path,'is_junction',lambda:False)()
            or bool(getattr(path.lstat(),'st_file_attributes',0) & 0x400))


def inspect(root):
    root=Path(root).resolve()
    required=[]
    for relative in REQUIRED_FILES:
        path=_safe_required(root, relative)
        required.append(path)
    candidates=[root/name for name in ROOT_FILES if (root/name).is_file()]
    candidates += [root/'docs'/name for name in PUBLIC_DOCS if (root/'docs'/name).is_file()]
    candidates += required
    omitted=[]
    findings=[]
    for name in DIRECTORIES:
        directory=root/name
        if directory.is_symlink() or (directory.exists() and _is_link(directory)):
            findings.append(dict(path=name,kind='link'));continue
        for parent,dirs,names in os.walk(directory,followlinks=False):
            safe_dirs=[]
            for dirname in sorted(dirs):
                child=Path(parent)/dirname
                if dirname in SKIP:
                    continue
                if _is_link(child):
                    findings.append(dict(path=child.relative_to(root).as_posix(),kind='link'))
                    continue
                safe_dirs.append(dirname)
            dirs[:]=safe_dirs
            for item in sorted(names):
                path=Path(parent)/item
                relative=path.relative_to(root).as_posix()
                if path.suffix.lower() in IMAGE_SUFFIXES or item.endswith(('.pyc','.tsbuildinfo')):
                    omitted.append(relative);continue
                candidates.append(path)
    imports=[]
    files=[]
    for path in sorted(set(candidates)):
        relative=path.relative_to(root).as_posix()
        try:
            path=checked_path(root,relative)
        except (OSError,PolicyError):
            findings.append(dict(path=relative,kind='link_or_unsafe_path'));continue
        if PRIVATE_NAME.match(path.name) or path.suffix.lower() in ('.pem','.key','.pfx'):
            findings.append(dict(path=relative,kind='credential_filename_not_read'));continue
        raw=path.read_bytes()
        if len(raw)>1_000_000:findings.append(dict(path=relative,kind='large_file',bytes=len(raw)))
        try:text=raw.decode('utf-8')
        except UnicodeError:
            if relative.startswith('LICENSES/'):
                files.append(dict(path=relative,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                                  scope='保留第三方通知原始编码，不转码或删除'))
            else:
                findings.append(dict(path=relative,kind='non_text_requires_review'))
            continue
        for number,line in enumerate(text.splitlines(),1):
            if PERSONAL_PATH.search(line):findings.append(dict(path=relative,line=number,kind='personal_absolute_path'))
            for kind,pattern in SECRET_PATTERNS:
                if pattern.search(line):findings.append(dict(path=relative,line=number,kind=kind))
        if path.suffix=='.py' and relative.startswith(('src/','skibo/','viewer/')):
            tree=ast.parse(text)
            for node in ast.walk(tree):
                names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module or ''] if isinstance(node,ast.ImportFrom) else []
                for name in names:
                    if name.split('.')[0] == 'ok':
                        imports.append(dict(path=relative,line=node.lineno,kind='legacy_import'))
        files.append(dict(path=relative,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    return dict(schema=1,scope='拟公开纯文本源码范围，不是暂存或Git历史审查，未检查凭据文件内容',
        files=files,omitted_resources=sorted(omitted),findings=findings,legacy_imports=imports,
        release_ready=False,unresolved=['来源与必要通知核对尚未结束','缺失第三方许可正文见LICENSES清单',
            '图片/模板/模型从本候选清单排除；缺资源运行流程需独立验收','最终实际提交/历史仍须审查'],
        uploaded=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve();output=args.output.resolve()
    if output.exists() or not output.is_relative_to(root/'out'):
        raise SystemExit('输出必须为out中新文件')
    result=inspect(root)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(files=len(result['files']),omitted_resources=len(result['omitted_resources']),
        findings=result['findings'],legacy_imports=result['legacy_imports'],release_ready=False),ensure_ascii=False))


if __name__=='__main__':main()
