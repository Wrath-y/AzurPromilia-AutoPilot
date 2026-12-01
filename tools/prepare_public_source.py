"""创建无私有素材的GitHub上传候选；不创建Git、不提交、不上传。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.audit_public_source import inspect
from tools.check_release import checked_path


def prepare(root,output,report):
    root,output,report=map(lambda p:Path(p).absolute(),(root,output,report))
    if output.exists() or output.is_symlink() or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('候选必须为项目外新目录，不覆盖或包含源目录')
    if report.exists() or not report.is_relative_to(root/'out'):
        raise ValueError('报告须在开发项目out中新建，不混入上传候选')
    audit=inspect(root)
    if audit['findings'] or audit['legacy_imports']:
        raise ValueError('公开审查仍有阻塞项，拒绝创建候选')
    output.mkdir()
    copied=[]
    for row in audit['files']:
        source=checked_path(root,row['path'])
        raw=source.read_bytes()
        if len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:
            raise RuntimeError('审查后源文件变化，候选未完成')
        target=output/row['path']
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as handle:handle.write(raw)
        if target.read_bytes()!=raw:raise RuntimeError('复制校验失败')
        copied.append(row)
    result=dict(schema=1,scope='待用户确认上传的纯源码候选；不附私有资源/运行数据/环境/构建产物',
        files=copied,omitted_resources=audit['omitted_resources'],
        bytes=sum(row['bytes'] for row in copied),uploaded=False,git_created=False,
        public_source_ready=False,pending=['真实仓库地址及私密安全联系渠道',
            '源码候选干净环境与缺资源行为验证结果','实际提交前按本清单核对；不代表素材授权或稳定版验收'])
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(files=len(copied),bytes=result['bytes'],omitted_resources=len(result['omitted_resources']),uploaded=False),ensure_ascii=False))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    prepare(args.root,args.output,args.report)


if __name__=='__main__':main()
