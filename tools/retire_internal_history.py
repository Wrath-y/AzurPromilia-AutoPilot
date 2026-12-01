"""移出新开发目录的过时内部文档；原项目审查区保留副本，不删除原始证据。"""
from pathlib import Path
import hashlib
import json
import shutil

root=Path(__file__).resolve().parents[1]
archive=root.parent/'SPECIAL-Kibo-Scan/out/internal-history-retired-20261113'
paths=('REWRITE_PLAN.md','docs/PROJECT_EVALUATION_REPORT.md')


def main():
    if archive.exists():raise SystemExit('归档已存在，拒绝覆盖')
    for relative in paths:
        source=root/relative
        if not source.is_file() or source.is_symlink():raise SystemExit('源文件缺失或为链接')
    archive.mkdir(parents=True)
    rows=[]
    for relative in paths:
        source=root/relative;target=archive/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        if source.read_bytes()!=target.read_bytes():raise RuntimeError('归档核对失败')
        rows.append(dict(path=relative,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    (archive/'manifest.json').write_text(json.dumps(dict(scope='移出新开发树的内部历史；不是运行资源或发布内容',files=rows),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for relative in paths:(root/relative).unlink()
    print('已移出两份过时内部文档，原始证据保存在原项目审查目录')


if __name__=='__main__':main()
