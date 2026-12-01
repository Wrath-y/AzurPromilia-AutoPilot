"""实际本机侧包→全新data-root→资源文件校验；不创建游戏运行时。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from skibo.resource_setup import ResourceSetup


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resources',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise SystemExit('拒绝覆盖安装验证目录')
    args.output.mkdir(parents=True)
    service=ResourceSetup(args.output,args.resources,readonly=False)
    before=service.status()
    ids=[p['id'] for p in before['packages'] if p['available']]
    service.start(ids)
    service._thread.join(120.)
    after=service.status()
    result=dict(ok=after['status']=='completed' and all(p['installed'] for p in after['packages']),
        packages=[dict(id=p['id'],installed=p['installed'],size=p['size']) for p in after['packages']],
        status=after['status'],error=after['error'],checks=after['checks'],no_game_io=True,
        source='本机已有素材侧包；非网络或公开分发验证')
    (args.output/'installation-verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    service.close()
    print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(0 if result['ok'] else 1)


if __name__=='__main__':main()
