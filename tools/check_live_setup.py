"""只读前置检查与可选合成OCR探针，不启动游戏/截图/输入。"""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skibo.live_setup import inspect_setup, ocr_smoke


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--ocr-model-dir',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--probe-ocr',action='store_true',help='仅对合成空白图运行本地模型，不读取屏幕')
    args=parser.parse_args()
    report=inspect_setup(args.data_root,ROOT,model_dir=args.ocr_model_dir)
    ok=report['offline_prerequisites_ok']
    if args.probe_ocr and ok:
        report['ocr_smoke']=ocr_smoke(args.data_root,args.ocr_model_dir)
        ok=bool(report['ocr_smoke']['ok'])
    report['ok']=ok
    text=json.dumps(report,ensure_ascii=False,indent=2)
    if args.output:
        target=args.output.resolve()
        # 诊断只允许写测试目录；不覆盖用户配置、既有证据或任意磁盘路径。
        if not target.is_relative_to((ROOT/'out').resolve()):raise SystemExit('报告只能写入项目out测试目录')
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('x',encoding='utf-8') as handle:handle.write(text+'\n')
    print(text)
    return 0 if ok else 1


if __name__=='__main__':raise SystemExit(main())
