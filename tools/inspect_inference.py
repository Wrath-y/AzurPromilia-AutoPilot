"""只读列出本地模型后端能力；显式probe才载入模型，不触碰游戏。"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--backend',choices=('openvino','ort_cuda','ort_directml'),default='openvino')
    parser.add_argument('--device',default='CPU')
    args=parser.parse_args(argv)
    from src.inference.catalog import inspect_catalog
    result=dict(schema=1,providers=inspect_catalog(),no_game_io=True,probe_requested=args.probe)
    if args.model:
        from src.inference.manifest import load_manifest
        model=load_manifest(args.model)
        result['model']=dict(id=model.document['model_id'],version=model.document['version'],
                             digest=model.digest,verified=True,evaluation=model.document['evaluation'])
    if args.probe:
        if args.model is None:
            parser.error('--probe需要显式--model')
        from src.inference.factory import create_model
        session=create_model(args.model,backend=args.backend,device=args.device)
        try:
            result['initialized']=session.initialize()
            result['runtime_status']=session.status
        finally:
            session.close()
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return 2 if result.get('initialized') is False else 0


if __name__=='__main__':
    raise SystemExit(main())
