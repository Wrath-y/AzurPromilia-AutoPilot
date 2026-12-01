"""从已下载的公开快照构建本地栖息地目录，输出只允许新目录。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from src.map.habitat_catalog import build_document, safe_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = safe_path(args.output)
    if output.exists():
        raise FileExistsError('输出目录已存在，不覆盖')
    documents = []
    for scene, mid in ((100, 'sprout_valley'), (101, 'felis')):
        path = safe_path(args.source / f'markers_{scene}.json')
        if path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError('源文件超限')
        raw = path.read_bytes()
        documents.append((mid, build_document(json.loads(raw), map_id=mid, scene_id=scene,
                                              source_sha256=hashlib.sha256(raw).hexdigest())))
    output.mkdir(parents=True, exist_ok=False)
    for mid, doc in documents:
        (output / f'{mid}.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(dict(map_id=mid, habitats=len(doc['habitats']), species=len(doc['species'])), ensure_ascii=False))


if __name__ == '__main__':
    main()
