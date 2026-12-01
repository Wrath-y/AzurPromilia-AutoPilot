"""显式小地图fixtures的同帧掩膜比较；没有像素真值时不输出精度。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def compare(source, output):
    import cv2
    import numpy as np
    from src.autopilot.icon_mask import build_icon_query_mask
    from src.autopilot.aa_icon_mask import build_structural_mask
    from src.perception.lab_io import new_output, write_json
    source, output = Path(source).resolve(), Path(output).resolve()
    files = sorted(source.glob('*.png'))
    if not 1 <= len(files) <= 24 or not output.is_relative_to(ROOT/'out') or output.exists():
        raise ValueError('只接受1至24张显式PNG，输出须为out新目录')
    rows, images = [], []
    for path in files:
        if path.is_symlink() or path.stat().st_size > 4*1024*1024:
            raise ValueError('图像必须为有界普通PNG')
        data = path.read_bytes()
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or max(frame.shape[:2]) > 512:
            raise ValueError('输入必须为小地图ROI，不接受整帧或隐式缩放')
        base = np.full(frame.shape[:2], 255, np.uint8)
        started = time.perf_counter()
        coarse = build_icon_query_mask(frame, base)
        coarse_ms = (time.perf_counter()-started)*1000
        started = time.perf_counter()
        structure, diag = build_structural_mask(frame, base)
        structural_ms = (time.perf_counter()-started)*1000
        rows.append(dict(file=path.name, sha256=hashlib.sha256(data).hexdigest(), shape=list(frame.shape),
            coarse_excluded=int(np.count_nonzero(coarse == 0)), structure_excluded=int(np.count_nonzero(structure == 0)),
            coarse_ms=coarse_ms, structural_ms=structural_ms, diagnostics=diag,
            accuracy=None, labels='existing fixture name is context; no reviewed pixel ground truth'))
        def overlay(mask):
            image = frame.copy()
            selected = mask == 0
            image[selected] = (image[selected].astype(np.float32)*.4+np.array([0,0,255])*.6).astype(np.uint8)
            return image
        images.append((path.stem, np.hstack((frame, overlay(coarse), overlay(structure)))))
    destination = new_output(output)
    for name, image in images:
        ok, encoded = cv2.imencode('.png', image)
        if not ok:
            raise OSError('比较图编码失败')
        (destination/(name+'-off-coarse-structure.png')).write_bytes(encoded.tobytes())
    result = dict(scope='same-frame explicit ROI mask comparison; not detection or localization accuracy',
                  production_enabled=False, no_game_io=True, rows=rows)
    write_json(destination/'comparison.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import os
    import psutil
    p = psutil.Process(); p.cpu_affinity(p.cpu_affinity()[:1]); p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENCV_FOR_THREADS_NUM'):
        os.environ[name] = '1'
    import cv2
    cv2.setNumThreads(1)
    from tools.offline_resources import limit_process_memory
    limit_process_memory(768)
    result = compare(args.source, args.output)
    print(json.dumps({**{k:v for k,v in result.items() if k!='rows'},
        'rows': [{k:r[k] for k in ('file','coarse_excluded','structure_excluded','structural_ms')}
                 for r in result['rows']]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
