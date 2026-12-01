"""N3/N6同来源有限回放：真实录制只比较候选，不补造定位真值。"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024*1024), b''):
            value.update(part)
    return value.hexdigest()


def read_json(path, limit):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > limit:
        raise ValueError('回放JSON缺失、为链接或超过预算')
    return json.loads(path.read_text(encoding='utf-8'))


def replay(run, corridor_path, output, *, limit=24, mask_only=False):
    import cv2
    import numpy as np
    from src.autopilot.aa_icon_mask import build_structural_mask
    from src.autopilot.aa_localizer import AALayeredLocalizer, AAPatchLocalizer
    from src.autopilot.aa_structural_sift import StructuralSiftLocalizer
    from src.autopilot.geometry import MinimapRoi, ring_mask
    from src.autopilot.icon_mask import build_icon_query_mask
    from src.autopilot.localizer import CorridorImage, SiftCorridorLocalizer, QUERY_HALF, QUERY_R_IN, QUERY_R_OUT
    from src.perception.navigation_evaluation import evaluate_navigation_evidence
    from src.perception.lab_io import new_output, write_json

    run, corridor_path, output = Path(run).resolve(), Path(corridor_path).resolve(), Path(output).resolve()
    if not output.is_relative_to(ROOT/'out') or output.exists() or not 1 <= limit <= 32:
        raise ValueError('只允许out下新目录，最多32帧')
    report_path = run/'summary.json'
    report = read_json(report_path, 8*1024*1024)
    meta_path = corridor_path.with_suffix('.json')
    meta = read_json(meta_path, 1024*1024)
    if str(meta.get('route_id')) != '202' or report.get('map_id') != 'felis':
        raise ValueError('本次有界回放只接受已核对的felis/202素材')
    route = report.get('planned_routes', [{}])[0]
    points = route.get('waypoints', [])
    if (str(route.get('route_id')) != '202' or len(points) != len(meta.get('waypoints', []))
            or any(math.dist((p['x'], p['y']), xy) > 1e-6 for p, xy in zip(points, meta['waypoints']))):
        raise ValueError('报告航线与走廊来源不一致')
    units = report.get('units_per_meter')
    if type(units) not in (int, float) or not math.isfinite(units) or units <= 0:
        raise ValueError('报告没有有效米制比例')
    if not corridor_path.is_file() or corridor_path.stat().st_size > 32*1024*1024:
        raise ValueError('走廊图超过读取预算')
    crop = cv2.imdecode(np.fromfile(corridor_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    x0, y0, x1, y1 = meta['bbox_px']
    if crop is None or crop.shape[:2] != (y1-y0, x1-x0) or crop.size > 16_000_000*3:
        raise ValueError('走廊图与元数据尺寸不一致')
    scale = 92.8/(60.*units)
    base_scale = meta['source']['width']/meta['world_size'][0]
    up = scale/base_scale
    w, h = round(crop.shape[1]*up), round(crop.shape[0]*up)
    ox = (x0+.5/up-meta['source']['width']/2.)/base_scale
    oy = (meta['source']['height']/2.-y0-.5/up)/base_scale
    corridor = CorridorImage(cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA), scale, ox, oy)
    trace_paths = list((run/'autopilot').glob('route_202_*/trace.jsonl'))
    if len(trace_paths) != 1 or trace_paths[0].stat().st_size > 16*1024*1024:
        raise ValueError('需要唯一有界202 trace')
    trace = trace_paths[0]
    images, ticks = [], []
    for line in trace.open(encoding='utf-8'):
        row = json.loads(line)
        if row.get('type') == 'tick':
            ticks.append(row)
        elif row.get('type') == 'img':
            images.append(row)
    if not images:
        raise ValueError('没有保存ROI')
    count = min(limit, len(images))
    indexes = sorted({round(i*(len(images)-1)/max(1, count-1)) for i in range(count)})
    names = ('A_sift', 'candidate_layered', 'candidate_layered_structure', 'candidate_patch_structure')
    models = {
        names[0]: SiftCorridorLocalizer(corridor),
        names[1]: AALayeredLocalizer(corridor),
        names[2]: AALayeredLocalizer(corridor, mask_builder=build_structural_mask),
        names[3]: AAPatchLocalizer(corridor, mask_builder=build_structural_mask),
    }
    if mask_only:
        names = ('A_sift', 'A_sift_coarse_mask', 'candidate_structural_sift')
        models = {names[0]: SiftCorridorLocalizer(corridor),
                  names[1]: SiftCorridorLocalizer(corridor, icon_mask_enabled=True),
                  names[2]: StructuralSiftLocalizer(corridor)}
    cv2.setNumThreads(1)
    warmup = {}
    for name, model in models.items():
        started = time.perf_counter()
        while model.prepare(max_tiles=1):
            pass
        warmup[name] = (time.perf_counter()-started)*1000
    evaluations = {name: {'schema': 1, 'task': 'localization', 'samples': []} for name in names}
    rows, failures = [], []
    ring = ring_mask(167, (83.5, 83.), QUERY_R_IN, QUERY_R_OUT)
    for image_index in indexes:
        image = images[image_index]
        stamp, filename = image['captured_at'], image['file']
        if Path(filename).name != filename:
            raise ValueError('ROI路径不是直接文件名')
        path = trace.parent/filename
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024*1024:
            raise ValueError('ROI缺失或超出预算')
        pixels = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if pixels is None or pixels.shape != (193, 193, 3):
            raise ValueError('回放只接受Recorder原193px ROI')
        previous = [tick for tick in ticks if type(tick.get('stamp')) in (int, float)
                    and type(tick.get('t')) in (int, float) and tick['stamp'] <= tick['t'] < stamp]
        if not previous or stamp-previous[-1]['t'] > .75:
            failures.append({'file': filename, 'reason': 'missing_previous_prior'})
            continue
        prior = (previous[-1]['x'], previous[-1]['y'])
        full = MinimapRoi(pixels, (96.5, 96.), image['scale'])
        cropped = MinimapRoi(pixels[13:180, 13:180], (83.5, 83.), image['scale'])
        structure, mask_diag = build_structural_mask(cropped.image, ring)
        coarse = build_icon_query_mask(cropped.image, ring)
        row = {'file': filename, 'sha256': digest(path), 'captured_at': stamp,
               'prior': list(prior), 'prior_from': previous[-1]['t'],
               'prior_source_frame_at': previous[-1]['stamp'],
               'prior_basis': 'previous recorded estimate; not truth', 'results': {},
               'masks': {'base_valid': int(np.count_nonzero(ring)),
                         'coarse_valid': int(np.count_nonzero(coarse)),
                         'structure_valid': int(np.count_nonzero(structure)), 'structure': mask_diag}}
        frame_id = f'{run.name}:{filename}'
        for name, model in models.items():
            started = time.perf_counter()
            fix = model.locate_roi(cropped if type(model) is SiftCorridorLocalizer else full, stamp,
                                   prior=prior, search_radius=60.)
            compute_ms = (time.perf_counter()-started)*1000
            row['results'][name] = {'fix': fix.to_dict(), 'compute_ms': compute_ms,
                                    'diagnostics': getattr(model, 'last_diagnostics', None)}
            evaluations[name]['samples'].append({
                'id': frame_id, 'group_id': run.name, 'source_frame_id': frame_id, 'captured_at': stamp,
                'prediction': {'position': list(fix.position) if fix.position is not None else None,
                               'accepted': bool(fix.accepted), 'captured_at': stamp},
                'truth': {'position': None, 'review_status': 'pending', 'source': 'manual_visual', 'independent': False},
                'units_per_meter': units,
            })
        accepted = [r['fix']['position'] for r in row['results'].values() if r['fix']['accepted']]
        row['accepted_spread_m'] = max((math.dist(a,b)/units for a in accepted for b in accepted), default=None)
        rows.append(row)
    summary = {'scope': 'saved lossy ROI / shared previous estimate / not live accuracy',
        'no_game_io': True, 'production_enabled': False, 'source_run': run.name,
        'source_hashes': {'summary': digest(report_path), 'trace': digest(trace),
                          'corridor': digest(corridor_path), 'corridor_metadata': digest(meta_path)},
        'cold_prepare_ms': warmup, 'processed': len(rows), 'missing_prior': failures, 'modules': {},
        'limits': ['JPEG90 ROI not exact production frame', 'no independent localization truth',
                   'compute_ms is offline processing, not source age or end-to-end latency',
                   ('structural mask applies only to independent SIFT candidate; A default unchanged' if mask_only else
                    'structural mask applies to gradient verification only; base SIFT ring unchanged')]}
    for name in names:
        times = sorted(row['results'][name]['compute_ms'] for row in rows)
        summary['modules'][name] = {
            'accepted': sum(row['results'][name]['fix']['accepted'] for row in rows),
            'reasons': dict(Counter(row['results'][name]['fix']['reason'] or 'accepted' for row in rows)),
            'compute_ms': {'p50': times[math.ceil(len(times)*.5)-1] if times else None,
                           'p95': times[math.ceil(len(times)*.95)-1] if times else None,
                           'max': max(times, default=None)},
        }
    destination = new_output(output)
    write_json(destination/'comparison.json', summary)
    write_json(destination/'rows.json', rows)
    for name, document in evaluations.items():
        write_json(destination/f'{name}-evidence.json', document)
        write_json(destination/f'{name}-evaluation.json', evaluate_navigation_evidence(document, max_position_error_m=10.))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--corridor', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=24)
    parser.add_argument('--mask-only', action='store_true', help='仅比较SIFT固定环、粗颜色与结构掩膜')
    args = parser.parse_args()
    import os
    import psutil
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:1])
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
        os.environ[key] = '1'
    from tools.offline_resources import limit_process_memory
    print(json.dumps({'resource_limit': limit_process_memory(768)}, ensure_ascii=False), flush=True)
    print(json.dumps(replay(args.run, args.corridor, args.output, limit=args.limit,
                            mask_only=args.mask_only), ensure_ascii=False))


if __name__ == '__main__':
    main()
