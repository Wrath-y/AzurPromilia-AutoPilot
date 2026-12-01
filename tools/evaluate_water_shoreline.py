"""离线水域岸线候选评估；只读已有ROI/走廊，绝不注入导航位置。"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,required=True,help='已有bounded_core_results.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-frames',type=int,default=64)
    parser.add_argument('--group',action='append',default=[],help='精确选择回放group；可重复，不选则评估全部组')
    args=parser.parse_args()
    if args.output.exists() or not 1 <= args.max_frames <= 360:
        raise SystemExit('输出须全新，帧数1..360')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM'):
        os.environ[key]='1'
    import psutil
    process=psutil.Process();process.cpu_affinity(process.cpu_affinity()[:1])
    from tools.offline_resources import limit_process_memory
    limits=limit_process_memory(768)
    import cv2
    import numpy as np
    from src.autopilot.geometry import MinimapRoi,crop_minimap
    from src.autopilot.localizer import CorridorImage
    from src.autopilot.shoreline_shadow import ShorelineShadow
    cv2.setNumThreads(1)
    replay_bytes=args.replay.read_bytes()
    document=json.loads(replay_bytes)
    available_groups={row.get('group','unknown') for row in document['rows']}
    if set(args.group)-available_groups:
        raise SystemExit('未知group：'+str(sorted(set(args.group)-available_groups)))
    rows=[row for row in document['rows'] if row.get('prior') is not None
          and (not args.group or row.get('group','unknown') in args.group)]
    # 优先覆盖原拒绝帧，再取原接受对照；不以未来位置筛选匹配。
    rows=sorted(rows,key=lambda row:(bool((row.get('candidate_fix') or {}).get('accepted')),row['captured_at']))[:args.max_frames]
    sources={};results=[];hashes={str(args.replay.resolve()):hashlib.sha256(replay_bytes).hexdigest()}
    for row in rows:
        path=Path(row['file'])
        data_root=next((parent for parent in path.parents if (parent/'special_kibo_outputs/route_corridors/felis/202.png').is_file()),None)
        if data_root is None:
            raise ValueError('缺同运行走廊，不借另一图的坐标')
        if data_root not in sources:
            png=data_root/'special_kibo_outputs/route_corridors/felis/202.png'
            meta_path=png.with_suffix('.json')
            raw=png.read_bytes();hashes[str(png)]=hashlib.sha256(raw).hexdigest()
            meta=json.loads(meta_path.read_bytes());hashes[str(meta_path)]=hashlib.sha256(meta_path.read_bytes()).hexdigest()
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            x0,y0,x1,y1=meta['bbox_px'];units=meta['units_per_meter']
            scale=92.8/(60*units);base_scale=meta['source']['width']/meta['world_size'][0];up=scale/base_scale
            ox=(x0+.5/up-meta['source']['width']/2)/base_scale
            oy=(meta['source']['height']/2-y0-.5/up)/base_scale
            corridor=CorridorImage(cv2.resize(image,(round(image.shape[1]*up),round(image.shape[0]*up)),interpolation=cv2.INTER_AREA),scale,ox,oy)
            sources[data_root]=ShorelineShadow(corridor)
        raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
        if digest!=row['sha256']:raise ValueError('原录图像身份变化')
        hashes[str(path)]=digest
        frame=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        roi=crop_minimap(frame,83) if frame.shape==(1080,1920,3) else MinimapRoi(frame[13:180,13:180],(83.5,83.),1.)
        result=sources[data_root].locate_roi(roi,row['captured_at'],prior=row['prior'],search_radius=row.get('search_radius') or 30.)
        result.update(file=str(path),group=row.get('group','unknown'),original_reason=(row.get('candidate_fix') or {}).get('reason'),
                      original_accepted=bool((row.get('candidate_fix') or {}).get('accepted')))
        original=(row.get('candidate_fix') or {}).get('position')
        if result['position'] is not None and original is not None:
            import math
            result['distance_from_original_sift_units']=math.dist(result['position'],original)
        results.append(result)
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest for path,digest in hashes.items())
    from collections import Counter
    durations=sorted(row['elapsed_ms'] for row in results)
    latency={name:(float(np.percentile(durations,q)) if durations else None)
             for name,q in (('p50_ms',50),('p95_ms',95),('max_ms',100))}
    grouped={group:dict(frames=sum(row['group']==group for row in results),
                       original_accepted=sum(row['original_accepted'] for row in results if row['group']==group),
                       reasons=dict(Counter(row['reason'] for row in results if row['group']==group)))
             for group in sorted({row['group'] for row in results})}
    report=dict(scope='offline_shadow_only_no_navigation_injection',source_unchanged=True,
        independent_ground_truth=False,limits=limits,frames=len(results),groups=grouped,
        latency=latency,peak_working_set_bytes=process.memory_info().peak_wset,
        selection='old_rejected_first_then_captured_at_not_normal_speed_classification',
        reasons=dict(Counter(row['reason'] for row in results)),candidate_count=sum(row['accepted'] for row in results),
        results=results,inputs_sha256=hashes,
        note='JPEG稀疏采样、既有SIFT与先验均非独立真值；首次梯度域准备计入预算，生产默认不接入')
    args.output.mkdir(parents=True)
    (args.output/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({key:value for key,value in report.items() if key not in ('results','inputs_sha256')},ensure_ascii=False))


if __name__=='__main__':main()
