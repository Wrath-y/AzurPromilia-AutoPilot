"""固定已有蛋序列的共享识别对照；原0.35秒识别节拍，不发送游戏输入。"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
        os.environ[key] = '1'
    os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'] = '16000000'
    import psutil
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:1])
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    sys.path.insert(0, str(ROOT))
    from tools.offline_resources import limit_process_memory
    resources = limit_process_memory(768)
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    from src.image.minimap_special_icon import (detect_egg_minimap, detect_special_minimap,
        can_exclude_special_minimap, minimap_icon_rejection)
    from src.image.actual_special_kibo import ActualSpecialKiboDetector
    from src.perception.icon_tracking import SharedIconTracker
    from src.map.discovery_journal import CAPTURE_INTERVAL_SECONDS

    source = args.samples.resolve()
    output = args.output.absolute()
    if output.exists() or not output.resolve().is_relative_to(ROOT/'out'):
        raise ValueError('只写项目out下新的结果目录')
    for path in (args.samples.absolute(), output):
        if any(p.is_symlink() or getattr(p, 'is_junction', lambda: False)() for p in (path, *path.parents)):
            raise ValueError('不接受链接路径')
    raw = (source/'summary.json').read_bytes()
    if len(raw) > 2*1024*1024:
        raise ValueError('样本清单过大')
    summary = json.loads(raw)
    frames = summary.get('frames', [])
    if summary.get('capture_clock') != 'perf_counter' or not 1 <= len(frames) <= 32:
        raise ValueError('需要最多32帧原时间戳采样')
    detector = ActualSpecialKiboDetector()
    tracker = SharedIconTracker()
    last_stamp = -float('inf')
    rows, skipped = [], []
    for index, entry in enumerate(frames):
        stamp = entry['capture_timestamp']
        if stamp-last_stamp < CAPTURE_INTERVAL_SECONDS:
            skipped.append(index)
            continue
        last_stamp = stamp
        relative = Path(entry['full_frame'])
        if relative.is_absolute() or relative.drive or '..' in relative.parts:
            raise ValueError('帧路径越界')
        path = source/relative
        if path.is_symlink() or path.stat().st_size > 16*1024*1024:
            raise ValueError('帧路径或大小不合格')
        data = path.read_bytes()
        frame = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if frame is None or frame.shape != (1080,1920,3):
            raise ValueError('只接受原始完整1080p帧')
        start = time.perf_counter()
        specials = []
        for icon in [*detect_special_minimap(frame, world_visible=True),
                     *detector.detect(frame, world_visible=True)]:
            if minimap_icon_rejection(icon.center,frame.shape) is not None:
                continue
            if can_exclude_special_minimap(frame,icon.center,world_visible=True):
                continue
            if any(np.linalg.norm(np.asarray(icon.center)-previous.center) <= 6. for previous in specials):
                continue
            specials.append(icon)
        eggs = detect_egg_minimap(frame, world_visible=True)
        strict_ms = (time.perf_counter()-start)*1000.
        frame_id=f'{source.name}:{entry["sequence"]}'
        start = time.perf_counter()
        result=tracker.update(frame,frame_id=frame_id,captured_at=stamp,
            context=(source.name,'offline','unknown'),specials=specials,eggs=eggs)
        tracking_ms=(time.perf_counter()-start)*1000.
        row=dict(index=index,frame_id=frame_id,captured_at=stamp,file=entry['full_frame'],
            sha256=hashlib.sha256(data).hexdigest(),strict=dict(
                specials=[list(v.center) for v in specials],eggs=[list(v[0]) for v in eggs]),
            tracked=dict(specials=[list(v.center) for v in result.specials],
                         eggs=[list(v[0]) for v in result.eggs]),
            evidence=result.evidence,diagnostics=result.diagnostics,
            strict_ms=strict_ms,tracking_ms=tracking_ms)
        rows.append(row)
        print(json.dumps({k:row[k] for k in ('index','strict','tracked','tracking_ms')},ensure_ascii=False),flush=True)
    def timing(key):
        values=sorted(r[key] for r in rows)
        return dict(mean=sum(values)/len(values),p50=values[(len(values)-1)//2],maximum=max(values))
    report=dict(version=tracker.VERSION,resources=resources,cpu=1,opencv_threads=1,
        source_manifest_sha256=hashlib.sha256(raw).hexdigest(),cadence=CAPTURE_INTERVAL_SECONDS,
        processed=len(rows),skipped_by_original_cadence=skipped,
        strict_egg_frames=sum(bool(r['strict']['eggs']) for r in rows),
        tracked_egg_frames=sum(bool(r['tracked']['eggs']) for r in rows),
        strict_special_frames=sum(bool(r['strict']['specials']) for r in rows),
        tracked_special_frames=sum(bool(r['tracked']['specials']) for r in rows),
        strict_ms=timing('strict_ms'),tracking_ms=timing('tracking_ms'),rows=rows,
        no_game_io=True,ground_truth=None,scope='single egg encounter; not independent precision/recall',
        limits=['same source encounter as egg template','static special reference has no real temporal validation',
                'world visibility assumed; no screen recognizer or pose generated',
                'no position binding without source-matched map localization'])
    output.mkdir(parents=True,exist_ok=False)
    (output/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
