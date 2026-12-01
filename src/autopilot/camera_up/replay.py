"""D旋转地图测量的有界离线回放，不导入导航任务或输入通道。"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from src.autopilot.arrow import ArrowReader
from src.autopilot.localizer import CorridorImage
from src.perception.sampled_discovery import (MAX_JSON, computation_limits, digest, read_bytes,
    read_frame, read_sources, safe_path, write_json)
from .contracts import FrameIdentity
from .discovery import icon_evidence
from .geometry import character_world_yaw
from .localizer import SiftCameraUpLocalizer, MAX_CORRIDOR_SIDE, MAX_CORRIDOR_PIXELS
from .tracking import CameraUpTracker


def load_reference(path, expected_map):
    path=safe_path(path)
    raw=read_bytes(path,MAX_JSON)
    doc=json.loads(raw)
    if (not isinstance(doc,dict) or doc.get('schema')!=1 or doc.get('map_id')!=expected_map
            or doc.get('coordinate_system')!='project_world_east_north'):
        raise ValueError('参考图必须有匹配地图和project_world_east_north坐标声明')
    relative=doc.get('image')
    if not isinstance(relative,str) or Path(relative).name!=relative or ':' in relative or '\\' in relative:
        raise ValueError('参考图必须是清单旁的一个文件')
    image_path=safe_path(path.parent/relative)
    payload=read_bytes(image_path,8*1024*1024)
    if digest(payload)!=doc.get('image_sha256'):
        raise ValueError('参考图hash不符')
    if len(payload)<24 or payload[:8]!=b'\x89PNG\r\n\x1a\n':
        raise ValueError('参考图只接受有界PNG')
    w,h=int.from_bytes(payload[16:20],'big'),int.from_bytes(payload[20:24],'big')
    if min(w,h)<=0 or max(w,h)>MAX_CORRIDOR_SIDE or w*h>MAX_CORRIDOR_PIXELS:
        raise ValueError('参考图超过局部走廊预算')
    image=cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
    values=[doc.get(k) for k in ('scale','ox','oy','units_per_meter')]
    if image is None or any(type(x) not in (int,float) or not math.isfinite(x) for x in values):
        raise ValueError('参考图或坐标换算无效')
    scale,ox,oy,units=values
    if scale<=0 or units<=0:
        raise ValueError('尺度必须为正')
    return CorridorImage(image,float(scale),float(ox),float(oy)),units,doc,dict(
        manifest_sha256=digest(raw),image_sha256=digest(payload),manifest=str(path),image=str(image_path))


def replay(source,reference,output,*,absolute_interval=.75):
    source,reference,output=map(safe_path,(source,reference,output))
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('输出必须是源目录之外的新目录')
    if reference.is_relative_to(output):
        raise ValueError('输出不能包含参考来源')
    if not .25<=absolute_interval<=2.:
        raise ValueError('绝对配准间隔仅允许0.25–2秒')
    with computation_limits():
        return _replay(source,reference,output,absolute_interval)


def measure_frame(localizer,tracker,frame,identity,*,last_absolute,prior,absolute_interval):
    """定时绝对配准失败时仍领取本帧短时跟踪，不延长锚龄或重打时间。"""
    tracking=absolute=None
    due=identity.captured_at-last_absolute>=absolute_interval
    if not due:
        tracking=tracker.update(frame,identity)
    if due or not tracking.accepted:
        absolute=localizer.locate(frame,identity,prior=prior,
            search_radius=160./localizer.corridor.scale if prior is not None else None)
        if absolute.accepted:
            tracker.update(frame,identity,absolute_fix=absolute)
            return absolute,tracking,absolute,identity.captured_at
        if tracking is None:
            tracking=tracker.update(frame,identity)
        # 只有同帧、仍在原跟踪预算内的结果才可接续，原拒识保留在absolute_attempt。
        selected=tracking if tracking.accepted else absolute
        return selected,tracking,absolute,last_absolute
    return tracking,tracking,absolute,last_absolute


def _replay(source,reference,output,interval):
    source_doc,entries,source_sha,hashes=read_sources(source,expected_orientation='camera_up')
    mid=source_doc.get('map_id')
    if not isinstance(mid,str) or not mid:
        raise ValueError('旋转来源缺地图声明')
    corridor,units,reference_doc,reference_proof=load_reference(reference,mid)
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    report=dict(schema=1,scheme_id='camera_up_sift',kind='camera_up_measurement_replay',
        minimap_mode='camera_up',source_mode_basis=source_doc.get('mode_basis'),map_id=mid,
        source_sha256=source_sha,source_images_sha256=hashes,reference=reference_proof,
        input_control=False,navigation_started=False,absolute_verified=False,
        status='incomplete',rows=rows,accuracy=None,
        limitations=['仅测量候选，未启用D自动飞行','几何sigma非实机误差标定','4Hz采样不能证明实时控制时延'])
    try:
        localizer=SiftCameraUpLocalizer(corridor)
        tracker=CameraUpTracker(corridor)
        try:
            arrow=ArrowReader()
            report['arrow_status']='available'
        except (OSError,RuntimeError,ValueError) as exc:
            arrow=None;report['arrow_status']='unavailable: '+str(exc)[:256]
        last_absolute=-math.inf
        prior=reference_doc.get('initial_position')
        if prior is not None and (not isinstance(prior,list) or len(prior)!=2
                or any(type(x) not in (int,float) or not math.isfinite(x) for x in prior)):
            raise ValueError('初始搜索先验无效')
        for index,entry in enumerate(entries):
            frame=read_frame(source,entry,hashes[entry['full_frame']])
            identity=FrameIdentity(f'{source_sha[:24]}:{entry.get("sequence",index)}',entry['capture_timestamp'],
                output.name,'readonly-measurement',mid,0)
            started=time.perf_counter()
            selected,tracking,absolute,last_absolute=measure_frame(localizer,tracker,frame,identity,
                last_absolute=last_absolute,prior=prior,absolute_interval=interval)
            if selected.accepted:
                prior=selected.position
            reading=arrow.read_frame(frame) if arrow is not None else None
            screen_angle=float(reading.heading) if reading is not None and reading.accepted else None
            world_angle=(character_world_yaw(selected.camera_yaw,screen_angle)
                if screen_angle is not None and selected.accepted else None)
            icons=icon_evidence(frame,identity,selected,corridor,units_per_meter=units)
            rows.append(dict(source=identity.to_dict(),frame_sha256=hashes[entry['full_frame']],
                measurement=selected.to_dict(),tracking=None if tracking is None else tracking.to_dict(),
                absolute_attempt=None if absolute is None else absolute.to_dict(),
                arrow_screen=None if reading is None else reading.to_dict(),character_world_yaw=world_angle,
                icons=icons,host_elapsed_ms=(time.perf_counter()-started)*1000))
        report['status']='complete' if source_doc.get('complete') else 'source_incomplete'
    except Exception as exc:
        report['error']=f'{type(exc).__name__}: {exc}'[:1024]
    report['source_unchanged']=(digest(read_bytes(source/'summary.json',MAX_JSON))==source_sha
        and all(digest(read_bytes(source/name,8*1024*1024))==sha for name,sha in hashes.items()))
    report['reference_unchanged']=(digest(read_bytes(reference,MAX_JSON))==reference_proof['manifest_sha256']
        and digest(read_bytes(Path(reference_proof['image']),8*1024*1024))==reference_proof['image_sha256'])
    if not report['source_unchanged'] or not report['reference_unchanged']:
        report['status']='source_changed'
    report['counts']=dict(source_frames=len(entries),processed=len(rows),accepted=sum(r['measurement']['accepted'] for r in rows),
        absolute=sum(r['measurement']['accepted'] and r['measurement']['method']=='sift_similarity' for r in rows),
        tracked=sum(r['measurement']['accepted'] and r['measurement']['method']=='relative_flow' for r in rows))
    write_json(output/'summary.json',report)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True,help='带hash/坐标换算的局部走廊清单')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    result=replay(args.source,args.reference,args.output)
    print(json.dumps(dict(status=result['status'],counts=result['counts'],output=str(args.output)),ensure_ascii=False))
    return 0 if result['status']=='complete' else 2
