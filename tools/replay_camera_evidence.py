"""只读保存帧/时序，验证角色箭头与位移裁决；不捕获、不发键，不执行第三方代码。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from src.image.character_heading import CharacterHeadingReader
from src.image.detection_assets import read_image
from src.map.camera_navigation import CameraNavConfig,CameraNavigation,PositionFix
from src.map.geometry import Point


def replay_run(directory,reader):
    directory=Path(directory)
    summary=directory/'summary.json'
    if not summary.is_file():raise ValueError('回放目录缺少summary.json')
    raw=summary.read_bytes()
    report=json.loads(raw.decode('utf-8-sig'))
    rows=[]
    for image in sorted(directory.glob('flight_*.png')):
        frame=read_image(image)
        if frame is None:continue
        started=time.perf_counter()
        result=reader.read(frame,source='minimap_arrow')
        seconds=time.perf_counter()-started
        rows.append(dict(file=image.name,sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                         capture_shape=list(frame.shape),seconds=seconds,result=result.to_dict()))
    events=report.get('camera_steering',{}).get('events',[])
    probes=[]
    for index,event in enumerate(events):
        if event.get('event')!='heading_confirmed' or event.get('source')!='minimap_displacement':continue
        yaw=next((value for value in reversed(events[:index]) if value.get('event')=='yaw_committed'),None)
        if yaw is None:continue
        ppd=report.get('control_settings',{}).get('pixels_per_degree',15.)
        before=yaw['camera_prior']+yaw['mouse_dx']/ppd
        nav=CameraNavigation(PositionFix(Point(0.,0.),100.,'tp_cache',2.),before,
                             speed=10.,config=CameraNavConfig(units=1.,pixels_per_degree=ppd,max_pixels=400))
        nav.heading_phase='confirmed'
        nav.camera_source='minimap_displacement'
        nav.commit_yaw(yaw['mouse_dx'],at=101.,moving=True)
        nav._confirm_heading(event['heading'],102.,'minimap_displacement')
        probes.append(dict(raw_displacement_heading=event['heading'],mouse_dx=yaw['mouse_dx'],
            original_camera_prior=yaw['camera_prior'],corrected_camera_prior=nav.heading,
            stop_reason=nav.stop_reason,trained_pixel_samples=len(nav._calib_samples),
            scope='原记录数据的纯策略裁决回放，不是新实机或输入重放'))
    return dict(run_id=directory.name,source_sha256=hashlib.sha256(raw).hexdigest(),
                original_status=report.get('status'),images=rows,displacement_policy_probes=probes)


def run(source_root,summary_dirs,output):
    output=Path(output).resolve()
    allowed=(ROOT/'out').resolve()
    if output==allowed or not output.is_relative_to(allowed) or output.exists():
        raise ValueError('输出须为out下尚不存在的独立目录，拒绝覆盖任何证据')
    reader=CharacterHeadingReader(Path(source_root).resolve())
    results=[replay_run(path,reader) for path in summary_dirs]
    images=[row for result in results for row in result['images']]
    timings=[row['seconds'] for row in images]
    payload=dict(scope='只读保存帧和原始位移事件，未发送真实输入；接受率不是独立实机准确率',
                 images=len(images),accepted=sum(row['result']['heading'] is not None for row in images),
                 median_seconds=statistics.median(timings) if timings else None,
                 max_seconds=max(timings,default=None),runs=results,
                 external_code_executed=False,new_dependencies=[])
    output.mkdir(parents=True,exist_ok=False)
    (output/'replay.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-data-root',type=Path,required=True)
    parser.add_argument('--run',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=run(args.source_data_root,args.run,args.output)
    print(json.dumps({k:v for k,v in result.items() if k!='runs'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
