"""蛋完整发现链回放：两个独立临时Journal，原始同帧时钟，不伪造地图位姿。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENCV_FOR_THREADS_NUM'):os.environ[key]='1'
    import psutil
    process=psutil.Process();process.cpu_affinity(process.cpu_affinity()[:1]);process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    sys.path.insert(0,str(ROOT))
    from tools.offline_resources import limit_process_memory
    resources=limit_process_memory(768)
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    from src.map.discovery_journal import DiscoveryJournal,CAPTURE_INTERVAL_SECONDS
    from src.image.actual_special_kibo import ActualSpecialKiboDetector
    from src.map.special_kibo_sightings import SpecialKiboSightings
    from viewer.data import sighting_view,group_sightings
    from tools.verify_shell_shadow import bounded
    source=a.samples.resolve();out=a.output.absolute()
    if out.exists() or not out.resolve().is_relative_to(ROOT/'out'):raise ValueError('只写新out目录')
    raw=bounded(source/'summary.json',2*1024*1024);meta=json.loads(raw)
    if meta.get('capture_clock')!='perf_counter' or len(meta['frames'])>32:raise ValueError('需要有界原时间戳序列')
    class Clock:
        def set_frame(self,stamp,wall):self.stamp,self.wall,self.start=stamp,wall,time.perf_counter()
        def perf_counter(self):return self.stamp+.01+time.perf_counter()-self.start
        def time(self):return self.wall+.01+time.perf_counter()-self.start
    rows=[];results={}
    with TemporaryDirectory(prefix='skibo-core-icons-') as directory:
        root=Path(directory);owners={};clocks={};reports={};notifications={}
        for variant in ('legacy','tracked','multitracked'):
            clock=Clock();clocks[variant]=clock;reports[variant]={};notifications[variant]=[]
            sightings=SpecialKiboSightings(root/variant/'special',map_id='felis')
            egg=root/variant/'eggs.json';egg.parent.mkdir(parents=True,exist_ok=True)
            journal=DiscoveryJournal(detector=ActualSpecialKiboDetector(),sightings=sightings,
                egg_path=egg,map_id='felis',units_per_meter=3.2768,radius_m=60.,report=reports[variant],
                log=lambda message,notify=False,v=variant:notifications[v].append(dict(message=message,notify=notify)),
                ocr=lambda *args,**kwargs:[],show_count=lambda count:None,clock=clock,boss_sites=[])
            journal.configure_shared_icon_tracking(variant!='legacy', variant=variant)
            owners[variant]=journal
        last=-float('inf')
        for index,entry in enumerate(meta['frames']):
            stamp=entry['capture_timestamp']
            if stamp-last<CAPTURE_INTERVAL_SECONDS:continue
            last=stamp
            path=Path(entry['full_frame'])
            if path.is_absolute() or path.drive or '..' in path.parts:raise ValueError('源路径越界')
            data=bounded(source/path,16*1024*1024);frame=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if frame is None or frame.shape!=(1080,1920,3):raise ValueError('需要原1080p帧')
            row=dict(index=index,sha256=hashlib.sha256(data).hexdigest(),results={})
            for variant,journal in owners.items():
                clocks[variant].set_frame(stamp,entry['capture_time_unix'])
                journal.capture(frame,pose=None,pose_error=None,pose_verified=False,frame_stamp=stamp,
                    frame_id=f'egg-source:{entry["sequence"]}',run_id='egg-source',route_id='offline')
                row['results'][variant]=dict(eggs=len(journal.eggs),observations=sum(r.get('observations',0) for r in journal.eggs),
                    source_stamps=[r.get('capture_timestamp') for r in journal.eggs],
                    tracking=reports[variant].get('shared_icon_tracking'))
            # 深拷贝防止report后续帧更新覆写这一帧结果。
            rows.append(json.loads(json.dumps(row,ensure_ascii=False)))
        for variant,journal in owners.items():
            journal.flush_eggs()
            journal.snapshots.flush()
            stored=json.loads(journal.egg_path.read_text(encoding='utf-8'))
            views=[sighting_view(record,'egg-source',i,'felis',3.2768,egg=True) for i,record in enumerate(journal.eggs)]
            groups=group_sightings(views,persistent=True)
            results[variant]=dict(records=journal.eggs,stored=stored,groups=groups,
                reported=reports[variant],notifications=notifications[variant],
                snapshots_written=sum(1 for path in (root/variant/'special/candidates').rglob('*.png')))
            evidence=root/variant/'egg_evidence'
            results[variant]['egg_images_written']=sum(1 for _ in evidence.glob('*.png'))
        result=dict(resources=resources,no_game_io=True,pose_provided=False,
            source_manifest_sha256=hashlib.sha256(raw).hexdigest(),rows=rows,results=results,
            scope='single existing encounter through real journal, detectors, tracker, persistence and viewer',
            limits=['No independent recall estimate','No real source pose, therefore deliberately unlocated',
                    'Directory binding tested separately with controlled same-frame geometry'])
        out.mkdir(parents=True,exist_ok=False)
        (out/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps({v:{'records':len(r['records']),'observations':sum(x.get('observations',0) for x in r['records']),
            'images':r['egg_images_written'],'snapshots':r['snapshots_written'],'positions':[x['position'] for x in r['groups']]}
            for v,r in results.items()},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
