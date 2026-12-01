"""8K显示离线对照/可选浏览器夹具：所有输出必须是新目录，只读本地源。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw
from skibo.map_display import MapDisplay, file_identity


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1024**2):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--objects', action='store_true')
    parser.add_argument('--serve', type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output必须是全新目录')
    args.output.mkdir(parents=True)
    root = args.source_root or args.output
    source = args.source or args.output / 'synthetic8k.png'
    if args.source is None:
        with Image.new('RGB', (8192,8192), '#18374d') as image:
            draw = ImageDraw.Draw(image)
            for x in range(0,8192,32):
                draw.rectangle((x,0,x+15,8191), fill=(x%256,160,50))
            for y in range(0,8192,512):
                draw.line((0,y,8191,y),fill='white',width=3)
            image.save(source,compress_level=1)
    before, identity = digest(source), file_identity(source)
    service = MapDisplay(root, output=args.output / 'generations',
        catalog=ROOT/'resources/setup-catalog.json' if args.objects else None)
    peak = [0]
    stop = threading.Event()
    def monitor():
        import ctypes
        class Memory(ctypes.Structure):
            _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong),
                ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
                ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]
        ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
        handle=ctypes.windll.kernel32.GetCurrentProcess()
        while not stop.wait(.01):
            value=Memory();value.cb=ctypes.sizeof(value)
            if not ctypes.windll.psapi.GetProcessMemoryInfo(handle,ctypes.byref(value),value.cb):
                raise OSError('无法读取进程内存')
            peak[0]=max(peak[0],value.WorkingSetSize)
    monitor_thread=threading.Thread(target=monitor,daemon=True);monitor_thread.start()
    start=time.perf_counter();low=None
    job=service.request('island', source, [8192,8192])
    while True:
        status=service.status(job)
        if status['available'] and low is None:low=time.perf_counter()-start
        if status['state'] != 'preparing':break
        if time.perf_counter()-start>120:raise RuntimeError('准备超时')
        time.sleep(.01)
    elapsed=time.perf_counter()-start
    stop.set();monitor_thread.join(1)
    if status['state']!='ready':raise RuntimeError(status)
    # 20次跨区、5层缩放；每个tile GET只读小文件，不完整hash/decode。
    reads=0;maximum=0
    for _ in range(20):
        for z in range(5):
            for x,y in ((0,0),(2**z-1,0),(0,2**z-1),(2**z-1,2**z-1)):
                path=service.path(job,z,x,y,status['display_revision'])
                if path is None:raise RuntimeError('tile missing')
                maximum=max(maximum,len(path.read_bytes()));reads+=1
    report=dict(ok=True,source=str(source),source_size=source.stat().st_size,
        first_layer_seconds=low,ready_seconds=elapsed,peak_working_set_mb=peak[0]/1024**2,
        stats=service.stats,tile_reads=reads,max_tile_bytes=maximum,
        generation_bytes=sum(p.stat().st_size for p in (args.output/'generations').rglob('*') if p.is_file()),
        source_unchanged=(before==digest(source) and identity==file_identity(source)))
    (args.output/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if args.serve:
        from tools.frontend_ui_fixture import seed_ui_fixture, create_ui_app
        import shutil
        import uvicorn
        fixture=args.output/'ui-data';fixture.mkdir()
        seed_ui_fixture(fixture)
        shutil.copyfile(source,fixture/'assets/map/island.png')
        map_path=fixture/'assets/map/island.json'
        data=json.loads(map_path.read_text(encoding='utf-8'))
        data.update(world_size=[8192,8192],base_image='island.png')
        map_path.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
        app,runtime=create_ui_app(fixture,token='map-display-test',readonly=True,static_dir=ROOT/'frontend/dist')
        # 初次低层发布/后台逐层切换在新UI session重新验；原目录只读。
        uvicorn.run(app,host='127.0.0.1',port=args.serve,log_level='warning')
        runtime.shutdown()
    service.close()


if __name__=='__main__':
    main()
