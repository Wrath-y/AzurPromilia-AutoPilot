"""冻结用户端从空地图目录实际下载两图；不执行真实引擎或游戏输入。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request


def verify(bundle, output, timeout=1800):
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = output / '空地图数据'
    data.mkdir()
    token = secrets.token_urlsafe(24)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    opener = build_opener(ProxyHandler({}))
    env = dict(os.environ, KIBO_TOKEN=token)
    env.pop('SKIBO_OCR_MODEL_DIR', None)
    checks, checkpoints = [], []
    def request(path, body=None, authorized=True):
        raw = json.dumps(body).encode('utf-8') if body is not None else None
        headers = {'X-Kibo-Token': token} if authorized else {}
        if raw is not None:
            headers['Content-Type'] = 'application/json'
        try:
            with opener.open(Request(f'http://127.0.0.1:{port}'+path, data=raw, headers=headers), timeout=15) as response:
                return response.status, json.load(response)
        except HTTPError as exc:
            return exc.code, {'error': exc.read().decode('utf-8', errors='replace')}
    exe = bundle / 'AzurPromilia-AutoPilot.exe'
    with (output/'server.log').open('wb') as log:
        process = subprocess.Popen([str(exe), '--serve-only', '--port', str(port), '--data-root', str(data)],
                                   cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic()+45
            while True:
                if process.poll() is not None:
                    raise RuntimeError('冻结服务提前退出')
                try:
                    code, health = request('/api/health')
                    if code == 200:
                        break
                except (OSError, URLError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError('冻结服务启动超时')
                time.sleep(.2)
            checks.append({'name':'frozen_mock_only','passed':health.get('simulate') is True})
            code, before = request('/api/setup/resources')
            ids = [row['id'] for row in before['packages']]
            checks.append({'name':'only_two_map_downloads','passed':code==200 and set(ids)=={'map-felis','map-sprout-valley'}})
            checks.append({'name':'no_local_base_images','passed':not any((data/'assets/map'/f'{mid}.png').exists() for mid in ('felis','sprout_valley'))})
            checks.append({'name':'builtin_resources_present','passed':all((data/p).is_file() for p in (
                'local-ocr/det/det.onnx','local-ocr/rec/rec.onnx','local-ocr/ppocrv5_dict.txt',
                'assets/coco_annotations.json','assets/map/special_kibo_core8_source.png'))})
            code, _ = request('/api/setup/resources/start', {'package_ids': ids}, authorized=False)
            checks.append({'name':'token_guard','passed':code==401})
            if not all(row['passed'] for row in checks):
                raise RuntimeError('开始下载前的用户端检查未通过')
            code, state = request('/api/setup/resources/start', {'package_ids': ids})
            if code != 200:
                raise RuntimeError('用户端开始下载失败：'+str(state))
            deadline = time.monotonic()+timeout
            previous = None
            while True:
                code, state = request('/api/setup/resources')
                if code != 200:
                    raise RuntimeError('进度查询失败')
                marker = (state['status'],state.get('progress',{}).get('package_id'),state.get('progress',{}).get('phase'),state.get('progress',{}).get('file'), state.get('progress',{}).get('bytes',0)//262144)
                if marker != previous:
                    checkpoints.append({'status':state['status'],'progress':state.get('progress',{})})
                    (output/'download-progress.json').write_text(json.dumps(checkpoints,ensure_ascii=False,indent=2),encoding='utf-8')
                    print(json.dumps({'status':state['status'],'progress':state.get('progress',{})},ensure_ascii=False),flush=True)
                    previous = marker
                if state['status'] not in ('running','cancelling'):
                    break
                if time.monotonic() >= deadline:
                    request('/api/setup/resources/cancel', {})
                    raise TimeoutError('两图用户端下载超时')
                time.sleep(1)
            checks.append({'name':'actual_network_install_completed','passed':state['status']=='completed' and all(row['installed'] for row in state['packages'])})
            if state['status'] != 'completed':
                raise RuntimeError('实际网络下载失败：'+state.get('error',''))
            routes = {}
            for mid in ('felis','sprout_valley'):
                code, listing = request('/api/maps/'+mid+'/routes')
                routes[mid] = len(listing.get('route_store',{}).get('routes',[]))
            checks.append({'name':'factory_routes_12_each','passed':sorted(routes.values())==[12,12]})
            files = []
            for mid in ('felis','sprout_valley'):
                path=data/'assets/map'/f'{mid}.png'
                files.append({'map':mid,'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            result={'ok':all(row['passed'] for row in checks),'checks':checks,'maps':files,'routes':routes,'data_root':str(data),'actual_network':True,'real_game_io':False}
        finally:
            process.terminate()
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill();process.wait(5)
    preflight = data/'downloaded-maps-preflight.json'
    completed=subprocess.run([str(exe),'--preflight','--probe-ocr','--probe-task','--data-root',str(data),
                              '--preflight-output',str(preflight)],cwd=output,env=env,capture_output=True,timeout=120)
    (output/'preflight-console.log').write_bytes(completed.stdout+completed.stderr)
    report=json.loads(preflight.read_text(encoding='utf-8'))
    result['navigation_decode']=report.get('task_smoke',{}).get('navigation_maps',[])
    result['preflight_ok']=completed.returncode==0 and report['ok']
    result['ok']=bool(result['ok'] and result['preflight_ok'])
    (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--timeout',type=int,default=1800)
    args=parser.parse_args()
    result=verify(args.bundle,args.output,args.timeout)
    print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(0 if result['ok'] else 1)


if __name__=='__main__':
    main()
