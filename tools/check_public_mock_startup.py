"""在纯源码候选中有界启动本机Mock服务，核验空资源状态与鉴权，不发游戏输入。"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener,ProxyHandler,Request


def check(root,output):
    root,output=Path(root).resolve(),Path(output).resolve()
    if output.exists():raise ValueError('拒绝覆盖检查结果')
    output.mkdir(parents=True)
    opener=build_opener(ProxyHandler({}))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    token=secrets.token_urlsafe(24)
    checks=[]
    with nullcontext(output/'empty-data-root') as directory:
        data=Path(directory)
        data.mkdir()
        log=(output/'server.log').open('wb')
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENCV_FOR_THREADS_NUM='1',KIBO_TOKEN=token)
        # 只允许默认Mock参数，绝不使用真实引擎或外部服务。
        process=subprocess.Popen([sys.executable,'-B','-X','utf8',str(root/'app_desktop.py'),
            '--serve-only','--port',str(port),'--data-root',str(data)],cwd=root,env=env,
            stdout=subprocess.PIPE,stderr=log)
        def request(path,headers=None):
            try:
                with opener.open(Request(f'http://127.0.0.1:{port}'+path,headers=headers or {}),timeout=3) as response:
                    return response.status,response.read(2_000_000)
            except HTTPError as exc:return exc.code,exc.read(10000)
        try:
            deadline=time.monotonic()+25
            while time.monotonic()<deadline:
                if process.poll() is not None:raise RuntimeError('Mock服务提前退出')
                try:
                    status,raw=request('/api/health')
                    if status==200:break
                except (OSError,URLError):pass
                time.sleep(.1)
            else:raise RuntimeError('Mock启动超时')
            health=json.loads(raw)
            checks.append(dict(name='mock_mode',passed=health.get('simulate') is True))
            status,raw=request('/')
            checks.append(dict(name='frontend_served',passed=status==200 and b'<html' in raw.lower()))
            status,_=request('/api/environment')
            checks.append(dict(name='private_read_requires_token',passed=status==401))
            status,raw=request('/api/environment',{'X-Kibo-Token':token})
            environment=json.loads(raw)
            checks.append(dict(name='environment_read',passed=status==200 and environment.get('runtime',{}).get('mode')=='demo'))
            status,_=request('/api/health',{'Host':'evil.example'})
            checks.append(dict(name='host_guard',passed=status==403))
            status,raw=request('/api/maps')
            maps=json.loads(raw)
            entries=maps if isinstance(maps,list) else maps.get('maps',[])
            checks.append(dict(name='empty_resource_catalog',passed=status==200 and entries==[]))
        finally:
            process.terminate()
            try:process.wait(5)
            except subprocess.TimeoutExpired:
                process.kill();process.wait(3)
            if process.stdout:process.stdout.close()
            log.close()
            log_path=output/'server.log'
            log_path.write_bytes(log_path.read_bytes().replace(token.encode(),b'<redacted-session-token>'))
    result=dict(ok=all(row['passed'] for row in checks),checks=checks,no_game_io=True,
        scope='隔离空data-root与纯源码构建的本机Mock启动；非原生窗口或真实游戏通过')
    (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=check(args.root,args.output)
    print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(0 if result['ok'] else 1)


if __name__=='__main__':main()
