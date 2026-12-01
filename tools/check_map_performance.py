"""G14离线缓存CLI/Edge高密度验收；--probe仅诊断，不当作持续通过。"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import secrets
import socket
import sys
import tempfile
import threading
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.check_frontend_ui import cli_command,cli_run,parse_result
from tools.desktop_fixture import snapshot_tree
from tools.map_performance_metrics import trace_summary,resource_summary,validate_measurement
from tools.map_performance_fixture import seed_performance_fixture,create_performance_app


def run_case(command,output,media,ratio,seconds,probe):
    import uvicorn
    from skibo.server.event_loop import LOOP_FACTORY
    label=f'dpr{ratio}';case=output/label;case.mkdir()
    print(f'开始{label}，{seconds}秒，probe={probe}',flush=True)
    session='kibo-g14-'+uuid.uuid4().hex[:8]
    report={'ok':False,'ratio':ratio}
    with tempfile.TemporaryDirectory(prefix='kibo-g14-') as directory:
        root=Path(directory)
        workload=seed_performance_fixture(root)
        before=snapshot_tree(root)
        token=secrets.token_urlsafe(24)
        app,runtime,calls=create_performance_app(root,token=token,static_dir=ROOT/'frontend/dist')
        with socket.socket() as listener:
            listener.bind(('127.0.0.1',0));port=listener.getsockname()[1]
        backend_log=case/'backend.log'
        log_config={'version':1,'disable_existing_loggers':False,
            'handlers':{'case':{'class':'logging.FileHandler','filename':str(backend_log),'encoding':'utf-8'}},
            'loggers':{name:{'handlers':['case'],'level':'ERROR','propagate':False} for name in ('uvicorn','uvicorn.error','asyncio')}}
        server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=port,log_level='error',
            access_log=False,timeout_graceful_shutdown=12,log_config=log_config,loop=LOOP_FACTORY))
        thread=threading.Thread(target=server.run,daemon=True);thread.start()
        try:
            deadline=time.monotonic()+20
            while not server.started and time.monotonic()<deadline:time.sleep(.05)
            if not server.started:raise RuntimeError('隔离服务未启动')
            config=case/'browser.json'
            config.write_text(json.dumps({'browser':{'isolated':True,'launchOptions':{'args':['--window-size=1600,1100']},'contextOptions':{'deviceScaleFactor':ratio,'viewport':{'width':1440,'height':900}}}}),encoding='utf-8')
            url=f'http://127.0.0.1:{port}/?t={token}'
            cli_run(command,['-s='+session,'open',url,'--browser','msedge','--headed','--config='+str(config)],case/'open.log')
            cli_run(command,['-s='+session,'snapshot','--filename='+str(case/'initial.md')],case/'snapshot.log')
            options={'base':f'http://127.0.0.1:{port}','seconds':seconds,'ratio':ratio,'probe':probe,
                     'media':str(media/label).replace('\\','/')}
            shared=(ROOT/'frontend/scripts/map-display-helpers.mjs').read_text(encoding='utf-8').replace('export ', '')
            flow=(ROOT/'frontend/scripts/map-performance-flows.mjs').read_text(encoding='utf-8').replace('export default ','',1)
            source=shared+'\n'+'\n'.join(line for line in flow.splitlines() if not line.startswith('import '))
            script=case/'flow.js';script.write_text('async(page)=>{'+source+'\nreturn await mapPerformance(page,'+json.dumps(options)+');}',encoding='utf-8')
            raw=cli_run(command,['-s='+session,'run-code','--filename='+str(script)],case/'browser.log',timeout=max(180,seconds+150))
            report.update(parse_result(raw))
            for trace in report.get('traces',[]):
                trace['summary']=trace_summary(trace['events'],trace['begin'],trace['end'])
                path=case/(trace['label']+'-trace.json.gz')
                with gzip.open(path,'wt',encoding='utf-8') as stream:json.dump({'traceEvents':trace.pop('events')},stream)
                trace['file']=str(path)
            report['workload']=workload
            report['viewer_calls']=calls['viewer']
            report['resources']=resource_summary(report.get('memory',[]))
            report['validation']=validate_measurement(report,probe=probe)
            report['smooth_target_met']=report['validation']['smooth_target_met']
            if not probe and not report['validation']['acceptance_ok']:
                raise RuntimeError('持续性能/资源验收未通过，保留原指标和跟踪，不放宽目标')
            if not report.get('ok'):raise RuntimeError(report.get('reason','浏览器负载失败'))
        except Exception as exc:
            report.update(ok=False,reason=str(exc))
            try:
                cli_run(command,['-s='+session,'snapshot','--filename='+str(case/'failure.md')],case/'failure.log',timeout=30)
                cli_run(command,['-s='+session,'screenshot','--filename='+str(media/(label+'-failure.png'))],case/'failure-image.log',timeout=30)
            except Exception:pass
        finally:
            try:
                cli_run(command,['-s='+session,'close'],case/'close.log',timeout=30)
                report['browser_closed']=True
            except Exception:
                report['browser_closed']=False
            runtime.shutdown();app.state.hub.publish({'type':'ping'});server.should_exit=True;thread.join(20)
            report['disk_unchanged']=snapshot_tree(root)==before
            report['server_stopped']=not thread.is_alive()
            text=backend_log.read_text(encoding='utf-8') if backend_log.exists() else ''
            report['graceful_shutdown_ok']='timeout graceful shutdown exceeded' not in text
            report['ok']=bool(report.get('ok') and report['disk_unchanged'] and report['server_stopped']
                              and report['browser_closed'] and report['graceful_shutdown_ok'])
        (case/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def frontend_fingerprint():
    return [{'path':path.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in sorted((ROOT/'frontend/dist').rglob('*')) if path.is_file()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=int,default=300)
    parser.add_argument('--ratios',type=int,nargs='+',choices=(1,2),default=[1,2])
    parser.add_argument('--probe',action='store_true')
    args=parser.parse_args()
    if not 5<=args.seconds<=1800 or (not args.probe and (args.seconds<300 or set(args.ratios)!={1,2})):
        parser.error('持续验收须DPR1/2且每套至少300秒；短测必须显式--probe')
    name='g14-performance-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:5]
    output=ROOT/'out'/name;output.mkdir()
    media=ROOT/'output/playwright'/name;media.mkdir(parents=True)
    command=cli_command();cli_run(command,['--version'],output/'cli-version.log',timeout=30)
    build=frontend_fingerprint()
    results=[run_case(command,output,media,ratio,args.seconds,args.probe) for ratio in args.ratios]
    report={'ok':all(row['ok'] for row in results) and bool(build) and frontend_fingerprint()==build,
            'probe_only':args.probe,'cases':results,'screenshots':str(media),
            'frontend_build':build,'build_unchanged':frontend_fingerprint()==build}
    (output/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'ok':report['ok'],'probe_only':args.probe,'report':str(output/'result.json'),
        'cases':[{key:row.get(key) for key in ('ratio','ok','reason','actualSeconds','viewer_calls','operations','smooth_target_met','resources','disk_unchanged','server_stopped')} for row in results]},ensure_ascii=False,indent=2))
    return 0 if report['ok'] else 1


if __name__=='__main__':raise SystemExit(main())
