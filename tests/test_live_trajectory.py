"""v24 内存增量专项：真实双run只读回放、运行中两帧与生产API，不连接游戏。"""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from skibo.engine import EngineRuntime
from skibo.live_trajectory import PAGE_POINTS, PatrolObservationStream, runner_metadata
from skibo.server.app import create_app
from src.map.geometry import Point
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
from viewer.data import ViewerData, display_trajectory

MID = 'sprout_valley'
INPUT_RUN = 'f5e3699c23624d4cb48c62b3f5fb89df'
NORMAL_RUN = 'd821eec293d2439d899383939a807508'


def fixture(root, *, native=True):
    runtime = EngineRuntime(root)  # 不boot/start；无截图/输入实例。
    route = 'input-route' if native else '104'
    task = NS(enabled=True, paused=False, _paused_total=0., exit_event=threading.Event(),
        _patrol_map_id=MID, _patrol_active_route_id=route, _patrol_segment_id=1,
        _first_out=root/'checkpoints'/'short_full_patrol'/'synthetic-live',
        _first_report=dict(map_id=MID, finalized=False, trajectory=[], units_per_meter=3.2768,
            current_route=dict(route_id=route), route_source=dict(route_ids=[route]),
            daily_progress=dict(radius_units=147.456)), config={}, info={'当前航线':route})
    task._patrol_trace = SpecialKiboScanTask._patrol_trace.__get__(task)
    runtime.task, runtime.runner = task, NS(current_task=task)
    return runtime, task


def publish(task, index, *, native=True, x=None, y=None, stamp=None):
    x = float(index * 30) if x is None else x
    y = float(index * 20) if y is None else y
    stamp = time.perf_counter() if stamp is None else stamp
    task._patrol_trace(Point(x,y), 2., 'input_track_fix' if native else 'estimated',
        captured_at=stamp, label='手飞输入轨实测' if native else 'autopilot:1', checkpoint=False,
        input_frame=dict(source='input_track_sift' if native else 'fused_estimate', frame_seq=index,
                         phase='air' if native else 'cruise', frame_timestamp=stamp, frame_clock='perf_counter'))


def retained_reports(root, source):
    """只读指定两run，副本落在临时根；固定hash证明原证据未改。"""
    records = {}
    folder = root/'assets'/'map'; folder.mkdir(parents=True)
    for mid,name in [(MID,'新芽山谷'),('felis','弗利斯城邦')]:
        (folder/(mid+'.json')).write_text(json.dumps(dict(name=name,world_size=[4096,4096],
            boundary=[[-2048,-2048],[2048,-2048],[2048,2048],[-2048,2048]])),encoding='utf-8')
    for rid,count in [(INPUT_RUN,1322),(NORMAL_RUN,88)]:
        path=Path(source)/rid/'summary.json'; raw=path.read_bytes(); report=json.loads(raw)
        assert report['map_id']==MID and len(report['trajectory'])==count
        dest=root/'checkpoints'/'short_full_patrol'/rid/'summary.json'; dest.parent.mkdir(parents=True)
        dest.write_bytes(raw)
        records[rid]=(report,hashlib.sha256(raw).hexdigest())
    return records


class LiveTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runtime,self.task=fixture(self.root)

    def client(self):
        app=create_app(self.runtime,self.root,token='trajectory-test',readonly=True)
        self.enterContext(patch.object(app.state.api,'warmup_async'))
        # 内存增量接口连Viewer都不能初始化，读取报告不依赖任何磁盘。
        self.enterContext(patch.object(app.state.api,'_vd',side_effect=AssertionError('禁止读文件')))
        return self.enterContext(TestClient(app,base_url='http://127.0.0.1')),app

    def read(self,client,after=0,stream=None,mid=MID,limit=512):
        query=f'?after={after}&limit={limit}'+(f'&stream={stream}' if stream else '')
        response=client.get(f'/api/maps/{mid}/observations'+query,headers={'X-Kibo-Token':'trajectory-test'})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.headers['cache-control'],'no-store')
        return response.json()['delta']

    def test_running_two_frames_real_api_pause_stop_expiry_switch_and_reconnect(self):
        for native in (True,False):
            with self.subTest(native=native):
                self.runtime,self.task=fixture(self.root,native=native)
                client,_=self.client();t=self.task
                publish(t,1,native=native);a=self.read(client)
                self.assertEqual(a['state'],'running');self.assertEqual(len(a['points']),1)
                publish(t,2,native=native);b=self.read(client,a['next_seq'],a['stream_id'])
                self.assertEqual(b['stream_id'],a['stream_id']);self.assertFalse(b['reset'])
                self.assertEqual([(p['seq'],p['x'],p['y']) for p in b['points']],[(2,60.,40.)])
                self.assertEqual(b['points'][0]['source'],'input_track_sift' if native else 'fused_estimate')
                self.assertEqual(b['sweep']['mode'],'observation' if native else 'estimated')
                self.assertFalse(b['sweep']['actual_coverage_eligible']);self.assertFalse(b['sweep']['daily_visits_eligible'])
                # latest pose不给轨迹补点；没有新source时增量为空。
                self.assertNotIn('trajectory',self.runtime.snapshot())
                self.assertEqual(self.read(client,2,a['stream_id'])['points'],[])
                t._first_report['trajectory'][-1]['timestamp']=time.time()-3
                self.assertEqual(self.read(client,2,a['stream_id'])['state'],'stale')
                t.paused=True
                self.assertEqual(self.read(client,2,a['stream_id'])['state'],'paused')
                t.paused=False;t._paused_total=1.
                publish(t,3,native=native)
                c=self.read(client,2,a['stream_id']);self.assertTrue(c['points'][0]['break_before'])
                self.assertIn('pause',c['points'][0]['break_reasons'])
                other=self.read(client,mid='felis');self.assertIsNone(other['stream_id']);self.assertEqual(other['points'],[])
                reconnect=self.read(client,mid=MID);self.assertEqual(len(reconnect['points']),3)
                self.runtime.runner.current_task=None;t.enabled=False
                self.assertEqual(self.read(client,3,a['stream_id'])['state'],'stopped')
                t._first_report['finalized']=True
                self.assertEqual(self.read(client,3,a['stream_id'])['state'],'finalized')
                self.assertFalse(t._first_out.exists())

    def test_snapshot_only_projects_frozen_current_plan(self):
        t = self.task
        t._patrol_live_plan = dict(run_id=t._first_out.name, map_id=MID, route_id=t._patrol_active_route_id,
            name='冻结路线', waypoints=({'x': 1, 'y': 2}, {'x': 3, 'y': 4, 'ground_arrival': True}),
            coverage_radius_units=147.456)
        t._first_report.update(current_target={'x': 3, 'y': 4}, planned_routes=[{'x': 999, 'y': 999}])
        publish(t, 1)
        state = self.runtime.snapshot()
        self.assertEqual(state['patrol']['active_plan']['waypoints'], list(t._patrol_live_plan['waypoints']))
        self.assertEqual(state['patrol']['active_plan']['coverage_radius_units'], 147.456)
        self.assertEqual(state['patrol']['current_target'], {'x': 3, 'y': 4})
        self.assertNotIn('trajectory', state)
        state['patrol']['active_plan']['waypoints'][0]['x'] = 99
        self.assertEqual(t._patrol_live_plan['waypoints'][0]['x'], 1)
        t.paused = True
        self.assertIsNotNone(self.runtime.snapshot()['patrol'])
        t._first_report['current_route']['route_id'] = 'previous'
        self.assertIsNone(self.runtime.snapshot()['patrol']['current_target'])
        t.info['当前航线'] = 'next'
        self.assertIsNone(self.runtime.snapshot()['patrol'])
        t.info['当前航线'] = t._patrol_active_route_id
        for key, value in [('map_id', 'felis'), ('run_id', 'old-run'), ('waypoints', [{'x': 1, 'y': float('nan')}])]:
            with self.subTest(key=key):
                original = t._patrol_live_plan
                t._patrol_live_plan = dict(original, **{key: value})
                self.assertIsNone(self.runtime.snapshot()['patrol'])
                t._patrol_live_plan = original
        t._first_report['finalized'] = True
        self.assertIsNone(self.runtime.snapshot()['patrol'])
        t._first_report['finalized'] = False
        t.exit_event.set()
        self.assertIsNone(self.runtime.snapshot()['patrol'])

    def test_bounded_auto_plan_has_explicit_empty_route_identity(self):
        t = self.task
        t._patrol_active_route_id = t.info['当前航线'] = ''
        t._first_report['current_route']['route_id'] = ''
        t._patrol_live_plan = dict(run_id=t._first_out.name, map_id=MID,
            waypoints=({'x': 1, 'y': 2}, {'x': 3, 'y': 4}), coverage_radius_units=147.456)
        self.assertIsNone(self.runtime.snapshot()['patrol'])
        t._patrol_live_plan = dict(t._patrol_live_plan, route_id='')
        self.assertIsNone(self.runtime.snapshot()['patrol'])
        t._first_report['route_source'] = {'kind': 'bounded_daily'}
        self.assertEqual(self.runtime.snapshot()['patrol']['active_plan']['route_id'], '')
        publish(t, 1, native=False)
        self.assertEqual(self.runtime.observation_delta(MID)['points'][0]['route_id'], '')

    def test_bounded_window_pagination_truncation_and_report_identity(self):
        self.runtime._observations=PatrolObservationStream(capacity=3)
        t=self.task;stamp=time.perf_counter()
        for i in range(1,7): publish(t,i,stamp=stamp+i*.01)
        client,_=self.client();a=self.read(client,limit=2)
        self.assertEqual([p['seq'] for p in a['points']],[4,5]);self.assertTrue(a['more'])
        self.assertEqual(a['truncated_before_seq'],3);self.assertTrue(a['truncated'])
        self.assertIn('retention',a['points'][0]['break_reasons'])
        b=self.read(client,5,a['stream_id']);self.assertEqual([p['seq'] for p in b['points']],[6])
        self.assertFalse(b['more']);self.assertFalse(b['points'][0].get('break_before',False))
        t._first_report=dict(t._first_report,trajectory=list(t._first_report['trajectory']))
        c=self.read(client,6,a['stream_id']);self.assertNotEqual(c['stream_id'],a['stream_id']);self.assertTrue(c['reset'])
        self.assertEqual(len(t._first_report['trajectory']),6)

    def test_no_producer_lock_or_control_mutation_and_api_validation(self):
        class DenyLock:
            def acquire(self,*a,**kw): raise AssertionError('不可争抢控制锁')
        self.task._aa_report_runner=NS(writer=NS(gate=DenyLock()),pipeline=NS(report_lock=DenyLock()))
        publish(self.task,1);before=deepcopy(self.task._first_report)
        client,_=self.client();self.read(client)
        self.assertEqual(self.task._first_report,before)
        path=f'/api/maps/{MID}/observations'
        self.assertEqual(client.get(path).status_code,401)
        for query in ('?after=-1','?limit=513','?limit=0'):
            self.assertEqual(client.get(path+query,headers={'X-Kibo-Token':'trajectory-test'}).status_code,422)

    def test_mixed_routes_both_orders_stop_archive_projection_and_empty_page_source(self):
        for first_native in (True,False):
            with self.subTest(first_native=first_native):
                runtime,task=fixture(self.root,native=first_native)
                task._first_report['input_track_runs']=[{'route_id':'input-route'}]
                task._first_report['route_source']['route_ids']=['input-route','104']
                stamp=time.perf_counter()
                publish(task,1,native=first_native,stamp=stamp)
                first=runtime.observation_delta(MID)
                task._patrol_active_route_id='104' if first_native else 'input-route'
                task._first_report['current_route']['route_id']=task._patrol_active_route_id
                publish(task,2,native=not first_native,stamp=stamp+.1)
                delta=runtime.observation_delta(MID,stream_id=first['stream_id'],after=1)
                self.assertEqual(delta['sweep']['mode'],'estimated' if first_native else 'observation')
                self.assertEqual(delta['points'][0]['source'],'fused_estimate' if first_native else 'input_track_sift')
                self.assertIn('route',delta['points'][0]['break_reasons'])
                empty=runtime.observation_delta(MID,stream_id=first['stream_id'],after=2)
                self.assertEqual(empty['sweep']['mode'],delta['sweep']['mode'])
                entire=runtime.observation_delta(MID)
                self.assertEqual(entire['sweep']['mode'],'mixed')
                task.enabled=False;runtime.runner.current_task=None;task._first_report['finalized']=True
                # 收尾替换源列表产生新版本，返回完整可见窗口，客户端reset替换而非重复追加。
                task._first_report['trajectory']=deepcopy(task._first_report['trajectory'])
                final=runtime.observation_delta(MID,stream_id=first['stream_id'],after=2)
                self.assertTrue(final['reset']);self.assertNotEqual(final['stream_id'],first['stream_id'])
                archived=display_trajectory(task._first_report['trajectory'],MID,run_id='synthetic-live')
                self.assertEqual([(p['x'],p['y'],p['kind'],p.get('break_before')) for p in final['points']],
                    [(p['x'],p['y'],p['kind'],p.get('break_before')) for p in archived])

    def test_metadata_keeps_estimate_and_source_frame_clocks_separate(self):
        st=NS(holding=False,speed=0.)
        runner=NS(task=self.task,brain=NS(phase='pivot'),_reanchors=2,_resumed_at=5.,
            _display_source_frame=dict(frame_seq=90,frame_timestamp=7.,frame_clock='perf_counter'))
        meta=runner_metadata(runner,8.,st)
        self.assertEqual(meta['source'],'fused_estimate');self.assertEqual(meta['estimate_timestamp'],8.)
        self.assertEqual(meta['frame_timestamp'],7.);self.assertEqual(meta['phase'],'pivot')
        self.assertEqual(meta['anchor_epoch'],2)

    def test_frame_metadata_missing_or_failure_cannot_change_capture_or_forge_clock(self):
        from src.autopilot.runner import AutopilotPatrolRunner
        for kind in ('missing','error','mismatch','real'):
            with self.subTest(kind=kind):
                frame=object();task=NS(next_frame=lambda:frame,_first_capture=lambda f,old:7.)
                if kind=='error':
                    def broken(frame): raise RuntimeError('source metadata unavailable')
                    task.metadata_for_frame=broken
                elif kind in ('mismatch','real'):
                    task.metadata_for_frame=lambda f:NS(timestamp=7. if kind=='real' else 6.,sequence=91)
                runner=NS(task=task,_frame_stamp=0.,clock=NS(perf_counter=lambda:8.),auto_report={'stats':{'frames':0}})
                self.assertEqual(AutopilotPatrolRunner._capture(runner,8.),(frame,7.))
                self.assertEqual(runner.auto_report['stats']['frames'],1)
                if kind=='real': self.assertEqual(runner._display_source_frame,dict(frame_timestamp=7.,frame_seq=91,frame_clock='perf_counter'))
                else: self.assertEqual(runner._display_source_frame,dict(frame_clock='unknown'))

    def test_incremental_scan_is_bounded_and_preserves_invalid_gap(self):
        t=self.task;stamp=time.perf_counter()
        for i in range(1,10): publish(t,i,stamp=stamp+i*.01)
        t._first_report['trajectory'][4]['x']=float('nan')
        client,_=self.client();a=self.read(client,limit=4);b=self.read(client,4,a['stream_id'])
        self.assertEqual([p['seq'] for p in b['points']],[6,7,8,9]);self.assertTrue(b['points'][0]['break_before'])
        self.assertIn('start_or_invalid',b['points'][0]['break_reasons'])

    @unittest.skipUnless(os.getenv('KIBO_V23_REPORTS'), '需要明确指定v23双run目录')
    def test_two_actual_runs_match_archive_and_incremental_raw_projection(self):
        records=retained_reports(self.root,os.environ['KIBO_V23_REPORTS'])
        view=ViewerData(self.root,create_baseline=False)
        client,_=self.client()
        for rid,(report,digest) in records.items():
            with self.subTest(run=rid):
                t=self.task;t._first_out=self.root/'checkpoints'/'short_full_patrol'/rid
                t._first_report=deepcopy(report);t._first_report['trajectory']=[];t._first_report['finalized']=False
                stream=None;after=0;received=[]
                # 按提交顺序分成运行中的多次API分页，包含中途两帧以上的更新。
                for low in range(0,len(report['trajectory']),137):
                    t._first_report['trajectory'].extend(deepcopy(report['trajectory'][low:low+137]))
                    page=self.read(client,after,stream);stream=page['stream_id'];after=page['next_seq'];received.extend(page['points'])
                    self.assertLessEqual(len(page['points']),PAGE_POINTS)
                archive=view.state(MID,rid)
                self.assertEqual(len(received),1322 if rid==INPUT_RUN else 88)
                original=report['trajectory']
                self.assertEqual([{k:p[k] for k in row} for p,row in zip(received,original)],original)
                # 第一页独有start标记不影响形状；其余分段必须与归档完全相同。
                self.assertEqual([(p['x'],p['y'],p['kind'],p.get('break_before',False)) for p in received],
                    [(p['x'],p['y'],p['kind'],p.get('break_before',False)) for p in archive['trajectory']])
                self.assertEqual(archive['trajectory_sweep']['mode'],'observation' if rid==INPUT_RUN else 'estimated')
                self.assertEqual(hashlib.sha256((Path(os.environ['KIBO_V23_REPORTS'])/rid/'summary.json').read_bytes()).hexdigest(),digest)


if __name__ == '__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='--serve':
        # GUI夹具走生产只读API；控制只替换成明确的内存发布步骤，绝不启动引擎。
        import uvicorn
        from fastapi import HTTPException
        from fastapi.responses import JSONResponse
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);records=retained_reports(root,sys.argv[2]);runtime,task=fixture(root)
            production=create_app(runtime,root,token='trajectory-test',readonly=True)
            production.state.api.warmup_async=lambda:None
            production.router.routes[:]=[r for r in production.routes if r.path=='/api/ws' or 'GET' in (getattr(r,'methods',None) or set())]
            mode={'native':True,'counter':0}

            def pin_fixture_plan(task, route_id):
                task._patrol_active_route_id = route_id
                task.info['当前航线'] = route_id
                task._patrol_live_plan = dict(run_id=task._first_out.name, map_id=MID, route_id=route_id,
                    name='夹具路线', waypoints=[{'x': 0, 'y': 0}, {'x': 90, 'y': 60}], coverage_radius_units=147.456)

            pin_fixture_plan(task, task._patrol_active_route_id)
            @production.post('/fixture/{action}')
            def step(action:str):
                if action in ('input','normal'):
                    native=action=='input';fresh,other=fixture(root,native=native)
                    pin_fixture_plan(other, other._patrol_active_route_id)
                    runtime.task,runtime.runner=other,fresh.runner
                    mode.update(native=native,counter=0)
                elif action in ('one','two'):
                    mode['counter']+=1
                    publish(runtime.task,mode['counter'],native=mode['native'])
                elif action=='pause': runtime.task.paused=True
                elif action=='resume': runtime.task.paused=False;runtime.task._paused_total+=1
                elif action=='expire':
                    runtime.task._first_report['trajectory'][-1]['timestamp']=time.time()-3.
                elif action=='stop':
                    runtime.task.enabled=False;runtime.runner.current_task=None
                elif action=='finalize': runtime.task._first_report['finalized']=True
                elif action in ('actual-input','actual-normal'):
                    rid=INPUT_RUN if action=='actual-input' else NORMAL_RUN
                    runtime.task._first_out=root/'checkpoints'/'short_full_patrol'/rid
                    runtime.task._first_report=deepcopy(records[rid][0])
                    runtime.task._first_report['finalized']=False
                    from skibo.live_trajectory import single_route
                    route_id = single_route(runtime.task._first_report) or next(
                        row['route_id'] for row in runtime.task._first_report['trajectory'] if row.get('route_id'))
                    pin_fixture_plan(runtime.task, route_id)
                    runtime.task.enabled=True;runtime.runner.current_task=runtime.task
                else: raise HTTPException(400,'未知夹具步骤')
                return JSONResponse({'ok':True})
            uvicorn.run(production,host='127.0.0.1',port=int(sys.argv[3]),log_level='warning')
    else:
        unittest.main()
