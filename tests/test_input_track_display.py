"""v23 只读显示链。真实观察发布/引擎快照/HUD/WS，只替换截图、定位和输入所有者。"""
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient
from skibo.engine import EngineRuntime
from skibo.hud_host import patrol_snapshot
from skibo.hud_model import project_snapshot, project_minimap, heading_chevron
from skibo.server.app import create_app
from src.autopilot.localizer import Fix
from src.map.tracker import project_minimap_icon
from src.tasks.input_track_display import InputTrackDisplay
from src.tasks.input_track_replay import TaskObserver, ReplayDenied
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
from viewer.data import ViewerData, display_trajectory

MID, RID = 'sprout_valley', 'rec-05843aad51af-all'
RUN = '585deb03ff6a4790a56619c7172b8b0b'


class DisplayFixture:
    def __init__(self, root, stack):
        self.runtime = EngineRuntime(root)  # 只调 snapshot；绝不 boot/start。
        self.task = t = NS(enabled=True, paused=False, exit_event=threading.Event(), _paused_total=0.,
            _patrol_active_route_id=RID, _patrol_map_id=MID, _special_pose=(999.,999.), config={},
            _first_out=root/'checkpoints'/'short_full_patrol'/RUN,
            info={'当前航线':RID, '当前坐标':'999, 999', '当前朝向':'99°', '镜头先验':'99°'},
            _first_report={'map_id':MID, 'current_route':{'route_id':RID}, 'trajectory':[]},
            _patrol_live_plan=dict(run_id=RUN, map_id=MID, route_id=RID, name='夹具路线',
                                   waypoints=[{'x': 0, 'y': 0}, {'x': 40, 'y': 50}], coverage_radius_units=45))
        t._patrol_trace = SpecialKiboScanTask._patrol_trace.__get__(t)
        t._special_capture = Mock()
        self.runtime.task, self.runtime.runner = t, NS(current_task=t)
        t._input_track_display = self.display = InputTrackDisplay(t, {'status':'running'})
        self.focus = True
        self.display.owner = NS(allowed=lambda:self.focus, error=None, valid_until=float('inf'), deadline=float('inf'))
        self.ob = ob = TaskObserver.__new__(TaskObserver)
        ob.task, ob.display, ob.display_fix = t, self.display, None
        ob._token = ob._context()
        ob.frame_seq, ob.stamp, ob.world_stamp, ob.prior = 0, 0., -float('inf'), (0.,0.)
        ob.hud = ob.bbox = None
        ob.matcher, ob.arrow = Mock(), Mock()
        ob.diagnostics = {'max_ms':{}, 'samples':0}
        t._classify_screen = lambda *a,**kw: NS(kind='world',source='ocr')
        t._patrol_budget = lambda:None
        t.ocr_engine = NS(status={'last_call':'ok'})
        hud = NS(accepted=True,reason='',to_dict=lambda:{})
        stack.enter_context(patch('src.image.world_frame_guard.check_world_hud',return_value=hud))
        stack.enter_context(patch('src.map.patrol_motion.fast_bigmap',return_value=False))
        stack.enter_context(patch('src.image.flight_pixel_detector.detect_flight_pixels',return_value=NS(status='ground')))

    def frame(self, x, y, heading=None, *, accepted=True, backend='sift', skew=0):
        frame = np.zeros((1080,1920,3), np.uint8)
        stamp = time.perf_counter()
        self.task._first_fresh_frames = lambda **_: iter([(frame,stamp)])
        self.ob.matcher.locate.return_value = Fix((x,y), 1.25, stamp+skew, accepted=accepted, backend=backend)
        self.ob.arrow.read_frame.return_value = NS(accepted=heading is not None,heading=heading,raw_heading=heading,reason='')
        fix = self.ob.observe(heading=True)
        assert self.ob.matcher.locate.call_args.args[0] is frame
        if fix:
            assert self.ob.arrow.read_frame.call_args.args[0] is frame
            self.ob.publish(fix,0)
        return fix


def retained_history(root, source):
    path = Path(source)
    if path.parent.name != RUN:
        raise ValueError('不是指定实录')
    dst = root/'checkpoints'/'short_full_patrol'/RUN/'summary.json'
    dst.parent.mkdir(parents=True)
    shutil.copyfile(path,dst)
    report = json.loads(dst.read_bytes())
    assert report['map_id'] == MID and report['current_route']['name'] == 'test104'
    folder = root/'assets'/'map'; folder.mkdir(parents=True)
    (folder/(MID+'.json')).write_text(json.dumps({'name':'新芽山谷','world_size':[4096,4096],
        'boundary':[[-2048,-2048],[2048,-2048],[2048,2048],[-2048,2048]]}),encoding='utf-8')
    view = ViewerData(root, create_baseline=False).state(MID,RUN)
    raw = [p for p in report['trajectory'] if p['kind']=='input_track_fix']
    fixes = [p for p in view['trajectory'] if p['kind']=='input_track_fix']
    assert len(raw) == len(fixes) == 745
    assert [{k:p[k] for k in original} for p, original in zip(fixes,raw)] == raw
    return view['trajectory']


class DisplayTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.f = DisplayFixture(self.root, self.enterContext(ExitStack()))

    def test_two_frames_publish_engine_hud_and_websocket(self):
        f = self.f
        app = create_app(f.runtime,self.root,token='display-test',readonly=True)
        self.enterContext(patch.object(app.state.api,'warmup_async'))
        # 仅进程内 WS；等初始轮询建立输入轨节拍，不从 publish/测试额外发信号。
        client = self.enterContext(TestClient(app,base_url='http://127.0.0.1'))
        ws = self.enterContext(client.websocket_connect('ws://127.0.0.1/api/ws?t=display-test'))
        self.assertIsNone(ws.receive_json()['data']['input_track_pose'])
        self.assertIsNone(ws.receive_json()['data']['input_track_pose'])
        for i,(x,y,h) in enumerate([(14.,20.,70.), (31.,44.,None)],1):
            fix = f.frame(x,y,h)
            state = f.runtime.snapshot()
            p = state['input_track_pose']
            self.assertEqual((p['x'],p['y'],p['heading'],p['captured_at'],p['source'],p['map_id'],p['route_id'],p['uncertainty_world']),
                (x,y,h,fix.stamp,'input_track_sift',MID,RID,1.25))
            self.assertEqual((p['run_id'],p['pose_token'],p['frame_seq']), (RUN,f.display.pose_token,i))
            self.assertNotIn('recovery',state)
            hud = project_snapshot(patrol_snapshot(f.runtime))
            self.assertEqual((hud.position,hud.heading),((x,y),h))
            pixel = project_minimap(hud).position
            self.assertIsNotNone(pixel)
            self.assertEqual(bool(heading_chevron(pixel,hud.heading)),h is not None)
            event = ws.receive_json()
            self.assertEqual(event['type'],'state')
            self.assertEqual(event['data']['input_track_pose']['captured_at'],fix.stamp)
            record = f.task._first_report['trajectory'][-1]
            self.assertEqual((record['frame_seq'],record['source'],record['x'],record['y'],record['capture_timestamp']),
                (i,p['source'],x,y,fix.stamp))
            args,kw = f.task._special_capture.call_args
            self.assertIs(args[0],f.ob.frame); self.assertEqual(kw['frame_stamp'],fix.stamp)
            discovery=project_minimap_icon((1,1),pixel_radius=64,pose=kw['pose'],pose_error=kw['pose_error'],pose_verified=kw['pose_verified'])
            self.assertFalse(discovery.coordinate_eligible); self.assertEqual(discovery.reason,'pose_unverified')
        f.focus=False
        self.assertIsNone(ws.receive_json()['data']['input_track_pose'])
        self.assertEqual(f.task._special_pose,(999.,999.)); self.assertEqual(f.task.info['当前坐标'],'999, 999')

    def test_reject_gates_clear_hud_and_never_fallback(self):
        for name in ('focus','expired','future','lease','paused','resumed','route','map','report','owner','interrupted','exit','recording','stopped'):
            with self.subTest(name=name), ExitStack() as scope:
                f=DisplayFixture(self.root,scope); t=f.task; fix=f.frame(1.,2.)
                if name=='focus': f.focus=False
                if name=='expired': f.display.latest=replace(fix,world_stamp=fix.stamp-1)
                if name=='future': f.display.latest=replace(fix,stamp=fix.stamp+10)
                if name=='lease': f.display.owner.valid_until=fix.stamp
                if name=='paused': t.paused=True
                if name=='resumed': t._paused_total+=.01
                if name=='route': t._patrol_active_route_id='other'
                if name=='map': t._patrol_map_id='other'
                if name=='report': t._first_report=dict(t._first_report)
                if name=='owner': f.display.owner.error='已取消'
                if name=='interrupted': t._patrol_interrupted=True
                if name=='exit': t.exit_event.set()
                if name=='recording': f.runtime._recording_lease=object()
                if name=='stopped': f.runtime.runner.current_task=None
                state=f.runtime.snapshot(); self.assertIsNone(state['input_track_pose'])
                self.assertNotIn('当前坐标',state['info']);self.assertIsNone(project_snapshot(patrol_snapshot(f.runtime)).position)
                if name=='focus':
                    f.focus=True;self.assertIsNone(f.runtime.snapshot()['input_track_pose'])

    def test_only_current_measured_object_reaches_display_and_trace(self):
        f=self.f; fix=f.frame(1.,2.); f.ob.publish(replace(fix),0)
        self.assertIsNone(f.runtime.snapshot()['input_track_pose'])
        f.frame(3.,4.,backend='prediction'); self.assertIsNone(f.runtime.snapshot()['input_track_pose'])
        f.frame(3.,4.,accepted=False); self.assertIsNone(f.runtime.snapshot()['input_track_pose'])
        f.frame(4.,5.)
        with self.assertRaises(ReplayDenied): f.frame(3.,4.,skew=-.1)
        self.assertIsNone(f.runtime.snapshot()['input_track_pose']);self.assertEqual(len(f.task._first_report['trajectory']),2)

    def test_follow_control_priority_keeps_accepted_trace_without_discovery_call(self):
        f = self.f
        f.ob.follow_publish = dict(discoveries='paused', trace_samples=0)
        fix = f.frame(17.,25.,40.)
        pose = f.runtime.snapshot()['input_track_pose']
        row, = f.task._first_report['trajectory']
        self.assertEqual((pose['captured_at'],row['capture_timestamp']),(fix.stamp,fix.stamp))
        self.assertEqual((pose['x'],pose['y'],pose['heading']),(17.,25.,40.))
        f.ob.publish(replace(fix),0.)
        f.task._special_capture.assert_not_called()
        self.assertEqual(f.ob.follow_publish['trace_samples'],1)
        self.assertEqual(len(f.task._first_report['trajectory']),1)
        self.assertIsNone(f.runtime.snapshot()['input_track_pose'])
        # 原始输入回放的老入口仍同步交给发现识别，并保留原帧时戳。
        del f.ob.follow_publish
        again = f.frame(18.,26.,40.)
        f.task._special_capture.assert_called_once()
        self.assertEqual(f.task._special_capture.call_args.kwargs['frame_stamp'],again.stamp)
        self.assertFalse(f.task._special_capture.call_args.kwargs['pose_verified'])

    def test_action_epochs_keep_source_metadata_without_forcing_display_gaps(self):
        from src.map.input_timeline import Edge
        f=self.f
        f.ob.action_edges=(Edge(.1,'down','W'),Edge(.2,'down','Ctrl'),Edge(.3,'up','Ctrl'),Edge(.5,'up','W'))
        for elapsed,epoch,keys in ((.15,1,['W']),(.25,2,['Ctrl','W']),(.35,3,['W'])):
            fix=f.frame(elapsed,2.)
            f.task._first_report['trajectory'].pop()
            f.ob.publish(fix,elapsed)
            row=f.task._first_report['trajectory'][-1]
            self.assertEqual((row['action_epoch'],row['action_keys']),(epoch,keys))
        points=display_trajectory(f.task._first_report['trajectory'],MID)
        self.assertTrue(points[0]['break_before'])
        self.assertTrue(all(not p.get('break_before') for p in points[1:]))
        self.assertEqual([p['action_epoch'] for p in points],[1,2,3])

    def test_short_geometry_miss_retains_last_accepted_marker_only_until_original_deadline(self):
        from src.tasks.input_track_policy import RECORDED_V32
        f=self.f;f.ob.policy=RECORDED_V32
        first=f.frame(1.,2.,30.)
        original=f.runtime.snapshot()['input_track_pose']
        f.frame(9.,9.,accepted=False)
        retained=f.runtime.snapshot()['input_track_pose']
        self.assertEqual(retained,original)
        self.assertEqual(f.ob.prior,(0.,0.))
        self.assertEqual(len(f.task._first_report['trajectory']),1)
        with patch('src.tasks.input_track_display.time.perf_counter',return_value=first.expires+.001):
            self.assertIsNone(f.runtime.snapshot()['input_track_pose'])
        f.task._classify_screen=lambda *a,**kw:NS(kind='bigmap',source='ocr')
        f.ob.world_stamp=-float('inf')
        with self.assertRaises(ReplayDenied):f.frame(1.,2.)
        self.assertIsNone(f.runtime.snapshot()['input_track_pose'])

    def test_source_identity_is_required_and_bound_to_run(self):
        for changes in ({'run_id':None}, {'run_id':'old-run'}, {'map_id':'other'},
                        {'route_id':'other'}, {'source':'prediction'}, {'frame_seq':None},
                        {'frame_seq':0}, {'frame_seq':True}, {'frame_seq':2**53}):
            with self.subTest(changes=changes):
                fix=self.f.frame(1.,2.)
                self.f.display.latest=replace(fix,**changes)
                self.assertIsNone(self.f.runtime.snapshot()['input_track_pose'])
        self.f.frame(3.,4.)
        self.f.task._first_out=self.root/'checkpoints'/'short_full_patrol'/'different-run'
        self.assertIsNone(self.f.runtime.snapshot()['input_track_pose'])

    def test_reads_keep_source_deadline_and_new_takeover_changes_token(self):
        f=self.f;fix=f.frame(1.,2.)
        with patch('src.tasks.input_track_display.time.perf_counter',return_value=fix.stamp+.01):
            first=f.runtime.snapshot()['input_track_pose']
        with patch('src.tasks.input_track_display.time.perf_counter',return_value=fix.stamp+.02):
            again=f.runtime.snapshot()['input_track_pose']
        self.assertEqual(first,again)
        self.assertEqual(again['expires_at_ms'],int((f.display.wall_offset+fix.expires)*1000))
        new=InputTrackDisplay(f.task,{'status':'running'})
        self.assertEqual(new.run_id,first['run_id'])
        self.assertNotEqual(new.pose_token,first['pose_token'])
        f.task._first_out=None
        missing=InputTrackDisplay(f.task,{'status':'running'})
        missing.latest,missing.owner=fix,f.display.owner
        f.task._input_track_display=missing
        self.assertIsNone(missing.project(f.task,True))

    def test_history_breaks_on_time_scope_sequence_and_invalid_record(self):
        def at(t,i,**kw):
            return dict(dict(kind='input_track_fix',source='input_track_sift',x=t,y=2,uncertainty_world=1,
                             capture_timestamp=t,map_id=MID,route_id=RID,frame_seq=i),**kw)
        rows=[at(1,1),at(1.1,2),at(1.2,4),at(2.,5),at(2.1,6,source='prior'),at(2.2,7),
              at(2.3,8,route_id='next'),at(2.25,9,route_id='next'),at(2.4,10,map_id='other'),at(2.5,11)]
        out=display_trajectory(rows,MID)
        self.assertEqual([p['frame_seq'] for p in out], [1,2,4,5,7,8,9,11]);self.assertEqual([p['frame_seq'] for p in out if p.get('break_before')],[1,4,5,7,8,9,11])

    @unittest.skipUnless(os.getenv('KIBO_V22_DISPLAY_SUMMARY'), '未传入 v22 指定实录；合成专项仍单独运行')
    def test_actual_v22_history(self):
        retained_history(self.root,os.environ['KIBO_V22_DISPLAY_SUMMARY'])


if __name__ == '__main__':
    # 专供浏览器回归：仅开放回环测试端点，不建立游戏输入/桌面端实例。
    import sys
    import uvicorn
    from fastapi import FastAPI
    from contextlib import asynccontextmanager
    import asyncio

    with ExitStack() as stack:
        root=Path(stack.enter_context(tempfile.TemporaryDirectory()))
        history=retained_history(root,sys.argv[1]); f=DisplayFixture(root,stack)
        # 复用生产 WS 路由/轮询，测试监听器仅允许白名单，永不暴露引擎命令端点。
        production=create_app(f.runtime,root,token='display-test',readonly=True)
        hub=production.state.hub
        @asynccontextmanager
        async def lifespan(app):
            hub.start(asyncio.get_running_loop())
            try: yield
            finally: hub.stop()
        app=FastAPI(lifespan=lifespan,docs_url=None,openapi_url=None,redoc_url=None)
        app.router.routes.append(next(r for r in production.routes if r.path=='/api/ws'))

        @app.get('/fixture/history')
        def read_history(): return history

        @app.post('/fixture/frame/{step}')
        def frame(step:int):
            if step==0: f.focus=False
            elif step in (1,2,3): f.frame(14. if step==1 else 31.,20. if step==1 else 44.,70. if step==1 else None)
            else: raise ValueError('未知夹具步骤')
            return f.runtime.snapshot()['input_track_pose']

        uvicorn.run(app,host='127.0.0.1',port=0,log_level='info')
