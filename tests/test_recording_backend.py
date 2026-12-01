"""手飞录制：纯内存窗口/采集/识别替身；不打开游戏、不查询键盘、不写用户目录。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import threading
import time
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from skibo.recording import STOP_QUIET, RecordingService, _Ended, _Session
from skibo.recording_observer import ForegroundSource, Observation, RecordingError, VisualObserver
from skibo.recording_trace import Trace
from skibo.server.app import create_app


WORLD = NS(name='新芽山谷', boundary=[(-100,-100),(100,-100),(100,100),(-100,100)], holes=[],
           teleports=[{'x': 0., 'y': 0.}], bosses=[])


def wait_for(predicate, timeout=2.):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(.005)
    return True


class Runtime:
    simulate = False
    task = None
    lease = None
    def snapshot(self):
        return {}
    def acquire_recording(self, cancel):
        if self.lease is not None:
            raise RuntimeError('巡航或录制占用')
        self.lease, self.cancel = object(), cancel
        return self.lease
    def release_recording(self, lease):
        assert self.lease is lease
        self.lease = None
    @property
    def recording_active(self):
        return self.lease is not None


class Source:
    def __init__(self):
        self.origin = None
        self.focus = (11, 22)
        self.closed = threading.Event()
        self.reads = []
    def foreground(self):
        return self.focus
    def frame(self, window):
        stamp = time.perf_counter()
        if self.origin is None:
            self.origin = stamp
        t = stamp-self.origin
        return NS(big=t < .16, hud=t < 2.9, fix=not 1.25 < t < 1.65,
                  x=max(0., (min(t, 2.6)-1.85)*22), air=t >= 1.06), stamp
    def keys(self, window):
        self.reads.append(window)
        t = time.perf_counter()-self.origin
        return {'Space'} if .46 < t < 1.82 else {'W', 'D'} if 1.90 < t < 2.52 else set()
    def relative(self, window, after, now):
        return True, []
    def close(self):
        self.closed.set()


def observer():
    reg = NS(solve_affine=lambda f: object(), px_to_world=lambda x,y,m:(0.,0.))
    loc = NS(locate=lambda f, stamp, **kw:NS(position=(f.x,0.), accepted=f.fix, captured_at=stamp))
    return VisualObserver(lambda f:NS(kind='bigmap' if f.big else 'world', map_level='adventure_map',
                                       map_name='新芽山谷'), '新芽山谷', reg,
                          lambda f:NS(verified=True, pixel=(918,511)), loc,
                          NS(read_frame=lambda f:NS(accepted=True, heading=32.5)),
                          lambda f:NS(status='airborne' if f.air else 'ground'), lambda state,f:f.hud)


class RecordingTests(unittest.TestCase):
    def test_http_full_takeoff_gap_motion_stop_draft_cancel(self):
        source, runtime = Source(), Runtime()
        with TemporaryDirectory() as temp, patch('skibo.recording_observer.ForegroundSource', return_value=source) as native, \
                patch('skibo.recording_observer.production_observer', side_effect=lambda *args:observer()) as visual:
            root = Path(temp)
            app = create_app(runtime, root, token='fixture')
            api = app.state.api
            api.warmup_async = lambda: None
            api._viewer = NS(maps={'sprout_valley':WORLD}, _map_names={'sprout_valley':('新芽山谷',)})
            path = '/api/recording'
            headers = {'X-Kibo-Token':'fixture'}
            with TestClient(app, base_url='http://127.0.0.1') as client:
                def post(action, body):
                    return client.post(path+'/'+action, headers=headers, json=body)
                self.assertEqual(client.get(path).status_code, 401)
                self.assertEqual(client.get(path, headers={**headers,'Host':'elsewhere.test'}).status_code, 403)
                r = client.get(path, headers=headers)
                self.assertEqual(r.headers['cache-control'], 'no-store')
                self.assertEqual(r.json()['recording']['status'], 'idle')
                body = dict(map_id='sprout_valley', takeoff_mode='长按空格')
                self.assertEqual(client.post(path+'/start', json=body).status_code, 401)
                self.assertEqual(post('start',{**body,'map_id':'missing'}).status_code, 400)
                self.assertEqual(post('start',{**body,'takeoff_mode':'unknown'}).status_code, 400)
                runtime.simulate = True
                self.assertEqual(post('start', body).status_code, 400)
                runtime.simulate = False
                native.assert_not_called(); visual.assert_not_called()
                r = post('start', body).json()['recording']
                sid = {'session_id':r['session_id']}
                self.assertEqual(r['status'], 'recording')
                self.assertEqual(post('start', body).status_code, 400)
                self.assertEqual(post('stop', {'session_id':'wrong'}).status_code, 400)
                self.assertEqual(post('draft', {**sid, 'segment':1}).status_code, 400)
                until = time.monotonic()+6
                while time.monotonic() < until:
                    state = api.recording_status()['recording']
                    if state['stage'].startswith('未确认世界操作界面'):
                        break
                    time.sleep(.025)
                self.assertTrue(state['stage'].startswith('未确认世界操作界面'), state)
                self.assertEqual(api.recording_window(), (11,22))
                n = len(source.reads)
                time.sleep(.18)
                self.assertEqual(len(source.reads), n)
                requested = post('stop', sid).json()['recording']
                self.assertEqual(requested['status'], 'recording')
                self.assertEqual(requested['guide']['phase'], 'finishing')
                self.assertTrue(source.closed.wait(2))
                self.assertTrue(wait_for(lambda: runtime.lease is None))
                stopped = api.recording_status()['recording']
                self.assertEqual(stopped['status'], 'stopped')
                self.assertIn('输入轨仅供复核', stopped['stage'])
                self.assertIsNone(api.recording_window())
                self.assertEqual({p['segment'] for p in stopped['points']}, {1})
                self.assertTrue(any(p['heading'] == 32.5 for p in stopped['points']))
                actions = stopped['actions']
                self.assertEqual([a['kind'] for a in actions], ['takeoff','ascend','horizontal'], actions)
                self.assertEqual(actions[-1]['keys'], ['W','D'])
                self.assertTrue(all(a['confirmed'] for a in actions))
                self.assertEqual(post('draft', {**sid,'segment':True}).status_code, 422)
                draft = post('draft', {**sid,'segment':1}).json()
                rows = draft['route']['waypoints']
                self.assertTrue(draft['ok']); self.assertFalse(rows[0]['ground_arrival'])
                track = draft['route']['input_track']
                space = [a for a in track['intervals'] if a['key'] == 'Space']
                self.assertEqual([a['phase'] for a in space], ['takeoff', 'air'])
                self.assertAlmostEqual(space[1]['end']-space[1]['start'], actions[1]['seconds'])
                self.assertEqual(rows[0]['altitude_seconds'], 0.)
                self.assertNotIn('altitude_mode', rows[0])
                self.assertGreater(rows[1]['x'], 2.5)
                self.assertFalse(rows[1]['ground_arrival']); self.assertFalse(any(r['altitude_seconds'] for r in rows[1:]))
                self.assertEqual(post('cancel', sid).json()['recording']['status'], 'idle')
                self.assertEqual(post('draft', {**sid,'segment':1}).status_code, 400)
                self.assertEqual(list(root.iterdir()), [])

    def test_only_allowed_high_bits_and_no_cross_focus_samples(self):
        # 不构造原生对象；仅查询七个允许键，松开后低位锁存不算按住。
        source = object.__new__(ForegroundSource)
        window = (1,2)
        source.gui = NS(GetForegroundWindow=lambda: window[0])
        source.foreground = Mock(return_value=window)
        source.key_state = Mock(side_effect=lambda vk:0x8001 if vk in (0x57,0x11) else 1)
        self.assertEqual(source.keys(window), {'W','Ctrl'})
        self.assertEqual([c.args[0] for c in source.key_state.call_args_list], [0x57,0x41,0x53,0x44,0x20,0x11,0x10,0x54])
        source.key_state.reset_mock(); source.foreground.return_value=None
        self.assertIsNone(source.keys(window)); source.key_state.assert_not_called()
        source.foreground.side_effect = [window,None]
        self.assertIsNone(source.keys(window))

    def test_bound_window_rejects_foreign_process_class_geometry_or_instance(self):
        s = object.__new__(ForegroundSource)
        s.bound = None
        s.classes = 'UnityWndClass'; s.names = {'azurpromilia.exe'}
        s.gui = NS(GetForegroundWindow=Mock(return_value=7), GetClassName=Mock(return_value='bad'),
                   IsIconic=lambda h:False, IsWindowVisible=lambda h:True, error=OSError,
                   GetClientRect=Mock(return_value=(0,0,1920,1080)))
        s.process = NS(GetWindowThreadProcessId=Mock(return_value=(5,8)))
        exe = Mock(return_value='Other.exe'); s.psutil = NS(Error=OSError,Process=lambda pid:NS(name=exe))
        self.assertIsNone(s.foreground()); exe.assert_not_called()
        s.gui.GetClassName.return_value='UnityWndClass'
        self.assertIsNone(s.foreground()); exe.return_value='AzurPromilia.exe'
        self.assertEqual(s.foreground(), (7,8))
        s.process.GetWindowThreadProcessId.return_value=(5,9)
        self.assertIsNone(s.foreground())
        s.gui.GetClientRect.return_value=(0,0,1600,900)
        self.assertIsNone(s.foreground())

    def test_wrong_title_marker_menu_and_rejected_sift_never_return_prior(self):
        o = observer()
        image = NS(big=True, hud=True, fix=True, x=78., air=False)
        classify = o.classify
        o.classify = lambda f:NS(kind='bigmap', map_level='adventure_map', map_name='弗利斯城邦')
        self.assertIsNone(o.observe(image,0).position)
        o.classify = classify
        marker = o.marker
        o.marker = lambda f:NS(verified=False,pixel=(960,540))
        self.assertIsNone(o.observe(image,1).position)
        o.marker = marker
        self.assertTrue(o.observe(image,2).anchor)
        self.assertTrue(o.observe(image,3).waiting)
        image.big=False; image.fix=False
        result=o.observe(image,4); self.assertTrue(result.world_verified); self.assertIsNone(result.position)
        image.fix=True; image.hud=False
        o.localizer.locate = Mock()
        self.assertFalse(o.observe(image,5).world_verified); o.localizer.locate.assert_not_called()
        o.reset(); image.hud=True
        self.assertIsNone(o.observe(image,6).position); o.localizer.locate.assert_not_called()

    def test_real_sift_measures_offset_in_synthetic_minimap_not_the_seed(self):
        import numpy as np
        from src.autopilot.localizer import CorridorImage, SiftCorridorLocalizer
        rng = np.random.default_rng(113)
        base = rng.integers(0,256,(400,400,3),dtype=np.uint8)
        frame = np.zeros((1080,1920,3),dtype=np.uint8)
        frame[40:207,61:228] = base[109:276,151:318]
        o = observer()
        o.classify = lambda f:NS(kind='world'); o.world_hud = lambda state,f:True
        o.localizer = SiftCorridorLocalizer(CorridorImage(base,1.,-200.,200.))
        o.flight = lambda f:NS(status='airborne'); o.prior = (0.,0.)
        measured = o.observe(frame, 10.)
        self.assertIsNotNone(measured.position)
        self.assertAlmostEqual(measured.position[0], 34.5, delta=1.)
        self.assertAlmostEqual(measured.position[1], 8., delta=1.)
        self.assertEqual(measured.heading, 32.5)

    def test_unknown_phase_breaks_vertical_certainty_and_taps_need_visual_confirmation(self):
        tr = Trace('m','双击空格',0.)
        for tick in range(61):
            t=tick/50
            phase = 'ground' if tick < 22 else 'airborne' if tick < 46 else None
            tr.frame(t, (t*8,0.), None, phase)
            tr.keys(t, {'Space'} if 5 <= tick <= 8 or 18 <= tick <= 30 else {'Ctrl'} if 39 <= tick <= 55 else set())
        tr.finish(1.3)
        a = tr.actions()
        self.assertEqual([v['kind'] for v in a], ['takeoff_tap','takeoff','ascend','descend'])
        self.assertEqual([v['confirmed'] for v in a], [True,True,True,False]); self.assertIsNone(tr.phase(1,1.1))
        draft=tr.draft(1,NS(boundary=WORLD.boundary,holes=[],teleports=[],bosses=[]))
        self.assertTrue(any('TP' in i for i in draft['issues']))
        self.assertFalse(any(p['altitude_seconds'] < 0 for p in draft['route']['waypoints']))

    def test_unresolved_vision_cannot_release_lease_or_publish_after_cancel(self):
        runtime, source, service = Runtime(), Source(), None
        service = RecordingService(runtime)
        entered, unblock, detached = threading.Event(), threading.Event(), threading.Event()
        source.pause_relative = lambda: detached.set() if service.session is None or service.session.done.is_set() else None
        def blocked(frame,stamp):
            entered.set(); unblock.wait(4)
            return Observation(position=(4.,5.))
        try:
            sid=service.start('m','长按空格',WORLD,lambda:source,lambda cb:NS(reset=lambda:None,observe=blocked))['recording']['session_id']
            self.assertTrue(entered.wait(2)); runtime.cancel()
            self.assertTrue(detached.wait(1)); self.assertFalse(source.closed.is_set())
            self.assertEqual(service.status()['recording']['status'], 'stopped')
            self.assertIsNone(service.window()); self.assertIsNotNone(runtime.lease)
            with self.assertRaises(RecordingError):
                service.start('m','长按空格',WORLD,lambda:source,lambda cb:observer())
            self.assertEqual(service.end(sid,discard=True)['recording']['status'],'idle')
            self.assertIsNotNone(runtime.lease)
        finally:
            unblock.set(); self.assertTrue(service.close())
        self.assertIsNone(runtime.lease); self.assertEqual(service.status()['recording']['points'],[])

    def test_stop_uses_read_only_tail_polls_and_fresh_capture_stamp(self):
        service = RecordingService(object())
        s = service.session = _Session('m', '长按空格', WORLD, reference_speed=907, ground_reference_speed=100)
        tr = s.trace
        tr.origin, s.window = 0., (11, 22)
        source = Mock()
        source.foreground.return_value = s.window
        source.keys.return_value = set()
        source.relative.return_value = True, []
        with patch('skibo.recording.time.perf_counter') as clock, patch.object(service, '_expire_session'):
            def sample(t, keys=(), packets=()):
                clock.return_value = t
                source.keys.return_value = set(keys)
                source.relative.return_value = True, packets
                service._sample(s, source)
            def frame(t, delay=.005, pose=Observation(position=(0., 0.), heading=70., flight='ground')):
                clock.return_value = t + delay
                service._publish(s, t, pose)
            frame(.1); sample(.12); frame(.18); sample(.2); frame(.25)
            sample(.28, ('W',)); frame(.31)
            clock.return_value = .32
            request = service.end(tr.id)['recording']
            self.assertEqual((request['status'], request['guide']['phase'], request['guide']['end_state']),
                             ('recording', 'finishing', 'held'))
            deadline = s.stop_tail.deadline
            with self.assertRaisesRegex(RecordingError, '请先结束录制'):
                service.draft(tr.id)
            sample(.34, ('W',)); frame(.36); sample(.38)
            self.assertEqual(service.status()['recording']['guide']['end_state'], 'settling')
            frame(.40, pose=Observation('无坐标', world_verified=True, flight='ground'))
            self.assertTrue(tr.open)  # 仅世界 HUD 不确认释放时刻。
            sample(.45, packets=[(.43, -2, 3)]); frame(.46)
            self.assertFalse(tr.open)
            self.assertEqual(service.end(tr.id)['recording']['guide']['phase'], 'finishing')
            self.assertEqual(s.stop_tail.deadline, deadline)
            quiet = .49
            sample(quiet); frame(.53); sample(.60); frame(.63)
            sample(quiet + STOP_QUIET + .01)
            self.assertEqual(service.status()['recording']['guide']['end_state'], 'pending_fix')
            frame(.66, delay=.04)  # 返回虽晚，截图时间早于静止窗结束。
            self.assertIsNone(s.stop_tail.covered_at)
            frame(.71)
            self.assertEqual(s.stop_tail.covered_at, .71)
            sample(.74, packets=[(.70, 4, 0)])  # 已捕获世界帧之后才被轮询到的包会取消候选。
            self.assertIsNone(s.stop_tail.covered_at)
            sample(.78); frame(.81); sample(.88); frame(.91); sample(.97)
            frame(.98); self.assertFalse(s.done.is_set())
            sample(1.00)
            self.assertTrue(s.done.is_set())
            source.keys.reset_mock(); source.relative.reset_mock()
            with self.assertRaises(_Ended):
                service._sample(s, source)
            source.keys.assert_not_called(); source.relative.assert_not_called()
            state = service.status()['recording']
            self.assertEqual((state['status'], state['points'][-1]['t']), ('stopped', .98))
            self.assertEqual([(a['start'], a['end'], a['confirmed']) for a in state['actions']], [(.28,.38,True)])
            track = service.draft(tr.id)['route']['input_track']
            self.assertEqual([(round(p['t'] + .1, 3), p['dx'], p['dy']) for p in track['turns']],
                             [(.43,-2,3), (.70,4,0)])
            self.assertEqual(track['issues'], [])

    def test_stop_timeout_does_not_wait_for_blocked_poll_or_publish_late_input(self):
        runtime, source = Runtime(), Source()
        service = RecordingService(runtime)
        entered, resume = threading.Event(), threading.Event()
        source.frame = lambda window: (object(), time.perf_counter())
        def keys(window):
            entered.set()
            resume.wait(3)
            return {'W'}
        source.keys = keys
        source.relative = Mock(return_value=(True, []))
        observer = NS(reset=lambda:None, observe=lambda frame, stamp: Observation(position=(0.,0.), flight='ground'))
        with patch('skibo.recording.STOP_TIMEOUT', .3):
            try:
                sid = service.start('m', '长按空格', WORLD, lambda:source, lambda cb:observer)['recording']['session_id']
                self.assertTrue(entered.wait(2))
                self.assertEqual(service.end(sid)['recording']['guide']['phase'], 'finishing')
                self.assertTrue(wait_for(lambda: service.status()['recording']['status'] == 'stopped', 1.))
                state = service.status()['recording']
                self.assertIn('超时', state['stage'])
                self.assertIn(state['stage'], service.session.trace.track_issues)
                self.assertFalse(source.closed.is_set()); self.assertIsNotNone(runtime.lease)
                self.assertEqual(service.end(sid, discard=True)['recording']['status'], 'idle')
                resume.set()
                self.assertTrue(source.closed.wait(2))
                self.assertTrue(wait_for(lambda: runtime.lease is None))
                source.relative.assert_not_called()
                self.assertEqual(service.status()['recording']['points'], [])
            finally:
                resume.set(); self.assertTrue(service.close())

    def test_focus_loss_discard_or_close_cannot_publish_inflight_vision_or_handoff_early(self):
        for action in ('focus', 'discard', 'close'):
            with self.subTest(action=action):
                runtime, source = Runtime(), Source()
                service = RecordingService(runtime)
                recognized, resume = threading.Event(), threading.Event()
                closing = None
                def observe(frame, stamp):
                    recognized.set(); resume.wait(3)
                    return Observation(position=(0.,0.), flight='ground')
                try:
                    sid = service.start('m', '长按空格', WORLD, lambda:source,
                                        lambda cb:NS(reset=lambda:None, observe=observe))['recording']['session_id']
                    self.assertTrue(recognized.wait(2))
                    self.assertEqual(service.end(sid)['recording']['guide']['phase'], 'finishing')
                    if action == 'discard':
                        self.assertEqual(service.end(sid, discard=True)['recording']['status'], 'idle')
                    elif action == 'close':
                        closing = threading.Thread(target=service.close)
                        closing.start()
                        self.assertTrue(wait_for(lambda: service.status()['recording']['status'] == 'idle'))
                    else:
                        source.focus = None
                        self.assertTrue(wait_for(lambda: service.status()['recording']['status'] == 'stopped'))
                        state = service.status()['recording']
                        self.assertIn('失去前台', state['stage'])
                        self.assertIn(state['stage'], service.session.trace.track_issues)
                    self.assertIsNotNone(runtime.lease); self.assertFalse(source.closed.is_set())
                    self.assertEqual(service.status()['recording']['points'], [])
                    self.assertIsNone(service.window())
                    with self.assertRaises(RecordingError):
                        service.start('m', '长按空格', WORLD, lambda:source, lambda cb:observer())
                finally:
                    resume.set(); self.assertTrue(service.close())
                    if closing:
                        closing.join(1.)
                self.assertIsNone(runtime.lease)
                self.assertTrue(source.closed.is_set())
                self.assertFalse(source.reads)

    def test_recording_guide_waits_for_pose_and_observed_key_release(self):
        s = _Session('m','长按空格',WORLD); tr = s.trace; tr.origin = time.perf_counter()-10.
        emit = lambda t, obs: RecordingService._publish(s,tr.origin+t,obs)
        pose = Observation(position=(10.,20.),heading=60.,flight='ground')
        guide = lambda t: s.guide(tr.origin+t)
        self.assertEqual(guide(0.)['phase'], 'anchor')
        emit(0.,Observation(position=(10.,20.),anchor=True)); self.assertEqual(guide(.01)['phase'],'origin')
        emit(.1,pose); self.assertEqual(guide(.11)['phase'],'origin')
        for t in (.2,.3,.4):
            s.pending.append((tr.origin+t-.02,set(),True)); emit(t,pose)
        self.assertEqual(guide(.41),dict(phase='ready', substep='ready', text='原点已就绪，可以开始操作',
                                        end_state='none', phase_name='ground'))
        s.pending.append((tr.origin+.44,{'W'},True)); emit(.48,pose)
        self.assertEqual(guide(.48)['end_state'],'held')
        s.pending.append((tr.origin+.51,set(),True)); self.assertEqual(guide(.52)['end_state'],'pending_fix')
        self.assertTrue(tr.open); self.assertEqual(len(s.pending),1)  # 显示提示不消费输入队列。
        emit(.55,pose); self.assertEqual(guide(.56),dict(phase='recording',substep='recording',text='停稳后按住 Alt 点「停录」',
                                                       end_state='covered',phase_name='ground'))
        s.turn_queue.append((tr.origin+.57,2,1)); self.assertEqual(guide(.57)['end_state'],'pending_fix')
        self.assertEqual(guide(6.)['phase'],'gap'); tr.finish(tr.origin+.60); self.assertEqual(guide(.61)['phase'],'stopped')

    def test_fix_age_expires_even_though_world_hud_remains(self):
        s = _Session('m','长按空格',WORLD); s.trace.origin=time.perf_counter()-12
        emit = lambda t, obs: RecordingService._publish(s,s.trace.origin+t,obs)
        emit(0,Observation(position=(0,0),flight='ground'))
        # 2 秒短时定位缺失保持同段连通
        for i in range(1,21):
            emit(i/10,Observation('纹理缺失',world_verified=True,flight='airborne'))
        self.assertTrue(s.trace.live_segment)
        emit(2.1,Observation(position=(3,0),flight='airborne'))
        self.assertEqual([p['segment'] for p in s.trace.points],[1,1])
        # 超过 FIX_GAP (5.0s) 后才真正断段
        for i in range(22,74):
            emit(i/10,Observation('纹理缺失',world_verified=True,flight='airborne'))
        self.assertEqual(len(s.trace.points),2); self.assertFalse(s.trace.live_segment)
        emit(7.5,Observation(position=(6,0),flight='airborne'))
        self.assertEqual([p['segment'] for p in s.trace.points],[1,1,2])


if __name__ == '__main__':
    unittest.main()
