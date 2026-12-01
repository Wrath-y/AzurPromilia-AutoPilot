"""常驻观察、清理交接、源时钟撤点；所有窗口和图像均用替身。"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from skibo.engine import EngineRuntime
from skibo.hud_host import HudHost
from skibo.hud_model import CONFIG_KEY, HudGeometry, project_snapshot
from skibo.manual_observation import ManualObservationService
from skibo.recording import RecordingService, _Session
from skibo.recording_observer import Observation, POSITION_TTL, VisualObserver, ManualSearch, ManualWindowSource, RecordingError
from skibo.server.api import Api


def runtime():
    result = EngineRuntime(Path('.'))
    result.task = NS(enabled=False, paused=False, config={}, info={})
    result.runner = NS(stop=Mock(return_value=True), start=Mock(return_value=True))
    return result


class ImageSource:
    def __init__(self):
        self.focus = (11, 22)
        self.close = Mock()
        self.keys = Mock(side_effect=AssertionError('常驻观察不能读键'))
        self.relative = Mock(side_effect=AssertionError('常驻观察不能注册相对鼠标'))
        self.pause_relative = Mock(side_effect=AssertionError('常驻观察不接相对输入'))
    def foreground(self):
        return self.focus
    def frame(self, window):
        return object(), time.perf_counter()


class ManualObservationTests(unittest.TestCase):
    def wait(self, test, timeout=2):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            if test():
                return
            time.sleep(.01)
        self.fail('替身状态未按期到达')

    def test_image_only_focus_loss_withdraws_and_recording_handoff_waits_for_close(self):
        engine, source = runtime(), ImageSource()
        observer = NS(reset=Mock(), observe=Mock(return_value=Observation(position=(4, 9), heading=30)))
        service = ManualObservationService(engine)
        self.addCleanup(service.close)
        self.assertTrue(service.start('sprout_valley', lambda: source, lambda check: observer))
        self.wait(lambda: service.status()['current'] is not None)
        self.assertEqual(service.window(), (11,22))
        before = deepcopy(service.status()['current'])
        self.assertEqual(project_snapshot({'manual_observation':service.status()}).position, (4,9))
        source.focus = None
        self.wait(lambda: service.window() is None)
        # 切后台编辑路线时保留最近一次有效坐标，不撤点。
        self.assertEqual((service.status()['current']['x'], service.status()['current']['y']), (4.0, 9.0))
        source.focus = (11,22)
        self.wait(lambda: service.status()['current']['captured_at'] > before['captured_at'])
        self.assertGreater(service.status()['current']['captured_at'], before['captured_at'])
        lease = engine.acquire_recording(Mock())
        source.close.assert_called_once()
        self.assertFalse(engine.manual_observation_active)
        self.assertFalse(service.worker)
        self.assertTrue(engine.recording_active)
        source.keys.assert_not_called(); source.relative.assert_not_called(); source.pause_relative.assert_not_called()
        self.assertTrue(engine.release_recording(lease))

    def test_blocked_old_worker_keeps_lease_and_never_publishes_after_cancel(self):
        engine, source = runtime(), ImageSource()
        entered, release = threading.Event(), threading.Event()
        def observe(*args):
            entered.set(); release.wait(3)
            return Observation(position=(99,99))
        service = ManualObservationService(engine)
        observer = NS(reset=Mock(), observe=observe)
        try:
            service.start('sprout_valley', lambda: source, lambda check: observer)
            self.assertTrue(entered.wait(1))
            with self.assertRaisesRegex(RuntimeError, '清理'):
                engine.acquire_recording(Mock())
            self.assertTrue(engine.manual_observation_active)
            self.assertFalse(engine.recording_active)
            self.assertIsNone(service.status()['current']); self.assertIsNone(service.window())
            source.close.assert_not_called()
        finally:
            release.set(); self.assertTrue(service.close())
        self.assertFalse(engine.manual_observation_active)
        self.assertIsNone(service.status()['current']); source.close.assert_called_once()

    def test_source_ttl_is_not_renewed_by_repoll_or_texture_gap(self):
        service = ManualObservationService(runtime())
        service.worker = NS(is_alive=lambda:True)
        service.done.clear(); service.map_id='sprout_valley'; service.observation_id='manual'; service._wall_offset=1000
        from skibo.manual_observation import MANUAL_PERSIST_TTL
        with patch('skibo.manual_observation.time.perf_counter', return_value=10.) as clock:
            service._publish(9.9, Observation(position=(1,2)))
            first = service.status()['current']
            self.assertEqual(first['captured_at'], 9.9)
            self.assertEqual(first['expires'], 10. + MANUAL_PERSIST_TTL)
            clock.return_value=10.2
            service._publish(10.2, Observation(world_verified=True))
            self.assertEqual(service.status()['current'], first)
            clock.return_value=10.36
            self.assertEqual(service.status()['current'], first)
            service._publish(9.9, Observation(position=(8,8)))
            # 旧时间戳不覆盖已发布坐标。
            self.assertEqual(service.status()['current'], first)

    def test_manual_lease_cannot_start_while_real_owner_or_preparing_and_stop_revokes(self):
        engine = runtime()
        cancel = Mock()
        first = engine.acquire_manual_observation(cancel)
        self.assertFalse(engine.release_manual_observation(object()))
        with self.assertRaises(RuntimeError): engine.acquire_manual_observation(Mock())
        self.assertTrue(engine.panic_stop()); cancel.assert_called_once()
        self.assertTrue(engine.manual_observation_active)
        self.assertTrue(engine.release_manual_observation(first))
        engine.task.enabled=True
        with self.assertRaises(RuntimeError): engine.acquire_manual_observation(Mock())
        engine.task.enabled=False
        engine._pending_starts.add(object())
        with self.assertRaises(RuntimeError): engine.acquire_manual_observation(Mock())

    def test_patrol_start_closes_manual_before_runner_start_and_handoff_cannot_reacquire(self):
        engine = runtime()
        calls=[]
        lease = None
        def cancel():
            calls.append('manual-close')
            engine.release_manual_observation(lease)
            with self.assertRaises(RuntimeError): engine.acquire_manual_observation(Mock())
        lease = engine.acquire_manual_observation(cancel)
        engine.runner.start.side_effect=lambda: calls.append('task-start') or True
        self.assertTrue(engine.start())
        self.wait(lambda: 'task-start' in calls)
        self.assertEqual(calls[:2], ['manual-close','task-start'])
        self.assertFalse(engine.manual_observation_active)

    def test_cancel_during_handoff_cannot_revive_delayed_patrol_or_recording(self):
        for action in ('start','record'):
            engine=runtime()
            entered, release=threading.Event(),threading.Event()
            lease=None
            def cancel():
                entered.set();release.wait(2);engine.release_manual_observation(lease)
            lease=engine.acquire_manual_observation(cancel)
            answers=[]
            def request():
                try:
                    answers.append(engine.start() if action=='start' else engine.acquire_recording(Mock()))
                except RuntimeError as exc:
                    answers.append(str(exc))
            worker=threading.Thread(target=request)
            worker.start();self.assertTrue(entered.wait(1))
            # 急停改变取消代次；避免在本测试线程等待替身清理。
            with engine._lock: engine._start_generation+=1
            release.set();worker.join(2)
            self.assertFalse(worker.is_alive());engine.runner.start.assert_not_called()
            self.assertFalse(engine.recording_active)
            self.assertEqual(answers,[False] if action=='start' else ['录制启动已取消'])

    def test_unconfirmed_cleanup_keeps_lease_and_prevents_next_owner(self):
        engine, source=runtime(),ImageSource()
        source.close.side_effect=OSError('fixture cleanup')
        service=ManualObservationService(engine)
        service.start('sprout_valley',lambda:source,lambda check:NS(reset=Mock(),observe=Mock(return_value=Observation())))
        self.wait(lambda:service.window() is not None)
        service.close()
        self.assertTrue(engine.manual_observation_active)
        with self.assertRaisesRegex(RuntimeError,'清理'):engine.acquire_recording(Mock())
        self.assertFalse(engine.recording_active)
        self.assertIn('未完成清理',service.status()['stage'])

    def test_api_only_reconciles_explicit_preference_and_mock_never_opens_source(self):
        with TemporaryDirectory() as temp:
            engine = runtime()
            api = Api(engine, Path(temp), readonly=False)
            self.addCleanup(api.close_manual_observation)
            world = NS()
            api._viewer = NS(maps={'sprout_valley':world}, _map_names={'sprout_valley':('新芽山谷',)})
            with patch('skibo.recording_observer.ForegroundSource') as native, \
                 patch('skibo.recording_observer.production_observer') as observer, \
                 patch.object(api._manual, 'start', return_value=True) as start:
                api.reconcile_manual_observation(); start.assert_not_called()
                api.set_ui_preferences({'persistent_coordinates':True})
                api.reconcile_manual_observation(); start.assert_called_once()
                self.assertEqual(start.call_args.args[0], 'sprout_valley')
                native.assert_not_called(); observer.assert_not_called()
                engine.simulate=True; start.reset_mock()
                api.reconcile_manual_observation(); start.assert_not_called()
                self.assertEqual(list((Path(temp)/'config').iterdir()), [Path(temp)/'config/ui_preferences.json'])


class ManualAcquisitionTests(unittest.TestCase):
    def observer(self, search=None, localizer=None):
        return VisualObserver(Mock(return_value=NS(kind='world')), '新芽山谷', Mock(), Mock(),
            localizer or NS(locate=Mock(return_value=NS(accepted=True, position=(8., 9.), captured_at=10.)), reset_geometry=Mock()),
            NS(read_frame=Mock(return_value=NS(accepted=True, heading=40))), Mock(), Mock(return_value=True), manual_search=search)

    def test_default_recording_still_requires_bigmap_but_manual_hint_is_never_published(self):
        standard = self.observer()
        self.assertIsNone(standard.observe(object(), 10.).position)
        standard.localizer.locate.assert_not_called()
        search = NS(reset=Mock(), poll=Mock(return_value=(((100., 200.), 9.8, 10.), 'ready')))
        manual = self.observer(search)
        manual.localizer.locate.return_value = NS(accepted=False, position=(100.,200.), captured_at=10.)
        with patch('skibo.recording_observer.time.perf_counter', return_value=10.):
            self.assertIsNone(manual.observe(object(), 10.).position)
            self.assertEqual(manual.prior, (100.,200.))
            manual.localizer.locate.assert_called_once_with(unittest.mock.ANY, 10., prior=(100.,200.), search_radius=520.)
            manual.localizer.locate.return_value = NS(accepted=True, position=(8.,9.), captured_at=10.)
            self.assertEqual(manual.observe(object(), 10.).position, (8.,9.))
            self.assertEqual(manual.prior, (8.,9.))
            manual.localizer.locate.return_value = NS(accepted=True, position=(11.,12.), captured_at=10.1)
        with patch('skibo.recording_observer.time.perf_counter', return_value=10.1):
            self.assertEqual(manual.observe(object(), 10.1).position, (11.,12.))
            self.assertEqual(manual.localizer.locate.call_args.kwargs['prior'], (8.,9.))
        self.assertEqual(search.poll.call_count, 1)

    def test_fresh_profile_needs_four_independent_frames_after_global_hint(self):
        import numpy as np
        from src.autopilot.localizer import CorridorImage, Fix
        from src.autopilot.geometry import crop_minimap
        from src.map.recording_localizer import RecordingSiftLocalizer
        matcher = RecordingSiftLocalizer(CorridorImage(np.zeros((384,384,3), np.uint8), 1., 0., 0.))
        q = np.random.default_rng(42).uniform(15.,150.,(36,2))
        t = q*1.073 + 100.
        image = np.zeros((1080,1920,3), np.uint8)
        def raw(roi, stamp, started, **kw):
            kw['calibration_sink'].append((q.copy(),t.copy()))
            return Fix((190.,-190.),7.,stamp,accepted=True)
        search = NS(reset=Mock(), poll=Mock(return_value=(((190.,-190.), 9.9, 10.), 'ready')))
        observer = self.observer(search, matcher)
        positions = []
        with patch.object(matcher, '_locate_legacy_roi', side_effect=raw):
            for stamp in (10.,10.08,10.16,10.24):
                with patch('skibo.recording_observer.time.perf_counter', return_value=stamp):
                    positions.append(observer.observe(image,stamp).position)
            self.assertEqual(positions[:3], [None]*3)
            self.assertIsNotNone(positions[3], matcher.geometry)
            with patch('skibo.recording_observer.time.perf_counter', return_value=10.24):
                self.assertIsNone(observer.observe(image,10.24).position)
            observer.reset()
            self.assertIsNone(matcher._profile(10.32))
            self.assertEqual(len(matcher._geometry_samples), 0)
        self.assertEqual(crop_minimap(image,83).image.shape[:2], (167,167))

    def test_context_hint_timeout_and_old_source_never_return_search_pose(self):
        search = NS(reset=Mock(), poll=Mock(return_value=(None, 'searching')))
        observer = self.observer(search)
        with patch('skibo.recording_observer.time.perf_counter', return_value=10.):
            pending = observer.observe(object(),10.)
            self.assertNotIn('打开',pending.stage)
            search.poll.return_value = (((100.,200.),10.,10.),'ready')
            self.assertIsNone(observer.observe(object(),10.).position)
            observer.localizer.locate.assert_not_called()
            search.poll.return_value = (((100.,200.),9.8,10.),'ready')
            observer.localizer.locate.return_value = NS(accepted=False,position=None,captured_at=10.)
            self.assertIsNone(observer.observe(object(),10.).position)
        with patch('skibo.recording_observer.time.perf_counter', return_value=12.1):
            failed = observer.observe(object(),12.1)
            self.assertIsNone(failed.position); self.assertIn('打开',failed.stage)
        observer.world_hud.return_value = False
        with patch('skibo.recording_observer.time.perf_counter', return_value=12.2):
            self.assertIsNone(observer.observe(object(),12.2).position)
        self.assertIsNone(observer.prior)
        self.assertGreaterEqual(search.reset.call_count,1)

    def test_global_worker_is_single_and_context_reset_discards_late_result(self):
        entered, release = threading.Event(), threading.Event()
        def locate(image, stamp, **kw):
            entered.set(); release.wait(2.)
            return NS(accepted=True,position=(10.,20.),captured_at=stamp)
        localizer = NS(locate=Mock(side_effect=locate))
        search = ManualSearch(lambda check:localizer)
        frame = NS(copy=Mock(return_value=object()))
        try:
            self.assertEqual(search.poll(frame,time.perf_counter())[1],'searching')
            self.assertTrue(entered.wait(.5))
            for _ in range(5): search.poll(frame,time.perf_counter())
            frame.copy.assert_called_once()
            search.reset()
            self.assertEqual(search.poll(frame,time.perf_counter())[1],'searching')
            frame.copy.assert_called_once()
            self.assertFalse(search.close(timeout=.001))
        finally:
            release.set()
            self.assertTrue(search.close(timeout=1.))
        self.assertIsNone(search.result)
        self.assertEqual(localizer.locate.call_count,1)

    def test_global_match_chunks_keep_competitors_and_cancellation_discards_partial_results(self):
        import cv2
        import numpy as np
        from skibo.recording_observer import _HintMatcher, _SearchCancelled
        query = np.zeros((1,128),np.float32)
        reference = np.ones((8200,128),np.float32)*10
        reference[12,0] = 1.
        reference[12,1:] = 0.
        reference[6000,0] = 1.01
        reference[6000,1:] = 0.
        native = cv2.BFMatcher(cv2.NORM_L2)
        check = Mock()
        wrapped = _HintMatcher(NS(check_cancelled=check),native)
        matches = wrapped.knnMatch(query,reference)[0]
        self.assertEqual([m.trainIdx for m in matches],[12,6000])
        self.assertFalse(matches[0].distance < .75*matches[1].distance)
        self.assertEqual(check.call_count,4)
        wrapped.owner.check_cancelled = Mock(side_effect=[None,_SearchCancelled])
        with self.assertRaises(_SearchCancelled):wrapped.knnMatch(query,reference)
        wrapped.owner.check_cancelled = Mock()
        with self.assertRaises(_SearchCancelled):wrapped.knnMatch(np.zeros((1025,128),np.float32),reference)
        wrapped.owner.check_cancelled.assert_not_called()

    def test_attempt_deadline_never_publishes_partial_hint_or_restarts_on_every_poll(self):
        entered, release = threading.Event(), threading.Event()
        def locate(image, stamp, **kw):
            entered.set(); release.wait(1.)
            return NS(accepted=True,position=(10.,20.),captured_at=stamp)
        search = ManualSearch(lambda check:NS(locate=locate))
        frame = NS(copy=Mock(return_value=object()))
        try:
            search.poll(frame,time.perf_counter())
            self.assertTrue(entered.wait(.5))
            search.started -= search.SEARCH_SECONDS + .1
            self.assertEqual(search.poll(frame,time.perf_counter()),(None,'failed'))
            for _ in range(5):
                self.assertEqual(search.poll(frame,time.perf_counter()),(None,'failed'))
            frame.copy.assert_called_once()
        finally:
            self.assertFalse(search.close(timeout=.001))
            release.set();self.assertTrue(search.close(timeout=1.))
        self.assertIsNone(search.result)

    def test_cleanup_waits_for_observer_worker_before_releasing_owner(self):
        engine, source = runtime(), ImageSource()
        entered, release = threading.Event(), threading.Event()
        def close():
            entered.set()
            return release.wait(.03)
        observer = NS(reset=Mock(),observe=Mock(return_value=Observation(position=(1.,2.))),close=close)
        service = ManualObservationService(engine)
        try:
            service.start('sprout_valley',lambda:source,lambda check:observer)
            self.assertFalse(service.stop(timeout=.01))
            self.assertTrue(entered.wait(.5))
            self.assertTrue(engine.manual_observation_active)
            self.assertIsNone(service.status()['current'])
        finally:
            release.set(); self.assertTrue(service.close())
        self.assertFalse(engine.manual_observation_active)


class ManualCaptureTests(unittest.TestCase):
    def source(self):
        from src.core.wgc_capture import ClientGeometry
        gui = NS(GetForegroundWindow=Mock(return_value=7),IsWindow=Mock(return_value=True),
                 IsWindowVisible=Mock(return_value=True),IsIconic=Mock(return_value=False),
                 GetClassName=Mock(return_value='UnityWndClass'),error=OSError)
        process = NS(GetWindowThreadProcessId=Mock(return_value=(5,8)))
        proc = NS(create_time=Mock(return_value=1.),name=Mock(return_value='AzurPromilia.exe'))
        geometry = ClientGeometry(7,8,1920,1080,0,0,1920,1080)
        capture = NS(geometry=geometry,read=Mock(return_value=(NS(shape=(1080,1920,3)),9.8)),close=Mock(return_value=True))
        factory = Mock(return_value=capture)
        source = ManualWindowSource(gui=gui,process=process,processes=NS(Error=OSError,Process=lambda pid:proc),
                                    geometry_reader=Mock(return_value=geometry),capture_factory=factory)
        source.classes, source.names = 'UnityWndClass', {'azurpromilia.exe'}
        return source, capture, factory, proc

    def test_pinned_wgc_keeps_native_stamp_when_editor_foreground_and_rejects_minimize(self):
        source,capture,factory,_ = self.source()
        self.assertEqual(source.foreground(),(7,8))
        source.gui.GetForegroundWindow.return_value=99
        image,stamp = source.frame((7,8))
        self.assertEqual(stamp,9.8)
        self.assertIsNotNone(image)
        self.assertEqual(factory.call_args.args[0].hwnd,7)
        source.gui.IsIconic.return_value=True
        self.assertEqual(source.frame((7,8)),(None,None))
        self.assertEqual(capture.read.call_count,1)
        source.close();capture.close.assert_called_once()
        self.assertFalse(hasattr(source,'keys')); self.assertFalse(hasattr(source,'relative'))

    def test_unbound_inactive_window_prompts_once_without_binding_or_enumerating(self):
        source,capture,factory,_ = self.source()
        source.gui.GetClassName.return_value='EditorWindow'
        self.assertIsNone(source.foreground())
        self.assertIsNone(source.bound)
        self.assertIn('切换到游戏一次',source.stage)
        factory.assert_not_called();capture.read.assert_not_called()

    def test_pid_reuse_process_change_and_geometry_are_rejected_without_rebinding(self):
        for change in ('pid','creation','geometry','visible'):
            source,capture,factory,proc=self.source()
            self.assertEqual(source.foreground(),(7,8))
            if change=='pid': source.process.GetWindowThreadProcessId.return_value=(5,9)
            elif change=='creation': proc.create_time.return_value=2.
            elif change=='visible': source.gui.IsWindowVisible.return_value=False
            else:
                from dataclasses import replace
                source.geometry_reader.return_value=replace(source.context,width=1600)
            self.assertEqual(source.frame((7,8)),(None,None),change)
            factory.assert_not_called();capture.read.assert_not_called()
            self.assertEqual(source.bound,(7,8))

    def test_window_change_during_wgc_read_discards_the_captured_frame(self):
        source,capture,_,_=self.source()
        self.assertEqual(source.foreground(),(7,8))
        def read(**kwargs):
            source.gui.IsWindowVisible.return_value=False
            return NS(shape=(1080,1920,3)),9.8
        capture.read.side_effect=read
        self.assertEqual(source.frame((7,8)),(None,None))
        source.close()

    def test_wgc_failure_has_no_alternate_capture_and_cleanup_failure_is_reported(self):
        from src.core.wgc_capture import WgcUnavailable
        source,capture,factory,_=self.source()
        source.foreground()
        factory.side_effect=WgcUnavailable('fixture')
        with self.assertRaisesRegex(RecordingError,'WGC'): source.frame((7,8))
        self.assertEqual(factory.call_count,1)
        factory.side_effect=None
        source.frame((7,8));capture.close.return_value=False
        with self.assertRaisesRegex(RecordingError,'清理'):source.close()
        self.assertIs(source.capture,capture)


class ManualTransportTests(unittest.TestCase):
    def test_disable_during_reconcile_cannot_start_old_preference_generation(self):
        with TemporaryDirectory() as temp:
            api=Api(runtime(),Path(temp),readonly=True)
            self.addCleanup(api.close_manual_observation)
            api._viewer=NS(maps={'sprout_valley':NS()},_map_names={'sprout_valley':('新芽山谷',)})
            api.set_ui_preferences({'persistent_coordinates':True})
            def busy():
                api.set_ui_preferences({'persistent_coordinates':False})
                return False
            with patch.object(api,'_resource_busy',side_effect=busy), patch.object(api._manual,'start') as start:
                api.reconcile_manual_observation()
            start.assert_not_called()
            self.assertIsNone(api.manual_observation_status()['current'])
            self.assertEqual(list(Path(temp).iterdir()),[])

    def test_protected_no_store_status_and_readonly_session_toggle_never_write_disk(self):
        from fastapi.testclient import TestClient
        from skibo.server.app import create_app
        with TemporaryDirectory() as temp:
            engine=runtime()
            app=create_app(engine,Path(temp),token='fixture',readonly=True)
            api=app.state.api
            api.warmup_async=lambda:None
            api._viewer=NS(maps={'sprout_valley':NS()},_map_names={'sprout_valley':('新芽山谷',)})
            with patch.object(api._manual,'start',return_value=True) as start, \
                 patch('skibo.recording_observer.production_observer') as production, \
                 TestClient(app,base_url='http://127.0.0.1') as client:
                headers={'X-Kibo-Token':'fixture'}
                self.assertEqual(client.get('/api/manual-observation').status_code,401)
                self.assertEqual(client.get('/api/manual-observation',headers={**headers,'Host':'elsewhere.test'}).status_code,403)
                self.assertEqual(client.post('/api/ui-preferences',headers=headers,json={'persistent_coordinates':True}).status_code,200)
                response=client.get('/api/manual-observation',headers=headers)
                self.assertEqual(response.headers['cache-control'],'no-store')
                self.assertTrue(response.json()['readonly']);self.assertTrue(response.json()['enabled'])
                start.assert_called_once()
                self.assertIs(start.call_args.args[1],ManualWindowSource)
                start.call_args.args[2](Mock())
                self.assertTrue(production.call_args.kwargs['manual'])
                engine.simulate=True
                value=client.get('/api/manual-observation',headers=headers).json()
                self.assertIsNone(value['observation']['current'])
                self.assertIn('演示模式',value['observation']['stage'])
                client.post('/api/ui-preferences',headers=headers,json={'persistent_coordinates':False})
                self.assertFalse(client.get('/api/manual-observation',headers=headers).json()['enabled'])
            self.assertEqual(list(Path(temp).iterdir()),[])


class HudLifecycleTests(unittest.TestCase):
    def test_idle_and_nonpatrol_hidden_default_on_and_explicit_false_retained(self):
        engine = runtime()
        api = NS(readonly=False)
        host = HudHost(engine, api)
        self.addCleanup(host.close)
        self.assertTrue(host.config()[CONFIG_KEY])
        self.assertFalse(host.snapshot()['hud_visible'])
        engine.task.config[CONFIG_KEY]=False
        self.assertFalse(host.config()[CONFIG_KEY])
        engine.task.config={CONFIG_KEY:True, '运行模式':'录制模式'}
        engine.task.enabled=True; engine.runner.current_task=engine.task
        self.assertFalse(host.snapshot()['hud_visible'])
        engine.task.config['运行模式']='全地图巡航'
        self.assertTrue(host.snapshot()['hud_visible'])

    def test_manual_only_hud_has_no_start_stop_action_or_history_position(self):
        engine = runtime()
        engine.task.config={CONFIG_KEY:False}
        stamp=time.perf_counter()
        current=dict(x=1,y=2,heading=30,captured_at=stamp,expires=stamp+.4,expires_at_ms=int(time.time()*1000+400))
        observation=dict(status='observing',current=current,stage='只读观察')
        api = NS(readonly=False, manual_observation_status=lambda:observation,
                 manual_observation_window=lambda:(11,22))
        host=HudHost(engine,api)
        self.addCleanup(host.close)
        lease=engine.acquire_manual_observation(Mock())
        state=project_snapshot(host.snapshot())
        self.assertTrue(state.coordinates_only); self.assertEqual(state.action,'')
        self.assertEqual(state.position,(1,2)); self.assertEqual(state.points,())
        with patch('skibo.hud_model.time.perf_counter',return_value=stamp+.5):
            self.assertIsNone(project_snapshot(host.snapshot()).position)
        engine.release_manual_observation(lease)

    def test_recording_current_is_revoked_at_original_ttl_not_replaced_by_last_trace_point(self):
        service=RecordingService(object())
        session=_Session('sprout_valley','长按空格',object())
        service.session=session
        stamp=time.perf_counter()
        session.trace.points=[dict(x=999,y=999,t=0.,segment=1,heading=4)]
        session.current=dict(x=1,y=2,heading=30,captured_at=stamp,expires=stamp+.4,
                             expires_at_ms=int(time.time()*1000+400))
        with patch('skibo.recording.time.perf_counter',return_value=stamp+.1):
            state=project_snapshot(service.status())
            self.assertEqual(state.position,(1,2))
        with patch('skibo.recording.time.perf_counter',return_value=stamp+.5):
            self.assertIsNone(service.status()['recording']['current'])
            self.assertIsNone(project_snapshot(service.status()).position)
        self.assertEqual(session.trace.points[0]['x'],999)
