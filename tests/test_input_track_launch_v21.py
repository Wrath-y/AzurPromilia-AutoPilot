"""v21 专用回归。坐标由 Mock W 的物理持有时长产生；不读窗口、截图或输入设备。"""
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from skibo.recording_trace import Trace
from src.map.input_timeline import ReplayDenied, compile_timeline
from src.tasks import input_track_replay as rt


class Keys:
    def __init__(self):
        self.events=[]; self.held={}; self.distance=0.

    def down(self,k,permit):
        if not permit() or k in self.held: return False
        self.events.append(('down',k)); self.held[k]=time.perf_counter(); return True

    def up(self,k):
        assert k in self.held
        if k=='W': self.distance=self.x()
        self.events.append(('up',k)); del self.held[k]; return True

    def x(self):
        since=self.held.get('W'); return self.distance+(0. if since is None else (time.perf_counter()-since)*8.)

    def turn(self,dx,dy,permit):
        if not permit(): return False
        self.events.append(('turn',(dx,dy))); return True


def recorded(w=.12, space=.20, *, long=False):
    span=3.2 if long else 1.0
    times=[i/50 for i in range(round((span+.1)*50)+1)]
    def key(k,a,b): return dict(key=k,start=a,end=b,phase='air',segment=1,id=k)
    samples=[dict(t=t,x=8*max(0.,min(t,span)-w),y=0.,phase='air',heading=9.,segment=1) for t in times]
    keys=sorted([key('Space',space,span-.10),key('W',w,span)],key=lambda k:k['start'])
    raw=dict(version=1,reference_speed=907,origin_policy='stable_v1',turn_source='raw_relative',issues=[],
             duration=times[-1],samples=samples,intervals=keys,turns=[dict(t=.38,dx=3,dy=-2,segment=1)])
    return compile_timeline(raw,[],air_speed=907)


class LaunchTests(unittest.TestCase):
    def physical(self, plan, *, air_at, mode='ok'):
        io=Keys(); report={}; self.last_io,self.report=io,report
        start=time.perf_counter()
        def read(**kw):
            time.sleep(.012); now=time.perf_counter(); elapsed=now-start
            if mode=='nonworld' and elapsed>.48: raise ReplayDenied('非世界')
            if mode=='stale' and elapsed>.48: return None
            x=io.x()
            if mode=='stalled': x=0.
            if mode=='stall_again': x=min(x,5.)
            if mode=='reverse': x=-x
            return rt.Observation(now,(x,0.),.03,'ground' if elapsed<air_at else 'air',9.)
        owner=rt.Owner(io,lambda:mode!='focus' or time.perf_counter()-start<.48,start+8.)
        observer=NS(observe=read,publish=lambda *a:None)
        return rt.play(plan,owner,observer,rt.Observation(start,(0.,0.),.03,'ground',9.),units=1.,report=report)

    def test_single_recorded_sift_backjump_cannot_define_or_reverse_source_direction(self):
        # 参考 test104 的 W 起始后先跳前、单帧跳回、随后才出现连续位移。
        p=NS(times=tuple(.1*i for i in range(10)),samples=tuple(dict(x=x,y=0.) for x in (0,0,0,0,1,13,-10,12,15,20)))
        self.assertIsNone(rt.source_progress_vector(p,.3,.61,1.))
        self.assertIsNone(rt.source_progress_vector(p,.3,.81,1.))
        self.assertEqual(rt.source_progress_vector(p,.3,.91,1.),(15.,0.,15.))

    def test_source_order_simultaneous_before_and_after_space_no_confirmation(self):
        for w in (.12,.20,.28):
            with self.subTest(w=w):
                p=recorded(w=w); self.assertFalse(p.ground_space_confirmed)
                self.assertIsNotNone(rt.launch_envelope(p,1.))
                self.assertEqual(self.physical(p,air_at=.66)['status'],'complete')
                self.assertEqual(self.last_io.events,[(e.kind,e.value) for e in p.edges])
                self.assertTrue(self.report['launch_progress']['confirmed']); self.assertFalse(self.last_io.held)

    def test_phase_lags_more_than_two_seconds_but_independent_repeated_progress(self):
        p=recorded(long=True)
        self.physical(p,air_at=2.85)
        self.assertGreater(self.report['confirmed_air_at'],2.2)
        self.assertGreater(self.report['launch_progress']['windows'],2)
        for mode in ('stalled','stall_again'):
            with self.subTest(mode=mode), self.assertRaises(ReplayDenied):self.physical(p,air_at=9.,mode=mode)
            self.assertEqual(self.report['launch_progress']['confirmed'],mode=='stall_again')
            self.assertFalse(self.last_io.held)
            self.assertEqual(self.last_io.events.count(('down','Space')),1)

    def test_focus_wrong_direction_nonworld_missing_fix_stop_without_resend(self):
        for mode in ('focus','reverse','nonworld','stale'):
            with self.subTest(mode=mode), self.assertRaises(ReplayDenied): self.physical(recorded(long=True),air_at=4.,mode=mode)
            self.assertFalse(self.last_io.held)
            for key in ('W','Space'):
                self.assertEqual(self.last_io.events.count(('down',key)),1)
                self.assertEqual(self.last_io.events.count(('up',key)),1)

    def test_real_recording_keeps_ground_w_and_airborne_w_one_physical_interval(self):
        world=NS(boundary=[(-100,-100),(100,-100),(100,100),(-100,100)],holes=[],teleports=[],bosses=[])
        for wi in (6,7):
            tr=Trace('m','长按空格',1.,reference_speed=907,ground_reference_speed=450)
            for i in range(22):
                stamp=1.+i*.1
                tr.frame(stamp,(max(0,min(i,19)-wi)*1.6,0.),9.,'ground' if i<12 else 'airborne')
                tr.turns([]); tr.keys(stamp,({'W'} if wi<=i<19 else set())|({'Space'} if 7<=i<17 else set()))
            tr.finish(3.2); r=tr.full_draft(world)['route']; self.assertEqual(r['input_track']['issues'],[])
            p=compile_timeline(r['input_track'],r['waypoints'],air_speed=907,ground_speed=450)
            self.assertIsNotNone(rt.launch_envelope(p,1.))
            for key,a,b in [('Space',.7,1.7),('W',wi/10,1.9)]:
                es=[e for e in p.edges if e.value==key]
                self.assertEqual([e.kind for e in es],['down','up'])
                self.assertAlmostEqual(es[0].at+p.source_start,a);self.assertAlmostEqual(es[1].at+p.source_start,b)

    def test_warmup_stamp_does_not_count_or_become_fresh_on_retry(self):
        p=recorded(); now=time.perf_counter(); io=NS(idle=lambda:True)
        obs=NS(observe=lambda **_:rt.Observation(now,(0.,0.),1.,'air',9.))
        diag={}
        with self.assertRaisesRegex(ReplayDenied,'预热前'):
            rt.origin_frame(obs,io,now+5,plan=p,units=1.,diagnostics=diag,after=now)
        self.assertEqual(diag['stable'],0)

    def test_follow_origin_waits_for_a_live_seed_lease_without_changing_macro(self):
        from src.tasks.input_track_policy import RECORDED_V34
        for follow in (False, True):
            clock = [0.]
            def observe(**_):
                clock[0] = round(clock[0]+.10,2)
                world = -.25 if clock[0] <= .30 else clock[0]
                return rt.Observation(clock[0],(0.,0.),.1,'air',9.,world)
            diagnostics = {}
            with patch.object(rt,'CLOCK',side_effect=lambda:clock[0]):
                fix = rt.origin_frame(NS(observe=observe,policy=RECORDED_V34),NS(idle=lambda:True),3.,
                                      plan=recorded(),units=1.,diagnostics=diagnostics,seed_lease=follow)
            self.assertAlmostEqual(fix.stamp,.40 if follow else .30)
            self.assertEqual(diagnostics['stage'],'accepted')

    def test_periodic_world_ocr_uses_capture_age_not_last_fix_or_warmup(self):
        import numpy as np
        frame=np.zeros((1080,1920,3),np.uint8); clock=[10.]
        task=Mock(); task._first_fresh_frames.side_effect=lambda **_:iter([(frame,clock[0])]); task.ocr_engine.status={'last_call':'ok'}
        task._classify_screen.return_value=NS(kind='world',source='ocr')
        ob=object.__new__(rt.TaskObserver); ob.task=task; ob.prior=(0.,0.); ob.world_stamp=-float('inf');ob.stamp=0.
        ob.hud=ob.bbox=None; ob.arrow=Mock();ob.arrow.read_frame.return_value=NS(accepted=True,heading=9.,reason='',raw_heading=9.);ob.matcher=Mock();ob.diagnostics={'max_ms':{},'samples':0}
        ob.frame_seq=0; ob.display=NS(latest=None); ob.display_fix=None
        ob.matcher.locate.side_effect=lambda f,t,**_:NS(captured_at=t,accepted=True,backend='sift',position=(0.,0.),sigma=.1,to_dict=lambda:{})
        with patch.object(rt,'CLOCK',side_effect=lambda:clock[0]), patch('src.image.world_frame_guard.check_world_hud',return_value=NS(accepted=True,reason='',to_dict=lambda:{})):
            ob.warmup(); self.assertEqual(ob.world_stamp,-float('inf'))
            clock[0]+=.03; first=ob.observe(); self.assertEqual(first.world_stamp,clock[0])
            clock[0]+=.05; next_fix=ob.observe(); self.assertEqual(first.expires,next_fix.expires)
            self.assertEqual(task._classify_screen.call_count,2)
            with self.assertRaisesRegex(ReplayDenied,'OCR 正判过期'):
                rt.check_pose(recorded(),next_fix,0.,units=1.,now=first.expires+.01,check_phase=False)
            clock[0]+=rt.WORLD_RECHECK; task._classify_screen.return_value=NS(kind='bigmap',source='ocr')
            with self.assertRaisesRegex(ReplayDenied,'世界界面'):ob.observe()

    def test_follow_world_evidence_requires_fresh_ocr_hud_and_airborne_in_same_context(self):
        import numpy as np
        from src.tasks.input_track_policy import RECORDED_DEFAULT
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for expected, screen, hud_ok, phase, context, cached in (
            (True, 'world', True, 'airborne', True, False),
            (False, 'world', False, 'airborne', True, False),
            (False, 'world', True, 'unknown', True, False),
            (False, 'world', True, 'ground', True, False),
            (False, 'world', True, 'airborne', False, False),
            (False, 'world', True, 'airborne', True, True),
            (False, 'unknown', True, 'airborne', True, False),
        ):
            with self.subTest(hud=hud_ok, screen=screen, phase=phase, context=context, cached=cached):
                ob = object.__new__(rt.TaskObserver)
                ob.task, ob.display, ob.diagnostics = Mock(), NS(latest=None), {'max_ms': {}, 'samples': 0}
                ob.prior, ob.world_stamp, ob.stamp = (0., 0.), 9.95 if cached else 9.70, 9.96
                ob.frame_seq, ob.hud, ob.bbox, ob.policy = 0, None, None, RECORDED_DEFAULT
                ob.task._first_fresh_frames.return_value = iter([(frame, 10.)])
                ob.task.ocr_engine.status = {'last_call': 'ok'}
                ob.task._classify_screen.return_value = NS(kind=screen, source='ocr')
                ob.valid_context = Mock(return_value=context)
                order = []
                ob.matcher = NS(locate=lambda *_a, **_k: order.append('sift') or NS(
                    accepted=False, position=None, to_dict=lambda: {}))
                with (patch.object(rt, 'CLOCK', return_value=10.01),
                      patch('src.image.world_frame_guard.check_world_hud', return_value=NS(
                          accepted=hud_ok, reason='', to_dict=lambda: {})),
                      patch('src.image.flight_pixel_detector.detect_flight_pixels', return_value=NS(status=phase))):
                    if not context:
                        with self.assertRaisesRegex(ReplayDenied, '暂停代已改变'):
                            ob.observe_follow(lambda *row: order.append(row))
                    else:
                        self.assertIsNone(ob.observe_follow(lambda *row: order.append(row)))
                self.assertEqual([row for row in order if isinstance(row, tuple)], [(10., 1)] if expected else [])
                if expected:
                    self.assertEqual(order, [(10., 1), 'sift'])
                else:
                    self.assertEqual(ob.world_stamp, 9.95 if cached else 10. if phase == 'ground' else 9.70)
                self.assertEqual(ob.task._classify_screen.call_count, int(not cached))

    def test_follow_recovery_prioritizes_only_with_fresh_airborne_world_evidence(self):
        import numpy as np
        from src.tasks.input_track_policy import RECORDED_DEFAULT
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for recent_ocr, air_ocr, headroom, expected in (
            (10., 10., .07, True), (9.85, 9.85, .07, False),
            (10., 9.9, .07, False), (10., 10., .25, False), (10., 10., -.01, False),
        ):
            with self.subTest(recent=recent_ocr, airborne=air_ocr, headroom=headroom):
                clock = [10.22]
                task = Mock()
                task._first_fresh_frames.side_effect = lambda **_: iter([(frame, clock[0])])
                task.ocr_engine.status = {'last_call': 'ok'}
                task._classify_screen.return_value = NS(kind='world', source='ocr')
                ob = object.__new__(rt.TaskObserver)
                ob.task, ob.display, ob.diagnostics = task, NS(latest=None), {'max_ms': {}, 'samples': 0}
                ob.prior, ob.stamp, ob.world_stamp = (0., 0.), 10.18, recent_ocr
                ob._follow_air_world_stamp = air_ocr
                ob.frame_seq, ob.hud, ob.bbox, ob.policy = 1, None, None, RECORDED_DEFAULT
                ob.matcher = Mock()
                ob.matcher.locate.side_effect = lambda _, stamp, **kw: NS(captured_at=stamp, accepted=True,
                    backend='sift', position=(1., 2.), sigma=.1, to_dict=lambda: {})
                ob.arrow = Mock()
                ob.arrow.read_frame.return_value = NS(accepted=True, reason='', heading=110., raw_heading=110., sigma_deg=3.)
                callback = Mock()
                with (patch.object(rt, 'CLOCK', side_effect=lambda: clock[0]),
                      patch('src.image.world_frame_guard.check_world_hud', return_value=NS(
                          accepted=True, reason='', to_dict=lambda: {})) as hud,
                      patch('src.image.flight_pixel_detector.detect_flight_pixels', return_value=NS(status='airborne'))):
                    observed = ob.observe_follow_recovery(callback, before=clock[0]+headroom)
                    self.assertEqual(observed.heading, 110.)
                    self.assertEqual(observed.world_stamp, recent_ocr if expected else 10.22)
                    self.assertEqual(ob.diagnostics.get('world_recheck_deferrals', 0), int(expected))
                    self.assertEqual(task._classify_screen.call_count, int(not expected))
                    self.assertEqual(callback.call_count, int(not expected))
                    self.assertEqual(hud.call_count, 1)
                    self.assertEqual(ob.matcher.locate.call_count, 1)
                    if expected:
                        clock[0] += .04
                        renewed = ob.observe_follow(callback)
                        self.assertEqual(renewed.world_stamp, clock[0])
                        callback.assert_called_once_with(clock[0], 3)
                        task._classify_screen.assert_called_once()

    def test_async_world_probe_only_defers_new_submission_for_critical_pose(self):
        import numpy as np
        from src.tasks.input_track_policy import RECORDED_DEFAULT
        from src.tasks.screen_state import WorldScreenReading, WorldScreenSource
        frame = np.zeros((1080,1920,3),np.uint8)
        for case, order in (
            ('critical',['take','sift','arrow','submit']),
            ('v56',['take','submit','sift','arrow']),
            ('world_old',['take','submit','sift','arrow']),
            ('not_close',['take','submit','sift','arrow']),
            ('position_miss',['take','sift','submit']),
            ('late',['take','sift','arrow']),
            ('context_changed',['take','sift','arrow']),
            ('bigmap',['take']),
        ):
            with self.subTest(case=case):
                clock, calls = [10.], []
                ob = object.__new__(rt.TaskObserver)
                task = Mock()
                task._first_fresh_frames.return_value = iter([(frame,10.)])
                task._classify_screen.side_effect = AssertionError('空中背景 OCR 不得转同步')
                ob.task, ob.display, ob.diagnostics = task,NS(latest=None),dict(samples=0,max_ms={})
                ob.prior, ob.stamp = (0.,0.),9.9
                ob.world_stamp = ob._follow_air_world_stamp = 9.62 if case=='world_old' else 9.76
                ob.frame_seq, ob.hud, ob.bbox, ob.policy = 2,None,None,RECORDED_DEFAULT
                ob.follow_pose_priority = case!='v56'
                ob._token = (id(ob),None,'run','sprout_valley','r-test',0.,id(ob.display))
                ob._context = lambda: ('old',) if case=='context_changed' and clock[0]>10. else ob._token
                def take():
                    calls.append('take')
                    if case=='bigmap':
                        return WorldScreenReading(WorldScreenSource(9.91,2,62,ob._token),'bigmap','ok',9.98,60.)
                def submit(_frame, source):
                    calls.append('submit')
                    self.assertIs(_frame,frame)
                    self.assertEqual((source.stamp,source.seq,source.token),(10.,3,ob._token))
                    return True
                def match(_frame, stamp, **_):
                    calls.append('sift')
                    clock[0] += .11 if case=='late' else .018
                    return NS(captured_at=stamp,accepted=case!='position_miss',backend='sift',
                              position=(1.,2.),sigma=.1,to_dict=lambda:{})
                def arrow(_frame):
                    calls.append('arrow')
                    return NS(accepted=True,heading=90.,reason='',raw_heading=90.,sigma_deg=3.)
                ob._follow_world_probe = NS(take=take,submit=submit,stats={})
                ob.matcher,ob.arrow = NS(locate=match),NS(read_frame=arrow)
                update = Mock()
                with (patch.object(rt,'CLOCK',side_effect=lambda:clock[0]),
                      patch('src.image.world_frame_guard.check_world_hud',return_value=NS(accepted=True,to_dict=lambda:{},reason='')),
                      patch('src.image.flight_pixel_detector.detect_flight_pixels',return_value=NS(status='airborne'))):
                    before = 10.25 if case=='not_close' else 10.09
                    if case in ('bigmap','context_changed'):
                        with self.assertRaises(ReplayDenied):
                            ob.observe_follow_recovery(update,before=before)
                    else:
                        fix = ob.observe_follow_recovery(update,before=before)
                        if case=='position_miss':
                            self.assertIsNone(fix)
                        else:
                            self.assertEqual((fix.stamp,fix.world_stamp),(10.,ob.world_stamp))
                update.assert_not_called()
                self.assertEqual(calls,order)
                if 'submit' in order:
                    submitted = ob._follow_world_probe.stats['last_submission']
                    self.assertEqual(submitted['captured_at'],10.)
                    self.assertEqual(submitted['after_pose'],case in ('critical','position_miss'))
                    self.assertAlmostEqual(submitted['submitted_at'],10.018 if submitted['after_pose'] else 10.)

    def test_airborne_sampling_does_not_wait_when_world_ocr_is_blocked(self):
        import threading
        import numpy as np
        from src.tasks.input_track_policy import RECORDED_DEFAULT
        from src.tasks.screen_state import TOPLEFT, _crop
        frame = np.zeros((1080,1920,3),np.uint8)
        entered, release = threading.Event(), threading.Event()
        clock, crops = [10.], []

        class Engine:
            def try_ocr_with_status(self, crop):
                crops.append(crop)
                entered.set()
                if not release.wait(2.):
                    raise TimeoutError('test did not release OCR')
                return [], 'empty'

            @property
            def status(self):
                raise AssertionError('主线程不能等 OCR 的状态锁')

        task = Mock()
        task.ocr_engine = Engine()
        task._first_fresh_frames.side_effect = lambda **_: iter([(frame,clock[0])])
        task._classify_screen.side_effect = AssertionError('进入空中跟飞后不能同步 OCR')
        ob = object.__new__(rt.TaskObserver)
        ob.task, ob.display, ob.diagnostics = task, NS(latest=None), dict(samples=0,max_ms={})
        ob.prior, ob.stamp, ob.world_stamp = (0.,0.), 9.8, 9.85
        ob.frame_seq, ob.hud, ob.bbox, ob.policy = 1,None,None,RECORDED_DEFAULT
        ob.matcher = Mock()
        ob.matcher.locate.side_effect = lambda _, stamp, **kw: NS(accepted=True,captured_at=stamp,
            backend='sift',position=(1.,2.),sigma=.1,to_dict=lambda:{})
        ob.arrow = NS(read_frame=lambda _: NS(accepted=True,heading=90.,reason='',raw_heading=90.,sigma_deg=3.))
        update = Mock()
        with (patch.object(rt,'CLOCK',side_effect=lambda:clock[0]),
              patch('src.image.world_frame_guard.check_world_hud',return_value=NS(accepted=True,reason='',to_dict=lambda:{})),
              patch('src.image.flight_pixel_detector.detect_flight_pixels',return_value=NS(status='airborne'))):
            ob.enable_follow_world_probe()
            probe = ob._follow_world_probe
            try:
                self.assertEqual(ob.observe_follow(update).heading,90.)
                self.assertTrue(entered.wait(1.))
                self.assertEqual(crops[0].shape,_crop(frame,TOPLEFT).shape)
                self.assertFalse(np.shares_memory(crops[0],frame))
                clock[0] = 10.24
                fix = ob.observe_follow(update)
                self.assertEqual((fix.heading,fix.world_stamp),(90.,9.85))
                self.assertEqual(ob.matcher.locate.call_count,2)
                self.assertEqual((probe.stats['submitted'],probe.stats['busy']),(1,1))
                update.assert_not_called()
                release.set()
                until = time.monotonic()+1.
                while not probe._worker.idle and time.monotonic()<until:
                    time.sleep(.001)
                self.assertTrue(probe._worker.idle)
                clock[0] = 10.27
                self.assertEqual(ob.observe_follow(update).world_stamp,10.)
                update.assert_called_once_with(10.,2)
                self.assertNotIn('forced_ocr',ob.diagnostics['last']['ms'])
            finally:
                release.set()
                ob.close_follow_world_probe()
            self.assertIsNone(probe.take())
            task._classify_screen.assert_not_called()

    def test_follow_takes_ready_world_before_capture_but_still_requires_current_hud(self):
        import numpy as np
        from src.autopilot.arrow import ArrowReading
        from src.tasks.input_track_policy import RECORDED_DEFAULT
        from src.tasks.screen_state import WorldScreenReading, WorldScreenSource

        frame = np.zeros((1080,1920,3),np.uint8)
        for case in ('ready','late','old_context','bigmap','hud_miss','previous_ground'):
            with self.subTest(case=case):
                clock,calls = [10.28],[]
                ob = object.__new__(rt.TaskObserver)
                ob._token = (id(ob),None,'run','map','route',0.)
                ob._context = lambda: ob._token
                ob.frame_seq,ob.stamp,ob.world_stamp = 8,10.,9.86
                ob.prior,ob.hud,ob.bbox,ob.policy = (0.,0.),None,None,RECORDED_DEFAULT
                ob.display = NS(latest=None)
                ob.follow_early_world_take = True
                ob.diagnostics = dict(samples=0,max_ms={},last={'phase':'ground' if case=='previous_ground' else 'airborne'})
                source = WorldScreenSource(10.,8,42,('old',) if case=='old_context' else ob._token)
                done = 10.42 if case=='late' else 10.24
                pending = [WorldScreenReading(source,'bigmap' if case=='bigmap' else 'world','ok',done,110.)]
                def take():
                    return pending.pop() if pending and clock[0]>=done else None
                def capture(**_):
                    calls.append('capture')
                    clock[0] = 10.38
                    yield frame,10.31
                def hud(*_):
                    calls.append('hud')
                    clock[0] = 10.535
                    return NS(accepted=case!='hud_miss',to_dict=lambda:{},reason='')
                def refresh(stamp,seq):
                    calls.append(('world',stamp,seq))
                    return clock[0] < 10.51
                ob.task = NS(_patrol_budget=lambda:None,_first_fresh_frames=capture)
                ob._follow_world_probe = NS(take=take,submit=lambda *_:False,stats=dict(accepted=0,dropped=0))
                ob.matcher = NS(locate=lambda _,t,**kw:NS(accepted=True,position=(1.,2.),sigma=.1,
                                                            backend='sift',captured_at=t,to_dict=lambda:{}))
                ob.arrow = NS(read_frame=lambda _:ArrowReading(90.,sigma_deg=2.))
                with (patch.object(rt,'CLOCK',side_effect=lambda:clock[0]),
                      patch('src.image.world_frame_guard.check_world_hud',side_effect=hud),
                      patch('src.image.flight_pixel_detector.detect_flight_pixels',return_value=NS(status='airborne'))):
                    if case=='bigmap':
                        with self.assertRaisesRegex(ReplayDenied,'非世界界面'):
                            ob.observe_follow(refresh)
                        self.assertFalse(calls)
                        continue
                    result = ob.observe_follow(refresh)
                world = ('world',10.,8)
                if case in ('ready','hud_miss'):
                    self.assertEqual(calls,[world,'capture','hud'])
                    self.assertTrue(ob._follow_world_probe.stats['last']['lease_refreshed'])
                    self.assertEqual(ob._follow_world_probe.stats['early_accepted'],1)
                elif case in ('late','previous_ground'):
                    self.assertEqual(calls,['capture','hud',world])
                    self.assertFalse(ob._follow_world_probe.stats['last']['lease_refreshed'])
                else:
                    self.assertEqual(calls,['capture','hud'])
                    self.assertEqual(ob.world_stamp,9.86)
                if case=='hud_miss':
                    self.assertIsNone(result)
                else:
                    self.assertEqual((result.stamp,result.heading),(10.31,90.))
                    self.assertEqual(result.world_stamp,9.86 if case=='old_context' else 10.)

    def test_rejoin_search_keeps_native_provenance_and_never_promotes_search_hint(self):
        import numpy as np
        from src.autopilot.arrow import ArrowReading
        from src.tasks.input_track_policy import RECORDED_DEFAULT
        frame = np.zeros((1080,1920,3),np.uint8)
        clock = [10.]
        ob = object.__new__(rt.TaskObserver)
        ob._token = ('map','route','run')
        ob._context = lambda:ob._token
        ob.frame_seq,ob.stamp,ob.world_stamp = 4,10.,9.9
        ob.prior,ob.hud,ob.bbox,ob.policy = (1.,2.),None,None,RECORDED_DEFAULT
        ob.display = NS(latest=object(),owner=None)
        ob.diagnostics = dict(samples=0,max_ms={},last={})
        close = Mock()
        ob._follow_world_probe = NS(close=close)
        paths = []

        class Task:
            ocr_engine = NS(status={'last_call':'ok'})

            def _patrol_budget(self):
                pass

            def _first_fresh_frames(self, **_):
                clock[0] += .06
                self.meta = NS(sequence=ob.frame_seq+1,timestamp=clock[0])
                yield frame,clock[0]

            def metadata_for_frame(self, frame):
                return self.meta

            def _classify_screen(self, frame, *, force):
                return NS(kind='world',source='ocr')

        def locate(frame, stamp, *, prior, search_radius):
            paths.append((prior,search_radius))
            return NS(accepted=True,position=(3.,4.),sigma=.1,backend='sift',captured_at=stamp,to_dict=lambda:{})
        ob.task = Task()
        ob.matcher = NS(locate=locate)
        ob.arrow = NS(read_frame=lambda _:ArrowReading(10.,sigma_deg=2.))
        ob.begin_follow_rejoin((9.,8.))
        close.assert_called_once()
        self.assertIsNone(ob.display.latest)
        with (patch.object(rt,'CLOCK',side_effect=lambda:clock[0]),
              patch('src.image.world_frame_guard.check_world_hud',return_value=NS(accepted=True,to_dict=lambda:{},reason='')),
              patch('src.image.flight_pixel_detector.detect_flight_pixels',return_value=NS(status='airborne'))):
            first = ob.observe_rejoin()
            second = ob.observe_rejoin(expanded=True)
            self.assertEqual(paths,[((9.,8.),180.),((9.,8.),360.)])
            self.assertEqual(ob.prior,(1.,2.))
            self.assertEqual(second.token,ob._token)
            self.assertGreater(second.frame_id,first.frame_id)
            self.assertEqual(second.stamp,ob.task.meta.timestamp)
            ob.accept(second)
            self.assertEqual(ob.prior,(3.,4.))
            ob.set_follow_rejoin_owner(NS(held={'W':99.},submitting=False))
            with self.assertRaisesRegex(ReplayDenied,'持键时'):
                ob.observe_rejoin(expanded=True)
        ob.end_follow_rejoin()
        with self.assertRaisesRegex(ReplayDenied,'未进入'):
            ob.observe_rejoin()

    def test_follow_delivers_older_world_result_completed_during_pose(self):
        import numpy as np
        from src.autopilot.arrow import ArrowReading
        from src.tasks.input_track_policy import RECORDED_DEFAULT
        from src.tasks.screen_state import FollowWorldProbe, WorldScreenReading, WorldScreenSource

        frame = np.zeros((1080,1920,3),np.uint8)
        for case in ('ready','after_expiry','current_source','no_pose'):
            with self.subTest(case=case):
                now = [10.24]
                def clock():
                    return now[0]
                ob = object.__new__(rt.TaskObserver)
                ob._token = ('run','map','route')
                ob._context = lambda:ob._token
                ob.frame_seq,ob.stamp,ob.world_stamp = 8,10.20,9.70
                ob.prior,ob.hud,ob.bbox,ob.policy = (0.,0.),None,None,RECORDED_DEFAULT
                ob.display = NS(latest=None)
                ob.follow_early_world_take = True
                ob.diagnostics = dict(samples=0,max_ms={},last={'phase':'airborne'})
                stamp,seq = (10.25,9) if case=='current_source' else (10.,7)
                source = WorldScreenSource(stamp,seq,42,ob._token)
                ready = 10.37 if case=='after_expiry' else 10.30
                result = WorldScreenReading(source,'world','ok',ready,80.)
                probe = object.__new__(FollowWorldProbe)
                probe._clock,probe._max_age,probe._interval = clock,.45,.20
                probe._last_source,probe._last_submit = stamp,10.15
                probe.closed,probe._pending = False,source
                probe.stats = dict(accepted=0,dropped=0,busy=0,submitted=1)
                probe._worker = NS(take=lambda:result if clock()>=ready else None,idle=False)
                ob._follow_world_probe = probe

                def frames(**_):
                    now[0] = 10.25
                    yield frame,10.25

                def locate(_, t, **kw):
                    now[0] = 10.38 if case=='after_expiry' else 10.33
                    return NS(accepted=case!='no_pose',position=(1.,2.),sigma=.1,
                              backend='sift',captured_at=t,to_dict=lambda:{})

                ob.task = NS(_patrol_budget=lambda:None,_first_fresh_frames=frames)
                ob.matcher = NS(locate=locate)
                ob.arrow = NS(read_frame=lambda _:ArrowReading(90.,sigma_deg=2.))
                refresh = Mock(side_effect=lambda stamp, seq:clock() < 9.70+.65)
                with (patch.object(rt,'CLOCK',side_effect=clock),
                      patch('src.image.world_frame_guard.check_world_hud',return_value=NS(accepted=True,to_dict=lambda:{},reason='')),
                      patch('src.image.flight_pixel_detector.detect_flight_pixels',return_value=NS(status='airborne'))):
                    fix = ob.observe_follow(refresh)
                if case=='current_source':
                    refresh.assert_not_called()
                    self.assertIs(probe._pending,source)
                else:
                    refresh.assert_called_once_with(10.,7)
                    self.assertTrue(probe.stats['last']['after_pose'])
                    self.assertEqual(probe.stats['last']['lease_refreshed'],case!='after_expiry')
                if case=='no_pose':
                    self.assertIsNone(fix)
                else:
                    self.assertEqual(fix.world_stamp,9.70 if case=='current_source' else 10.)

    def test_world_worker_limits_calls_by_submission_time_not_capture_gap(self):
        import numpy as np
        from src.tasks.screen_state import FollowWorldProbe, WorldScreenSource
        probe = object.__new__(FollowWorldProbe)
        clock = [20.03]
        worker = NS(idle=True,submit=Mock(return_value=True))
        probe._worker,probe._clock,probe._interval,probe._max_age = worker,lambda:clock[0],.20,.45
        probe.closed,probe._pending = False,None
        probe._last_submit = probe._last_source = -float('inf')
        probe.stats = dict(busy=0,submitted=0)
        f = np.zeros((1080,1920,3),np.uint8)
        self.assertTrue(probe.submit(f,WorldScreenSource(20.,1,100,('run',))))
        probe._pending = None  # 上一任务已经由控制线程领取。
        clock[0] = 20.228
        self.assertFalse(probe.submit(f,WorldScreenSource(20.21,2,101,('run',))))
        clock[0] = 20.25
        self.assertTrue(probe.submit(f,WorldScreenSource(20.198,2,101,('run',))))
        probe._pending = None
        clock[0] = 20.5
        self.assertFalse(probe.submit(f,WorldScreenSource(20.198,3,101,('run',))))
        self.assertEqual(worker.submit.call_count,2)

    def test_follow_requalifies_native_origin_after_slow_read_before_committing_w(self):
        import numpy as np
        from src.autopilot.arrow import ArrowReading
        from src.tasks.input_track_policy import RECORDED_DEFAULT, RECORDED_V34
        from src.tasks.recorded_follow import FollowPlan, follow, validate_plan
        from tests.test_input_track_dispatch_v23 import Rig

        source = recorded(long=True)
        walk, actions, brake = validate_plan(source,1.)
        geometry = tuple((p['x'],p['y']) for p in source.samples)
        map_area = NS(boundary=((-10.,-10.),(60.,-10.),(60.,10.),(-10.,10.)),holes=())
        plan = FollowPlan(source,geometry,tuple(x for x,_ in geometry),walk,actions,brake,map_area,
                          NS(clearance=lambda _:20.),15.,False)
        frame = np.zeros((1080,1920,3),np.uint8)
        for case in ('fresh','no_world','focus','pause_epoch'):
            with self.subTest(case=case):
                rig = Rig(rt)
                rig.owner.policy = RECORDED_DEFAULT
                d = NS(latest=None,owner=rig.owner)
                report = {}
                clock = rig.clock

                class Task:
                    _input_track_display = d
                    _paused_total = 0.
                    ocr_engine = NS(status={'last_call':'ok'})
                    seq = count = 0
                    follow_stage = False

                    def _patrol_budget(self):
                        pass

                    def _first_fresh_frames(self, **_):
                        self.seq += 1
                        if self.follow_stage:
                            self.count += 1
                            if ('down','W') in rig.events:
                                rig.fg.task.enabled = False
                            elif self.count==3:
                                if case=='focus':
                                    rig.hwnd = 72
                                elif case=='pause_epoch':
                                    self._paused_total += 1.
                        clock.wait(.56 if self.count==1 else .05)
                        self.meta = NS(sequence=self.seq,timestamp=clock())
                        yield frame,self.meta.timestamp

                    def metadata_for_frame(self, image):
                        return self.meta

                    def _classify_screen(self, image, *, force):
                        return NS(kind='unknown' if self.follow_stage and (case=='no_world' or self.count==1)
                                  else 'world',source='ocr')

                ob = object.__new__(rt.TaskObserver)
                ob.task,ob.display = Task(),d
                ob.frame_seq,ob.stamp,ob.world_stamp = 0,0.,-float('inf')
                ob.prior,ob.hud,ob.bbox,ob.policy = (0.,0.),None,None,RECORDED_V34
                ob.diagnostics = dict(samples=0,max_ms={},last={})
                ob._token = ob._context()
                ob.matcher = NS(locate=lambda _,t,**kw:NS(accepted=True,position=(0.,0.),sigma=.1,
                                                            backend='sift',captured_at=t,to_dict=lambda:{}))
                ob.arrow = NS(read_frame=lambda _:ArrowReading(0.,sigma_deg=2.))
                ob.publish = lambda *_:None
                rig.fg.replay_context = ob.valid_context
                with (patch.object(rt,'CLOCK',side_effect=clock),
                      patch('src.image.world_frame_guard.check_world_hud',return_value=NS(accepted=True,to_dict=lambda:{},reason='')),
                      patch('src.image.flight_pixel_detector.detect_flight_pixels',return_value=NS(status='airborne'))):
                    ob.warmup()
                    first = rt.origin_frame(ob,rig.fg,4.,plan=source,units=1.,after=clock())
                    ob.policy,ob.task.follow_stage = RECORDED_DEFAULT,True
                    with self.assertRaises(ReplayDenied):
                        follow(plan,rig.owner,ob,first,units=1.,report=report,clock=clock,wait=clock.wait,watch=False)
                proof = report['startup_evidence']
                if case=='fresh':
                    self.assertTrue(proof['recovered'])
                    self.assertEqual(proof['frame_seq'],first.frame_seq+3)
                    self.assertGreater(proof['captured_at'],first.expires)
                    self.assertEqual(rig.events,[('down','W'),('up','W')])
                else:
                    self.assertEqual(proof['state'],'stopped_without_input')
                    self.assertFalse(rig.events)
                self.assertFalse(rig.held)

    def test_async_world_result_cannot_use_old_context_or_refresh_at_completion_time(self):
        from src.tasks.screen_state import WorldScreenReading, WorldScreenSource
        for stamp, seq, context, kind, phase, decision in (
            (10.20, 2, ('run',), 'world', 'airborne', 'accepted'),
            (9.70, 2, ('run',), 'world', 'airborne', 'accepted'),  # 原图仍在控制许可内，不再被第二套时钟拒绝。
            (9.64, 2, ('run',), 'world', 'airborne', 'stale_or_wrong_source'),
            (10.20, 2, ('old',), 'world', 'airborne', 'stale_or_wrong_source'),
            (10.20, 3, ('run',), 'world', 'airborne', 'stale_or_wrong_source'),
            (10.31, 2, ('run',), 'world', 'airborne', 'stale_or_wrong_source'),
            (10.20, 2, ('run',), 'unknown', 'airborne', 'not_confirmed'),
            (10.20, 2, ('run',), 'world', 'unknown', 'not_confirmed'),
            (10.20, 2, ('run',), 'bigmap', 'airborne', 'blocked'),
        ):
            with self.subTest(decision=decision,stamp=stamp,context=context,seq=seq):
                ob = object.__new__(rt.TaskObserver)
                ob.frame_seq, ob._token, ob.world_stamp = 3,('run',),9.6
                ob.valid_context = Mock(return_value=True)
                r = WorldScreenReading(WorldScreenSource(stamp,seq,100+seq,context),kind,'ok',10.28,80.)
                probe = NS(take=lambda:r,submit=Mock(),stats=dict(accepted=0,dropped=0))
                update, row = Mock(), {'frame_id':103}
                with patch.object(rt,'CLOCK',return_value=10.3):
                    if decision=='blocked':
                        with self.assertRaisesRegex(ReplayDenied,'非世界界面'):
                            ob._take_follow_world_probe(probe,10.29,phase,row,update)
                        probe.submit.assert_not_called()
                    else:
                        ob._take_follow_world_probe(probe,10.29,phase,row,update)
                self.assertEqual(row['world_ocr_result']['decision'],decision)
                if decision=='accepted':
                    update.assert_called_once_with(stamp,seq)
                    self.assertEqual(ob.world_stamp,stamp)
                else:
                    update.assert_not_called()
                    self.assertEqual(ob.world_stamp,9.6)

    def test_vertical_motion_is_one_fresh_frame_veto_not_a_heading_source(self):
        from src.autopilot.arrow import ArrowReading
        ob = object.__new__(rt.TaskObserver)
        ob.follow_outline_enabled = True
        ob._token, ob.valid_context = ('run','map','route'),lambda: True
        ob.task = NS(_patrol_units=1.)
        fix = rt.Observation(10.,(0.,0.),.1,'air',world_stamp=9.95,source='input_track_sift',
                             frame_seq=9,frame_id=104,token=ob._token)
        ob.candidate, ob.stamp = fix,fix.stamp
        ob._last_reliable_arrow = (9.,1.)
        with patch.object(rt,'CLOCK',return_value=10.04):
            ob.note_follow_vertical_motion(fix,0.,before=10.18)
        snapshot = ob._follow_motion
        ob.frame_seq, ob.world_stamp = 10,9.95
        row = {'frame_id':105,'ms':{}}
        ob.arrow = Mock()
        ob.arrow.read_frame.return_value = ArrowReading(None,raw_heading=95.,reason='score')
        ob.arrow.read_follow_corroborated_outline.return_value = ArrowReading(2.,sigma_deg=10.,
                                                                             source='follow_motion_corroborated_outline')
        with patch.object(rt,'CLOCK',return_value=10.11):
            ref = ob._motion_reference(snapshot,10.09,(.8,0.),row)
            self.assertEqual(ref['frame_seq'],9)
            self.assertIsNone(ob._motion_reference(snapshot,10.09,(-1.,0.),row))
            self.assertIsNone(ob._motion_reference(snapshot,10.09,(.8,0.),{'frame_id':104}))
            self.assertEqual(ob._heading(None,10.09,row,required=True,follow_core=True,motion=ref),2.)
            self.assertEqual(row['heading_sigma'],10.)
            ob.arrow.read_follow_corroborated_outline.return_value = ArrowReading(182.,sigma_deg=10.)
            self.assertIsNone(ob._heading(None,10.09,{'ms':{}},required=True,follow_core=True,motion=ref))
            ob.frame_seq += 1
            self.assertIsNone(ob._motion_reference(snapshot,10.09,(.8,0.),row))
        with patch.object(rt,'CLOCK',return_value=10.19):
            self.assertIsNone(ob._heading(None,10.09,{'ms':{}},required=True,follow_core=True,motion=ref))
        self.assertEqual(ob._last_reliable_arrow,(9.,1.))

    def test_follow_keeps_actual_heading_rejection_for_failure_debug(self):
        import numpy as np
        from src.tasks.input_track_policy import RECORDED_DEFAULT
        bad = np.zeros((1080,1920,3),np.uint8)
        good = np.full_like(bad,1)
        captured = [(bad,10.),(good,10.05)]
        clock, recorded = [10.],[]

        class Task:
            def metadata_for_frame(self, frame):
                return NS(sequence=62,timestamp=10.) if frame is bad else NS(sequence=63,timestamp=10.05)

            def _patrol_remember_heading_failure(self, frame, **details):
                recorded.append((frame,details))

        ob = object.__new__(rt.TaskObserver)
        ob.task, ob.display, ob.diagnostics = Task(),NS(latest=None),dict(samples=0,max_ms={})
        ob.task._patrol_budget = lambda: None
        ob.task._first_fresh_frames = lambda **_: iter([captured.pop(0)])
        ob.prior, ob.world_stamp, ob.stamp = (0.,0.),9.9,9.98
        ob.frame_seq, ob.hud, ob.bbox, ob.policy = 1,None,None,RECORDED_DEFAULT
        ob.matcher = NS(locate=lambda f,t,**_:NS(accepted=True,backend='sift',position=(1.,2.),
                                               captured_at=t,sigma=.1,to_dict=lambda:{}))
        ob.arrow = NS(read_frame=lambda f:NS(accepted=f is good,heading=110.,sigma_deg=3.,
            raw_heading=110.,reason='score' if f is bad else '',to_dict=lambda:{'reason':'score' if f is bad else ''}))
        with (patch.object(rt,'CLOCK',side_effect=lambda:clock[0]),
              patch('src.image.world_frame_guard.check_world_hud',return_value=NS(accepted=True,reason='',to_dict=lambda:{})),
              patch('src.image.flight_pixel_detector.detect_flight_pixels',return_value=NS(status='airborne'))):
            self.assertIsNone(ob.observe_follow(Mock()).heading)
            clock[0] = 10.06
            self.assertEqual(ob.observe_follow(Mock()).heading,110.)
        [(frame, details)] = recorded
        self.assertIs(frame,bad)
        self.assertEqual((details['captured_at'],details['frame_id'],details['details']['reason']),(10.,62,'score'))

    def test_idle_diagnostics_distinguish_existing_keys_and_focus(self):
        io=object.__new__(rt.ForegroundIO);io.window=(1,2);io.source=Mock();io.io=NS(_pressed_keys=set());io.allowed=lambda:True
        io.source.foreground.return_value=None
        with self.assertRaisesRegex(ReplayDenied,'失焦'):io.idle()
        io.source.foreground.return_value=io.window;io.source.keys.return_value={'W'}
        with self.assertRaisesRegex(ReplayDenied,'已有按键.*W'):io.idle()

    def test_deadline_not_reported_as_loss_of_focus_and_reading_retained(self):
        p=recorded(); start=time.perf_counter(); gate={}
        def slow(**_):
            time.sleep(.04); return rt.Observation(start,(0.,0.),1.,'air',9.)
        with self.assertRaisesRegex(ReplayDenied,'证据超时'):
            rt.origin_frame(NS(observe=slow),NS(idle=lambda:True),start+.02,plan=p,units=1.,diagnostics=gate)
        self.assertEqual(gate['last_reading']['xy'],[0.,0.]);self.assertGreater(gate['sample_ms'],20.)
