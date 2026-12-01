"""v19 合成时钟、前台与原始包替身；绝不创建原生窗口或输入设备。"""
import ctypes as C
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from skibo.recording import RecordingService, _Session
from skibo.recording_observer import ForegroundSource, Observation
from skibo.recording_relative import RelativeMouse, RelativeUnavailable, _Packet
from skibo.recording_trace import Trace
from src.map.input_track import input_track_replay_issues, validate_input_track
from src.map.map_data import WorldMap
from src.map.patrol_routes import list_routes, parse_route_document, save_route, validate_route
from viewer.data import ViewerData, read_planned_routes


WORLD = WorldMap('forest', [(-100.,-100.),(100.,-100.),(100.,100.),(-100.,100.)])


def fixture():
    tr = Trace('forest','长按空格',100., reference_speed=907, ground_reference_speed=0)
    tr.frame(101., (2.,1.), None, None, anchor=True)
    for i in range(61):
        t = 110.+i/50
        tr.frame(t, (2.+i/100, 1.), 4.5678, 'ground' if i<32 else 'airborne')
        keys = set()
        if 3 <= i < 44: keys.add('Space')
        if 36 <= i < 48: keys.add('Shift')
        if 33 <= i < 51: keys.add('W')
        if 37 <= i < 40: keys.add('D')
        tr.keys(t,keys)
        tr.turns([(t-.00321, -73, 18)] if i==54 else [])
    tr.finish(120.)
    return tr


class InputTrackTests(unittest.TestCase):
    def test_anchor_wait_single_clock_precision_and_initial_climb(self):
        tr = fixture()
        route = tr.full_draft(WORLD,100)['route']; track=route['input_track']
        self.assertEqual(input_track_replay_issues(track), [])
        self.assertEqual((track['duration'], track['samples'][0]['t'], track['samples'][-1]['t']),
                         (111.2-110., 0., 111.2-110.))
        self.assertEqual(len(track['samples']),61)
        self.assertEqual(track['samples'][0]['phase'], 'ground')
        self.assertEqual(track['turns'],[dict(t=(111.08-.00321)-110.,dx=-73,dy=18,segment=1)])
        self.assertEqual(track['turn_source'], 'raw_relative')
        self.assertIsNone(track['ground_reference_speed'])
        self.assertEqual(track['reference_speed'],907)
        self.assertEqual([(a['key'],a['phase']) for a in track['intervals']],
                         [('Space','takeoff'),('Space','air'),('W','air'),('Shift','air'),('D','air')])
        w, = [a for a in track['intervals'] if a['key']=='W']
        self.assertEqual((w['start'], w['end']), (110.+33/50-110.,110.+51/50-110.))
        self.assertTrue(all('track_t' in p and not p['altitude_seconds'] and not p.get('sprint_intervals')
                            for p in route['waypoints']))
        self.assertEqual(track, tr.full_draft(WORLD,0)['route']['input_track'])

    def test_double_tap_phase_interruption_and_ground_reference(self):
        tr=Trace('m','双击空格',0.,reference_speed=907)
        for i in range(61):
            t=i/50
            tr.frame(t,(i/10,0),30.,'ground' if i<20 else 'airborne')
            keys={'Space'} if i in (5,6) or 14<=i<30 else set()
            if 3<=i<8: keys.add('W')
            tr.keys(t,keys); tr.turns(())
        tr.finish(1.3)
        track=tr.full_draft(WORLD)['route']['input_track']
        self.assertEqual([a['phase'] for a in track['intervals'] if a['key']=='Space'],['takeoff','takeoff','air'])
        self.assertEqual(track['issues'], [])
        track['ground_reference_speed']=500; track['issues']=[]
        self.assertEqual(input_track_replay_issues(track),[])
        for bad in (True,-1,float('nan'),10000):
            with self.assertRaises(ValueError): Trace('m','双击空格',0,ground_reference_speed=bad)

    def test_record_to_compile_takeoff_then_landing_with_held_ctrl_tail(self):
        from src.map.input_timeline import compile_timeline
        for ctrl_end in (None, 51, 56, 76):
            tr = Trace('m','长按空格',0.,reference_speed=907,ground_reference_speed=400)
            for i in range(81):
                t=i/50
                tr.frame(t,(t*10,0),11.,'airborne' if 30<=i<52 else 'ground')
                keys=set()
                if 3<=i<33: keys.add('Space')
                if ctrl_end and 44<=i<ctrl_end: keys.add('Ctrl')
                if 61<=i<80: keys.add('W')
                tr.keys(t,keys); tr.turns(())
            tr.finish(2.)
            route=tr.full_draft(WORLD)['route']; track=route['input_track']
            if ctrl_end in (None,76):
                self.assertTrue(input_track_replay_issues(track)); continue
            ctrl, = [a for a in track['intervals'] if a['key']=='Ctrl']
            self.assertEqual((ctrl['phase'],ctrl['start'],ctrl['end']),('landing',44/50,ctrl_end/50))
            self.assertFalse(track['issues'])
            plan=compile_timeline(track,route['waypoints'],air_speed=907,ground_speed=400)
            self.assertEqual([(e.kind,e.at) for e in plan.edges if e.value=='Ctrl'],
                             [('down',44/50),('up',ctrl_end/50)])

    def test_segment_gaps_and_unconfirmed_tail_never_form_a_clean_track(self):
        tr=Trace('m','长按空格',0.,reference_speed=907)
        for t in (1.,1.1,1.2):
            tr.frame(t,(t,0),None,'airborne'); tr.keys(t,{'W'} if t>1. else set()); tr.turns(())
        tr.gap('失焦'); tr.frame(2.,(15,0),None,None,anchor=True)
        tr.frame(5.,(15,0),None,'ground'); tr.frame(5.1,(20,0),None,'ground'); tr.finish(6.)
        route=tr.full_draft(WORLD)['route']; track=route['input_track']
        self.assertEqual([s['segment'] for s in track['samples']], [1,1,1,2,2])
        self.assertTrue(any(p.get('recording_gap_before') for p in route['waypoints']))
        self.assertTrue(any('缺口' in s for s in track['issues']))
        self.assertTrue(any('松开' in s for s in track['issues']))
        self.assertEqual(tr.draft(2,WORLD)['route']['input_track']['turn_source'],'unavailable')
        tr2=fixture(); tr2.raw_seen.clear(); tr2.raw_turns.clear()
        self.assertTrue(input_track_replay_issues(tr2.full_draft(WORLD)['route']['input_track']))
        self.assertTrue(input_track_replay_issues(None))

    def test_schema_rejects_unknown_unbounded_unordered_and_conflicting_actions(self):
        route=fixture().full_draft(WORLD)['route']; track=route['input_track']
        for path, v in ((('version',),True),(('duration',),float('nan')),(('reference_speed',),10**1000),
                        (('samples',0,'segment'),True),(('samples',1,'t'),0.),(('samples',0,'x'),float('inf')),
                        (('samples',0,'extra'),2),(('turns',0,'dx'),1.5),(('turns',0,'segment'),2),
                        (('intervals',0,'end'),1e10),(('intervals',0,'key'),'T'),(('intervals',0,'phase'),'jump'),
                        (('intervals',1,'id'),track['intervals'][0]['id']),(('issues',),['x'*161]),
                        (('turn_source',),'unavailable'),(('turns',),[{}]*32769)):
            with self.subTest(path=path), self.assertRaises(ValueError):
                trial=deepcopy(track); target=trial
                for k in path[:-1]: target=target[k]
                target[path[-1]]=v; validate_input_track(trial)
        for patch_ in ({'track_t':.12345},{'track_t':True},{'altitude_seconds':.1},{'landing_seconds':1}):
            trial=deepcopy(route); trial['waypoints'][0].update(patch_)
            with self.assertRaises(ValueError): validate_route(trial)
        trial=deepcopy(route); trial['waypoints'][1]['track_t']=trial['waypoints'][0]['track_t']
        with self.assertRaises(ValueError): validate_route(trial)

    def test_explicit_save_import_copy_history_and_no_old_line_fabrication(self):
        route=fixture().full_draft(WORLD)['route']; pristine=deepcopy(route)
        with TemporaryDirectory() as tmp:
            store=Path(tmp)/'routes.json'; save_route(WORLD,route,path=store)
            again=list_routes(WORLD,store)['routes'][0]; again.pop('is_default')
            self.assertEqual(again,pristine)
            self.assertEqual(parse_route_document(dict(schema_version=1,map_id='m',route=again),'m',WORLD),pristine)
            grp=read_planned_routes({'planned_routes':[route]}, [], 'm')['planned_routes'][0]
            copied=ViewerData._fresh_route_draft(NS(maps={'m':WORLD}), 'm', grp,'new')
            self.assertEqual(copied['input_track'],pristine['input_track']); self.assertNotEqual(copied['id'],route['id'])
            copied['input_track']['turns'].clear(); self.assertEqual(route,pristine)
            route['waypoints']=route['waypoints'][::len(route['waypoints'])-1]
            save_route(WORLD,route,path=store); self.assertEqual(list_routes(WORLD,store)['routes'][0]['input_track'],pristine['input_track'])
            legacy=dict(id=route['id'],waypoints=[dict(id='a',x=0,y=0),dict(id='b',x=1,y=1)])
            old=store.read_bytes()
            with self.assertRaisesRegex(ValueError,'原始输入轨不可改写'): save_route(WORLD,legacy,path=store)
            self.assertEqual(old,store.read_bytes()); self.assertNotIn('input_track',validate_route(legacy).to_dict())
            grp=read_planned_routes({'planned_routes':[legacy]},[pristine],'m')['planned_routes'][0]
            self.assertNotIn('input_track',grp)

    def test_relative_adapter_privacy_brackets_and_cleanup_with_mocks(self):
        source=object.__new__(ForegroundSource); source.mouse=None; source.mouse_unavailable=False
        win=(1,2); source.foreground=Mock(return_value=None)
        with patch('skibo.recording_relative.RelativeMouse') as factory:
            self.assertEqual(source.relative(win,0,1),(False,None)); factory.assert_not_called()
            source.foreground.return_value=win
            factory.return_value.poll.return_value=[(.98,3,-5)]
            self.assertEqual(source.relative(win,0,1),(True,[(.98,3,-5)]))
            source.foreground.side_effect=[win,None]
            self.assertFalse(source.relative(win,0,1)[0]); source.pause_relative()
            factory.return_value.close.assert_called_once(); source.foreground.side_effect=None
            factory.side_effect=RelativeUnavailable(); self.assertEqual(source.relative(win,1,2),(True,None))
            self.assertTrue(source.mouse_unavailable); self.assertIsNone(source.mouse)

    def test_raw_packet_ignores_buttons_and_refuses_absolute_and_foreign(self):
        m=object.__new__(RelativeMouse); m.hwnd=7; m.epoch_clock=5.; m.epoch_tick=1000; m.focus_generation=0; m.last_delta=None
        m.default=Mock(); m.data=Mock(); flags=0; dx, dy = -19, 4
        def read(_lp,_mode,buf,_size,_header):
            p=buf._obj; p.header.kind=0; p.mouse.flags=flags; p.mouse.dx=dx; p.mouse.dy=dy
            p.mouse._unused[2] = 1  # RI_MOUSE_LEFT_BUTTON_DOWN；HUD 点击而无相对位移不进入轨迹。
            return C.sizeof(_Packet)
        m.data.side_effect=read
        def queue():
            msgs=iter([True,False]); m.peek=lambda msg,*args: (setattr(msg._obj,'time',1012) or next(msgs))
        queue(); self.assertEqual(m.poll(4.9,5.03,lambda:True),[(5.012,-19,4)])
        dx, dy = 0, 0
        queue(); self.assertEqual(m.poll(4.9,5.03,lambda:True), [])
        flags=1; queue()
        with self.assertRaises(RelativeUnavailable): m.poll(4.9,5.03,lambda:True)
        m.data.reset_mock(); queue(); self.assertIsNone(m.poll(4.9,5.03,lambda:False)); m.data.assert_not_called()
        m.last_delta=20; queue(); self.assertIsNone(m.poll(4.9,5.03,lambda:True)); m.data.assert_not_called()

    def test_late_packet_same_binding_and_focus_loss_after_confirmed_release(self):
        service=RecordingService(object()); s=_Session('m','长按空格',WORLD, reference_speed=907)
        s.trace.origin=0.; win=(1,2); s.window=win
        source=Mock(); source.foreground.return_value=win
        source.keys.side_effect=[set(),{'W'},set(),set()]
        source.relative.side_effect=[(True,[]),(True,[]),(True,[(1.038,-2,9)]),(True,[])]
        with patch('skibo.recording.time.perf_counter') as clock:
            def frame(t):
                clock.return_value=t+.001
                service._publish(s,t,Observation(position=(10*t,0.),flight='airborne',heading=90.))
            def sample(t):
                clock.return_value=t
                service._sample(s,source)
            frame(1.); sample(1.005); frame(1.01); frame(1.02); sample(1.03); frame(1.04)
            # 原始消息 1.038 早于已发布的视觉 1.04，但仍在已验证连续段内。
            sample(1.055); frame(1.08); sample(1.09)
            source.foreground.return_value=None; sample(1.10); service._finish(s)
        track=s.trace.full_draft(WORLD)['route']['input_track']
        self.assertEqual(track['turns'],[dict(t=1.038-1.,dx=-2,dy=9,segment=1)])
        self.assertFalse(track['issues']); self.assertEqual(track['duration'],1.08-1.)
        self.assertEqual([c.args[1] for c in source.relative.call_args_list], [1.]*4)
        self.assertTrue(all(a['segment']==1 for a in track['intervals']))

    def test_speculative_menu_or_stopped_samples_never_enter_track(self):
        s=_Session('forest','长按空格',WORLD); s.trace.origin=0.; s.window=(1,2)
        source=Mock(); source.foreground.return_value=s.window; source.keys.return_value={'W'}
        source.relative.return_value=(True,[(1.04,7,-6)])
        with patch('skibo.recording.time.perf_counter',return_value=1.05):
            RecordingService._publish(s,1.,Observation(position=(1.,1.),flight='airborne'))
            service=RecordingService(object()); service._sample(s,source)
            self.assertFalse(s.trace.raw_turns); self.assertTrue(s.turn_queue)
            RecordingService._publish(s,1.05,Observation('菜单'))
            self.assertFalse(s.trace.raw_turns); self.assertFalse(s.turn_queue)
            service._sample(s,source); self.assertEqual(source.relative.call_count,1)
            service._finish(s)
        self.assertTrue(s.trace.segment_issues[1]); self.assertFalse(s.trace.intervals)


if __name__=='__main__':
    unittest.main()
