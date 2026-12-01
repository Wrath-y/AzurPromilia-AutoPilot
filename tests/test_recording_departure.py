"""录制短号、准备步骤与最近目录出发点；只使用合成观测及内存地图。"""
from copy import deepcopy
from pathlib import Path
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from skibo.recording import RecordingService, _Session
from skibo.recording_observer import ForegroundSource, Observation, VisualObserver
from skibo.recording_trace import Trace
from src.map.input_origin import track_origin
from src.map.patrol_routes import plan_authored_departure, validate_route


def world():
    return NS(name='合成地图', source_path=Path('sprout_valley.json'),
              boundary=[(-100,-100),(100,-100),(100,100),(-100,100)], holes=[],
              teleports=[dict(x=10.,y=0.,name='最近TP'), dict(x=55.,y=0.,name='较远TP')], bosses=[])


def trace():
    result=Trace('sprout_valley','长按空格',0.)
    for i in range(40):
        stamp=i*.1
        result.frame(stamp, (2.,3.) if i < 5 else (2+(i-4)*1.,3.), 0., 'airborne')
        result.keys(stamp, {'W'} if 5 <= i < 34 else set())
        result.turns(())
    result.finish(4.)
    return result


class RecordingDepartureTests(unittest.TestCase):
    def test_new_id_is_allocated_once_and_default_name_matches_number(self):
        tr=trace()
        self.assertRegex(tr.route_id,r'^r-[0-9a-f]{8}$')
        identities=set()
        for smoothing in (0,50,100,50):
            draft=tr.full_draft(world(),smoothing)
            identities.add(draft['route']['id'])
            self.assertEqual(draft['route']['name'],tr.route_id)
        self.assertEqual(identities,{tr.route_id})
        self.assertNotEqual(trace().route_id,tr.route_id)
        legacy=dict(id='rec-123456789abc-all',name='旧录制',follow_mode='recorded_path',
                    waypoints=[dict(id='w1',x=0,y=0),dict(id='w2',x=1,y=1)])
        self.assertEqual(validate_route(legacy).route_id,legacy['id'])

    def test_nearest_tp_is_independent_marker_and_raw_origin_is_not_snapped(self):
        tr=trace(); before=deepcopy(tr.snapshot(4.)); w=world()
        draft=tr.full_draft(w)
        route=draft['route']; marker,first=route['waypoints'][:2]
        self.assertEqual(marker['departure_ref'],dict(map_id='sprout_valley',kind='teleport',x=10.,y=0.))
        self.assertFalse(marker['must_reach']); self.assertNotIn('track_t',marker)
        self.assertEqual((first['x'],first['y']),(2.,3.))
        origin=track_origin(route['input_track'])
        self.assertEqual((origin.x,origin.y),(2.,3.))
        self.assertEqual(tr.snapshot(4.),before)
        clean=validate_route(route,w)
        entries,target=plan_authored_departure(clean,w,3.2768)
        self.assertEqual(target['catalog_kind'],'teleport');self.assertEqual(entries[1]['x'],2.)
        self.assertEqual(route['input_track'],tr.full_draft(w,0)['route']['input_track'])

    def test_nearest_blocked_or_ambiguous_tp_is_skipped_and_unavailable_has_no_fake_marker(self):
        tr=trace(); w=world()
        # 近点目录重复不能唯一解析；下一可用目录才可成为默认出发点。
        w.teleports.insert(0,dict(w.teleports[0]))
        result=tr.full_draft(w)
        self.assertEqual(result['route']['waypoints'][0]['departure_ref']['x'],55.)
        w.teleports=[dict(x=12.,y=3.,name='穿越禁区'),dict(x=-10.,y=3.,name='安全TP')]
        w.holes=[[(6.,-2.),(8.,-2.),(8.,8.),(6.,8.)]]
        result=tr.full_draft(w)
        self.assertEqual(result['route']['waypoints'][0]['departure_ref']['x'],-10.)
        w.teleports=[]
        result=tr.full_draft(w)
        self.assertNotIn('departure_ref',result['route']['waypoints'][0])
        self.assertTrue(any('TP' in issue for issue in result['issues']))

    def test_map_shortcuts_never_enter_input_track_and_hooks_wait_for_world_fix(self):
        source=object.__new__(ForegroundSource)
        source.gui=NS(GetForegroundWindow=lambda:11)
        source.foreground=Mock(return_value=(11,22))
        source.key_state=Mock(side_effect=lambda vk:0x8000 if vk in (0x4d,0x1b) else 0)
        self.assertEqual(source.keys((11,22)),set())
        self.assertFalse({0x4d,0x1b}&{call.args[0] for call in source.key_state.call_args_list})
        source.pause_relative=Mock(); source.relative=Mock(side_effect=AssertionError('大地图时不能挂relative'))
        source.keys=Mock(side_effect=AssertionError('没有world fix不能读键'))
        service=RecordingService(object());session=_Session('sprout_valley','长按空格',world())
        service._sample(session,source)
        self.assertEqual(session.window,(11,22));source.keys.assert_not_called();source.relative.assert_not_called()
        stamp=time.perf_counter()
        RecordingService._publish(session,stamp,Observation(position=(10,0),anchor=True,substep='close_map'))
        self.assertFalse(session.trace.points)
        service._sample(session,source)
        source.keys.assert_not_called();source.relative.assert_not_called()
        self.assertFalse(session.trace.intervals);self.assertFalse(session.trace.raw_turns)

    def test_guide_follows_visual_steps_and_existing_stable_origin_gate(self):
        w=world(); session=_Session('sprout_valley','长按空格',w)
        tr=session.trace; tr.origin=time.perf_counter()-5
        observed=NS(kind='world')
        observer=VisualObserver(lambda frame:observed,'合成地图',
            NS(solve_affine=lambda frame:object(),px_to_world=lambda *args:(2.,3.)),
            lambda frame:NS(verified=False,pixel=None), NS(locate=Mock()),
            NS(read_frame=Mock()),lambda frame:NS(status='airborne'),lambda *args:True)
        guide=lambda t:session.guide(tr.origin+t)
        publish=lambda t,r:RecordingService._publish(session,tr.origin+t,r)
        self.assertEqual(guide(0)['substep'],'focus_window')
        publish(0,observer.observe(object(),tr.origin))
        self.assertEqual(guide(.01)['substep'],'open_map')
        observed.kind='bigmap';observed.map_level='adventure_map';observed.map_name='合成地图'
        publish(.1,observer.observe(object(),tr.origin+.1))
        self.assertEqual(guide(.11)['substep'],'expose_arrow')
        observer.marker=lambda frame:NS(verified=True,pixel=(20,30))
        publish(.2,observer.observe(object(),tr.origin+.2))
        self.assertEqual(guide(.21)['substep'],'close_map')
        pose=Observation(position=(2,3),heading=0,flight='airborne')
        publish(.3,pose)
        self.assertEqual(guide(.31)['substep'],'wait_still')
        self.assertIsNone(tr.origin_window.origin)
        for t in (.4,.5,.6):
            session.pending.append((tr.origin+t-.02,set(),True));publish(t,pose)
        self.assertEqual(guide(.61)['phase'],'ready')
        self.assertEqual(guide(.61)['substep'],'ready')
        session.pending.append((tr.origin+.64,{'W'},True));publish(.7,pose)
        self.assertEqual(guide(.71)['phase'],'recording')
        self.assertEqual(guide(.71)['text'],'正在录制')
        self.assertFalse(tr.early_control)
