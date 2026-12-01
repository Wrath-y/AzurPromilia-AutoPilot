"""G49 实机问题修复：今日已访问连续写入、跨图切换动画、203 直出传送面板、起飞升降归航线。

离线替身，不连游戏、不发真实输入。
"""
from __future__ import annotations

from datetime import date
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.map.daily_patrol import DailyPatrolStore, PatrolPoint
from src.map.geometry import Point
from src.tasks.onetime import special_kibo_scan_task as task_module
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
from src.tasks.screen_state import ADVENTURE_MAP, WORLD_MAP, ScreenState
from tools.camera_navigation_sim import fixture, short_route


class RecordInferredPathTests(unittest.TestCase):
    def store(self, root):
        return DailyPatrolStore(Path(root) / 'daily_patrol.json',
                                date_provider=lambda: date(2026, 10, 30), radius_units=10.)

    def test_polyline_visits_corridor_with_two_point_evidence(self):
        points = [PatrolPoint('near-a', (5., 3.)), PatrolPoint('near-b', (20., 18.)),
                  PatrolPoint('far', (50., 50.))]
        with tempfile.TemporaryDirectory() as root:
            store = self.store(root)
            ids = store.record_inferred_path('felis', points, [(0., 0.), (20., 0.), (20., 30.)],
                                             uncertainty_units=2., evidence_id='s:camera_path:1')
            self.assertEqual(sorted(ids), ['near-a', 'near-b'])
            confirmed = store.snapshot('felis')['confirmed']
            self.assertEqual(confirmed['near-a']['path'], [[0., 0.], [20., 0.]])
            self.assertEqual(confirmed['near-b']['path'], [[20., 0.], [20., 30.]])
            self.assertTrue(all(len(v['path']) == 2 for v in confirmed.values()),
                            '证据必须是两点段，校验器拒绝更长折线')
            self.assertEqual(confirmed['near-a']['kind'], 'bounded_inferred_segment')

    def test_full_coverage_band_visits_and_existing_evidence_is_kept(self):
        # G54：确认宽度 = 整条实际覆盖带（半径），误差不再收窄。
        points = [PatrolPoint('edge', (10., 7.)), PatrolPoint('line', (10., 0.5)),
                  PatrolPoint('outside', (10., 10.5))]
        with tempfile.TemporaryDirectory() as root:
            store = self.store(root)
            ids = store.record_inferred_path('felis', points, [(0., 0.), (20., 0.)],
                                             uncertainty_units=5., evidence_id='s:first')
            self.assertEqual(sorted(ids), ['edge', 'line'], '覆盖带内都算访问，误差只记录')
            self.assertEqual(store.snapshot('felis')['confirmed']['edge']['uncertainty_units'], 5.)
            again = store.record_inferred_path('felis', points, [(0., 0.), (20., 0.)],
                                               uncertainty_units=0., evidence_id='s:second')
            self.assertEqual(again, [])
            self.assertEqual(store.snapshot('felis')['confirmed']['line']['evidence_id'], 's:first')

    def test_nothing_new_does_not_write_file(self):
        with tempfile.TemporaryDirectory() as root:
            store = self.store(root)
            ids = store.record_inferred_path('felis', [PatrolPoint('far', (90., 90.))],
                                             [(0., 0.), (5., 0.)], uncertainty_units=0.,
                                             evidence_id='s:x')
            self.assertEqual(ids, [])
            self.assertFalse((Path(root) / 'daily_patrol.json').exists())
            self.assertEqual(store.record_inferred_path('felis', [], [(0., 0.)],
                                                        uncertainty_units=0., evidence_id='s:y'), [])

    def test_task_adapter_updates_confirmed_visits_and_swallows_store_errors(self):
        store = Mock()
        store.record_inferred_path.return_value = ['b', 'a']
        task = SimpleNamespace(_patrol_store=store, _patrol_map_id='felis',
                               _patrol_catalog=SimpleNamespace(points=['p']), _wasd_session='sess',
                               _first_report={'confirmed_visits': ['a', 'z']}, log_info=Mock())
        ids = SpecialKiboScanTask._record_path_visits(task, [Point(0., 0.), Point(1., 1.)], 3., 'camera_path:2')
        self.assertEqual(ids, ['b', 'a'])
        self.assertEqual(task._first_report['confirmed_visits'], ['a', 'b', 'z'])
        kwargs = store.record_inferred_path.call_args.kwargs
        self.assertEqual(kwargs['evidence_id'], 'sess:camera_path:2')
        store.record_inferred_path.side_effect = OSError('disk')
        self.assertEqual(SpecialKiboScanTask._record_path_visits(task, [Point(0., 0.), Point(1., 1.)], 0., 'x'), [])
        self.assertIn('skipped', task.log_info.call_args.args[0])


class CameraPathVisitTests(unittest.TestCase):
    def test_cruise_flushes_continuous_polyline_not_only_anchor_points(self):
        runner, task, _, _ = fixture(short_route((0., 220.)))
        self.assertEqual(runner.run()['status'], 'complete')
        visits = task.path_visits
        self.assertGreaterEqual(len(visits), 3, '巡航中每几秒写一次，不再只靠大地图锚点')
        self.assertTrue(all(v['label'].startswith('camera_path:') for v in visits))
        for v in visits:
            self.assertGreaterEqual(len(v['path']), 2)
            steps = [Point(*a).distance_to(Point(*b)) for a, b in zip(v['path'], v['path'][1:])]
            self.assertLess(max(steps), 15., '段内不能含重锚跳变')
        linked = sum(1 for prev, nxt in zip(visits, visits[1:]) if nxt['path'][0] == prev['path'][-1])
        self.assertGreaterEqual(linked, 1, '相邻刷写首尾相接，走廊不断档')

    def test_anchor_break_does_not_join_jump(self):
        runner, task, _, _ = fixture()
        runner._visit_path = [Point(0., 0.), Point(0., 4.)]
        runner._flush_visits(break_line=True)
        self.assertEqual(runner._visit_path, [])
        self.assertEqual(task.path_visits[-1]['path'], [(0., 0.), (0., 4.)])
        runner._visit_path = [Point(0., 4.), Point(0., 8.)]
        runner._flush_visits(5.)
        self.assertEqual(runner._visit_path, [Point(0., 8.)], '普通刷写保留末点续接')
        self.assertEqual(runner._visit_flushed_at, 5.)

    def test_recorded_ids_emit_report_event(self):
        runner, task, _, _ = fixture()
        task._record_path_visits = lambda path, uncertainty, label: ['p1', 'p2']
        runner._visit_path = [Point(0., 0.), Point(0., 4.)]
        runner._flush_visits(1.)
        event = runner.camera_report['events'][-1]
        self.assertEqual((event['event'], event['visited'], event['points']), ('path_visits', 2, 2))


class FakeClock:
    def __init__(self):
        self.now = 100.

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def map_switch_task(screens, clock, *, target='新芽山谷'):
    """``screens``：依次返回的 (is_bigmap, level, banner)。"""
    queue = list(screens)
    frame = np.zeros((108, 192, 3), np.uint8)

    def classify(frame, force=False):
        is_bigmap, level, banner = queue.pop(0) if len(queue) > 1 else queue[0]
        return ScreenState('bigmap' if is_bigmap else 'world', level, banner, (), 'ocr')

    task = SimpleNamespace(
        _patrol_target_map_name=lambda: target, _patrol_budget=lambda: None,
        _first_fresh_frame=lambda: (frame, clock.now), _screen=SimpleNamespace(clear=lambda: None),
        _classify_screen=classify, _ocr_boxes=Mock(return_value=[]),
        _patrol_load_adventure_landmarks=Mock(return_value={
            '新芽山谷': frozenset({'风障山坞'}), '弗利斯城邦': frozenset({'融冬飞瀑'})}),
        log_info=Mock(), sleep=clock.sleep, _open_bigmap=Mock(return_value=True),
        _patrol_click_world_map_button=Mock(), _patrol_open_target_adventure_map=Mock(return_value=True))
    task._patrol_read_map_identity = lambda frame, state: SpecialKiboScanTask._patrol_read_map_identity(task, frame, state)
    return task


class AdventureMapSwitchTests(unittest.TestCase):
    def run_switch(self, screens):
        clock = FakeClock()
        task = map_switch_task(screens, clock)
        with patch.object(task_module.time, 'perf_counter', clock.perf_counter):
            result = SpecialKiboScanTask._patrol_ensure_target_adventure_map(task)
        return result, task

    def test_zoom_animation_after_region_click_waits_instead_of_pressing_m(self):
        # 实机 2026-10-30：弗利斯 → 世界地图 → 点新芽山谷 → 缩放动画期间读不出层级 → 旧逻辑按 M 关图。
        result, task = self.run_switch([
            (True, ADVENTURE_MAP, '弗利斯城邦'), (True, WORLD_MAP, ''),
            (False, None, ''), (True, None, ''), (False, None, ''),
            (True, ADVENTURE_MAP, '弗利斯城邦'), (True, ADVENTURE_MAP, '新芽山谷')])
        self.assertTrue(result)
        task._open_bigmap.assert_not_called()
        task._patrol_click_world_map_button.assert_called_once()
        task._patrol_open_target_adventure_map.assert_called_once()

    def test_after_settle_window_missing_bigmap_still_presses_m(self):
        result, task = self.run_switch([(False, None, ''), (True, ADVENTURE_MAP, '新芽山谷')])
        self.assertTrue(result)
        task._open_bigmap.assert_called_once()

    def test_both_maps_can_be_confirmed_by_their_own_ground_landmark(self):
        for target, label in (('新芽山谷', '风障山坞'), ('弗利斯城邦', '融冬飞瀑')):
            with self.subTest(target=target):
                task = map_switch_task([(True, ADVENTURE_MAP, '')], FakeClock(), target=target)
                task._ocr_boxes.return_value = [SimpleNamespace(name=label, confidence=.99)]
                self.assertTrue(SpecialKiboScanTask._patrol_ensure_target_adventure_map(task))
                task._ocr_boxes.assert_called_once()
                task._patrol_click_world_map_button.assert_not_called()
                task._patrol_open_target_adventure_map.assert_not_called()
                self.assertIn(f'ground_landmark: {label}', task.log_info.call_args.args[0])

    def test_unrelated_text_never_triggers_switch_or_acceptance(self):
        task = map_switch_task([(True, ADVENTURE_MAP, '')], FakeClock())
        task._ocr_boxes.return_value = [SimpleNamespace(name='巨刺凶鸟', confidence=.99)]
        with self.assertRaises(task_module.NavigationError):
            SpecialKiboScanTask._patrol_ensure_target_adventure_map(task)
        self.assertEqual(task._ocr_boxes.call_count, 3)
        task._patrol_click_world_map_button.assert_not_called()
        task._patrol_open_target_adventure_map.assert_not_called()

    def test_stuck_off_bigmap_still_fails_after_attempts(self):
        clock = FakeClock()
        task = map_switch_task([(False, None, '')], clock)
        with patch.object(task_module.time, 'perf_counter', clock.perf_counter), \
             self.assertRaises(task_module.NavigationError):
            SpecialKiboScanTask._patrol_ensure_target_adventure_map(task)
        self.assertEqual(task._open_bigmap.call_count, 3)


BUTTON = SimpleNamespace(name='传送', x=1620, y=980, width=80, height=40)


def city_tp_task(root, *, direct):
    """203 星脉节点点选后：``direct`` 为用户隐藏了重叠图标、直接弹传送面板。"""
    lang = SimpleNamespace(patrol=SimpleNamespace(teleport_button=object(), custom_marker_panel=object()))
    state = {'city_clicked': False}

    def ocr(x, y, to_x, to_y, match=None, frame=None):
        if match is lang.patrol.custom_marker_panel:
            return []
        panel_open = direct or state['city_clicked']
        if match is lang.patrol.teleport_button:
            return [BUTTON] if panel_open else []
        if abs(x - 1120 / 1920) < 1e-9:
            return [] if direct else [SimpleNamespace(name='弗利斯城邦·星脉节点', x=1200, y=560, height=20)]
        return []

    task = SimpleNamespace(
        _patrol_budget=lambda: None, _first_out=Path(root), _patrol_tp_city_select_pending=True,
        _first_fresh_frame=lambda: (np.zeros((1080, 1920, 3), np.uint8), task_module.time.perf_counter()),
        sleep=lambda s: None, ocr=ocr, lang=lang, log_info=Mock(), _flight=SimpleNamespace(hold=Mock()),
        _first_report={'teleport': {}},
        _patrol_map_input=Mock(side_effect=lambda *a, **k: state.update(city_clicked=True)))
    task._teleport_button_boxes = lambda frame: SpecialKiboScanTask._teleport_button_boxes(task, frame)
    return task


class FelisCityTeleportTests(unittest.TestCase):
    def press(self, *, direct):
        with tempfile.TemporaryDirectory() as root, patch.object(task_module.cv2, 'imwrite', return_value=True):
            task = city_tp_task(root, direct=direct)
            return SpecialKiboScanTask._patrol_teleport_button(task), task

    def test_direct_panel_clicks_teleport_without_option_select(self):
        result, task = self.press(direct=True)
        self.assertEqual(result, (1660, 1000))
        task._patrol_map_input.assert_not_called()
        task._flight.hold.assert_not_called()
        self.assertEqual(task._first_report['teleport']['city_select'], {'attempted': False, 'panel_direct': True})
        self.assertFalse(task._patrol_tp_city_select_pending)

    def test_option_list_still_selects_city_then_teleports(self):
        result, task = self.press(direct=False)
        self.assertEqual(result, (1660, 1000))
        task._patrol_map_input.assert_called_once_with(1285, 570, allow_panel=True)
        self.assertTrue(task._first_report['teleport']['city_select']['ocr_verified'])

    def test_fuzzy_button_text_with_fullwidth_space(self):
        spaced = SimpleNamespace(name='传　送', x=1, y=1, width=1, height=1)
        task = SimpleNamespace(ocr=lambda **kw: [] if 'match' in kw else [spaced],
                               lang=SimpleNamespace(patrol=SimpleNamespace(teleport_button=object())))
        self.assertEqual(SpecialKiboScanTask._teleport_button_boxes(task, None), [spaced])


class TakeoffAltitudeTests(unittest.TestCase):
    def flight_task(self):
        flight = SimpleNamespace(takeoff=Mock(return_value=True), ascend=Mock(return_value=True),
                                 hold=Mock(return_value=True), release_all=Mock(),
                                 ascend_key='space', descend_key='ctrl')
        return SimpleNamespace(_flight=flight, config={}, _first_report={}, _patrol_world_guard=None,
                               _patrol_flight_state=lambda stage: stage == 'after_takeoff')

    def test_route_takeoff_does_not_climb_and_station_plan_keeps_seven_seconds(self):
        task = self.flight_task()
        SpecialKiboScanTask._patrol_takeoff(task)
        task._flight.takeoff.assert_called_once()
        task._flight.ascend.assert_not_called()
        SpecialKiboScanTask._patrol_takeoff(task, task_module.STATION_PLAN_ASCENT_SECONDS)
        self.assertEqual(task._flight.ascend.call_args.args[0], 7.)

    def altitude(self, *, brake):
        task = self.flight_task()
        task.__dict__.update(_patrol_budget=lambda: None, _patrol_flight_state=lambda stage: True,
                             _patrol_altitude_done=set(), _patrol_active_route_id='201', _first_report={},
                             log_info=Mock(), _special_flush=lambda: None)
        entry = {'point_id': 'w0', 'altitude_seconds': 7.}
        SpecialKiboScanTask._patrol_waypoint_altitude(task, entry, 0, Point(1., 2.), brake=brake)
        return task

    def test_departure_altitude_skips_inertia_brake(self):
        task = self.altitude(brake=False)
        self.assertEqual([c.args[:2] for c in task._flight.hold.call_args_list], [('space', 7.)])
        self.assertEqual(task._first_report['altitude_actions'][0]['status'], 'completed')
        self.assertEqual(task._patrol_altitude_done, {0})

    def test_midroute_altitude_keeps_brake(self):
        task = self.altitude(brake=True)
        self.assertEqual([c.args[:2] for c in task._flight.hold.call_args_list], [('ctrl', .08), ('space', 7.)])


if __name__ == '__main__':
    unittest.main()
