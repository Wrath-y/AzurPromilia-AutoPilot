"""宿主适配离线合同：只用内存任务与假 HUD，不构造真实引擎或原生窗口。"""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from skibo import hud_host as host_module
from skibo.hud_host import HudHost, patrol_snapshot
from skibo.hud_model import CONFIG_KEY, HudGeometry, project_snapshot


def runtime_fixture():
    report = {
        'finalized': False, 'current_route': {'route_id': '206', 'index': 1},
        'route_cursor': 1, 'current_target': {'x': 30, 'y': 40},
        'planned_routes': [
            {'route_id': '205', 'waypoints': [{'x': 1, 'y': 2}]},
            {'route_id': '206', 'waypoints': [{'x': 10, 'y': 20}, {'x': 30, 'y': 40}]},
            {'route_id': '207', 'waypoints': [{'x': 100, 'y': 200}]},
        ],
        'routes_completed': [{'route_id': '205'}, {'route_id': '206', 'status': 'teleport-restart'}],
    }
    task = SimpleNamespace(config={CONFIG_KEY: True, '地图': '显示地图'}, metadata_only=False,
                           _first_report=report, _patrol_active_route_id='206', _patrol_route_total=3,
                           _special_pose=(15.0, 25.0))
    return SimpleNamespace(simulate=False, task=task,
                           snapshot=Mock(return_value={'running': True, 'paused': False, 'elapsed': 100,
                                                        'info': {'阶段': '巡航'}}),
                           panic_stop=Mock(return_value=True))


def api_fixture():
    return SimpleNamespace(readonly=False, _resolve_task_map=Mock(side_effect=AssertionError('HUD 不解析任务地图')),
                           map_exploration=Mock(side_effect=AssertionError('HUD 不读取或写入探索偏好')),
                           command=Mock(return_value={'ok': True}))


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.runtime = runtime_fixture()

    def test_projects_current_route_remaining_includes_current_and_eta_is_unknown(self):
        patrol = patrol_snapshot(self.runtime)['patrol']
        self.assertEqual(patrol, {'route_id': '206', 'route_name': None,
                                  'points': [[10.0, 20.0], [30.0, 40.0]],
                                  'position': [15.0, 25.0], 'cursor': 1, 'remaining_routes': 2,
                                  'total_routes': 3, 'passed_waypoints': None, 'total_waypoints': 2,
                                  'eta_seconds': None, 'task_eta_seconds': None})
        # routes_completed 中同一路线重启记录不被当作完成下一条路线。
        self.assertEqual(patrol['remaining_routes'], 2)
        self.assertEqual(project_snapshot(patrol_snapshot(self.runtime)).eta, '—')

    def test_final_patrol_failure_is_shown_in_shared_hud_status_area(self):
        self.runtime.snapshot.return_value['running'] = False
        self.runtime.task._first_report.update(finalized=True,
            finished_at='2026-11-12T00:00:00+00:00', status='NavigationError: 安全停止：方向未确认')
        state = project_snapshot(patrol_snapshot(self.runtime))
        self.assertEqual(state.info, '方向未确认')
        self.assertEqual(state.action, 'start')
        self.assertEqual(state.height, 140)

    def test_waypoint_count_uses_confirmed_current_route_records_not_cursor(self):
        report = self.runtime.task._first_report
        report['planned_routes'][1]['waypoints'] = [
            {'waypoint_id': 'p0', 'x': 10, 'y': 20}, {'waypoint_id': 'p1', 'x': 30, 'y': 40}]
        report['autopilot'] = {'route_id': '206'}
        report['run_passed'] = [{'point_id': 'p0', 'kind': 'tp_departure'},
                               {'point_id': 'p0', 'kind': 'minimap_navigation_arrival'},
                               {'point_id': 'p1', 'kind': 'skipped'}]
        state = patrol_snapshot(self.runtime)['patrol']
        self.assertEqual((state['passed_waypoints'], state['total_waypoints']), (1, 2))
        report['autopilot']['route_id'] = '205'
        self.assertIsNone(patrol_snapshot(self.runtime)['patrol']['passed_waypoints'])

    def test_edited_and_recovery_ids_only_count_public_rows(self):
        report = self.runtime.task._first_report
        report['planned_routes'] = [dict(id='206', waypoints=[dict(id=p, x=i, y=0) for i,p in enumerate('abcd')])]
        report.update(current_route={'id':'206','index':0}, autopilot={'route_id':'206'}, route_cursor=3,
            run_passed=[dict(point_id='b', kind='minimap_navigation_arrival',
                             arrival_evidence='native_sift_ordered_cross_section'),
                        dict(point_id='b', kind='minimap_navigation_arrival'),
                        dict(point_id='c', kind='skipped'), dict(point_id='a', kind='diagnostic'),
                        dict(point_id='d', kind='minimap_navigation_arrival', event='waypoint_position_verified')])
        for key in ('id','route_id'):
            report['planned_routes'][0][key] = '206'
            state = patrol_snapshot(self.runtime)['patrol']
            self.assertEqual((state['passed_waypoints'], state['total_waypoints']), (1,4))
        report['run_passed'] = [dict(kind='tp_departure'),dict(kind='verified')]
        self.assertEqual(patrol_snapshot(self.runtime)['patrol']['passed_waypoints'], 2)

    def test_route_name_and_totals_come_from_this_run_not_map_catalog(self):
        task = self.runtime.task
        report = task._first_report
        report['current_route']['name'] = '当前选中路线'
        report['planned_routes'][1]['name'] = '计划路线名'
        task._patrol_route_total = 200  # 不让外部全图总数覆盖本轮选中的三条。
        patrol = patrol_snapshot(self.runtime)['patrol']
        self.assertEqual((patrol['route_name'], patrol['remaining_routes'], patrol['total_routes']),
                         ('当前选中路线', 2, 3))
        del report['current_route']['name']
        self.assertEqual(patrol_snapshot(self.runtime)['patrol']['route_name'], '计划路线名')
        report['current_route']['index'] = 0  # 切线的中间状态不能冒称进度。
        self.assertIsNone(patrol_snapshot(self.runtime)['patrol']['remaining_routes'])

    def test_active_route_geometry_is_preferred_and_single_route_name_can_use_source(self):
        report = self.runtime.task._first_report
        report['active_route'] = {'route_id': '206', 'name': '执行线',
                                  'route_entries': [{'x': 30, 'y': 40}, {'x': 50, 'y': 60}]}
        report['route_cursor'] = 0
        patrol = patrol_snapshot(self.runtime)['patrol']
        self.assertEqual(patrol['route_name'], '执行线')
        self.assertEqual(patrol['points'], [[30., 40.], [50., 60.]])
        self.assertEqual(patrol['cursor'], 0)
        report['active_route'] = {}
        report['route_source'] = {'route_id': '206', 'name': '单线编辑名'}
        self.assertEqual(patrol_snapshot(self.runtime)['patrol']['route_name'], '单线编辑名')
        report['route_source']['route_id'] = 'other'
        self.assertIsNone(patrol_snapshot(self.runtime)['patrol']['route_name'])

    def test_directory_departure_marker_does_not_draw_a_leg_to_recorded_origin(self):
        report=self.runtime.task._first_report
        report['planned_routes'][1]['waypoints'].insert(0,
            dict(x=0.,y=0.,departure_ref=dict(map_id='forest',kind='teleport',x=0.,y=0.)))
        report['route_cursor']=2
        state=patrol_snapshot(self.runtime)['patrol']
        self.assertIsNone(state['points'][0])
        self.assertEqual(state['points'][1:],[[10.,20.],[30.,40.]])

    def test_only_reads_report_and_snapshot_and_copies_mutable_values(self):
        task = self.runtime.task
        report_before = deepcopy(task._first_report)
        info_before = deepcopy(self.runtime.snapshot.return_value)
        snapshot = patrol_snapshot(self.runtime)
        snapshot['patrol']['points'][0][0] = 999
        snapshot['info']['阶段'] = '改动返回值'
        self.assertEqual(task._first_report, report_before)
        self.assertEqual(self.runtime.snapshot.return_value, info_before)
        self.runtime.panic_stop.assert_not_called()

    def test_idle_finalized_or_route_switch_never_shows_stale_run_position(self):
        self.runtime.snapshot.return_value['running'] = False
        self.assertIsNone(patrol_snapshot(self.runtime)['patrol']['position'])
        self.runtime.snapshot.return_value['running'] = True
        self.runtime.task._first_report['finalized'] = True
        self.assertIsNone(patrol_snapshot(self.runtime)['patrol']['route_id'])
        self.runtime.task._first_report['finalized'] = False
        self.runtime.task._patrol_active_route_id = '207'
        self.assertIsNone(patrol_snapshot(self.runtime)['patrol']['position'])

    def test_paused_runtime_retains_current_route_and_stop_button(self):
        self.runtime.snapshot.return_value.update(running=False, paused=True)
        snapshot = patrol_snapshot(self.runtime)
        self.assertEqual(snapshot['patrol']['remaining_routes'], 2)
        self.assertEqual(project_snapshot(snapshot).action, 'stop')

    def test_absent_report_keeps_unknown_route_and_position(self):
        self.runtime.task._first_report = None
        self.runtime.task._patrol_active_route_id = None
        snapshot = patrol_snapshot(self.runtime)
        self.assertEqual(snapshot['patrol']['points'], [])
        self.assertIsNone(snapshot['patrol']['remaining_routes'])
        self.assertIsNone(snapshot['patrol']['position'])

    def test_single_route_entries_and_active_route_shapes(self):
        task = self.runtime.task
        task._patrol_route_total = 1
        task._first_report = {'current_route': {'route_id': '206', 'index': 0},
                              'planned_route': [{'x': 5, 'y': 10}], 'route_cursor': 0}
        self.assertEqual(patrol_snapshot(self.runtime)['patrol']['points'], [[5.0, 10.0]])
        task._first_report = {'current_route': {'route_id': '206', 'index': 0},
                              'active_route': {'route_id': '206', 'route_entries': [[2, 3], [4, 5]]}}
        self.assertEqual(patrol_snapshot(self.runtime)['patrol']['points'], [[2.0, 3.0], [4.0, 5.0]])
        self.assertEqual(patrol_snapshot(self.runtime)['patrol']['remaining_routes'], 1)

    def test_invalid_coordinates_remain_missing_and_cursor_is_not_invented(self):
        task = self.runtime.task
        task._special_pose = [float('nan'), 3]
        task._first_report['route_cursor'] = 999
        task._first_report['planned_routes'][1]['waypoints'][0]['x'] = float('inf')
        patrol = patrol_snapshot(self.runtime)['patrol']
        self.assertIsNone(patrol['position'])
        self.assertIsNone(patrol['points'][0])
        self.assertIsNone(patrol['cursor'])

    def test_changed_task_mid_projection_discards_partial_geometry(self):
        runtime = self.runtime
        previous = runtime.task

        class SwitchingTask:
            def __init__(self):
                self.__dict__.update(vars(previous))
                self.__dict__.pop('_special_pose')

            @property
            def _special_pose(self):
                runtime.task = SimpleNamespace()
                return (15, 25)

        runtime.task = SwitchingTask()
        patrol = patrol_snapshot(runtime)['patrol']
        self.assertIsNone(patrol['position'])
        self.assertIsNone(patrol['route_id'])

    def test_route_projection_failure_keeps_all_lifecycle_fields(self):
        for lifecycle in ({'running': True, 'paused': False, 'enabled': True},
                          {'running': False, 'paused': True, 'enabled': True},
                          {'running': False, 'paused': False, 'enabled': True}):
            with self.subTest(lifecycle=lifecycle):
                self.runtime.snapshot.return_value.update(lifecycle)
                with patch.object(host_module, '_xy', side_effect=RuntimeError('路线读取失败')):
                    state = patrol_snapshot(self.runtime)
                for key, value in lifecycle.items():
                    self.assertIs(state[key], value)
                self.assertEqual(project_snapshot(state).action, 'stop')
                self.assertEqual(state['patrol']['points'], [])
                self.assertIn('路线读取失败', state['info']['HUD'])

    def test_info_copy_failure_does_not_erase_running_or_enabled(self):
        with patch.object(host_module, 'deepcopy', side_effect=RuntimeError('遥测变化')):
            state = patrol_snapshot(self.runtime)
        self.assertTrue(state['running'])
        self.assertFalse(state['paused'])
        self.assertEqual(project_snapshot(state).action, 'stop')

    def test_failed_snapshot_uses_task_lifecycle_without_inventing_running(self):
        self.runtime.snapshot.side_effect = RuntimeError('快照不可用')
        self.runtime.task.enabled = True
        self.runtime.task.paused = False
        state = patrol_snapshot(self.runtime)
        self.assertTrue(state['enabled'])
        self.assertNotIn('running', state)
        self.assertEqual(project_snapshot(state).action, 'stop')
        del self.runtime.task.enabled
        state = patrol_snapshot(self.runtime)
        self.assertTrue(state['stop_only'])
        self.assertFalse(project_snapshot(state).running)
        self.assertEqual(project_snapshot(state).action, 'stop')

    def test_current_target_mismatch_and_unknown_total_do_not_claim_progress(self):
        task = self.runtime.task
        task._first_report['current_target'] = {'x': 999, 'y': 999}
        task._first_report['planned_routes'] = []
        task._first_report['planned_route'] = [{'x': 10, 'y': 20}, {'x': 30, 'y': 40}]
        task._patrol_route_total = None
        patrol = patrol_snapshot(self.runtime)['patrol']
        self.assertIsNone(patrol['cursor'])
        self.assertIsNone(patrol['remaining_routes'])


class EtaTests(unittest.TestCase):
    def setUp(self):
        self.runtime = runtime_fixture()
        self.task = self.runtime.task
        self.report = self.task._first_report
        self.entries = [{'x': 0, 'y': 0, 'altitude_seconds': 9},
                        {'x': 40, 'y': 0, 'altitude_seconds': -3},
                        {'x': 40, 'y': 30, 'altitude_seconds': 2}]
        self.report['planned_routes'][1]['waypoints'] = self.entries
        self.report.update(units_per_meter=2, current_target=self.entries[1])
        self.task._special_pose = (999, 999)  # ETA 必须用最新源帧位置，不能用无时钟的预测。
        self.task._hud_source_fixes = tuple(
            {'route_id': '206', 'captured_at': t, 'x': x, 'y': 0, 'source': 'sift'}
            for t, x in ((97., 0.), (98., 4.), (99., 8.)))
        self.clock = patch.object(host_module.time, 'perf_counter', return_value=100.).start()
        self.addCleanup(patch.stopall)

    def eta(self):
        return patrol_snapshot(self.runtime)['patrol']['eta_seconds']

    def test_source_speed_units_remaining_polyline_and_altitude_seconds(self):
        before = deepcopy(self.report)
        # 剩余 (32+30)/2 米，实测 2m/s，另加 |-3|+|2| 秒。
        self.assertEqual(self.eta(), 20.5)
        self.assertEqual(project_snapshot(patrol_snapshot(self.runtime)).eta, '约 00:21')
        self.assertEqual(self.report, before)
        self.task._patrol_altitude_done = {1}
        self.assertEqual(self.eta(), 17.5)
        self.runtime.panic_stop.assert_not_called()

    def test_task_eta_adds_only_later_selected_routes_and_their_altitude(self):
        self.report['planned_routes'][2]['waypoints'] = [
            {'x': 1000, 'y': 2000, 'altitude_seconds': 4},
            {'x': 1040, 'y': 2000, 'altitude_seconds': -2}]
        # 本线20.5秒，后续选中线40/2/2+4+2=16秒；不计算跨线传送距离。
        patrol = patrol_snapshot(self.runtime)['patrol']
        self.assertEqual(patrol['eta_seconds'], 20.5)
        self.assertEqual(patrol['task_eta_seconds'], 36.5)
        self.assertEqual((patrol['remaining_routes'], patrol['total_routes']), (2, 3))
        # 已经过的路线几何及同线重启记录不重复扣数或加时。
        self.report['planned_routes'][0]['waypoints'] = [{'x': float('nan'), 'y': 0}]
        self.report['routes_completed'] *= 3
        self.assertEqual(patrol_snapshot(self.runtime)['patrol']['task_eta_seconds'], 36.5)
        self.task._patrol_altitude_done = {1}
        self.assertEqual(patrol_snapshot(self.runtime)['patrol']['task_eta_seconds'], 33.5)

    def test_task_eta_does_not_silently_fall_back_to_current_route(self):
        for entries in ([], [{'x': float('nan'), 'y': 0}],
                        [{'x': 0, 'y': 0, 'altitude_seconds': float('inf')}],
                        [{'x': 0, 'y': 0, 'ground_arrival': True}]):
            self.report['planned_routes'][2]['waypoints'] = entries
            patrol = patrol_snapshot(self.runtime)['patrol']
            self.assertEqual(patrol['eta_seconds'], 20.5)
            self.assertIsNone(patrol['task_eta_seconds'])
        self.report['planned_routes'] = []
        self.report['planned_route'] = self.entries
        patrol = patrol_snapshot(self.runtime)['patrol']
        self.assertEqual(patrol['eta_seconds'], 20.5)
        self.assertIsNone(patrol['task_eta_seconds'])

    def test_last_selected_route_eta_equals_current_remaining_not_whole_route(self):
        self.report['planned_routes'] = self.report['planned_routes'][:2]
        self.assertEqual(patrol_snapshot(self.runtime)['patrol']['task_eta_seconds'], 20.5)
        self.clock.return_value = 102
        patrol = patrol_snapshot(self.runtime)['patrol']
        self.assertIsNone(patrol['eta_seconds'])
        self.assertIsNone(patrol['task_eta_seconds'])

    def test_mixed_current_route_does_not_apply_flying_speed_to_walking(self):
        self.entries[2]['ground_arrival'] = True
        patrol = patrol_snapshot(self.runtime)['patrol']
        self.assertIsNone(patrol['eta_seconds'])
        self.assertIsNone(patrol['task_eta_seconds'])

    def test_median_speed_uses_only_last_eight_source_samples(self):
        self.task._hud_source_fixes = tuple(
            {'route_id': '206', 'captured_at': t, 'x': x, 'y': 0}
            for t, x in ((10, 1e10), (97, 0), (97.5, 2), (98, 4), (98.5, 14),
                         (99, 16), (99.5, 18), (100, 20), (100.5, 22)))
        self.clock.return_value = 101
        # 7 段中6段2m/s、1段10m/s，中位数仍为2m/s；早期跳变不参与。
        self.assertEqual(self.eta(), 17.)

    def test_latest_source_age_and_minimum_span_are_required(self):
        self.clock.return_value = 101
        self.assertEqual(self.eta(), 20.5)
        self.clock.return_value = 101.01
        self.assertIsNone(self.eta())
        self.clock.return_value = 100
        rows = self.task._hud_source_fixes
        for stamps in ((98, 98.5, 99), (97, 98, 101), (97, 98, 98), (95, 98, 99)):
            self.task._hud_source_fixes = tuple(dict(row, captured_at=stamp) for row, stamp in zip(rows, stamps))
            self.assertIsNone(self.eta())
        self.task._hud_source_fixes = rows[-2:]
        self.assertIsNone(self.eta())

    def test_invalid_speed_or_zero_net_motion_does_not_invent_eta(self):
        rows = self.task._hud_source_fixes
        for positions in ((0, 0, 0), (0, 4, 0), (0, 1, 2), (0, 62, 124),
                          (0, float('nan'), 8), (0, 4, float('inf'))):
            self.task._hud_source_fixes = tuple(dict(row, x=x) for row, x in zip(rows, positions))
            self.assertIsNone(self.eta())

    def test_missing_source_clock_wrong_route_or_prediction_never_uses_processing_time(self):
        rows = self.task._hud_source_fixes
        for changes in ({'captured_at': None, 'capture_timestamp': 99, 'timestamp': 99},
                        {'route_id': '207'}, {'captured_at': True}, {'kind': 'estimated'},
                        {'trajectory_eligible': False}, {'stage': 'preflight'}):
            self.task._hud_source_fixes = (*rows[:-1], dict(rows[-1], **changes))
            self.assertIsNone(self.eta())
        self.task._hud_source_fixes = ()
        self.report['trajectory'] = list(rows)
        self.assertIsNone(self.eta())  # 空实时缓存不能回退较旧报告。
        del self.task._hud_source_fixes
        self.assertEqual(self.eta(), 20.5)
        self.report['trajectory'] = [dict(row, captured_at=None, capture_timestamp=row['captured_at'])
                                     for row in rows]
        self.assertIsNone(self.eta())

    def test_paused_stopped_enabled_only_and_finalized_keep_eta_unknown(self):
        for lifecycle in ({'running': False, 'paused': False, 'enabled': False},
                          {'running': False, 'paused': True, 'enabled': True},
                          {'running': True, 'paused': True, 'enabled': True},
                          {'running': False, 'paused': False, 'enabled': True}):
            self.runtime.snapshot.return_value.update(lifecycle)
            self.assertIsNone(self.eta())
        self.runtime.snapshot.return_value.update(running=True, paused=False)
        self.report['finalized'] = True
        self.assertIsNone(self.eta())

    def test_missing_units_target_and_invalid_remaining_geometry_disable_eta(self):
        for units in (None, 0, -2, float('inf'), True):
            self.report['units_per_meter'] = units
            self.assertIsNone(self.eta())
        self.report['units_per_meter'] = 2
        self.report['route_cursor'] = 999
        self.assertIsNone(self.eta())
        self.report['route_cursor'] = 1
        self.entries[2]['x'] = float('nan')
        self.assertIsNone(self.eta())
        self.entries[2]['x'] = 40
        self.entries[2]['altitude_seconds'] = float('inf')
        self.assertIsNone(self.eta())
        self.entries[2]['altitude_seconds'] = 2
        self.assertEqual(self.eta(), 20.5)


class HostTests(unittest.TestCase):
    def setUp(self):
        self.runtime, self.api = runtime_fixture(), api_fixture()
        self.controller = Mock(spec=['start', 'close'])
        self.factory = Mock(return_value=self.controller)
        self.host = HudHost(self.runtime, self.api, hud_factory=self.factory)
        self.addCleanup(self.host.close)

    def block_pre_command_config(self):
        entered, release = threading.Event(), threading.Event()
        config = self.host.config
        worker_reads = 0

        def read():
            nonlocal worker_reads
            result = config()
            if threading.current_thread().name == 'hud-start':
                worker_reads += 1
                # 首次读取来自取消 guard；阻塞其后启动流程自己的配置读取。
                if worker_reads == 2:
                    entered.set()
                    release.wait(3)
            return result

        patcher = patch.object(self.host, 'config', side_effect=read)
        patcher.start()
        self.addCleanup(patcher.stop)
        return entered, release

    def test_mock_unknown_runtime_and_readonly_never_construct_hud(self):
        self.runtime.simulate = True
        self.host.start()
        self.factory.assert_not_called()
        self.runtime.simulate = None
        self.host.start()
        self.factory.assert_not_called()
        self.runtime.simulate = False
        self.api.readonly = True
        self.host.start()
        self.factory.assert_not_called()
        self.assertFalse(self.host.config()[CONFIG_KEY])

    def test_host_is_idempotent_and_close_always_closes_controller(self):
        self.host.start().start()
        self.factory.assert_called_once()
        self.controller.start.assert_called_once_with()
        snapshot, config, start, stop = self.factory.call_args.args
        self.assertEqual(snapshot()['patrol']['route_id'], '206')
        self.assertTrue(config()[CONFIG_KEY])
        self.assertEqual(start, self.host.queue_start)
        self.assertEqual(stop, self.host.queue_stop)
        self.assertEqual(self.factory.call_args.kwargs['geometry_provider'], self.host.geometry)
        self.assertTrue(self.host.close())
        self.assertTrue(self.host.close())
        self.host.start()
        self.controller.close.assert_called_once()
        self.assertGreaterEqual(self.controller.close.call_args.kwargs['timeout'], 0)
        self.assertLessEqual(self.controller.close.call_args.kwargs['timeout'], 1)
        self.assertFalse(self.host.config()[CONFIG_KEY])

    def test_missing_config_defaults_on_and_does_not_start_task(self):
        self.runtime.task.config = {}
        self.host.start()
        config = self.factory.call_args.args[1]
        self.assertTrue(config()[CONFIG_KEY])
        self.api.command.assert_not_called()
        self.runtime.panic_stop.assert_not_called()
        self.runtime.task.config[CONFIG_KEY] = False
        self.assertFalse(config()[CONFIG_KEY])

    def test_disabled_host_does_not_read_snapshot_or_bound_window_and_reenables(self):
        self.runtime.task._interaction = SimpleNamespace(hwnd=202)
        self.runtime.task.config[CONFIG_KEY] = False
        with patch.object(host_module, '_window_geometry') as bound, \
                patch.object(host_module, '_default_geometry') as find:
            self.assertIsNone(self.host.snapshot()['patrol']['route_id'])
            self.assertIsNone(self.host.geometry())
            self.runtime.snapshot.assert_not_called()
            bound.assert_not_called()
            find.assert_not_called()
        self.runtime.task.config[CONFIG_KEY] = True
        self.assertEqual(self.host.snapshot()['patrol']['route_id'], '206')
        self.runtime._shutting_down = True
        self.assertFalse(self.host.config()[CONFIG_KEY])
        self.assertFalse(self.host.queue_start()['ok'])
        self.api.command.assert_not_called()

    def test_appearance_defaults_for_old_api_and_ignores_legacy_accent(self):
        self.assertEqual(self.host.snapshot()['appearance'], {'theme': 'dark', 'palette': 'sprout'})
        self.api.appearance = Mock(return_value={
            'ok': True, 'settings': {'theme': 'purple', 'palette': 'purple', 'accent': 'purple'}})
        with patch.object(host_module.time, 'monotonic', return_value=1e12):
            self.assertEqual(self.host.snapshot()['appearance'], {'theme': 'dark', 'palette': 'sprout'})
        self.api.appearance.assert_called_once_with()
        self.api.command.assert_not_called()
        self.runtime.panic_stop.assert_not_called()

    def test_appearance_uses_authoritative_settings_and_half_second_poll(self):
        settings = {'theme': 'light', 'palette': 'neutral', 'accent': 'purple'}
        self.api.appearance = Mock(return_value={'ok': True, 'readonly': False, 'settings': settings})
        reader = self.host._system_theme_reader = Mock()
        with patch.object(host_module.time, 'monotonic', return_value=10.) as clock:
            first = self.host.snapshot()['appearance']
            self.assertEqual(first, {'theme': 'light', 'palette': 'neutral'})
            first['theme'] = 'changed'
            settings['theme'], settings['palette'] = 'dark', 'sprout'
            clock.return_value = 10.49
            self.assertEqual(self.host.snapshot()['appearance'], {'theme': 'light', 'palette': 'neutral'})
            self.api.appearance.assert_called_once_with()
            clock.return_value = 10.5
            self.assertEqual(self.host.snapshot()['appearance'], {'theme': 'dark', 'palette': 'sprout'})
            self.assertEqual(self.api.appearance.call_count, 2)
        reader.assert_not_called()
        self.assertEqual(settings, {'theme': 'dark', 'palette': 'sprout', 'accent': 'purple'})

    def test_auto_theme_reader_updates_system_changes_on_next_poll(self):
        self.api.appearance = Mock(return_value={
            'ok': True, 'settings': {'theme': 'auto', 'palette': 'neutral'}})
        reader = Mock(return_value='light')
        host = HudHost(self.runtime, self.api, hud_factory=self.factory, system_theme_reader=reader)
        self.addCleanup(host.close)
        with patch.object(host_module.time, 'monotonic', return_value=10.) as clock:
            self.assertEqual(host.snapshot()['appearance'], {'theme': 'light', 'palette': 'neutral'})
            reader.return_value = 'dark'
            clock.return_value = 10.49
            self.assertEqual(host.snapshot()['appearance']['theme'], 'light')
            reader.assert_called_once_with()
            clock.return_value = 10.5
            self.assertEqual(host.snapshot()['appearance']['theme'], 'dark')
            self.assertEqual(reader.call_count, 2)
            reader.side_effect = OSError('系统偏好暂不可读')
            clock.return_value = 11.
            self.assertEqual(host.snapshot()['appearance'], {'theme': 'dark', 'palette': 'neutral'})

    def test_appearance_read_failure_retains_last_value_and_recovers(self):
        self.api.appearance = Mock(return_value={'ok': True, 'settings': {'theme': 'light', 'palette': 'neutral'}})
        with patch.object(host_module.time, 'monotonic', return_value=10.) as clock:
            self.assertEqual(self.host.snapshot()['appearance']['theme'], 'light')
            self.api.appearance.side_effect = OSError('暂不可读')
            clock.return_value = 10.5
            self.assertEqual(self.host.snapshot()['appearance'], {'theme': 'light', 'palette': 'neutral'})
            self.api.appearance.side_effect = None
            self.api.appearance.return_value = {'ok': False, 'error': '损坏'}
            clock.return_value = 11.
            self.assertEqual(self.host.snapshot()['appearance']['theme'], 'light')
            self.api.appearance.return_value = {'ok': True, 'settings': {'theme': 'dark', 'palette': 'sprout'}}
            clock.return_value = 11.5
            self.assertEqual(self.host.snapshot()['appearance'], {'theme': 'dark', 'palette': 'sprout'})

    def test_disabled_closed_and_readonly_hud_do_not_read_appearance(self):
        self.api.appearance = Mock(return_value={'ok': True, 'settings': {'theme': 'auto'}})
        reader = self.host._system_theme_reader = Mock(return_value='light')
        self.runtime.task.config[CONFIG_KEY] = False
        self.assertNotIn('appearance', self.host.snapshot())
        self.runtime.task.config[CONFIG_KEY] = True
        self.api.readonly = True
        self.assertNotIn('appearance', self.host.snapshot())
        self.api.readonly = False
        self.host.close()
        self.assertNotIn('appearance', self.host.snapshot())
        self.api.appearance.assert_not_called()
        reader.assert_not_called()
        self.runtime.snapshot.assert_not_called()

    def test_system_theme_only_reads_windows_apps_theme_registry_value(self):
        key = object()
        registry = SimpleNamespace(
            HKEY_CURRENT_USER=object(), KEY_READ=0x20019,
            OpenKey=Mock(side_effect=lambda *_: nullcontext(key)),
            QueryValueEx=Mock(return_value=(1, 4)))
        with patch.dict('sys.modules', {'winreg': registry}):
            self.assertEqual(host_module._system_theme(), 'light')
            registry.OpenKey.assert_called_once_with(
                registry.HKEY_CURRENT_USER,
                r'Software\Microsoft\Windows\CurrentVersion\Themes\Personalize',
                0, registry.KEY_READ)
            registry.QueryValueEx.assert_called_once_with(key, 'AppsUseLightTheme')
            registry.QueryValueEx.return_value = (0, 4)
            self.assertEqual(host_module._system_theme(), 'dark')
            registry.QueryValueEx.return_value = ('1', 1)
            self.assertEqual(host_module._system_theme(), 'dark')
            registry.OpenKey.side_effect = OSError('不存在')
            self.assertEqual(host_module._system_theme(), 'dark')

    def test_file_display_switch_syncs_close_only_without_mutating_task_config(self):
        from src.core.config import Config
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'task.json'
            path.write_text(json.dumps({CONFIG_KEY: True, '地图': '原地图'}), encoding='utf-8')
            config = self.runtime.task.config = Config(str(path))
            with patch.object(host_module.time, 'monotonic', return_value=10.) as clock, \
                    patch.object(host_module, 'read_json_file', wraps=host_module.read_json_file) as read:
                self.assertTrue(self.host.config()[CONFIG_KEY])
                self.assertTrue(self.host.config()[CONFIG_KEY])
                self.assertEqual(read.call_count, 1)
                clock.return_value = 10.5
                self.assertTrue(self.host.config()[CONFIG_KEY])
                self.assertEqual(read.call_count, 1)  # 未改文件只 stat，不重复解析。
                path.write_text(json.dumps({CONFIG_KEY: False, '地图': '其他宿主地图'}), encoding='utf-8')
                clock.return_value = 11.
                self.assertFalse(self.host.config()[CONFIG_KEY])
                self.assertTrue(config[CONFIG_KEY])
                self.assertEqual(config['地图'], '原地图')
                self.assertEqual(self.host.snapshot()['patrol']['points'], [])
                self.runtime.snapshot.assert_not_called()
                # 外部开启不会打开本进程尚未启用的 HUD；本进程主动保存后恢复。
                dict.__setitem__(config, CONFIG_KEY, False)
                path.write_text(json.dumps({CONFIG_KEY: True}), encoding='utf-8')
                clock.return_value = 12.
                self.assertFalse(self.host.config()[CONFIG_KEY])
                config[CONFIG_KEY] = True
                clock.return_value = 12.5
                self.assertTrue(self.host.config()[CONFIG_KEY])
        self.runtime.panic_stop.assert_not_called()
        self.api.command.assert_not_called()

    def test_saved_switch_read_failure_hides_and_can_recover(self):
        from src.core.config import Config
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'task.json'
            path.write_text(json.dumps({CONFIG_KEY: True}), encoding='utf-8')
            config = self.runtime.task.config = Config(str(path))
            with patch.object(host_module.time, 'monotonic', return_value=10.) as clock:
                self.assertTrue(self.host.config()[CONFIG_KEY])
                for i, text in enumerate(('{broken', '[]', json.dumps({CONFIG_KEY: 'true'}))):
                    path.write_text(text, encoding='utf-8')
                    clock.return_value = 11. + i
                    self.assertFalse(self.host.config()[CONFIG_KEY])
                    self.assertEqual(path.read_text(encoding='utf-8'), text)
                path.write_text('{}', encoding='utf-8')
                clock.return_value = 15.
                self.assertTrue(self.host.config()[CONFIG_KEY])
                self.assertEqual(path.read_text(encoding='utf-8'), '{}')
                path.unlink()
                clock.return_value = 16.
                self.assertTrue(self.host.config()[CONFIG_KEY])
                path.write_text(json.dumps({CONFIG_KEY: True}), encoding='utf-8')
                clock.return_value = 17.
                self.assertTrue(self.host.config()[CONFIG_KEY])
            self.assertTrue(config[CONFIG_KEY])

    def test_disabling_while_pre_command_config_is_blocked_cancels_late_start(self):
        entered, release = self.block_pre_command_config()
        try:
            self.host.queue_start()
            self.assertTrue(entered.wait(1))
            self.runtime.task.config[CONFIG_KEY] = False
            self.assertFalse(self.host.config()[CONFIG_KEY])
            self.runtime.task.config[CONFIG_KEY] = True
            self.assertTrue(self.host.config()[CONFIG_KEY])
        finally:
            release.set()
            self.host._workers['start'].join(2)
        self.api.command.assert_not_called()
        self.runtime.panic_stop.assert_not_called()

    def test_unready_and_metadata_tasks_stay_disabled(self):
        self.runtime.task.metadata_only = True
        self.assertFalse(self.host.config()[CONFIG_KEY])
        self.runtime.task = None
        self.assertFalse(self.host.config()[CONFIG_KEY])

    def test_first_start_without_exploration_calls_only_api_command(self):
        before = deepcopy(self.runtime.task.config)
        self.assertTrue(self.host.start_patrol()['ok'])
        self.api.command.assert_called_once()
        self.assertEqual(self.api.command.call_args.args, ('start',))
        self.assertTrue(self.api.command.call_args.kwargs['allowed']())
        self.api._resolve_task_map.assert_not_called()
        self.api.map_exploration.assert_not_called()
        self.assertEqual(self.runtime.task.config, before)
        self.assertNotIn('操作提示', self.host.snapshot()['info'])

    def test_disabled_start_does_not_dispatch_api_command(self):
        self.runtime.task.config[CONFIG_KEY] = False
        self.assertFalse(self.host.start_patrol()['ok'])
        self.api.command.assert_not_called()
        self.api.map_exploration.assert_not_called()

    def test_start_api_rejection_is_visible_and_success_clears_it(self):
        self.api.command.return_value = {'ok': False, 'error': '前置检查未通过'}
        self.assertFalse(self.host.start_patrol()['ok'])
        self.api.command.assert_called_once()
        self.assertEqual(self.api.command.call_args.args, ('start',))
        self.assertTrue(self.api.command.call_args.kwargs['allowed']())
        self.assertIn('前置检查未通过', self.host.snapshot()['info']['操作提示'])
        self.api.command.return_value = {'ok': True}
        self.assertTrue(self.host.start_patrol()['ok'])
        self.assertNotIn('操作提示', self.host.snapshot()['info'])

    def test_stop_uses_panic_directly_even_if_snapshot_config_and_api_are_unavailable(self):
        self.runtime.snapshot.side_effect = RuntimeError('快照繁忙')
        self.api.command.side_effect = RuntimeError('命令队列繁忙')
        self.api.map_exploration.side_effect = RuntimeError('偏好不可读')
        self.runtime.task.config = None
        self.assertTrue(self.host.stop_patrol())
        self.runtime.panic_stop.assert_called_once_with('巡航 HUD')
        self.api.command.assert_not_called()
        self.api.map_exploration.assert_not_called()
        self.runtime.snapshot.assert_not_called()

    def test_stop_falls_back_only_if_panic_method_is_absent(self):
        self.runtime.panic_stop = None
        self.assertTrue(self.host.stop_patrol()['ok'])
        self.api.command.assert_called_once_with('stop')

    def test_callback_exception_and_false_panic_result_are_shown(self):
        self.runtime.panic_stop.side_effect = RuntimeError('停止失败')
        self.assertFalse(self.host.stop_patrol()['ok'])
        self.assertIn('停止失败', self.host.snapshot()['info']['操作提示'])
        self.runtime.panic_stop.side_effect = None
        self.runtime.panic_stop.return_value = False
        self.assertFalse(self.host.stop_patrol()['ok'])
        self.api.command.assert_not_called()

    def test_closed_host_never_dispatches_callbacks(self):
        self.host.close()
        self.assertFalse(self.host.start_patrol()['ok'])
        self.assertFalse(self.host.stop_patrol()['ok'])
        self.api.command.assert_not_called()
        self.runtime.panic_stop.assert_not_called()

    def test_snapshot_exception_is_visible_without_changing_runtime(self):
        self.runtime.snapshot.side_effect = RuntimeError('快照不可用')
        state = self.host.snapshot()
        self.assertIn('状态读取失败', state['info']['HUD'])
        self.assertIsNone(state['patrol']['position'])
        self.assertTrue(state['stop_only'])
        self.assertNotIn('running', state)
        self.assertEqual(project_snapshot(state).action, 'stop')

    def test_geometry_prefers_background_binding_over_other_instance(self):
        first = HudGeometry(101, 11, 1920, 1080)
        second = HudGeometry(202, 22, 1920, 1080)
        self.runtime.task._background_interaction = SimpleNamespace(_hwnd=101, _pid=11)
        self.runtime.task._interaction = SimpleNamespace(hwnd=202)
        with patch.object(host_module, '_window_geometry', return_value=first) as bound, \
                patch.object(host_module, '_default_geometry', return_value=second) as find:
            self.assertEqual(self.host.geometry(), first)
            bound.assert_called_once_with(101)
            find.assert_not_called()
            bound.return_value = None
            self.assertIsNone(self.host.geometry())
            find.assert_not_called()
            bound.return_value = HudGeometry(101, 22, 1920, 1080)
            self.assertIsNone(self.host.geometry())

    def test_existing_public_hwnd_binding_is_used_without_global_search(self):
        geometry = HudGeometry(202, 22, 1920, 1080)
        self.runtime.task._interaction = SimpleNamespace(hwnd=202)
        with patch.object(host_module, '_window_geometry', return_value=geometry) as bound, \
                patch.object(host_module, '_default_geometry') as find:
            self.assertEqual(self.host.geometry(), geometry)
            bound.assert_called_once_with(202)
            find.assert_not_called()

    def test_native_geometry_never_calls_rebinding_hwnd_property(self):
        class Native:
            _hwnd = 101

            @property
            def hwnd(self):
                raise AssertionError('禁止自动换窗')

        self.runtime.task._interaction = Native()
        with patch.object(host_module, '_window_geometry', return_value=None) as bound, \
                patch.object(host_module, '_default_geometry') as find:
            self.assertIsNone(self.host.geometry())
            bound.assert_called_once_with(101)
            find.assert_not_called()
            self.runtime.task._interaction._hwnd = 0
            self.assertIsNone(self.host.geometry())
            find.assert_not_called()

    def test_unbound_active_unknown_and_idle_never_find_another_window(self):
        with patch.object(host_module, '_window_geometry') as bound, \
                patch.object(host_module, '_default_geometry', return_value='待机几何') as find:
            for lifecycle in ({'running': True}, {'running': False, 'paused': True},
                              {'running': False, 'enabled': True}):
                self.runtime.snapshot.return_value = lifecycle
                self.assertIsNone(self.host.geometry())
            self.runtime.snapshot.side_effect = RuntimeError('不可读')
            self.assertIsNone(self.host.geometry())
            find.assert_not_called()
            bound.assert_not_called()
            self.runtime.snapshot.side_effect = None
            self.runtime.snapshot.return_value = {'running': False, 'paused': False, 'enabled': False}
            self.assertIsNone(self.host.geometry())
            self.assertFalse(self.host.snapshot()['hud_visible'])
            find.assert_not_called()

    def test_bound_invalidated_background_never_uses_native_or_global_target(self):
        self.runtime.task._background_interaction = SimpleNamespace(_hwnd=101, _invalidated=True)
        self.runtime.task._interaction = SimpleNamespace(hwnd=202)
        with patch.object(host_module, '_window_geometry') as bound, \
                patch.object(host_module, '_default_geometry') as find:
            self.assertIsNone(self.host.geometry())
            bound.assert_not_called()
            find.assert_not_called()

    def test_singleflight_start_stop_is_independent_and_cancels_blocked_config_read(self):
        entered, release = self.block_pre_command_config()
        stopped, release_stop = threading.Event(), threading.Event()

        def panic(_source):
            stopped.set()
            release_stop.wait(3)
            return True

        self.runtime.panic_stop.side_effect = panic
        try:
            self.assertTrue(self.host.queue_start()['ok'])
            self.assertTrue(entered.wait(1))
            start = self.host._workers['start']
            self.assertTrue(self.host.queue_start()['ok'])
            self.assertIs(self.host._workers['start'], start)
            state = self.host.snapshot()
            self.assertTrue(state['stop_only'])
            self.assertEqual(project_snapshot(state).action, 'stop')
            self.assertTrue(self.host.queue_stop()['ok'])
            self.assertTrue(stopped.wait(1))
            stop = self.host._workers['stop']
            self.assertTrue(start.is_alive())
            self.assertTrue(self.host.queue_stop()['ok'])
            self.assertIs(self.host._workers['stop'], stop)
        finally:
            release.set()
            release_stop.set()
            for worker in self.host._workers.values():
                worker.join(2)
        self.api.map_exploration.assert_not_called()
        self.api.command.assert_not_called()
        self.runtime.panic_stop.assert_called_once_with('巡航 HUD')
        self.assertTrue(self.host.close())

    def test_stop_revokes_start_before_worker_begins(self):
        class DeferredThread:
            def __init__(self, target, **_kwargs):
                self.target, self.alive = target, False

            def start(self):
                self.alive = True

            def is_alive(self):
                return self.alive

            def join(self, timeout=None):
                pass

            def run(self):
                try:
                    self.target()
                finally:
                    self.alive = False

        with patch.object(host_module.threading, 'Thread', DeferredThread):
            self.host.queue_start()
            start = self.host._workers['start']
            self.host.queue_stop()
            self.host._workers['stop'].run()
            start.run()
        self.api.map_exploration.assert_not_called()
        self.api.command.assert_not_called()
        self.runtime.panic_stop.assert_called_once()

    def test_close_shares_one_second_budget_and_reports_unfinished_workers(self):
        self.host.start()
        first, second = Mock(), Mock()
        first.is_alive.return_value = second.is_alive.return_value = True
        self.host._workers = {'start': first, 'stop': second}
        self.controller.close.return_value = False
        with patch.object(host_module.time, 'monotonic', side_effect=(10., 10.2, 10.7, 11.1)):
            self.assertFalse(self.host.close())
        self.assertAlmostEqual(self.controller.close.call_args.kwargs['timeout'], .8)
        self.assertAlmostEqual(first.join.call_args.kwargs['timeout'], .3)
        self.assertEqual(second.join.call_args.kwargs['timeout'], 0)
        self.assertFalse(self.host.queue_start()['ok'])
        self.assertFalse(self.host.queue_stop()['ok'])
        first.is_alive.return_value = second.is_alive.return_value = False
        self.controller.close.return_value = True
        self.assertTrue(self.host.close(timeout=0))
        self.api.command.assert_not_called()

    def test_close_while_pre_command_config_is_blocked_revokes_late_start(self):
        entered, release = self.block_pre_command_config()
        try:
            self.host.queue_start()
            self.assertTrue(entered.wait(1))
            self.assertFalse(self.host.close(timeout=.01))
        finally:
            release.set()
            self.host._workers['start'].join(2)
        self.api.command.assert_not_called()
        self.assertTrue(self.host.close())


if __name__ == '__main__':
    unittest.main()
