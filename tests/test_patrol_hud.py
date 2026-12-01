"""HUD 离线合同：纯模型与注入的窗口替身，不创建真实窗口或输入/捕获通道。"""
from dataclasses import replace
from itertools import count
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from skibo import patrol_hud as hud_module
from skibo.hud_model import (
    BUTTON_RECT, CONFIG_KEY, ESTIMATING, HUD_HEIGHT, HUD_WIDTH, MINIMAP_RECT, MISSING, HudGeometry,
    contains, duration_text, hud_enabled, project_minimap, project_snapshot, task_eta_text,
)
from skibo.patrol_hud import PatrolHud, _Win32Window, _foreground_matches, active_client_rect

GEOMETRY = HudGeometry(123, 456, 1280, 720, -1280, 40)
SNAPSHOT = {
    'running': True, 'paused': False, 'elapsed': 65.3, 'info': {'阶段': '巡航'},
    'patrol': {'route_id': '206', 'route_name': '林间巡航', 'points': [[0, 0], [100, 100], [200, 0]],
               'position': [30, 20], 'cursor': 1, 'remaining_routes': 2, 'total_routes': 5,
               'passed_waypoints': 1, 'total_waypoints': 3,
               'eta_seconds': 90.2, 'task_eta_seconds': 450.2},
}


class HudModelTests(unittest.TestCase):
    def test_enabled_by_default_and_preserves_explicit_false(self):
        for config in (None, [], {CONFIG_KEY: False}, {CONFIG_KEY: 'true'}, {CONFIG_KEY: 1}):
            self.assertFalse(hud_enabled(config))
        self.assertTrue(hud_enabled({}))
        self.assertTrue(hud_enabled({CONFIG_KEY: True}))

    def test_missing_values_are_unknown_and_not_zero(self):
        state = project_snapshot({})
        for value in (state.status, state.elapsed, state.route_id, state.route_name,
                      state.eta, state.remaining_routes, state.total_routes):
            self.assertEqual(value, MISSING)
        self.assertEqual(state.task_eta, ESTIMATING)
        self.assertEqual(state.info, '')
        self.assertIsNone(state.position)
        self.assertIsNone(state.cursor)
        self.assertEqual(project_minimap(state).paths, ())
        self.assertEqual(state.action, 'start')

    def test_projection_uses_snapshot_only_and_does_not_invent_eta(self):
        state = project_snapshot(SNAPSHOT)
        self.assertEqual((state.status, state.info, state.elapsed), ('运行中', '', '01:05'))
        self.assertEqual((state.route_id, state.eta, state.remaining_routes), ('206', '约 01:31', '2'))
        self.assertEqual((state.route_name, state.task_eta, state.total_routes), ('林间巡航', '约 8 分', '5'))
        self.assertEqual((state.action, state.button_text), ('stop', '结束'))
        patrol = dict(SNAPSHOT['patrol'], eta_seconds=None, task_eta_seconds=None, remaining_routes=None)
        state = project_snapshot(dict(SNAPSHOT, patrol=patrol, elapsed=9000))
        self.assertEqual(state.eta, MISSING)
        self.assertEqual(state.task_eta, ESTIMATING)
        self.assertEqual(state.remaining_routes, MISSING)

    def test_task_eta_does_not_borrow_route_eta_and_rounds_to_minutes(self):
        for value in (None, -1, float('inf'), float('nan'), '90', True, 10 ** 1000):
            self.assertEqual(task_eta_text(value), ESTIMATING)
        self.assertEqual(task_eta_text(0), '不足 1 分')
        self.assertEqual(task_eta_text(59.9), '不足 1 分')
        self.assertEqual(task_eta_text(60), '约 1 分')
        self.assertEqual(task_eta_text(60.1), '约 2 分')
        for overrides in ({'task_eta_seconds': None}, {'task_eta_seconds': -1}):
            state = project_snapshot(dict(SNAPSHOT, patrol=dict(SNAPSHOT['patrol'], **overrides)))
            self.assertEqual(state.task_eta, ESTIMATING)
            self.assertEqual(state.eta, '约 01:31')
        for lifecycle in ({'running': False}, {'paused': True}):
            self.assertEqual(project_snapshot(dict(SNAPSHOT, **lifecycle)).task_eta, ESTIMATING)

    def test_counts_names_and_errors_are_explicit_and_telemetry_is_quiet(self):
        state = project_snapshot(dict(SNAPSHOT, patrol=dict(
            SNAPSHOT['patrol'], route_name='  很长的\n航线名称  ', remaining_routes=6)))
        self.assertEqual((state.route_name, state.remaining_routes, state.total_routes), ('很长的 航线名称', MISSING, '5'))
        state = project_snapshot(dict(SNAPSHOT, patrol=dict(SNAPSHOT['patrol'], total_routes='5')))
        self.assertEqual((state.remaining_routes, state.total_routes), ('2', MISSING))
        for invalid in (True, 0, -1, 1.5, float('inf')):
            state = project_snapshot(dict(SNAPSHOT, patrol=dict(SNAPSHOT['patrol'], total_routes=invalid)))
            self.assertEqual(state.total_routes, MISSING)
        state = project_snapshot(dict(SNAPSHOT, info={'帧率': 60, '当前坐标': '30,20', 'HUD': '状态读取失败'}))
        self.assertEqual(state.info, '状态读取失败')
        state = project_snapshot(dict(SNAPSHOT, info={'HUD': '状态读取失败', '操作提示': '请到巡航页确认'}))
        self.assertEqual(state.info, '请到巡航页确认')
        self.assertEqual(project_snapshot(SNAPSHOT), project_snapshot(dict(
            SNAPSHOT, elapsed=66, info={'帧率': 61, '阶段': '飞行中'},
            patrol=dict(SNAPSHOT['patrol'], eta_seconds=92))))

    def test_paused_task_still_has_stop_even_when_running_is_false(self):
        state = project_snapshot({'running': False, 'paused': True})
        self.assertEqual((state.status, state.action), ('已暂停', 'stop'))
        idle = project_snapshot({'running': False, 'paused': False})
        self.assertEqual((idle.status, idle.button_text), ('待机', '开始'))

    def test_enabled_and_unknown_stop_only_do_not_fabricate_running(self):
        enabled = project_snapshot({'running': False, 'paused': False, 'enabled': True})
        self.assertEqual((enabled.status, enabled.action), ('已启用', 'stop'))
        self.assertFalse(enabled.running)
        unknown = project_snapshot({'stop_only': True})
        self.assertEqual((unknown.status, unknown.action), ('状态未知', 'stop'))
        self.assertFalse(unknown.running)
        self.assertFalse(unknown.paused)
        self.assertFalse(unknown.enabled)
        self.assertEqual(project_snapshot({'stop_only': 'true'}).action, 'start')

    def test_invalid_numbers_and_coordinates_are_not_rendered_as_facts(self):
        for value in (-1, float('inf'), float('nan'), '12', True, 10 ** 1000):
            self.assertEqual(duration_text(value), MISSING)
        state = project_snapshot({'patrol': {'remaining_routes': 1.5, 'cursor': 100,
                                            'points': [[0, 0], ['5', 3], [20, 20]],
                                            'position': [float('nan'), 0], 'eta_seconds': -1}})
        self.assertIsNone(state.position)
        self.assertIsNone(state.cursor)
        self.assertEqual(state.remaining_routes, MISSING)
        self.assertEqual(state.eta, MISSING)
        self.assertEqual(len(project_minimap(state).paths), 2)
        self.assertEqual(duration_text(0, remaining=True), '00:00')
        self.assertEqual(duration_text(3661), '1:01:01')

    def test_projection_is_detached_from_mutable_provider_values(self):
        points = [[1, 2], [3, 4]]
        position = [1, 2]
        state = project_snapshot({'patrol': {'points': points, 'position': position, 'cursor': 0}})
        points[0][0] = 999
        position[0] = 999
        self.assertEqual(state.points[0], (1.0, 2.0))
        self.assertEqual(state.position, (1.0, 2.0))

    def test_minimap_keeps_aspect_ratio_and_world_y_points_up(self):
        state = project_snapshot({'patrol': {'points': [[0, 0], [100, 100]],
                                             'position': [50, 50], 'cursor': 1}})
        minimap = project_minimap(state)
        first, last = minimap.paths[0]
        self.assertEqual(last[0] - first[0], first[1] - last[1])
        self.assertEqual(minimap.position, (90, 82))
        self.assertEqual(minimap.target, last)
        self.assertLess(last[1], first[1])
        for point in (*minimap.paths[0], minimap.position):
            self.assertTrue(contains(MINIMAP_RECT, *point))

    def test_minimap_degenerate_tiny_and_position_only_are_valid(self):
        for points in ([[0, 0]], [[0, 0], [0, 0]], [[0, 0], [1e-320, 1e-320]]):
            minimap = project_minimap(project_snapshot({'patrol': {'points': points}}))
            self.assertIsNone(minimap.position)
            self.assertTrue(all(contains(MINIMAP_RECT, *point) for path in minimap.paths for point in path))
        minimap = project_minimap(project_snapshot({'patrol': {'position': [12, 40]}}))
        self.assertEqual(minimap.paths, ())
        self.assertEqual(minimap.position, (90, 82))

    def test_bottom_left_placement_uses_client_origin_on_negative_monitor(self):
        self.assertEqual(GEOMETRY.client_rect(), (12, 568, 280, 140))
        self.assertEqual(GEOMETRY.screen_rect(), (-1268, 608, 280, 140))
        moved = replace(GEOMETRY, width=1920, height=1080, screen_left=200, screen_top=100)
        self.assertEqual(moved.screen_rect(), (212, 1028, 280, 140))
        self.assertIsNone(replace(GEOMETRY, width=303).client_rect())
        self.assertIsNone(replace(GEOMETRY, height=163).screen_rect())
        self.assertEqual(replace(GEOMETRY, width=304, height=164).client_rect(), (12, 12, 280, 140))
        self.assertFalse(contains(GEOMETRY.client_rect(), 292, 568))
        self.assertEqual(project_snapshot(SNAPSHOT).height, 140)
        with_error = project_snapshot(dict(SNAPSHOT, info={'HUD': '读取失败'}))
        self.assertEqual(with_error.height, HUD_HEIGHT)
        self.assertEqual(GEOMETRY.client_rect(with_error.height), (12, 568, 280, 140))
        self.assertIsNone(replace(GEOMETRY, height=163).client_rect(with_error.height))
        self.assertLessEqual(HUD_WIDTH * HUD_HEIGHT, 280 * 150)

    def test_geometry_accepts_client_geometry_shape_without_importing_capture(self):
        fields = dict(vars(GEOMETRY), surface_width=1300, surface_height=760, left=10, top=30)
        self.assertEqual(HudGeometry.from_client(SimpleNamespace(**fields)), GEOMETRY)
        self.assertEqual(HudGeometry.from_client(fields), GEOMETRY)
        for invalid in (None, {}, dict(fields, hwnd=0), dict(fields, process_id=True), dict(fields, width=1.5)):
            self.assertIsNone(HudGeometry.from_client(invalid))


class FakeWindow:
    def __init__(self, on_action, on_hidden, on_close):
        self.on_action, self.on_hidden, self.on_close = on_action, on_hidden, on_close
        self.allowed = True
        self.visible = False
        self.closed = False
        self.shows = []
        self.created_thread = threading.current_thread()
        self.closed_thread = None
        self.observed = []
        self.shown = threading.Event()
        self.fail_show = False
        self.quit = False

    def eligible(self, geometry):
        return self.allowed and geometry is not None

    def show(self, geometry, state):
        self.observed.append(active_client_rect(geometry.hwnd))
        if self.fail_show:
            raise RuntimeError('替身显示失败')
        self.shows.append((geometry, state))
        self.visible = True
        self.shown.set()
        return self.allowed

    def hide(self):
        self.visible = False
        self.on_hidden()

    def pump(self):
        return self.quit

    def close(self):
        self.hide()
        self.closed = True
        self.closed_thread = threading.current_thread()


class PatrolHudTests(unittest.TestCase):
    def setUp(self):
        self.windows = []
        self.factory = patch.object(hud_module, '_Win32Window', side_effect=self.make_window).start()
        self.addCleanup(patch.stopall)
        self.config = Mock(return_value={CONFIG_KEY: True})
        self.snapshot = Mock(return_value=SNAPSHOT)
        self.geometry = Mock(return_value=GEOMETRY)
        self.start_callback, self.stop_callback = Mock(), Mock()
        self.hud = PatrolHud(self.snapshot, self.config, self.start_callback, self.stop_callback, self.geometry)
        self.addCleanup(self.dispose)

    def make_window(self, *args):
        window = FakeWindow(*args)
        self.windows.append(window)
        return window

    def dispose(self):
        self.hud.close()
        # 直接调用单次刷新测试不创建线程，测试自行释放注入的替身。
        for window in self.windows:
            if not window.closed:
                window.close()

    def test_disabled_does_not_read_game_or_snapshot_or_construct_window(self):
        self.config.return_value = {CONFIG_KEY: False}
        self.assertFalse(self.hud._refresh())
        self.geometry.assert_not_called()
        self.snapshot.assert_not_called()
        self.factory.assert_not_called()
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))

    def test_no_geometry_or_small_client_does_not_construct_window(self):
        for geometry in (None, replace(GEOMETRY, width=200)):
            self.geometry.return_value = geometry
            self.assertFalse(self.hud._refresh())
        self.factory.assert_not_called()
        self.assertEqual(self.snapshot.call_count, 2)  # 生命周期先隐藏 idle，再查窗口几何。

    def test_idle_explicitly_hides_before_window_lookup_and_manual_has_no_hit_action(self):
        self.snapshot.return_value={'hud_visible':False}
        self.assertFalse(self.hud._refresh())
        self.geometry.assert_not_called();self.factory.assert_not_called()
        self.snapshot.return_value={'hud_visible':True,'manual_observation':{'status':'observing','stage':'按 M 打开地图','current':None}}
        self.assertTrue(self.hud._refresh())
        state=self.windows[-1].shows[-1][1]
        self.assertEqual(state.action,'');self.assertTrue(state.coordinates_only)
        self.windows[-1].on_action('')
        self.start_callback.assert_not_called();self.stop_callback.assert_not_called()

    def test_show_publishes_exclusion_before_display_and_does_not_start(self):
        self.assertTrue(self.hud._refresh())
        window = self.windows[0]
        self.assertEqual(window.observed, [(12, 568, 280, 140)])
        self.assertEqual(active_client_rect(GEOMETRY.hwnd), (12, 568, 280, 140))
        self.assertIsNone(active_client_rect(999))
        self.start_callback.assert_not_called()
        self.stop_callback.assert_not_called()

    def test_move_resize_and_game_replacement_update_exclusion(self):
        self.hud._refresh()
        self.geometry.return_value = replace(GEOMETRY, height=1080, screen_left=200)
        self.hud._refresh()
        self.assertEqual(self.windows[0].observed[-1], (12, 568, 280, 500))
        self.assertEqual(active_client_rect(GEOMETRY.hwnd), (12, 928, 280, 140))
        self.geometry.return_value = replace(GEOMETRY, hwnd=999)
        self.hud._refresh()
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))
        self.assertEqual(active_client_rect(999), GEOMETRY.client_rect())

    def test_error_shares_status_without_changing_exclusion(self):
        self.hud._refresh()
        self.snapshot.return_value = dict(SNAPSHOT, info={'HUD': '读取失败'})
        self.hud._refresh()
        self.assertEqual(active_client_rect(GEOMETRY.hwnd), (12, 568, 280, 140))
        self.snapshot.return_value = SNAPSHOT
        self.hud._refresh()
        self.assertEqual(self.windows[0].observed[-1], (12, 568, 280, 140))
        self.assertEqual(active_client_rect(GEOMETRY.hwnd), (12, 568, 280, 140))

    def test_hide_on_disable_absence_or_foreground_loss_clears_region(self):
        self.hud._refresh()
        window = self.windows[0]
        window.allowed = False
        self.assertFalse(self.hud._refresh())
        self.assertFalse(window.visible)
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))
        window.allowed = True
        self.hud._refresh()
        self.geometry.return_value = None
        self.assertFalse(self.hud._refresh())
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))
        self.geometry.return_value = GEOMETRY
        self.hud._refresh()
        self.config.return_value = {CONFIG_KEY: False}
        self.assertFalse(self.hud._refresh())
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))

    def test_provider_and_display_failures_hide_and_clear(self):
        self.hud._refresh()
        window = self.windows[0]
        self.snapshot.side_effect = RuntimeError('快照失败')
        with self.assertLogs(hud_module.logger, level='ERROR'):
            self.assertFalse(self.hud._refresh())
        self.assertFalse(window.visible)
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))
        self.snapshot.side_effect = None
        self.assertTrue(self.hud._refresh())
        window.fail_show = True
        with self.assertLogs(hud_module.logger, level='ERROR'):
            self.assertFalse(self.hud._refresh())
        self.assertFalse(window.visible)
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))

    def test_start_and_panic_are_only_called_by_explicit_button_callback(self):
        self.snapshot.return_value = {'running': False, 'paused': False}
        self.hud._refresh()
        window = self.windows[0]
        self.start_callback.assert_not_called()
        window.on_action('start')
        self.start_callback.assert_called_once_with()
        self.snapshot.return_value = {'running': False, 'paused': True}
        self.hud._refresh()
        self.stop_callback.assert_not_called()
        # 急停不依赖 provider 可读，也不调用开始回调。
        self.snapshot.side_effect = RuntimeError('快照不可读')
        self.config.side_effect = RuntimeError('配置不可读')
        self.geometry.side_effect = RuntimeError('几何不可读')
        window.on_action('stop')
        self.stop_callback.assert_called_once_with()
        self.start_callback.assert_called_once_with()

    def test_stale_button_does_not_start_after_task_started_or_config_disabled(self):
        self.snapshot.return_value = {'running': False}
        self.hud._refresh()
        window = self.windows[0]
        self.snapshot.return_value = {'running': True}
        window.on_action('start')
        self.start_callback.assert_not_called()
        self.config.return_value = {CONFIG_KEY: False}
        self.hud._refresh()
        window.on_action('stop')
        self.stop_callback.assert_not_called()
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))

    def test_closed_window_cannot_dispatch_and_removes_region_immediately(self):
        self.hud._refresh()
        window = self.windows[0]
        self.hud.close()
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))
        window.on_action('stop')
        self.stop_callback.assert_not_called()
        self.assertFalse(self.hud._refresh())

    def test_multiple_instances_do_not_clear_each_others_exclusion(self):
        self.hud._refresh()
        second = PatrolHud(self.snapshot, self.config, Mock(), Mock(), self.geometry)
        self.addCleanup(second.close)
        second._refresh()
        self.hud.close()
        self.assertEqual(active_client_rect(GEOMETRY.hwnd), GEOMETRY.client_rect())
        second.close()
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))

    def test_worker_start_is_idempotent_and_close_joins_and_releases(self):
        made = threading.Event()
        original = self.make_window

        def factory(*args):
            result = original(*args)
            made.set()
            return result

        self.factory.side_effect = factory
        self.hud.start()
        self.assertTrue(made.wait(2))
        self.assertTrue(self.windows[0].shown.wait(2))
        thread = self.hud._thread
        self.hud.start()
        self.assertIs(self.hud._thread, thread)
        self.hud.close()
        self.hud.close()
        self.assertFalse(thread.is_alive())
        self.assertTrue(self.windows[0].closed)
        self.assertIs(self.windows[0].created_thread, thread)
        self.assertIs(self.windows[0].closed_thread, thread)
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))
        self.assertIsNone(self.hud._window)
        self.hud.start()
        self.assertFalse(thread.is_alive())
        self.factory.assert_called_once()

    def test_close_caps_join_and_returns_false_while_worker_is_alive(self):
        self.hud._refresh()
        worker = self.hud._thread = Mock()
        worker.is_alive.return_value = True
        with patch.object(hud_module.time, 'monotonic', side_effect=(10., 10.25)):
            self.assertFalse(self.hud.close(timeout=20))
        worker.join.assert_called_once_with(timeout=.75)
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))
        self.windows[0].on_action('stop')
        self.stop_callback.assert_not_called()
        worker.is_alive.return_value = False
        self.assertTrue(self.hud.close(timeout=0))

    def test_blocked_snapshot_does_not_block_close_or_republish_region(self):
        entered, release = threading.Event(), threading.Event()

        def snapshot():
            entered.set()
            release.wait(3)
            return SNAPSHOT

        self.snapshot.side_effect = snapshot
        try:
            self.hud.start()
            self.assertTrue(entered.wait(1))
            self.assertFalse(self.hud.close(timeout=.01))
            self.assertIsNone(active_client_rect(GEOMETRY.hwnd))
        finally:
            release.set()
            self.hud._thread.join(2)
        self.assertTrue(self.hud.close())
        self.assertTrue(self.windows[0].closed)
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))
        self.start_callback.assert_not_called()
        self.stop_callback.assert_not_called()

    def test_stop_only_snapshot_keeps_stop_dispatch_without_start(self):
        self.snapshot.return_value = {'stop_only': True, 'info': {'HUD': '状态读取失败'}}
        self.assertTrue(self.hud._refresh())
        window = self.windows[0]
        self.assertEqual(window.shows[-1][1].action, 'stop')
        window.on_action('start')
        self.start_callback.assert_not_called()
        self.snapshot.side_effect = RuntimeError('仍不可读')
        window.on_action('stop')
        self.stop_callback.assert_called_once_with()

    def test_disabled_loop_waits_half_second_without_native_imports(self):
        class StopAfterWait:
            def __init__(self):
                self.stopped = False
                self.delays = []

            def is_set(self):
                return self.stopped

            def set(self):
                self.stopped = True

            def wait(self, delay):
                self.delays.append(delay)
                self.stopped = True

        self.config.return_value = {CONFIG_KEY: False}
        stop = self.hud._stop = StopAfterWait()
        with patch.object(hud_module.time, 'monotonic', return_value=100):
            self.hud._loop()
        self.assertEqual(stop.delays, [0.5])
        self.factory.assert_not_called()
        self.geometry.assert_not_called()

    def test_callback_rejection_and_exception_remain_visible_until_success(self):
        self.hud._refresh()
        self.stop_callback.return_value = {'ok': False, 'error': '主启动门控拒绝'}
        with self.assertLogs(hud_module.logger, level='ERROR'):
            self.windows[0].on_action('stop')
        self.hud._refresh()
        self.assertIn('主启动门控拒绝', self.windows[0].shows[-1][1].info)
        self.stop_callback.return_value = None
        self.windows[0].on_action('stop')
        self.hud._refresh()
        self.assertEqual(self.windows[0].shows[-1][1].info, '')

    def test_worker_quit_and_callback_exceptions_are_contained(self):
        self.hud._refresh()
        self.stop_callback.side_effect = ValueError('急停回调失败')
        with self.assertLogs(hud_module.logger, level='ERROR'):
            self.windows[0].on_action('stop')
        self.windows[0].quit = True
        self.hud._loop()
        self.assertTrue(self.windows[0].closed)
        self.assertIsNone(active_client_rect(GEOMETRY.hwnd))


# 以下值为离线替身常量，测试不导入 pywin32，也不会创建真实窗口。
CON = SimpleNamespace(
    WS_EX_TOOLWINDOW=0x80, WS_EX_NOACTIVATE=0x8000000, WS_EX_LAYERED=0x80000, WS_POPUP=0x80000000,
    LWA_ALPHA=2, ANTIALIASED_QUALITY=4, WM_NCHITTEST=0x84, HTTRANSPARENT=-1, HTCLIENT=1,
    SWP_NOACTIVATE=0x10, SWP_NOOWNERZORDER=0x200, SWP_SHOWWINDOW=0x40,
    SWP_NOMOVE=2, SWP_NOSIZE=1, SW_HIDE=0, HWND_TOPMOST=-1, HWND_NOTOPMOST=-2,
    WM_MOUSEACTIVATE=0x21, MA_NOACTIVATE=3, WM_ERASEBKGND=0x14, WM_PAINT=0xF,
    WM_LBUTTONDOWN=0x201, WM_LBUTTONUP=0x202, WM_MOUSEMOVE=0x200,
    WM_MOUSELEAVE=0x2A3, WM_CANCELMODE=0x1F, WM_CAPTURECHANGED=0x215,
    WM_SHOWWINDOW=0x18, WM_CLOSE=0x10, WM_NCDESTROY=0x82,
    TME_LEAVE=2, MK_LBUTTON=1, IDC_ARROW=32512, PS_SOLID=0, NULL_BRUSH=5,
    TRANSPARENT=1, DT_LEFT=0, DT_VCENTER=4, DT_SINGLELINE=0x20,
    DT_END_ELLIPSIS=0x8000, DT_NOPREFIX=0x800, DT_CENTER=1,
)


def native_mocks():
    gui = Mock(spec=[
        'IsWindow', 'IsWindowVisible', 'IsIconic', 'GetForegroundWindow',
        'WNDCLASS', 'LOGFONT', 'LoadCursor', 'RegisterClass', 'UnregisterClass',
        'CreateSolidBrush', 'CreatePen', 'CreateFontIndirect', 'CreateWindowEx',
        'SetLayeredWindowAttributes', 'CreateRoundRectRgn', 'SetWindowRgn',
        'DeleteObject', 'DestroyWindow', 'SetWindowPos', 'ShowWindow', 'InvalidateRect',
        'PumpWaitingMessages', '_TrackMouseEvent', 'DefWindowProc',
        'BeginPaint', 'SaveDC', 'FillRect', 'SelectObject', 'SetBkMode', 'GetStockObject',
        'RoundRect', 'SetTextColor', 'DrawText', 'Polyline', 'Ellipse', 'RestoreDC', 'EndPaint',
    ])
    gui.IsWindow.return_value = True
    gui.IsWindowVisible.return_value = True
    gui.IsIconic.return_value = False
    gui.GetForegroundWindow.return_value = GEOMETRY.hwnd
    gui.WNDCLASS.side_effect = SimpleNamespace
    gui.LOGFONT.side_effect = SimpleNamespace
    gui.CreateWindowEx.return_value = 9999
    handles = count(1)
    for method in (gui.CreateSolidBrush, gui.CreatePen, gui.CreateFontIndirect):
        method.side_effect = lambda *args: next(handles)
    gui.CreateRoundRectRgn.return_value = 900
    gui.SetWindowRgn.return_value = None
    gui.BeginPaint.return_value = (20, 'paint')
    gui.SaveDC.return_value = 1
    gui.DefWindowProc.return_value = 0
    gui.PumpWaitingMessages.return_value = False
    api = SimpleNamespace(GetModuleHandle=Mock(return_value=100), RGB=lambda r, g, b: r | g << 8 | b << 16)
    process = SimpleNamespace(GetWindowThreadProcessId=Mock(return_value=(111, GEOMETRY.process_id)))
    return api, CON, gui, process


class NativeWindowTests(unittest.TestCase):
    def setUp(self):
        self.native = native_mocks()
        self.api, self.con, self.gui, self.process = self.native
        self.action, self.hidden, self.closed = Mock(), Mock(), Mock()
        self.window = _Win32Window(self.action, self.hidden, self.closed, native=self.native)
        self.addCleanup(self.window.close)

    @staticmethod
    def packed(x, y):
        return (x & 0xFFFF) | ((y & 0xFFFF) << 16)

    def mouse(self, message, x=BUTTON_RECT[0] + 10, y=BUTTON_RECT[1] + 10, flags=0):
        return self.window._wndproc(9999, message, flags, self.packed(x, y))

    def test_foreground_same_game_process_required_and_hidden_minimized_rejected(self):
        self.assertTrue(_foreground_matches(GEOMETRY, self.gui, self.process))
        self.gui.GetForegroundWindow.return_value = 789
        self.assertTrue(_foreground_matches(GEOMETRY, self.gui, self.process))
        self.process.GetWindowThreadProcessId.side_effect = lambda hwnd: (1, 456 if hwnd == 123 else 777)
        self.assertFalse(_foreground_matches(GEOMETRY, self.gui, self.process))
        self.process.GetWindowThreadProcessId.side_effect = None
        self.gui.IsIconic.return_value = True
        self.assertFalse(self.window.show(GEOMETRY, project_snapshot(SNAPSHOT)))
        self.gui.CreateWindowEx.assert_not_called()
        self.gui.IsIconic.return_value = False
        self.gui.IsWindowVisible.return_value = False
        self.assertFalse(self.window.eligible(GEOMETRY))
        self.gui.IsWindowVisible.return_value = True
        self.process.GetWindowThreadProcessId.return_value = (1, 0)
        self.assertFalse(self.window.eligible(GEOMETRY))

    def test_tool_window_is_nonactivating_and_only_its_own_window_is_moved(self):
        self.gui.CreateWindowEx.assert_not_called()
        self.assertTrue(self.window.show(GEOMETRY, project_snapshot(SNAPSHOT)))
        args = self.gui.CreateWindowEx.call_args.args
        self.assertEqual(args[0], CON.WS_EX_TOOLWINDOW | CON.WS_EX_NOACTIVATE | CON.WS_EX_LAYERED)
        self.assertEqual(args[3], CON.WS_POPUP)
        self.assertEqual(args[4:8], (-1268, 608, 280, 140))
        self.assertEqual(args[8], 0)
        self.assertEqual(self.mouse(CON.WM_MOUSEACTIVATE), CON.MA_NOACTIVATE)
        position = self.gui.SetWindowPos.call_args.args
        self.assertEqual(position[0:2], (9999, CON.HWND_TOPMOST))
        self.assertTrue(position[-1] & CON.SWP_NOACTIVATE)
        self.gui.SetLayeredWindowAttributes.assert_called_once_with(9999, 0, hud_module._HUD_ALPHA, CON.LWA_ALPHA)
        self.gui.SetWindowRgn.assert_called_once_with(9999, 900, False)
        self.gui.DeleteObject.assert_not_called()
        self.action.assert_not_called()

    def test_only_button_hit_tests_as_client_without_synthesizing_input(self):
        self.window.show(GEOMETRY, project_snapshot(SNAPSHOT))
        left, top, _, _ = GEOMETRY.screen_rect()
        self.assertEqual(self.mouse(CON.WM_NCHITTEST, left + 20, top + 80), CON.HTTRANSPARENT)
        x, y, width, _ = BUTTON_RECT
        self.assertEqual(self.mouse(CON.WM_NCHITTEST, left + x + 1, top + y + 1), CON.HTCLIENT)
        self.assertEqual(self.mouse(CON.WM_NCHITTEST, left + x + width, top + y), CON.HTTRANSPARENT)
        self.window.hide()
        self.assertEqual(self.mouse(CON.WM_NCHITTEST, left + x + 1, top + y + 1), CON.HTTRANSPARENT)
        self.action.assert_not_called()

    def test_telemetry_updates_repaint_without_repositioning_or_reasserting_topmost(self):
        state = project_snapshot(SNAPSHOT)
        self.window.show(GEOMETRY, state)
        self.gui.SetWindowPos.reset_mock()
        self.gui.InvalidateRect.reset_mock()
        self.window.show(GEOMETRY, state)
        self.gui.SetWindowPos.assert_not_called()
        self.gui.InvalidateRect.assert_not_called()
        self.window.show(GEOMETRY, replace(state, elapsed='01:06'))
        self.gui.SetWindowPos.assert_not_called()
        self.gui.InvalidateRect.assert_not_called()
        self.window.show(GEOMETRY, replace(state, task_eta='约 7 分'))
        self.gui.SetWindowPos.assert_not_called()
        self.gui.InvalidateRect.assert_called_once_with(9999, None, False)
        self.window.show(replace(GEOMETRY, screen_top=80), state)
        self.gui.SetWindowPos.assert_called_once()
        self.window.hide()
        self.gui.SetWindowPos.reset_mock()
        self.window.show(GEOMETRY, state)
        self.gui.SetWindowPos.assert_called_once()

    def test_hide_removes_topmost_and_clears_region_notification(self):
        self.window.show(GEOMETRY, project_snapshot(SNAPSHOT))
        self.window.hide()
        self.gui.ShowWindow.assert_called_once_with(9999, CON.SW_HIDE)
        args = self.gui.SetWindowPos.call_args.args
        self.assertEqual(args[:2], (9999, CON.HWND_NOTOPMOST))
        self.assertTrue(args[-1] & CON.SWP_NOACTIVATE)
        self.hidden.assert_called()
        self.assertFalse(self.window._shown)

    def test_pump_hides_immediately_when_game_loses_foreground(self):
        self.window.show(GEOMETRY, project_snapshot(SNAPSHOT))
        self.gui.GetForegroundWindow.return_value = 0
        self.assertFalse(self.window.pump())
        self.assertFalse(self.window._shown)
        self.gui.ShowWindow.assert_called_once_with(9999, CON.SW_HIDE)
        self.hidden.assert_called()

    def test_injected_native_never_enters_real_dpi_context(self):
        with patch.object(hud_module, '_physical_pixels', side_effect=AssertionError('禁止真实 DPI API')):
            self.window.show(GEOMETRY, project_snapshot(SNAPSHOT))
            self.window.pump()
            self.window.hide()
            self.window.close()

    def test_foreground_change_during_show_withdraws_topmost(self):
        self.gui.GetForegroundWindow.side_effect = (GEOMETRY.hwnd, 0)
        self.assertFalse(self.window.show(GEOMETRY, project_snapshot(SNAPSHOT)))
        self.assertFalse(self.window._shown)
        self.assertEqual(self.gui.SetWindowPos.call_args.args[1], CON.HWND_NOTOPMOST)

    def test_only_complete_inside_button_click_dispatches_start_or_stop(self):
        self.window.show(GEOMETRY, project_snapshot({'running': False}))
        self.mouse(CON.WM_LBUTTONUP)
        self.mouse(CON.WM_LBUTTONDOWN, x=0, y=0)
        self.mouse(CON.WM_LBUTTONUP)
        self.action.assert_not_called()
        self.mouse(CON.WM_LBUTTONDOWN)
        self.mouse(CON.WM_LBUTTONUP)
        self.action.assert_called_once_with('start')
        self.window.show(GEOMETRY, project_snapshot({'running': False, 'paused': True}))
        self.mouse(CON.WM_LBUTTONDOWN)
        self.mouse(CON.WM_LBUTTONUP)
        self.assertEqual([call.args[0] for call in self.action.call_args_list], ['start', 'stop'])

    def test_leave_drag_hide_state_change_and_geometry_change_cancel_pressed_button(self):
        self.window.show(GEOMETRY, project_snapshot(SNAPSHOT))
        for message, x, y in ((CON.WM_MOUSELEAVE, 30, 180), (CON.WM_CANCELMODE, 30, 180),
                              (CON.WM_MOUSEMOVE, 0, 0), (CON.WM_CAPTURECHANGED, 30, 180)):
            self.mouse(CON.WM_LBUTTONDOWN)
            self.mouse(message, x=x, y=y, flags=CON.MK_LBUTTON)
            self.mouse(CON.WM_LBUTTONUP)
        self.mouse(CON.WM_LBUTTONDOWN)
        self.window.show(GEOMETRY, project_snapshot({'running': False}))
        self.mouse(CON.WM_LBUTTONUP)
        self.mouse(CON.WM_LBUTTONDOWN)
        self.window.show(replace(GEOMETRY, screen_top=100), project_snapshot({'running': False}))
        self.mouse(CON.WM_LBUTTONUP)
        self.mouse(CON.WM_LBUTTONDOWN)
        self.window.hide()
        self.mouse(CON.WM_LBUTTONUP)
        self.action.assert_not_called()
        self.assertEqual(_Win32Window._mouse_point(self.packed(-2, -10)), (-2, -10))

    def test_paint_uses_route_and_position_without_capture_and_releases_dc(self):
        self.window.show(GEOMETRY, project_snapshot(SNAPSHOT))
        self.window._wndproc(9999, CON.WM_PAINT, 0, 0)
        self.assertEqual(self.gui.Polyline.call_count, 3)
        self.assertEqual(self.gui.Ellipse.call_count, 5)
        texts = [call.args[1] for call in self.gui.DrawText.call_args_list]
        for text in ('206 · 林间巡航', '1/3', '2/5', '约 8 分', '结束'):
            self.assertIn(text, texts)
        for removed in ('本线剩余', '位置', '已用', '阶段', '01:31', '剩余含当前航线', '任务剩余 / 总条数'):
            self.assertFalse(any(removed in text for text in texts))
        for call in self.gui.DrawText.call_args_list:
            left, top, right, bottom = call.args[3]
            self.assertTrue(0 <= left < right <= HUD_WIDTH)
            self.assertTrue(0 <= top < bottom <= HUD_HEIGHT)
            self.assertTrue(call.args[4] & CON.DT_END_ELLIPSIS)
        self.gui.RestoreDC.assert_called_once_with(20, 1)
        self.gui.EndPaint.assert_called_once_with(9999, 'paint')
        self.action.assert_not_called()

    def test_error_replaces_status_without_resizing_or_hiding_metrics(self):
        state = project_snapshot(SNAPSHOT)
        self.window.show(GEOMETRY, state)
        self.gui.SetWindowPos.reset_mock()
        error = replace(state, info='启动未接受，请到巡航页确认')
        self.window.show(GEOMETRY, error)
        self.gui.CreateWindowEx.assert_called_once()
        self.gui.SetWindowPos.assert_not_called()
        self.window._paint(9999)
        texts = [call.args[1] for call in self.gui.DrawText.call_args_list]
        self.assertIn(error.info, texts)
        self.assertNotIn(state.status, texts)
        self.assertIn('1/3', texts)
        self.assertIn('2/5', texts)
        self.assertTrue(all(call.args[3][3] <= HUD_HEIGHT for call in self.gui.DrawText.call_args_list))
        self.window.show(GEOMETRY, state)
        self.gui.DrawText.reset_mock()
        self.window._paint(9999)
        texts = [call.args[1] for call in self.gui.DrawText.call_args_list]
        self.assertNotIn(error.info, texts)
        self.assertIn(state.status, texts)

    def test_theme_tracks_display_palette_without_recreating_window_or_leaking_gdi(self):
        state = project_snapshot(SNAPSHOT)
        self.window.show(GEOMETRY, state)
        before = dict(self.window._colors)
        old_handles = tuple(self.window._color_resources)
        self.gui.SetWindowPos.reset_mock()
        light = project_snapshot(dict(SNAPSHOT, appearance={'theme': 'light', 'palette': 'neutral'}))
        self.window.show(GEOMETRY, light)
        self.assertNotEqual(before['background'], self.window._colors['background'])
        self.assertNotEqual(before['primary'], self.window._colors['primary'])
        self.gui.CreateWindowEx.assert_called_once()
        self.gui.SetWindowPos.assert_not_called()
        self.assertEqual([call.args[0] for call in self.gui.DeleteObject.call_args_list], list(old_handles))
        resources = tuple(self.window._resources)
        self.window.show(GEOMETRY, light)
        self.assertEqual(tuple(self.window._resources), resources)
        self.window.close()
        released = [call.args[0] for call in self.gui.DeleteObject.call_args_list]
        self.assertEqual(len(released), len(set(released)))
        self.assertEqual(set(released), set(old_handles) | set(resources))

    def test_close_destroys_window_class_and_every_drawing_resource_once(self):
        self.window.show(GEOMETRY, project_snapshot(SNAPSHOT))
        resources = tuple(self.window._resources)
        self.window.close()
        self.window.close()
        self.gui.DestroyWindow.assert_called_once_with(9999)
        self.gui.UnregisterClass.assert_called_once()
        self.assertEqual([call.args[0] for call in self.gui.DeleteObject.call_args_list], list(resources))
        self.assertEqual(len(resources), len(set(resources)))
        self.assertNotIn(900, resources)  # 圆角区域成功后由系统持有。
        self.assertEqual(self.window.hwnd, 0)
        self.action.assert_not_called()

    def test_partial_creation_failure_releases_registered_class_and_resources(self):
        self.gui.CreateWindowEx.side_effect = RuntimeError('创建失败')
        with self.assertRaisesRegex(RuntimeError, '创建失败'):
            self.window.show(GEOMETRY, project_snapshot(SNAPSHOT))
        self.gui.UnregisterClass.assert_called_once()
        resource_count = sum(method.call_count for method in (
            self.gui.CreateSolidBrush, self.gui.CreatePen, self.gui.CreateFontIndirect))
        self.assertEqual(self.gui.DeleteObject.call_count, resource_count)
        self.gui.DestroyWindow.assert_not_called()

    def test_rounding_failure_releases_region_and_created_window(self):
        self.gui.SetWindowRgn.side_effect = RuntimeError('设置圆角失败')
        with self.assertRaisesRegex(RuntimeError, '设置圆角失败'):
            self.window.show(GEOMETRY, project_snapshot(SNAPSHOT))
        self.gui.DestroyWindow.assert_called_once_with(9999)
        deleted = [call.args[0] for call in self.gui.DeleteObject.call_args_list]
        self.assertEqual(deleted[0], 900)
        resource_count = sum(method.call_count for method in (
            self.gui.CreateSolidBrush, self.gui.CreatePen, self.gui.CreateFontIndirect))
        self.assertEqual(len(deleted), resource_count + 1)
        self.assertEqual(len(set(deleted)), len(deleted))
        self.assertEqual(self.window.hwnd, 0)

    def test_native_close_clears_lifecycle_without_invoking_task_stop(self):
        self.window.show(GEOMETRY, project_snapshot(SNAPSHOT))
        self.window._wndproc(9999, CON.WM_CLOSE, 0, 0)
        self.closed.assert_called_once_with()
        self.action.assert_not_called()


if __name__ == '__main__':
    unittest.main()
