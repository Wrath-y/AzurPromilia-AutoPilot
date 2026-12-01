"""桌面宿主的巡航 HUD 适配；只读任务状态与显示开关，不初始化任务或截图。

在 app_desktop 既有 try 内创建 HudHost(runtime, app.state.api).start()，
在对应 finally 内、runtime.shutdown() 之前调用 close()。默认 Mock/readonly
不创建控制线程，真引擎关闭开关时只保留 PatrolHud 的低频配置轮询。
实际 Config.file_path 的关闭值也会撤掉旧宿主显示，不重载其他执行参数。
本模块不替宿主改写配置，也不绕过 Api.command('start') 的启动门控。
ETA 优先读取 _hud_source_fixes 的同路线源帧位置；旧 trajectory 仅接受显式
route_id/captured_at，capture_timestamp 可能是处理/预测时刻，不能用于估速。
任务 ETA 只含本轮计划的剩余航段和升降，不含未知传送、重试等待；缺证据未知。
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
from pathlib import Path
from statistics import median
import threading
import time

from skibo.hud_model import CONFIG_KEY, HudGeometry, hud_enabled
from skibo.patrol_hud import PatrolHud, _default_geometry, _window_geometry
from src.core.file_util import read_json_file
from viewer.result import published_waypoints

_CONFIG_POLL_SECONDS = .5
_APPEARANCE_POLL_SECONDS = .5
_MAX_CONFIG_BYTES = 1024 * 1024


def _system_theme():
    """只读 Windows 应用主题，与 WebView 的系统明暗偏好对应。"""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r'Software\Microsoft\Windows\CurrentVersion\Themes\Personalize',
                            0, winreg.KEY_READ) as key:
            value, _ = winreg.QueryValueEx(key, 'AppsUseLightTheme')
        return 'light' if type(value) is int and value == 1 else 'dark'
    except (ImportError, OSError):
        return 'dark'


def _mapping(value):
    return dict(value) if isinstance(value, Mapping) else {}


def _sequence(value):
    return list(value) if isinstance(value, (list, tuple)) else []


def _route_id(row):
    return row.get('route_id') or row.get('id')


def _index(value):
    return value if type(value) is int and value >= 0 else None


def _xy(value):
    if isinstance(value, Mapping):
        value = [value.get('x'), value.get('y')]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    result = []
    for number in value:
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            return None
        try:
            number = float(number)
        except (ValueError, OverflowError):
            return None
        if not math.isfinite(number) or abs(number) > 1e12:
            return None
        result.append(number)
    return result


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except (ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _source_motion(task, report, route_id):
    """源帧短窗中位速度；不消费速度面板、处理时间或预测轨迹。"""
    units = _finite(report.get('units_per_meter', getattr(task, '_patrol_units', None)))
    trajectory = getattr(task, '_hud_source_fixes', report.get('trajectory'))
    if units is None or units <= 0 or not isinstance(trajectory, (list, tuple)):
        return None
    now, samples = time.perf_counter(), []
    # 最多八个点、十秒短窗；遇到换线/失效证据就断开，不跨缺口估速。
    for source in reversed(trajectory[-8:]):
        row = _mapping(source)
        stamp, position = _finite(row.get('captured_at')), _xy(row)
        if (str(row.get('route_id')) != route_id or stamp is None or position is None
                or not 0 <= now - stamp <= 10 or row.get('trajectory_eligible') is False
                or row.get('kind') in ('estimated', 'predicted', 'teleport')
                or row.get('stage') == 'preflight'):
            break
        if samples and not 0 < samples[-1][0] - stamp <= 2:
            break
        samples.append((stamp, position))
    if len(samples) < 3:
        return None
    samples.reverse()
    if now - samples[-1][0] > 2 or samples[-1][0] - samples[0][0] < 2:
        return None
    if math.dist(samples[0][1], samples[-1][1]) <= 0:
        return None
    speeds = [math.dist(second[1], first[1]) / units / (second[0] - first[0])
              for first, second in zip(samples, samples[1:])]
    if not all(math.isfinite(speed) and 1 <= speed <= 30 for speed in speeds):
        return None
    return samples[-1][1], units, median(speeds)


def _entries_eta(entries, position, units, speed, *, completed=(), offset=0):
    points = [_xy(entry) for entry in entries]
    if not points or any(point is None for point in points):
        return None
    # 飞行实测速率不能冒充剩余陆行段速度；混合路线等待可用的独立依据。
    if any(_mapping(entry).get('ground_arrival') for entry in entries):
        return None
    distance = (math.dist(position, points[0]) if position is not None else 0.) + sum(
        math.dist(first, second) for first, second in zip(points, points[1:]))
    altitude = 0.0
    for index, entry in enumerate(entries, offset):
        seconds = _finite(_mapping(entry).get('altitude_seconds', 0))
        if seconds is None or abs(seconds) > 15:
            return None
        if index not in completed:
            altitude += abs(seconds)
    eta = distance / units / speed + altitude
    return eta if math.isfinite(eta) else None


def _patrol_eta(task, report, patrol, entries, planned, route_index):
    """本线与整任务分开粗估；不把地图目录或两条路线间的直线算作计划。"""
    cursor = patrol['cursor']
    motion = _source_motion(task, report, patrol['route_id'])
    completed = getattr(task, '_patrol_altitude_done', ())
    if cursor is None or motion is None or not isinstance(completed, (set, frozenset, list, tuple)):
        return None, None
    position, units, speed = motion
    route_eta = _entries_eta(entries[cursor:], position, units, speed,
                             completed=completed, offset=cursor)
    if route_eta is None or patrol['remaining_routes'] is None:
        return route_eta, None
    if patrol['remaining_routes'] == 1:
        return route_eta, route_eta
    if (route_index is None or len(planned) != patrol['total_routes']
            or route_index >= len(planned)
            or str(planned[route_index].get('route_id')) != patrol['route_id']):
        return route_eta, None
    task_eta = route_eta
    for route in planned[route_index + 1:]:
        remaining = _sequence(route.get('route_entries') or route.get('waypoints') or route.get('points'))
        # 后续路线从其自身起点计算；TP加载、重试和定位等待没有稳定预测值。
        seconds = _entries_eta(remaining, None, units, speed)
        if seconds is None:
            return route_eta, None
        task_eta += seconds
    return route_eta, task_eta if math.isfinite(task_eta) else None


def _empty_patrol():
    return {'route_id': None, 'route_name': None, 'points': [], 'position': None, 'cursor': None,
            'remaining_routes': None, 'total_routes': None, 'passed_waypoints': None,
            'total_waypoints': None, 'eta_seconds': None, 'task_eta_seconds': None}


def _lifecycle_snapshot(runtime):
    result, errors = {}, []
    try:
        base = runtime.snapshot()
        if not isinstance(base, Mapping):
            raise ValueError('基础快照不是对象')
        result.update((key, base[key]) for key in ('running', 'paused', 'enabled', 'elapsed', 'input_track_pose') if key in base)
        try:
            info = base.get('info')
            result['info'] = deepcopy(info) if isinstance(info, Mapping) else info
        except Exception as exc:
            errors.append(str(exc))
    except Exception as exc:
        errors.append(str(exc))
        # 只读已存在的生命周期字段；不能用 enabled 推测 running。
        for key in ('enabled', 'paused'):
            try:
                value = getattr(getattr(runtime, 'task', None), key, None)
                if type(value) is bool:
                    result[key] = value
            except Exception:
                pass
    if not any(type(result.get(key)) is bool for key in ('running', 'enabled')) and result.get('paused') is not True:
        result['stop_only'] = True
    result['patrol'] = _empty_patrol()
    if errors:
        result['info'] = {'HUD': '状态读取失败：' + '；'.join(errors)}
    return result


def patrol_snapshot(runtime) -> dict:
    """复制轻量内存字段；路线投影失败时仍保留基础生命周期和急停入口。"""
    result = _lifecycle_snapshot(runtime)
    report = getattr(getattr(runtime, 'task', None), '_first_report', None)
    if isinstance(report, Mapping) and report.get('finalized') is True:
        from viewer.result import project_result
        final = project_result(report, run_id='', map_id='', map_name='', modified=0, route_ids=[])
        if final is not None and final['outcome'] == 'failure':
            message = str(report.get('status') or final['reason']).split(':', 1)[-1].strip()
            for prefix in ('安全停止：', '键鼠执行失败：', '输入被中断：'):
                if prefix in message:
                    message = message.split(prefix, 1)[-1].strip()
            result['info'] = {**_mapping(result.get('info')), 'HUD': message}
    try:
        return _project_patrol(runtime, result)
    except Exception as exc:
        result['patrol'] = _empty_patrol()
        result['info'] = {'HUD': f'状态读取失败：{exc}', **_mapping(result.get('info'))}
        return result


def _project_patrol(runtime, result):
    # 剩余路线数包含当前路线；不按同一路线重启产生的完成记录扣减。
    patrol = result['patrol']
    task = getattr(runtime, 'task', None)
    if task is None or not any(result.get(key) is True for key in ('running', 'paused', 'enabled')):
        return result
    source_report = getattr(task, '_first_report', None)
    report = _mapping(source_report)
    if report.get('finalized') is True:
        return result
    current = _mapping(report.get('current_route'))
    task_route = getattr(task, '_patrol_active_route_id', None)
    route_id = _route_id(current) or task_route
    if not isinstance(route_id, (str, int)) or isinstance(route_id, bool) or not str(route_id):
        return result
    # 路线切换的几个赋值不共享锁；不把旧路线和新位置混成一张快照。
    if task_route is not None and str(task_route) != str(route_id):
        return result
    patrol['route_id'] = str(route_id)
    planned = [_mapping(row) for row in _sequence(report.get('planned_routes'))]
    route = next((row for row in planned if str(_route_id(row)) == str(route_id)), {})
    active = _mapping(report.get('active_route'))
    if str(_route_id(active)) != str(route_id):
        active = {}
    route_source = _mapping(report.get('route_source'))
    if str(route_source.get('route_id')) != str(route_id):
        route_source = {}
    patrol['route_name'] = next((name.strip() for name in (
        current.get('name'), active.get('name'), route.get('name'), route_source.get('name'))
        if isinstance(name, str) and name.strip()), None)
    entries = _sequence(active.get('route_entries') or active.get('waypoints') or active.get('points'))
    if not entries:
        entries = _sequence(route.get('waypoints'))
    if not entries:
        # 单线报告的 planned_route 直接是 x/y 航点；多线摘要没有 x/y，不作坐标。
        candidate = _sequence(report.get('route_entries') or report.get('planned_route'))
        if candidate and any(_xy(row) is not None for row in candidate):
            entries = candidate
    patrol['points'] = [None if _mapping(row).get('departure_ref') else _xy(row) for row in entries]
    patrol['total_waypoints'] = len(entries) or None
    # 当前目标cursor含跳过点，不能冒充已通过；仅消费当前路线的到点记录。
    autopilot = _mapping(report.get('autopilot'))
    passed = report.get('run_passed')
    if (str(autopilot.get('route_id')) == str(route_id) and isinstance(passed, list)):
        patrol['passed_waypoints'] = sum(status == 'reached' for status, _ in
                                         published_waypoints(entries, passed, route_id).values())
    cursor = _index(report.get('route_cursor'))
    if cursor is not None and cursor < len(entries):
        target = report.get('current_target')
        if target is None or _xy(target) == patrol['points'][cursor]:
            patrol['cursor'] = cursor
    if 'input_track_pose' in result or getattr(task, '_input_track_display', None) is not None:
        pose = _mapping(result.get('input_track_pose'))
        if (result.get('running') is True and result.get('paused') is not True
                and pose.get('map_id') == getattr(task, '_patrol_map_id', None)
                and pose.get('route_id') == route_id and pose.get('source') == 'input_track_sift'
                and time.time()*1000 < pose.get('expires_at_ms', 0)):
            patrol['position'], patrol['heading'] = _xy(pose), _finite(pose.get('heading'))
    else:
        patrol['position'] = _xy(getattr(task, '_special_pose', None))
    index = _index(current.get('index'))
    # planned_routes 在任务选线后建立；不能回读全图航线库充当本轮总数。
    total = len(planned) if planned else _index(getattr(task, '_patrol_route_total', None))
    if total is not None and total > 0:
        patrol['total_routes'] = total
    planned_index = next((i for i, row in enumerate(planned)
                          if str(_route_id(row)) == str(route_id)), None)
    if planned:
        index = planned_index if index is None or index == planned_index else None
    if index is not None and total is not None and index < total:
        patrol['remaining_routes'] = total - index
    if result.get('running') is True and result.get('paused') is not True:
        patrol['eta_seconds'], patrol['task_eta_seconds'] = _patrol_eta(
            task, report, patrol, entries, planned, index)
    # 任务可能恰在本轮读取中替换报告/路线；下次轮询再展示完整状态。
    if (getattr(runtime, 'task', None) is not task
            or getattr(task, '_first_report', None) is not source_report
            or getattr(task, '_patrol_active_route_id', None) != task_route
            or _mapping(_mapping(source_report).get('current_route')) != current):
        result['patrol'] = _empty_patrol()
    return result


class HudHost:
    """只在显式真引擎、可写宿主中持有 HUD；回调错误作为 HUD info 可见。"""

    def __init__(self, runtime, api, *, hud_factory=None, geometry_provider=None, system_theme_reader=None):
        self.runtime, self.api = runtime, api
        self._factory = PatrolHud if hud_factory is None else hud_factory
        self._geometry_provider = geometry_provider if geometry_provider is not None else self.geometry
        self._system_theme_reader = _system_theme if system_theme_reader is None else system_theme_reader
        self._appearance_lock = threading.Lock()
        self._appearance_next_poll = 0.
        self._appearance = {'theme': 'dark', 'palette': 'sprout'}
        self._lock = threading.Lock()
        self._closed = False
        self._hud = None
        self._error = ''
        self._workers = {}
        self._start_generation = 0
        self._start_pending = False
        self._config_lock = threading.Lock()
        self._config_source = None
        self._config_path = None
        self._config_stamp = None
        self._config_next_poll = 0.
        self._saved_hud_enabled = True
        self._manual_stop = threading.Event()
        self._manual_thread = None

    def _allowed(self):
        return (getattr(self.runtime, 'simulate', None) is False
                and getattr(self.api, 'readonly', True) is False
                and getattr(self.runtime, '_shutting_down', False) is not True)

    def start(self):
        with self._lock:
            if not self._closed and self._hud is None and self._allowed():
                self._hud = self._factory(self.snapshot, self.config, self.queue_start, self.queue_stop,
                                          geometry_provider=self._geometry_provider, recording_stop=self._stop_recording,
                                          close_hud=self._close_hud)
                self._hud.start()
                reconcile = getattr(self.api, 'reconcile_manual_observation', None)
                if callable(reconcile):
                    self._manual_thread = threading.Thread(target=self._observe_idle, name='hud-observation', daemon=True)
                    self._manual_thread.start()
        return self

    def _observe_idle(self):
        while not self._manual_stop.is_set():
            try:
                if self._allowed():
                    self.api.reconcile_manual_observation()
            except Exception:
                pass  # 可读状态由观察服务发布，HUD 线程不能因此退出。
            self._manual_stop.wait(.5)

    def close(self, timeout=1.0) -> bool:
        deadline = time.monotonic() + max(0.0, min(float(timeout), 1.0))
        with self._lock:
            self._closed = True
            self._start_generation += 1
            self._start_pending = False
            hud = self._hud
            workers = tuple(self._workers.values())
        self._manual_stop.set()
        manual = getattr(self.api, 'close_manual_observation', None)
        complete = manual(timeout=max(0., deadline-time.monotonic())) is not False if callable(manual) else True
        if self._manual_thread is not None and self._manual_thread is not threading.current_thread():
            self._manual_thread.join(max(0., deadline-time.monotonic()))
            complete = not self._manual_thread.is_alive() and complete
        if hud is not None:
            complete = hud.close(timeout=max(0.0, deadline - time.monotonic())) is not False and complete
            if complete:
                with self._lock:
                    if self._hud is hud:
                        self._hud = None
        for thread in workers:
            if thread is not threading.current_thread():
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
            complete = not thread.is_alive() and complete
        return complete

    def geometry(self):
        """只读实际输入通道的绑定；失效时隐藏，禁止改选另一个游戏实例。"""
        if self.config().get(CONFIG_KEY) is not True:
            return None
        try:
            if getattr(self.runtime, 'recording_active', False) is True:
                binding = self.api.recording_window()
                if not binding:
                    return None
                hwnd, pid = binding
                geometry = _window_geometry(hwnd)
                checked = HudGeometry.from_client(geometry)
                return geometry if checked and (checked.hwnd, checked.process_id) == (hwnd, pid) else None
            if getattr(self.runtime, 'manual_observation_active', False) is True:
                binding = self.api.manual_observation_window()
                if not binding:
                    return None
                hwnd, pid = binding
                geometry = _window_geometry(hwnd)
                checked = HudGeometry.from_client(geometry)
                return geometry if checked and (checked.hwnd, checked.process_id) == (hwnd, pid) else None
            state = self.snapshot()
            if not state.get('hud_visible'):
                return None
            task = getattr(self.runtime, 'task', None)
            interaction = getattr(task, '_background_interaction', None)
            if interaction is None:
                interaction = getattr(task, '_interaction', None)
            if interaction is not None:
                if getattr(interaction, '_invalidated', False) is True:
                    return None
                # NativeInteraction.hwnd 会自动重新查找；已有 _hwnd 必须直接读取。
                missing = object()
                hwnd = getattr(interaction, '_hwnd', missing)
                if hwnd is missing:
                    hwnd = getattr(interaction, 'hwnd', None)
                if type(hwnd) is not int or hwnd <= 0:
                    return None
                geometry = _window_geometry(hwnd)
                projected = HudGeometry.from_client(geometry)
                pid = getattr(interaction, '_pid', None)
                return geometry if projected and projected.hwnd == hwnd and (
                    pid is None or projected.process_id == pid) else None
            state = _lifecycle_snapshot(self.runtime)
            if state.get('stop_only') or any(
                    state.get(key) is True for key in ('running', 'paused', 'enabled')):
                return None
            return _default_geometry()
        except Exception:
            return None

    def _start_allowed(self, generation):
        with self._lock:
            valid = not self._closed and generation == self._start_generation and self._allowed()
        # 等待启动准备或 API 锁时关闭 HUD，不能让迟到的按钮启动继续派发。
        return valid and self.config().get(CONFIG_KEY) is True

    def _queue(self, action):
        with self._lock:
            if self._closed or not self._allowed():
                return {'ok': False, 'error': '当前宿主不能执行游戏巡航操作'}
            cancelled_start = False
            if action == 'stop':
                # 在派发前撤销启动，不等启动工作线程或 API 锁。
                cancelled_start = self._start_pending
                self._start_generation += 1
                self._start_pending = False
            worker = self._workers.get(action)
            if worker is not None and worker.is_alive():
                return {'ok': True, 'pending': True}
            if action == 'start':
                stopping = self._workers.get('stop')
                if self._start_pending or stopping is not None and stopping.is_alive():
                    return {'ok': True, 'pending': True}
                self._start_pending = True
            generation = self._start_generation
            guard = None
            if action == 'start':
                guard = lambda: self._start_allowed(generation)
                make_guard = getattr(self.runtime, 'start_guard', None)
                if callable(make_guard):
                    guard = make_guard(guard)

            def dispatch():
                if action == 'start':
                    self.start_patrol(_generation=generation, _guard=guard)
                else:
                    self.stop_patrol(_cancelled_start=cancelled_start)

            thread = threading.Thread(target=dispatch, name=f'hud-{action}', daemon=True)
            self._workers[action] = thread
            try:
                thread.start()
            except Exception as exc:
                self._workers.pop(action, None)
                if action == 'start':
                    self._start_pending = False
                self._error = str(exc)
                return {'ok': False, 'error': str(exc)}
        return {'ok': True, 'pending': True}

    def _stop_recording(self, session_id):
        if self._closed or not self._allowed() or getattr(self.runtime, 'recording_active', False) is not True:
            return {'ok': False, 'error': '录制已结束'}
        return self.api.recording_stop(session_id)

    def _close_hud(self):
        if self._closed or not self._allowed():
            return {'ok': False, 'error': '当前宿主无法关闭 HUD'}
        setter = getattr(self.api, 'set_ui_preferences', None)
        if callable(setter):
            return setter({'persistent_coordinates': False})
        return {'ok': True}

    def queue_start(self):
        if getattr(self.runtime, 'recording_active', False) is True:
            return {'ok': False, 'error': '请先结束手飞录制'}
        return self._queue('start')

    def queue_stop(self):
        return self._queue('stop')

    def _saved_display_enabled(self, config):
        """只读实际配置文件的显示开关；另一宿主保存关闭后最多半秒撤窗。"""
        source_path = getattr(config, 'file_path', None)
        if source_path is None:
            return True  # 内存配置/离线替身没有可同步的文件。
        try:
            with self._config_lock:
                if self._config_source is not config or self._config_path != Path(source_path):
                    self._config_source, self._config_path = config, Path(source_path)
                    self._config_stamp = None
                    self._config_next_poll = 0.
                    self._saved_hud_enabled = False
                now = time.monotonic()
                if now < self._config_next_poll:
                    return self._saved_hud_enabled
                self._config_next_poll = now + _CONFIG_POLL_SECONDS
                stat = self._config_path.stat()
                stamp = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
                if stamp != self._config_stamp:
                    self._saved_hud_enabled = False
                    if stat.st_size > _MAX_CONFIG_BYTES:
                        return False
                    saved = read_json_file(self._config_path, strict=True)
                    self._saved_hud_enabled = hud_enabled(saved)
                    self._config_stamp = stamp
                return self._saved_hud_enabled
        except FileNotFoundError:
            with self._config_lock:
                self._config_stamp = None
                self._saved_hud_enabled = True
            return True
        except (OSError, TypeError, ValueError):
            # 读不到或格式坏时保守隐藏，不覆盖损坏文件，也不继续使用上次 true。
            with self._config_lock:
                self._config_stamp = None
                self._saved_hud_enabled = False
            return False

    def config(self):
        if self._closed or not self._allowed():
            return {CONFIG_KEY: False}
        task = getattr(self.runtime, 'task', None)
        if task is None or getattr(task, 'metadata_only', False):
            return {CONFIG_KEY: False}
        if getattr(self.runtime, 'recording_active', False) is True:
            return {CONFIG_KEY: True}  # 用户显式开始的录制 HUD；不修改巡航 HUD 的保存值。
        manual = getattr(self.api, 'manual_observation_status', None)
        hud_allowed = getattr(self.api, 'manual_hud_enabled', None)
        manual_hud_on = bool(hud_allowed()) if callable(hud_allowed) else True
        if manual_hud_on and callable(manual) and manual().get('status') == 'observing':
            return {CONFIG_KEY: True}  # 仅由用户勾选的常驻HUD（显示坐标）偏好启动，常驻扫描单独开启时不弹HUD。
        source = getattr(task, 'config', None)
        config = _mapping(source)
        # 外部 true 不启用内存里仍关闭的旧宿主；只允许磁盘值撤销显示。
        enabled = hud_enabled(config) and self._saved_display_enabled(source)
        config[CONFIG_KEY] = enabled
        if not enabled:
            with self._lock:
                if self._start_pending:
                    self._start_generation += 1
                    self._start_pending = False
        return config

    def _set_error(self, message, generation=None):
        with self._lock:
            if generation is None or generation == self._start_generation:
                self._error = str(message or '')

    def _appearance_snapshot(self):
        """低频复用主程序外观 API；只给渲染器已解析且可信的两个枚举。"""
        with self._appearance_lock:
            now = time.monotonic()
            if now >= self._appearance_next_poll:
                self._appearance_next_poll = now + _APPEARANCE_POLL_SECONDS
                try:
                    provider = getattr(self.api, 'appearance', None)
                    result = _mapping(provider()) if callable(provider) else {
                        'ok': True, 'settings': {}}
                    if result.get('ok') is True:
                        settings = _mapping(result.get('settings'))
                        theme = settings.get('theme')
                        if theme == 'auto':
                            try:
                                theme = self._system_theme_reader()
                            except Exception:
                                theme = 'dark'
                        palette = settings.get('palette')
                        self._appearance = {
                            'theme': theme if theme in ('dark', 'light') else 'dark',
                            'palette': palette if palette in ('sprout', 'neutral') else 'sprout',
                        }
                except Exception:
                    # 读取暂时失败沿用上次有效值；首次失败则使用默认主题，不写配置。
                    pass
            return dict(self._appearance)

    def snapshot(self):
        if self.config().get(CONFIG_KEY) is not True:
            return {'patrol': _empty_patrol(), 'hud_visible': False}
        if getattr(self.runtime, 'recording_active', False) is True:
            recording = self.api.recording_status()['recording']
            return {'recording': recording, 'stop_only': True, 'hud_visible': recording.get('status') == 'recording',
                    'appearance': self._appearance_snapshot()}
        manual = getattr(self.api, 'manual_observation_status', None)
        hud_allowed = getattr(self.api, 'manual_hud_enabled', None)
        manual_hud_on = bool(hud_allowed()) if callable(hud_allowed) else True
        if manual_hud_on and callable(manual):
            observation = manual()
            if observation.get('status') == 'observing':
                return {'manual_observation': observation, 'hud_visible': True,
                        'appearance': self._appearance_snapshot()}
        try:
            state = patrol_snapshot(self.runtime)
        except Exception as exc:
            state = _lifecycle_snapshot(self.runtime)
            state['info'] = {'HUD': f'状态读取失败：{exc}'}
        with self._lock:
            error = self._error
            if self._start_pending or bool(getattr(self.runtime, '_pending_starts', ())):
                # API 接受后引擎可能仍在排队，此时按钮继续提供取消入口。
                state['stop_only'] = True
        if error:
            # 放在前面，窄 HUD 不会先被大量遥测文字挤掉操作失败提示。
            info = state.get('info')
            state['info'] = {'操作提示': error, **(_mapping(info) if isinstance(info, Mapping)
                                              else {'状态': info} if info else {})}
        task = getattr(self.runtime, 'task', None)
        mode = _mapping(getattr(task, 'config', None)).get('运行模式', '全地图巡航')
        state['hud_visible'] = (mode == '全地图巡航' and any(
            state.get(key) is True for key in ('running', 'paused', 'enabled', 'stop_only')))
        state['appearance'] = self._appearance_snapshot()
        return state

    @staticmethod
    def _accepted(result):
        if result is False or isinstance(result, Mapping) and result.get('ok') is not True:
            message = result.get('error') if isinstance(result, Mapping) else None
            raise RuntimeError(message or '操作未被接受，请到巡航页查看状态')
        return result

    def start_patrol(self, *, _generation=None, _guard=None):
        # 保留同步入口供宿主/离线测试使用；原生按钮只调用 queue_start。
        with self._lock:
            generation = self._start_generation if _generation is None else _generation
        allowed = _guard if _guard is not None else lambda: self._start_allowed(generation)
        try:
            make_guard = getattr(self.runtime, 'start_guard', None)
            if _guard is None and callable(make_guard):
                allowed = make_guard(allowed)
            if not allowed():
                raise RuntimeError('巡航启动已取消或宿主已关闭')
            config = self.config()
            if config.get(CONFIG_KEY) is not True:
                raise RuntimeError('游戏内巡航 HUD 已关闭')
            if not allowed():
                raise RuntimeError('巡航启动已取消')
            result = self._accepted(self.api.command('start', allowed=allowed))
            self._set_error('', generation)
            return result
        except Exception as exc:
            self._set_error(exc, generation)
            return {'ok': False, 'error': str(exc)}
        finally:
            with self._lock:
                if generation == self._start_generation:
                    self._start_pending = False

    def stop_patrol(self, *, _cancelled_start=False):
        try:
            with self._lock:
                cancelled_start = _cancelled_start or self._start_pending
                self._start_generation += 1
                self._start_pending = False
                if self._closed or not self._allowed():
                    raise RuntimeError('当前宿主不能结束游戏巡航')
            panic = getattr(self.runtime, 'panic_stop', None)
            result = panic('巡航 HUD') if callable(panic) else self.api.command('stop')
            if result is False and cancelled_start:
                result = {'ok': True, 'cancelled': True}
            self._accepted(result)
            self._set_error('')
            return result
        except Exception as exc:
            self._set_error(exc)
            return {'ok': False, 'error': str(exc)}
