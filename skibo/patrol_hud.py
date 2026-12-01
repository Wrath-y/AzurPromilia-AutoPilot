"""独立巡航 HUD；只消费宿主快照，不创建引擎、输入通道或捕获会话。

主模块接口：PatrolHud(snapshot_provider, config_provider, start_callback,
stop_callback, geometry_provider=None).start()；宿主退出时 close()。
providers 无参数，返回快照/配置字典及 client_geometry 兼容对象（缺失时 None）。
回调无参数，仅用户在 HUD 按钮内按下并松开时调用；开始回调应接主模块启动门控，
结束回调应直接接急停。provider/回调在 HUD 线程执行，应快速返回，不等待该线程。

active_client_rect(game_hwnd) 返回物理客户区 (x, y, w, h)，右/下边界不包含。
输入层应在 click/drag 发出前检查遮挡区域（拖动还应检查线段经过的区域）。
默认几何查找仅调用现有只读 client_geometry，不启动 WGC 或键盘监听。
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import logging
import math
import threading
import time

from skibo.hud_model import (
    BUTTON_RECT, CONFIG_KEY, HUD_HEIGHT, HUD_WIDTH, MINIMAP_RECT, MISSING,
    HudGeometry, HudState, Rect, contains, hud_enabled, project_minimap,
    project_snapshot, union_rect, heading_chevron,
)

logger = logging.getLogger(__name__)
HIDDEN_POLL_SECONDS = 0.5
VISIBLE_POLL_SECONDS = 0.5
_MESSAGE_POLL_SECONDS = 0.02
_rect_lock = threading.Lock()
_active_rects: dict[object, tuple[int, Rect]] = {}
_suspended_windows: dict[int, int] = {}


def _is_suspended(hwnd):
    with _rect_lock:
        return _suspended_windows.get(hwnd, 0) > 0


@contextmanager
def suspend_for_input(hwnd, timeout=.8):
    """请求自有HUD线程隐藏并等待确认；不删除遮挡记录来绕过输入避让。"""
    if not hwnd:
        yield
        return
    with _rect_lock:
        _suspended_windows[hwnd] = _suspended_windows.get(hwnd, 0) + 1
    try:
        deadline = time.monotonic() + timeout
        while active_client_rect(hwnd) is not None:
            if time.monotonic() >= deadline:
                raise RuntimeError('巡航HUD隐藏未确认，未执行游戏操作')
            time.sleep(.01)
        yield
    finally:
        with _rect_lock:
            remaining = _suspended_windows.get(hwnd, 1) - 1
            if remaining:
                _suspended_windows[hwnd] = remaining
            else:
                _suspended_windows.pop(hwnd, None)

# 对齐 frontend/src/index.css 的深色语义令牌；原生 GDI 无 CSS 环境，
# 集中转换同一组 OKLCH 值，不恢复旧版绿色面板/高亮外框。
_DARK_TOKENS = {
    'background': (0.185, 0.006, 260),
    'foreground': (0.95, 0.003, 260),
    'card': (0.215, 0.007, 260),
    'muted': (0.255, 0.007, 260),
    'muted_foreground': (0.7, 0.008, 260),
    'primary': (0.76, 0.16, 152),
    'destructive': (0.68, 0.19, 22),
    'warning': (0.8, 0.15, 75),
}
_LIGHT_TOKENS = {
    'background': (1., 0., 0.),
    'foreground': (0.2, 0.006, 260),
    'card': (0.965, 0.002, 260),
    'muted': (0.965, 0.002, 260),
    'muted_foreground': (0.52, 0.008, 260),
    'primary': (0.6, 0.15, 152),
    'destructive': (0.6, 0.2, 25),
    'warning': (0.7, 0.16, 60),
    'border': (0.915, 0.003, 260),
}
_HUD_ALPHA = 246


def _token_rgb(name, theme='dark', palette='sprout'):
    """将第三代受控主题令牌转换为 Win32 sRGB，不接受任意页面颜色。"""
    tokens = _LIGHT_TOKENS if theme == 'light' else _DARK_TOKENS
    lightness, chroma, hue = tokens[name]
    if name == 'primary' and palette == 'neutral':
        lightness, chroma, hue = (0.58, 0.18, 255) if theme == 'light' else (0.74, 0.14, 255)
    a, b = chroma * math.cos(math.radians(hue)), chroma * math.sin(math.radians(hue))
    ell = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    emm = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    ess = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    linear = (
        4.0767416621 * ell - 3.3077115913 * emm + 0.2309699292 * ess,
        -1.2684380046 * ell + 2.6097574011 * emm - 0.3413193965 * ess,
        -0.0041960863 * ell - 0.7034186147 * emm + 1.7076147010 * ess,
    )
    return tuple(round(255 * max(0, min(1, 12.92 * value if value <= 0.0031308
                                      else 1.055 * value ** (1 / 2.4) - 0.055))) for value in linear)


def _blend_rgb(foreground, background, opacity):
    return tuple(round(front * opacity + back * (1 - opacity))
                 for front, back in zip(foreground, background))


def active_client_rect(hwnd: int) -> Rect | None:
    """线程安全、无 Win32 调用；多个 HUD 实例遮挡同一窗口时保守返回并集。"""
    with _rect_lock:
        rects = [rect for target, rect in _active_rects.values() if target == hwnd]
    result = None
    for rect in rects:
        result = rect if result is None else union_rect(result, rect)
    return result


def _foreground_matches(geometry: HudGeometry, gui, process) -> bool:
    """只读检查：游戏仍可见、未最小化，且前台窗口属于该游戏进程。"""
    try:
        hwnd = geometry.hwnd
        if not gui.IsWindow(hwnd) or not gui.IsWindowVisible(hwnd) or gui.IsIconic(hwnd):
            return False
        _, pid = process.GetWindowThreadProcessId(hwnd)
        foreground = gui.GetForegroundWindow()
        if not foreground or pid != geometry.process_id:
            return False
        _, foreground_pid = process.GetWindowThreadProcessId(foreground)
        return pid > 0 and foreground_pid == pid
    except Exception:
        return False


def _default_geometry():
    # 懒加载：关闭实验开关时，连窗口查找/捕获模块都不导入。
    from src.core.game_window import find_game_hwnd

    hwnd = find_game_hwnd(timeout=0.0)
    return _window_geometry(hwnd) if hwnd else None


def _window_geometry(hwnd):
    """只读指定窗口；失效时返回 None，不做全局重选。"""
    from src.core.wgc_capture import client_geometry, WgcUnavailable
    import win32gui
    import win32process

    try:
        geometry = client_geometry(hwnd)
        projected = HudGeometry.from_client(geometry)
        return geometry if projected and _foreground_matches(projected, win32gui, win32process) else None
    except WgcUnavailable:
        return None


class PatrolHud:
    """start 幂等；close 永久关闭，至多等待 1 秒，不改变任务运行状态。"""

    def __init__(self, snapshot_provider, config_provider, start_callback, stop_callback,
                 geometry_provider=None, recording_stop=None, close_hud=None):
        self._recording_stop = recording_stop
        self._close_hud = close_hud
        self._snapshot_provider = snapshot_provider
        self._config_provider = config_provider
        self._start_callback = start_callback
        self._stop_callback = stop_callback
        self._geometry_provider = geometry_provider if geometry_provider is not None else _default_geometry
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._window = None
        self._geometry: HudGeometry | None = None
        self._visible = False
        self._token = object()
        self._warned = False
        self._action_error = ''

    def start(self):
        with self._lock:
            if not self._stop.is_set() and self._thread is None:
                self._thread = threading.Thread(target=self._loop, name='patrol-hud', daemon=True)
                try:
                    self._thread.start()
                except Exception:
                    self._thread = None
                    raise
        return self

    def close(self, timeout=1.0) -> bool:
        deadline = time.monotonic() + max(0.0, min(float(timeout), 1.0))
        self._request_close()
        with self._lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        return thread is None or not thread.is_alive()

    def _request_close(self):
        # 调用线程立即撤销区域；真实窗口销毁始终由拥有它的 HUD 线程完成。
        self._stop.set()
        self._clear_active()

    def _clear_active(self):
        self._visible = False
        with _rect_lock:
            _active_rects.pop(self._token, None)

    def _publish(self, geometry, rect):
        with _rect_lock:
            if self._stop.is_set() or _suspended_windows.get(geometry.hwnd, 0):
                return False
            _active_rects[self._token] = geometry.hwnd, rect
            return True

    def _hide(self):
        # 隐藏期间先保留避让，直到自己的窗口确实隐藏；close 则按契约立即清除。
        try:
            if self._window is not None:
                self._window.hide()
        finally:
            self._clear_active()
            self._geometry = None

    def _refresh(self) -> bool:
        try:
            if self._stop.is_set() or not hud_enabled(self._config_provider()):
                self._hide()
                return False
            snapshot = self._snapshot_provider()
            if isinstance(snapshot, Mapping) and snapshot.get('hud_visible') is False:
                self._hide()
                return False
            state = project_snapshot(snapshot)
            geometry = HudGeometry.from_client(self._geometry_provider())
            if geometry is None or geometry.client_rect() is None or _is_suspended(geometry.hwnd):
                self._hide()
                return False
            if self._window is None:
                self._window = _Win32Window(self._dispatch_action, self._clear_active, self._request_close)
            if not self._window.eligible(geometry):
                self._hide()
                return False
            self._next_visible_poll = VISIBLE_POLL_SECONDS
            if state.recording_id or state.coordinates_only:
                pose = (snapshot.get('recording') if state.recording_id else snapshot.get('manual_observation')) or {}
                current = pose.get('current') or {}
                self._next_visible_poll = min(.15, max(.01, current.get('expires_at_ms', 0)/1000 - time.time())) if current else .15
            if isinstance(snapshot, Mapping) and state.running and 'input_track_pose' in snapshot:
                # 只加快显示消费者，不改变截图、识别或派发频率。到期前重读，不延用旧 HUD 点。
                fix = snapshot['input_track_pose'] or {}
                self._next_visible_poll = min(.15, max(.01, fix.get('expires_at_ms', 0)/1000 - time.time())) if fix else .15
            if self._action_error:
                state = replace(state, info=self._action_error)
            if self._geometry is not None and self._geometry.hwnd != geometry.hwnd:
                self._hide()
            rect = geometry.client_rect(state.height)
            if rect is None:
                self._hide()
                return False
            previous = active_client_rect(geometry.hwnd)
            pending = union_rect(previous, rect) if previous is not None else rect
            # 发布先于原生显示/移动，输入层不会在新遮挡已经出现时读到空区域。
            if not self._publish(geometry, pending):
                self._hide()
                return False
            if not self._window.show(geometry, state) or self._stop.is_set():
                self._hide()
                return False
            self._geometry = geometry
            self._visible = True
            self._publish(geometry, rect)
            self._warned = False
            return True
        except Exception:
            if not self._warned:
                logger.exception('巡航 HUD 更新失败，暂时隐藏')
                self._warned = True
            self._hide()
            return False

    def _call_action(self, callback):
        result = callback()
        if result is False or isinstance(result, Mapping) and result.get('ok') is False:
            message = result.get('error') if isinstance(result, Mapping) else None
            raise RuntimeError(message or '操作未被接受，请到巡航页查看状态')
        self._action_error = ''

    def _dispatch_action(self, action):
        # 只有原生按钮完整点击进入此处，轮询/显示/配置切换都不会触发任务。
        if self._stop.is_set() or not self._visible or not isinstance(action, str):
            return
        try:
            if action == 'close-hud':
                if self._close_hud is not None:
                    self._call_action(self._close_hud)
                self._hide()
                return
            if action.startswith('record-stop:'):
                if self._recording_stop is not None and project_snapshot(self._snapshot_provider()).action == action:
                    self._call_action(lambda: self._recording_stop(action.split(':', 1)[1]))
                return
            if action not in ('start', 'stop'):
                return
            if action == 'stop':
                # 原生按钮已检查可见性/前台；急停不再等待 provider 或新的启动门控。
                self._call_action(self._stop_callback)
                return
            if not hud_enabled(self._config_provider()):
                self._hide()
                return
            current = HudGeometry.from_client(self._geometry_provider())
            if current != self._geometry or not self._window.eligible(current):
                self._hide()
                return
            if project_snapshot(self._snapshot_provider()).action == 'start':
                self._call_action(self._start_callback)
        except Exception as exc:
            self._action_error = f'操作失败：{exc}'
            logger.exception('巡航 HUD 按钮处理失败')

    def _loop(self):
        try:
            while not self._stop.is_set():
                visible = self._refresh()
                interval = self._next_visible_poll if visible else HIDDEN_POLL_SECONDS
                deadline = time.monotonic() + interval
                while not self._stop.is_set():
                    if self._geometry is not None and _is_suspended(self._geometry.hwnd):
                        self._hide()
                        break
                    if self._window is not None and self._window.pump():
                        self._request_close()
                        break
                    delay = deadline - time.monotonic()
                    if delay <= 0:
                        break
                    self._stop.wait(min(delay, _MESSAGE_POLL_SECONDS) if visible else delay)
        except Exception:
            logger.exception('巡航 HUD 线程退出')
        finally:
            self._request_close()
            try:
                if self._window is not None:
                    self._window.close()
            finally:
                self._window = None
                self._geometry = None
                self._clear_active()


@contextmanager
def _physical_pixels():
    """与 client_geometry 一样仅临时调整本线程 DPI，绝不改进程或游戏 DPI。

    pywin32 311 没有该 API；仅真实窗口路径懒加载。注入 native 的测试完全跳过。
    """
    import ctypes

    awareness = ctypes.WinDLL('user32', use_last_error=True).SetThreadDpiAwarenessContext
    awareness.argtypes = [ctypes.c_void_p]
    awareness.restype = ctypes.c_void_p
    previous = awareness(ctypes.c_void_p(-4))
    if not previous:
        raise OSError('无法建立 HUD 物理像素坐标上下文')
    try:
        yield
    finally:
        awareness(previous)


class _Win32Window:
    """仅本线程拥有的原生工具窗；测试注入整套替身，不调用真实 Win32。"""

    def __init__(self, on_action, on_hidden, on_close, *, native=None):
        self._pixel_context = _physical_pixels if native is None else nullcontext
        self._surface = None
        if native is None:
            from skibo.hud_surface import LayeredSurface
            self._surface = LayeredSurface()
        if native is None:
            import win32api
            import win32con
            import win32gui
            import win32process
            native = win32api, win32con, win32gui, win32process
        self.api, self.con, self.gui, self.process = native
        self._on_action, self._on_hidden, self._on_close = on_action, on_hidden, on_close
        self.hwnd = 0
        self._instance = None
        self._class_name = f'SkiboPatrolHud_{id(self):x}'
        self._registered = False
        self._creating = False
        self._resources = []
        self._color_resources = []
        self._palette_key = None
        self._shown = False
        self._geometry = None
        self._state = HudState()
        self._region_height = None
        self._pressed_action = None

    def eligible(self, geometry):
        return geometry is not None and _foreground_matches(geometry, self.gui, self.process)

    def _resource(self, handle):
        self._resources.append(handle)
        return handle

    def _create(self, geometry):
        g, c = self.gui, self.con
        self._instance = self.api.GetModuleHandle(None)
        window_class = g.WNDCLASS()
        window_class.hInstance = self._instance
        window_class.lpszClassName = self._class_name
        window_class.lpfnWndProc = self._wndproc
        window_class.hCursor = g.LoadCursor(0, c.IDC_ARROW)
        g.RegisterClass(window_class)
        self._registered = True
        self._set_palette(self._state)
        self._fonts = {}
        for name, size, weight in (('small', 12, 600), ('body', 13, 600), ('title', 14, 600),
                                   ('metric', 17, 600)):
            font = g.LOGFONT()
            font.lfFaceName = 'Microsoft YaHei UI'
            font.lfHeight, font.lfWeight = -size, weight
            font.lfQuality = c.ANTIALIASED_QUALITY
            self._fonts[name] = self._resource(g.CreateFontIndirect(font))
        x, y, width, height = geometry.screen_rect(self._state.height)
        self.hwnd = g.CreateWindowEx(c.WS_EX_TOOLWINDOW | c.WS_EX_NOACTIVATE | c.WS_EX_LAYERED,
                                     self._class_name, '巡航 HUD', c.WS_POPUP,
                                     x, y, width, height, 0, 0, self._instance, None)
        if not self.hwnd:
            raise RuntimeError('无法创建巡航 HUD 工具窗口')
        # 单一小窗统一半透明；固定圆角区域同时裁掉窗外命中，避免背景方角。
        if self._surface is None:
            g.SetLayeredWindowAttributes(self.hwnd, 0, _HUD_ALPHA, c.LWA_ALPHA)
            self._resize_region(self._state.height)

    def _set_palette(self, state):
        key = state.theme, state.palette
        if key == self._palette_key:
            return
        rgb = {name: _token_rgb(name, *key) for name in _DARK_TOKENS}
        rgb['border'] = (_token_rgb('border', *key) if state.theme == 'light'
                         else _blend_rgb((255, 255, 255), rgb['background'], .085))
        rgb['stop_background'] = _blend_rgb(rgb['destructive'], rgb['background'], .12)
        rgb['start_background'] = _blend_rgb(rgb['primary'], rgb['background'], .12)
        colors = {name: self.api.RGB(*value) for name, value in rgb.items()}
        resources = []
        def own(handle):
            resources.append(handle)
            return handle
        try:
            brushes = {name: own(self.gui.CreateSolidBrush(color)) for name, color in colors.items()}
            pens = {name: own(self.gui.CreatePen(self.con.PS_SOLID, width, colors[name]))
                    for name, width in (('border', 1), ('muted_foreground', 1), ('primary', 2),
                                        ('warning', 1), ('background', 1))}
        except Exception:
            for handle in resources:
                self.gui.DeleteObject(handle)
            raise
        # 仅HUD所属线程换色；旧画笔不在绘制DC中，确认新资源后再释放。
        for handle in self._color_resources:
            self.gui.DeleteObject(handle)
            self._resources.remove(handle)
        self._resources.extend(resources)
        self._color_resources = resources
        self._colors, self._brushes, self._pens = colors, brushes, pens
        self._palette_key = key

    def _resize_region(self, height):
        g = self.gui
        region = g.CreateRoundRectRgn(0, 0, HUD_WIDTH + 1, height + 1, 24, 24)
        try:
            g.SetWindowRgn(self.hwnd, region, False)
        except Exception:
            g.DeleteObject(region)
            raise
        # SetWindowRgn 成功后 region 所有权转交系统，不能再次 DeleteObject。
        self._region_height = height

    def show(self, geometry, state):
        if not self.eligible(geometry) or geometry.client_rect(state.height) is None:
            self.hide()
            return False
        resized = state.height != self._state.height
        reposition = geometry != self._geometry or not self._shown or resized
        changed = state != self._state or reposition
        if state.action != self._state.action or geometry != self._geometry or resized:
            self._pressed_action = None
        self._geometry, self._state = geometry, state
        with self._pixel_context():
            if not self.hwnd:
                self._creating = True
                try:
                    self._create(geometry)
                except Exception:
                    self.close()
                    raise
                finally:
                    self._creating = False
            else:
                self._set_palette(state)
                if self._surface is None and self._region_height != state.height:
                    self._resize_region(state.height)
            c = self.con
            # 普通遥测只重绘；每次刷新都置顶/定位会产生无用的窗口合成工作。
            if reposition:
                self.gui.SetWindowPos(self.hwnd, c.HWND_TOPMOST, *geometry.screen_rect(state.height),
                                      c.SWP_NOACTIVATE | c.SWP_NOOWNERZORDER | c.SWP_SHOWWINDOW)
            self._shown = True
            # 创建/定位期间切换应用时立即撤掉置顶，避免沿用调用前的前台判断。
            if not self.eligible(geometry):
                self.hide()
                return False
            if changed:
                if self._surface is not None:
                    from skibo.hud_render import render_hud
                    left, top, _, _ = geometry.screen_rect(state.height)
                    self._surface.present(self.hwnd, render_hud(state), (left, top))
                else:
                    self.gui.InvalidateRect(self.hwnd, None, False)
        return True

    def hide(self):
        self._pressed_action = None
        if self.hwnd and self._shown:
            c = self.con
            self.gui.ShowWindow(self.hwnd, c.SW_HIDE)
            self.gui.SetWindowPos(self.hwnd, c.HWND_NOTOPMOST, 0, 0, 0, 0,
                                  c.SWP_NOMOVE | c.SWP_NOSIZE | c.SWP_NOACTIVATE | c.SWP_NOOWNERZORDER)
        self._shown = False
        self._geometry = None
        self._on_hidden()

    def pump(self):
        # 显示期间随消息泵复核前台，比状态刷新更快撤掉失焦后的置顶。
        if self._shown and not self.eligible(self._geometry):
            self.hide()
        # 提取并派发本线程消息；没有键盘钩子、输入模拟或游戏窗口消息。
        return bool(self.gui.PumpWaitingMessages())

    def close(self):
        self._shown = False
        self._pressed_action = None
        self._on_hidden()
        try:
            if self.hwnd:
                self.gui.DestroyWindow(self.hwnd)
        finally:
            self.hwnd = 0
            self._region_height = None
            try:
                if self._registered:
                    self.gui.UnregisterClass(self._class_name, self._instance)
                    self._registered = False
            finally:
                for resource in self._resources:
                    self.gui.DeleteObject(resource)
                self._resources.clear()
                self._color_resources.clear()
                self._palette_key = None

    @staticmethod
    def _mouse_point(lparam):
        def signed(value):
            return value - 0x10000 if value & 0x8000 else value
        return signed(lparam & 0xFFFF), signed((lparam >> 16) & 0xFFFF)

    def _wndproc(self, hwnd, message, wparam, lparam):
        c = self.con
        if message == c.WM_MOUSEACTIVATE:
            return c.MA_NOACTIVATE
        if message == c.WM_NCHITTEST:
            # 只允许原有按钮命中，不转发或模拟游戏点击。HTTRANSPARENT 对跨线程
            # 下层窗口无通用保证，实际游戏穿透需由宿主验收，不借此取消输入避让。
            if not self._shown or self._geometry is None:
                return c.HTTRANSPARENT
            x, y = self._mouse_point(lparam)
            left, top, _, _ = self._geometry.screen_rect(self._state.height)
            return c.HTCLIENT if self._state.action and contains(BUTTON_RECT, x - left, y - top) else c.HTTRANSPARENT
        if message == c.WM_ERASEBKGND:
            return 1
        if message == c.WM_PAINT:
            if self._surface is not None:
                _, paint = self.gui.BeginPaint(hwnd)
                self.gui.EndPaint(hwnd, paint)
            else:
                self._paint(hwnd)
            return 0
        if message == c.WM_LBUTTONDOWN:
            self._pressed_action = None
            if (self._state.action and self._shown and contains(BUTTON_RECT, *self._mouse_point(lparam))
                    and self.eligible(self._geometry)):
                self._pressed_action = self._state.action
                self.gui._TrackMouseEvent((c.TME_LEAVE, hwnd, 0))
            return 0
        if message == c.WM_LBUTTONUP:
            action, self._pressed_action = self._pressed_action, None
            if (action and action == self._state.action and self._shown
                    and contains(BUTTON_RECT, *self._mouse_point(lparam)) and self.eligible(self._geometry)):
                self._on_action(action)
            return 0
        if message == c.WM_MOUSEMOVE:
            if not (wparam & c.MK_LBUTTON) or not contains(BUTTON_RECT, *self._mouse_point(lparam)):
                self._pressed_action = None
            return 0
        if message in (c.WM_MOUSELEAVE, c.WM_CANCELMODE, c.WM_CAPTURECHANGED):
            self._pressed_action = None
            return 0
        if message == c.WM_SHOWWINDOW and not wparam:
            self._pressed_action = None
            self._shown = False
            self._on_hidden()
        if message == c.WM_CLOSE:
            self._on_close()
            return 0
        if message == c.WM_NCDESTROY:
            self.hwnd = 0
            if not self._creating:
                self._on_close()
        return self.gui.DefWindowProc(hwnd, message, wparam, lparam)

    def _paint(self, hwnd):
        g, c = self.gui, self.con
        dc, paint = g.BeginPaint(hwnd)
        saved = g.SaveDC(dc)
        try:
            g.FillRect(dc, (0, 0, HUD_WIDTH, self._state.height), self._brushes['background'])
            g.SetBkMode(dc, c.TRANSPARENT)

            def rounded(bounds, fill, radius=12, border='border'):
                g.SelectObject(dc, self._brushes[fill])
                g.SelectObject(dc, self._pens[border])
                g.RoundRect(dc, *bounds, radius, radius)

            def text(value, bounds, *, color='foreground', font='body', centered=False):
                g.SelectObject(dc, self._fonts[font])
                g.SetTextColor(dc, self._colors[color])
                g.DrawText(dc, value, -1, bounds,
                           (c.DT_CENTER if centered else c.DT_LEFT) | c.DT_VCENTER |
                           c.DT_SINGLELINE | c.DT_END_ELLIPSIS | c.DT_NOPREFIX)

            def dot(x, y, color, radius=3):
                g.SelectObject(dc, self._brushes[color])
                g.SelectObject(dc, self._pens['background'])
                g.Ellipse(dc, x - radius, y - radius, x + radius + 1, y + radius + 1)

            state = self._state
            rounded((0, 0, HUD_WIDTH - 1, state.height - 1), 'background', radius=24)
            text(state.route_title, (8, 7, 220, 28), font='title')
            status_color = 'warning' if state.paused or state.stop_only else (
                'primary' if state.running else 'muted_foreground')
            if state.action:
                x, y, width, height = BUTTON_RECT
                action_color = 'destructive' if state.action != 'start' else 'primary'
                rounded((x, y, x + width, y + height),
                        'stop_background' if state.action != 'start' else 'start_background', radius=12)
                text(state.button_text, (x, y, x + width, y + height), color=action_color,
                     font='small', centered=True)
            x, y, width, height = state.minimap_rect
            rounded((x, y, x + width, y + height), 'card')
            minimap = project_minimap(state, state.minimap_rect)
            g.SelectObject(dc, self._pens['muted_foreground'])
            g.SelectObject(dc, g.GetStockObject(c.NULL_BRUSH))
            for path in minimap.paths:
                if len(path) > 1:
                    g.Polyline(dc, path)
                elif path:
                    px, py = path[0]
                    g.Ellipse(dc, px - 2, py - 2, px + 3, py + 3)
            if minimap.target is not None:
                px, py = minimap.target
                g.SelectObject(dc, self._pens['primary'])
                g.Ellipse(dc, px - 4, py - 4, px + 5, py + 5)
            if minimap.position is not None:
                px, py = minimap.position
                arrow = heading_chevron(minimap.position, state.heading)
                if arrow:
                    g.SelectObject(dc, self._pens['primary'])
                    g.Polyline(dc, arrow)
                else:
                    dot(px, py, 'warning', radius=4)
            elif not minimap.paths:
                text('等待定位', (x, y, x + width, y + height),
                     color='muted_foreground', font='small', centered=True)

            if state.recording_id or state.coordinates_only:
                text(state.guide, (8, 109, 274, 133), color='warning', font='small')
            if state.coordinates_only:
                text('当前坐标', (180, 35, 274, 55), color='muted_foreground', font='small')
                text(state.coordinate_text, (180, 56, 274, 82), font='body')
                text('只读观察', (180, 82, 274, 102), color='muted_foreground', font='small')
                return
            # 状态/错误复用一行；三组小图形+数值避免说明标签撑开右栏。
            dot(183, 41, 'warning' if state.info else status_color, radius=2)
            text(state.info or state.status, (190, 33, 272, 50),
                 color='warning' if state.info else status_color, font='small')
            g.SelectObject(dc, self._pens['muted_foreground'])
            g.SelectObject(dc, g.GetStockObject(c.NULL_BRUSH))
            g.Ellipse(dc, 179, 60, 188, 69)  # 航点
            text(state.point_metric, (196, 54, 272, 77), font='metric')
            g.Polyline(dc, [(179, 92), (182, 85), (188, 92), (191, 85)])  # 航线
            text(state.route_metric, (196, 79, 272, 102), font='metric')
            if not state.recording_id:
                g.Ellipse(dc, 178, 112, 191, 125)  # 时间
                g.Polyline(dc, [(184, 114), (184, 119), (188, 121)])
                text(state.task_eta, (196, 106, 272, 132), font='body')
        finally:
            g.RestoreDC(dc, saved)
            g.EndPaint(hwnd, paint)
