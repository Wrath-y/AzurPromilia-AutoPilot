"""独立后台窗口消息通道；显式构造才启用，不导入前台输入实现。

所有成功返回只证明消息入队，不证明 Unity 消费了输入。首版仅供固定
WASD 导航及地图操作；镜头的 raw relative 输入不受支持。
"""
from __future__ import annotations

import logging
import math
import ntpath
import operator
import threading
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

WM_KEYDOWN, WM_KEYUP = 0x0100, 0x0101
WM_MOUSEMOVE, WM_MOUSEWHEEL = 0x0200, 0x020A
MAPVK_VK_TO_VSC_EX = 4
_REQUIRED_CLIENT_SIZE = (1920, 1080)
_BUTTONS = {
    "left": (0x0201, 0x0202, 0x0001),
    "right": (0x0204, 0x0205, 0x0002),
    "middle": (0x0207, 0x0208, 0x0010),
}
# 消息 VK、用于 MapVirtualKey 的 VK、扩展键标记；修饰键的消息用通用 VK。
_SPECIAL_KEYS = {
    "lshift": (0x10, 0xA0, False), "rshift": (0x10, 0xA1, False),
    "lctrl": (0x11, 0xA2, False), "rctrl": (0x11, 0xA3, True),
    "backspace": (0x08, 0x08, False), "tab": (0x09, 0x09, False),
    "enter": (0x0D, 0x0D, False), "esc": (0x1B, 0x1B, False),
    "space": (0x20, 0x20, False), "delete": (0x2E, 0x2E, True),
    "insert": (0x2D, 0x2D, True), "home": (0x24, 0x24, True),
    "end": (0x23, 0x23, True), "pageup": (0x21, 0x21, True),
    "pagedown": (0x22, 0x22, True), "left": (0x25, 0x25, True),
    "up": (0x26, 0x26, True), "right": (0x27, 0x27, True),
    "down": (0x28, 0x28, True),
}
_KEY_ALIASES = {
    "shift": "lshift", "shift_l": "lshift", "shift_r": "rshift",
    "ctrl": "lctrl", "ctrl_l": "lctrl", "ctrl_r": "rctrl",
    "escape": "esc", " ": "space", "page_up": "pageup",
    "page_down": "pagedown", "return": "enter",
}


class _Win32Api:
    """可替换的窄接口；几何方法均返回物理像素，不修改全局 DPI 策略。

    测试注入同名方法即可；GetProcessIdentity 返回 (进程名, 创建时间)，
    PostMessage 的 None（pywin32）/True 表示提交成功，False 表示失败。
    """

    def __init__(self):
        import ctypes
        import psutil
        import win32api
        import win32gui
        import win32process

        self._gui = win32gui
        self._process = psutil.Process
        self.IsWindow = win32gui.IsWindow
        self.IsWindowVisible = win32gui.IsWindowVisible
        self.IsIconic = win32gui.IsIconic
        self.GetClassName = win32gui.GetClassName
        self.GetForegroundWindow = win32gui.GetForegroundWindow
        self.GetWindowThreadProcessId = win32process.GetWindowThreadProcessId
        self.MapVirtualKey = win32api.MapVirtualKey
        self.PostMessage = win32gui.PostMessage
        self._dpi_context = ctypes.windll.user32.SetThreadDpiAwarenessContext
        self._dpi_context.argtypes = [ctypes.c_void_p]
        self._dpi_context.restype = ctypes.c_void_p

    def GetProcessIdentity(self, pid):
        process = self._process(pid)
        return process.name(), process.create_time()

    def _physical_call(self, function, *args):
        previous = self._dpi_context(-4)
        if not previous:
            raise OSError("无法建立物理像素上下文")
        try:
            return function(*args)
        finally:
            if not self._dpi_context(previous):
                raise OSError("无法恢复线程 DPI 上下文")

    def GetClientRect(self, hwnd):
        return self._physical_call(self._gui.GetClientRect, hwnd)

    def ClientToScreen(self, hwnd, point):
        return self._physical_call(self._gui.ClientToScreen, hwnd, point)


@dataclass(frozen=True)
class _HwndWindow:
    hwnd: int


def _integer(value):
    """允许整数像素（含整数标量），拒绝布尔值和猜测性四舍五入。"""
    if isinstance(value, bool):
        raise ValueError("需要整数")
    return operator.index(value)


class BackgroundInteraction:
    """绑定一个游戏窗口；永不重选窗口、激活窗口或退回前台输入。

    allowed() 必须只读取 enabled/paused/exit 等生命周期状态，不能取得
    FlightController 的锁。本通道使用独立 RLock，复合操作等待时不持锁。
    hud_avoid(hwnd) 返回物理客户区 (x, y, w, h) 或 None；缺省延迟加载 HUD。
    首版冻结 1920×1080 物理客户区；尺寸变化永久禁止新输入，但仍可清理。
    """

    support = "unverified_game_consumption"

    def __init__(self, hwnd: int, allowed, api=None, *, hud_avoid=None):
        if not callable(allowed) or (hud_avoid is not None and not callable(hud_avoid)):
            raise ValueError("后台输入需要生命周期回调和有效 HUD 回调")
        self._hwnd = _integer(hwnd)
        if self._hwnd <= 0:
            raise ValueError("后台输入需要显式窗口句柄")
        self.hwnd_window = _HwndWindow(self._hwnd)
        self._allowed = allowed
        self._api = api if api is not None else _Win32Api()
        self._hud_avoid = hud_avoid
        self._input_lock = threading.RLock()
        self._pid = None
        self._process_identity = None
        self._invalidated = False
        self._identity_invalidated = False
        self._geometry_invalidated = False
        self._pressed_keys: dict[str, int] = {}
        self._pressed_codes: dict[str, tuple[int, int, bool]] = {}
        self._pressed_buttons: dict[str, tuple[int, int]] = {}
        self._residual_keys: set[str] = set()
        self._residual_buttons: set[str] = set()
        self._virtual_cursor = None
        self._client_size = None
        self._queued = self._denied = self._failed = 0
        self._last_error = None
        self._last_result = "idle"
        # 构造只做只读身份和物理尺寸检查，生命周期可尚未开始。
        if not self._guard(releasing=True, require_visible=True):
            raise ValueError(f"后台目标不可用：{self._last_error}")
        try:
            self._read_client_size()
        except Exception as exc:
            raise ValueError("后台首版需要 1920×1080 物理客户区") from exc

    @property
    def hwnd(self) -> int:
        return self._hwnd

    @property
    def pid(self) -> int:
        return self._pid

    def _deny(self, reason, *, invalidate=False):
        self._identity_invalidated |= invalidate
        self._invalidated |= invalidate
        self._denied += 1
        self._last_error = reason
        self._last_result = "denied"
        return False

    def _guard(self, *, releasing=False, require_visible=False):
        if self._identity_invalidated:
            return self._deny("target_invalidated")
        if self._geometry_invalidated and not releasing:
            return self._deny("client_geometry_changed")
        if not releasing:
            try:
                if not self._allowed():
                    return self._deny("lifecycle_denied")
            except Exception:
                return self._deny("lifecycle_check_failed")
        try:
            if not self._api.IsWindow(self._hwnd):
                return self._deny("window_missing", invalidate=True)
            _, pid = self._api.GetWindowThreadProcessId(self._hwnd)
            if pid <= 0 or (self._pid is not None and pid != self._pid):
                return self._deny("pid_changed", invalidate=True)
            if self._api.GetClassName(self._hwnd) != "UnityWndClass":
                return self._deny("window_class_changed", invalidate=True)
            name, created = self._api.GetProcessIdentity(pid)
            identity = (ntpath.basename(name).casefold(), created)
            if (identity[0] not in ("azurpromilia.exe", "azurpromiliajp.exe") or not math.isfinite(created)
                    or created <= 0 or (self._process_identity is not None
                                       and identity != self._process_identity)):
                return self._deny("process_identity_changed", invalidate=True)
            if not releasing or require_visible:
                if not self._api.IsWindowVisible(self._hwnd):
                    return self._deny("window_hidden")
                if self._api.IsIconic(self._hwnd):
                    return self._deny("window_minimized")
            self._pid, self._process_identity = pid, identity
            return True
        except Exception:
            return self._deny("window_check_failed")

    def _read_client_size(self):
        left, top, right, bottom = map(_integer, self._api.GetClientRect(self._hwnd))
        size = (right - left, bottom - top)
        expected = self._client_size or _REQUIRED_CLIENT_SIZE
        if left != 0 or top != 0 or size != expected:
            self._geometry_invalidated = self._invalidated = True
            raise ValueError("物理客户区已改变，后台首版要求固定 1920×1080")
        if self._client_size is None:
            self._client_size = size
        return size

    def can_input(self) -> bool:
        """只读查询当前新输入许可；不派发、不激活，不取得 flight 锁。"""
        with self._input_lock:
            if not self._guard():
                return False
            try:
                self._read_client_size()
            except Exception:
                return self._deny("client_geometry_mismatch")
            return self._guard()

    def in_foreground(self) -> bool:
        with self._input_lock:
            if not self._guard(releasing=True, require_visible=True):
                return False
            try:
                return self._api.GetForegroundWindow() == self._hwnd
            except Exception:
                return False

    def activate(self) -> bool:
        """后台通道不提供激活；调用也不会发送激活消息。"""
        with self._input_lock:
            return self._deny("activation_unsupported")

    def send_relative_mouse(self, *args, **kwargs) -> bool:
        with self._input_lock:
            return self._deny("relative_mouse_unsupported")

    def _post(self, msg, wparam, lparam, *, releasing=False, extra_allowed=None):
        # 最终派发前再次核对，防止几何/HUD/键码查询期间目标改变。
        if extra_allowed is not None:
            try:
                if not extra_allowed():
                    return self._deny("park_not_allowed")
            except Exception:
                return self._deny("park_check_failed")
        if releasing:
            if not self._guard(releasing=True):
                return False
        elif not self.can_input():
            return False
        try:
            result = self._api.PostMessage(self._hwnd, msg, wparam, lparam)
            if result is not None and not result:
                raise OSError("PostMessage 返回失败")
        except Exception as exc:
            self._failed += 1
            self._last_error = "post_failed"
            self._last_result = "post_failed"
            logger.debug("后台消息提交失败 hwnd=%s: %s", self._hwnd, exc)
            return False
        self._queued += 1
        self._last_error = None
        self._last_result = "message_queued"
        return True

    @staticmethod
    def _key_identity(key):
        if not isinstance(key, str):
            return None
        name = key.lower()
        name = _KEY_ALIASES.get(name, name)
        if name in _SPECIAL_KEYS or (len(name) == 1 and name in "abcdefghijklmnopqrstuvwxyz0123456789"):
            return name
        if name in {f"f{number}" for number in range(1, 13)}:
            return name
        # Alt/Win/组合键/Unicode/裸 VK 不在首版消息合同中。
        return None

    def _key_code(self, name):
        if name in self._pressed_codes:
            return self._pressed_codes[name]
        if name in _SPECIAL_KEYS:
            vk, scan_vk, extended = _SPECIAL_KEYS[name]
        else:
            vk = ord(name.upper()) if len(name) == 1 else 0x70 + int(name[1:]) - 1
            scan_vk, extended = vk, False
        try:
            mapped = _integer(self._api.MapVirtualKey(scan_vk, MAPVK_VK_TO_VSC_EX))
            if mapped <= 0 or mapped > 0xFFFF or (mapped >> 8) not in (0, 0xE0):
                raise ValueError("不支持的扫描码")
            scan = mapped & 0xFF
            if not scan:
                raise ValueError("缺失扫描码")
            return vk, scan, extended or (mapped >> 8) == 0xE0
        except Exception:
            self._deny("key_mapping_failed")
            return None

    @staticmethod
    def _key_lparam(code, *, up=False, repeat=False):
        _, scan, extended = code
        return (1 | (scan << 16) | (int(extended) << 24)
                | (int(up or repeat) << 30) | (int(up) << 31))

    def send_key_down(self, key, activate=True) -> bool:
        """activate 为 Native 签名兼容参数，始终忽略。"""
        with self._input_lock:
            name = self._key_identity(key)
            if name is None:
                return self._deny("unsupported_key")
            code = self._key_code(name)
            if code is None:
                return False
            count = self._pressed_keys.get(name, 0)
            if not self._post(WM_KEYDOWN, code[0], self._key_lparam(code, repeat=count > 0)):
                return False
            self._pressed_keys[name] = count + 1
            self._pressed_codes[name] = code
            return True

    def send_key_up(self, key) -> bool:
        """仅释放本实例拥有的键；取消后也可清理，身份/窗口门控仍生效。"""
        with self._input_lock:
            name = self._key_identity(key)
            if name is None:
                return self._deny("unsupported_key")
            count = self._pressed_keys.get(name, 0)
            if not count:
                return True
            code = self._pressed_codes[name]
            if not self._post(WM_KEYUP, code[0], self._key_lparam(code, up=True), releasing=True):
                self._residual_keys.add(name)
                return False
            if count == 1:
                del self._pressed_keys[name]
                del self._pressed_codes[name]
                self._residual_keys.discard(name)
            else:
                self._pressed_keys[name] = count - 1
            return True

    def key_press(self, key, down_time=0.02) -> bool:
        if not self.send_key_down(key):
            return False
        try:
            if down_time > 0:
                time.sleep(down_time)
        finally:
            released = self.send_key_up(key)
        return released

    @staticmethod
    def _make_lparam(x, y):
        return (x & 0xFFFF) | ((y & 0xFFFF) << 16)

    @staticmethod
    def _button_messages(button):
        if button not in _BUTTONS:
            raise ValueError(f"未知的鼠标按键：{button}")
        return _BUTTONS[button]

    def _mouse_mask(self, *, add=None, remove=None):
        mask = 0
        for button, (_, _, flag) in _BUTTONS.items():
            if button != remove and (button in self._pressed_buttons or button == add):
                mask |= flag
        if any(key in self._pressed_keys for key in ("lshift", "rshift")):
            mask |= 0x0004
        if any(key in self._pressed_keys for key in ("lctrl", "rctrl")):
            mask |= 0x0008
        return mask

    def _hud_clear(self, point):
        try:
            callback = self._hud_avoid
            if callback is None:
                from skibo.patrol_hud import active_client_rect
                callback = active_client_rect
            rect = callback(self._hwnd)
            if rect is None:
                return True
            x, y, width, height = map(_integer, rect)
            if width < 0 or height < 0:
                raise ValueError("HUD 区域无效")
            if x <= point[0] < x + width and y <= point[1] < y + height:
                return self._deny("hud_occluded")
            return True
        except Exception:
            return self._deny("hud_check_failed")

    def _mouse_message(self, msg, point, mask, *, releasing=False, avoid_hud=False,
                       delta=None, frame_size=None, extra_allowed=None):
        if not self._guard(releasing=releasing):
            return False
        try:
            point = tuple(map(_integer, point))
            if avoid_hud and not self._hud_clear(point):
                return False
            if releasing:
                # 松键只清理冻结客户区内的位置；隐藏、最小化、resize 都不能
                # 阻止已拥有 BUTTONUP，不读取当前几何或重新计算缩放。
                size = self._client_size
                if size is None:
                    return self._deny("client_geometry_missing")
                if not (0 <= point[0] < size[0] and 0 <= point[1] < size[1]):
                    button = next(name for name, (_, up, _) in _BUTTONS.items() if up == msg)
                    point = self._virtual_cursor or self._pressed_buttons[button]
            else:
                size = self._read_client_size()
            if frame_size is not None and size != frame_size:
                return self._deny("client_geometry_mismatch")
            x, y = point
            if not (0 <= x < size[0] and 0 <= y < size[1] and x <= 32767 and y <= 32767):
                return self._deny("client_point_outside")
            message_point = point
            if msg == WM_MOUSEWHEEL:
                delta = _integer(delta)
                if not -32768 <= delta <= 32767:
                    return self._deny("wheel_delta_outside")
                message_point = tuple(map(_integer, self._api.ClientToScreen(self._hwnd, point)))
                if len(message_point) != 2 or any(not -32768 <= v <= 32767 for v in message_point):
                    return self._deny("screen_point_outside")
                mask |= (delta & 0xFFFF) << 16
        except Exception:
            return self._deny("mouse_geometry_failed")
        if not self._post(msg, mask, self._make_lparam(*message_point), releasing=releasing,
                          extra_allowed=extra_allowed):
            return False
        self._virtual_cursor = point
        return True

    def mouse_down(self, x, y, button="left") -> bool:
        msg, _, _ = self._button_messages(button)
        with self._input_lock:
            if button in self._pressed_buttons:
                return self._deny("button_already_owned")
            if not self._mouse_message(msg, (x, y), self._mouse_mask(add=button), avoid_hud=True):
                return False
            self._pressed_buttons[button] = self._virtual_cursor
            return True

    def mouse_up(self, x, y, button="left") -> bool:
        _, msg, _ = self._button_messages(button)
        with self._input_lock:
            if button not in self._pressed_buttons:
                return True
            if not self._mouse_message(msg, (x, y), self._mouse_mask(remove=button), releasing=True):
                self._residual_buttons.add(button)
                return False
            del self._pressed_buttons[button]
            self._residual_buttons.discard(button)
            return True

    def mouse_move(self, x, y) -> bool:
        with self._input_lock:
            return self._mouse_message(WM_MOUSEMOVE, (x, y), self._mouse_mask())

    def click(self, x, y, delay=0.05) -> bool:
        if not self.mouse_down(x, y):
            return False
        try:
            if delay > 0:
                time.sleep(delay)
        finally:
            released = self.mouse_up(x, y)
        return released

    def scroll(self, x, y, delta) -> bool:
        """delta 沿用 Native 的原始滚轮量（通常为 ±120），坐标转换为屏幕像素。"""
        with self._input_lock:
            return self._mouse_message(WM_MOUSEWHEEL, (x, y), self._mouse_mask(),
                                       delta=delta, avoid_hud=True)

    def release_all(self) -> bool:
        """取消/隐藏/最小化后清理；身份失配或提交失败时保留未释放记录。"""
        with self._input_lock:
            ok = True
            for name, count in tuple(self._pressed_keys.items()):
                for _ in range(count):
                    if not self.send_key_up(name):
                        ok = False
                        break
            for button, point in tuple(self._pressed_buttons.items()):
                # 采用最后提交的客户区位置，避免拖动结束时跳回起点。
                if not self.mouse_up(*(self._virtual_cursor or point), button=button):
                    ok = False
            if not ok:
                logger.warning("后台松键仍有残留 hwnd=%s pid=%s keys=%s buttons=%s",
                               self._hwnd, self._pid, self._pressed_keys, self._pressed_buttons)
            return ok

    def park_map_cursor(self, hwnd, frame_shape, allowed):
        """返回 (之前的虚拟客户区位置或 None, 目标客户区位置)。

        仅证明 WM_MOUSEMOVE 入队；不读取或移动物理光标，也不声称悬停已解除。
        帧必须与当前物理客户区严格同尺寸，始终不做缩放。
        """
        with self._input_lock:
            try:
                if hwnd != self._hwnd or not allowed():
                    self._deny("park_not_allowed")
                    return None
                height, width = map(_integer, frame_shape[:2])
                if min(width, height) <= 0:
                    raise ValueError("无效帧尺寸")
            except Exception:
                self._deny("park_geometry_failed")
                return None
            previous = self._virtual_cursor
            target = (40, height // 2)
            if not self._mouse_message(WM_MOUSEMOVE, target, self._mouse_mask(),
                                       frame_size=(width, height), extra_allowed=allowed):
                return None
            return previous, target

    def stats(self) -> dict:
        """无 OS 调用的独立快照；owned/residual 表示提交账，不是游戏按键状态。"""
        with self._input_lock:
            return {
                "mode": "background", "backend": "win32_post_message",
                "support": self.support, "hwnd": self._hwnd, "pid": self._pid,
                "queued_messages": self._queued, "denied_actions": self._denied,
                "failed_messages": self._failed, "last_result": self._last_result,
                "last_error": self._last_error, "invalidated": self._invalidated,
                "identity_invalidated": self._identity_invalidated,
                "geometry_invalidated": self._geometry_invalidated,
                "client_size": self._client_size,
                "owned_keys": dict(self._pressed_keys),
                "owned_buttons": dict(self._pressed_buttons),
                "residual_keys": {key: self._pressed_keys[key] for key in self._residual_keys},
                "residual_buttons": {key: self._pressed_buttons[key] for key in self._residual_buttons},
                "virtual_cursor": self._virtual_cursor,
            }

    def status(self) -> dict:
        return self.stats()
