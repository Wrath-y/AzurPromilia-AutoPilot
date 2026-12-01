"""输入交互基类。

职责：面向游戏窗口的**底层输入通道**——鼠标消息（PostMessage 后台点击）、
键盘（前台 pynput）、以及大地图的光标停放。

坐标系约定：``click`` / ``mouse_*`` 收到的 x/y 均为**游戏客户区像素**。
键盘输入依赖窗口处于前台；``send_key_down(activate=True)`` 会先尝试把窗口
置前，失败即返回 False（不静默发送）。
"""

from __future__ import annotations

import threading
import time
from typing import Any

import win32api
import win32con
import win32gui
from pynput.keyboard import Controller, Key, KeyCode

from src.core.game_window import find_game_hwnd
from src.core.logger import Logger

logger = Logger.get_logger(__name__)

# pynput 已提供的键名直接查属性；只保留调用方使用的语义差异。
_KEY_NAMES = {"escape": "esc", "pageup": "page_up", "pagedown": "page_down"}


def convert_key(key: Any) -> Any:
    """原生键对象直通；字符串按 pynput 属性及左右修饰键规则解析。"""
    if isinstance(key, (Key, KeyCode)):
        return key
    name = str(key).lower()
    name = _KEY_NAMES.get(name, name)
    if name[:1] in ("l", "r") and name[1:] in ("shift", "ctrl", "alt"):
        name = f"{name[1:]}_{name[0]}"
    return getattr(Key, name, name)


class _HwndWindowStub:
    """兼容旧接口：承载当前目标窗口句柄。"""

    def __init__(self, hwnd: int = 0):
        self.hwnd = hwnd


class NativeInteraction:
    """基于 Windows PostMessage 与 pynput 的游戏输入交互层。"""

    def __init__(self, hwnd: int | None = None, *, keyboard=None):
        self._hwnd = hwnd or 0
        self.hwnd_window = _HwndWindowStub(self._hwnd)
        self.keyboard = keyboard if keyboard is not None else Controller()
        self._input_lock = threading.RLock()
        self._pressed_buttons = {}
        # 已成功按下的按键计数（规范化身份 -> 次数）；松键只释放按下过的键，
        # 避免向别的应用发送未配对的释放事件。
        self._pressed_keys: dict[str, int] = {}
        self._pressed_objects: dict[str, Any] = {}

    # ── 窗口 ─────────────────────────────────────────────

    @property
    def hwnd(self) -> int:
        """目标窗口句柄；失效或未设置时重新按配置查找。"""
        if not self._hwnd or not win32gui.IsWindow(self._hwnd):
            self._hwnd = find_game_hwnd() or 0
            self.hwnd_window.hwnd = self._hwnd
        return self._hwnd

    def in_foreground(self) -> bool:
        """目标窗口是否在前台。"""
        target = self.hwnd
        return bool(target) and win32gui.GetForegroundWindow() == target

    def activate(self) -> bool:
        """尝试把目标窗口置前；返回是否确认成功。"""
        from src.interaction.mouse import active_and_send_mouse_delta

        target = self.hwnd
        if not target:
            return False
        if win32gui.GetForegroundWindow() == target:
            return True
        return bool(active_and_send_mouse_delta(target, only_activate=True))

    # ── 鼠标（PostMessage）───────────────────────────────

    def post(self, msg: int, wparam: int = 0, lparam: int = 0) -> bool:
        """向目标窗口 PostMessage。"""
        target = self.hwnd
        if not target:
            return False
        try:
            win32gui.PostMessage(target, msg, wparam, lparam)
            return True
        except Exception as e:
            logger.debug("PostMessage 失败: %s", e)
            return False

    @staticmethod
    def _make_lparam(x: int, y: int) -> int:
        return (int(y) << 16) | (int(x) & 0xFFFF)

    def click(self, x: int, y: int, delay: float = 0.05) -> bool:
        """后台点击指定客户区像素位置。"""
        if not self.mouse_down(x, y):
            return False
        try:
            if delay > 0:
                time.sleep(delay)
        finally:
            released = self.mouse_up(x, y)
        return released

    @staticmethod
    def _button_messages(button):
        messages = {
            "left": (win32con.WM_LBUTTONDOWN, win32con.WM_LBUTTONUP, win32con.MK_LBUTTON),
            "right": (win32con.WM_RBUTTONDOWN, win32con.WM_RBUTTONUP, win32con.MK_RBUTTON),
            "middle": (win32con.WM_MBUTTONDOWN, win32con.WM_MBUTTONUP, win32con.MK_MBUTTON),
        }
        if button not in messages:
            raise ValueError(f"未知的鼠标按键：{button}")
        return messages[button]

    def mouse_down(self, x: int, y: int, button: str = "left") -> bool:
        from src.interaction.input_regions import hud_path_blocked

        msg, _, wparam = self._button_messages(button)
        with self._input_lock:
            if hud_path_blocked(self.hwnd, (x, y)):
                return False
            if self.post(msg, wparam, self._make_lparam(x, y)):
                self._pressed_buttons[button] = (x, y)
                return True
            return False

    def mouse_up(self, x: int, y: int, button: str = "left") -> bool:
        _, msg, _ = self._button_messages(button)
        with self._input_lock:
            if self.post(msg, 0, self._make_lparam(x, y)):
                self._pressed_buttons.pop(button, None)
                return True
            return False

    def mouse_move(self, x: int, y: int) -> bool:
        from src.interaction.input_regions import hud_path_blocked

        with self._input_lock:
            wparam = 0
            if self._pressed_buttons:
                hwnd = self.hwnd
                for button, previous in self._pressed_buttons.items():
                    if hud_path_blocked(hwnd, previous, (x, y)):
                        return False
                    wparam |= self._button_messages(button)[2]
            if not self.post(win32con.WM_MOUSEMOVE, wparam, self._make_lparam(x, y)):
                return False
            # 下一段从实际提交的位置开始；拒绝或提交失败不改变释放位置。
            for button in self._pressed_buttons:
                self._pressed_buttons[button] = (x, y)
            return True

    def scroll(self, x: int, y: int, delta: int) -> bool:
        """滚轮滚动（delta: 正向前，负向后）；HUD 覆盖目标时不提交。"""
        from src.interaction.input_regions import hud_path_blocked

        with self._input_lock:
            if hud_path_blocked(self.hwnd, (x, y)):
                return False
            wparam = (int(delta) & 0xFFFF) << 16
            return self.post(win32con.WM_MOUSEWHEEL, wparam, self._make_lparam(x, y))

    # ── 键盘（前台 pynput）───────────────────────────────

    @staticmethod
    def _key_identity(key: Any) -> str:
        """按键身份归一：esc 与 escape 视为同一个键。"""
        converted = convert_key(key)
        character = getattr(converted, "char", None)
        return str(character if character is not None else converted).lower()

    def send_key_down(self, key: Any, activate: bool = True) -> bool:
        """按下按键。

        Args:
            key: 键名（``"w"`` / ``"space"`` / ``"lshift"`` …）。
            activate: 为 True 时先确保窗口在前台（失败返回 False）；
                调用方若已自行验证前台，可传 False 跳过检查。

        Returns:
            bool: 是否成功发送。
        """
        if activate and not self.in_foreground() and not self.activate():
            logger.warning("按键按下被拒绝：窗口未能置前 key=%s", key)
            return False
        with self._input_lock:
            try:
                self.keyboard.press(convert_key(key))
            except Exception as e:
                logger.warning("按键按下失败 key=%s: %s", key, e)
                return False
            identity = self._key_identity(key)
            self._pressed_keys[identity] = self._pressed_keys.get(identity, 0) + 1
            self._pressed_objects[identity] = convert_key(key)
            return True

    def send_key_up(self, key: Any) -> bool:
        """松开按键；只释放确实按下过的键（配对保护）。"""
        identity = self._key_identity(key)
        with self._input_lock:
            if self._pressed_keys.get(identity, 0) <= 0:
                return True
            try:
                self.keyboard.release(convert_key(key))
            except Exception as e:
                logger.warning("按键松开失败 key=%s: %s", key, e)
                return False
            self._pressed_keys[identity] -= 1
            if self._pressed_keys[identity] <= 0:
                del self._pressed_keys[identity]
                self._pressed_objects.pop(identity, None)
            return True

    def release_all(self) -> bool:
        """Best-effort owned cleanup; unsuccessful records remain retryable."""
        with self._input_lock:
            ok = True
            for identity, count in tuple(self._pressed_keys.items()):
                key = self._pressed_objects[identity]
                for _ in range(count):
                    if not self.send_key_up(key):
                        ok = False
                        break
            for button, (x, y) in tuple(self._pressed_buttons.items()):
                if not self.mouse_up(x, y, button):
                    ok = False
            return ok

    def key_press(self, key: Any, down_time: float = 0.02) -> bool:
        """单击一次（按下 → 短暂停顿 → 松开）。"""
        if not self.send_key_down(key):
            return False
        try:
            if down_time > 0:
                time.sleep(down_time)
        finally:
            released = self.send_key_up(key)
        return released

    # ── 大地图光标停放 ───────────────────────────────────

    def park_map_cursor(self, hwnd: int, frame_shape, allowed):
        """把物理光标停到大地图左侧（防悬停误触地图元素）。

        调用方必须已确认处于大地图；本方法绝不激活窗口。窗口不符 / 未获授权 /
        客户区尺寸与帧尺寸不一致时返回 None——不做任何猜测性缩放补偿，
        也不在失焦后恢复光标（避免误移镜头或其他应用的光标）。

        Returns:
            ``(原光标位置, 停放位置)``；不满足条件时 None。
        """
        if hwnd != self.hwnd or not allowed() or win32gui.GetForegroundWindow() != hwnd:
            return None
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        try:
            height, width = frame_shape[:2]
        except Exception:
            return None
        if (right - left, bottom - top) != (width, height):
            return None

        original = win32api.GetCursorPos()
        parked = win32gui.ClientToScreen(hwnd, (40, height // 2))
        if not allowed() or win32gui.GetForegroundWindow() != hwnd:
            return None
        win32api.SetCursorPos(parked)
        if win32api.GetCursorPos() != parked:
            return None
        return original, parked
