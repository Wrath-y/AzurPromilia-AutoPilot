"""系统级急停热键：焦点在游戏、浏览器还是桌面，按下即松开全部按键并停止任务。

用户在设置里自己绑键（``急停热键``），默认留空 = 关闭。用 Win32 ``RegisterHotKey``
注册（不装键盘钩子，不读其他按键）。注册后这组按键被系统独占，游戏收不到，所以
字母/数字必须带 Ctrl/Alt/Win 修饰键，避免吞掉 WASD 等游戏按键。

热键归注册它的线程所有，注册和 ``GetMessageW`` 消息循环都在同一个专用线程里；
停止时向该线程投递 ``WM_QUIT``，线程退出前注销。
"""
from __future__ import annotations

import ctypes
import logging
import threading
from ctypes import wintypes

logger = logging.getLogger(__name__)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
HOTKEY_ID = 1

MODIFIERS = {'Ctrl': MOD_CONTROL, 'Alt': MOD_ALT, 'Shift': MOD_SHIFT, 'Win': MOD_WIN}
_MODIFIER_ALIASES = {'ctrl': 'Ctrl', 'control': 'Ctrl', 'alt': 'Alt', 'shift': 'Shift', 'win': 'Win', 'meta': 'Win'}
#: 可单独使用的键（游戏一般不用）。
SPECIAL_KEYS = {
    'Pause': 0x13, 'ScrollLock': 0x91, 'Insert': 0x2D, 'Delete': 0x2E, 'Home': 0x24, 'End': 0x23,
    'PageUp': 0x21, 'PageDown': 0x22,
    **{f'F{n}': 0x6F + n for n in range(1, 25)},
}
_KEY_ALIASES = {name.lower(): name for name in SPECIAL_KEYS}
_KEY_ALIASES.update({'scroll': 'ScrollLock', 'ins': 'Insert', 'del': 'Delete', 'pgup': 'PageUp', 'pgdn': 'PageDown'})


def parse_hotkey(spec) -> tuple[str, int, int] | None:
    """``'Ctrl+Shift+F12'`` → ``(规范写法, 修饰键位, 虚拟键码)``；空串返回 None（关闭）。

    非法写法抛 ``ValueError``（中文说明，直接给界面显示）。
    """
    if spec is None:
        return None
    if not isinstance(spec, str):
        raise ValueError('急停热键必须是文本，例如 Ctrl+Shift+F12；留空关闭')
    parts = [part.strip() for part in spec.split('+')]
    if parts == ['']:
        return None
    if '' in parts:
        raise ValueError(f'急停热键“{spec}”格式不对，例如 Ctrl+Shift+F12')
    *mods, key = parts
    names = []
    for mod in mods:
        name = _MODIFIER_ALIASES.get(mod.lower())
        if name is None:
            raise ValueError(f'急停热键里的“{mod}”不是修饰键（可用 Ctrl/Alt/Shift/Win）')
        if name in names:
            raise ValueError(f'急停热键里的“{name}”重复了')
        names.append(name)
    if key.lower() in _MODIFIER_ALIASES:
        raise ValueError('急停热键不能只有修饰键，还要一个主键，例如 Ctrl+Shift+F12')
    if len(key) == 1 and key.isascii() and key.isalnum():
        key = key.upper()
        vk = ord(key)
        if not set(names) & {'Ctrl', 'Alt', 'Win'}:
            raise ValueError(f'字母/数字键“{key}”必须配合 Ctrl、Alt 或 Win，否则会吞掉游戏按键')
    elif key.lower() in _KEY_ALIASES:
        key = _KEY_ALIASES[key.lower()]
        vk = SPECIAL_KEYS[key]
    else:
        raise ValueError(f'急停热键不支持“{key}”（可用 F1–F24、Pause、ScrollLock、Insert、Delete、'
                         'Home、End、PageUp、PageDown，或带 Ctrl/Alt/Win 的字母数字）')
    ordered = [name for name in MODIFIERS if name in names]
    modifiers = 0
    for name in ordered:
        modifiers |= MODIFIERS[name]
    return '+'.join([*ordered, key]), modifiers, vk


class PanicHotkey:
    """在专用线程里注册一个急停热键；``on_panic`` 在该线程上同步调用。"""

    def __init__(self, on_panic, user32=None, kernel32=None):
        self._on_panic = on_panic
        self._user32 = user32 if user32 is not None else ctypes.WinDLL('user32', use_last_error=True)
        self._kernel32 = kernel32 if kernel32 is not None else ctypes.WinDLL('kernel32', use_last_error=True)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._thread_id = 0
        self.active: str | None = None

    def bind(self, spec, timeout: float = 2.0) -> str | None:
        """换绑：先注销旧键，再注册 ``spec``（空 = 关闭）。返回生效的规范写法。

        写法非法抛 ``ValueError``；系统拒绝注册（多半已被其他程序占用）抛 ``RuntimeError``，
        此时急停保持关闭。
        """
        parsed = parse_hotkey(spec)
        with self._lock:
            self._stop_locked(timeout)
            if parsed is None:
                return None
            name, modifiers, vk = parsed
            ready = threading.Event()
            result = {}
            thread = threading.Thread(target=self._loop, args=(name, modifiers, vk, ready, result),
                                      name='panic-hotkey', daemon=True)
            thread.start()
            if not ready.wait(timeout) or not result.get('ok'):
                thread.join(timeout)
                raise RuntimeError(f'急停热键 {name} 注册失败，可能已被其他程序占用；请换一个组合')
            self._thread = thread
            self.active = name
            return name

    def stop(self, timeout: float = 2.0):
        with self._lock:
            self._stop_locked(timeout)

    def _stop_locked(self, timeout):
        thread = self._thread
        self._thread = None
        self.active = None
        if thread is None:
            return
        if self._thread_id:
            self._user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        thread.join(timeout)

    def _loop(self, name, modifiers, vk, ready, result):
        self._thread_id = self._kernel32.GetCurrentThreadId()
        result['ok'] = bool(self._user32.RegisterHotKey(None, HOTKEY_ID, modifiers | MOD_NOREPEAT, vk))
        ready.set()
        if not result['ok']:
            logger.warning('急停热键 %s 注册失败（可能已被其他程序占用）', name)
            return
        msg = wintypes.MSG()
        try:
            while self._user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                    logger.warning('急停热键 %s 已按下', name)
                    try:
                        self._on_panic(name)
                    except Exception:
                        logger.exception('急停处理失败')
        finally:
            self._user32.UnregisterHotKey(None, HOTKEY_ID)
