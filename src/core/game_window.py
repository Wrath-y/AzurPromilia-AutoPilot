"""按窗口查询合同选择目标；不缓存句柄，不激活窗口。"""
from dataclasses import dataclass
import time

import psutil
import pywintypes
import win32gui
import win32process

DEFAULT_WINDOW_CONFIG = {
    "exe": ["AzurPromilia.exe", "AzurPromiliaJP.exe"],
    "hwnd_class": "UnityWndClass",
}
_LOOKUP_ERRORS = (OSError, psutil.Error, pywintypes.error)


def _allowed_names(value, normalize):
    values = (value,) if isinstance(value, str) else value or ()
    return frozenset(normalize(str(item)) for item in values if item)


@dataclass(frozen=True)
class _WindowQuery:
    executables: frozenset
    classes: frozenset

    def accepts(self, handle):
        """一次查询同时核可见性、窗口类和进程名；异常视为不匹配。"""
        try:
            if not handle or not win32gui.IsWindowVisible(handle):
                return False
            window_class = win32gui.GetClassName(handle)
            if self.classes and window_class not in self.classes:
                return False
            if self.executables:
                process_id = win32process.GetWindowThreadProcessId(handle)[1]
                executable = psutil.Process(process_id).name().casefold()
                if executable not in self.executables:
                    return False
            return True
        except _LOOKUP_ERRORS:
            return False

    def select(self):
        try:
            foreground = win32gui.GetForegroundWindow()
        except _LOOKUP_ERRORS:
            foreground = 0
        if self.accepts(foreground):
            return foreground

        # 逐个归约候选，只保留当前最大窗口；不建立可过期的候选列表。
        best_handle, best_size = 0, -1

        def visit(handle, _context):
            nonlocal best_handle, best_size
            if self.accepts(handle):
                try:
                    rect = win32gui.GetWindowRect(handle)
                    extent = [max(0, rect[i + 2] - rect[i]) for i in (0, 1)]
                    size = extent[0] * extent[1]
                    if size > best_size or (size == best_size and handle > best_handle):
                        best_handle, best_size = handle, size
                except _LOOKUP_ERRORS:
                    pass
            return True

        try:
            win32gui.EnumWindows(visit, None)
        except _LOOKUP_ERRORS:
            return 0
        # 枚举期间句柄可能被复用；返回前重新核身份，不把旧查询当输入许可。
        return best_handle if best_handle and self.accepts(best_handle) else 0


def find_game_hwnd(window_config: dict | None = None, timeout: float = 0.5,
                   interval: float = 0.1) -> int:
    """优先合格前台窗，否则选最大外框，面积相同选较大句柄。

    超时仅约束查找重试，不缓存窗口身份。返回句柄不代表后续输入已获准；
    输入/捕获通道仍分别执行其绑定、分辨率及生命周期检查。
    """
    config = window_config or {}
    query = _WindowQuery(
        _allowed_names(config.get("exe") or DEFAULT_WINDOW_CONFIG["exe"], str.casefold),
        _allowed_names(config.get("hwnd_class") or DEFAULT_WINDOW_CONFIG["hwnd_class"], str),
    )
    if not (query.executables or query.classes):
        return 0
    expires = time.monotonic() + max(0.0, timeout)
    while True:
        selected = query.select()
        if selected:
            return selected
        remaining = expires - time.monotonic()
        if remaining <= 0:
            return 0
        time.sleep(min(max(0.001, interval), remaining))
