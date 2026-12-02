"""启动安全门控检查，共享实际输入的进程/窗口身份选择器。"""
from __future__ import annotations

import ctypes


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


# 保留兼容常量；身份判断不再使用模糊标题匹配。
GAME_TITLE_KEYWORDS = ('蓝色星原', 'AzurPromilia', 'Project-AP', 'Azur')
GAME_WINDOW_CLASS = 'UnityWndClass'
EXPECTED_GAME_WIDTH = 1920
EXPECTED_GAME_HEIGHT = 1080


def find_game_window(target_hwnd: int | None = None, window_config: dict | None = None):
    """返回实际目标 (hwnd,title,物理客户区宽,高)；零目标不另选窗口。"""
    try:
        import win32gui
        from src.core.game_window import find_game_hwnd
        hwnd = find_game_hwnd(window_config, timeout=0) if target_hwnd is None else target_hwnd
        if not hwnd or not win32gui.IsWindow(hwnd) or not win32gui.IsWindowVisible(hwnd):
            return 0, '', 0, 0
        title = win32gui.GetWindowText(hwnd)
    except Exception:
        return 0, '', 0, 0

    try:
        if win32gui.IsIconic(hwnd):
            return hwnd, title, 0, 0
        awareness = ctypes.windll.user32.SetThreadDpiAwarenessContext
        awareness.argtypes = [ctypes.c_void_p]
        awareness.restype = ctypes.c_void_p
        previous = awareness(ctypes.c_void_p(-4))
        if not previous:
            return hwnd, title, 0, 0
        try:
            rect = win32gui.GetClientRect(hwnd)
            width, height = max(0, rect[2] - rect[0]), max(0, rect[3] - rect[1])
            if win32gui.IsIconic(hwnd):
                width, height = 0, 0
        finally:
            # 只临时改变当前线程，读取失败也恢复；不修改进程全局DPI策略。
            restored = awareness(previous)
        return hwnd, title, width if restored else 0, height if restored else 0
    except Exception:
        # 窗口身份与尺寸检查分开：未知客户区不允许退回逻辑尺寸或外框尺寸。
        return hwnd, title, 0, 0


GWL_STYLE = -16
GWL_EXSTYLE = -20
WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_POPUP = 0x80000000
WS_EX_TOPMOST = 0x00000008
QUNS_RUNNING_D3D_FULL_SCREEN = 3


def detect_window_display_mode(hwnd: int) -> tuple[str, bool, str]:
    """检测目标游戏窗口显示模式：仅放行窗口化与无边框窗口，拦截独占全屏与最小化。

    返回 (mode_key, mode_ok, mode_label)。在非真实 HWND（例如单元测试 mock）下默认放行。
    """
    if not hwnd:
        return 'unknown', False, '未知'
    try:
        import win32gui
        if not win32gui.IsWindow(hwnd):
            return 'windowed', True, '窗口化'
        if win32gui.IsIconic(hwnd):
            return 'minimized', False, '已最小化'
        style = int(win32gui.GetWindowLong(hwnd, GWL_STYLE))
        ex_style = int(win32gui.GetWindowLong(hwnd, GWL_EXSTYLE))
        has_frame = bool((style & WS_CAPTION) or (style & WS_THICKFRAME))
        if has_frame:
            return 'windowed', True, '窗口化'
        # 无标题栏窗口：检查是否为 D3D 独占全屏（SHQueryUserNotificationState 或 Unity 置顶独占全屏样式）
        is_d3d_fs = False
        try:
            state = ctypes.c_int(0)
            hr = ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))
            if hr == 0 and state.value == QUNS_RUNNING_D3D_FULL_SCREEN:
                fg = win32gui.GetForegroundWindow()
                if not fg or fg == hwnd:
                    is_d3d_fs = True
        except Exception:
            pass
        if is_d3d_fs or ((ex_style & WS_EX_TOPMOST) and (style & WS_POPUP)):
            return 'exclusive_fullscreen', False, '独占全屏'
        return 'borderless', True, '无边框'
    except Exception:
        return 'windowed', True, '窗口化'


def game_gate(target_hwnd: int | None = None, window_config: dict | None = None) -> dict:
    """只读校验物理客户区严格为1920×1080且为窗口化/无边框，不代表游戏实际接收输入。"""
    hwnd, title, width, height = find_game_window(target_hwnd, window_config)
    mode_key, mode_ok, mode_label = detect_window_display_mode(hwnd) if hwnd else ('unknown', False, '未知')
    size_ok = bool(hwnd and width == EXPECTED_GAME_WIDTH and height == EXPECTED_GAME_HEIGHT)
    resolution_ok = bool(size_ok and mode_ok)
    expected = f'{EXPECTED_GAME_WIDTH}×{EXPECTED_GAME_HEIGHT}'
    current = f'{width}×{height}' if width > 0 and height > 0 else '未知'
    correction = f'请在游戏设置中将画面改为 {expected} 窗口化或无边框窗口'
    if not hwnd:
        reason = f'未检测到目标游戏窗口，当前游戏画面 {current}；请打开游戏，{correction}'
    elif mode_key == 'exclusive_fullscreen':
        reason = f'当前游戏为独占全屏（{current}），可能导致截图失败或黑屏；{correction}（如仍截不到画面可到设置→安全与诊断切换 BitBlt）'
    elif width <= 0 or height <= 0 or mode_key == 'minimized':
        reason = f'当前游戏画面尺寸未知（窗口可能已最小化或为独占全屏）；请恢复游戏窗口，{correction}'
    elif not size_ok:
        reason = f'当前游戏画面 {current}，要求 {expected}；{correction}'
    else:
        reason = ''
    return {'ok': resolution_ok, 'hwnd': hwnd, 'title': title,
            'width': width, 'height': height, 'connected': bool(hwnd),
            'expected_width': EXPECTED_GAME_WIDTH, 'expected_height': EXPECTED_GAME_HEIGHT,
            'current': current, 'reason': reason, 'resolution_ok': resolution_ok,
            'window_mode': mode_key, 'window_mode_ok': mode_ok, 'window_mode_label': mode_label}
