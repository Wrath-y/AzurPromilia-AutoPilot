"""把游戏窗口拉到前台：逐级绕过 Windows 前台锁。

实机 50caeb88：用户在 Kibo Scan 窗口点“开始”后前台一直是本程序/桌面，
``BringWindowToTop`` 被系统拒绝（error 5，后台进程无权抢前台），游戏收不到 M 键，
开图永远超时。标准绕法（框架拉前 → ALT 解锁 → AttachThreadInput → TOPMOST 翻转）
逐级尝试，每级之后等 0.3 秒验证，任一级验过即返回。

只负责“拉到前台”这一件事；是否允许输入由任务的焦点门控决定。
"""
from __future__ import annotations

import ctypes
import os
import time

import pywintypes
import win32api
import win32con
import win32gui
import win32process

SETTLE_SECONDS = .3
GAME_PROCESS_NAMES = frozenset(('azurpromilia.exe', 'azurpromiliajp.exe'))


def is_own_app_window(hwnd) -> bool:
    """判断前台窗口是否属于 APAP 自身（含原生 C# 桌面宿主或 WebView2 子窗口），避免与用户切回点停止抢焦点。"""
    if not hwnd:
        return False
    try:
        _, pid = win32process.GetWindowThreadProcessId(int(hwnd))
        if pid == os.getpid():
            return True
    except Exception:
        pid = 0
    try:
        title = (win32gui.GetWindowText(int(hwnd)) or '').strip()
        if 'AzurPromilia-AutoPilot' in title or title.endswith('· APAP') or title == 'APAP':
            return True
    except Exception:
        pass
    if pid:
        try:
            import psutil
            proc = psutil.Process(pid)
            name = (proc.name() or '').lower()
            if 'apap_desktop_host' in name or 'azurpromilia-autopilot' in name or 'apap-实机' in name:
                return True
            parent = proc.parent()
            if parent is not None and parent.pid == os.getpid():
                return True
        except Exception:
            pass
    return False


def is_game_process_running() -> bool:
    """判断 AzurPromilia.exe 或 AzurPromiliaJP.exe 是否仍在运行。"""
    try:
        import psutil
        for proc in psutil.process_iter(('name',)):
            name = (proc.info.get('name') or '').lower()
            if name in GAME_PROCESS_NAMES:
                return True
    except Exception:
        return True
    return False


def is_foreground(hwnd) -> bool:
    try:
        return win32gui.GetForegroundWindow() == hwnd
    except Exception:
        return False


def is_window_hung_or_ghost(hwnd, foreground=None) -> bool:
    """判断游戏窗口是否因加载过图短暂无响应，或被 Windows DWM 替换为 Ghost 幽灵窗口。"""
    try:
        if hwnd and ctypes.windll.user32.IsHungAppWindow(int(hwnd)):
            return True
    except Exception:
        pass
    try:
        fg = win32gui.GetForegroundWindow() if foreground is None else foreground
        if fg and fg != hwnd:
            cls = win32gui.GetClassName(int(fg))
            if cls == 'Ghost':
                return True
    except Exception:
        pass
    return False


def request_foreground_once(hwnd):
    """只发一个 Windows 前台请求；不注入 ALT，不绕过系统前台限制。"""
    try:
        win32gui.SetForegroundWindow(hwnd)
    except (OSError, pywintypes.error):
        pass  # 调用方仍以实际前台为准。


class RecoveryFocusUnavailable(RuntimeError):
    """尚未向游戏发送任务操作；窗口交接失败可由用户再次明确发起。"""


def activate_recovery_window(checkpoint, *, sleep=time.sleep):
    """一个明确的恢复请求只激活一次。无 ALT 注入、置顶翻转或跨线程输入绑定。"""
    from src.core.game_window import find_game_hwnd

    def resolve():
        hwnd = find_game_hwnd(timeout=0.)
        if not hwnd:
            raise RecoveryFocusUnavailable('找不到可见的游戏窗口，请确认游戏已打开后再次继续')
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            left, top, right, bottom = win32gui.GetClientRect(hwnd)
        except (OSError, pywintypes.error) as exc:
            raise RecoveryFocusUnavailable('无法读取游戏窗口身份，请重试') from exc
        if not pid or (right-left, bottom-top) != (1920, 1080):
            raise RecoveryFocusUnavailable('游戏窗口客户区不是 1920×1080，未切换或传送')
        return hwnd, pid

    checkpoint()
    bound = resolve()
    if not is_foreground(bound[0]):
        checkpoint()
        if resolve() != bound:
            raise RecoveryFocusUnavailable('倒计时后游戏窗口已更换，未尝试激活')
        request_foreground_once(bound[0])
        sleep(SETTLE_SECONDS)
    checkpoint()
    if resolve() != bound or not is_foreground(bound[0]):
        raise RecoveryFocusUnavailable('系统未将目标游戏窗口切到前台；未传送，可再次点击失败后继续')
    return bound


def force_foreground(hwnd, *, bring_to_front=None, sleep=time.sleep, single_attempt=False) -> bool:
    """尝试把 ``hwnd`` 设为前台窗口，成功返回 True。

    ``single_attempt`` 只发系统前台请求并立即读回；调用者可自行等待稳定，
    不执行普通巡航的重试阶梯。默认行为保持不变。
    """
    if is_foreground(hwnd):
        return True
    if is_window_hung_or_ghost(hwnd):
        return False
    if single_attempt:
        request_foreground_once(hwnd)
        return is_foreground(hwnd)

    def settled():
        sleep(SETTLE_SECONDS)
        return is_foreground(hwnd)

    # 1) 框架自带拉前。
    if callable(bring_to_front):
        try:
            bring_to_front()
        except Exception:
            pass
        if settled():
            return True
    # 2) ALT 键解锁 + SetForegroundWindow：模拟一次 ALT 按键让系统认为当前进程有输入权。
    try:
        win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
        win32api.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
        win32gui.SetForegroundWindow(hwnd)
        if settled():
            return True
    except Exception:
        pass
    # 3) AttachThreadInput：把当前线程挂到前台窗口的输入线程上共享前台权。
    try:
        fg = win32gui.GetForegroundWindow()
        tid_fg, _ = win32process.GetWindowThreadProcessId(fg)
        tid_me = ctypes.windll.kernel32.GetCurrentThreadId()
        if tid_fg and tid_fg != tid_me:
            ctypes.windll.user32.AttachThreadInput(tid_me, tid_fg, True)
            try:
                win32gui.SetForegroundWindow(hwnd)
                win32gui.BringWindowToTop(hwnd)
            finally:
                ctypes.windll.user32.AttachThreadInput(tid_me, tid_fg, False)
        if settled():
            return True
    except Exception:
        pass
    # 4) TOPMOST 翻转：置顶再取消置顶，窗口必然浮到最前。
    try:
        flags = win32con.SWP_NOMOVE | win32con.SWP_NOSIZE
        win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, flags)
        win32gui.SetWindowPos(hwnd, win32con.HWND_NOTOPMOST, 0, 0, 0, 0, flags)
        if settled():
            return True
    except Exception:
        pass
    return is_foreground(hwnd)
