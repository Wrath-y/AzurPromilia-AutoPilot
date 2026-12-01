"""桌面启动辅助：资源目录、用户数据目录与 Windows 前置条件；导入无副作用。"""
from __future__ import annotations

from pathlib import Path
import sys
import os
import time
import threading
from contextlib import contextmanager


class StartupTrace:
    """独立于日志重配置的启动记录；不接收参数、URL或异常正文。"""
    def __init__(self, root, *, enabled=True):
        self.started = time.perf_counter()
        self.handle = None
        if enabled:
            try:
                directory = Path(root) / 'logs'
                directory.mkdir(parents=True, exist_ok=True)
                name = f'startup-{time.time_ns()}-{os.getpid()}.jsonl'
                self.handle = (directory / name).open('x', encoding='utf-8')
            except OSError:
                pass
        self.event('startup', 'begin')

    def event(self, stage, event, *, duration=None, error=None):
        import json
        record = {'stage': stage, 'event': event, 'elapsed_ms': round((time.perf_counter()-self.started)*1000),
                  'pid': os.getpid()}
        if duration is not None:
            record['duration_ms'] = round(duration*1000)
        if error is not None:
            record['error_type'] = type(error).__name__
        line = json.dumps(record, ensure_ascii=False)
        try:
            if self.handle is not None:
                self.handle.write(line + '\n')
                self.handle.flush()
            elif sys.stderr is not None:
                print(line, file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass

    @contextmanager
    def phase(self, stage):
        started = time.perf_counter()
        self.event(stage, 'begin')
        try:
            yield
        except BaseException as exc:
            self.event(stage, 'failed', duration=time.perf_counter()-started, error=exc)
            raise
        else:
            self.event(stage, 'ready', duration=time.perf_counter()-started)

    def close(self):
        self.event('startup', 'end')
        if self.handle is not None:
            self.handle.close()
            self.handle = None


class DesktopInstance:
    """主线程持有命名互斥锁；重启子进程等待旧进程退出后接管。"""
    def __init__(self, root):
        import ctypes
        import hashlib
        from ctypes import wintypes
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        self.kernel.CreateMutexW.restype = wintypes.HANDLE
        self.kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self.kernel.WaitForSingleObject.restype = wintypes.DWORD
        self.kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        identity = hashlib.sha256(os.path.normcase(str(Path(root).resolve())).encode('utf-8')).hexdigest()
        self.handle = self.kernel.CreateMutexW(None, False, 'Local\\APAP-startup-' + identity)
        self.owned = False
        if not self.handle:
            raise OSError('无法创建桌面实例锁')

    def acquire(self, timeout_ms=8000):
        result = self.kernel.WaitForSingleObject(self.handle, timeout_ms)
        self.owned = result in (0, 0x80)  # 正常释放或旧进程意外退出。
        if result not in (0, 0x80, 0x102):
            raise OSError('无法等待桌面实例锁')
        return self.owned

    def close(self):
        if self.handle:
            if self.owned:
                self.kernel.ReleaseMutex(self.handle)
            self.kernel.CloseHandle(self.handle)
            self.handle = None


class StartupFeedback:
    """独立消息循环的非激活提示，不加载CLR、不抢焦点或发送输入。"""
    def __init__(self, *, enabled=False, trace=None):
        self.enabled, self.trace = enabled, trace
        self.text = 'APAP 正在启动，请稍候…'
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.thread = None

    def start(self):
        if self.enabled and sys.platform == 'win32':
            self.thread = threading.Thread(target=self._run, name='kibo-startup-feedback', daemon=True)
            self.thread.start()
            self.ready.wait(1)
        return self

    def update(self, text):
        self.text = text

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(1)

    def _run(self):
        window = None
        try:
            import ctypes
            from ctypes import wintypes
            user = ctypes.WinDLL('user32', use_last_error=True)
            user.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR,
                wintypes.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, ctypes.c_void_p]
            user.CreateWindowExW.restype = wintypes.HWND
            user.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND,
                                         wintypes.UINT, wintypes.UINT, wintypes.UINT]
            user.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
            user.DispatchMessageW.restype = ctypes.c_ssize_t
            user.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
            user.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
            user.UpdateWindow.argtypes = [wintypes.HWND]
            user.SetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPCWSTR]
            user.DestroyWindow.argtypes = [wintypes.HWND]
            width, height = 480, 100
            x, y = (user.GetSystemMetrics(0)-width)//2, (user.GetSystemMetrics(1)-height)//2
            # TOOLWINDOW | NOACTIVATE；STATIC系统窗口无需Python窗口回调。
            window = user.CreateWindowExW(0x08000080, 'STATIC', self.text, 0x80800201,
                                          x, y, width, height, None, None, None, None)
            if not window:
                raise OSError('无法创建启动提示')
            user.ShowWindow(window, 4)  # SW_SHOWNOACTIVATE
            user.UpdateWindow(window)
            self.ready.set()
            message, previous = wintypes.MSG(), self.text
            while not self.stop.wait(.05):
                if previous != self.text:
                    previous = self.text
                    user.SetWindowTextW(window, previous)
                while user.PeekMessageW(ctypes.byref(message), None, 0, 0, 1):
                    user.TranslateMessage(ctypes.byref(message))
                    user.DispatchMessageW(ctypes.byref(message))
        except Exception as exc:
            if self.trace is not None:
                self.trace.event('native_feedback', 'failed', error=exc)
        finally:
            if window:
                user.DestroyWindow(window)
            self.ready.set()

WEBVIEW2_GUID = '{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}'
WEBVIEW2_DOWNLOAD = 'https://developer.microsoft.com/microsoft-edge/webview2/'


def resource_root():
    return Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1])).resolve()


def data_root(requested=None):
    if requested:
        return Path(requested).expanduser().resolve()
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def webview2_version(registry=None):
    """只检查 Evergreen Runtime，不把普通 Edge 浏览器冒充 WebView2。"""
    if sys.platform != 'win32':
        return None
    if registry is None:
        import winreg as registry
    for hive in (registry.HKEY_CURRENT_USER, registry.HKEY_LOCAL_MACHINE):
        for prefix in ('SOFTWARE', r'SOFTWARE\WOW6432Node'):
            path = prefix + rf'\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_GUID}'
            try:
                with registry.OpenKey(hive, path) as key:
                    version, _kind = registry.QueryValueEx(key, 'pv')
                if isinstance(version, str) and version != '0.0.0.0' and all(p.isdecimal() for p in version.split('.')):
                    return version
            except OSError:
                continue
    return None


def is_admin():
    if sys.platform != 'win32':
        return False
    import ctypes
    return bool(ctypes.windll.shell32.IsUserAnAdmin())


def notify_error(message, *, show_dialog=True):
    if sys.stderr is not None:
        print(message, file=sys.stderr, flush=True)
    if show_dialog and sys.platform == 'win32':
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, 'AzurPromilia-AutoPilot · 无法启动', 0x10)
