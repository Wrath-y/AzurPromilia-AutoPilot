"""无边框窗口控制；不接触引擎，关闭仍触发原生closing保护。"""
import ctypes
import sys

_WM_NCLBUTTONDOWN = 0x00A1
_HTCAPTION = 2


class DesktopChrome:
    def __init__(self, window):
        self.window = window
        self.maximized = False
        window.events.maximized += self._maximized
        window.events.restored += self._restored

    def _maximized(self, *_args):
        self.maximized = True

    def _restored(self, *_args):
        self.maximized = False

    def _start_native_drag(self):
        """使用 Windows 原生 WM_NCLBUTTONDOWN(HTCAPTION) 拖动窗口，绕开 pywebview JS 拖动状态卡死。"""
        if sys.platform != 'win32':
            return
        native = getattr(self.window, 'native', None)
        if native is None:
            return
        try:
            handle = native.Handle
            hwnd = int(handle.ToInt64()) if hasattr(handle, 'ToInt64') else int(handle)
        except Exception:
            return
        if not hwnd:
            return
        user32 = ctypes.windll.user32

        def _do_drag():
            try:
                user32.ReleaseCapture()
                user32.PostMessageW(hwnd, _WM_NCLBUTTONDOWN, _HTCAPTION, 0)
            except Exception:
                pass

        try:
            from System import Action
            if getattr(native, 'InvokeRequired', False):
                native.BeginInvoke(Action(_do_drag))
            else:
                _do_drag()
        except Exception:
            _do_drag()

    def command(self, action):
        if action == 'minimize':self.window.minimize()
        elif action == 'maximize':
            if self.maximized:self.window.restore()
            else:self.window.maximize()
        elif action == 'close':self.window.destroy()
        elif action == 'drag':self._start_native_drag()
        else:raise ValueError('未知窗口操作')
        return {'ok': True, 'maximized': self.maximized}
