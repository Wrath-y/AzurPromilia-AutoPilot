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

    def state(self):
        return {'ok': True, 'maximized': bool(self.maximized)}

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
            # 无边框窗口上 maximized/restored 事件可能不派发；不能只靠事件记录状态，
            # 否则再次点击仍会执行“最大化”，按钮看着没有变化。按当前状态显式切换并乐观记录。
            target = not self.maximized
            if target:self.window.maximize()
            else:self.window.restore()
            self.maximized = target
        elif action == 'close':self.window.destroy()
        elif action == 'drag':self._start_native_drag()
        else:raise ValueError('未知窗口操作')
        return {'ok': True, 'maximized': self.maximized}
