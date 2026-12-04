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
            # 无边框窗口的 maximized/restored 事件可能不派发；如果只靠事件更新状态，
            # 再次点击仍会执行“最大化”且按钮图标没有变化。按当前状态显式切换并乐观记录。
            target = not self.maximized
            if target:self.window.maximize()
            else:self.window.restore()
            self.maximized = target
        elif action == 'close':self.window.destroy()
        elif action == 'drag':self._start_native_drag()
        else:raise ValueError('未知窗口操作')
        return {'ok': True, 'maximized': self.maximized}


class NativeDesktopChrome:
    """独立 C# 原生无边框桌面宿主的窗口控制桥接（零 pywebview / CLR 依赖）。"""

    def __init__(self, proc, hwnd: int = 0):
        self._proc = proc
        self._hwnd = int(hwnd or 0)
        self.maximized = False

    def _is_zoomed(self) -> bool:
        if sys.platform == 'win32' and self._hwnd:
            try:
                return bool(ctypes.windll.user32.IsZoomed(self._hwnd))
            except Exception:
                pass
        return bool(self.maximized)

    def state(self):
        self.maximized = self._is_zoomed()
        return {'ok': True, 'maximized': self.maximized}

    def _send(self, token: str):
        stdin = getattr(self._proc, 'stdin', None)
        if stdin is None:
            return
        try:
            stdin.write(token + '\n')
            stdin.flush()
        except Exception:
            pass

    def command(self, action):
        if action == 'minimize':
            self._send('MINIMIZE')
        elif action == 'maximize':
            self.maximized = not self._is_zoomed()
            self._send('MAXIMIZE')
        elif action == 'close':
            self._send('CLOSE')
        elif action == 'drag':
            self._send('DRAG')
        else:
            raise ValueError('未知窗口操作')
        return {'ok': True, 'maximized': self.maximized}
