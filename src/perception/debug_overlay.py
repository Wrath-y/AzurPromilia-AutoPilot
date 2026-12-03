"""Windows 原生置顶透明鼠标穿透识别框叠加层（带 WDA_EXCLUDEFROMCAPTURE 防截屏污染）。

仅在用户开启「识别框叠加显示」调试选项时创建并显示：
- 零第三方依赖（纯 ctypes + Win32 GDI）；
- 使用 WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE；
- 强制开启 SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)，确保脚本截屏、
  CNN 识别与导出训练图完全不可见叠加框，零污染。
"""
from __future__ import annotations

from dataclasses import dataclass
import sys
import threading
import time
from typing import Sequence

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _user32 = ctypes.windll.user32
    _gdi32 = ctypes.windll.gdi32
    _kernel32 = ctypes.windll.kernel32
    # 64-bit Windows 必须声明 HWND/POINTER 参数类型，避免 HWND_TOPMOST(-1) 被截断导致 SetWindowPos 静默失败
    _user32.IsWindow.argtypes = [wintypes.HWND]
    _user32.IsWindow.restype = wintypes.BOOL
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.IsIconic.restype = wintypes.BOOL
    _user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetClientRect.restype = wintypes.BOOL
    _user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    _user32.ClientToScreen.restype = wintypes.BOOL
    _user32.SetWindowPos.argtypes = [
        wintypes.HWND, wintypes.HWND,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT,
    ]
    _user32.SetWindowPos.restype = wintypes.BOOL
    _user32.MoveWindow.argtypes = [
        wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.BOOL,
    ]
    _user32.MoveWindow.restype = wintypes.BOOL
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wintypes.BOOL
    _user32.SetLayeredWindowAttributes.argtypes = [wintypes.HWND, wintypes.COLORREF, wintypes.BYTE, wintypes.DWORD]
    _user32.SetLayeredWindowAttributes.restype = wintypes.BOOL
    _user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    _user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    _user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    _user32.CreateWindowExW.restype = wintypes.HWND
    _user32.DestroyWindow.argtypes = [wintypes.HWND]
    _user32.DestroyWindow.restype = wintypes.BOOL
    _user32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, wintypes.LPVOID]
    _user32.SetTimer.restype = ctypes.c_size_t
    _user32.KillTimer.argtypes = [wintypes.HWND, ctypes.c_size_t]
    _user32.KillTimer.restype = wintypes.BOOL
    _user32.PeekMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT,
    ]
    _user32.PeekMessageW.restype = wintypes.BOOL
    _user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.TranslateMessage.restype = wintypes.BOOL
    _user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.DispatchMessageW.restype = ctypes.c_ssize_t
    _user32.InvalidateRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT), wintypes.BOOL]
    _user32.InvalidateRect.restype = wintypes.BOOL
    _user32.UpdateWindow.argtypes = [wintypes.HWND]
    _user32.UpdateWindow.restype = wintypes.BOOL
    _user32.RegisterClassExW.argtypes = [ctypes.c_void_p]
    _user32.RegisterClassExW.restype = wintypes.ATOM
    _user32.BeginPaint.argtypes = [wintypes.HWND, ctypes.c_void_p]
    _user32.BeginPaint.restype = wintypes.HDC
    _user32.EndPaint.argtypes = [wintypes.HWND, ctypes.c_void_p]
    _user32.EndPaint.restype = wintypes.BOOL
    _user32.FillRect.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.HBRUSH]
    _user32.FillRect.restype = ctypes.c_int
    _user32.DrawTextW.argtypes = [wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(wintypes.RECT), wintypes.UINT]
    _user32.DrawTextW.restype = ctypes.c_int
    _user32.PostQuitMessage.argtypes = [ctypes.c_int]
    _user32.PostQuitMessage.restype = None
    _user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.DefWindowProcW.restype = ctypes.c_ssize_t
    _kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    _gdi32.CreateFontW.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR,
    ]
    _gdi32.CreateFontW.restype = wintypes.HFONT
    _gdi32.CreateSolidBrush.argtypes = [wintypes.COLORREF]
    _gdi32.CreateSolidBrush.restype = wintypes.HBRUSH
    _gdi32.CreatePen.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.COLORREF]
    _gdi32.CreatePen.restype = wintypes.HPEN
    _gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _gdi32.SelectObject.restype = wintypes.HGDIOBJ
    _gdi32.GetStockObject.argtypes = [ctypes.c_int]
    _gdi32.GetStockObject.restype = wintypes.HGDIOBJ
    _gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _gdi32.DeleteObject.restype = wintypes.BOOL
    _gdi32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
    _gdi32.SetBkMode.restype = ctypes.c_int
    _gdi32.SetTextColor.argtypes = [wintypes.HDC, wintypes.COLORREF]
    _gdi32.SetTextColor.restype = wintypes.COLORREF
    _gdi32.Rectangle.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    _gdi32.Rectangle.restype = wintypes.BOOL
else:
    ctypes = None
    wintypes = None
    _user32 = _gdi32 = _kernel32 = None


_WS_POPUP = 0x80000000
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000
_LWA_COLORKEY = 0x00000001
_WDA_EXCLUDEFROMCAPTURE = 0x00000011
_SW_SHOWNOACTIVATE = 4
_SW_HIDE = 0
_HWND_TOPMOST = -1
_SWP_NOACTIVATE = 0x0010
_SWP_SHOWWINDOW = 0x0040
_WM_DESTROY = 0x0002
_WM_PAINT = 0x000F
_WM_TIMER = 0x0113
_WM_CLOSE = 0x0010
_PM_REMOVE = 0x0001
_PS_SOLID = 0
_NULL_BRUSH = 5
_TRANSPARENT = 1
_DT_LEFT = 0x00000000
_DT_SINGLELINE = 0x00000020
_DT_VCENTER = 0x00000004
_DT_NOPREFIX = 0x00000800

# Win32 COLORREF is 0x00BBGGRR
_COLORKEY_RGB = 0x00FF00FF  # 纯品红作为透明色键
_LABEL_BG_RGB = 0x00181414  # 深灰黑底条
_LABEL_FG_RGB = 0x00FFFFFF  # 白色文字

COLOR_RED = 0x002A2AFF      # 特殊奇波（红框）
COLOR_ORANGE = 0x000098FF   # 疑似特殊奇波（橙框）
COLOR_YELLOW = 0x0000D6FF   # 奇波蛋（黄框）
COLOR_CYAN = 0x00FFE500     # 3D 浮标（青框）


@dataclass(frozen=True)
class OverlayBox:
    """以游戏客户区像素（与当前识别帧同坐标系）表示的叠加框。"""
    x: float
    y: float
    w: float
    h: float
    label: str
    color_bgr: int = COLOR_RED


def _get_client_screen_rect(hwnd: int | None) -> tuple[int, int, int, int] | None:
    if sys.platform != "win32" or not hwnd or _user32 is None:
        return None
    if not _user32.IsWindow(hwnd) or _user32.IsIconic(hwnd):
        return None
    rect = wintypes.RECT()
    if not _user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w = int(rect.right - rect.left)
    h = int(rect.bottom - rect.top)
    if w <= 0 or h <= 0:
        return None
    pt = wintypes.POINT(0, 0)
    if not _user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return (int(pt.x), int(pt.y), w, h)


class DebugOverlayManager:
    """单例调试叠加层控制器；默认关闭，开启后在独立线程维护透明窗口。"""

    def __init__(self, *, ttl_s: float = 1.6):
        self._lock = threading.Lock()
        self._enabled = False
        self._ttl_s = float(ttl_s)
        self._layers: dict[str, tuple[float, tuple[OverlayBox, ...]]] = {}
        self._target_hwnd: int | None = None
        self._frame_size: tuple[int, int] = (1920, 1080)
        self._overlay_hwnd: int | None = None
        self._thread: threading.Thread | None = None
        self._capture_excluded = False
        self._dirty = False

    def is_enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        with self._lock:
            if self._enabled == flag:
                return
            self._enabled = flag
            self._dirty = True
            if not flag:
                self._layers.clear()
            elif sys.platform == "win32" and (self._thread is None or not self._thread.is_alive()):
                self._thread = threading.Thread(target=self._run_loop, name="apap-debug-overlay", daemon=True)
                self._thread.start()

    def clear(self) -> None:
        with self._lock:
            self._layers.clear()
            self._dirty = True

    def update_layer(
        self,
        layer: str,
        boxes: Sequence[OverlayBox],
        *,
        hwnd: int | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> None:
        if not self._enabled:
            return
        now = time.monotonic()
        with self._lock:
            if hwnd:
                self._target_hwnd = int(hwnd)
            if frame_size and frame_size[0] > 0 and frame_size[1] > 0:
                self._frame_size = (int(frame_size[0]), int(frame_size[1]))
            self._layers[str(layer)] = (now, tuple(boxes))
            self._dirty = True

    def _snapshot(self) -> tuple[bool, int | None, tuple[int, int], list[OverlayBox]]:
        now = time.monotonic()
        with self._lock:
            enabled = self._enabled
            hwnd = self._target_hwnd
            fsize = self._frame_size
            active: list[OverlayBox] = []
            expired = []
            for key, (ts, items) in self._layers.items():
                if now - ts <= self._ttl_s:
                    active.extend(items)
                else:
                    expired.append(key)
            for key in expired:
                del self._layers[key]
            self._dirty = False
            return enabled, hwnd, fsize, active

    def _run_loop(self) -> None:
        if sys.platform != "win32" or _user32 is None or _gdi32 is None:
            return
        try:
            self._win32_loop()
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("debug_overlay_loop_error: %s", exc, exc_info=True)

    def _win32_loop(self) -> None:
        WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

        class WNDCLASSEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.UINT),
                ("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
                ("hIconSm", wintypes.HICON),
            ]

        class PAINTSTRUCT(ctypes.Structure):
            _fields_ = [
                ("hdc", wintypes.HDC),
                ("fErase", wintypes.BOOL),
                ("rcPaint", wintypes.RECT),
                ("fRestore", wintypes.BOOL),
                ("fIncUpdate", wintypes.BOOL),
                ("rgbReserved", ctypes.c_byte * 32),
            ]

        current_boxes: list[OverlayBox] = []
        current_fsize = (1920, 1080)
        current_rect = (0, 0, 1920, 1080)
        font = _gdi32.CreateFontW(
            -13, 0, 0, 0, 700, 0, 0, 0, 1, 0, 0, 4, 0, "Microsoft YaHei UI"
        )
        bg_brush = _gdi32.CreateSolidBrush(_COLORKEY_RGB)
        label_brush = _gdi32.CreateSolidBrush(_LABEL_BG_RGB)

        def paint_window(hwnd_val: int) -> None:
            ps = PAINTSTRUCT()
            hdc = _user32.BeginPaint(hwnd_val, ctypes.byref(ps))
            if not hdc:
                return
            try:
                rc = wintypes.RECT(0, 0, current_rect[2], current_rect[3])
                _user32.FillRect(hdc, ctypes.byref(rc), bg_brush)
                if not current_boxes or not self._capture_excluded:
                    return
                sx = current_rect[2] / max(1, current_fsize[0])
                sy = current_rect[3] / max(1, current_fsize[1])
                old_brush = _gdi32.SelectObject(hdc, _gdi32.GetStockObject(_NULL_BRUSH))
                old_font = _gdi32.SelectObject(hdc, font) if font else None
                _gdi32.SetBkMode(hdc, _TRANSPARENT)
                _gdi32.SetTextColor(hdc, _LABEL_FG_RGB)
                for box in current_boxes:
                    x1 = int(round(box.x * sx))
                    y1 = int(round(box.y * sy))
                    x2 = int(round((box.x + box.w) * sx))
                    y2 = int(round((box.y + box.h) * sy))
                    pen = _gdi32.CreatePen(_PS_SOLID, 2, int(box.color_bgr))
                    old_pen = _gdi32.SelectObject(hdc, pen)
                    _gdi32.Rectangle(hdc, x1, y1, x2, y2)
                    _gdi32.SelectObject(hdc, old_pen)
                    _gdi32.DeleteObject(pen)
                    if box.label:
                        text = str(box.label)
                        tw = max(x2 - x1, len(text) * 9 + 10)
                        ty1 = min(max(0, y2 + 1), max(0, current_rect[3] - 18))
                        ty2 = ty1 + 17
                        tx1 = max(0, min(x1, current_rect[2] - tw))
                        tx2 = min(current_rect[2], tx1 + tw)
                        lrc = wintypes.RECT(tx1, ty1, tx2, ty2)
                        _user32.FillRect(hdc, ctypes.byref(lrc), label_brush)
                        trc = wintypes.RECT(tx1 + 4, ty1, tx2 - 2, ty2)
                        _user32.DrawTextW(
                            hdc, text, -1, ctypes.byref(trc),
                            _DT_LEFT | _DT_SINGLELINE | _DT_VCENTER | _DT_NOPREFIX,
                        )
                if old_font:
                    _gdi32.SelectObject(hdc, old_font)
                _gdi32.SelectObject(hdc, old_brush)
            finally:
                _user32.EndPaint(hwnd_val, ctypes.byref(ps))

        def wnd_proc(hwnd_val, msg, wparam, lparam):
            if msg == _WM_PAINT:
                paint_window(hwnd_val)
                return 0
            if msg == _WM_DESTROY:
                _user32.PostQuitMessage(0)
                return 0
            return _user32.DefWindowProcW(hwnd_val, msg, wparam, lparam)

        cb = WNDPROC(wnd_proc)
        hinst = _kernel32.GetModuleHandleW(None)
        cls_name = f"APAPDebugOverlay_{id(self)}"
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = cb
        wc.hInstance = hinst
        wc.hbrBackground = bg_brush
        wc.lpszClassName = cls_name
        _user32.RegisterClassExW(ctypes.byref(wc))

        ex_style = _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_TOPMOST | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE
        hwnd = _user32.CreateWindowExW(
            ex_style, cls_name, "APAP Recognition Overlay", _WS_POPUP,
            0, 0, 1920, 1080, None, None, hinst, None,
        )
        if not hwnd:
            return
        self._overlay_hwnd = hwnd
        _user32.SetLayeredWindowAttributes(hwnd, _COLORKEY_RGB, 255, _LWA_COLORKEY)
        # 强制排除在系统截屏之外，确保不会污染识别帧与训练图
        self._capture_excluded = bool(_user32.SetWindowDisplayAffinity(hwnd, _WDA_EXCLUDEFROMCAPTURE))
        visible = False
        msg = wintypes.MSG()
        _user32.SetTimer(hwnd, 1, 100, None)
        try:
            while True:
                while _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, _PM_REMOVE):
                    if msg.message == 0x0012:  # WM_QUIT
                        return
                    _user32.TranslateMessage(ctypes.byref(msg))
                    _user32.DispatchMessageW(ctypes.byref(msg))
                enabled, target_hwnd, fsize, boxes = self._snapshot()
                if not enabled or not self._capture_excluded or not boxes:
                    if visible:
                        _user32.ShowWindow(hwnd, _SW_HIDE)
                        visible = False
                    current_boxes = []
                    time.sleep(0.08)
                    continue
                rect = _get_client_screen_rect(target_hwnd)
                if rect is None:
                    if visible:
                        _user32.ShowWindow(hwnd, _SW_HIDE)
                        visible = False
                    time.sleep(0.08)
                    continue
                current_boxes = boxes
                current_fsize = fsize
                if rect != current_rect or not visible:
                    current_rect = rect
                    _user32.MoveWindow(hwnd, rect[0], rect[1], rect[2], rect[3], True)
                    _user32.SetWindowPos(
                        hwnd, wintypes.HWND(_HWND_TOPMOST), rect[0], rect[1], rect[2], rect[3],
                        _SWP_NOACTIVATE | _SWP_SHOWWINDOW,
                    )
                    _user32.ShowWindow(hwnd, _SW_SHOWNOACTIVATE)
                    visible = True
                _user32.InvalidateRect(hwnd, None, True)
                _user32.UpdateWindow(hwnd)
                time.sleep(0.08)
        finally:
            _user32.KillTimer(hwnd, 1)
            _user32.DestroyWindow(hwnd)
            if font:
                _gdi32.DeleteObject(font)
            if bg_brush:
                _gdi32.DeleteObject(bg_brush)
            if label_brush:
                _gdi32.DeleteObject(label_brush)
            self._overlay_hwnd = None


_DEFAULT_OVERLAY = DebugOverlayManager()


def get_debug_overlay() -> DebugOverlayManager:
    return _DEFAULT_OVERLAY


def set_debug_overlay_enabled(enabled: bool) -> None:
    _DEFAULT_OVERLAY.set_enabled(enabled)
