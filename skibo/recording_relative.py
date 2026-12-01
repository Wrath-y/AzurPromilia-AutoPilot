"""录制工作线程专用的鼠标相对计数。只注册鼠标，不读按钮、绝对坐标或键盘包。"""
from __future__ import annotations

import ctypes as C
import time
from ctypes import wintypes as W


class RelativeUnavailable(ValueError):
    pass


class _Device(C.Structure):
    _fields_ = [('page', W.USHORT), ('usage', W.USHORT), ('flags', W.DWORD), ('hwnd', W.HWND)]


class _Header(C.Structure):
    _fields_ = [('kind', W.DWORD), ('size', W.DWORD), ('device', W.HANDLE), ('param', C.c_size_t)]


class _Mouse(C.Structure):
    _fields_ = [('flags', W.USHORT), ('_unused', C.c_byte * 10), ('dx', W.LONG), ('dy', W.LONG), ('_extra', W.ULONG)]


class _Packet(C.Structure):
    _fields_ = [('header', _Header), ('mouse', _Mouse)]


class _Message(C.Structure):
    _fields_ = [('hwnd', W.HWND), ('message', W.UINT), ('wp', C.c_size_t), ('lp', C.c_ssize_t),
                ('time', W.DWORD), ('pt', W.POINT), ('private', W.DWORD)]


class RelativeMouse:
    """绑定期间独占一扇消息窗口；先筛事件时前台身份，再解码相对位移。"""
    def __init__(self):
        self.hwnd = None
        user = C.WinDLL('user32', use_last_error=True)
        self.kernel = C.WinDLL('kernel32', use_last_error=True)
        def api(name, result, *args):
            fn = getattr(user, name)
            fn.restype, fn.argtypes = result, args
            return fn
        self.create = api('CreateWindowExW', W.HWND, W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD, C.c_int, C.c_int,
                          C.c_int, C.c_int, W.HWND, W.HMENU, W.HINSTANCE, W.LPVOID)
        self.destroy = api('DestroyWindow', W.BOOL, W.HWND)
        self.register = api('RegisterRawInputDevices', W.BOOL, C.POINTER(_Device), W.UINT, W.UINT)
        self.registered = api('GetRegisteredRawInputDevices', W.UINT, C.POINTER(_Device), C.POINTER(W.UINT), W.UINT)
        self.peek = api('PeekMessageW', W.BOOL, C.POINTER(_Message), W.HWND, W.UINT, W.UINT, W.UINT)
        self.default = api('DefWindowProcW', C.c_ssize_t, W.HWND, W.UINT, C.c_size_t, C.c_ssize_t)
        self.data = api('GetRawInputData', W.UINT, W.HANDLE, W.UINT, W.LPVOID, C.POINTER(W.UINT), W.UINT)
        self.hook = api('SetWinEventHook', W.HANDLE, W.DWORD, W.DWORD, W.HMODULE, W.LPVOID, W.DWORD, W.DWORD, W.DWORD)
        self.unhook = api('UnhookWinEvent', W.BOOL, W.HANDLE)
        # 仅订阅前台切换通知；不监听键盘。即便在两次轮询间切走又切回也必须断段。
        self.focus_generation = 0
        self.epoch_tick = self.epoch_clock = None
        self.last_delta = None
        callback = C.WINFUNCTYPE(None, W.HANDLE, W.DWORD, W.HWND, W.LONG, W.LONG, W.DWORD, W.DWORD)
        @callback
        def focus_changed(*_):
            self.focus_generation += 1
        self.callback = focus_changed
        self.event = None
        self.owns = False
        try:
            count = W.UINT()
            if self.registered(None, C.byref(count), C.sizeof(_Device)) != 0 or count.value > 256:
                raise RelativeUnavailable()
            if count.value:
                devices = (_Device * count.value)()
                if self.registered(devices, C.byref(count), C.sizeof(_Device)) != count.value or any(
                        d.page == 1 and d.usage in (0, 2) for d in devices):
                    raise RelativeUnavailable()
            self.hwnd = self.create(0, 'STATIC', None, 0, 0, 0, 0, 0, -3, None, None, None)
            self.event = self.hook(3, 3, None, self.callback, 0, 0, 0) if self.hwnd else None
            if not self.event or not self.register(C.byref(_Device(1, 2, 0x100, self.hwnd)), 1, C.sizeof(_Device)):
                raise RelativeUnavailable()
            self.owns = True
        except BaseException:
            self.close()
            raise

    def poll(self, after, now, allowed):
        """after 为本次连续注册的固定段首；轮询不会重新锚定毫秒消息时钟。"""
        msg = _Message()
        if self.epoch_tick is None:
            self.epoch_tick = self.kernel.GetTickCount() & 0xffffffff
            self.epoch_clock = time.perf_counter()
        generation = self.focus_generation
        if not allowed() or generation:
            return None
        out = []
        for _ in range(4096):
            # 此线程不处理界面；PeekMessage 同时让 WinEvent 投递焦点变更通知。
            if not self.peek(C.byref(msg), self.hwnd, 0x00ff, 0x00ff, 1):
                if generation != self.focus_generation:
                    return None
                return out
            try:
                delta = C.c_int32(msg.time-self.epoch_tick).value
                stamp = self.epoch_clock + delta/1000.
                if (generation != self.focus_generation or stamp < after or stamp > now+.02
                        or (self.last_delta is not None and delta < self.last_delta)
                        or now-stamp > .2 or not allowed()):
                    return None
                self.last_delta = delta
                packet, size = _Packet(), W.UINT(C.sizeof(_Packet))
                n = self.data(msg.lp, 0x10000003, C.byref(packet), C.byref(size), C.sizeof(_Header))
                if n != C.sizeof(_Packet) or packet.header.kind != 0 or packet.mouse.flags & 1:
                    raise RelativeUnavailable()
                dx, dy = packet.mouse.dx, packet.mouse.dy
                if dx or dy:
                    out.append((stamp, dx, dy))
            finally:
                self.default(self.hwnd, msg.message, msg.wp, msg.lp)
        raise RelativeUnavailable()

    def close(self):
        if self.owns:
            self.register(C.byref(_Device(1, 2, 1, None)), 1, C.sizeof(_Device))
            self.owns = False
        if self.event:
            self.unhook(self.event)
            self.event = None
        if self.hwnd:
            self.destroy(self.hwnd)
            self.hwnd = None
