"""HUD逐像素透明合成；只操作本进程自有窗口与离屏位图，不发送游戏输入。"""
import ctypes
from ctypes import wintypes


class LayeredSurface:
    def __init__(self):
        self.user = ctypes.WinDLL('user32', use_last_error=True)
        self.gdi = ctypes.WinDLL('gdi32', use_last_error=True)
        self.user.GetDC.argtypes = [wintypes.HWND]
        self.user.GetDC.restype = wintypes.HDC
        self.user.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        self.gdi.CreateCompatibleDC.argtypes = [wintypes.HDC]
        self.gdi.CreateCompatibleDC.restype = wintypes.HDC
        self.gdi.DeleteDC.argtypes = [wintypes.HDC]
        self.gdi.SelectObject.argtypes = [wintypes.HDC, wintypes.HANDLE]
        self.gdi.SelectObject.restype = wintypes.HANDLE
        self.gdi.DeleteObject.argtypes = [wintypes.HANDLE]
        self.gdi.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT,
                                             ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD]
        self.gdi.CreateDIBSection.restype = wintypes.HBITMAP
        self.user.UpdateLayeredWindow.argtypes = [wintypes.HWND, wintypes.HDC, ctypes.c_void_p,
            ctypes.c_void_p, wintypes.HDC, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        self.user.UpdateLayeredWindow.restype = wintypes.BOOL

    def present(self, hwnd, image, position):
        import numpy as np

        class Header(ctypes.Structure):
            _fields_ = [('size', wintypes.DWORD), ('width', wintypes.LONG), ('height', wintypes.LONG),
                ('planes', wintypes.WORD), ('bits', wintypes.WORD), ('compression', wintypes.DWORD),
                ('image_size', wintypes.DWORD), ('xppm', wintypes.LONG), ('yppm', wintypes.LONG),
                ('used', wintypes.DWORD), ('important', wintypes.DWORD)]

        class Blend(ctypes.Structure):
            _fields_ = [('operation', ctypes.c_ubyte), ('flags', ctypes.c_ubyte),
                        ('constant_alpha', ctypes.c_ubyte), ('alpha_format', ctypes.c_ubyte)]

        width, height = image.size
        pixels = np.asarray(image, dtype=np.uint8)
        alpha = pixels[:, :, 3:4].astype(np.uint16)
        colors = ((pixels[:, :, :3].astype(np.uint16) * alpha + 127) // 255).astype(np.uint8)
        bgra = np.empty_like(pixels)
        bgra[:, :, :3] = colors[:, :, ::-1]
        bgra[:, :, 3] = pixels[:, :, 3]
        raw = bgra.tobytes()
        screen = self.user.GetDC(None)
        memory = bitmap = previous = None
        try:
            if not screen:
                raise ctypes.WinError(ctypes.get_last_error())
            memory = self.gdi.CreateCompatibleDC(screen)
            if not memory:
                raise ctypes.WinError(ctypes.get_last_error())
            header = Header(ctypes.sizeof(Header), width, -height, 1, 32, 0, len(raw), 0, 0, 0, 0)
            bits = ctypes.c_void_p()
            bitmap = self.gdi.CreateDIBSection(screen, ctypes.byref(header), 0, ctypes.byref(bits), None, 0)
            if not bitmap or not bits.value:
                raise ctypes.WinError(ctypes.get_last_error())
            previous = self.gdi.SelectObject(memory, bitmap)
            if not previous or previous == ctypes.c_void_p(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
            ctypes.memmove(bits, raw, len(raw))
            destination = wintypes.POINT(*position)
            source = wintypes.POINT(0, 0)
            size = wintypes.SIZE(width, height)
            blend = Blend(0, 0, 255, 1)
            if not self.user.UpdateLayeredWindow(hwnd, screen, ctypes.byref(destination), ctypes.byref(size),
                    memory, ctypes.byref(source), 0, ctypes.byref(blend), 2):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            if memory and previous and previous != ctypes.c_void_p(-1).value:
                self.gdi.SelectObject(memory, previous)
            if bitmap:
                self.gdi.DeleteObject(bitmap)
            if memory:
                self.gdi.DeleteDC(memory)
            if screen:
                self.user.ReleaseDC(None, screen)
