"""WGC适配：精确窗口、客户区裁剪、最新帧邮箱；不导入输入通道。"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import threading
import time

import numpy as np


class WgcUnavailable(RuntimeError):
    """后端不可用，调用方可按显式策略回退。"""


class WindowUnavailable(WgcUnavailable):
    """窗口关闭/最小化，不允许以桌面截图替代。"""


class GeometryChanged(WgcUnavailable):
    """捕获表面和客户区尚未收敛，需要重建会话。"""


@dataclass(frozen=True)
class ClientGeometry:
    hwnd: int
    process_id: int
    surface_width: int
    surface_height: int
    left: int
    top: int
    width: int
    height: int
    screen_left: int = 0
    screen_top: int = 0

    def valid(self) -> bool:
        return (self.hwnd > 0 and self.process_id > 0 and self.width > 0 and self.height > 0
                and self.left >= 0 and self.top >= 0
                and self.left + self.width <= self.surface_width
                and self.top + self.height <= self.surface_height
                and self.surface_width * self.surface_height <= 32_000_000)


def client_geometry(hwnd: int) -> ClientGeometry:
    """在当前线程临时使用物理像素坐标，不修改应用的全局DPI策略。"""
    import win32gui
    import win32process

    if not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
        raise WindowUnavailable("目标窗口已关闭或最小化")
    user32 = ctypes.windll.user32
    awareness = user32.SetThreadDpiAwarenessContext
    awareness.argtypes = [ctypes.c_void_p]
    awareness.restype = ctypes.c_void_p
    previous = awareness(ctypes.c_void_p(-4))
    if not previous:
        raise WgcUnavailable("无法建立物理像素坐标上下文")
    try:
        bounds = wintypes.RECT()
        attribute = ctypes.windll.dwmapi.DwmGetWindowAttribute
        attribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        attribute.restype = ctypes.c_long
        if attribute(hwnd, 9, ctypes.byref(bounds), ctypes.sizeof(bounds)) != 0:
            raise WgcUnavailable("无法读取窗口的DWM物理边界")
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        x, y = win32gui.ClientToScreen(hwnd, (left, top))
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        result = ClientGeometry(hwnd, pid, bounds.right - bounds.left, bounds.bottom - bounds.top,
                                x - bounds.left, y - bounds.top, right - left, bottom - top, x, y)
        if not result.valid():
            raise GeometryChanged("客户区超出捕获窗口边界")
        return result
    finally:
        awareness(previous)


def _native_capture(**options):
    # 构造元数据/MockRuntime不导入原生扩展；只有真正读取截图才进入此处。
    from windows_capture import WindowsCapture
    return WindowsCapture(**options)


class WgcCapture:
    """至多保存一帧；源QPC时间戳不因消费者轮询而更新。"""

    MAX_AGE = 0.5
    FUTURE_TOLERANCE = 0.05

    def __init__(self, geometry: ClientGeometry, *, factory=None, geometry_reader=None,
                 clock=time.perf_counter):
        if not geometry.valid():
            raise GeometryChanged("无效客户区")
        self.geometry = geometry
        self._geometry_reader = geometry_reader or client_geometry
        self._clock = clock
        self._condition = threading.Condition()
        self._latest = None
        self._last_source_timestamp = 0.0
        self._last_source_ticks = 0
        self._ts_offset = None
        self._closed = False
        self._error = None
        self._stop_error = None
        self._stop_thread = None
        self._stop_finished = threading.Event()
        self._control = None
        self._capture = (factory or _native_capture)(window_hwnd=geometry.hwnd, window_name=None,
                                                    monitor_index=None, cursor_capture=False, draw_border=None)
        self._capture.frame_handler = self._on_frame
        self._capture.closed_handler = self._on_closed
        self._control = self._capture.start_free_threaded()

    def _fail(self, error):
        with self._condition:
            if not self._closed:
                self._error = error
                self._latest = None
                self._condition.notify_all()

    def _on_frame(self, frame, control):
        with self._condition:
            if self._closed:
                control.stop()
                return
        try:
            # WGC timespan是100ns单位的系统相对时间；休眠/唤醒后可能与perf_counter存在固定偏置。
            ticks = frame.timespan
            if type(ticks) is not int or ticks <= 0:
                return
            with self._condition:
                if ticks <= self._last_source_ticks:
                    return
            raw_ts = ticks / 10_000_000
            now = self._clock()
            if self._ts_offset is None:
                # 任何超过 50ms 的时钟偏置都自动对齐到 perf_counter，避免 0.5~10s 偏置导致帧被静默全丢。
                self._ts_offset = (now - raw_ts) if abs(now - raw_ts) > 0.05 else 0.0
            timestamp = raw_ts + self._ts_offset
            age = now - timestamp
            if not math.isfinite(timestamp) or age > self.MAX_AGE or age < -self.FUTURE_TOLERANCE:
                return
            with self._condition:
                if timestamp <= self._last_source_timestamp:
                    return
            before = self._geometry_reader(self.geometry.hwnd)
            if before != self.geometry:
                raise GeometryChanged("窗口尺寸/客户区已变化，等待重新捕获")
            image = frame.frame_buffer
            if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                    or image.shape != (frame.height, frame.width, 4)):
                raise WgcUnavailable("WGC返回的BGRA缓冲形状无效")
            # 兼容 WGC 返回 DWM 边界、GetWindowRect 含边框边界或纯客户区三种常见表面尺寸。
            if frame.width == before.surface_width and frame.height == before.surface_height:
                crop_x, crop_y = before.left, before.top
            elif frame.width == before.width and frame.height == before.height:
                crop_x, crop_y = 0, 0
            elif frame.width >= before.width and frame.height >= before.height:
                import win32gui
                wl, wt, wr, wb = win32gui.GetWindowRect(self.geometry.hwnd)
                if (wr - wl) == frame.width and (wb - wt) == frame.height:
                    crop_x = before.screen_left - wl
                    crop_y = before.screen_top - wt
                else:
                    # 水平居中、底部贴齐客户区偏移兜底
                    crop_x = max(0, (frame.width - before.width) // 2)
                    crop_y = max(0, min(frame.height - before.height, before.top))
                if not (0 <= crop_x and crop_x + before.width <= frame.width
                        and 0 <= crop_y and crop_y + before.height <= frame.height):
                    raise GeometryChanged("WGC表面尺寸与客户区不匹配，等待重新捕获")
            else:
                raise GeometryChanged("WGC表面尺寸小于客户区，等待重新捕获")
            # 原生表面只在回调期间有效；独立复制客户区并移除alpha，不保留借用视图。
            bgr = image[crop_y:crop_y + before.height,
                        crop_x:crop_x + before.width, :3].copy(order="C")
            if self._geometry_reader(self.geometry.hwnd) != before:
                raise GeometryChanged("复制期间窗口几何已变化")
            if self._clock() - timestamp > self.MAX_AGE:
                return
            with self._condition:
                if not self._closed and timestamp > self._last_source_timestamp:
                    self._last_source_ticks = ticks
                    self._last_source_timestamp = timestamp
                    self._latest = (bgr, timestamp)
                    self._condition.notify_all()
        except Exception as exc:
            self._fail(exc if isinstance(exc, WgcUnavailable) else WgcUnavailable(str(exc)))
            control.stop()

    def _on_closed(self):
        self._fail(WgcUnavailable("WGC窗口捕获会话已结束"))

    def read(self, timeout: float = 0.25):
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            while True:
                if self._closed:
                    raise WgcUnavailable("WGC会话已关闭")
                if self._error:
                    raise self._error
                if self._latest is not None:
                    image, timestamp = self._latest
                    self._latest = None
                    age = self._clock() - timestamp
                    if -self.FUTURE_TOLERANCE <= age <= self.MAX_AGE:
                        return image, timestamp
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None, self._clock()
                self._condition.wait(remaining)

    @property
    def closing(self):
        return self._closed

    @property
    def closed_cleanly(self):
        return self._stop_finished.is_set() and self._stop_error is None

    def close(self, timeout: float = 0.25) -> bool:
        with self._condition:
            self._closed = True
            self._latest = None
            self._condition.notify_all()
            if self._stop_thread is None:
                def stop():
                    try:
                        if self._control is not None:
                            self._control.stop()
                    except Exception as exc:
                        self._stop_error = str(exc)
                    finally:
                        self._stop_finished.set()
                self._stop_thread = threading.Thread(target=stop, name="wgc-close", daemon=True)
                self._stop_thread.start()
        self._stop_finished.wait(max(0.0, timeout))
        return self.closed_cleanly
