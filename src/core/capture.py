"""Windows截图与源帧身份管理。"""
from __future__ import annotations

import ctypes
import math
import os
import threading
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
import win32con
import win32gui
import win32ui

from src.core.game_window import find_game_hwnd
from src.core.logger import Logger
from src.core.native_capture import create_best_wgc_capture
from src.core.wgc_capture import WgcCapture, WindowUnavailable, GeometryChanged, client_geometry

logger = Logger.get_logger(__name__)


@dataclass(frozen=True)
class FrameMetadata:
    """Exact ndarray identity, QPC/perf_counter seconds and increasing sequence."""
    timestamp: float
    sequence: int


class FrameRegistry:
    """Bounded, weak identity registry. Copies/views/unknown images have no stamp.

    A backend must return a new image object per successful capture. Rebinding
    one mutable image to another timestamp is ambiguous and is rejected.
    """

    def __init__(self, capacity: int = 64):
        self._entries = OrderedDict()
        self._lock = threading.RLock()
        self._capacity = capacity
        self._sequence = 0
        self._last_timestamp = 0.0

    def record(self, frame, timestamp) -> FrameMetadata | None:
        with self._lock:
            old = self._entries.get(id(frame))
            if old is not None and old[0]() is frame:
                # Once rebound, neither old nor new acquisition can be identified.
                self._entries[id(frame)] = (weakref.ref(frame), None)
                return None
            if (not isinstance(frame, np.ndarray) or frame.ndim < 2 or not frame.size
                    or isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                    or not math.isfinite(timestamp) or timestamp <= self._last_timestamp):
                return None
            self._sequence += 1
            self._last_timestamp = float(timestamp)
            metadata = FrameMetadata(float(timestamp), self._sequence)
            self._entries[id(frame)] = (weakref.ref(frame), metadata)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)
            return metadata

    def metadata_for_frame(self, frame) -> FrameMetadata | None:
        with self._lock:
            entry = self._entries.get(id(frame))
            return entry[1] if entry is not None and entry[0]() is frame else None

    def timestamp_for_frame(self, frame) -> float | None:
        metadata = self.metadata_for_frame(frame)
        return metadata.timestamp if metadata is not None else None


def normalize_capture_backend(value: str) -> str:
    """显式调用和环境变量保留旧后端标识；设置枚举由配置入口严格校验。"""
    if not isinstance(value, str) or value.lower() not in {"auto", "wgc", "gdi", "bitblt"}:
        raise ValueError("截图后端须为auto、wgc、gdi或bitblt")
    return value.lower()


class ScreenCapture:
    """默认直读客户区BitBlt；显式auto保留WGC及GDI回退策略。"""

    def __init__(self, hwnd: int | None = None, *, backend: str | None = None,
                 wgc_factory=None, geometry_reader=None, target_guard=None):
        requested = normalize_capture_backend(
            backend if backend is not None else os.environ.get("SKIBO_CAPTURE_BACKEND", "bitblt"))
        self.requested_backend = requested
        self.backend_name = "未启动"
        self._last_error = ""
        self._last_latency_ms = 0.0
        self._wgc_factory = wgc_factory or create_best_wgc_capture
        self._geometry_reader = geometry_reader or client_geometry
        self._wgc = None
        self._geometry = None
        self._last_hwnd = 0
        self._wgc_disabled_hwnd = 0
        self._desktop_bitblt_hwnd = 0
        self.hwnd = hwnd or 0
        self._target_guard = target_guard
        self._last_frame: np.ndarray | None = None
        self._last_timestamp: float = 0.0
        self._frames = FrameRegistry()
        self._capture_lock = threading.Lock()

    def metadata_for_frame(self, frame) -> FrameMetadata | None:
        return self._frames.metadata_for_frame(frame)

    def timestamp_for_frame(self, frame) -> float | None:
        return self._frames.timestamp_for_frame(frame)

    def ensure_hwnd(self) -> int:
        if self._target_guard is not None:
            return self.hwnd if self._target_guard(self.hwnd) else 0
        if self.hwnd and win32gui.IsWindow(self.hwnd):
            return self.hwnd
        self.hwnd = find_game_hwnd() or 0
        return self.hwnd

    def status(self) -> dict:
        return {"requested": self.requested_backend, "active": self.backend_name,
                "last_error": self._last_error, "read_ms": round(self._last_latency_ms, 3),
                "frame_age_ms": round(max(0.0, time.perf_counter() - self._last_timestamp) * 1000, 3)
                    if self._last_timestamp else None}

    def _release_wgc(self) -> bool:
        if self._wgc is not None:
            if not self._wgc.close():
                self._last_error = "WGC关闭尚未确认，禁止重建捕获会话"
                return False
            self._wgc = None
        self._geometry = None
        return True

    def close(self) -> bool:
        """只清理已存在通道，任务停止/退出不应触发懒初始化。"""
        with self._capture_lock:
            closed = self._release_wgc()
            self._last_frame = None
            self._last_timestamp = 0.0
            if closed:
                self._wgc_disabled_hwnd = 0
                self._last_hwnd = 0
                self.backend_name = "未启动"
            return closed

    def capture_frame(self) -> Tuple[np.ndarray | None, float]:
        """读取新客户区图像；WGC保留源QPC时刻，GDI保留采集开始时刻。"""
        with self._capture_lock:
            started = time.perf_counter()
            try:
                return self._capture_frame()
            finally:
                self._last_latency_ms = (time.perf_counter() - started) * 1000

    def _capture_frame(self) -> Tuple[np.ndarray | None, float]:
        hwnd = self.ensure_hwnd()
        now = time.perf_counter()
        if not hwnd or win32gui.IsIconic(hwnd):
            self._release_wgc()
            self._last_frame = None
            self._last_timestamp = 0.0
            self.backend_name = "窗口不可用"
            return None, now
        if self._wgc is not None and self._wgc.closing and not self._release_wgc():
            return None, now
        if hwnd != self._last_hwnd:
            if not self._release_wgc():
                return None, now
            self._last_hwnd = hwnd
            self._wgc_disabled_hwnd = 0
        if self.requested_backend not in {"gdi", "bitblt"} and self._wgc_disabled_hwnd != hwnd:
            try:
                geometry = self._geometry_reader(hwnd)
                if self._geometry is not None and geometry.process_id != self._geometry.process_id:
                    self.hwnd = 0
                    raise WindowUnavailable("目标窗口句柄已被其它进程复用")
                if geometry != self._geometry:
                    if not self._release_wgc():
                        return None, now
                    self._wgc = self._wgc_factory(geometry)
                    self._geometry = geometry
                frame, timestamp = self._wgc.read()
                self.backend_name = "WGC"
                if frame is None:
                    return None, timestamp
                if self._geometry_reader(hwnd) != geometry:
                    raise GeometryChanged("读取期间客户区已变化，丢弃旧视口帧")
                if self._frames.record(frame, timestamp) is None:
                    self._last_error = "WGC返回了重复或无效的帧身份/时间戳"
                    return None, timestamp
                self._last_frame, self._last_timestamp = frame, timestamp
                self._last_error = ""
                return frame, timestamp
            except (WindowUnavailable, GeometryChanged) as exc:
                self.backend_name = "窗口不可用" if isinstance(exc, WindowUnavailable) else "WGC/等待几何稳定"
                self._last_error = str(exc)
                self._release_wgc()
                return None, now
            except Exception as exc:
                self._last_error = "WGC不可用：" + str(exc)
                if not self._release_wgc():
                    return None, now
                self._wgc_disabled_hwnd = hwnd
                logger.warning("%s；请求策略=%s", self._last_error, self.requested_backend)
        if self.requested_backend == "wgc":
            self.backend_name = "WGC不可用"
            return None, now
        return self._capture_gdi_frame()

    def _capture_gdi_frame(self) -> Tuple[np.ndarray | None, float]:
        hwnd = self.ensure_hwnd()
        ts = time.perf_counter()
        if not hwnd:
            return None, ts

        hwnd_dc = None
        dc_target = hwnd
        mfc_dc = None
        save_dc = None
        save_bitmap = None
        try:
            # 获取客户区坐标
            left, top, right, bottom = win32gui.GetClientRect(hwnd)
            width = right - left
            height = bottom - top
            if width <= 0 or height <= 0:
                return None, ts

            def _grab_from_desktop() -> np.ndarray | None:
                sx, sy = win32gui.ClientToScreen(hwnd, (0, 0))
                d0 = win32gui.GetDC(0)
                if not d0:
                    return None
                dmfc = dsave = dbmp = None
                try:
                    dmfc = win32ui.CreateDCFromHandle(d0)
                    dsave = dmfc.CreateCompatibleDC()
                    dbmp = win32ui.CreateBitmap()
                    dbmp.CreateCompatibleBitmap(dmfc, width, height)
                    dsave.SelectObject(dbmp)
                    dsave.BitBlt((0, 0), (width, height), dmfc, (sx, sy), win32con.SRCCOPY)
                    bits = dbmp.GetBitmapBits(True)
                    arr = np.frombuffer(bits, dtype=np.uint8).reshape((height, width, 4))
                    return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
                finally:
                    if dsave is not None:
                        try:
                            dsave.DeleteDC()
                        except Exception:
                            pass
                    if dbmp is not None:
                        try:
                            win32gui.DeleteObject(dbmp.GetHandle())
                        except Exception:
                            pass
                    if dmfc is not None:
                        try:
                            dmfc.DeleteDC()
                        except Exception:
                            pass
                    try:
                        win32gui.ReleaseDC(0, d0)
                    except Exception:
                        pass

            # DX12 / Flip-Model 窗口上 GetDC(hwnd) 会截出全黑；一旦确认全黑则直接走桌面 DC BitBlt。
            if self._desktop_bitblt_hwnd == hwnd:
                bgr = _grab_from_desktop()
                if bgr is None:
                    return None, ts
                self.backend_name = "GDI/DesktopBitBlt"
                if self._frames.record(bgr, ts) is None:
                    return None, ts
                self._last_frame = bgr
                self._last_timestamp = ts
                return bgr, ts

            # GDI BitBlt 抓取客户区
            hwnd_dc = win32gui.GetDC(hwnd)
            if not hwnd_dc:
                return None, ts
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()

            save_bitmap = win32ui.CreateBitmap()
            save_bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
            save_dc.SelectObject(save_bitmap)

            # DX12 / Flip-Model 客户端上直接 BitBlt 窗口 DC 会截出纯黑或冻结旧帧，
            # 因此所有非 WGC 路径（含 bitblt / gdi / auto 回退）一律优先走 PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)。
            result = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 3)
            if result:
                self.backend_name = "GDI/PrintWindow"
            else:
                desktop_bgr = _grab_from_desktop()
                if desktop_bgr is not None and desktop_bgr.any():
                    self._desktop_bitblt_hwnd = hwnd
                    self.backend_name = "GDI/DesktopBitBlt"
                    if self._frames.record(desktop_bgr, ts) is None:
                        return None, ts
                    self._last_frame = desktop_bgr
                    self._last_timestamp = ts
                    return desktop_bgr, ts
                self.backend_name = "GDI/BitBlt"
                save_dc.BitBlt((0, 0), (width, height), mfc_dc, (0, 0), win32con.SRCCOPY)

            bmp_bits = save_bitmap.GetBitmapBits(True)
            img = np.frombuffer(bmp_bits, dtype=np.uint8)
            img.shape = (height, width, 4)

            # BGRA -> BGR
            bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            if not bgr.any():
                # PrintWindow/窗口 DC 返回纯黑时，回退到 DWM 合成后的桌面 DC 客户区抓取。
                desktop_bgr = _grab_from_desktop()
                if desktop_bgr is not None and desktop_bgr.any():
                    bgr = desktop_bgr
                    self._desktop_bitblt_hwnd = hwnd
                    self.backend_name = "GDI/DesktopBitBlt"
                    logger.info("PrintWindow 返回纯黑，已自动切换为桌面合成区 BitBlt")
            if self._frames.record(bgr, ts) is None:
                return None, ts
            self._last_frame = bgr
            self._last_timestamp = ts
            return bgr, ts
        except Exception as e:
            logger.debug("截屏异常: %s", e)
            return None, ts
        finally:
            # 严格在 finally 块中逆序安全释放所有 GDI 资源，彻底杜绝句柄泄漏
            if save_dc is not None:
                try:
                    save_dc.DeleteDC()
                except Exception:
                    pass
            if save_bitmap is not None:
                try:
                    win32gui.DeleteObject(save_bitmap.GetHandle())
                except Exception:
                    pass
            if mfc_dc is not None:
                try:
                    mfc_dc.DeleteDC()
                except Exception:
                    pass
            if hwnd_dc is not None and hwnd:
                try:
                    win32gui.ReleaseDC(hwnd, hwnd_dc)
                except Exception:
                    pass

    def get_last_frame(self) -> Tuple[np.ndarray | None, float]:
        return self._last_frame, self._last_timestamp


_CAPTURE: ScreenCapture | None = None


def get_screen_capture() -> ScreenCapture:
    global _CAPTURE
    if _CAPTURE is None:
        _CAPTURE = ScreenCapture()
    return _CAPTURE
