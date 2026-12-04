"""原生 C# WGC 抓帧主机（apap_capture_host.exe）Python 共享内存桥接层。

将高频 60~120Hz WGC 回调、D3D11 客户区裁剪与 BGRA→BGR 转换完全隔离到独立 C# 原生进程，
通过双缓冲命名共享内存 + Win32 事件通知零 GIL 阻塞交付给 Python 飞控主循环。
"""
from __future__ import annotations

import ctypes
import mmap
import os
import struct
import subprocess
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from src.core.wgc_capture import ClientGeometry, GeometryChanged, WgcCapture, WgcUnavailable, WindowUnavailable

_CREATE_NO_WINDOW = 0x08000000
_HEADER_SIZE = 64
_HEADER_FMT = '<Qqiiiqq'  # seq(Q), qpc_ticks(q), active_slot(i), width(i), height(i), status(i), qpc_freq(q) -> wait: 8+8+4+4+4+4+8 = 40
_HEADER_STRUCT = struct.Struct('<Qqiiiiq')  # seq(8), qpc(8), slot(4), w(4), h(4), status(4), freq(8) = 40 bytes

_STATUS_STARTING = 0
_STATUS_RUNNING = 1
_STATUS_GEOMETRY_CHANGED = 2
_STATUS_CLOSED = 3
_STATUS_ERROR = 4

_WAIT_OBJECT_0 = 0x00000000
_EVENT_ALL_ACCESS = 0x1F0003


def find_native_capture_host() -> Path | None:
    """定位同代码树下的 native/apap_capture_host.exe。"""
    if os.environ.get('APAP_NATIVE_CAPTURE', '1').strip() == '0':
        return None
    here = Path(__file__).resolve()
    cand = here.parents[2] / 'native' / 'apap_capture_host.exe'
    return cand if cand.is_file() else None


class NativeWgcCapture:
    """与 WgcCapture 完全同接口的独立 C# 共享内存 WGC 捕获会话。"""

    MAX_AGE = 0.5
    FUTURE_TOLERANCE = 0.05

    def __init__(self, geometry: ClientGeometry, *, exe_path: Path | None = None,
                 clock=time.perf_counter):
        if not geometry.valid():
            raise GeometryChanged("无效客户区")
        exe = exe_path or find_native_capture_host()
        if exe is None:
            raise WgcUnavailable("未找到原生 C# WGC 抓帧主机")
        self.geometry = geometry
        self._clock = clock
        self._closed = False
        self._lock = threading.Lock()
        self._last_seq = 0
        self._ts_offset: float | None = None
        self._frame_bytes = geometry.width * geometry.height * 3
        self._total_bytes = _HEADER_SIZE + self._frame_bytes * 2

        token = uuid.uuid4().hex[:16]
        self._shm_name = f"Local\\APAP_WGC_SHM_{token}"
        self._evt_name = f"Local\\APAP_WGC_EVT_{token}"
        self._shm: mmap.mmap | None = None
        self._evt_handle = None
        self._proc: subprocess.Popen | None = None

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool, ctypes.c_wchar_p]
        kernel32.CreateEventW.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.WaitForSingleObject.restype = ctypes.c_uint32
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_bool
        self._kernel32 = kernel32

        try:
            evt = kernel32.CreateEventW(None, False, False, self._evt_name)
            if not evt:
                raise WgcUnavailable("无法创建共享内存通知事件")
            self._evt_handle = evt

            cmd = [
                str(exe),
                str(geometry.hwnd),
                self._shm_name,
                self._evt_name,
                str(geometry.width),
                str(geometry.height),
                str(geometry.left),
                str(geometry.top),
                str(geometry.surface_width),
                str(geometry.surface_height),
                str(geometry.screen_left),
                str(geometry.screen_top),
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding='utf-8',
                errors='replace',
                bufsize=1,
                creationflags=_CREATE_NO_WINDOW,
            )
            ready = self._proc.stdout.readline().strip() if self._proc.stdout else ''
            if ready != 'READY':
                err = ''
                try:
                    if self._proc.stderr:
                        err = self._proc.stderr.read(512).strip()
                except Exception:
                    pass
                raise WgcUnavailable(f"原生 WGC 宿主启动失败: {err or ready or 'no READY'}")
            self._shm = mmap.mmap(-1, self._total_bytes, tagname=self._shm_name, access=mmap.ACCESS_READ)
        except Exception:
            self.close(timeout=0.2)
            raise

    def _read_header(self):
        assert self._shm is not None
        return _HEADER_STRUCT.unpack_from(self._shm, 0)

    def read(self, timeout: float = 0.25):
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            with self._lock:
                if self._closed or self._shm is None:
                    raise WgcUnavailable("原生 WGC 会话已关闭")
                seq, qpc_ticks, slot, w, h, status, qpc_freq = self._read_header()
                if status == _STATUS_GEOMETRY_CHANGED:
                    raise GeometryChanged("原生 WGC 检测到窗口几何变化")
                if status == _STATUS_CLOSED:
                    raise WindowUnavailable("原生 WGC 会话已结束（窗口关闭或最小化）")
                if status == _STATUS_ERROR:
                    raise WgcUnavailable("原生 WGC 捕获发生内部错误")
                if self._proc is not None and self._proc.poll() is not None:
                    raise WgcUnavailable(f"原生 WGC 宿主已退出 (rc={self._proc.returncode})")

                if seq > self._last_seq and w == self.geometry.width and h == self.geometry.height and slot in (0, 1):
                    offset = _HEADER_SIZE + slot * self._frame_bytes
                    # 单次从非活跃写槽拷贝独立 BGR 数组，彻底无 GIL 回调争抢
                    buf = np.frombuffer(self._shm, dtype=np.uint8, count=self._frame_bytes, offset=offset)
                    image = buf.reshape((h, w, 3)).copy(order='C')
                    # 校验读取期间该槽未被覆盖（seq 差 <= 1）
                    seq_after, _, _, _, _, _, _ = self._read_header()
                    if seq_after - seq <= 1:
                        self._last_seq = seq
                        now = self._clock()
                        raw_ts = (qpc_ticks / float(qpc_freq)) if qpc_freq > 0 else now
                        if self._ts_offset is None:
                            self._ts_offset = (now - raw_ts) if abs(now - raw_ts) > 0.05 else 0.0
                        ts = raw_ts + self._ts_offset
                        age = now - ts
                        if -self.FUTURE_TOLERANCE <= age <= self.MAX_AGE:
                            return image, ts

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, self._clock()
            wait_ms = max(1, min(50, int(remaining * 1000)))
            if self._evt_handle:
                self._kernel32.WaitForSingleObject(self._evt_handle, wait_ms)
            else:
                time.sleep(min(0.005, remaining))

    @property
    def closing(self) -> bool:
        return self._closed

    @property
    def closed_cleanly(self) -> bool:
        return self._closed and (self._proc is None or self._proc.poll() is not None)

    def close(self, timeout: float = 0.25) -> bool:
        with self._lock:
            self._closed = True
            proc = self._proc
            self._proc = None
            shm = self._shm
            self._shm = None
            evt = self._evt_handle
            self._evt_handle = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.write("STOP\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=max(0.05, timeout))
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.15)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        if evt:
            try:
                self._kernel32.CloseHandle(evt)
            except Exception:
                pass
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
        return True


def create_best_wgc_capture(geometry: ClientGeometry, **kwargs):
    """优先使用独立 C# 原生 WGC 宿主；不可用时无缝回退至 Python WgcCapture。"""
    exe = find_native_capture_host()
    if exe is not None:
        try:
            return NativeWgcCapture(geometry, exe_path=exe)
        except (WindowUnavailable, GeometryChanged):
            raise
        except Exception:
            pass
    return WgcCapture(geometry, **kwargs)
