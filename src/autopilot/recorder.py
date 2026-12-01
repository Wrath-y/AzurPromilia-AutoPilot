"""实飞记录（方案 B）：逐 tick 状态/事件写 JSONL，小地图 ROI 定期存 JPEG，供离线回放与调参。

主线程只做 ``put_nowait``（队列满就丢弃并计数），磁盘 IO 全在后台线程；
写盘出错只计数，绝不把异常抛回控制环。文件：

* ``trace.jsonl``：``meta`` / ``tick`` / ``event`` / ``img`` 四类行，时间为 perf_counter 秒；
* ``roi_000123.jpg``：以小地图圆心为中心的 1080p 尺度 ROI（``img`` 行给出帧时间戳）。
"""

from __future__ import annotations

import json
import math
import queue
import threading
from pathlib import Path

import cv2
import numpy as np

ROI_HALF = 96
IMAGE_INTERVAL = 0.4
IMAGE_CAP = 600
QUEUE_SIZE = 512
JPEG_QUALITY = 90


def jsonable(value, depth=0):
    """转成可 ``json.dumps(allow_nan=False)`` 的纯数据：非有限浮点 → None，numpy → Python。"""
    if depth > 12:
        return str(value)
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist(), depth + 1)
    if isinstance(value, dict):
        return {str(k): jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v, depth + 1) for v in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return jsonable(to_dict(), depth + 1)
    return str(value)


class Recorder:
    def __init__(self, directory, *, image_interval=IMAGE_INTERVAL, image_cap=IMAGE_CAP,
                 queue_size=QUEUE_SIZE):
        self.directory = Path(directory)
        self.image_interval = float(image_interval)
        self.image_cap = int(image_cap)
        self.stats = dict(lines=0, images=0, dropped=0, errors=0, last_error="", closed=False)
        self._queue: queue.Queue = queue.Queue(maxsize=int(queue_size))
        self._next_image_at = -math.inf
        self._image_seq = 0
        self._file = None
        self._thread = threading.Thread(target=self._run, name="autopilot-recorder", daemon=True)
        self._thread.start()

    # ── 主线程接口（不阻塞） ──

    def _put(self, item):
        if self.stats["closed"]:
            return False
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            self.stats["dropped"] += 1
            return False

    def meta(self, **fields):
        return self._put(("line", dict(type="meta", **fields)))

    def tick(self, row: dict):
        return self._put(("line", dict(type="tick", **row)))

    def event(self, row: dict):
        return self._put(("line", dict(type="event", **row)))

    def image(self, frame, stamp: float) -> bool:
        """按间隔存小地图 ROI；裁剪在主线程（复制一份，避免帧缓冲被复用），编码在后台。"""
        if stamp < self._next_image_at or self._image_seq >= self.image_cap:
            return False
        from .geometry import crop_minimap
        roi = crop_minimap(frame, ROI_HALF)
        if roi is None:
            return False
        self._next_image_at = stamp + self.image_interval
        self._image_seq += 1
        name = f"roi_{self._image_seq:06d}.jpg"
        return self._put(("image", name, np.ascontiguousarray(roi.image).copy(),
                          dict(type="img", file=name, captured_at=stamp, scale=roi.scale)))

    def close(self, timeout=3.0):
        if self.stats["closed"]:
            return
        try:
            self._queue.put(None, timeout=timeout)
        except queue.Full:
            self.stats["dropped"] += 1
        self._thread.join(timeout)
        if self._thread.is_alive():
            self.stats["last_error"] = "close_timeout"
        self.stats["closed"] = True

    def summary(self) -> dict:
        return dict(directory=str(self.directory), **self.stats)

    # ── 后台 ──

    def _fail(self, exc):
        self.stats["errors"] += 1
        self.stats["last_error"] = f"{type(exc).__name__}: {exc}"

    def _write_line(self, row):
        if self._file is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._file = open(self.directory / "trace.jsonl", "a", encoding="utf-8")
        self._file.write(json.dumps(jsonable(row), ensure_ascii=False, allow_nan=False) + "\n")
        self.stats["lines"] += 1

    def _write_image(self, name, image):
        self.directory.mkdir(parents=True, exist_ok=True)
        ok, data = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            raise OSError("JPEG 编码失败")
        (self.directory / name).write_bytes(data.tobytes())
        self.stats["images"] += 1

    def _run(self):
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    return
                try:
                    if item[0] == "line":
                        self._write_line(item[1])
                    else:
                        _, name, image, row = item
                        self._write_image(name, image)
                        self._write_line(row)
                except Exception as exc:  # noqa: BLE001 - 记录失败不影响飞行
                    self._fail(exc)
                if self._file is not None and self._queue.empty():
                    try:
                        self._file.flush()
                    except Exception as exc:  # noqa: BLE001
                        self._fail(exc)
        finally:
            if self._file is not None:
                try:
                    self._file.close()
                except Exception as exc:  # noqa: BLE001
                    self._fail(exc)


class AARecorder(Recorder):
    """AA 的小型可靠通道；与原帧记录共用一个 writer，默认 Recorder 不变。

    容量包含尚未领取的结果。提交永不等待；失败及拒绝由 AA 所有者处理，
    不挤占可丢弃的图像队列，也不在后台调用任务对象。
    """

    def __init__(self, directory, *, reliable_capacity=8, **kwargs):
        self._jobs = queue.Queue(maxsize=reliable_capacity)
        self._results = queue.Queue(maxsize=reliable_capacity)
        self._slots = threading.BoundedSemaphore(reliable_capacity)
        self._jobs_lock = threading.Lock()
        self._pending_jobs = 0
        self._idle = threading.Event()
        self._idle.set()
        self._closing = threading.Event()
        super().__init__(directory, **kwargs)

    def submit_reliable(self, job):
        if not self._jobs_lock.acquire(blocking=False):
            return False
        try:
            if self._closing.is_set() or not self._slots.acquire(blocking=False):
                return False
            self._pending_jobs += 1
            self._idle.clear()
            self._jobs.put_nowait(job)
            return True
        finally:
            self._jobs_lock.release()

    def take_reliable(self):
        results = []
        while True:
            try:
                results.append(self._results.get_nowait())
                self._slots.release()
            except queue.Empty:
                return results

    def wait_reliable(self, timeout):
        return self._idle.wait(max(0., timeout))

    def _put(self, item):
        return False if self._closing.is_set() else super()._put(item)

    def close(self, timeout=3.0):
        with self._jobs_lock:
            self._closing.set()
        self._thread.join(max(0., timeout))
        closed = not self._thread.is_alive() and self._pending_jobs == 0
        self.stats['closed'] = closed
        if not closed:
            self.stats['last_error'] = 'close_timeout'
        return closed  # False 时保留句柄，之后仍可等候/领取结果。

    def _run(self):
        try:
            while True:
                try:
                    job = self._jobs.get_nowait()
                except queue.Empty:
                    job = None
                if job is not None:
                    try:
                        result, error = job(), None
                    except Exception as exc:  # 可靠通道必须回传异常，不能当作空成功。
                        result, error = None, exc
                        self._fail(exc)
                    self._results.put_nowait((job, result, error))
                    with self._jobs_lock:
                        self._pending_jobs -= 1
                        if not self._pending_jobs:
                            self._idle.set()
                    continue
                with self._jobs_lock:
                    if self._closing.is_set() and not self._pending_jobs and self._queue.empty():
                        return
                try:
                    item = self._queue.get(timeout=.02)
                except queue.Empty:
                    continue
                try:
                    if item[0] == 'line':
                        self._write_line(item[1])
                    else:
                        _, name, image, row = item
                        self._write_image(name, image)
                        self._write_line(row)
                    if self._file is not None and self._queue.empty():
                        self._file.flush()
                except Exception as exc:
                    self._fail(exc)
        finally:
            if self._file is not None:
                try:
                    self._file.close()
                except Exception as exc:
                    self._fail(exc)
            self.stats['unfinished_reliable'] = self._pending_jobs
            self.stats['closed'] = self._pending_jobs == 0


__all__ = ["Recorder", "AARecorder", "jsonable"]
