"""角色朝向门面：legacy 默认，shadow 控制值逐帧严格来自 legacy。

shadow 仅采样比较：主线程只读 legacy，后台单 worker 独享实验轨和日志 I/O。
最多一帧在处理、一帧 pending；过载丢样本，不保证每帧日志。不指定路径绝不写盘。
"""
from __future__ import annotations

from copy import deepcopy
from enum import Enum
import json
import math
from pathlib import Path
import time
import threading
from typing import Any

from src.image.character_heading import CharacterHeading, CharacterHeadingReader


class HeadingEngineMode(str, Enum):
    legacy = "legacy"
    experimental = "experimental"
    shadow = "shadow"


def _result_fields(result: CharacterHeading | None, elapsed_ms: float) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "heading": result.heading, "score": result.score,
        "direction_margin": result.direction_margin, "uncertainty_deg": result.uncertainty_deg,
        "method": result.method, "reason": result.reason, "source": result.source,
        "foreground_pixels": result.foreground_pixels, "elapsed_ms": elapsed_ms,
        "diagnostics": deepcopy(result.diagnostics),
    }


class HeadingShadowLogger:
    """有界同步 JSONL 日志；故障丢弃本批并计数，不阻断控制也不无限重试。"""

    def __init__(self, output_path: str | Path | None = None, *, buffer_size: int = 20,
                 max_file_bytes: int = 2 * 1024 * 1024, max_files: int = 3,
                 clock=time.monotonic):
        self.output_path = Path(output_path) if output_path is not None else None
        self._buffer: list[dict[str, Any]] = []
        self._flush_interval = max(1, min(int(buffer_size), 256))
        self.max_file_bytes = max(1024, int(max_file_bytes))
        self.max_files = max(1, min(int(max_files), 10))
        self._clock = clock
        self._last_flush = clock()
        self.dropped = 0
        self.written = 0
        self.write_errors = 0
        self.last_error = ""

    @property
    def diagnostics(self) -> dict[str, Any]:
        return {"enabled": self.output_path is not None, "buffered": len(self._buffer),
                "written": self.written, "dropped": self.dropped,
                "write_errors": self.write_errors, "last_error": self.last_error,
                "output_path": str(self.output_path) if self.output_path is not None else None}

    def record(self, source: str = "", legacy: CharacterHeading | None = None,
               experimental: CharacterHeading | None = None,
               elapsed_legacy_ms: float = 0., elapsed_exp_ms: float = 0., *,
               entry: dict[str, Any] | None = None):
        if self.output_path is None:
            return
        if entry is None:
            entry = {"timestamp": time.time(), "source": source,
                     "legacy": _result_fields(legacy, elapsed_legacy_ms),
                     "experimental": _result_fields(experimental, elapsed_exp_ms)}
        self._buffer.append(entry)
        if len(self._buffer) >= self._flush_interval or self._clock() - self._last_flush >= 5.:
            self.flush()

    def _rotate(self):
        path = self.output_path
        if path is None:
            return
        if self.max_files == 1:
            path.unlink(missing_ok=True)
            return
        path.with_name(path.name + f".{self.max_files - 1}").unlink(missing_ok=True)
        for index in range(self.max_files - 2, 0, -1):
            old = path.with_name(path.name + f".{index}")
            if old.exists():
                old.replace(path.with_name(path.name + f".{index + 1}"))
        if path.exists():
            path.replace(path.with_name(path.name + ".1"))

    def flush(self):
        batch, self._buffer = self._buffer, []
        self._last_flush = self._clock()
        if not batch or self.output_path is None:
            return
        completed = 0
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            size = self.output_path.stat().st_size if self.output_path.exists() else 0
            for row in batch:
                data = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                if len(data) > self.max_file_bytes:
                    self.dropped += 1
                    completed += 1
                    continue
                if size + len(data) > self.max_file_bytes:
                    self._rotate()
                    size = 0
                with self.output_path.open("ab") as stream:
                    stream.write(data)
                size += len(data)
                self.written += 1
                completed += 1
            self.last_error = ""
        except Exception as exc:
            self.write_errors += 1
            self.dropped += len(batch) - completed
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]


class CharacterHeadingFacade:
    """同 run 可共享的读取器；source 保留 UI 来源，控制引擎见 diagnostics。

    captured_at 使用秒，与注入 clock 处于同一时间域。调用者在 TP、重锚、定位
    失效后 reset；run/route 上下文变化也会清除实验轨时序状态。
    """

    def __init__(self, resource_root: str | Path,
                 mode: str | HeadingEngineMode = HeadingEngineMode.legacy,
                 shadow_output: str | Path | None = None, *,
                 log_dir: str | Path | None = None, clock=time.monotonic,
                 rejection_output: str | Path | None = None, failure_capture=None):
        self.resource_root = Path(resource_root)
        self.mode = self._normalize_mode(mode)
        self._legacy_reader: CharacterHeadingReader | None = None
        self._exp_reader: Any = None
        self._shadow_logger: HeadingShadowLogger | None = None
        self._shadow_output = (shadow_output if shadow_output is not None else
                               Path(log_dir) / "heading_compare.jsonl" if log_dir is not None else None)
        self._clock = clock
        self._failure_capture = failure_capture
        self._rejection = None
        if rejection_output is not None:
            from src.image.heading_evidence import HeadingRejectionEvidence
            self._rejection = HeadingRejectionEvidence(rejection_output, clock=clock)
        self._capture_context: dict[str, Any] = {}
        self._context: dict[str, Any] = {}
        self._diagnostics: dict[str, Any] = {}
        self._sequence = 0
        self._reset_reason = "initial"
        self._generation = 0
        self._exp_generation = 0
        self._exp_lock = threading.Lock()
        self._work_lock = threading.Lock()
        self._wake = threading.Event()
        self._progress = threading.Event()
        self._worker: threading.Thread | None = None
        self._pending: dict[str, Any] | None = None
        self._active = False
        self._stopping = False
        self._flush_requested = 0
        self._flushed = 0
        self._stats = dict(submitted=0, completed=0, dropped=0, errors=0,
                           dropped_busy=0, dropped_stale=0, dropped_snapshot=0,
                           queue_high_water=0, snapshots_bytes=0)
        self._last_comparison: dict[str, Any] | None = None
        self._last_async_error = ""

    @staticmethod
    def _normalize_mode(val: Any) -> HeadingEngineMode:
        try:
            return HeadingEngineMode(str(getattr(val, "value", val) or "").lower().strip())
        except ValueError:
            return HeadingEngineMode.legacy

    def set_mode(self, mode: str | HeadingEngineMode):
        normalized = self._normalize_mode(mode)
        if normalized != self.mode:
            self.reset("mode_changed")
        self.mode = normalized

    def set_context(self, **context):
        changed = any(key in self._context and self._context[key] != context[key]
                      for key in ("run", "route", "run_id", "route_id") if key in context)
        if changed:
            self.reset("run_or_route_changed")
        for key in ("run", "route", "run_id", "route_id", "frame", "frame_id", "captured_at"):
            if key in context:
                value = context[key]
                if key == "captured_at":
                    self._context[key] = value
                elif isinstance(value, (str, int, float, bool, type(None))):
                    self._context[key] = value[:200] if isinstance(value, str) else value
                else:
                    # frame 是帧标识而非像素数组，避免共享读取器滞留整张捕获帧。
                    self._context[key] = f"<{type(value).__name__}>"
        # 证据只认本次 setter 显式提供的成对标识；下一次 read 消耗，绝不拼接旧帧。
        self._capture_context = {key: context.get(key) for key in ("frame_id", "captured_at")}
        if not isinstance(self._capture_context["frame_id"], (str, int)):
            self._capture_context = {}
        # 不重用上一帧采集时刻：省略 captured_at 的帧用 clock。
        if "captured_at" not in context:
            self._context.pop("captured_at", None)

    def reset(self, reason: str = "explicit"):
        # 不触碰正在 worker 中使用的实验实例，也不等锁；下次持有实验锁时重置。
        self._generation += 1
        self._reset_reason = str(reason)[:300]
        self._context.pop("captured_at", None)
        self._capture_context = {}
        self._last_comparison = None
        self._diagnostics = {"reset_reason": self._reset_reason}
        self._wake.set()

    def flush(self, timeout: float = .5) -> bool:
        """等待已提交采样和尾日志，最多 timeout 秒；False 不表示控制失败。

        多调用者可幂等调用；所有 logger I/O 仍由 worker 执行。不要在控制循环调用。
        超时后不取消正在运行的实验/I/O，后续 flush 可再次等待。
        """
        return self._finish(timeout, close=False)

    def close(self, timeout: float = .5) -> bool:
        """请求排空并结束单 worker；有限等待，结束后 read 可重新按需启动。

        Python 不能强杀阻塞的实验或文件 I/O。超时返回 False，旧 worker 收尾前
        拒绝新采样，绝不另起第二个 worker。正常仅 flush 的调用者也有 1 秒 idle 退出。
        """
        return self._finish(timeout, close=True)

    def _finish(self, timeout: float, *, close: bool) -> bool:
        deadline = time.monotonic() + max(0., min(float(timeout), 30.))
        if not self._work_lock.acquire(timeout=max(0., deadline-time.monotonic())):
            return False
        try:
            worker = self._worker
            if worker is None:
                return True
            self._flush_requested += 1
            ticket = self._flush_requested
            if close:
                self._stopping = True
            self._wake.set()
        finally:
            self._work_lock.release()
        while True:
            if not self._work_lock.acquire(timeout=max(0., deadline-time.monotonic())):
                return False
            try:
                done = self._flushed >= ticket and not self._active and self._pending is None
                self._progress.clear()
            finally:
                self._work_lock.release()
            if done:
                if close and worker is not threading.current_thread():
                    worker.join(max(0., deadline-time.monotonic()))
                    return not worker.is_alive()
                return True
            remaining = deadline-time.monotonic()
            if remaining <= 0.:
                return False
            self._progress.wait(remaining)

    @property
    def diagnostics(self) -> dict[str, Any]:
        from copy import deepcopy
        snapshot = deepcopy(self._diagnostics)
        comparison = self._last_comparison
        if comparison is not None and comparison.get("generation") != self._generation:
            comparison = None
        if comparison is not None and comparison.get("sequence") == snapshot.get("sequence"):
            snapshot.update(deepcopy(comparison))
        snapshot["async"] = {**self._stats, "pending": int(self._pending is not None),
                             "active": self._active, "queue_capacity": 1,
                             "worker_alive": self._worker is not None and self._worker.is_alive(),
                             "stopping": self._stopping, "generation": self._generation,
                             "last_error": self._last_async_error}
        snapshot["last_comparison"] = deepcopy(comparison)
        snapshot["logger"] = (self._shadow_logger.diagnostics if self._shadow_logger is not None
                              else {"enabled": self._shadow_output is not None, "buffered": 0})
        snapshot["rejection"] = self._rejection.diagnostics if self._rejection is not None else {"enabled": False}
        return snapshot

    def _drop(self, kind: str):
        self._stats["dropped"] += 1
        self._stats["dropped_" + kind] += 1

    def _submit(self, job: dict[str, Any], frame=None, center=None, capture=None) -> bool:
        # producer 绝不等 worker 锁；过载时连帧复制也不做。
        if not self._work_lock.acquire(blocking=False):
            self._drop("busy")
            if capture is not None: self._rejection.drop("busy")
            return False
        try:
            if self._stopping or self._pending is not None:
                self._drop("busy")
                if capture is not None: self._rejection.drop("busy")
                return False
            if capture is not None:
                job["evidence"] = self._rejection.prepare(frame, job["entry"], capture)
            if job["kind"] == "evidence":
                if job.get("evidence") is None:
                    return False
                job["entry"] = {}  # 小图元数据已有有界快照，不把整份诊断留在队列。
            if job["kind"] == "shadow":
                try:
                    # 一份独立只读整帧，保留原分辨率/center 语义。最多 32 MiB，
                    # 含 active + pending 最多两份；调用者可在 read 返回后复用原帧。
                    import numpy as np
                    if not isinstance(frame, np.ndarray) or frame.nbytes > 32 * 1024 * 1024:
                        raise ValueError("snapshot requires ndarray <= 32 MiB")
                    frozen = frame.copy()
                    frozen.flags.writeable = False
                    job["frame"] = frozen
                    job["center"] = tuple(center) if center is not None else None
                    job["entry"]["snapshot"] = {"policy": "full_frame_readonly_copy",
                                                   "bytes": frozen.nbytes, "shape": list(frozen.shape)}
                    self._stats["snapshots_bytes"] += frozen.nbytes
                except Exception as exc:
                    self._last_async_error = f"snapshot: {type(exc).__name__}: {exc}"[:300]
                    self._drop("snapshot")
                    return False
            self._pending = job
            self._stats["submitted"] += 1
            self._stats["queue_high_water"] = 1
            if self._worker is None:
                self._worker = threading.Thread(target=self._worker_loop,
                                                name="heading-shadow", daemon=True)
                self._worker.start()
            self._wake.set()
            return True
        except Exception as exc:
            self._pending = None
            if self._worker is not None and not self._worker.is_alive():
                self._worker = None
            self._stats["errors"] += 1
            self._last_async_error = f"submit: {type(exc).__name__}: {exc}"[:300]
            return False
        finally:
            self._work_lock.release()

    def _worker_loop(self):
        idle_since = time.monotonic()
        while True:
            self._wake.wait(.1)
            with self._work_lock:
                self._wake.clear()
                job, self._pending = self._pending, None
                ticket = self._flush_requested
                stopping = self._stopping
                self._active = job is not None
            if job is not None:
                idle_since = time.monotonic()
                try:
                    if job["generation"] != self._generation:
                        self._drop("stale")
                        if job.get("evidence") is not None: self._rejection.drop("stale")
                    else:
                        entry = job["entry"]
                        if job.get("evidence") is not None:
                            self._rejection.write(job["evidence"], lambda: job["generation"] == self._generation)
                        if job["kind"] == "shadow":
                            with self._exp_lock:
                                raw, elapsed, reason = self._read_experimental(
                                    job["frame"], entry["source"], job["center"],
                                    entry.get("captured_at"), job["generation"])
                            entry["experimental"] = _result_fields(raw, elapsed)
                            entry["heading_diff_deg"] = self._difference(entry["legacy"], entry["experimental"])
                            entry["comparison_elapsed_ms"] = entry["elapsed_ms"] + elapsed
                            if reason.startswith("experimental_exception"):
                                self._stats["errors"] += 1
                                self._last_async_error = reason
                        if job["generation"] != self._generation:
                            self._drop("stale")
                        else:
                            if job["kind"] != "evidence":
                                self._last_comparison = entry
                            if self._shadow_output is not None and job["kind"] != "evidence":
                                self.shadow_logger.record(entry=entry)
                            self._stats["completed"] += 1
                except Exception as exc:
                    self._stats["errors"] += 1
                    self._last_async_error = f"worker: {type(exc).__name__}: {exc}"[:300]
                finally:
                    with self._work_lock:
                        self._active = False
                        self._progress.set()
            # 仅 worker 碰日志器；flush/close 发信号而不在调用线程写盘。
            if ticket > self._flushed or stopping or time.monotonic()-idle_since >= 1.:
                try:
                    if self._shadow_logger is not None:
                        self._shadow_logger.flush()
                except Exception as exc:
                    self._stats["errors"] += 1
                    self._last_async_error = f"flush: {type(exc).__name__}: {exc}"[:300]
                with self._work_lock:
                    self._flushed = max(self._flushed, ticket)
                    self._progress.set()
            with self._work_lock:
                if self._pending is None and self._flushed >= self._flush_requested and (
                        self._stopping or time.monotonic()-idle_since >= 1.):
                    self._worker = None
                    self._stopping = False
                    self._progress.set()
                    return

    @staticmethod
    def _difference(legacy, experimental):
        return (abs((experimental["heading"] - legacy["heading"] + 180.) % 360. - 180.)
                if legacy is not None and experimental is not None
                and legacy["heading"] is not None and experimental["heading"] is not None else None)

    def _read_experimental(self, frame, source, center, captured_at, generation):
        tick = time.perf_counter()
        reason = ""
        try:
            reader = self.experimental_reader
            if self._exp_generation != generation:
                try:
                    reader.reset_temporal_state()
                except Exception:
                    self._exp_reader = None
                    reader = self.experimental_reader
                self._exp_generation = generation
            reader.set_context(captured_at=captured_at)
            raw = reader.read(frame, source=source, center=center)
            if not isinstance(raw, CharacterHeading):
                raise TypeError("experimental result is not CharacterHeading")
            if raw.heading is not None and (isinstance(raw.heading, bool) or not math.isfinite(raw.heading)
                                            or not 0. <= raw.heading < 360.):
                raise ValueError("experimental heading is not a finite angle")
            if raw.heading is None:
                reason = "experimental_rejected: " + raw.reason
        except Exception as exc:
            reason = f"experimental_exception: {type(exc).__name__}: {exc}"[:500]
            raw = CharacterHeading(source=source, reason=reason, method="experimental_exception")
            if self._exp_reader is not None:
                try:
                    self._exp_reader.reset_temporal_state()
                except Exception:
                    self._exp_reader = None
        return raw, (time.perf_counter()-tick)*1000., reason

    @property
    def legacy_reader(self) -> CharacterHeadingReader:
        if self._legacy_reader is None:
            self._legacy_reader = CharacterHeadingReader(self.resource_root)
        return self._legacy_reader

    @property
    def experimental_reader(self) -> Any:
        if self._exp_reader is None:
            from src.image.character_heading_experimental import ExperimentalCharacterHeadingReader
            self._exp_reader = ExperimentalCharacterHeadingReader(self.resource_root, clock=self._clock)
        return self._exp_reader

    @property
    def shadow_logger(self) -> HeadingShadowLogger:
        if self._shadow_logger is None:
            self._shadow_logger = HeadingShadowLogger(self._shadow_output, clock=self._clock)
        return self._shadow_logger

    def read(self, frame, *, source: str, center=None) -> CharacterHeading:
        started = time.perf_counter()
        self._sequence += 1
        sequence, generation = self._sequence, self._generation
        read_context = dict(self._context)
        capture, self._capture_context = self._capture_context, {}
        mode = self._normalize_mode(self.mode)
        legacy = experimental = None
        leg_ms = exp_ms = 0.
        fallback_reason = ""

        def read_legacy():
            nonlocal leg_ms
            tick = time.perf_counter()
            try:
                return self.legacy_reader.read(frame, source=source, center=center)
            finally:
                leg_ms = (time.perf_counter() - tick) * 1000.

        if mode in (HeadingEngineMode.legacy, HeadingEngineMode.shadow):
            legacy = read_legacy()
        if mode == HeadingEngineMode.experimental:
            # 正式实验模式仍同步一次控制；切模式时旧 shadow 若占用实例，
            # 本帧明确拒识并降级一次，不能等待旧实验拖住控制。
            if self._exp_lock.acquire(blocking=False):
                try:
                    experimental, exp_ms, fallback_reason = self._read_experimental(
                        frame, source, center, read_context.get("captured_at"), generation)
                finally:
                    self._exp_lock.release()
            else:
                fallback_reason = "experimental_busy: previous shadow still running"
                experimental = CharacterHeading(source=source, reason=fallback_reason,
                                                method="experimental_busy")
        fallback = mode == HeadingEngineMode.experimental and experimental.heading is None
        if fallback:
            legacy = read_legacy()
        control_source = "experimental" if mode == HeadingEngineMode.experimental and not fallback else "legacy"
        control = experimental if control_source == "experimental" else legacy
        diff = (abs((experimental.heading - legacy.heading + 180.) % 360. - 180.)
                if experimental is not None and legacy is not None
                and experimental.heading is not None and legacy.heading is not None else None)
        # 仅保存小型标识，不将 frame 数组或任意 context 对象留在 buffer。
        context = {key: (value if isinstance(value, (str, int, float, bool, type(None))) else str(value)[:200])
                   for key, value in read_context.items() if key != "frame"}
        frame_id = context.get("frame_id", read_context.get("frame", sequence))
        if not isinstance(frame_id, (str, int, type(None))):
            frame_id = sequence
        self._diagnostics = {
            "timestamp": time.time(), **context, "frame_id": frame_id, "source": source,
            "sequence": sequence, "generation": generation,
            "requested_mode": mode.value, "effective_mode": control_source,
            "control_source": control_source, "fallback": fallback,
            "fallback_reason": fallback_reason if fallback else "",
            "reset_reason": self._reset_reason,
            "legacy": _result_fields(legacy, leg_ms),
            "experimental": _result_fields(experimental, exp_ms),
            "control": _result_fields(control, exp_ms if control_source == "experimental" else leg_ms),
            "heading_diff_deg": diff, "elapsed_ms": (time.perf_counter() - started) * 1000.,
        }
        if self._failure_capture is not None and source == "minimap_arrow" and control.heading is None:
            try:
                self._failure_capture(frame, captured_at=capture.get("captured_at"),
                                      frame_id=capture.get("frame_id"), details=self._diagnostics)
            except Exception as exc:
                self._diagnostics["failure_capture_error"] = f"{type(exc).__name__}: {exc}"[:300]
        capture = (capture if self._rejection is not None and source == "minimap_arrow"
                   and control.heading is None else None)
        if mode == HeadingEngineMode.shadow:
            self._submit({"kind": "shadow", "generation": generation,
                          "entry": dict(self._diagnostics)}, frame=frame, center=center, capture=capture)
        elif mode == HeadingEngineMode.experimental and self._shadow_output is not None:
            self._submit({"kind": "trace", "generation": generation,
                          "entry": dict(self._diagnostics)}, frame=frame, capture=capture)
        elif capture is not None:
            self._submit({"kind": "evidence", "generation": generation,
                          "entry": dict(self._diagnostics)}, frame=frame, capture=capture)
        # legacy 即便指定 shadow 路径也不自动写对照日志；拒识证据需单独 opt-in。
        return control
