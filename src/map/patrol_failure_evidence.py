"""巡航失败的有界原帧留证；只有 write 会编码、哈希及写盘。

默认关闭由调用者不构造本类实现。调用者须传入原帧自己的采集时间/编号，
在非 complete 终态首次 freeze，释放所有键之后同步 write，并于下一航线 reset。
本模块不采集画面、不判断 world、不发游戏输入，也不证明故障因果。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import islice
import copy
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Callable
from uuid import uuid4
import weakref

import numpy as np


KINDS = ("latest_capture", "latest_world", "latest_heading_rejection")
MAX_FRAME_BYTES = 32 * 1024 * 1024
MAX_DIAGNOSTICS = 32
MAX_METADATA_BYTES = 16 * 1024
_CONTEXT_KEYS = ("route_id", "map", "run", "stage", "cursor")


def _finite_number(value) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (OverflowError, ValueError):
        return None


def _json_copy(value) -> tuple[dict, bool]:
    """仅复制有界 JSON 值；不展开任意对象、图像或无限深/循环元数据。"""
    remaining, changed = 256, False

    def visit(item, depth=0):
        nonlocal remaining, changed
        remaining -= 1
        if remaining < 0 or depth > 5:
            changed = True
            return None
        if item is None or isinstance(item, (bool, np.bool_)):
            return None if item is None else bool(item)
        if isinstance(item, (int, np.integer)):
            if int(item).bit_length() <= 64:
                return int(item)
        elif isinstance(item, (float, np.floating)):
            number = _finite_number(item)
            if number is not None:
                return number
        elif isinstance(item, str):
            changed |= len(item) > 512
            return item[:512]
        elif isinstance(item, dict):
            result = {}
            changed |= len(item) > 32
            for key, child in islice(item.items(), 32):
                if not isinstance(key, str) or len(key) > 128:
                    changed = True
                    continue
                result[key] = visit(child, depth + 1)
            return result
        elif isinstance(item, (list, tuple)):
            changed |= len(item) > 32
            return [visit(child, depth + 1) for child in islice(item, 32)]
        changed = True
        return None

    if value is None:
        return {}, False
    if not isinstance(value, dict):
        return {}, True
    result = visit(value)
    if len(json.dumps(result, ensure_ascii=True, allow_nan=False).encode("utf-8")) > MAX_METADATA_BYTES:
        return {}, True
    return result, changed


@dataclass(frozen=True)
class _RawFrame:
    image: np.ndarray
    original: weakref.ReferenceType
    captured_at: float | None
    frame_id: str | int | None


@dataclass(frozen=True)
class _Entry:
    raw: _RawFrame
    details: dict


class PatrolFailureEvidence:
    """三个槽位、首次冻结、每次 reset 后最多一次写盘尝试；失败也幂等。

    captured_at 与 clock 必须是同域单调秒，默认 clock 为 perf_counter；
    不读取壁钟，不用 remember/freeze 时刻填补未知采集时间。
    write(out_dir) 输出到 out_dir/failure_debug/<uuid>/，返回独立字典。
    类内部串行化各方法，但释放游戏按键以及每航线调用次数由调用者保证。
    """

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self._clock = clock
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        """开始下一航线：丢弃内存、冻结状态与写盘回执，不读取或删除历史文件。"""
        with self._lock:
            self._slots: dict[str, _Entry] = {}
            self._missing = dict.fromkeys(KINDS, "not_remembered")
            self._diagnostics: deque[dict] = deque(maxlen=MAX_DIAGNOSTICS)
            self._diagnostics_dropped = 0
            self._frozen: dict | None = None
            self._write_result: dict | None = None

    def _diagnose(self, code: str, source: str | None = None, exc: Exception | None = None) -> None:
        if len(self._diagnostics) == MAX_DIAGNOSTICS:
            self._diagnostics_dropped += 1
        row = {"code": code, "source": source}
        if exc is not None:
            row["exception_type"] = type(exc).__name__[:80]
        self._diagnostics.append(row)

    def _metadata(self, value, source: str) -> dict:
        try:
            result, changed = _json_copy(value)
            if changed:
                self._diagnose("metadata_sanitized", source)
            return result
        except Exception as exc:
            self._diagnose("metadata_invalid", source, exc)
            return {}

    def remember(self, frame, *, captured_at, frame_id=None,
                 kind: str = "latest_capture", details=None) -> bool:
        """保存原始 uint8 BGR 全帧；失败清空本槽位，绝不借用另一帧的 stamp。

        仅相同原数组对象、已知采集时间、编号及 shape 完全相同时复用不可变副本。
        未知时间仍保存原图；重复使用未知 stamp 的可变捕获缓冲区会重新复制。
        """
        with self._lock:
            if self._frozen is not None:
                return False
            if not isinstance(kind, str) or kind not in KINDS:
                self._diagnose("invalid_kind")
                return False
            reason = "frame_missing" if frame is None else "invalid_image"
            try:
                if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                        or frame.ndim != 3 or frame.shape[2] != 3
                        or frame.shape[0] <= 0 or frame.shape[1] <= 0):
                    raise ValueError(reason)
                if frame.nbytes > MAX_FRAME_BYTES:
                    reason = "frame_too_large"
                    raise ValueError(reason)
                stamp = _finite_number(captured_at)
                if captured_at is not None and stamp is None:
                    self._diagnose("invalid_captured_at", kind)
                identity = frame_id
                if isinstance(identity, np.integer):
                    identity = int(identity)
                if (identity is not None and
                        (isinstance(identity, bool) or not isinstance(identity, (str, int))
                         or isinstance(identity, str) and len(identity) > 512
                         or isinstance(identity, int) and identity.bit_length() > 64)):
                    identity = None
                    self._diagnose("invalid_frame_id", kind)
                raw = next((entry.raw for entry in self._slots.values()
                            if stamp is not None and entry.raw.original() is frame
                            and entry.raw.captured_at == stamp and entry.raw.frame_id == identity
                            and entry.raw.image.shape == frame.shape), None)
                if raw is None:
                    # bytes 为真正不可变的底层存储，不能通过 setflags 恢复可写。
                    pixels = np.frombuffer(frame.tobytes(order="C"), dtype=np.uint8).reshape(frame.shape)
                    raw = _RawFrame(pixels, weakref.ref(frame), stamp, identity)
                self._slots[kind] = _Entry(raw, self._metadata(details, kind))
                self._missing.pop(kind, None)
                return True
            except Exception as exc:
                self._slots.pop(kind, None)
                self._missing[kind] = reason
                self._diagnose(reason, kind, exc)
                return False

    def freeze(self, status, *, context=None) -> bool:
        """只冻结首次终态、clock 时刻和上下文；以后 remember/freeze 均不改快照。"""
        with self._lock:
            if self._frozen is not None:
                return False
            try:
                failed_at = _finite_number(self._clock())
                if failed_at is None:
                    self._diagnose("invalid_failure_time")
            except Exception as exc:
                failed_at = None
                self._diagnose("failure_clock_error", exc=exc)
            if not isinstance(status, str) or not status or len(status) > 512:
                status = None
                self._diagnose("invalid_failure_status")
            saved_context = self._metadata(context, "context")
            for key in _CONTEXT_KEYS:
                saved_context.setdefault(key, None)
            self._frozen = {
                "status": status, "failed_at": failed_at, "context": saved_context,
                "slots": dict(self._slots), "missing": dict(self._missing),
                "diagnostics": list(self._diagnostics),
                "diagnostics_dropped": self._diagnostics_dropped,
            }
            return True

    @staticmethod
    def _result() -> dict:
        return {
            "schema": "patrol_failure_evidence", "schema_version": 1,
            "ok": False, "failure_id": None, "failure": None, "context": {},
            "frames": {}, "diagnostics": [], "diagnostics_dropped": 0, "errors": [],
            "output_dir": None, "metadata_path": None, "metadata_written": False,
            "limitations": [
                "这些画面与调用者上下文不是独立故障因果证明。",
                "latest_capture 仅表示最后收到的捕获，不保证它是 world 画面；latest_world 由调用者判定。",
                "captured_at/frame_id 必须随原帧传入；未知值保持 null，不由当前时间补齐。",
                "时间为调用者同域单调秒（默认 perf_counter），不是壁钟或 UTC；本模块不能校验调用者的时间域。",
                "只保存原始 BGR 全帧；未推断小地图 bbox，未生成裁剪、标注、缩放或颜色转换。",
                "写盘失败可能留下本次专用目录内的部分文件；不会覆盖或清理历史文件。",
            ],
        }

    def _manifest(self, result: dict) -> None:
        frozen = self._frozen
        result["failure"] = {
            "status": frozen["status"], "failed_at": frozen["failed_at"],
            "time_source": "caller_clock", "time_unit": "seconds",
            "missing": [key for key in ("status", "failed_at") if frozen[key] is None],
        }
        result["context"] = copy.deepcopy(frozen["context"])
        result["diagnostics"] = copy.deepcopy(frozen["diagnostics"])
        result["diagnostics_dropped"] = frozen["diagnostics_dropped"]
        for kind in KINDS:
            entry = frozen["slots"].get(kind)
            row = {
                "source": kind, "available": entry is not None, "image_scope": "raw_full_frame",
                "captured_at": None, "frame_id": None, "age_at_failure": None,
                "shape": None, "dtype": None, "color_order": "BGR", "bytes": None,
                "sha256": None, "sha256_scope": "raw_uint8_bgr_c_order",
                "image": None, "png_bytes": None, "png_sha256": None,
                "missing": [], "details": {},
            }
            if entry is None:
                row["missing"].append(frozen["missing"].get(kind, "not_remembered"))
            else:
                raw = entry.raw
                row.update(captured_at=raw.captured_at, frame_id=raw.frame_id,
                           shape=list(raw.image.shape), dtype="uint8", bytes=raw.image.nbytes,
                           sha256=hashlib.sha256(memoryview(raw.image)).hexdigest(),
                           details=copy.deepcopy(entry.details))
                if raw.captured_at is None:
                    row["missing"].append("captured_at_unknown")
                if raw.frame_id is None:
                    row["missing"].append("frame_id_unknown")
                if frozen["failed_at"] is None:
                    row["missing"].append("failure_time_unknown")
                elif raw.captured_at is not None:
                    age = frozen["failed_at"] - raw.captured_at
                    if math.isfinite(age) and age >= 0:
                        row["age_at_failure"] = age
                    else:
                        row["missing"].append("capture_failure_time_inconsistent")
            result["frames"][kind] = row

    @staticmethod
    def _write_error(result: dict, code: str, source=None, exc=None) -> None:
        row = {"code": code, "source": source}
        if exc is not None:
            row["exception_type"] = type(exc).__name__[:80]
        result["errors"].append(row)
        result["ok"] = False

    def _write_images(self, directory: Path, result: dict) -> None:
        # 延迟导入；缓存/冻结路径不调用编码器或文件 API。
        import cv2

        for kind, entry in self._frozen["slots"].items():
            row = result["frames"][kind]
            phase = "png_encode_failed"
            try:
                success, encoded = cv2.imencode(".png", entry.raw.image)
                if (not success or not isinstance(encoded, np.ndarray) or encoded.dtype != np.uint8
                        or not 0 < encoded.nbytes <= 2 * MAX_FRAME_BYTES):
                    raise ValueError("PNG 编码失败或编码结果越界")
                payload = memoryview(encoded).cast("B")
                digest = hashlib.sha256(payload).hexdigest()
                phase = "png_write_failed"
                filename = kind + ".png"
                with (directory / filename).open("xb") as stream:
                    if stream.write(payload) != len(payload):
                        raise OSError("PNG 未完整写入")
                row.update(image=filename, png_bytes=len(payload), png_sha256=digest)
            except Exception as exc:
                row["missing"].append(phase)
                self._write_error(result, phase, kind, exc)

    def write(self, out_dir) -> dict:
        """调用者释放按键后同步写入 PNG/JSON；任何常规写盘异常只进入返回字典。

        首次尝试的成功/失败回执均缓存；换 out_dir 或再次调用不会重试。
        未 freeze 时返回 not_frozen 且没有 I/O，仍允许之后正常 freeze/write。
        """
        with self._lock:
            if self._write_result is not None:
                return copy.deepcopy(self._write_result)
            result = self._result()
            if self._frozen is None:
                self._write_error(result, "not_frozen")
                return result
            phase = "manifest_failed"
            try:
                self._manifest(result)
                phase = "output_directory_failed"
                group_id = uuid4().hex
                directory = Path(out_dir) / "failure_debug" / group_id
                result.update(failure_id=group_id, output_dir=str(directory),
                              metadata_path=str(directory / "metadata.json"))
                directory.parent.mkdir(parents=True, exist_ok=True)
                directory.mkdir(exist_ok=False)
                phase = "png_encoder_unavailable"
                self._write_images(directory, result)
                phase = "metadata_write_failed"
                result["ok"] = not result["errors"]
                # 落盘文档是完整写入后的回执；失败时只修正返回值，不重复写文件。
                result["metadata_written"] = True
                encoded = json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2).encode("utf-8")
                with (directory / "metadata.json").open("xb") as stream:
                    if stream.write(encoded) != len(encoded):
                        raise OSError("JSON 未完整写入")
            except Exception as exc:
                result["metadata_written"] = False
                self._write_error(result, phase, exc=exc)
            self._write_result = copy.deepcopy(result)
            return result
