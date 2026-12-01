"""拒识小图证据；不拥有线程，采样与 I/O 复用门面的单个 pending 槽。"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from src.image.minimap_locator import minimap_frame


class HeadingRejectionEvidence:
    MAX_SAMPLES = 12
    MAX_CROP_BYTES = 256 * 1024

    def __init__(self, output, *, clock):
        # 路径只接受初始化配置，永不从帧标识或 run/route 拼接。
        self.output = Path(output)
        self.clock = clock
        self._run = None
        self._last_capture = self._last_sample = -math.inf
        self.stats = dict(reserved=0, written=0, dropped_busy=0, dropped_stale=0,
                          dropped_cap=0, dropped_capture=0, dropped_interval=0,
                          dropped_crop=0, dropped_metadata=0, dropped_run=0,
                          write_errors=0, crop_bytes=0, last_error="")

    @property
    def diagnostics(self):
        return dict(self.stats, enabled=True, output_path=str(self.output),
                    max_samples=self.MAX_SAMPLES, max_crop_bytes=self.MAX_CROP_BYTES)

    def drop(self, reason):
        key = "dropped_" + reason
        self.stats[key] = self.stats.get(key, 0) + 1

    @staticmethod
    def _small(value):
        # 复制前限制 JSON 树；不在控制线程编码，也不持有调用方任意对象。
        budget = [1024, 8192]
        def visit(item, depth=0):
            budget[0] -= 1
            if depth > 12 or budget[0] < 0:
                raise ValueError("metadata tree exceeds bound")
            if isinstance(item, str):
                budget[1] -= len(item)
                if budget[1] < 0:
                    raise ValueError("metadata text exceeds bound")
            elif item is None or isinstance(item, bool):
                pass
            elif isinstance(item, int) and item.bit_length() <= 64:
                pass
            elif isinstance(item, float) and math.isfinite(item):
                pass
            elif isinstance(item, dict) and len(item) <= 128:
                for key, child in item.items():
                    if not isinstance(key, str):
                        raise ValueError("metadata key must be text")
                    visit(key, depth + 1)
                    visit(child, depth + 1)
            elif isinstance(item, (tuple, list)) and len(item) <= 128:
                for child in item:
                    visit(child, depth + 1)
            else:
                raise ValueError("metadata must be bounded JSON values")
        visit(value)
        return deepcopy(value)

    def prepare(self, frame, entry, capture):
        """仅在 pending 空闲时复制原始中心 crop；失败不影响控制返回值。"""
        stamp, frame_id = capture.get("captured_at"), capture.get("frame_id")
        if (isinstance(frame_id, bool) or not isinstance(frame_id, (str, int))
                or isinstance(stamp, bool) or not isinstance(stamp, (int, float))
                or not math.isfinite(stamp) or stamp <= self._last_capture):
            self.drop("capture")
            return None
        if self.stats["reserved"] >= self.MAX_SAMPLES:
            self.drop("cap")
            return None
        now = self.clock()
        if now - self._last_sample < 1. or stamp - self._last_capture < 1.:
            self.drop("interval")
            return None
        run = (entry.get("run"), entry.get("run_id"))
        if self._run is not None and self._run != run:
            self.drop("run")
            return None
        try:
            metadata = self._small({key: entry.get(key) for key in
                ("timestamp", "sequence", "generation", "run", "run_id", "route", "route_id",
                 "source", "requested_mode", "effective_mode", "control_source")}
                | {"captured_at": stamp, "capture_timestamp": stamp, "capture_source": "caller",
                   "frame_id": capture.get("frame_id"), "frame_id_source": "caller" if
                   capture.get("frame_id") is not None else "unavailable", "raw": entry["control"]})
        except (TypeError, ValueError, RecursionError):
            self.drop("metadata")
            return None
        try:
            if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("crop requires uint8 BGR")
            h, w = frame.shape[:2]
            x, y = (int(round(v)) for v in minimap_frame(w, h).center_px)
            radius = max(12, round(32 * h / 1080.))
            side = radius * 2 + 1
            if side * side * 3 > self.MAX_CROP_BYTES or x-radius < 0 or y-radius < 0 or x+radius >= w or y+radius >= h:
                raise ValueError("crop outside frame or byte bound")
            crop = frame[y-radius:y+radius+1, x-radius:x+radius+1].copy()
            crop.flags.writeable = False
            metadata["crop"] = dict(policy="raw_center_no_resize", raw_side=side,
                center_px=[x, y], xyxy=[x-radius, y-radius, x+radius+1, y+radius+1],
                shape=list(crop.shape), bytes=crop.nbytes, frame_shape=list(frame.shape))
        except (TypeError, ValueError, OverflowError):
            self.drop("crop")
            return None
        self._run, self._last_capture, self._last_sample = run, stamp, now
        self.stats["reserved"] += 1
        self.stats["crop_bytes"] += crop.nbytes
        return crop, metadata

    def write(self, sample, current):
        """只由原 worker 调用；完整临时文件独占发布，JSON 为提交标记。"""
        created, published = [], False
        try:
            if not current():
                self.drop("stale")
                return
            crop, metadata = sample
            ok, encoded = cv2.imencode(".png", crop)
            if not ok or encoded.nbytes > self.MAX_CROP_BYTES:
                raise ValueError("PNG encoding failed or exceeds byte bound")
            stem = f"rejection_{metadata['sequence']:06d}_{uuid4().hex}"
            metadata = dict(metadata, image=stem + ".png", png_bytes=int(encoded.nbytes))
            payloads = ((".png", encoded.tobytes()),
                        (".json", json.dumps(metadata, ensure_ascii=False, allow_nan=False).encode("utf-8")))
            if not current():
                self.drop("stale")
                return
            self.output.mkdir(parents=True, exist_ok=True)
            for suffix, payload in payloads:
                temporary, final = self.output / (stem + suffix + ".part"), self.output / (stem + suffix)
                with temporary.open("xb") as stream:
                    created.append(temporary)
                    stream.write(payload)
                if not current():
                    self.drop("stale")
                    return
                # link 在已存在时失败；不用会覆盖旧文件的 replace。
                os.link(temporary, final)
                created.append(final)
            if not current():
                self.drop("stale")
                return
            published = True
            self.stats["written"] += 1
            self.stats["last_error"] = ""
        except Exception as exc:
            self.stats["write_errors"] += 1
            self.stats["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            for path in reversed(created):
                if not published or path.suffix == ".part":
                    try:
                        path.unlink(missing_ok=True)
                    except OSError as exc:
                        self.stats["write_errors"] += 1
                        self.stats["last_error"] = f"cleanup: {exc}"[:300]
