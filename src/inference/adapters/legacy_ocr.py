"""现有 OCR 引擎的外部适配器；不要求旧应用提供模型清单。"""
from __future__ import annotations

import importlib
import threading
import time
from typing import Any, Callable

from ..contracts import BackendEvidence, Box, FrameContext, InferenceResult, Timing, json_value
from ..metrics import BoundedMetrics, StageTimer


class LegacyOcrAdapter:
    def __init__(self, assets_dir: str = "assets", model_dir: str | None = None,
                 *, engine_factory: Callable[[], Any] | None = None,
                 clock: Callable[[], float] = time.perf_counter, metrics_capacity: int = 128):
        self._assets_dir, self._model_dir = assets_dir, model_dir
        self._factory, self._clock = engine_factory, clock
        self._lock = threading.RLock()
        self._engine = None
        self._state = "not_initialized"
        self._initialization_error = self._last_error = None
        self._last_call = "not_run"
        self._initialization_timing = Timing()
        self.metrics = BoundedMetrics(metrics_capacity)
        # 旧接口未暴露运行设备和 runtime 版本，不能把 use_openvino 声明当作证据。
        self._backend = BackendEvidence("legacy_ocr")
        self._identity = {"adapter": "legacy_ocr", "model_id": None, "version": None}

    @property
    def status(self) -> dict:
        with self._lock:
            return json_value({
                "initialization": self._state, "available": self._state == "ready",
                "initialization_error": self._initialization_error,
                "last_call": self._last_call, "last_error": self._last_error,
                "model_identity": self._identity, "backend": self._backend.to_dict(),
                "initialization_timing": self._initialization_timing.to_dict(),
            })

    @staticmethod
    def _error(code: str, message: Any) -> dict:
        return {"code": code, "message": str(message)}

    def initialize(self) -> bool:
        with self._lock:
            if self._state != "not_initialized":
                return self._state == "ready"
            timer = StageTimer(self._clock)
            try:
                with timer.stage("cold_load_ms"):
                    if self._factory is None:
                        engine_type = importlib.import_module("src.core.ocr").OCREngine
                        self._engine = engine_type(assets_dir=self._assets_dir, model_dir=self._model_dir)
                    else:
                        self._engine = self._factory()
                    if not self._engine.initialize():
                        raise RuntimeError(self._engine.status.get("initialization_error") or "旧 OCR 未就绪")
                self._state = "ready"
            except Exception as exc:
                self._state = "failed"
                self._initialization_error = self._error("initialization_failed", f"{type(exc).__name__}: {exc}")
                self._engine = None
            finally:
                self._initialization_timing = timer.snapshot()
                self.metrics.record(self._state, self._initialization_timing, phase="initialization")
            return self._state == "ready"

    def infer(self, frame: Any, context: FrameContext, *, box: Any = None,
              match: Any = None, threshold: float = 0.0) -> InferenceResult:
        """锁覆盖 ocr 调用及其状态快照，避免下一帧覆盖本帧状态。"""
        if not isinstance(context, FrameContext):
            raise TypeError("context 必须为 FrameContext")
        timer = StageTimer(self._clock)
        with self._lock:
            timer.values["queue_wait_ms"] = max(0.0, self._clock() - timer.started) * 1000
            payload = error = None
            if self._state != "ready":
                status = "closed" if self._state == "closed" else "unavailable"
                error = self._initialization_error or self._error(status, "需要先显式 initialize()")
            else:
                try:
                    with timer.stage("infer_ms"):
                        boxes = self._engine.ocr(frame, box=box, match=match, threshold=threshold)
                        snapshot = dict(self._engine.status)
                    with timer.stage("postprocess_ms"):
                        status = snapshot.get("last_call")
                        if status not in {"ok", "empty", "empty_input", "unavailable", "error"}:
                            raise ValueError("旧 OCR 返回未知调用状态")
                        if status in {"error", "unavailable"}:
                            error = self._error(status, snapshot.get("last_error") or snapshot.get("initialization_error") or "旧 OCR 调用失败")
                        else:
                            normalized = [Box(float(item.x), float(item.y), float(item.width), float(item.height),
                                              float(item.confidence), str(item.name)).to_dict() for item in boxes]
                            if (status == "ok") != bool(normalized):
                                raise ValueError("旧 OCR 状态与结果数量不一致")
                            payload = {"boxes": normalized}
                except Exception as exc:
                    status, payload = "error", None
                    error = self._error("inference_failed", f"{type(exc).__name__}: {exc}")
            timing = timer.snapshot()
            self._last_call, self._last_error = status, error
            self.metrics.record(status, timing)
            return InferenceResult(status, payload, context, self._identity, self._backend, timing, error)

    def close(self) -> None:
        with self._lock:
            self._engine = None
            self._state = "closed"
