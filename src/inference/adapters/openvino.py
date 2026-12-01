"""固定图标分类契约的 OpenVINO 运行时；构造和状态读取不访问模型。"""
from __future__ import annotations

import importlib
import re
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from ..contracts import BackendEvidence, FrameContext, InferenceResult, Timing, json_value
from ..manifest import load_manifest
from ..metrics import BoundedMetrics, StageTimer
from ._classifier import classify_logits, validate_tensor


class OpenVINOModel:
    def __init__(self, manifest_path: str | Path, device: str = "CPU",
                 allow_cpu_fallback: bool = False, core_factory: Callable[[], Any] | None = None,
                 *, clock: Callable[[], float] = time.perf_counter, metrics_capacity: int = 128):
        if not isinstance(device, str) or not re.fullmatch(r"CPU|GPU(?:\.[0-9]+)?", device):
            raise ValueError("device 仅支持 CPU、GPU 或 GPU.n")
        if type(allow_cpu_fallback) is not bool:
            raise TypeError("allow_cpu_fallback 必须为 bool")
        self._path = Path(manifest_path)
        self._device = device
        self._fallback = allow_cpu_fallback
        self._factory = core_factory
        self._clock = clock
        self._lock = threading.RLock()
        self.metrics = BoundedMetrics(metrics_capacity)
        self._state = "not_initialized"
        self._initialization_error: dict | None = None
        self._last_call = "not_run"
        self._last_error: dict | None = None
        self._identity: dict | None = None
        self._backend = BackendEvidence("openvino", requested_device=device)
        self._initialization_timing = Timing()
        self._thread_profile: dict | None = None
        self._manifest = self._core = self._compiled = self._request = self._np = None

    @property
    def status(self) -> dict:
        with self._lock:
            return json_value({
                "initialization": self._state, "available": self._state == "ready",
                "initialization_error": self._initialization_error,
                "last_call": self._last_call, "last_error": self._last_error,
                "model_identity": self._identity, "backend": self._backend.to_dict(),
                "initialization_timing": self._initialization_timing.to_dict(),
                "thread_profile": self._thread_profile,
            })

    @staticmethod
    def _error(code: str, exc: Exception | str) -> dict:
        return {"code": code, "message": str(exc), "type": type(exc).__name__ if isinstance(exc, Exception) else None}

    def _validate_ports(self, model: Any) -> None:
        document = self._manifest.document
        for ports, specs in ((model.inputs, [document["input"]]), (model.outputs, document["outputs"])):
            if len(ports) != len(specs):
                raise ValueError("模型输入输出数量与 manifest 不符")
            for port, spec in zip(ports, specs):
                if (list(port.shape) != spec["shape"] or spec["name"] not in port.get_names()
                        or port.get_element_type().get_type_name() not in ("f32", "float32")):
                    raise ValueError(f"模型张量与 manifest 不符：{spec['name']}")

    def _compile(self, model: Any, device: str, timer: StageTimer) -> None:
        config = ({"INFERENCE_NUM_THREADS": 1, "NUM_STREAMS": "1", "PERFORMANCE_HINT": "LATENCY",
                   "INFERENCE_PRECISION_HINT": "f32"} if device == "CPU" else {})
        self._thread_profile = {"device": device, "properties": config, "applied": False}
        with timer.stage("compile_ms"):
            compiled = self._core.compile_model(model, device, config)
            self._thread_profile["applied"] = True
            self._validate_ports(compiled)
            request = compiled.create_infer_request()
        devices: tuple[str, ...] = ()
        try:
            reported = compiled.get_property("EXECUTION_DEVICES")
            if isinstance(reported, str):
                devices = (reported,) if reported else ()
            elif isinstance(reported, (list, tuple)) and all(isinstance(item, str) and item for item in reported):
                devices = tuple(reported)
        except Exception:
            pass  # 旧版 runtime 未提供证据时只保留声明设备。
        self._backend = replace(self._backend, effective_device=",".join(devices) if devices else device,
                                execution_devices=devices, device_evidence="runtime" if devices else "declared")
        with timer.stage("warmup_ms"):
            zeros = self._np.zeros((1, 3, 32, 32), dtype=self._np.float32)
            self._classify(request.infer({"image": zeros}))
        self._compiled, self._request = compiled, request

    def initialize(self) -> bool:
        """显式加载、编译并预热一次；失败缓存，重试需创建新实例。"""
        with self._lock:
            if self._state != "not_initialized":
                return self._state == "ready"
            timer = StageTimer(self._clock)
            try:
                with timer.stage("cold_load_ms"):
                    self._manifest = load_manifest(self._path)
                    document = self._manifest.document
                    if document["adapter"] != "icon_classifier" or document["task"] != "classification":
                        raise ValueError("OpenVINOModel 只接受 icon_classifier classification")
                    self._identity = {"model_id": document["model_id"], "version": document["version"],
                                      "manifest_sha256": self._manifest.digest, "task": document["task"]}
                    self._np = importlib.import_module("numpy")
                    if self._factory is None:
                        ov = importlib.import_module("openvino")
                        self._backend = replace(self._backend, runtime_version=str(ov.__version__))
                        self._core = ov.Core()
                    else:
                        self._core = self._factory()
                        version = getattr(self._core, "runtime_version", None)
                        self._backend = replace(self._backend, runtime_version=version if isinstance(version, str) else None)
                    model_path = self._manifest.artifact("model")
                    if model_path.suffix.lower() == ".xml":
                        model = self._core.read_model(model=str(model_path), weights=str(self._manifest.artifact("weights")))
                    else:
                        model = self._core.read_model(model=str(model_path))
                    self._validate_ports(model)
                try:
                    self._compile(model, self._device, timer)
                except Exception as exc:
                    if self._device == "CPU" or not self._fallback:
                        raise
                    self._backend = replace(self._backend, effective_device=None, execution_devices=(),
                                            device_evidence="unknown", fallback_reason=f"{type(exc).__name__}: {exc}")
                    self._compile(model, "CPU", timer)
                self._state = "ready"
            except Exception as exc:
                self._state = "failed"
                self._initialization_error = self._error("initialization_failed", exc)
                self._core = self._compiled = self._request = self._np = None
            finally:
                self._initialization_timing = timer.snapshot()
                self.metrics.record(self._state, self._initialization_timing, phase="initialization")
            return self._state == "ready"

    def _classify(self, outputs: Any) -> dict:
        if not hasattr(outputs, "values") or len(outputs) != 1:
            raise ValueError("后端必须返回唯一 logits 输出")
        return classify_logits(self._np, next(iter(outputs.values())), self._manifest.document["classes"])

    def infer(self, tensor: Any, context: FrameContext) -> InferenceResult:
        """只接受调用者预处理好的 float32[1,3,32,32]；不会隐式初始化。"""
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
                    validate_tensor(self._np, tensor)
                except Exception as exc:
                    status, error = "invalid_input", self._error("invalid_input", exc)
                else:
                    try:
                        with timer.stage("infer_ms"):
                            outputs = self._request.infer({"image": tensor})
                        with timer.stage("postprocess_ms"):
                            payload = self._classify(outputs)
                        status = "ok"
                    except Exception as exc:
                        status, error = "error", self._error("inference_failed", exc)
            timing = timer.snapshot()
            self._last_call, self._last_error = status, error
            self.metrics.record(status, timing)
            return InferenceResult(status, payload, context, self._identity, self._backend, timing, error)

    def close(self) -> None:
        with self._lock:
            self._request = self._compiled = self._core = self._np = self._manifest = None
            self._state = "closed"
