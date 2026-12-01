"""可选 ONNX Runtime GPU 分类适配器；仅本地 ONNX，无安装或下载路径。"""
from __future__ import annotations

import importlib
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from ..contracts import BackendEvidence, FrameContext, InferenceResult, Timing, json_value
from ..manifest import load_manifest
from ..metrics import BoundedMetrics, StageTimer
from ._classifier import classify_logits, validate_tensor


class OnnxRuntimeModel:
    """必须显式选择 CUDA / DML；CPU 默认继续使用 OpenVINOModel。"""
    _PROVIDERS = {"CUDA": "CUDAExecutionProvider", "DML": "DmlExecutionProvider"}

    def __init__(self, manifest_path: str | Path, device: str,
                 *, session_factory: Callable[..., Any] | None = None,
                 runtime_factory: Callable[[], Any] | None = None,
                 clock: Callable[[], float] = time.perf_counter, metrics_capacity: int = 128):
        if device not in self._PROVIDERS:
            raise ValueError("device 必须显式为 CUDA 或 DML；CPU 请使用 OpenVINOModel")
        self._path = Path(manifest_path)
        self._device, self._provider = device, self._PROVIDERS[device]
        self._session_factory, self._runtime_factory = session_factory, runtime_factory
        self._clock, self._lock = clock, threading.RLock()
        self.metrics = BoundedMetrics(metrics_capacity)
        self._state, self._last_call = "not_initialized", "not_run"
        self._initialization_error = self._last_error = self._identity = None
        self._initialization_timing = Timing()
        self._backend = BackendEvidence("onnxruntime", requested_device=device)
        self._thread_profile = None
        self._available_providers: tuple[str, ...] = ()
        self._session_providers: tuple[str, ...] = ()
        self._manifest = self._session = self._np = None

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
                "available_providers": self._available_providers, "session_providers": self._session_providers,
            })

    @staticmethod
    def _error(code: str, exc: Exception | str) -> dict:
        return {"code": code, "message": str(exc), "type": type(exc).__name__ if isinstance(exc, Exception) else None}

    def _validate_ports(self, session: Any) -> None:
        document = self._manifest.document
        for ports, specs in ((session.get_inputs(), [document["input"]]), (session.get_outputs(), document["outputs"])):
            if len(ports) != len(specs):
                raise ValueError("ONNX 输入输出数量与 manifest 不符")
            for port, spec in zip(ports, specs):
                if port.name != spec["name"] or list(port.shape) != spec["shape"] or port.type != "tensor(float)":
                    raise ValueError(f"ONNX 张量与 manifest 不符：{spec['name']}")

    def _classify(self, outputs: Any) -> dict:
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
            raise ValueError("ONNX Runtime 必须返回唯一 logits 输出")
        return classify_logits(self._np, outputs[0], self._manifest.document["classes"])

    def initialize(self) -> bool:
        with self._lock:
            if self._state != "not_initialized":
                return self._state == "ready"
            timer = StageTimer(self._clock)
            failure_code = "invalid_manifest"
            try:
                with timer.stage("cold_load_ms"):
                    self._manifest = load_manifest(self._path)
                    document = self._manifest.document
                    if document["adapter"] != "icon_classifier" or document["task"] != "classification":
                        raise ValueError("ONNX Runtime 只接受 icon_classifier classification")
                    model_path = self._manifest.artifact("model")
                    if model_path.suffix.lower() != ".onnx":
                        raise ValueError("ONNX Runtime 不支持 OpenVINO IR；需要本地 .onnx model")
                    self._identity = {"model_id": document["model_id"], "version": document["version"],
                                      "manifest_sha256": self._manifest.digest, "task": document["task"]}
                    failure_code = "initialization_failed"
                    runtime = self._runtime_factory() if self._runtime_factory else importlib.import_module("onnxruntime")
                    version = getattr(runtime, "__version__", None)
                    self._backend = replace(self._backend, runtime_version=version if isinstance(version, str) else None)
                    self._available_providers = tuple(runtime.get_available_providers())
                    if self._provider not in self._available_providers:
                        failure_code = "provider_unavailable"
                        raise RuntimeError(f"请求的 provider 不可用：{self._provider}")
                    self._np = importlib.import_module("numpy")
                with timer.stage("compile_ms"):
                    options = runtime.SessionOptions()
                    options.intra_op_num_threads = 1
                    options.inter_op_num_threads = 1
                    options.execution_mode = runtime.ExecutionMode.ORT_SEQUENTIAL
                    options.enable_mem_pattern = self._device != "DML"
                    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
                    self._thread_profile = {"intra_op_num_threads": 1, "inter_op_num_threads": 1,
                                            "execution_mode": "ORT_SEQUENTIAL", "enable_mem_pattern": options.enable_mem_pattern,
                                            "allow_spinning": False, "applied": False}
                    factory = self._session_factory or runtime.InferenceSession
                    session = factory(str(model_path), sess_options=options, providers=[self._provider])
                    session.disable_fallback()
                    self._session_providers = tuple(session.get_providers())
                    if not self._session_providers or self._session_providers[0] != self._provider:
                        failure_code = "provider_unavailable"
                        raise RuntimeError(f"session 未保留请求的 provider：{self._provider}")
                    self._thread_profile["applied"] = True
                    self._validate_ports(session)
                # provider 列表仅证明 session 注册了它，不能证明算子实际在 GPU 执行。
                self._backend = replace(self._backend, effective_device=self._device, device_evidence="declared")
                with timer.stage("warmup_ms"):
                    self._classify(session.run(["logits"], {"image": self._np.zeros((1, 3, 32, 32), dtype=self._np.float32)}))
                self._session, self._state = session, "ready"
            except Exception as exc:
                self._state = "failed"
                self._initialization_error = self._error(failure_code, exc)
                self._session = self._np = None
            finally:
                self._initialization_timing = timer.snapshot()
                self.metrics.record(self._state, self._initialization_timing, phase="initialization")
            return self._state == "ready"

    def infer(self, tensor: Any, context: FrameContext) -> InferenceResult:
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
                            outputs = self._session.run(["logits"], {"image": tensor})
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
            self._session = self._np = self._manifest = None
            self._state = "closed"
