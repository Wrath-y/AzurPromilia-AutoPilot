"""独立数据契约；Timing 为毫秒，FrameContext.captured_at 为来源时钟的秒。"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal


ResultStatus = Literal["ok", "empty", "empty_input", "invalid_input", "unavailable", "error", "closed"]


def json_value(value: Any) -> Any:
    """生成独立的 JSON 快照，拒绝 ndarray、非有限数和任意对象。"""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict) and all(type(key) is str for key in value):
        return {key: json_value(item) for key, item in value.items()}
    raise ValueError("结果必须只包含有限的 JSON 基本类型")


def _number(value: Any, name: str, *, minimum: float | None = None) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} 必须为有限数字")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} 不能小于 {minimum}")


@dataclass(frozen=True)
class FrameContext:
    frame_id: str
    captured_at: float | None = None
    clock_domain: str = "perf_counter"
    sequence: int | None = None
    run_id: str | None = None
    route_id: str | None = None
    original_size: tuple[int, int] = (0, 0)  # (宽, 高)，(0, 0) 表示来源未提供。

    def __post_init__(self) -> None:
        if not isinstance(self.frame_id, str) or not self.frame_id:
            raise ValueError("frame_id 必须为非空字符串")
        if not isinstance(self.clock_domain, str) or not self.clock_domain:
            raise ValueError("clock_domain 必须为非空字符串")
        if self.captured_at is not None:
            _number(self.captured_at, "captured_at")
        if self.sequence is not None and (type(self.sequence) is not int or self.sequence < 0):
            raise ValueError("sequence 必须为非负整数或 None")
        if (not isinstance(self.original_size, tuple) or len(self.original_size) != 2
                or any(type(v) is not int or v < 0 for v in self.original_size)):
            raise ValueError("original_size 必须为非负整数 (宽, 高)")
        for value in (self.run_id, self.route_id):
            if value is not None and not isinstance(value, str):
                raise ValueError("run_id / route_id 必须为字符串或 None")

    def to_dict(self) -> dict[str, Any]:
        return json_value(asdict(self))


@dataclass(frozen=True)
class Classification:
    class_id: int
    label: str
    score: float

    def __post_init__(self) -> None:
        if type(self.class_id) is not int or self.class_id < 0:
            raise ValueError("class_id 必须为非负整数")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("label 必须为非空字符串")
        _number(self.score, "score", minimum=0)
        if self.score > 1:
            raise ValueError("score 不能超过 1")

    def to_dict(self) -> dict[str, Any]:
        return json_value(asdict(self))


@dataclass(frozen=True)
class Box:
    """独立坐标框，可表示 OCR 或检测结果，不依赖应用的 Box 类型。"""
    x: float
    y: float
    width: float
    height: float
    confidence: float
    name: str = ""
    class_id: int | None = None

    def __post_init__(self) -> None:
        for name in ("x", "y", "width", "height", "confidence"):
            _number(getattr(self, name), name, minimum=0 if name in ("width", "height", "confidence") else None)
        if self.confidence > 1 or not isinstance(self.name, str):
            raise ValueError("框名称或置信度无效")
        if self.class_id is not None and (type(self.class_id) is not int or self.class_id < 0):
            raise ValueError("class_id 必须为非负整数或 None")

    def to_dict(self) -> dict[str, Any]:
        return json_value(asdict(self))


@dataclass(frozen=True)
class Timing:
    cold_load_ms: float | None = None
    compile_ms: float | None = None
    warmup_ms: float | None = None
    preprocess_ms: float | None = None
    infer_ms: float | None = None
    postprocess_ms: float | None = None
    end_to_end_ms: float | None = None
    queue_wait_ms: float | None = None
    source_frame_age_ms: float | None = None  # 适配器无法确认来源时钟可比较，保持 None。

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if value is not None:
                _number(value, name, minimum=0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BackendEvidence:
    name: str
    requested_device: str | None = None
    effective_device: str | None = None
    execution_devices: tuple[str, ...] = ()
    device_evidence: str = "unknown"  # unknown / declared / runtime；不代表所有算子都在 GPU。
    runtime_version: str | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return json_value(asdict(self))


@dataclass(frozen=True)
class InferenceResult:
    status: ResultStatus
    payload: dict[str, Any] | None
    context: FrameContext
    model_identity: dict[str, Any] | None
    backend: BackendEvidence
    timing: Timing
    error: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.status not in {"ok", "empty", "empty_input", "invalid_input", "unavailable", "error", "closed"}:
            raise ValueError("未知推理状态")
        if not isinstance(self.context, FrameContext):
            raise TypeError("context 必须为 FrameContext")
        # 保存副本，避免后端或后续调用修改已经返回的结果。
        for name in ("payload", "model_identity", "error"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, dict):
                raise TypeError(f"{name} 必须为字典或 None")
            object.__setattr__(self, name, json_value(value))

    def to_dict(self) -> dict[str, Any]:
        return json_value({
            "status": self.status, "payload": self.payload, "context": self.context.to_dict(),
            "model_identity": self.model_identity, "backend": self.backend.to_dict(),
            "timing": self.timing.to_dict(), "error": self.error,
        })
