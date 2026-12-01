"""独立、惰性的推理契约；导入此包不会导入计算后端或游戏模块。"""
from .contracts import BackendEvidence, Box, Classification, FrameContext, InferenceResult, Timing
from .manifest import ManifestError, ValidatedModel, load_manifest

__all__ = [
    "BackendEvidence", "Box", "Classification", "FrameContext", "InferenceResult", "Timing",
    "ManifestError", "ValidatedModel", "load_manifest",
]
