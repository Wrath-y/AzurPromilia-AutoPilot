"""分类适配器共享的数值校验；数组库由显式初始化后的调用方传入。"""
from __future__ import annotations

import math
from typing import Any

from ..contracts import Classification


def validate_tensor(np: Any, tensor: Any) -> None:
    if not isinstance(tensor, np.ndarray):
        raise ValueError("输入必须为 ndarray")
    if tuple(tensor.shape) != (1, 3, 32, 32) or tensor.dtype != np.dtype("float32"):
        raise ValueError("输入必须为 float32[1,3,32,32]")
    if not bool(np.isfinite(tensor).all()):
        raise ValueError("输入包含非有限数")
    if float(tensor.min()) < 0.0 or float(tensor.max()) > 1.0:
        raise ValueError("icon-letterbox-v1 输入范围必须为 [0,1]")


def classify_logits(np: Any, output: Any, classes: list[str]) -> dict:
    logits = np.asarray(output)
    if (tuple(logits.shape) != (1, len(classes)) or logits.dtype != np.dtype("float32")
            or not bool(np.isfinite(logits).all())):
        raise ValueError("logits shape、dtype 或有限性无效")
    values = [float(value) for value in logits[0].tolist()]
    maximum = max(values)
    exponentials = [math.exp(value - maximum) for value in values]
    total = sum(exponentials)
    scores = [value / total for value in exponentials]
    index = max(range(len(scores)), key=scores.__getitem__)
    return {"classification": Classification(index, classes[index], scores[index]).to_dict(),
            "logits": values, "scores": scores, "classes": list(classes)}
