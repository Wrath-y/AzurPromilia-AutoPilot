"""4 分类小地图图标微型 CNN（egg / special_kibo / other_icon / background）。

沿用 APAP 自主纯 NumPy 微型卷积架构（零 PyTorch/ONNX 运行时依赖），
将原有 3 分类奇波蛋模型平滑扩展至同时覆盖「特殊奇波」，用于压低复杂背景下的漏检与 Boss/解谜标误报。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .tiny_model import ARCHITECTURE, TinyIconClassifier, probabilities

CLASSES_4 = ("egg", "special_kibo", "other_icon", "background")
PATCH_SIZE = 32


@dataclass(frozen=True)
class IconPrediction:
    label: str
    confidence: float
    margin: float
    probs: dict[str, float]


def crop_icon_patch(frame_bgr: np.ndarray, center: tuple[float, float], *, radius_px: float = 16.0) -> np.ndarray | None:
    """以候选中心裁切 32×32 RGB float32 [0,1] 张量 (3, 32, 32)。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        return None
    h, w = frame_bgr.shape[:2]
    scale = h / 1080.0
    half = max(6.0, float(radius_px) * scale)
    cx, cy = float(center[0]), float(center[1])
    x0 = int(round(cx - half))
    y0 = int(round(cy - half))
    x1 = int(round(cx + half))
    y1 = int(round(cy + half))
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
    crop = frame_bgr[max(0, y0):min(h, y1), max(0, x0):min(w, x1), :3]
    if crop.size == 0:
        return None
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    resized = cv2.resize(crop, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))


class IconCnn4Classifier:
    """纯 NumPy 四分类图标推理器；耗时由实际批量回放测量。"""

    def __init__(self, model: TinyIconClassifier, classes: tuple[str, ...] = CLASSES_4):
        self.model = model
        self.classes = tuple(classes)

    @classmethod
    def initialize(cls, *, seed: int = 76, classes: tuple[str, ...] = CLASSES_4) -> "IconCnn4Classifier":
        return cls(TinyIconClassifier.initialize(len(classes), seed=seed, architecture=ARCHITECTURE), classes)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {f"p_{k}": v for k, v in self.model.parameters.items()}
        payload["meta"] = np.array(json.dumps({
            "architecture": self.model.architecture,
            "classes": list(self.classes),
            "patch_size": PATCH_SIZE,
        }))
        np.savez_compressed(target, **payload)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "IconCnn4Classifier":
        path = Path(path)
        if path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("图标模型超过8MiB上限")
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"].item()))
            if (meta.get("architecture") != ARCHITECTURE or meta.get("patch_size") != PATCH_SIZE
                    or tuple(meta.get("classes", ())) != CLASSES_4):
                raise ValueError("图标模型结构、类别顺序或裁片尺寸不兼容")
            reference = TinyIconClassifier.initialize(len(CLASSES_4), architecture=ARCHITECTURE)
            expected = {f"p_{key}" for key in reference.parameters} | {"meta"}
            if set(data.files) != expected:
                raise ValueError("图标模型权重键不完整")
            params = {}
            for key, value in reference.parameters.items():
                weights = data[f"p_{key}"].astype(np.float32)
                if weights.shape != value.shape or not np.isfinite(weights).all():
                    raise ValueError(f"图标模型权重{key}尺寸或数值无效")
                params[key] = weights
        return cls(TinyIconClassifier(params, architecture=ARCHITECTURE), CLASSES_4)

    def predict_batch(self, batch_chw: np.ndarray) -> list[IconPrediction]:
        logits = self.model.forward(batch_chw.astype(np.float32), training=False)
        probs = probabilities(logits)
        out: list[IconPrediction] = []
        for row in probs:
            order = np.argsort(row)[::-1]
            top_i = int(order[0])
            sec_i = int(order[1]) if len(order) > 1 else top_i
            p_map = {self.classes[i]: round(float(row[i]), 4) for i in range(len(self.classes))}
            out.append(IconPrediction(
                label=self.classes[top_i],
                confidence=float(row[top_i]),
                margin=float(row[top_i] - row[sec_i]),
                probs=p_map,
            ))
        return out

    def predict_frame_icon(self, frame_bgr: np.ndarray, center: tuple[float, float]) -> IconPrediction | None:
        patch = crop_icon_patch(frame_bgr, center)
        if patch is None:
            return None
        return self.predict_batch(patch[None, ...])[0]


def train_icon_cnn4(
    images_chw: np.ndarray,
    labels: np.ndarray,
    *,
    classes: tuple[str, ...] = CLASSES_4,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 4e-3,
    weight_decay: float = 2e-4,
    seed: int = 76,
    val_ratio: float = 0.15,
) -> tuple[IconCnn4Classifier, dict]:
    """使用 Adam + 余弦退火训练 4 分类微型图标 CNN。"""
    rng = np.random.default_rng(seed)
    n = len(images_chw)
    idx = rng.permutation(n)
    n_val = max(1, int(round(n * val_ratio))) if n >= 10 else 0
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:] if n_val else idx

    clf = IconCnn4Classifier.initialize(seed=seed, classes=classes)
    params = clf.model.parameters
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    step = 0
    best_val_acc = -1.0
    best_params = {k: val.copy() for k, val in params.items()}

    for ep in range(epochs):
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / max(1, epochs - 1))))
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), batch_size):
            b_idx = perm[s:s + batch_size]
            xb = images_chw[b_idx].copy()
            yb = labels[b_idx]
            # 轻量数据增强：随机水平翻转 + 轻微亮度抖动
            flip = rng.random(len(xb)) < 0.5
            xb[flip] = xb[flip, :, :, ::-1]
            jitter = rng.uniform(0.90, 1.10, (len(xb), 1, 1, 1)).astype(np.float32)
            xb = np.clip(xb * jitter, 0.0, 1.0)
            _, grads = clf.model.loss_and_gradients(xb, yb, weight_decay=weight_decay)
            step += 1
            for k in params:
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * (grads[k] * grads[k])
                mh = m[k] / (1.0 - 0.9 ** step)
                vh = v[k] / (1.0 - 0.999 ** step)
                params[k] -= cur_lr * mh / (np.sqrt(vh) + 1e-8)

        if len(val_idx):
            v_logits = clf.model.forward(images_chw[val_idx], training=False)
            v_acc = float(np.mean(np.argmax(v_logits, axis=1) == labels[val_idx]))
            if v_acc >= best_val_acc:
                best_val_acc = v_acc
                best_params = {k: val.copy() for k, val in params.items()}

    if len(val_idx):
        for k in params:
            params[k] = best_params[k]

    eval_idx = val_idx if len(val_idx) else tr_idx
    eval_logits = clf.model.forward(images_chw[eval_idx], training=False)
    eval_preds = np.argmax(eval_logits, axis=1)
    eval_labels = labels[eval_idx]
    per_class = {}
    for cid, cname in enumerate(classes):
        tp = int(np.sum((eval_preds == cid) & (eval_labels == cid)))
        fp = int(np.sum((eval_preds == cid) & (eval_labels != cid)))
        fn = int(np.sum((eval_preds != cid) & (eval_labels == cid)))
        per_class[cname] = {
            "support": int(np.sum(eval_labels == cid)),
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, tp + fn), 4),
        }
    metrics = {
        "samples": int(n),
        "val_samples": int(len(val_idx)),
        "val_accuracy": round(float(np.mean(eval_preds == eval_labels)), 4),
        "params": clf.model.parameter_count,
        "per_class": per_class,
    }
    return clf, metrics
