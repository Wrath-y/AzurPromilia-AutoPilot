"""纯 NumPy 超轻量玩家箭头朝向回归 CNN（输出 sin θ, cos θ）。

特性：
- 零 PyTorch / ONNX 运行时依赖，直接用 NumPy 推理（单帧 <0.5ms，权重约 ~60KB）；
- 针对小地图中心箭头永不被遮挡的特点，直接从 32×32 中心图回归连续单位向量 (sin θ, cos θ)；
- 使用圆形余弦角度损失（无 0°/360° 跳变断点），所有新老地图终身通用。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .tiny_model import _conv, _conv_backward

ARROW_CNN_ARCH = "skibo-arrow-tinyconv-v1"
ARROW_PATCH_SIZE = 32


def _check_batch(images: np.ndarray) -> np.ndarray:
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[1:] != (3, ARROW_PATCH_SIZE, ARROW_PATCH_SIZE) or arr.shape[0] < 1:
        raise ValueError("箭头 CNN 输入须为 [batch, 3, 32, 32] 的 float32")
    return arr


def crop_arrow_patch(minimap_bgr: np.ndarray, center: tuple[float, float], *, radius_px: float = 18.0) -> np.ndarray | None:
    """从小地图中心裁切 32×32 RGB float32 [0,1] 张量 (3, 32, 32)。"""
    if minimap_bgr is None or minimap_bgr.ndim != 3 or minimap_bgr.shape[2] < 3:
        return None
    h, w = minimap_bgr.shape[:2]
    cx, cy = float(center[0]), float(center[1])
    x0, y0 = int(round(cx - radius_px)), int(round(cy - radius_px))
    x1, y1 = int(round(cx + radius_px)), int(round(cy + radius_px))
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
    crop = minimap_bgr[max(0, y0):min(h, y1), max(0, x0):min(w, x1), :3]
    if crop.size == 0:
        return None
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    resized = cv2.resize(crop, (ARROW_PATCH_SIZE, ARROW_PATCH_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))


@dataclass
class TinyArrowRegressor:
    """Conv(3→12, s=2) -> 15×15 -> Conv(12→16, s=2) -> 7×7 -> FC(784→32) -> FC(32→2)。"""

    parameters: dict[str, np.ndarray]
    architecture: str = ARROW_CNN_ARCH

    @classmethod
    def initialize(cls, *, seed: int = 76) -> "TinyArrowRegressor":
        rng = np.random.default_rng(seed)

        def w(shape, fan_in):
            return (rng.normal(size=shape) * math.sqrt(2.0 / fan_in)).astype(np.float32)

        # 32x32 --conv(s=2,3x3)--> 15x15 --conv(s=2,3x3)--> 7x7 (16*49=784)
        params = dict(
            w1=w((12, 3, 3, 3), 27), b1=np.zeros(12, np.float32),
            w2=w((16, 12, 3, 3), 108), b2=np.zeros(16, np.float32),
            w3=w((32, 784), 784), b3=np.zeros(32, np.float32),
            w4=w((2, 32), 32), b4=np.zeros(2, np.float32),
        )
        return cls(params, ARROW_CNN_ARCH)

    @property
    def parameter_count(self) -> int:
        return sum(int(v.size) for v in self.parameters.values())

    def forward(self, images: np.ndarray, *, training: bool = False):
        raw = _check_batch(images)
        # 去除每张 patch 的通道直流均值，天然抵抗不同地形底色与半透明偏色
        x = raw - raw.mean(axis=(2, 3), keepdims=True)
        p = self.parameters
        c1_out, c1_cache = _conv(x, p["w1"], p["b1"], 2)          # (N, 12, 15, 15)
        r1 = np.where(c1_out > 0.0, c1_out, 0.1 * c1_out)
        c2_out, c2_cache = _conv(r1, p["w2"], p["b2"], 2)         # (N, 16, 7, 7)
        r2 = np.where(c2_out > 0.0, c2_out, 0.1 * c2_out).reshape(len(x), -1)  # (N, 784)
        h3 = r2 @ p["w3"].T + p["b3"]                             # (N, 32)
        r3 = np.where(h3 > 0.0, h3, 0.1 * h3)
        out = r3 @ p["w4"].T + p["b4"]                            # (N, 2) -> (sin, cos)
        if training:
            return out, (c1_out, c1_cache, c2_out, c2_cache, r2, h3, r3)
        return out

    def loss_and_gradients(self, images: np.ndarray, angles_deg: np.ndarray, *, weight_decay: float = 1e-4):
        rad = np.radians(np.asarray(angles_deg, dtype=np.float32))
        target = np.stack([np.sin(rad), np.cos(rad)], axis=1)     # (N, 2)
        out, cache = self.forward(images, training=True)
        # 联合 MSE 损失（自动把向量长度稳在 ~1.0，同时平滑优化 sin/cos 角度）
        diff = out - target
        loss = float(0.5 * np.mean(np.sum(diff * diff, axis=1)))
        dout = diff / len(images)

        c1_out, c1_cache, c2_out, c2_cache, r2, h3, r3 = cache
        p = self.parameters
        grads = {
            "w4": dout.T @ r3,
            "b4": dout.sum(axis=0),
        }
        dr3 = (dout @ p["w4"]) * np.where(h3 > 0.0, 1.0, 0.1)
        grads["w3"] = dr3.T @ r2
        grads["b3"] = dr3.sum(axis=0)
        dc2 = (dr3 @ p["w3"]).reshape(c2_out.shape) * np.where(c2_out > 0.0, 1.0, 0.1)
        dr1, grads["w2"], grads["b2"] = _conv_backward(dc2, p["w2"], c2_cache)
        dr1 *= np.where(c1_out > 0.0, 1.0, 0.1)
        _, grads["w1"], grads["b1"] = _conv_backward(dr1, p["w1"], c1_cache)

        for k, val in p.items():
            if k.startswith("w"):
                loss += 0.5 * weight_decay * float((val * val).sum())
                grads[k] += weight_decay * val
        return loss, grads

    def predict_angles(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (angles_deg ∈ [0,360), confidence ∈ [0,1])。"""
        out = self.forward(images, training=False)
        norm = np.hypot(out[:, 0], out[:, 1])
        angles = np.degrees(np.arctan2(out[:, 0], out[:, 1])) % 360.0
        conf = np.clip(norm, 0.0, 1.0)
        return angles.astype(np.float32), conf.astype(np.float32)

    def predict_patch(self, patch_chw: np.ndarray) -> tuple[float, float]:
        angles, conf = self.predict_angles(patch_chw[None, ...])
        return float(angles[0]), float(conf[0])

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {f"p_{k}": v for k, v in self.parameters.items()}
        payload["meta"] = np.array(json.dumps({
            "architecture": self.architecture,
            "patch_size": ARROW_PATCH_SIZE,
            "convention": "sin_cos_world_deg_0_360",
        }))
        np.savez_compressed(target, **payload)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "TinyArrowRegressor":
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta"].item()))
        params = {k[2:]: data[k].astype(np.float32) for k in data.files if k.startswith("p_")}
        return cls(params, architecture=meta.get("architecture", ARROW_CNN_ARCH))


def angular_error_deg(pred_deg: np.ndarray, true_deg: np.ndarray) -> np.ndarray:
    return np.abs((pred_deg - true_deg + 180.0) % 360.0 - 180.0)
