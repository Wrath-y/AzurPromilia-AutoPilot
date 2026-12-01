"""轻量级小地图朝向回归 CNN（纯 NumPy 训练 + OpenVINO/ONNX 离线推理）。

输入：以小地图圆心为中心的 65×65 裁图（覆盖中心箭头 + 周围半透明视野扇形），
缩放至 [1, 3, 32, 32] float32 (0~1)。
输出：2 维向量 [cos(theta), sin(theta)]，对应世界角 theta = atan2(sin, cos) % 360°
（0°=东，90°=北，180°=西，270°=南），向量模长作为置信度代理。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import crop_minimap

ARCHITECTURE = "skibo-heading-tinyconv-v1"
CROP_HALF = 32          # 1080p 下 65×65，同时覆盖箭头(r<=14)与视野扇形(r=14..32)
INPUT_SIZE = 32
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "assets" / "map" / "heading_tinyconv_v1.xml"


def preprocess_patch(bgr: np.ndarray) -> np.ndarray:
    """将 BGR 中心裁图转为 [1, 3, 32, 32] float32 (RGB, 0~1)。"""
    resized = cv2.resize(bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def _conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int):
    windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(2, 3))
    patches = windows[:, :, ::stride, ::stride]
    n, c, h, wid, _, _ = patches.shape
    cols = patches.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * wid, c * 9)
    out = (cols @ w.reshape(w.shape[0], -1).T + b).reshape(n, h, wid, -1)
    return out.transpose(0, 3, 1, 2), (x.shape, cols, h, wid, stride)


def _conv2d_backward(grad: np.ndarray, w: np.ndarray, cache):
    shape, cols, h, wid, stride = cache
    n, c, _, _ = shape
    flat = grad.transpose(0, 2, 3, 1).reshape(-1, w.shape[0])
    dw = (flat.T @ cols).reshape(w.shape)
    db = flat.sum(axis=0)
    dc = (flat @ w.reshape(w.shape[0], -1)).reshape(n, h, wid, c, 3, 3)
    dx = np.zeros(shape, np.float32)
    for row in range(3):
        for col in range(3):
            dx[:, :, row:row + h * stride:stride, col:col + wid * stride:stride] += (
                dc[..., row, col].transpose(0, 3, 1, 2)
            )
    return dx, dw, db


@dataclass
class TinyHeadingCNN:
    """约 6.8K 参数的微型 CNN，纯 NumPy 训练，零第三方训练框架依赖。"""

    parameters: dict
    architecture: str = ARCHITECTURE

    @classmethod
    def initialize(cls, *, seed: int = 42) -> "TinyHeadingCNN":
        rng = np.random.default_rng(seed)

        def w_init(shape, fan_in):
            return (rng.normal(size=shape) * math.sqrt(2.0 / fan_in)).astype(np.float32)

        params = dict(
            w1=w_init((12, 3, 3, 3), 27), b1=np.zeros(12, np.float32),
            w2=w_init((16, 12, 3, 3), 108), b2=np.zeros(16, np.float32),
            w3=w_init((32, 144), 144), b3=np.zeros(32, np.float32),
            w4=w_init((2, 32), 32), b4=np.zeros(2, np.float32),
        )
        return cls(params, ARCHITECTURE)

    @property
    def parameter_count(self) -> int:
        return sum(int(v.size) for v in self.parameters.values())

    def forward(self, images: np.ndarray, *, training: bool = False):
        p = self.parameters
        z1, c1 = _conv2d(images, p["w1"], p["b1"], 2)          # [N, 12, 15, 15]
        a1 = np.maximum(z1, 0.0)
        pool = a1.reshape(len(images), 12, 5, 3, 5, 3).mean(axis=(3, 5))  # [N, 12, 5, 5]
        z2, c2 = _conv2d(pool, p["w2"], p["b2"], 1)            # [N, 16, 3, 3]
        a2 = np.maximum(z2, 0.0)
        flat = a2.reshape(len(images), -1)                     # [N, 144]
        z3 = flat @ p["w3"].T + p["b3"]                        # [N, 32]
        a3 = np.maximum(z3, 0.0)
        out = a3 @ p["w4"].T + p["b4"]                         # [N, 2]
        if not training:
            return out
        return out, (z1, c1, z2, c2, flat, z3, a3)

    def loss_and_gradients(self, images: np.ndarray, targets: np.ndarray, *, weight_decay: float = 1e-4):
        pred, (z1, c1, z2, c2, flat, z3, a3) = self.forward(images, training=True)
        diff = pred - targets
        n = float(len(images))
        loss = 0.5 * float(np.mean(np.sum(diff * diff, axis=1)))
        dout = diff / n
        p = self.parameters
        grads = dict(
            w4=dout.T @ a3,
            b4=dout.sum(axis=0),
        )
        da3 = dout @ p["w4"]
        dz3 = da3 * (z3 > 0.0)
        grads["w3"] = dz3.T @ flat
        grads["b3"] = dz3.sum(axis=0)
        da2 = (dz3 @ p["w3"]).reshape(z2.shape)
        dz2 = da2 * (z2 > 0.0)
        dpool, grads["w2"], grads["b2"] = _conv2d_backward(dz2, p["w2"], c2)
        da1 = np.repeat(np.repeat(dpool, 3, axis=2), 3, axis=3) / 9.0
        dz1 = da1 * (z1 > 0.0)
        _, grads["w1"], grads["b1"] = _conv2d_backward(dz1, p["w1"], c1)
        for k, v in p.items():
            if k.startswith("w"):
                loss += 0.5 * weight_decay * float((v * v).sum())
                grads[k] += weight_decay * v
        return loss, grads


def train_heading_cnn(images: np.ndarray, angles_deg: np.ndarray, *, seed: int = 42,
                      epochs: int = 25, batch_size: int = 64, lr: float = 0.004,
                      weight_decay: float = 1e-4, model: TinyHeadingCNN | None = None):
    """使用 Adam + 余弦退火训练轻量朝向 CNN。"""
    rad = np.deg2rad(angles_deg.astype(np.float32))
    targets = np.stack([np.cos(rad), np.sin(rad)], axis=1).astype(np.float32)
    net = model if model is not None else TinyHeadingCNN.initialize(seed=seed)
    rng = np.random.default_rng(seed)
    m = {k: np.zeros_like(v) for k, v in net.parameters.items()}
    v = {k: np.zeros_like(val) for k, val in net.parameters.items()}
    step = 0
    started = time.perf_counter()
    history = []
    for epoch in range(epochs):
        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs))))
        order = rng.permutation(len(images))
        losses = []
        for off in range(0, len(order), batch_size):
            idx = order[off:off + batch_size]
            loss, grads = net.loss_and_gradients(images[idx], targets[idx], weight_decay=weight_decay)
            step += 1
            for k, g in grads.items():
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * (g * g)
                m_hat = m[k] / (1.0 - 0.9 ** step)
                v_hat = v[k] / (1.0 - 0.999 ** step)
                net.parameters[k] -= cur_lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            losses.append(loss)
        history.append(float(np.mean(losses)))
    return net, dict(epochs=epochs, steps=step, elapsed_s=round(time.perf_counter() - started, 2),
                     final_loss=history[-1] if history else None, params=net.parameter_count)


def export_openvino_model(model: TinyHeadingCNN, output_xml: Path | str = DEFAULT_MODEL_PATH) -> Path:
    """将权重导出为 OpenVINO IR (.xml + .bin)，运行期零训练框架依赖。"""
    import openvino as ov
    from openvino import opset13 as ops

    p = model.parameters
    inp = ops.parameter([1, 3, INPUT_SIZE, INPUT_SIZE], np.float32, name="image")
    x = ops.convolution(inp, ops.constant(p["w1"]), [2, 2], [0, 0], [0, 0], [1, 1])
    x = ops.relu(ops.add(x, ops.constant(p["b1"].reshape(1, -1, 1, 1))))
    x = ops.avg_pool(x, [3, 3], [0, 0], [0, 0], [3, 3], True, "floor", "explicit")
    x = ops.convolution(x, ops.constant(p["w2"]), [1, 1], [0, 0], [0, 0], [1, 1])
    x = ops.relu(ops.add(x, ops.constant(p["b2"].reshape(1, -1, 1, 1))))
    x = ops.reshape(x, ops.constant(np.array([1, -1], np.int64)), False)
    x = ops.relu(ops.add(ops.matmul(x, ops.constant(p["w3"]), False, True), ops.constant(p["b3"])))
    out = ops.add(ops.matmul(x, ops.constant(p["w4"]), False, True), ops.constant(p["b4"]))
    inp.output(0).get_tensor().set_names({"image"})
    out.output(0).get_tensor().set_names({"vec"})
    ov_model = ov.Model([out], [inp], name=model.architecture)
    out_path = Path(output_xml)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, str(out_path))
    return out_path


class HeadingCNNReader:
    """运行期 OpenVINO / ONNX 轻量朝向推理器（CPU 单帧 < 1 ms）。"""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH, *, min_norm: float = 0.72):
        self.model_path = Path(model_path)
        self.min_norm = float(min_norm)
        self._compiled = None
        self._request = None
        self._unavailable = False

    def _ensure_loaded(self) -> bool:
        if self._request is not None:
            return True
        if self._unavailable or not self.model_path.is_file():
            self._unavailable = True
            return False
        try:
            import openvino as ov
            core = ov.Core()
            model = core.read_model(str(self.model_path))
            cfg = {"INFERENCE_NUM_THREADS": 1, "NUM_STREAMS": "1", "PERFORMANCE_HINT": "LATENCY"}
            self._compiled = core.compile_model(model, "CPU", cfg)
            self._request = self._compiled.create_infer_request()
            # 预热一次
            self._request.infer({0: np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)})
            return True
        except Exception:
            self._unavailable = True
            return False

    def predict_patch(self, bgr_patch: np.ndarray) -> tuple[float | None, float]:
        """返回 (heading_deg or None, vector_norm)。"""
        if not self._ensure_loaded() or bgr_patch is None or bgr_patch.size == 0:
            return None, 0.0
        tensor = preprocess_patch(bgr_patch)
        res = self._request.infer({0: tensor})
        vec = np.asarray(next(iter(res.values())), dtype=np.float32).reshape(-1)
        if vec.size < 2 or not np.isfinite(vec[:2]).all():
            return None, 0.0
        c, s = float(vec[0]), float(vec[1])
        norm = math.hypot(c, s)
        if norm < self.min_norm:
            return None, norm
        heading = math.degrees(math.atan2(s, c)) % 360.0
        return heading, norm

    def read_frame(self, frame: np.ndarray):
        from .arrow import ArrowReading
        roi = crop_minimap(frame, CROP_HALF)
        if roi is None or roi.image.shape[:2] != (2 * CROP_HALF + 1, 2 * CROP_HALF + 1):
            return ArrowReading(None, reason="cnn_frame_invalid")
        heading, norm = self.predict_patch(roi.image)
        if heading is None:
            return ArrowReading(None, score=min(1.0, norm), reason="cnn_low_confidence")
        score = min(1.0, norm)
        sigma = max(3.5, 12.0 * (1.0 - score) + 3.0)
        return ArrowReading(heading, score=score, margin=score, raw_heading=heading,
                            sigma_deg=sigma, source="heading_cnn")


__all__ = [
    "ARCHITECTURE", "CROP_HALF", "DEFAULT_MODEL_PATH", "INPUT_SIZE",
    "HeadingCNNReader", "TinyHeadingCNN", "export_openvino_model",
    "preprocess_patch", "train_heading_cnn",
]
