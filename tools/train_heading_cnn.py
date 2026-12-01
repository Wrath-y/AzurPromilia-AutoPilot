"""轻量朝向 CNN 训练与实机微调工具（纯 NumPy + OpenVINO 导出）。

用法：
1) 合成预训练（利用本地箭头精灵 + 多地形背景 + 半透明视野扇形 + 黄色同色遮挡增强）：
   python tools/train_heading_cnn.py --pretrain
2) 结合实机采集目录微调（目录下放 PNG 裁图 + labels.csv[filename,angle_deg]）：
   python tools/train_heading_cnn.py --pretrain --real-dir data/heading_samples
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.autopilot.arrow import ArrowReader
from src.autopilot.heading_cnn import (
    CROP_HALF,
    DEFAULT_MODEL_PATH,
    INPUT_SIZE,
    HeadingCNNReader,
    export_openvino_model,
    preprocess_patch,
    train_heading_cnn,
)


def _make_bg(rng: np.random.Generator, side: int, mode: str) -> np.ndarray:
    """生成草地/黄岛/黄土路/水面/阴影/混合边界等多样地形底图。"""
    if mode == "grass":
        base = np.array([rng.uniform(55, 95), rng.uniform(125, 165), rng.uniform(85, 125)], np.float32)
    elif mode == "yellow_island":
        base = np.array([rng.uniform(45, 90), rng.uniform(150, 195), rng.uniform(175, 225)], np.float32)
    elif mode == "yellow_road":
        base = np.array([rng.uniform(75, 120), rng.uniform(160, 200), rng.uniform(185, 230)], np.float32)
    elif mode == "water":
        base = np.array([rng.uniform(155, 210), rng.uniform(120, 165), rng.uniform(60, 105)], np.float32)
    else:  # shadow / dark rock
        base = np.array([rng.uniform(45, 85), rng.uniform(55, 95), rng.uniform(55, 95)], np.float32)
    bg = np.broadcast_to(base, (side, side, 3)).copy()
    # 低频光照渐变 + 道路/地形分割线模拟半透明小地图实景干扰
    yy, xx = np.mgrid[:side, :side].astype(np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    grad = ((xx - side / 2.0) * math.cos(ang) + (yy - side / 2.0) * math.sin(ang)) / side
    bg += grad[..., None] * rng.uniform(-35.0, 35.0)
    if rng.random() < 0.45:
        edge_pos = rng.uniform(-side * 0.25, side * 0.25)
        mask = ((xx - side / 2.0) * math.cos(ang + 1.2) + (yy - side / 2.0) * math.sin(ang + 1.2)) > edge_pos
        delta = rng.uniform(-40.0, 40.0, size=(3,)).astype(np.float32)
        bg[mask] += delta
    noise = rng.normal(0.0, rng.uniform(2.0, 7.0), size=(side, side, 3)).astype(np.float32)
    return np.clip(bg + noise, 0.0, 255.0)


def _synthesize_dataset(reader: ArrowReader, count: int, *, seed: int = 42):
    rng = np.random.default_rng(seed)
    side = 2 * CROP_HALF + 1
    cx, cy = CROP_HALF + 0.5, float(CROP_HALF)
    yy, xx = np.mgrid[:side, :side].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    dist = np.hypot(dx, dy)
    ang_map = np.degrees(np.arctan2(-dy, dx)) % 360.0
    modes = ("grass", "yellow_island", "yellow_road", "water", "shadow")
    probs = (0.25, 0.30, 0.25, 0.10, 0.10)  # 加重黄岛/黄土路样本权重

    images = np.empty((count, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    angles = np.empty((count,), dtype=np.float32)
    mode_tags = []

    for i in range(count):
        deg = float(rng.uniform(0.0, 360.0))
        mode = str(rng.choice(modes, p=probs))
        bg = _make_bg(rng, side, mode)

        # 叠加半透明亮白视野扇形（带强度与宽度随机扰动，偶尔弱化以保持纯箭头泛化）
        if rng.random() < 0.90:
            half_w = rng.uniform(28.0, 40.0)
            cone_alpha = rng.uniform(0.18, 0.42)
            diff = np.abs(((ang_map - deg + 180.0) % 360.0) - 180.0)
            radial = np.clip((dist - 10.0) / 5.0, 0.0, 1.0) * np.clip((33.0 - dist) / 7.0, 0.0, 1.0)
            angular = np.where(diff <= half_w, np.cos(np.radians(diff * (90.0 / half_w))), 0.0)
            w = (radial * angular * cone_alpha)[..., None]
            bg = bg * (1.0 - w) + 255.0 * w

        # 叠加真实精灵箭头（带轻微中心抖动与透明度变化，模拟半透明小地图）
        jx, jy = float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))
        col, al = reader.render(deg, 0.46, dx=jx, dy=jy, side=side, return_alpha=True)
        al = np.clip(al * rng.uniform(0.70, 1.0), 0.0, 1.0)
        # 在部分黄岛/黄土路样本上压低箭头对比度，迫使网络同时学会利用暗描边和视野扇形
        if mode in ("yellow_island", "yellow_road") and rng.random() < 0.35:
            al *= rng.uniform(0.45, 0.75)
        img = np.clip(col * (al[..., None] / np.maximum(al[..., None], 1e-6)) * al[..., None]
                      + bg * (1.0 - al[..., None]), 0.0, 255.0).astype(np.uint8)
        # 轻度模糊模拟低分辨率/抗锯齿
        if rng.random() < 0.30:
            img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.8))

        images[i] = preprocess_patch(img)[0]
        angles[i] = deg
        mode_tags.append(mode)
    return images, angles, mode_tags


def _load_real_samples(real_dir: Path):
    csv_path = real_dir / "labels.csv"
    if not csv_path.is_file():
        return None, None
    imgs, angs = [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = real_dir / row["filename"]
            data = np.fromfile(str(p), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            if img is None:
                continue
            imgs.append(preprocess_patch(img)[0])
            angs.append(float(row["angle_deg"]) % 360.0)
    if not imgs:
        return None, None
    return np.stack(imgs, axis=0), np.asarray(angs, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain", action="store_true", help="使用合成多地形数据预训练")
    parser.add_argument("--samples", type=int, default=3600, help="合成训练样本数")
    parser.add_argument("--val-samples", type=int, default=600, help="合成验证样本数")
    parser.add_argument("--epochs", type=int, default=28, help="训练轮数")
    parser.add_argument("--real-dir", type=str, default="", help="可选：实机样本目录（含 labels.csv）")
    parser.add_argument("--out", type=str, default=str(DEFAULT_MODEL_PATH), help="OpenVINO IR 输出路径 (.xml)")
    args = parser.parse_args()

    reader = ArrowReader()
    x_train, y_train, _ = _synthesize_dataset(reader, args.samples, seed=42)
    x_val, y_val, val_modes = _synthesize_dataset(reader, args.val_samples, seed=1024)

    if args.real_dir:
        rx, ry = _load_real_samples(Path(args.real_dir))
        if rx is not None:
            # 实机样本按 3x 权重混入训练集
            x_train = np.concatenate([x_train, rx, rx, rx], axis=0)
            y_train = np.concatenate([y_train, ry, ry, ry], axis=0)
            print(f"[real] merged {len(rx)} real samples (x3)")

    net, stats = train_heading_cnn(x_train, y_train, epochs=args.epochs, batch_size=64, lr=0.004)
    print(f"[train] {stats}")

    out_path = export_openvino_model(net, args.out)
    print(f"[export] saved OpenVINO IR -> {out_path}")

    # 使用 OpenVINO 推理器实测精度与延迟
    ov_reader = HeadingCNNReader(out_path, min_norm=0.50)
    assert ov_reader._ensure_loaded(), "OpenVINO 模型加载失败"
    t0 = time.perf_counter()
    preds = net.forward(x_val)
    pred_deg = np.degrees(np.arctan2(preds[:, 1], preds[:, 0])) % 360.0
    norms = np.hypot(preds[:, 0], preds[:, 1])
    errs = np.abs(((pred_deg - y_val + 180.0) % 360.0) - 180.0)
    yellow_mask = np.array([m in ("yellow_island", "yellow_road") for m in val_modes])

    # 单帧 OpenVINO 基准延迟（100 帧）
    dummy = np.zeros((65, 65, 3), dtype=np.uint8)
    t_ov = time.perf_counter()
    for _ in range(100):
        ov_reader.predict_patch(dummy)
    ms_per_frame = (time.perf_counter() - t_ov) * 1000.0 / 100.0

    print(f"[val-all] mean={errs.mean():.2f}deg p50={np.median(errs):.2f}deg p90={np.percentile(errs, 90):.2f}deg norm_mean={norms.mean():.3f}")
    print(f"[val-yellow] mean={errs[yellow_mask].mean():.2f}deg p50={np.median(errs[yellow_mask]):.2f}deg p90={np.percentile(errs[yellow_mask], 90):.2f}deg")
    print(f"[openvino-cpu] {ms_per_frame:.3f} ms/frame")


if __name__ == "__main__":
    main()
