"""全地形合成 + 真机困难样本混合训练脚本：玩家小地图箭头朝向微型 CNN。

用法示例：
  python tools/train_arrow_cnn.py --out models/arrow_cnn.npz --samples 12000 --epochs 30

设计要点：
- 从 assets/map/ 下全部游戏大地图随机裁切背景（黄土/绿草/森林/水域/雪地/城邦），
  并叠加随机色相与半透明 3D 渐变底，避免只在单一颜色地形上过拟合；
- 若存在 datasets/arrow_cnn/real/manifest.jsonl，自动混入真机困难样本微调并单独汇报真机误差。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.perception.arrow_cnn import ARROW_PATCH_SIZE, TinyArrowRegressor, angular_error_deg


def _load_basemaps(root: Path) -> list[np.ndarray]:
    maps = []
    for p in (root / "assets" / "map").rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and p.stat().st_size > 200_000:
            raw = np.fromfile(str(p), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is not None and min(img.shape[:2]) >= 512:
                maps.append(img)
    return maps


def _default_arrow_sprite(size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """生成标准白金轮廓箭头（0° 朝东），若提供了真实 arrow_sprite.png 则优先用真机模板。"""
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    alpha = np.zeros((size, size), dtype=np.float32)
    c = size / 2.0
    pts = np.array([
        [c + 9.5, c],
        [c - 6.5, c - 6.5],
        [c - 3.2, c],
        [c - 6.5, c + 6.5],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [pts], (245, 245, 250), cv2.LINE_AA)
    cv2.polylines(canvas, [pts], True, (60, 75, 90), 1, cv2.LINE_AA)
    cv2.fillPoly(alpha, [pts], 1.0, cv2.LINE_AA)
    return canvas, alpha


def _load_arrow_sprite(sprite_path: Path | None) -> tuple[np.ndarray, np.ndarray, float]:
    """返回 (sprite_bgr_32x32, sprite_alpha_32x32, base_heading_deg)。
    优先加载游戏真实箭头精灵 assets/map/arrow_sprite_bgr.png + arrow_sprite_alpha.png（朝北 = 270°）。
    """
    real_bgr = ROOT / "assets" / "map" / "arrow_sprite_bgr.png"
    real_alpha = ROOT / "assets" / "map" / "arrow_sprite_alpha.png"
    if real_bgr.is_file() and real_alpha.is_file():
        bgr = cv2.imdecode(np.fromfile(str(real_bgr), dtype=np.uint8), cv2.IMREAD_COLOR)
        alp = cv2.imdecode(np.fromfile(str(real_alpha), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if bgr is not None and alp is not None:
            # 1080p 缩放 0.46，36×36 -> 32×32 再乘 32/36
            scale = 0.46 * (ARROW_PATCH_SIZE / 36.0)
            nw = max(4, int(round(bgr.shape[1] * scale)))
            nh = max(4, int(round(bgr.shape[0] * scale)))
            sb = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            sa = cv2.resize(alp, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            canvas = np.zeros((ARROW_PATCH_SIZE, ARROW_PATCH_SIZE, 3), dtype=np.uint8)
            alpha = np.zeros((ARROW_PATCH_SIZE, ARROW_PATCH_SIZE), dtype=np.float32)
            y0 = (ARROW_PATCH_SIZE - nh) // 2
            x0 = (ARROW_PATCH_SIZE - nw) // 2
            canvas[y0:y0 + nh, x0:x0 + nw] = sb
            alpha[y0:y0 + nh, x0:x0 + nw] = sa
            return canvas, alpha, 90.0
    if sprite_path and sprite_path.is_file():
        raw = np.fromfile(str(sprite_path), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if img is not None:
            img = cv2.resize(img, (ARROW_PATCH_SIZE, ARROW_PATCH_SIZE), interpolation=cv2.INTER_AREA)
            if img.ndim == 3 and img.shape[2] == 4:
                return img[:, :, :3], (img[:, :, 3].astype(np.float32) / 255.0), 0.0
            gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
            return img[:, :, :3], (gray > 20).astype(np.float32), 0.0
    sb, sa = _default_arrow_sprite(ARROW_PATCH_SIZE)
    return sb, sa, 0.0


def _synthesize_batch(basemaps: list[np.ndarray], sprite_bgr: np.ndarray, sprite_alpha: np.ndarray,
                      count: int, seed: int, base_heading_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs = np.empty((count, 3, ARROW_PATCH_SIZE, ARROW_PATCH_SIZE), dtype=np.float32)
    ys = rng.uniform(0.0, 360.0, size=count).astype(np.float32)
    c = (ARROW_PATCH_SIZE - 1) / 2.0
    for i in range(count):
        if basemaps:
            m = basemaps[int(rng.integers(0, len(basemaps)))]
            mh, mw = m.shape[:2]
            x0 = int(rng.integers(0, mw - ARROW_PATCH_SIZE - 1))
            y0 = int(rng.integers(0, mh - ARROW_PATCH_SIZE - 1))
            bg = m[y0:y0 + ARROW_PATCH_SIZE, x0:x0 + ARROW_PATCH_SIZE].astype(np.float32)
        else:
            base_col = rng.uniform(30, 220, size=(1, 1, 3)).astype(np.float32)
            bg = np.clip(base_col + rng.normal(0, 18, (ARROW_PATCH_SIZE, ARROW_PATCH_SIZE, 3)), 0, 255).astype(np.float32)

        # 模拟半透明小地图透出的 3D 场景渐变色块与未来新地图色调
        if rng.random() < 0.7:
            tint = rng.uniform(25, 235, size=(1, 1, 3)).astype(np.float32)
            alpha_3d = float(rng.uniform(0.08, 0.28))
            bg = (1.0 - alpha_3d) * bg + alpha_3d * tint

        angle = float(ys[i])
        # APAP 世界航向约定：0°=东(+x), 90°=北(+y/图像上方), 180°=西, 270°=南，图像空间逆时针递增
        rot_ccw = angle - base_heading_deg
        jx, jy = float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))
        sc = float(rng.uniform(0.92, 1.08))
        M = cv2.getRotationMatrix2D((c, c), rot_ccw, sc)
        M[0, 2] += jx
        M[1, 2] += jy
        rot_bgr = cv2.warpAffine(sprite_bgr, M, (ARROW_PATCH_SIZE, ARROW_PATCH_SIZE),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        rot_a = cv2.warpAffine(sprite_alpha, M, (ARROW_PATCH_SIZE, ARROW_PATCH_SIZE),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None]
        comp = np.clip(bg * (1.0 - rot_a) + rot_bgr.astype(np.float32) * rot_a, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(comp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        xs[i] = np.transpose(rgb, (2, 0, 1))
    return xs, ys


def _load_real_samples(real_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    manifest = real_dir / "manifest.jsonl"
    if not manifest.is_file():
        return None
    xs, ys = [], []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        img_p = real_dir / rec["image"]
        if not img_p.is_file():
            continue
        raw = np.fromfile(str(img_p), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        resized = cv2.resize(bgr, (ARROW_PATCH_SIZE, ARROW_PATCH_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        xs.append(np.transpose(rgb, (2, 0, 1)))
        ys.append(float(rec["heading_deg"]) % 360.0)
    if not xs:
        return None
    return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.float32)


def train_arrow_model(x_tr, y_tr, x_val, y_val, *, epochs=30, batch_size=64, lr=3e-3, seed=76):
    rng = np.random.default_rng(seed)
    model = TinyArrowRegressor.initialize(seed=seed)
    params = model.parameters
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    step = 0
    best_mae = math.inf
    best_params = {k: val.copy() for k, val in params.items()}

    for ep in range(epochs):
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs - 1))))
        perm = rng.permutation(len(x_tr))
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            _, grads = model.loss_and_gradients(x_tr[idx], y_tr[idx], weight_decay=1e-4)
            step += 1
            for k in params:
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * (grads[k] * grads[k])
                mh = m[k] / (1.0 - 0.9 ** step)
                vh = v[k] / (1.0 - 0.999 ** step)
                params[k] -= cur_lr * mh / (np.sqrt(vh) + 1e-8)
        pred, _ = model.predict_angles(x_val)
        err = angular_error_deg(pred, y_val)
        mae = float(np.mean(err))
        if mae < best_mae:
            best_mae = mae
            best_params = {k: val.copy() for k, val in params.items()}

    for k in params:
        params[k] = best_params[k]
    pred, _ = model.predict_angles(x_val)
    err = angular_error_deg(pred, y_val)
    return model, {
        "val_mae_deg": round(float(np.mean(err)), 3),
        "val_p95_deg": round(float(np.percentile(err, 95)), 3),
        "val_max_deg": round(float(np.max(err)), 3),
        "params": model.parameter_count,
    }


def main():
    parser = argparse.ArgumentParser(description="训练全地形玩家箭头朝向微型 CNN")
    parser.add_argument("--sprite", type=Path, default=ROOT / "datasets" / "arrow_cnn" / "arrow_sprite.png")
    parser.add_argument("--real-dir", type=Path, default=ROOT / "datasets" / "arrow_cnn" / "real")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "arrow_cnn.npz")
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=76)
    args = parser.parse_args()

    basemaps = _load_basemaps(ROOT)
    sprite_bgr, sprite_alpha, base_heading = _load_arrow_sprite(args.sprite)
    xs, ys = _synthesize_batch(basemaps, sprite_bgr, sprite_alpha, args.samples, args.seed, base_heading)
    n_val = max(200, int(len(xs) * 0.1))
    x_tr, y_tr = xs[n_val:], ys[n_val:]
    x_val, y_val = xs[:n_val], ys[:n_val]

    real = _load_real_samples(args.real_dir)
    real_val = None
    if real is not None:
        rx, ry = real
        rng_r = np.random.default_rng(args.seed + 1)
        perm_r = rng_r.permutation(len(rx))
        rx, ry = rx[perm_r], ry[perm_r]
        r_val_n = max(1, int(len(rx) * 0.15)) if len(rx) >= 10 else 0
        if r_val_n:
            real_val = (rx[:r_val_n], ry[:r_val_n])
            rx_tr, ry_tr = rx[r_val_n:], ry[r_val_n:]
        else:
            rx_tr, ry_tr = rx, ry
        # 无损 90°/180°/270° 逆时针旋转增强：与 APAP 世界角（逆时针递增）完全一致
        aug_x = [rx_tr]
        aug_y = [ry_tr]
        for k in (1, 2, 3):
            aug_x.append(np.rot90(rx_tr, k=k, axes=(2, 3)).copy())
            aug_y.append((ry_tr + 90.0 * k) % 360.0)
        x_tr = np.concatenate([x_tr] + aug_x, axis=0)
        y_tr = np.concatenate([y_tr] + aug_y, axis=0)

    model, metrics = train_arrow_model(
        x_tr, y_tr,
        real_val[0] if real_val is not None else x_val,
        real_val[1] if real_val is not None else y_val,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed
    )
    syn_pred, _ = model.predict_angles(x_val)
    syn_err = angular_error_deg(syn_pred, y_val)
    metrics["syn_val_mae_deg"] = round(float(np.mean(syn_err)), 3)
    metrics["syn_val_p95_deg"] = round(float(np.percentile(syn_err, 95)), 3)
    if real_val is not None:
        r_pred, _ = model.predict_angles(real_val[0])
        r_err = angular_error_deg(r_pred, real_val[1])
        metrics["real_val_samples"] = int(len(real_val[0]))
        metrics["real_val_mae_deg"] = round(float(np.mean(r_err)), 3)
        metrics["real_val_p95_deg"] = round(float(np.percentile(r_err, 95)), 3)
        metrics["real_val_lt5_pct"] = round(float(np.mean(r_err < 5.0) * 100.0), 1)
        metrics["real_val_lt10_pct"] = round(float(np.mean(r_err < 10.0) * 100.0), 1)

    saved = model.save(args.out)
    print(f"SAVED: {saved} ({saved.stat().st_size} bytes)")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
