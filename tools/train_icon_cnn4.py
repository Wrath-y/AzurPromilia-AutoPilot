"""4 分类小地图图标微型 CNN 训练脚本（egg / special_kibo / other_icon / background）。

用法示例：
  python tools/train_icon_cnn4.py --dataset datasets/icon_cnn4 --out models/icon_cnn4.npz

数据集目录结构（每类放 32×32 或任意尺寸裁剪 PNG/JPG/WEBP）：
  datasets/icon_cnn4/
    egg/
    special_kibo/
    other_icon/
    background/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.perception.icon_cnn4 import CLASSES_4, PATCH_SIZE, train_icon_cnn4


def _load_folder_dataset(dataset_dir: Path, *, max_per_class: int = 3000):
    images, labels = [], []
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    for cid, cname in enumerate(CLASSES_4):
        cdir = dataset_dir / cname
        if not cdir.is_dir():
            continue
        files = sorted(p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in exts)[:max_per_class]
        for f in files:
            raw = np.fromfile(str(f), dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            resized = cv2.resize(bgr, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            images.append(np.transpose(rgb, (2, 0, 1)))
            labels.append(cid)
    if not images:
        raise SystemExit(f"未在 {dataset_dir} 下找到任何有效样本，请按 {list(CLASSES_4)} 子目录放置截图。")
    return np.stack(images, axis=0).astype(np.float32), np.array(labels, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description="训练 4 分类小地图图标微型 CNN（奇波蛋 + 特殊奇波）")
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets" / "icon_cnn4")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "icon_cnn4.npz")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--seed", type=int, default=76)
    args = parser.parse_args()

    x, y = _load_folder_dataset(args.dataset)
    clf, metrics = train_icon_cnn4(
        x, y, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed
    )
    saved = clf.save(args.out)
    print(f"SAVED: {saved} ({saved.stat().st_size} bytes)")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
