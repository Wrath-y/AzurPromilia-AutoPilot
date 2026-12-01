"""从显式参考帧、完整 ROI 和人工轮廓准备独立白壳/金纹模板；不截图、不训练。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.perception.icons.baseline import (  # noqa: E402
    BASELINE_VERSION, MANIFEST_SCHEMA, SCORE_TYPE, IconTemplate, resize_template,
)
from src.perception.icons.masks import (  # noqa: E402
    MaskPolicy, binary_mask, derive_shell_masks, require_bgr,
)

def _decode(path: Path, flags: int) -> tuple[np.ndarray, bytes]:
    data = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    if image is None:
        raise ValueError(f"无法解码图像: {path}")
    return image, data


def _png(image: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG 编码失败")
    return data.tobytes()


def _comparison(crop, masks, template):
    # 所有面板展示完整裁剪区；绿色为壳，橙色为金纹，红线为人工外界。
    outline = crop.copy()
    contours, _ = cv2.findContours(masks.reviewed_foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outline, contours, -1, (60, 60, 255), 1)
    regions = np.zeros_like(crop)
    regions[masks.mask > 0] = (70, 70, 70)
    regions[masks.white_mask > 0] = (120, 240, 180)
    regions[masks.gold_mask > 0] = (20, 170, 255)
    yy, xx = np.indices(crop.shape[:2])
    checker = np.where(((xx // 3 + yy // 3) % 2)[:, :, None], 150, 95).astype(np.uint8)
    checker = np.repeat(checker, 3, axis=2)
    checker[masks.mask > 0] = template[masks.mask > 0]
    panels = []
    for name, panel in zip(("reference", "reviewed outline", "white / gold", "retained texture"),
                           (crop, outline, regions, checker)):
        panel = cv2.resize(panel, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        panel = cv2.copyMakeBorder(panel, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(32, 32, 32))
        cv2.putText(panel, name, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
        panels.append(panel)
    return np.concatenate(panels, axis=1)


def prepare_template(
    frame_path: str | Path, roi: Sequence[int], center: Sequence[float], output: str | Path, *,
    outline: Sequence[Sequence[float]] | None = None, foreground_mask_path: str | Path | None = None,
    label: str = "egg", encounter_id: str, frame_sequence: int, reference_status: str,
    supported_scales: Sequence[float] = (1.0,), policy: MaskPolicy | None = None,
) -> Path:
    """仅写新目录，成功后返回 manifest.json；anchor = center - roi.xy。

    roi 是输入帧的半开 [x0,y0,x1,y1]。outline/foreground_mask 则是模板局部
    坐标/尺寸。人工状态不明或证据不足的帧不能生成模板。此函数不会
    校准匹配阈值，也不会把同一遭遇的多帧视为独立评测集。
    """
    frame_path, output = Path(frame_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("输出目录已存在；模板准备只允许写全新的目录")
    if (not isinstance(encounter_id, str) or not encounter_id.strip()
            or isinstance(frame_sequence, bool) or not isinstance(frame_sequence, int) or frame_sequence < 1):
        raise ValueError("必须显式提供 encounter_id 与正整数 frame_sequence")
    if reference_status != "stable-shell":
        raise ValueError("只接受人工确认有完整稳定白壳的参考帧，光晕/不明帧不能作模板")
    named_sequence = re.fullmatch(r"frame-(\d+)", frame_path.stem)
    if named_sequence and int(named_sequence.group(1)) != frame_sequence:
        raise ValueError("frame_sequence 与源文件序号不一致")
    if output.is_relative_to(ROOT):
        relative_parts = output.relative_to(ROOT).parts
        if relative_parts and relative_parts[0] in {"assets", "configs", "checkpoints", "logs", "cache", "special_kibo_outputs", ".git"}:
            raise ValueError("基线输出不能写入生产素材、配置或历史数据目录")
    frame, frame_bytes = _decode(frame_path, cv2.IMREAD_UNCHANGED)
    require_bgr(frame)
    if len(roi) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in roi):
        raise ValueError("roi 必须为整数半开 [x0,y0,x1,y1]")
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= frame.shape[1] and 0 <= y0 < y1 <= frame.shape[0]):
        raise ValueError("roi 超出输入帧；拒绝静默裁掉蛋壳底部")
    if len(center) != 2:
        raise ValueError("center 必须为输入帧像素 (x,y)")
    anchor = (float(center[0]) - x0, float(center[1]) - y0)
    crop = frame[y0:y1, x0:x1].copy()
    foreground = None
    extra_assets = {}
    if foreground_mask_path is not None:
        foreground, original_mask_bytes = _decode(Path(foreground_mask_path), cv2.IMREAD_UNCHANGED)
        foreground = binary_mask(foreground, crop.shape[:2], "foreground_mask")
        extra_assets["source_foreground_mask"] = original_mask_bytes
    actual_policy = policy or MaskPolicy()
    masks = derive_shell_masks(crop, seed=anchor, outline=outline, foreground_mask=foreground, policy=actual_policy)
    spec = IconTemplate(label, crop, masks.mask, anchor, masks.white_mask, masks.gold_mask,
                        supported_scales=tuple(supported_scales))
    # 声明的每个尺度都必须仍能保留白壳和金纹；不静默放大到邻近尺寸。
    for scale in spec.supported_scales:
        resize_template(spec, scale)
    rgba = np.dstack((spec.template_bgr, spec.mask))
    images = {
        "template": spec.template_bgr, "mask": spec.mask, "white_mask": spec.white_mask,
        "gold_mask": spec.gold_mask, "silhouette": masks.silhouette,
        "reviewed_foreground": masks.reviewed_foreground, "reference_crop": crop,
        "template_rgba": rgba, "comparison": _comparison(crop, masks, spec.template_bgr),
    }
    blobs = {role: _png(image) for role, image in images.items()}
    # 原始手工掩膜按其原始字节保存，并与生成素材一并校验。
    blobs.update(extra_assets)
    assets = {role: {"path": f"{role}.png", "sha256": hashlib.sha256(data).hexdigest()}
              for role, data in blobs.items()}
    manifest = {
        "schema": MANIFEST_SCHEMA, "version": BASELINE_VERSION, "template_id": spec.template_id,
        "label": spec.label, "anchor": list(spec.anchor), "crop_size": [crop.shape[1], crop.shape[0]],
        "coordinate_space": "input_roi_pixels", "supported_scales": list(spec.supported_scales),
        "score_type": SCORE_TYPE, "status": "offline_candidate_baseline",
        "calibration": None, "assets": assets,
        "mask_policy": asdict(actual_policy), "reviewed_outline": outline,
        "source": {"path": str(frame_path), "sha256": hashlib.sha256(frame_bytes).hexdigest(),
                   "frame_size": [frame.shape[1], frame.shape[0]], "roi_xyxy": list(roi),
                   "center_xy": list(center), "encounter_id": encounter_id,
                   "frame_sequence": frame_sequence, "reference_status": reference_status,
                   "independent_encounters": 1},
        "comparison_panels": ["reference", "reviewed_outline", "white_green_gold_orange", "retained_texture"],
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    output.mkdir(parents=True, exist_ok=False)
    for role, data in blobs.items():
        with (output / assets[role]["path"]).open("xb") as stream:
            stream.write(data)
    # 清单最后落盘，未完成的目录不可作为有效模型加载。
    manifest_path = output / "manifest.json"
    with manifest_path.open("xb") as stream:
        stream.write(manifest_bytes)
    return manifest_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=Path, required=True, help="显式已保存 BGR 帧路径")
    parser.add_argument("--roi", type=int, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--center", type=float, nargs=2, required=True, metavar=("X", "Y"))
    geometry = parser.add_mutually_exclusive_group(required=True)
    geometry.add_argument("--outline", help="人工模板局部轮廓 JSON，如 [[x,y],...]")
    geometry.add_argument("--foreground-mask", type=Path, help="人工模板局部二值 PNG，与 ROI 同大小")
    parser.add_argument("--output", type=Path, required=True, help="必须不存在的新基线目录")
    parser.add_argument("--label", default="egg")
    parser.add_argument("--encounter-id", required=True)
    parser.add_argument("--frame-sequence", type=int, required=True)
    parser.add_argument("--reference-status", choices=("stable-shell", "insufficient", "uncertain", "glare"), required=True)
    parser.add_argument("--supported-scales", type=float, nargs="+", default=[1.0])
    parser.add_argument("--mask-policy", help="显式覆盖参考分割参数的 JSON 对象；不是检测阈值")
    args = parser.parse_args(argv)
    try:
        path = prepare_template(
            args.frame, args.roi, args.center, args.output,
            outline=json.loads(args.outline) if args.outline else None,
            foreground_mask_path=args.foreground_mask, label=args.label,
            encounter_id=args.encounter_id, frame_sequence=args.frame_sequence,
            reference_status=args.reference_status, supported_scales=args.supported_scales,
            policy=MaskPolicy(**json.loads(args.mask_policy)) if args.mask_policy else None,
        )
    except (OSError, ValueError, TypeError, cv2.error) as exc:
        parser.exit(2, f"模板准备失败: {exc}\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
