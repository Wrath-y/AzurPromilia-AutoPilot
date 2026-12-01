"""离线、CPU 白壳/金纹模板基线。分数是图像相似度，不是概率或世界坐标。"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .masks import binary_mask, require_bgr, resize_masked_pixels

BASELINE_VERSION = "shell-gold-ncc-v1"
MANIFEST_SCHEMA = "special-kibo-icon-baseline/v1"
SCORE_TYPE = "masked_ncc_color_min_v1"


@dataclass(frozen=True)
class IconTemplate:
    """anchor 是裁剪图中的像素中心坐标，绝非固定屏幕位置。

    supported_scales 必须由审核者显式声明。默认仅原始尺寸；缩放不会扩大
    支持范围。mask 包含完整内壳纹理；两个区域掩膜非空、互斥且在 mask 内。
    """

    label: str
    template_bgr: np.ndarray
    mask: np.ndarray
    anchor: tuple[float, float]
    white_mask: np.ndarray
    gold_mask: np.ndarray
    version: str = BASELINE_VERSION
    template_id: str = ""
    supported_scales: tuple[float, ...] = (1.0,)
    scale: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self):
        require_bgr(self.template_bgr)
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("模板必须有 label")
        if self.version != BASELINE_VERSION:
            raise ValueError(f"不支持模板版本: {self.version}")
        shape = self.template_bgr.shape[:2]
        arrays = [binary_mask(m, shape, name) for m, name in
                  ((self.mask, "mask"), (self.white_mask, "white_mask"), (self.gold_mask, "gold_mask"))]
        mask, white, gold = arrays
        if np.any((white > 0) & (gold > 0)) or np.any(((white > 0) | (gold > 0)) & (mask == 0)):
            raise ValueError("白壳/金纹必须互斥且位于 composite 内")
        if (len(self.anchor) != 2 or not all(math.isfinite(float(v)) for v in self.anchor)
                or not 0 <= float(self.anchor[0]) <= shape[1] - 1
                or not 0 <= float(self.anchor[1]) <= shape[0] - 1):
            raise ValueError("anchor 必须是模板内的局部像素坐标")
        if not mask[int(round(self.anchor[1])), int(round(self.anchor[0]))]:
            raise ValueError("anchor 必须位于保留的内壳中")
        # 白壳必须在金纹四面存在；不接受旧式仅金色掩膜。
        if np.count_nonzero(white) < 4 or np.count_nonzero(gold) < 4:
            raise ValueError("白壳和金纹各至少保留 4 像素")
        wy, wx = np.nonzero(white)
        gy, gx = np.nonzero(gold)
        if not (wx.min() < gx.min() and wx.max() > gx.max()
                and wy.min() < gy.min() and wy.max() > gy.max()):
            raise ValueError("金纹四周缺少白壳；可能裁掉了蛋的底部")
        if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            raise ValueError("模板外沿应有零权重边距，拒绝矩形背景模板")
        image = np.array(self.template_bgr, copy=True, order="C")
        image[mask == 0] = 0
        for region in (mask, white, gold):
            pixels = image[region > 0].astype(np.float64)
            energy = np.sum((pixels - pixels.mean(axis=0)) ** 2)
            if not math.isfinite(float(energy)) or energy <= 1e-6:
                raise ValueError("区域缺少空间纹理，不能定义归一化互相关")
        scales = tuple(float(s) for s in self.supported_scales)
        if (not scales or any(not math.isfinite(s) or s <= 0 for s in scales)
                or len(scales) != len(set(scales)) or 1.0 not in scales):
            raise ValueError("supported_scales 必须包含 1.0，且是唯一有限正数")
        if not math.isfinite(self.scale) or self.scale not in scales:
            raise ValueError("当前 scale 不在支持范围")
        for name, array in zip(("template_bgr", "mask", "white_mask", "gold_mask"), (image, *arrays)):
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        object.__setattr__(self, "anchor", tuple(float(v) for v in self.anchor))
        object.__setattr__(self, "supported_scales", scales)
        if not self.template_id:
            digest = hashlib.sha256()
            digest.update(json.dumps([self.label, self.version, shape, self.anchor, scales, self.scale]).encode())
            for array in (image, *arrays):
                digest.update(array.tobytes())
            object.__setattr__(self, "template_id", digest.hexdigest())


TemplateSpec = IconTemplate


@dataclass(frozen=True)
class MatchCalibration:
    """显式传入的实验门槛；本模块不内置生产阈值，不自动拟合参考遭遇帧。"""

    calibration_id: str
    min_score: float
    min_shell_score: float
    min_pattern_score: float

    def __post_init__(self):
        if not self.calibration_id.strip():
            raise ValueError("需注明 calibration_id / 证据来源")
        for value in (self.min_score, self.min_shell_score, self.min_pattern_score):
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError("三个门槛都必须显式在 (0, 1] 内")

    def accepts(self, candidate: dict) -> bool:
        if candidate.get("score_type") != SCORE_TYPE:
            return False
        try:
            return all(math.isfinite(float(candidate[key])) and float(candidate[key]) >= threshold
                       for key, threshold in (("score", self.min_score),
                                              ("shell_score", self.min_shell_score),
                                              ("pattern_score", self.min_pattern_score)))
        except (KeyError, TypeError, ValueError):
            return False


def resize_template(template: IconTemplate, scale: float) -> IconTemplate:
    """从原始模板一次性缩放；像素中心锚点用 (x+.5)*s-.5 变换。"""
    scale = float(scale)
    if not math.isfinite(scale) or scale not in template.supported_scales:
        raise ValueError(f"未审核的模板尺度: {scale}")
    if scale == template.scale:
        return template
    if template.scale != 1.0:
        raise ValueError("请从原始模板重采样，拒绝级联缩放")
    height, width = template.mask.shape
    size = (round(width * scale), round(height * scale))
    if min(size) < 3:
        raise ValueError("缩放后模板不足以保留结构")
    image, mask, white, gold = resize_masked_pixels(
        template.template_bgr, template.mask, template.white_mask, template.gold_mask, size,
    )
    ax = (template.anchor[0] + 0.5) * size[0] / width - 0.5
    ay = (template.anchor[1] + 0.5) * size[1] / height - 0.5
    return replace(template, template_bgr=image, mask=mask, white_mask=white, gold_mask=gold,
                   anchor=(ax, ay), scale=scale,
                   template_id=f"{template.template_id}@{scale:g}")


def _asset_bytes(root: Path, record: dict, role: str) -> bytes:
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise ValueError(f"素材记录缺少路径/哈希: {role}")
    relative = Path(record["path"])
    if relative.is_absolute() or ".." in relative.parts or relative.drive:
        raise ValueError("模型素材必须位于模型目录内")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("模型素材路径越界")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"素材 SHA256 不匹配: {role}")
    return data


def load_template(directory_or_manifest: str | Path) -> IconTemplate:
    """加载一个基线模板并校验清单列出的每一份素材，包括预览和参考裁剪。"""
    path = Path(directory_or_manifest)
    if path.is_dir():
        path /= "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("version") != BASELINE_VERSION:
        raise ValueError("不支持的图标基线清单版本")
    if manifest.get("score_type") != SCORE_TYPE:
        raise ValueError("清单分数定义不匹配")
    if manifest.get("coordinate_space") != "input_roi_pixels":
        raise ValueError("基线只接受输入 ROI 像素坐标")
    assets = manifest.get("assets")
    required = {"template", "mask", "white_mask", "gold_mask", "silhouette", "reviewed_foreground",
                "reference_crop", "template_rgba", "comparison"}
    if not isinstance(assets, dict) or not required.issubset(assets):
        raise ValueError("清单必须包含白壳、金纹、组合掩膜及审核素材")
    blobs = {role: _asset_bytes(path.parent, record, role) for role, record in assets.items()}

    def decode(role, flags):
        image = cv2.imdecode(np.frombuffer(blobs[role], np.uint8), flags)
        if image is None:
            raise ValueError(f"素材无法解码: {role}")
        return image

    image = decode("template", cv2.IMREAD_UNCHANGED)
    masks = [decode(role, cv2.IMREAD_UNCHANGED) for role in ("mask", "white_mask", "gold_mask")]
    rgba = decode("template_rgba", cv2.IMREAD_UNCHANGED)
    if (rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.shape[:2] != image.shape[:2]
            or not np.array_equal(rgba[:, :, 3], masks[0])
            or not np.array_equal(rgba[:, :, :3], image)):
        raise ValueError("透明模板与独立图像/掩膜不一致")
    source = manifest.get("source", {})
    if source.get("reference_status") != "stable-shell":
        raise ValueError("模板来源未审核为完整稳定白壳")
    spec = IconTemplate(
        label=manifest["label"], template_bgr=image, mask=masks[0], anchor=tuple(manifest["anchor"]),
        white_mask=masks[1], gold_mask=masks[2], version=manifest["version"],
        supported_scales=tuple(manifest["supported_scales"]), metadata=manifest,
    )
    if spec.template_id != manifest.get("template_id"):
        raise ValueError("模板内容与 template_id 不匹配")
    return spec


def _region_response(image: np.ndarray, template: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # 全图逐位置 masked NCC；色差项保留亮白壳/金纹的相对颜色，不把纯金纹当蛋。
    with np.errstate(invalid="ignore", divide="ignore"):
        ncc = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED, mask=mask)
        squared = cv2.matchTemplate(image, template, cv2.TM_SQDIFF, mask=mask)
    valid = np.isfinite(ncc) & np.isfinite(squared)
    error = np.sqrt(np.maximum(0, squared) / (3 * np.count_nonzero(mask)))
    similarity = np.clip(ncc, 0, 1) * np.clip(1 - error, 0, 1)
    return np.where(valid, similarity, -1).astype(np.float32)


def match_candidates(
    image: np.ndarray, templates: Iterable[IconTemplate], *, max_candidates: int = 16,
    calibration: MatchCalibration | None = None,
) -> list[dict]:
    """在调用方传入的完整归一化小地图 ROI 上搜索；不裁固定屏幕坐标。

    bbox 是模板裁剪区域 [x,y,w,h]，center = 左上角 + 局部 anchor。
    未提供 calibration 时返回排序候选，绝不承诺已检测/确认。三个区域中最弱
    的相似度决定 score；非有限/退化区域不能成为有效候选。输入不被修改。
    """
    require_bgr(image)
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 0:
        raise ValueError("max_candidates 必须是非负整数")
    if max_candidates == 0:
        return []
    query = np.ascontiguousarray(image, dtype=np.float32) / np.float32(255)
    candidates = []
    for spec in templates:
        if not isinstance(spec, IconTemplate):
            raise TypeError("templates 必须包含 IconTemplate")
        th, tw = spec.mask.shape
        if th > image.shape[0] or tw > image.shape[1]:
            continue
        template = spec.template_bgr.astype(np.float32) / np.float32(255)
        shell = _region_response(query, template, spec.white_mask)
        pattern = _region_response(query, template, spec.gold_mask)
        composite = _region_response(query, template, spec.mask)
        response = np.minimum(np.minimum(shell, pattern), composite)
        if calibration is not None:
            keep = ((response >= calibration.min_score) & (shell >= calibration.min_shell_score)
                    & (pattern >= calibration.min_pattern_score))
            response[~keep] = -1
        bx, by, bw, bh = cv2.boundingRect(spec.mask)
        del bx, by
        radius = max(1, min(bw, bh) // 2)
        for _ in range(max_candidates):
            _, best, _, location = cv2.minMaxLoc(response)
            if best < 0 or not math.isfinite(best):
                break
            x, y = location
            candidates.append({
                "label": spec.label, "center": [x + spec.anchor[0], y + spec.anchor[1]],
                "bbox": [x, y, tw, th], "score": float(best), "score_type": SCORE_TYPE,
                "shell_score": float(shell[y, x]), "pattern_score": float(pattern[y, x]),
                "composite_score": float(composite[y, x]),
                "method": "masked_two_region_ncc", "template_id": spec.template_id,
                "status": "candidate", "coordinate_space": "input_roi_pixels",
                "calibration_id": calibration.calibration_id if calibration else None,
                "scale": spec.scale,
            })
            cv2.circle(response, location, radius, -1.0, -1)
    candidates.sort(key=lambda item: (-item["score"], item["label"], item["center"][1], item["center"][0]))
    selected = []
    for candidate in candidates:
        # 多个参考模板的同一标签峰去重；不同标签保留，交给时间确认器报告冲突。
        if any(candidate["label"] == other["label"] and _overlap(candidate["bbox"], other["bbox"]) > 0.5
               for other in selected):
            continue
        selected.append(candidate)
        if len(selected) == max_candidates:
            break
    return selected


def _overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    return intersection / max(1, aw * ah + bw * bh - intersection)


class LegacyIconBaseline:
    """现有 CPU 图像函数的惰性离线适配；不会实例化任务、日志或输入服务。

    detect 的 frame 是调用方显式提供的完整 BGR 帧。旧函数自身仍带历史
    屏幕几何，输出明确标为 input_frame_pixels / legacy；不能替代新模板基线。
    """

    def __init__(self, resource_root: str | Path):
        self.resource_root = Path(resource_root)
        self._functions = None
        self._actual = None
        self._load_errors: list[dict] = []

    def _load(self):
        if self._functions is not None:
            return
        self._functions = {}
        try:
            from src.image import minimap_special_icon as legacy
            # 蛋只调用纯结构函数：旧 detect_egg_minimap 会隐式加载全局素材，且
            # 模板命中填入的 120/45 是合成面积，不能当成实测面积或置信度。
            self._functions = {
                "detect_special_minimap": legacy.detect_special_minimap,
                "detect_world_marker": legacy.detect_world_marker,
                "_egg_shells": legacy._egg_shells,
                "_puzzle_rabbits": legacy._puzzle_rabbits,
                "minimap_icon_geometry": legacy.minimap_icon_geometry,
            }
        except Exception as exc:
            self._load_errors.append({"source": "src.image.minimap_special_icon", "error": f"{type(exc).__name__}: {exc}"})
        try:
            from src.image.actual_special_kibo import ActualSpecialKiboDetector
            self._actual = ActualSpecialKiboDetector(
                self.resource_root / "assets" / "map" / "special_kibo_core8_source.png")
        except Exception as exc:
            self._load_errors.append({"source": "ActualSpecialKiboDetector", "error": f"{type(exc).__name__}: {exc}"})

    def detect(self, frame: np.ndarray) -> dict:
        require_bgr(frame)
        self._load()
        detections: list[dict] = []
        errors = list(self._load_errors)
        sources = []

        def emit(label, source, center, *, bbox=None, evidence=None, raw_score=None, score_type="not_reported"):
            detections.append({
                "label": label, "center": [float(v) for v in center],
                "bbox": list(bbox) if bbox is not None else None,
                "score": float(raw_score) if raw_score is not None else None,
                "score_type": score_type, "shell_score": None, "pattern_score": None,
                "method": "legacy_cpu", "source": source, "template_id": None,
                "status": "candidate", "coordinate_space": "input_frame_pixels",
                "raw_evidence": evidence or {},
            })

        def invoke(name, fn, convert):
            try:
                results = fn()
                for row in results:
                    convert(row)
                sources.append({"source": name, "status": "ok", "count": len(results)})
            except Exception as exc:
                errors.append({"source": name, "error": f"{type(exc).__name__}: {exc}"})
                sources.append({"source": name, "status": "error"})

        if self._actual is not None:
            invoke("ActualSpecialKiboDetector", lambda: self._actual.detect(frame, world_visible=True),
                   lambda r: emit("special", "ActualSpecialKiboDetector", r.center, bbox=r.bbox,
                                  raw_score=r.confidence, score_type="legacy_layout_heuristic"))
        f = self._functions
        if f:
            invoke("detect_special_minimap", lambda: f["detect_special_minimap"](frame),
                   lambda r: emit("special", "detect_special_minimap", r.center,
                                  evidence={"mode": r.mode}, raw_score=r.confidence,
                                  score_type="legacy_area_heuristic"))
            invoke("detect_world_marker", lambda: f["detect_world_marker"](frame),
                   lambda r: emit("special", "detect_world_marker", r[0],
                                  evidence={"pad_area_pixels": int(r[1])}))
            height, width = frame.shape[:2]
            scale = height / 1080.0
            (cx, cy), radius = f["minimap_icon_geometry"](width, height)
            padding = 20 * scale
            x0, y0 = max(0, math.floor(cx - radius - padding)), max(0, math.floor(cy - radius - padding))
            x1, y1 = min(width, math.ceil(cx + radius + padding)), min(height, math.ceil(cy + radius + padding))
            crop = frame[y0:y1, x0:x1]
            if crop.size:
                invoke("_egg_shells", lambda: f["_egg_shells"](crop, scale),
                       lambda r: emit("egg", "_egg_shells", (r[0][0] + x0, r[0][1] + y0),
                                      bbox=(r[3][0] + x0, r[3][1] + y0, r[3][2], r[3][3]),
                                      evidence={"white_area_pixels": int(r[1]), "gold_area_pixels": int(r[2]),
                                                "area_origin": "measured_connected_components"}))
                invoke("_puzzle_rabbits", lambda: f["_puzzle_rabbits"](crop, scale),
                       lambda r: emit("puzzle", "_puzzle_rabbits", (r[0][0] + x0, r[0][1] + y0),
                                      bbox=(r[1][0] + x0, r[1][1] + y0, r[1][2], r[1][3])))
        return {"detections": detections, "labels": sorted({d["label"] for d in detections}),
                "sources": sources, "errors": errors, "status": "candidate_only",
                "coordinate_space": "input_frame_pixels"}
