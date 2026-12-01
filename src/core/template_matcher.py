"""模板匹配与标注特征查询。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.file_util import read_json_file
from src.core.geometry import Box
from src.core.logger import Logger
from src.image.detection_assets import read_image

logger = Logger.get_logger(__name__)


class TemplateMatcher:
    """基于 OpenCV 的模板匹配器，支持 COCO 标注与直接图片加载。"""

    def __init__(self, assets_dir: str = "assets"):
        self.assets_dir = Path(assets_dir)
        self._templates: dict[str, list[dict[str, Any]]] = {}
        self._image_cache: dict[str, np.ndarray] = {}
        self._load_coco_annotations()

    def _load_coco_annotations(self):
        coco_path = self.assets_dir / "coco_annotations.json"
        if not coco_path.exists():
            return
        data = read_json_file(str(coco_path), default={})
        if not data:
            return

        # 映射 category_id -> name
        categories = {c["id"]: c["name"] for c in data.get("categories", [])}
        # 映射 image_id -> file_name
        images = {img["id"]: img["file_name"] for img in data.get("images", [])}

        for ann in data.get("annotations", []):
            cat_id = ann.get("category_id")
            name = categories.get(cat_id)
            if not name:
                continue
            img_id = ann.get("image_id")
            rel_file = images.get(img_id)
            if not rel_file:
                continue
            bbox = ann.get("bbox", [])
            if len(bbox) != 4:
                continue
            x, y, w, h = bbox
            # template_bbox 是文件内裁剪区（小图模板）；缺省时回退旧格式，
            # 用 bbox 同时作为裁剪区与屏幕锚点。
            template_bbox = ann.get('template_bbox')
            if template_bbox is None:
                file_bbox = (int(x), int(y), int(w), int(h))
            else:
                if (not isinstance(template_bbox, (list, tuple)) or len(template_bbox) != 4
                        or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in template_bbox)):
                    continue
                file_bbox = tuple(template_bbox)
            if name not in self._templates:
                self._templates[name] = []
            self._templates[name].append({
                "file": rel_file,
                "bbox": file_bbox,
                "coco_pos": (int(x), int(y), int(w), int(h)),
            })

    def _get_template_image(self, tpl_info: dict[str, Any]) -> np.ndarray | None:
        rel_file = tpl_info["file"]
        cache_key = f"{rel_file}_{tpl_info['bbox']}"
        if cache_key in self._image_cache:
            return self._image_cache[cache_key]

        img_path = self.assets_dir / rel_file
        if not img_path.exists():
            return None

        full_img = read_image(img_path)
        if full_img is None:
            return None

        x, y, w, h = tpl_info["bbox"]
        if x + w > full_img.shape[1] or y + h > full_img.shape[0]:
            return None
        cropped = full_img[y:y + h, x:x + w]
        if cropped.shape[:2] != (h, w):
            return None
        self._image_cache[cache_key] = cropped
        return cropped

    def get_template(self, name: str) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
        """获取命名特征的首选模板图像与标注坐标。"""
        # 1. 尝试 COCO
        items = self._templates.get(name)
        if items:
            for item in items:
                img = self._get_template_image(item)
                if img is not None and img.size > 0:
                    return img, item["coco_pos"]

        # 2. 尝试 assets/{name}.png 或 assets/images/{name}.png
        for candidate in (
            self.assets_dir / f"{name}.png",
            self.assets_dir / "images" / f"{name}.png",
        ):
            if candidate.exists():
                cache_key = str(candidate)
                if cache_key in self._image_cache:
                    return self._image_cache[cache_key], None
                img = read_image(candidate)
                if img is not None:
                    self._image_cache[cache_key] = img
                    return img, None

        return None, None

    def find_feature(
        self,
        frame: np.ndarray,
        feature_name: str | list[str] | tuple[str, ...],
        threshold: float = 0.7,
        box: Box | tuple[int, int, int, int] | None = None,
        horizontal_variance: float = 0.05,
        vertical_variance: float = 0.05,
        use_gray_scale: bool = False,
        limit: int = 0,
        match_method: int = cv2.TM_CCOEFF_NORMED,
    ) -> list[Box]:
        """按名称查找所有符合阈值的特征位置。"""
        if frame is None or frame.size == 0:
            return []
        if isinstance(feature_name, (list, tuple)):
            matches = []
            for name in feature_name:
                # 每个模板保留最多 limit 个已排名候选，再施加全局限额。
                matches.extend(self.find_feature(
                    frame=frame, feature_name=name, threshold=threshold, box=box,
                    horizontal_variance=horizontal_variance,
                    vertical_variance=vertical_variance, use_gray_scale=use_gray_scale,
                    limit=limit, match_method=match_method,
                ))
            matches.sort(key=lambda candidate: candidate.confidence, reverse=True)
            return matches[:limit] if limit > 0 else matches

        tpl, coco_pos = self.get_template(feature_name)
        if tpl is None or tpl.size == 0:
            return []

        th, tw = tpl.shape[:2]
        fh, fw = frame.shape[:2]
        if th > fh or tw > fw:
            return []

        # 确定搜索区域
        search_box = None
        if box is not None:
            if isinstance(box, Box):
                search_box = (box.x, box.y, box.width, box.height)
            elif isinstance(box, (tuple, list)) and len(box) == 4:
                search_box = tuple(box)
        elif coco_pos is not None:
            cx, cy, cw, ch = coco_pos
            var_x = int(fw * horizontal_variance)
            var_y = int(fh * vertical_variance)
            search_box = (
                max(0, cx - var_x),
                max(0, cy - var_y),
                min(fw, cw + 2 * var_x),
                min(fh, ch + 2 * var_y),
            )

        if search_box is not None:
            sx, sy, sw, sh = search_box
            sx = max(0, min(fw, sx))
            sy = max(0, min(fh, sy))
            sw = max(0, min(fw - sx, sw))
            sh = max(0, min(fh - sy, sh))
            if sw < tw or sh < th:
                return []
            sub_frame = frame[sy:sy + sh, sx:sx + sw]
            offset_x, offset_y = sx, sy
        else:
            sub_frame = frame
            offset_x, offset_y = 0, 0

        # 执行匹配
        if use_gray_scale:
            src_gray = cv2.cvtColor(sub_frame, cv2.COLOR_BGR2GRAY) if sub_frame.ndim == 3 else sub_frame
            tpl_gray = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY) if tpl.ndim == 3 else tpl
            res = cv2.matchTemplate(src_gray, tpl_gray, match_method)
        else:
            res = cv2.matchTemplate(sub_frame, tpl, match_method)

        if limit == 1:
            # 不能先按扫描顺序截断再排序；单命中只构建最高分位置的一只 Box。
            _, score, _, (x, y) = cv2.minMaxLoc(res)
            if score < threshold or not np.isfinite(score):
                return []
            return [Box(
                x=offset_x + x, y=offset_y + y, width=tw, height=th,
                confidence=score, name=feature_name,
            )]

        ys, xs = np.where(res >= threshold)
        scores = res[ys, xs]
        # 稳定排序保持同分扫描顺序；多点返回语义不变，limit 在排名后生效。
        order = np.argsort(-scores, kind="stable")
        if limit > 0:
            order = order[:limit]
        return [Box(
            x=offset_x + int(xs[i]), y=offset_y + int(ys[i]),
            width=tw, height=th, confidence=float(scores[i]), name=feature_name,
        ) for i in order]

    def find_one(
        self,
        frame: np.ndarray,
        feature_name: str | list[str] | tuple[str, ...],
        threshold: float = 0.7,
        box: Box | tuple[int, int, int, int] | None = None,
        horizontal_variance: float = 0.05,
        vertical_variance: float = 0.05,
        use_gray_scale: bool = False,
    ) -> Box | None:
        """获取单个置信度最高的匹配结果。"""
        matches = self.find_feature(
            frame=frame,
            feature_name=feature_name,
            threshold=threshold,
            box=box,
            horizontal_variance=horizontal_variance,
            vertical_variance=vertical_variance,
            use_gray_scale=use_gray_scale,
            limit=1,
        )
        return matches[0] if matches else None


_MATCHER: TemplateMatcher | None = None


def get_template_matcher() -> TemplateMatcher:
    global _MATCHER
    if _MATCHER is None:
        _MATCHER = TemplateMatcher()
    return _MATCHER
