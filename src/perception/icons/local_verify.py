"""显式候选中心的有界 CPU 模板复核；不提议位置、不加载素材、不接确认链。"""
from __future__ import annotations

from itertools import islice
import math
from numbers import Real
from typing import Iterable

import cv2
import numpy as np

from .baseline import IconTemplate, MatchCalibration, SCORE_TYPE, _overlap, _region_response
from .masks import require_bgr

MAX_CENTERS = 8
MAX_TEMPLATES = 4
MAX_TEMPLATE_SIDE = 64
MAX_WINDOW_PIXELS = 65_536


def _bounded_items(values, limit: int, name: str) -> list:
    items = list(islice(values, limit + 1))
    if len(items) > limit:
        raise ValueError(f"{name} 超出预算: 最多 {limit}")
    return items


def _search_windows(shape, spec: IconTemplate, centers, radius: int) -> list[tuple[int, int, int, int]]:
    """整数左上角搜索域的精确、不相交矩形并集；坐标为半开区间。"""
    height, width = shape
    th, tw = spec.mask.shape
    ax, ay = spec.anchor
    rows: dict[int, set[int]] = {}
    for cx, cy in centers:
        x0, x1 = max(0, math.ceil(cx - ax - radius)), min(width - tw, math.floor(cx - ax + radius))
        y0, y1 = max(0, math.ceil(cy - ay - radius)), min(height - th, math.floor(cy - ay + radius))
        if x0 > x1 or y0 > y1:
            continue
        for y in range(y0, y1 + 1):
            rows.setdefault(y, set()).update(range(x0, x1 + 1))

    windows = []
    active = {}
    previous_y = -2
    for y, pixels in sorted(rows.items()):
        runs = []
        for x in sorted(pixels):
            if runs and runs[-1][1] == x:
                runs[-1] = (runs[-1][0], x + 1)
            else:
                runs.append((x, x + 1))
        if y != previous_y + 1:
            windows.extend(active.values())
            active = {}
        windows.extend(window for run, window in active.items() if run not in runs)
        active = {run: (run[0], active[run][1] if run in active else y, run[1], y + 1)
                  for run in runs}
        previous_y = y
    windows.extend(active.values())
    return sorted(windows, key=lambda w: (w[1], w[0]))


def _score_windows(image, spec, windows, max_candidates, calibration) -> list[dict]:
    th, tw = spec.mask.shape
    template = spec.template_bgr.astype(np.float32) / np.float32(255)
    parts = []
    for x0, y0, x1, y1 in windows:
        # 只转换实际复核窗，不分配整 ROI 的浮点副本或响应图。
        query = np.ascontiguousarray(image[y0:y1 + th - 1, x0:x1 + tw - 1], dtype=np.float32) / np.float32(255)
        shell = _region_response(query, template, spec.white_mask)
        pattern = _region_response(query, template, spec.gold_mask)
        composite = _region_response(query, template, spec.mask)
        yy, xx = np.indices(shell.shape)
        parts.append((xx.ravel() + x0, yy.ravel() + y0,
                      shell.ravel(), pattern.ravel(), composite.ravel()))
    xs, ys, shell, pattern, composite = (np.concatenate(column) for column in zip(*parts))
    # minMaxLoc 的同分选择是整图行优先，不能用窗口遍历顺序替代。
    order = np.lexsort((xs, ys))
    xs, ys, shell, pattern, composite = (a[order] for a in (xs, ys, shell, pattern, composite))
    response = np.minimum(np.minimum(shell, pattern), composite)
    if calibration is not None:
        keep = ((response >= calibration.min_score) & (shell >= calibration.min_shell_score)
                & (pattern >= calibration.min_pattern_score))
        response[~keep] = -1
    _, _, bw, bh = cv2.boundingRect(spec.mask)
    radius = max(1, min(bw, bh) // 2)
    # 与 baseline 的 cv2.circle 使用相同离散圆，而非近似欧氏距离 NMS。
    disk = np.zeros((2 * radius + 1, 2 * radius + 1), np.uint8)
    cv2.circle(disk, (radius, radius), radius, 1, -1)
    candidates = []
    for _ in range(max_candidates):
        index = int(np.argmax(response))
        best = float(response[index])
        if best < 0 or not math.isfinite(best):
            break
        x, y = int(xs[index]), int(ys[index])
        candidates.append({
            "label": spec.label, "center": [x + spec.anchor[0], y + spec.anchor[1]],
            "bbox": [x, y, tw, th], "score": best, "score_type": SCORE_TYPE,
            "shell_score": float(shell[index]), "pattern_score": float(pattern[index]),
            "composite_score": float(composite[index]),
            "method": "masked_two_region_ncc", "template_id": spec.template_id,
            "status": "candidate", "coordinate_space": "input_roi_pixels",
            "calibration_id": calibration.calibration_id if calibration else None,
            "scale": spec.scale,
        })
        dx, dy = xs - x + radius, ys - y + radius
        nearby = np.flatnonzero((dx >= 0) & (dx <= 2 * radius) & (dy >= 0) & (dy <= 2 * radius))
        response[nearby[disk[dy[nearby], dx[nearby]] > 0]] = -1
    return candidates


def verify_candidates(
    image: np.ndarray,
    templates: Iterable[IconTemplate],
    candidate_centers: Iterable[tuple[float, float]],
    *,
    radius_px: int = 3,
    max_candidates: int = 8,
    calibration: MatchCalibration | None = None,
    visibility: str = "unknown",
) -> dict:
    """只在显式 ROI 中心的 ±radius_px 方形邻域复核原白壳/金纹/组合证据。

    候选中心必须在输入图像内；整数左上角 p 仅在 |p + anchor - center|
    逐轴不超过 radius_px 且完整模板落在图内时参与。重叠域精确合并，不把
    并集外包矩形的空隙纳入搜索。保留 baseline 排序、NMS、坐标、模板身份及
    显式校准，只有搜索域不同；OpenCV 浮点舍入不保证逐位相同。

    默认可见性未知，不做计算。调用者须显式声明 visible 才复核；hidden /
    unknown 始终返回 unknown。所有匹配项仅为 candidate，标签只是模板标签，
    不修改输入候选或确认状态；no_candidate 也只描述已搜索局部域，非整图阴性。
    不从 metadata 自动读取校准或位置，不访问目录，不生成新 proposal。

    每次最多 8 个输入中心、4 个模板，半径 0..3、模板各边 <=64。计算前核算
    精确合并后的所有模板窗口像素和（含模板外延），超过 65536 则 ValueError；
    不截断输入、不回退整图扫描。work 仅记录实际工作量，像素数不乘三通道/
    三区域，region_calls 是 _region_response 次数。输入图像/模板均不被修改。
    """
    require_bgr(image)
    if type(radius_px) is not int or not 0 <= radius_px <= 3:
        raise ValueError("radius_px 必须为 0..3 的整数")
    if type(max_candidates) is not int or not 0 <= max_candidates <= MAX_CENTERS:
        raise ValueError("max_candidates 必须为 0..8 的整数")
    if calibration is not None and not isinstance(calibration, MatchCalibration):
        raise TypeError("calibration 必须为显式 MatchCalibration 或 None")
    if visibility not in ("visible", "unknown", "hidden"):
        raise ValueError("visibility 必须为 visible / unknown / hidden")
    work = {"input_centers": 0, "unique_centers": 0, "templates": 0, "windows": 0,
            "window_pixels": 0, "response_positions": 0, "region_calls": 0}
    report = {"status": "unknown", "reason": f"visibility_{visibility}", "candidates": [],
              "coordinate_space": "input_roi_pixels",
              "calibration_id": calibration.calibration_id if calibration else None, "work": work}
    if visibility != "visible":
        return report
    if max_candidates == 0:
        report["reason"] = "disabled"
        return report

    centers = []
    raw_centers = _bounded_items(candidate_centers, MAX_CENTERS, "candidate_centers")
    for center in raw_centers:
        if (not isinstance(center, (tuple, list, np.ndarray)) or len(center) != 2
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
                       or not math.isfinite(float(v)) for v in center)):
            raise ValueError("candidate_centers 必须包含有限的 (x, y) 像素中心")
        cx, cy = (float(v) for v in center)
        if not (0 <= cx < image.shape[1] and 0 <= cy < image.shape[0]):
            raise ValueError("候选中心必须位于输入 ROI 内")
        if (cx, cy) not in centers:
            centers.append((cx, cy))
    specs = []
    for spec in _bounded_items(templates, MAX_TEMPLATES, "templates"):
        if not isinstance(spec, IconTemplate):
            raise TypeError("templates 必须包含 IconTemplate")
        if max(spec.mask.shape) > MAX_TEMPLATE_SIDE:
            raise ValueError("模板尺寸超出预算: 每边最多 64px")
        # 只合并同一对象，不能信任调用者自行填写的 template_id 来合并不同内容。
        if not any(spec is previous for previous in specs):
            specs.append(spec)
    work.update(input_centers=len(raw_centers), unique_centers=len(centers), templates=len(specs))
    if not centers or not specs:
        report["reason"] = "no_centers" if not centers else "no_templates"
        return report

    plans = []
    for spec in specs:
        th, tw = spec.mask.shape
        windows = _search_windows(image.shape[:2], spec, centers, radius_px)
        work["windows"] += len(windows)
        work["window_pixels"] += sum((x1 - x0 + tw - 1) * (y1 - y0 + th - 1)
                                     for x0, y0, x1, y1 in windows)
        work["response_positions"] += sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in windows)
        if work["window_pixels"] > MAX_WINDOW_PIXELS:
            raise ValueError(f"复核窗口像素总和超出预算: 最多 {MAX_WINDOW_PIXELS}")
        if windows:
            plans.append((spec, windows))
    if not plans:
        report["reason"] = "no_supported_window"
        return report

    candidates = []
    for spec, windows in plans:
        candidates.extend(_score_windows(image, spec, windows, max_candidates, calibration))
    work["region_calls"] = 3 * work["windows"]
    candidates.sort(key=lambda item: (-item["score"], item["label"], item["center"][1], item["center"][0]))
    selected = []
    for candidate in candidates:
        if any(candidate["label"] == other["label"] and _overlap(candidate["bbox"], other["bbox"]) > 0.5
               for other in selected):
            continue
        selected.append(candidate)
        if len(selected) == max_candidates:
            break
    report.update(status="candidate" if selected else "no_candidate", reason="local_verification", candidates=selected)
    return report
