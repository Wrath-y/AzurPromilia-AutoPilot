"""独立、纯内存的白壳提案诊断；不接入生产运行链，也不读取图片/路径/模型。

此离线复现必须与 src/image/minimap_special_icon.py 的 _egg_shells、
_local_purple_area、_purple_mask、_has_local_purple 的源码 hash/版本对应。
主工具须记录原 source hash；本模块不读源码、不计算 hash，也不宣称自动同步。
修改原门槛后必须重新核对本复现及等价合同，不能用诊断结果替代生产提案。
"""
from __future__ import annotations

import heapq
import math
from numbers import Integral, Real

import cv2
import numpy as np


GATE_ORDER = (
    "white_area", "aspect_ratio", "width", "height", "world_neutral",
    "hull_fill", "bright_ratio", "perimeter_coverage", "gold_components",
    "gold_area", "gold_center_x", "gold_center_y", "gold_width",
    "gold_height", "gold_fill", "gold_enclosure", "local_purple", "duplicate",
)


def _local_purple_area(bgr, hsv, center, scale):
    """逐项对应原局部紫色计算；只在前面的壳/金色门全部通过后调用。"""
    r = 13 * scale
    cx, cy = center
    x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
    x1 = min(bgr.shape[1], math.ceil(cx + r))
    y1 = min(bgr.shape[0], math.ceil(cy + r))
    local_bgr, local_hsv = bgr[y0:y1, x0:x1], hsv[y0:y1, x0:x1]
    h, s, v = cv2.split(local_hsv)
    _, g, red = cv2.split(local_bgr[:, :, :3])
    mask = ((h >= 108) & (h <= 155) & (s >= 65) & (v >= 140) &
            (red.astype(np.float32) >= .80 * g))
    if mask.size == 0:
        return 0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask &= (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0


def _inspect_component(bgr, hsv, s, bright, gold, labels, i, stat, scale, world, out):
    """每次返回即原 continue；组合表达式拆门仍保留原短路次序。"""
    x, y, w, bh, area = map(int, stat)
    center = (x + w / 2, y + bh / 2)
    metrics = {"width": w, "height": bh}
    row = {"component_id": int(i), "bbox": [x, y, w, bh],
           "center": list(center), "white_area": area, "metrics": metrics,
           "first_reject_gate": None, "accepted": False, "duplicate": None,
           "duplicate_of": None, "status": "rejected", "explanation": "首个拒绝门后不再计算"}

    def reject(gate):
        row["first_reject_gate"] = gate
        return row

    area_scale = scale * scale
    if not (80 if world else 45) * area_scale <= area <= (2200 if world else 650) * area_scale:
        return reject("white_area")
    metrics["aspect_ratio"] = w / max(1, bh)
    if not .55 <= metrics["aspect_ratio"] <= 1.12:
        return reject("aspect_ratio")
    if not (17 if world else 10) * scale <= w <= (46 if world else 28) * scale:
        return reject("width")
    if not (22 if world else 15) * scale <= bh <= (58 if world else 34) * scale:
        return reject("height")
    shell = (labels[y:y + bh, x:x + w] == i).astype(np.uint8)
    if world:
        metrics["world_neutral_ratio"] = float((s[y:y + bh, x:x + w][shell.astype(bool)] <= 40).mean())
        if metrics["world_neutral_ratio"] < .60:
            return reject("world_neutral")
    contours, _ = cv2.findContours(shell, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(shell)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.concatenate(contours)), 1)
    hull_area = int(hull.sum())
    metrics.update(hull_area=hull_area, hull_fill=hull_area / (w * bh))
    if hull_area < .60 * w * bh:
        return reject("hull_fill")
    # 原 bright 计数覆盖整个 bbox，不限定 shell 或 hull。
    bright_count = int(bright[y:y + bh, x:x + w].sum())
    metrics.update(bright_count=bright_count, bright_ratio=bright_count / hull_area)
    if bright_count < .18 * hull_area:
        return reject("bright_ratio")
    margin = max(1, round(scale))
    inner = cv2.erode(hull, np.ones((2 * margin + 1,) * 2, np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    core = cv2.erode(hull, np.ones((4 * margin + 1,) * 2, np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    perimeter = hull.astype(bool) & ~core
    metrics["perimeter_area"] = int(perimeter.sum())
    if not perimeter.any():
        return reject("perimeter_coverage")
    metrics["perimeter_coverage"] = float(shell[perimeter].mean())
    if metrics["perimeter_coverage"] < .65:
        return reject("perimeter_coverage")
    inside_gold = gold[y:y + bh, x:x + w] & inner
    gn, gl, gs, gc = cv2.connectedComponentsWithStats(inside_gold.astype(np.uint8), 8)
    metrics.update(gold_count=int(inside_gold.sum()), gold_component_count=int(gn - 1))
    if gn <= 1:
        return reject("gold_components")
    j = 1 + int(np.argmax(gs[1:, cv2.CC_STAT_AREA]))
    _, _, gw, gh, ga = map(int, gs[j])
    gx, gy = gc[j]
    metrics.update(gold_area=ga, gold_ratio=ga / hull_area,
                   gold_center=[float(gx), float(gy)], gold_shape=[gw, gh])
    if ga < max((25 if world else 12) * area_scale, .12 * hull_area):
        return reject("gold_area")
    metrics["gold_center_x_ratio"] = float(gx / w)
    if not .32 <= gx / w <= .68:
        return reject("gold_center_x")
    metrics["gold_center_y_ratio"] = float(gy / bh)
    if not .30 <= gy / bh <= .78:
        return reject("gold_center_y")
    metrics["gold_width_ratio"] = gw / w
    if not .22 <= gw / w <= .75:
        return reject("gold_width")
    metrics["gold_height_ratio"] = gh / bh
    if not .25 <= gh / bh <= .75:
        return reject("gold_height")
    metrics["gold_fill"] = ga / (gw * gh)
    if ga < .45 * gw * gh:
        return reject("gold_fill")
    enclosed = (np.maximum.accumulate(shell, axis=1) &
                np.maximum.accumulate(shell[:, ::-1], axis=1)[:, ::-1] &
                np.maximum.accumulate(shell, axis=0) &
                np.maximum.accumulate(shell[::-1], axis=0)[::-1]).astype(bool)
    enclosure_count = int((enclosed & (gl == j)).sum())
    metrics.update(gold_enclosed_count=enclosure_count, gold_enclosure=enclosure_count / ga)
    if enclosure_count < .78 * ga:
        return reject("gold_enclosure")
    purple_area = _local_purple_area(bgr, hsv, center, scale)
    metrics.update(purple_max_component=purple_area,
                   purple_reject_threshold=int(max(2, round(2 * scale * scale))))
    if purple_area >= max(2, round(2 * scale * scale)):
        return reject("local_purple")
    # 与原 all 短路相同：遇到第一个距离 <= 8*scale 的已有提案便停止。
    for index, item in enumerate(out):
        if not math.dist(center, item[0]) > 8 * scale:
            row.update(duplicate=True, duplicate_of=index, status="duplicate",
                       explanation="结构门通过；与此前提案距离不大于 8*scale，未追加")
            return reject("duplicate")
    out.append([list(center), area, ga, [x, y, w, bh]])
    row.update(accepted=True, duplicate=False, status="accepted",
               explanation="全部门通过，已按生产次序追加提案")
    return row


def diagnose_shell_proposals(image, scale=1., *, world=False, review_anchor=None,
                             max_components=48) -> dict:
    """复现完整 _egg_shells，仅对明细日志设全局上限（跨三个 level）。

    输入是非空 uint8 BGR，宽高各 <=512；scale 为有限实数 .5..2；
    max_components 为整数 1..128。无效参数抛 ValueError，输入永不写入。
    proposals 与原结果逐项相等，仅将 tuple 转成 JSON list；不另跑原函数。
    levels 的 first_reject_counts 包含 duplicate；其总和 + accepted_count
    等于 component_count。duplicate_count 是其中 duplicate 的便捷副本。
    metrics 缺省表示该项未执行；gold_center 是 bbox 内坐标，center 是图内坐标。
    review_anchor 仅人工诊断排序，不生成 proposal、不裁图、不改变计算次序。
    有 anchor 时保留最近 bbox 中心（同距按 level/组件次序），否则保留最早组件。
    """
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
            image.ndim != 3 or image.shape[2] != 3 or
            not 1 <= image.shape[0] <= 512 or not 1 <= image.shape[1] <= 512):
        raise ValueError("image 必须为非空 uint8 BGR，宽高各不超过 512")
    if (isinstance(scale, (bool, np.bool_)) or not isinstance(scale, Real) or
            not math.isfinite(scale) or not .5 <= scale <= 2):
        raise ValueError("scale 必须为有限实数 .5..2")
    if (isinstance(max_components, (bool, np.bool_)) or not isinstance(max_components, Integral) or
            not 1 <= max_components <= 128):
        raise ValueError("max_components 必须为整数 1..128")
    if not isinstance(world, (bool, np.bool_)):
        raise ValueError("world 必须为布尔值")
    anchor = None
    if review_anchor is not None:
        if not isinstance(review_anchor, (tuple, list, np.ndarray)) or np.shape(review_anchor) != (2,):
            raise ValueError("review_anchor 必须为两个有限坐标")
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or
               not math.isfinite(v) for v in review_anchor):
            raise ValueError("review_anchor 必须为两个有限坐标")
        anchor = [float(v) for v in review_anchor]
    # 保留调用方实数类型的运算语义（例如 np.float32 的 area_scale），
    # 避免先转 float 导致恰在原门限上的结果改变；仅 JSON 字段转基本类型。
    world, max_components = bool(world), int(max_components)
    hsv = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    gold = (h >= 15) & (h <= 38) & (s >= 70) & (v >= 130)
    bright = (s <= 90) & (v >= 205)
    proposals, levels, retained = [], [], []
    total = 0
    for level in (170, 190, 205):
        white = (s <= 90) & (v >= level)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
        summary = {"level": level, "white_pixels": int(white.sum()),
                   "component_count": int(n - 1), "accepted_count": 0,
                   "duplicate_count": 0, "first_reject_counts": {gate: 0 for gate in GATE_ORDER}}
        for i in range(1, n):
            row = _inspect_component(image, hsv, s, bright, gold, labels, i, stats[i],
                                     scale, world, proposals)
            row["level"] = level
            if row["accepted"]:
                summary["accepted_count"] += 1
            else:
                summary["first_reject_counts"][row["first_reject_gate"]] += 1
            if row["duplicate"]:
                summary["duplicate_count"] += 1
            distance = math.dist(row["center"], anchor) if anchor is not None else 0.
            # 堆仅缓存有限明细；所有组件及后续层始终完整计算。
            entry = (-distance, -total, row)
            if len(retained) < max_components:
                heapq.heappush(retained, entry)
            elif entry[:2] > retained[0][:2]:
                heapq.heapreplace(retained, entry)
            total += 1
        levels.append(summary)
    components = [entry[2] for entry in sorted(retained, key=lambda entry: (-entry[0], -entry[1]))]
    return {"schema_version": 1, "source_function": "src.image.minimap_special_icon._egg_shells",
            "source_hash_policy": "主工具记录原 source hash；此离线复现须与其版本对应",
            "scale": float(scale), "world": world, "review_anchor": anchor,
            "review_anchor_role": "仅人工诊断，不生成proposal；只影响明细保留次序",
            "max_components": max_components, "gate_order": list(GATE_ORDER),
            "proposals": proposals, "levels": levels, "components": components,
            "component_count": total, "details_count": len(components),
            "omitted_components": total - len(components),
            "details_truncated": total > len(components)}
