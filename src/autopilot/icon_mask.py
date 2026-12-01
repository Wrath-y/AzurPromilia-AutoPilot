"""SIFT 查询 ROI 的图标遮挡掩膜；只依赖 OpenCV/NumPy，不加载旧 matcher。"""

from __future__ import annotations

import cv2
import numpy as np

from dataclasses import dataclass
import math
import time

# 与 src/image/minimap_local.py 的阈值一致，独立镜像以免引入任务框架。
WHITE_ICON_MAX_SATURATION = 50
WHITE_ICON_MIN_VALUE = 205

# 工程假设：crop_minimap 已归一到 1080p 尺度，白色兔头/帐篷的单个
# 连通笔画占 3~512 像素、宽高均在 2~32px；这不是经过全地图标定的分类器。
# 面积上限保留大片亮地形，尺寸上限保留细长海岸；相连的多个图标可能被保留。
# 在完整 ROI 上量尺寸，不能先裁环把大片地形切成貌似图标的小组件。
WHITE_ICON_MIN_AREA = 3
WHITE_ICON_MAX_AREA = 512
WHITE_ICON_MIN_SIZE = 2
WHITE_ICON_MAX_SIZE = 32


def _color_seeds(hsv):
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    golden = (h >= 15) & (h <= 35) & (s >= 150) & (v >= 200)
    blue = (h >= 88) & (h <= 135) & (s >= 120) & (v >= 120)
    red = ((h <= 10) | (h >= 170)) & (s >= 140) & (v >= 150)
    white = (s <= WHITE_ICON_MAX_SATURATION) & (v >= WHITE_ICON_MIN_VALUE)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA]
    width, height = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    icon_component = ((area >= WHITE_ICON_MIN_AREA) & (area <= WHITE_ICON_MAX_AREA)
                      & (width >= WHITE_ICON_MIN_SIZE) & (width <= WHITE_ICON_MAX_SIZE)
                      & (height >= WHITE_ICON_MIN_SIZE) & (height <= WHITE_ICON_MAX_SIZE))
    icon_component[0] = False  # 背景标签永不当作图标。
    return golden | red | icon_component[labels], blue


def build_icon_query_mask(image: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """返回同帧 BGR ROI 与固定环相交后的 uint8 掩膜（255 = 可提特征）。

    尺寸必须严格一致，不缩放/广播掩膜，不修改输入；颜色分割在灰度/CLAHE 前做。
    金/蓝/红沿旧 HSV 区间，白色只取图标尺度组件，膨胀沿用旧 9×9 椭圆核。
    环外候选不会膨胀进环内；最终也不会重新开放中心或外圈。
    """
    if (not isinstance(image, np.ndarray) or image.ndim != 3
            or image.shape[2] != 3 or image.dtype != np.uint8):
        raise ValueError("图标掩膜需要 uint8 BGR ROI")
    if (not isinstance(ring, np.ndarray) or ring.ndim != 2 or ring.dtype != np.uint8
            or ring.shape != image.shape[:2] or not ring.size):
        raise ValueError("图标掩膜与同帧 ROI 尺寸必须严格一致，且为非空 uint8 单通道")

    protected, blue = _color_seeds(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    dynamic = ((protected | blue) & (ring > 0)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dynamic = cv2.dilate(dynamic, kernel)
    out = cv2.bitwise_and(ring, cv2.bitwise_not(dynamic))
    # 叠加精准模板挖除（白帐篷/兔头/红黄蓝 Boss 整块外框+头像/奇波蛋），确保 Boss 内部头像也被干净屏蔽。
    try:
        from .icon_template_mask import apply_template_icon_mask
        tpl_out, tpl_hits = apply_template_icon_mask(image, out)
        if tpl_hits and int(np.count_nonzero(tpl_out)) >= int(0.35 * int(np.count_nonzero(ring))):
            return tpl_out
    except Exception:
        pass
    return out


def recover_blue_terrain_query_mask(image: np.ndarray, ring: np.ndarray,
                                   coarse: np.ndarray) -> tuple[np.ndarray, dict]:
    """仅粗 mask 不足半环时，复核超图标尺度蓝色连片的内核。

    证据：v6 蛋2无损帧的蓝色组件为159×88、8547px（水域），并非蓝色图标。
    不把结构影子的“未识别”当无图标：原金/红/白及独立蓝图标继续9px膨胀；
    只恢复大型蓝片腐蚀4px后的实见内核；默认60px内，仍不足时最多68px/额外512px。
    中心、外圈及组件边界仍关闭，未命中颜色的孔/文字也不开放。结构复核命中
    的轮廓再受保护；超预算拒绝。绝不返回裸固定环重试，不降低50%面积门。
    """
    # 此入口只由已得到 coarse 的定位器调用；尺寸/类型不符仍拒绝，不缩放。
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.shape != (167, 167, 3) or not isinstance(ring, np.ndarray)
            or ring.shape != (167, 167) or ring.dtype != np.uint8
            or np.any((ring != 0) & (ring != 255)) or not isinstance(coarse, np.ndarray)
            or coarse.shape != ring.shape or coarse.dtype != np.uint8
            or np.any((coarse != 0) & (coarse != 255))
            or np.any((coarse != 0) & (ring == 0))):
        raise ValueError("局部恢复仅接受原167px查询及其二值子掩膜")
    diagnostic = dict(algorithm="blue_terrain_core_recovery_v1", applied=False,
                      reason="no_bounded_blue_terrain", recovered_pixels=0,
                      blue_components=[], reject_query=False)
    base_pixels = int(np.count_nonzero(ring))
    if np.count_nonzero(coarse) >= .5 * base_pixels:
        diagnostic["reason"] = "coarse_sufficient"
        return coarse, diagnostic
    protected, blue = _color_seeds(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(blue.astype(np.uint8), connectivity=8)
    # 完整ROI量组件，不能先裁环制造大组件。纯蓝整屏/大片不明覆盖不允许恢复。
    area = stats[:, cv2.CC_STAT_AREA]
    eligible = ((area >= 2048) & (area <= image.shape[0] * image.shape[1] * .5)
                & (stats[:, cv2.CC_STAT_WIDTH] >= 96)
                & (stats[:, cv2.CC_STAT_HEIGHT] >= 64))
    eligible[0] = False
    if not eligible.any():
        return coarse, diagnostic
    diagnostic["blue_components"] = stats[eligible].astype(int).tolist()
    terrain = eligible[labels]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    core = cv2.erode(terrain.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0) > 0
    # 仍保留原颜色图标周围的保护带，不能因与地形连片而重开别的颜色图标。
    protected |= blue & ~terrain
    blocked = cv2.dilate((protected & (ring > 0)).astype(np.uint8), kernel) > 0
    from .aa_icon_mask import build_structural_mask
    structural, structure_diagnostic = build_structural_mask(image, ring)
    diagnostic["structure"] = structure_diagnostic
    if structure_diagnostic["reject_query"] or structure_diagnostic["limited"]:
        diagnostic.update(reason="structural_mask_rejected_or_limited", reject_query=True)
        return coarse, diagnostic
    ys, xs = np.ogrid[:167, :167]
    squared = (xs - 83.5) ** 2 + (ys - 83.) ** 2
    recoverable = core & (ring > 0) & ~blocked & (structural > 0)
    recovered = recoverable & (squared <= 60. ** 2)
    result = cv2.bitwise_or(coarse, recovered.astype(np.uint8) * 255)
    baseline_count = int(np.count_nonzero(result))
    radius = 60
    # 水域内核只差少量纹理时，最小必要扩展；已足半环的结果逐像素保持原样。
    if baseline_count < .5 * base_pixels:
        for candidate_radius in range(61, 69):
            trial = cv2.bitwise_or(coarse, (recoverable & (squared <= candidate_radius ** 2)).astype(np.uint8) * 255)
            trial_count = int(np.count_nonzero(trial))
            if trial_count-baseline_count > 512:
                break
            if trial_count >= .5 * base_pixels:
                result, radius = trial, candidate_radius
                break
    count = int(np.count_nonzero(result)) - int(np.count_nonzero(coarse))
    diagnostic.update(applied=count > 0, reason="bounded_blue_terrain_core",
                      recovered_pixels=count, recovery_radius_px=radius,
                      additional_core_pixels=int(np.count_nonzero(result))-baseline_count)
    return result, diagnostic


def build_bounded_structural_candidate(image: np.ndarray, ring: np.ndarray,
                                       legacy: np.ndarray) -> tuple[np.ndarray, dict]:
    """旧拒识后的影子查询；绝不把结构未命中视为蓝片安全证明。

    只补原大型蓝片的实见腐蚀内核，限制在 68px 内且新增不超过 512px。
    其它粗颜色保护不变；结构歧义、预算耗尽和不足半环均原样拒绝。
    该候选没有独立精度验收，不可直接替代旧定位结果。
    """
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.shape != (167, 167, 3)):
        raise ValueError("结构候选仅接受原167px BGR查询")
    for mask in (ring, legacy):
        if (not isinstance(mask, np.ndarray) or mask.shape != (167, 167)
                or mask.dtype != np.uint8 or np.any((mask != 0) & (mask != 255))):
            raise ValueError("结构候选需要同帧二值掩膜")
    if np.any((legacy != 0) & (ring == 0)):
        raise ValueError("旧查询掩膜不得越过固定环")
    diagnostic = dict(algorithm="bounded_structural_query_shadow_v1", eligible=False,
                      reason="no_bounded_blue_terrain", added_pixels=0,
                      max_added_pixels=512, max_radius_px=68)
    from .aa_icon_mask import build_structural_mask
    structural, evidence = build_structural_mask(image, ring)
    diagnostic["structure"] = evidence
    if evidence["reject_query"] or evidence["limited"]:
        diagnostic["reason"] = "structural_mask_rejected_or_limited"
        return legacy.copy(), diagnostic
    # 未决白组件可能是未知图标；不以未识别为阴性，保守放弃本候选。
    if evidence.get("rejections"):
        diagnostic["reason"] = "structural_ambiguity"
        return legacy.copy(), diagnostic
    protected, blue = _color_seeds(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(blue.astype(np.uint8), connectivity=8)
    eligible = ((stats[:, cv2.CC_STAT_AREA] >= 2048)
                & (stats[:, cv2.CC_STAT_AREA] <= image.shape[0] * image.shape[1] * .5)
                & (stats[:, cv2.CC_STAT_WIDTH] >= 96)
                & (stats[:, cv2.CC_STAT_HEIGHT] >= 64))
    eligible[0] = False
    if not eligible.any():
        return legacy.copy(), diagnostic
    terrain = eligible[labels]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    core = cv2.erode(terrain.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                     borderValue=0) > 0
    blocked = cv2.dilate(((protected | (blue & ~terrain)) & (ring > 0)).astype(np.uint8),
                         kernel) > 0
    yy, xx = np.ogrid[:167, :167]
    squared = (xx - 83.5) ** 2 + (yy - 83.) ** 2
    extra = core & (ring > 0) & (structural > 0) & ~blocked & (legacy == 0)
    # 整个内核/一圈共同增量必须在预算内，不按像素截断以凑够面积门。
    result = cv2.bitwise_and(legacy, structural)
    added = 0
    for radius in range(60, 69):
        proposal = extra & (squared <= radius ** 2)
        count = int(np.count_nonzero(proposal))
        if count > 512:
            break
        result = cv2.bitwise_or(cv2.bitwise_and(legacy, structural),
                               proposal.astype(np.uint8) * 255)
        added = count
    valid = int(np.count_nonzero(result))
    diagnostic.update(added_pixels=added, valid_pixels=valid,
                      excluded_pixels=int(np.count_nonzero(ring)) - valid)
    if valid < .5 * np.count_nonzero(ring):
        diagnostic["reason"] = "query_mask_too_small"
    elif np.array_equal(result, legacy):
        diagnostic["reason"] = "no_mask_change_within_budget"
    else:
        diagnostic.update(eligible=True, reason="bounded_same_frame_core")
    return result, diagnostic


@dataclass(frozen=True)
class LocalTerrainRetryBudget:
    """仅约束新拒后候选；上限不可用于放宽原面积/颜色保护。"""

    max_blue_components: int = 32
    max_terrain_regions: int = 2
    max_unknown_regions: int = 12
    max_unknown_pixels: int = 8192
    max_added_pixels: int = 10_000
    max_seconds: float = .04

    def __post_init__(self):
        for name, upper in (("max_blue_components", 32), ("max_terrain_regions", 2),
                            ("max_unknown_regions", 12), ("max_unknown_pixels", 8192),
                            ("max_added_pixels", 10_000)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f"{name} 必须是1..{upper}的整数")
        if (isinstance(self.max_seconds, bool) or not isinstance(self.max_seconds, (int, float))
                or not math.isfinite(self.max_seconds) or not 0 < self.max_seconds <= .04):
            raise ValueError("max_seconds 必须在(0, .04]内")


def build_local_terrain_retry_mask(image: np.ndarray, ring: np.ndarray,
                                   legacy: np.ndarray, *,
                                   budget: LocalTerrainRetryBudget = LocalTerrainRetryBudget()
                                   ) -> tuple[np.ndarray, dict]:
    """原拒绝后的同帧候选，不代表定位通过，旧接受路径不得调用。

    不修改旧build/recover/structural入口。只开放完整ROI内大蓝片的4px实见
    内核；9px腐蚀切断细桥后再次量组件，避免粘连头像借地形面积过门。
    未知结构用有界bbox+至少4px隔离，不以未识别充安全证据。肖像未知
    还覆盖helper实际检查的36px半径，防止只封白脸而开放蓝框。
    limited/reject缺少完整候选覆盖证明，一律failclosed。时间是软预算：
    OpenCV调用不能中断，超时丢弃整个候选，不返回部分完成的掩膜。
    """
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.shape != (167, 167, 3)):
        raise ValueError("局部地形候选仅接受原167px uint8 BGR")
    for mask in (ring, legacy):
        if (not isinstance(mask, np.ndarray) or mask.dtype != np.uint8
                or mask.shape != (167, 167) or np.any((mask != 0) & (mask != 255))):
            raise ValueError("局部地形候选需要同帧0/255掩膜")
    if np.any((legacy != 0) & (ring == 0)):
        raise ValueError("旧掩膜不得越过固定环")
    if not isinstance(budget, LocalTerrainRetryBudget):
        raise ValueError("budget必须是LocalTerrainRetryBudget")
    started = time.perf_counter()
    diag = dict(algorithm="local_terrain_retry_v1", eligible=False, reason="no_bounded_terrain",
                structure={}, added_pixels=0, valid_pixels=int(np.count_nonzero(legacy)),
                unknown_regions=[], terrain_regions=[], boundary_px=4,
                limits=dict(max_blue_components=budget.max_blue_components,
                            max_terrain_regions=budget.max_terrain_regions,
                            max_unknown_regions=budget.max_unknown_regions,
                            max_unknown_pixels=budget.max_unknown_pixels,
                            max_added_pixels=budget.max_added_pixels,
                            max_seconds=budget.max_seconds))

    def finish(reason, result=None, eligible=False):
        elapsed = time.perf_counter() - started
        if elapsed > budget.max_seconds:
            reason, result, eligible = "time_budget", None, False
        diag.update(reason=reason, eligible=eligible, elapsed_ms=max(0., elapsed)*1000)
        # 任何拒绝都原样返回legacy副本；调用者必须检查eligible，不能裸环重试。
        output = result if eligible else legacy.copy()
        diag["valid_pixels"] = int(np.count_nonzero(output))
        diag["added_pixels"] = int(np.count_nonzero((output > 0) & (legacy == 0)))
        return output, diag

    from .aa_icon_mask import build_structural_mask
    structural, evidence = build_structural_mask(image, ring)
    diag["structure"] = evidence
    if evidence.get("reject_query") or evidence.get("limited"):
        return finish("structural_rejected_or_limited")
    if (not isinstance(structural, np.ndarray) or structural.shape != ring.shape
            or structural.dtype != np.uint8
            or np.any((structural != 0) & (structural != 255))
            or np.any((structural > 0) & (ring == 0))):
        return finish("invalid_structure_mask")
    rejections = evidence.get("rejections", [])
    if not isinstance(rejections, list) or len(rejections) > budget.max_unknown_regions:
        return finish("unknown_region_budget")
    unknown = np.zeros_like(ring)
    for item in rejections:
        box = item.get("bbox") if isinstance(item, dict) else None
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(type(v) is not int for v in box)):
            return finish("unbounded_unknown_structure")
        x, y, w, h = box
        if (min(x, y) <= 0 or min(w, h) <= 0 or x+w >= 167 or y+h >= 167
                or max(w, h) > 64):
            return finish("unbounded_unknown_structure")
        # portrait失败可能是框与地形粘连，白色seed框不覆盖完整蓝框。
        if str(item.get("reason", "")).startswith("portrait_"):
            cx, cy = x + w//2, y + h//2
            x0, y0, x1, y1 = cx-40, cy-40, cx+41, cy+41
        else:
            x0, y0, x1, y1 = x-4, y-4, x+w+4, y+h+4
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(167, x1), min(167, y1)
        unknown[y0:y1, x0:x1] = 255
        diag["unknown_regions"].append([x0, y0, x1-x0, y1-y0])
    if np.count_nonzero(unknown) > budget.max_unknown_pixels:
        return finish("unknown_pixel_budget")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    protected, blue = _color_seeds(hsv)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blue.astype(np.uint8), connectivity=8)
    if n-1 > budget.max_blue_components:
        return finish("blue_component_budget")
    terrain = np.zeros_like(ring)
    for index in range(1, n):
        x, y, w, h, area = map(int, stats[index])
        # 2048px沿用根因消融下限；64x32排除直径58px头像/小蓝图标。
        # 上限半ROI，且不能同时触及三边：纯蓝/不明全屏覆盖不充地形。
        sides = int(x == 0) + int(y == 0) + int(x+w == 167) + int(y+h == 167)
        if 2048 <= area <= 167*167//2 and w >= 64 and h >= 32 and sides < 3:
            terrain[labels == index] = 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    core = cv2.erode(terrain, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    # 去掉未知区后再量内核：已知边界把粘连目标局部隔离，不能仅在最终OR时挖孔。
    core[unknown > 0] = 0
    ncore, core_labels, core_stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    recoverable = np.zeros_like(ring)
    for index in range(1, ncore):
        x, y, w, h, area = map(int, core_stats[index])
        # 4px腐蚀后最少1024px/56x24，细桥隔开的图标小瓣不能借整块面积复活。
        if area >= 1024 and w >= 56 and h >= 24:
            diag["terrain_regions"].append([x, y, w, h, area])
            if len(diag["terrain_regions"]) > budget.max_terrain_regions:
                return finish("terrain_region_budget")
            recoverable[core_labels == index] = 255
    if not diag["terrain_regions"]:
        return finish("no_bounded_terrain")
    # 所有金红白、小蓝和其4px光晕沿旧保护；不是简单开放所有大蓝或裸环。
    colored_block = cv2.dilate(((protected | (blue & (terrain == 0))) & (ring > 0))
                              .astype(np.uint8), kernel) > 0
    structural_block = cv2.dilate(((ring > 0) & (structural == 0)).astype(np.uint8),
                                kernel) > 0
    blocked = colored_block | structural_block | (unknown > 0)
    result = cv2.bitwise_or(legacy, recoverable)
    result[(ring == 0) | blocked] = 0
    added = int(np.count_nonzero((result > 0) & (legacy == 0)))
    diag["proposed_added_pixels"] = added
    if added > budget.max_added_pixels:
        return finish("added_pixel_budget")
    if np.count_nonzero(result) < .5 * np.count_nonzero(ring):
        return finish("query_mask_too_small")
    if not added:
        return finish("no_mask_change")
    return finish("bounded_local_terrain", result, True)
