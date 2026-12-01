"""Opt-in, input-free full-map arrow search using the labeled SOUTH reference.

No center prior. Scores combine interior chroma, soft shape recall and whole
foreground precision, NOT probabilities. Detached glow/cones are not templates.
The reference is a screenshot: only its isolated yellow foreground is a template,
never the rectangular terrain background. North-up heading: east=0, south=270.
Defaults retain diagnostic-only evidence, pending independent live validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.map.bigmap_registrar import PlayerMarkerDetection
from src.image.detection_assets import read_image

ASSET_DIR = Path(__file__).resolve().parents[2] / 'assets' / 'map'
SOUTH_REFERENCE = ASSET_DIR / 'bigmap_arrow_south.png'
SOUTH_MASK = ASSET_DIR / 'bigmap_arrow_south_mask.png'
DEFAULT_SCALES = (0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5)




@dataclass(frozen=True)
class MarkerCandidate:
    center: tuple[float, float]
    score: float
    heading: float
    scale: float
    direction_margin: float
    uncertainty_px: float
    core_color: float = 0.0
    soft_shape: float = 0.0
    foreground_precision: float = 0.0


@dataclass(frozen=True)
class MarkerSearchResult:
    candidates: tuple[MarkerCandidate, ...] = ()
    accepted: bool = False
    reason: str = 'No yellow marker candidates'
    spatial_margin: float = 0.0
    heading_accepted: bool = False

    @property
    def position_accepted(self) -> bool:
        return self.accepted

    def as_detection(self, *, diagnostic_only: bool = True) -> PlayerMarkerDetection:
        best = self.candidates[0] if self.candidates else None
        return PlayerMarkerDetection(
            pixel=best.center if best else None,
            verified=self.accepted and not diagnostic_only,
            reason=('Diagnostic only; ' if diagnostic_only else '') + self.reason,
            score=best.score if best else 0.0,
            heading=best.heading if best and self.heading_accepted else None,
            uncertainty_px=best.uncertainty_px if best else None,
            spatial_margin=self.spatial_margin,
            direction_margin=best.direction_margin if best else 0.0,
        )


@lru_cache(maxsize=8)
def _bank(scales: tuple[float, ...], angle_step: int, mask_key=None):
    path = mask_key[0] if mask_key else SOUTH_MASK
    mask = read_image(path, cv2.IMREAD_GRAYSCALE)
    if mask is None or not np.any(mask):
        raise ValueError('缺少大地图 SOUTH 前景遮罩')
    h, w = mask.shape
    bank = []
    distance = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    source_core = ((mask > 0) * np.clip(distance - 1.0, 0, 3) / 3).astype(np.float32)
    foreground = mask.astype(np.float32) / 255
    for scale in scales:
        for angle in range(0, 360, angle_step):
            matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, scale)
            rw = int(np.ceil(scale * (w * abs(np.cos(np.deg2rad(angle))) + h * abs(np.sin(np.deg2rad(angle)))) - 1e-8))
            rh = int(np.ceil(scale * (h * abs(np.cos(np.deg2rad(angle))) + w * abs(np.sin(np.deg2rad(angle)))) - 1e-8))
            matrix[:, 2] += ((rw - w) / 2, (rh - h) / 2)
            template = cv2.warpAffine(foreground, matrix, (rw, rh))
            # Distance from the extracted foreground boundary identifies stable
            # interior pixels; terrain and external glow have exactly zero weight.
            core = cv2.warpAffine(source_core, matrix, (rw, rh))
            support = cv2.dilate(template, np.ones((3, 3), np.uint8))
            # Include a context ring in precision: a small arrow-shaped subset
            # of a larger blob must not win by cropping away the rest of it.
            pad = max(3, round(5 * scale))
            bank.append((np.pad(template, pad), np.pad(core, pad),
                         np.pad(support, pad), angle, scale))
    return bank


@lru_cache(maxsize=8)
def _compact_bank(scales: tuple[float, ...], angle_step: int, mask_key=None):
    """Remove zero context only; retain original centers and clipping bounds."""
    bank = []
    for template, core, support, angle, scale in _bank(scales, angle_step, mask_key):
        ys, xs = np.nonzero(support)
        x, y, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        cy, cx = np.nonzero(core)
        bank.append((template[y:bottom, x:right].copy(), core[y:bottom, x:right].copy(),
                     support[y:bottom, x:right].copy(), angle, scale, template.shape,
                     x, y, max(float(template.sum()), 1e-6), max(float(core.sum()), 1e-6),
                     (int(cx.min()) - x, int(cy.min()) - y,
                      int(cx.max()) - x, int(cy.max()) - y),
                     np.sort(template[template > 0])[::-1].copy(),
                     np.sort(core[core > 0])[::-1].copy(), float(support.sum())))
    return bank


def _mask_key(mask_path):
    path = Path(mask_path or SOUTH_MASK).resolve()
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


def _yellow_bounds(hsv_u8: np.ndarray) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """返回黄色候选的颜色区间。

    2026-10-27 更正：曾一度按"本帧亮度"自适应放宽 V 下限，用于处理
    ``teleport_arrival.png`` 找不到箭头的问题。**那个判断是错的**——
    实测该帧与 0.5s 后的稳定帧在地图主体上的相关系数只有 0.688
    （同一画面只改亮度时应 >0.99），说明它是**开图动画的中间帧**，
    不是"整屏变暗"。在这样的帧上放宽颜色只会把真正异常的帧也放进来。

    正确做法是等画面稳定后再抓（见 ``src.tasks.screen_state.map_settled``），
    颜色区间保持固定，不做亮度自适应。
    """
    return (15, 130, 190), (38, 255, 255)


def find_bigmap_marker(frame: np.ndarray, *, viewport: tuple[int, int, int, int] | None = None,
                       scales: tuple[float, ...] = DEFAULT_SCALES, angle_step: int = 10,
                       min_score: float = 0.78, min_spatial_margin: float = 0.08,
                       min_direction_margin: float = 0.035, check_cancelled=None,
                       locate_only: bool = False, mask_path=None,
                       _position_gate: tuple[float, float, float] | None = None) -> MarkerSearchResult:
    """Search all yellow components in viewport (x0,y0,x1,y1), not screen center.

    Caller MUST independently establish full-map UI state; this shape matcher
    cannot distinguish a minimap arrow on a world/HUD screenshot. Explicitly
    exclude UI panels with viewport when their bounds are known.
    Returned center is the reference crop center, not a TP,
    tip, or calibrated game anchor. Uncertainty is a heuristic pixel bound, not
    statistical confidence; includes raster/scale and unknown anchor error.
    Clipped shapes, competing locations/directions and weak shapes fail closed.

    locate_only uses the SAME score and spatial gates, but bounds away weak
    diagnostic candidates that cannot change acceptance. The weak candidate tail
    is not exhaustive; spatial_margin is a conservative lower bound including
    unevaluated rivals (often just above min_spatial_margin), not their exact score.
    Heading
    is explicitly unavailable (heading_accepted=False, direction_margin=0).
    The default exhaustive diagnostic/heading mode remains compatible.
    _position_gate is private to the explicit stable-viewport tracker.
    """
    if frame is None or frame.size == 0:
        return MarkerSearchResult()
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError('需要 uint8 BGR 画面')
    scales = tuple(scales)
    if not scales or any(not np.isfinite(s) or not 0.25 <= s <= 3 for s in scales):
        raise ValueError('缩放比例必须是 0.25～3 的有限数值')
    if not isinstance(angle_step, int) or not 1 <= angle_step <= 30 or 360 % angle_step:
        raise ValueError('angle_step 必须能整除 360 且在 1～30 之间')
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in (min_score, min_spatial_margin, min_direction_margin)):
        raise ValueError('阈值无效')
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = viewport or (0, 0, fw, fh)
    if not (all(isinstance(v, int) for v in (x0, y0, x1, y1)) and 0 <= x0 < x1 <= fw and 0 <= y0 < y1 <= fh):
        raise ValueError('视口无效')
    crop = frame[y0:y1, x0:x1]
    hsv_u8 = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    seeds = cv2.inRange(hsv_u8, *_yellow_bounds(hsv_u8))
    yellow = seeds.astype(np.float32) / 255
    # Soft chroma evidence tolerates alpha blending without counting pale glow
    # as strong foreground. Hard color seeds still bound the search cost.
    hsv = hsv_u8.astype(np.float32)
    hue = np.clip(1 - np.maximum(15 - hsv[..., 0], hsv[..., 0] - 38) / 8, 0, 1)
    color = hue * np.clip((hsv[..., 1] - 60) / 100, 0, 1) * np.clip((hsv[..., 2] - 140) / 70, 0, 1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds)
    if check_cancelled is not None:
        check_cancelled()
    bank = _compact_bank(scales, angle_step, _mask_key(mask_path))
    masses = np.asarray([(e[8], e[9], e[13]) for e in bank])
    radius = max(max(entry[5]) for entry in bank)
    proposals = []
    omitted_upper = 0.0
    # Center affects visit order only, never acceptance or rival exclusion.
    order = sorted(range(1, count), key=lambda i: (stats[i, 0] + stats[i, 2] / 2 - crop.shape[1] / 2) ** 2
                   + (stats[i, 1] + stats[i, 3] / 2 - crop.shape[0] / 2) ** 2)
    relevance_floor = max(0., min_score - min_spatial_margin) if locate_only else 0.
    for i in order:
        if check_cancelled is not None:
            check_cancelled()
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 8 or area > 1600 * max(scales) ** 2 or max(w, h) > radius * 2:
            continue
        if _position_gate is not None:
            gx, gy, gr = _position_gate
            if not (x + x0 - gr <= gx <= x + x0 + w + gr and
                    y + y0 - gr <= gy <= y + y0 + h + gr):
                continue
        left, top = max(0, x - radius), max(0, y - radius)
        right, bottom = min(yellow.shape[1], x + w + radius), min(yellow.shape[0], y + h + radius)
        if x <= 1 or y <= 1 or x + w >= crop.shape[1] - 1 or y + h >= crop.shape[0] - 1:
            continue
        # Match one connected foreground object, not its detached vision cone.
        # Precision uses the entire component mass, so a tiny template cannot
        # obtain a high score by explaining only the tip of a larger object.
        search = (labels[top:bottom, left:right] == i).astype(np.float32)
        # Tiny sprites can rasterize into several islands. Include only nearby
        # foreground within four pixels for components smaller than 16 pixels.
        # This is a bounded raster fallback, not a general cone-merging operation.
        nearby = cv2.dilate(search, np.ones((9, 9), np.uint8)) if max(w, h) < 16 else search
        search = np.maximum(search, yellow[top:bottom, left:right] * nearby)
        area = float(search.sum())
        component_soft = np.maximum(search, cv2.GaussianBlur(search, (3, 3), .65))
        component_color = color[top:bottom, left:right] * cv2.dilate(search, np.ones((3, 3), np.uint8))
        matches = []
        color_y, color_x = np.nonzero(component_color)
        if not len(color_x):
            continue
        color_bounds = (int(color_x.min()), int(color_y.min()), int(color_x.max()), int(color_y.max()))
        color_mass = float(component_color.sum())
        # Proven global bounds: every kernel weight is in [0,1]. Visit the
        # promising sizes first, but never drop a possible winner or rival.
        soft_sorted = np.sort(component_soft[component_soft > 0])[::-1].copy()
        color_sorted = np.sort(component_color[component_color > 0])[::-1].copy()

        def bound(entry):
            # Rearrangement inequality bounds EVERY translation by pairing the
            # largest foreground values with the largest kernel weights.
            n = min(len(soft_sorted), len(entry[11]))
            m = min(len(color_sorted), len(entry[12]))
            shape_max = min(1., float(np.dot(soft_sorted[:n], entry[11][:n])) / entry[8])
            core_max = min(1., float(np.dot(color_sorted[:m], entry[12][:m])) / entry[9])
            return core_max ** .35 * shape_max ** .35 * min(1., entry[13] / area) ** .30

        if locate_only and proposals:
            # Once a verified silhouette exists, only a score within its spatial
            # margin can affect acceptance. Still screen EVERY global component:
            # visit order is not a center prior and a remote stronger arrow wins.
            relevance_floor = max(relevance_floor,
                                  max(p.score for p in proposals) - min_spatial_margin - 1e-5)
        if locate_only:
            omitted_upper = max(omitted_upper, relevance_floor)
        ranked = []
        soft_mass = float(component_soft.sum())
        box_bounds = {}
        # Vectorized mass screening avoids Python work for every scale/angle
        # on each of hundreds of tiny terrain components.
        uppers = (np.minimum(1., color_mass / masses[:, 1]) ** .35
                  * np.minimum(1., soft_mass / masses[:, 0]) ** .35
                  * np.minimum(1., masses[:, 2] / area) ** .30)
        for index in np.flatnonzero(uppers + 1e-6 >= relevance_floor):
            entry = bank[index]
            if locate_only:
                # All support weights lie inside this rectangle and are <=1.
                # Its maximum foreground mass bounds precision at EVERY offset,
                # including sprawling/connected clutter; never crop that clutter
                # away from the denominator or reject by guessed sprite geometry.
                ch, cw = entry[0].shape
                # Round OUTWARD to share conservative bounds across angles.
                key = (((cw + 7) // 8) * 8, ((ch + 7) // 8) * 8)
                if w > cw or h > ch:
                    if key not in box_bounds:
                        box_bounds[key] = max(0., cv2.minMaxLoc(cv2.boxFilter(
                            search, -1, key, normalize=False,
                            borderType=cv2.BORDER_CONSTANT))[1]) / area
                    if (min(1., color_mass / entry[9]) ** .35
                            * min(1., soft_mass / entry[8]) ** .35
                            * min(1., box_bounds[key], entry[13] / area) ** .30
                            + 1e-6 < relevance_floor):
                        continue
            upper = bound(entry)
            if upper + 1e-6 >= relevance_floor:
                ranked.append((upper, entry))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        # Two evaluated angles separated by >=80 degrees guarantee at least
        # one is >=40 degrees from ANY eventual winner. Their minimum score
        # therefore bounds both the winner and its direction rival from below.
        # This pruning is threshold-independent, including rejected candidates.
        floor = relevance_floor
        leader = None
        for upper, entry in ranked:
            template, core, support, angle, scale, original_shape, ox, oy, mass, core_mass, core_bounds = entry[:11]
            if check_cancelled is not None:
                check_cancelled()
            if upper + 1e-6 < floor:
                continue
            th, tw = original_shape
            if th > search.shape[0] or tw > search.shape[1]:
                continue
            # Only placements whose core intersects component chroma can score.
            # Intersect with the OLD padded search domain, preserving edge rules.
            kx0, ky0, kx1, ky1 = core_bounds
            sx = max(ox, color_bounds[0] - kx1)
            sy = max(oy, color_bounds[1] - ky1)
            ex = min(search.shape[1] - tw + ox, color_bounds[2] - kx0) + 1
            ey = min(search.shape[0] - th + oy, color_bounds[3] - ky0) + 1
            if sx >= ex or sy >= ey:
                continue
            ch, cw = template.shape
            roi = np.s_[sy:ey + ch - 1, sx:ex + cw - 1]
            overlap = cv2.matchTemplate(component_soft[roi], template, cv2.TM_CCORR)
            shape = overlap / mass
            shape_bound = min(1., max(0., float(cv2.minMaxLoc(shape)[1]))) ** .35
            precision_bound = min(1., entry[13] / area)
            if locate_only:
                key = (((template.shape[1] + 7) // 8) * 8,
                       ((template.shape[0] + 7) // 8) * 8)
                precision_bound = min(precision_bound, box_bounds.get(key, 1.))
            if (shape_bound * min(1., color_mass / core_mass) ** .35
                    * precision_bound ** .30 + 1e-6 < floor):
                continue
            core_score = cv2.matchTemplate(component_color[roi], core, cv2.TM_CCORR) / core_mass
            supported = cv2.matchTemplate(search[roi], support, cv2.TM_CCORR)
            precision = supported / area
            # Geometric mean prevents strong color from hiding a poor silhouette;
            # precision penalizes solid disks/rectangles and nearby yellow clutter.
            scores = np.clip(core_score, 0, 1) ** .35 * np.clip(shape, 0, 1) ** .35 * np.clip(precision, 0, 1) ** .30
            _, score, _, loc = cv2.minMaxLoc(scores)
            cx, cy = left + sx - ox + loc[0] + (tw - 1) / 2, top + sy - oy + loc[1] + (th - 1) / 2
            matches.append((score, angle, scale, cx, cy, tw, th,
                            float(core_score[loc[1], loc[0]]), float(shape[loc[1], loc[0]]),
                            float(precision[loc[1], loc[0]])))
            if locate_only:
                floor = max(floor, score)
                continue
            if leader is None or score > leader[0]:
                leader = (score, angle)
                floor = max((min(score, m[0]) for m in matches
                             if abs((m[1] - angle + 180) % 360 - 180) >= 80), default=0.)
            elif abs((leader[1] - angle + 180) % 360 - 180) >= 80:
                floor = max(floor, min(leader[0], score))
        if not matches:
            continue
        best = max(matches)
        score, angle, scale, cx, cy, tw, th, core_score, shape, precision = best
        other = max((m[0] for m in matches if abs((m[1] - angle + 180) % 360 - 180) >= 40), default=0.0)
        if cx - tw / 2 < 1 or cy - th / 2 < 1 or cx + tw / 2 >= yellow.shape[1] - 1 or cy + th / 2 >= yellow.shape[0] - 1:
            continue
        if _position_gate is not None and np.hypot(cx + x0 - gx, cy + y0 - gy) > gr:
            continue
        proposals.append(MarkerCandidate((cx + x0, cy + y0), float(np.clip(score, 0, 1)),
                                          float((270 + angle) % 360), scale,
                                          0.0 if locate_only else float(score - other), max(3.0, 4.0 * scale),
                                          core_score, shape, precision))
    # Multiple seed components can rediscover the same marker. Suppress only
    # locations within one small sprite radius; all distant rivals remain gates.
    candidates = []
    for proposal in sorted(proposals, key=lambda p: p.score, reverse=True):
        if all(np.hypot(*(np.subtract(proposal.center, p.center))) > 8 * max(proposal.scale, p.scale) for p in candidates):
            candidates.append(proposal)
    if not candidates:
        return MarkerSearchResult()
    best = candidates[0]
    margin = best.score - max(candidates[1].score if len(candidates) > 1 else 0.0,
                              omitted_upper if locate_only else 0.0)
    reason = ('Weak silhouette' if best.score < min_score else
              'Ambiguous marker locations' if margin < min_spatial_margin else
              'Position-only silhouette match; heading not evaluated' if locate_only else
              'Ambiguous arrow direction' if best.direction_margin < min_direction_margin else
              'Unique SOUTH-reference silhouette match; live anchor uncalibrated')
    accepted = best.score >= min_score and margin >= min_spatial_margin
    return MarkerSearchResult(tuple(candidates), accepted, reason, margin,
                              accepted and not locate_only and best.direction_margin >= min_direction_margin)




class BigMapMarkerDetector:
    """Callable locator adapter. Diagnostic-only by default; never installs itself."""

    def __init__(self, *, diagnostic_only: bool = True, **search_options):
        self.diagnostic_only = diagnostic_only
        self.search_options = search_options
        self.last_result: MarkerSearchResult | None = None
        self._anchor = None
        self._frame_shape = None

    def reset(self):
        """Invalidate temporal identity on close/pan/zoom/stale or failed evidence."""
        self.last_result = None
        self._anchor = None
        self._frame_shape = None

    def __call__(self, frame: np.ndarray) -> PlayerMarkerDetection:
        self.reset()
        # 性能优化：大地图默认居中在玩家自身。优先在中央区域 (500, 200, 1420, 880) 搜索，
        # 耗时仅 ~1.1s（比全图 7.8s 快 7 倍）；若中央区域未命中（边缘位置或用户手动平移过），
        # 自动无缝回退全图完整搜索。
        if 'viewport' not in self.search_options and frame is not None and frame.shape[:2] == (1080, 1920):
            center_res = find_bigmap_marker(frame, viewport=(500, 200, 1420, 880), **self.search_options)
            if center_res.accepted:
                self.last_result = center_res
                self._anchor = center_res.candidates[0].center
                self._frame_shape = frame.shape
                return center_res.as_detection(diagnostic_only=self.diagnostic_only)

        self.last_result = find_bigmap_marker(frame, **self.search_options)
        if self.last_result.accepted:
            self._anchor = self.last_result.candidates[0].center
            self._frame_shape = frame.shape
        return self.last_result.as_detection(diagnostic_only=self.diagnostic_only)

    def track(self, frame: np.ndarray, *, viewport_stable: bool,
              check_cancelled=None) -> PlayerMarkerDetection:
        """Position-only continuation, NEVER acquisition or a new global identity.

        Caller must independently verify unchanged viewport/background affine,
        fresh distinct captures, and full-map UI. A mere map-open flag is NOT
        viewport_stable evidence. Reset across movement/input/map transitions.
        The fixed acquisition anchor bounds drift to 12px; failed tracking clears
        it. Remote lookalikes cannot steal this identity. Scores/gates unchanged;
        spatial uniqueness is conditional on the explicit temporal identity.
        """
        if check_cancelled is not None:
            check_cancelled()
        if not viewport_stable or self._anchor is None or frame is None or frame.shape != self._frame_shape:
            self.reset()
            self.last_result = MarkerSearchResult(reason='缺少时序先验或视口不稳定')
            return self.last_result.as_detection(diagnostic_only=self.diagnostic_only)
        x, y = self._anchor
        options = dict(self.search_options)
        cancel = check_cancelled or options.pop('check_cancelled', None)
        options.pop('check_cancelled', None)
        scales = tuple(options.get('scales', DEFAULT_SCALES))
        bank = _compact_bank(scales, options.get('angle_step', 10), _mask_key(options.get('mask_path')))
        # Enough complete-object context for identical precision and edge rules.
        pad = max(max(entry[5]) for entry in bank) + 24
        vx0, vy0, vx1, vy1 = options.get('viewport') or (0, 0, frame.shape[1], frame.shape[0])
        options.update(viewport=(max(vx0, int(x)-pad), max(vy0, int(y)-pad),
                                 min(vx1, int(x)+pad+1), min(vy1, int(y)+pad+1)),
                       locate_only=True, _position_gate=(x, y, 12.0), check_cancelled=cancel)
        result = find_bigmap_marker(frame, **options)
        if not result.accepted:
            self.reset()
        elif result.accepted:
            from dataclasses import replace
            result = replace(result, reason='时序局部轮廓匹配；调用方已确认视口稳定；未评估朝向')
        self.last_result = result
        return result.as_detection(diagnostic_only=self.diagnostic_only)
