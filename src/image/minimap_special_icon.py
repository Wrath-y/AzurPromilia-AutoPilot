"""Pure image evidence for special (purple rabbit/cross/pad), egg and puzzle icons.

The blue minimap rim is not purple; nearby gold terrain is not an egg's interior.
Eggs require an oval white shell enclosing a connected gold mass. Puzzle exclusion
requires the white rabbit's paired eye holes, not merely absence of purple.
Special glare retains a small local purple remnant; ambiguous glare is not proof
of an egg or puzzle. These are bounded image heuristics, not creature identity.

Replay sources: user case1_clear/case2_occluded (one special under two glow phases),
case3_egg, the original special_kibo_world_source and persisted patrol evidence.
No claim of calibration on unseen glow phases, resolutions or icon variants.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import cv2
import numpy as np

MINIMAP_RADIUS_PX = 84.8
CENTER = (144.5, 123)  # 1080p 基准；84.8px 为扣除8px渐隐环的有效半径


def minimap_icon_geometry(width, height):
    """Shared image geometry for both glyph types; no world-coordinate claim."""
    return ((width * CENTER[0] / 1920, height * CENTER[1] / 1080),
            MINIMAP_RADIUS_PX * height / 1080)


def minimap_icon_edge_clamped(pixel_offset, *, scale=1.0):
    """Conservative visual rim support, separate from the domain's 45m gate."""
    return math.hypot(*pixel_offset) + 15 * scale >= (MINIMAP_RADIUS_PX - 3) * scale


#: Real glyphs are drawn no farther than ~69px from the centre (rim-clamped,
#: fixture 68..69px); 78px leaves room for a glow-shifted centroid. Recorded
#: 84..88px hits were rim glow / water ripple outside the drawn disc.
ICON_MAX_RADIAL_PX = 78.
#: The player cursor and its glow occupy the centre (recorded hits 0.5..3px). A
#: real special this close was already seen farther out on the approach.
ICON_MIN_RADIAL_PX = 9.


def minimap_icon_rejection(center, frame_shape):
    """Return why a minimap centre cannot be a drawn glyph, or None if plausible."""
    height, width = frame_shape[:2]
    scale = height / 1080.0
    try:
        cx, cy = map(float, center)
    except (TypeError, ValueError):
        return "invalid_center"
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return "invalid_center"
    radial = math.dist((cx, cy), (width * CENTER[0] / 1920, height * CENTER[1] / 1080))
    if radial > ICON_MAX_RADIAL_PX * scale:
        return "outside_disc"
    if radial < ICON_MIN_RADIAL_PX * scale:
        return "player_cursor"
    return None


@dataclass(frozen=True)
class MinimapIconObservation:
    center: tuple[float, float]        # 帧绝对像素
    pixel_offset: tuple[float, float]  # 相对小地图中心
    bearing_deg: float                 # 自北顺时针：北 0° / 东 90°
    edge_clamped: bool
    confidence: float
    mode: str                          # 'clear' / 'occluded'


def _purple_mask(bgr, hsv):
    # HSV H100 includes the cyan/blue map rim and sky. The red/green balance
    # keeps lavender (including the two visible pixels in case2), not that rim.
    h, s, v = cv2.split(hsv)
    _, g, r = cv2.split(bgr[:, :, :3])
    return ((h >= 108) & (h <= 155) & (s >= 65) & (v >= 140) &
            (r.astype(np.float32) >= .80 * g))


def _purple_glare_mask(bgr, hsv):
    """强爆光相位下的低饱和淡紫残迹（公测呼吸闪烁峰值会把紫色冲淡到 S=32..64）。"""
    h, s, v = cv2.split(hsv)
    _, g, r = cv2.split(bgr[:, :, :3])
    return ((h >= 108) & (h <= 165) & (s >= 32) & (v >= 130) &
            (r.astype(np.float32) >= .78 * g))


def _has_golden_starburst_aura(bgr, hsv, center, scale):
    """区分「呼吸爆光中的特殊奇波」与普通白色解谜兔：前者外圈有明显暖金光晕与淡紫残迹。"""
    yy, xx = np.ogrid[:hsv.shape[0], :hsv.shape[1]]
    d2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
    ring = (d2 >= (6 * scale) ** 2) & (d2 <= (28 * scale) ** 2)
    inner = (d2 >= (5 * scale) ** 2) & (d2 <= (18 * scale) ** 2)
    if not ring.any() or not inner.any():
        return False
    h_ch, s_ch, v_ch = cv2.split(hsv)
    warm = (h_ch >= 10) & (h_ch <= 50) & (s_ch >= 30) & (v_ch >= 110)
    warm_strong = (h_ch >= 10) & (h_ch <= 45) & (s_ch >= 40) & (v_ch >= 160)
    if float(warm[ring].mean()) < 0.50 or float(warm_strong[inner].mean()) < 0.42:
        return False
    local_g = _purple_glare_mask(bgr, hsv) & (d2 <= (18 * scale) ** 2)
    return int(local_g.sum()) >= max(2, round(2 * scale * scale))


#: Largest local purple component (r=13px) above which the gold/blue boss colour
#: rule is NOT allowed to exclude. The special glyph's own periwinkle body, rainbow
#: pad and gold star satisfy that colour rule; the real boss portrait (grey beast in
#: a gold flame mane) has 0 purple. Fixture special: 104/105 clean, 29..40 under a
#: gold .2 glow; real boss 0. A gold .3 glow (5..6) stays a known boss-side loss.
BOSS_MAX_LOCAL_PURPLE = 12
#: Purple inside a puzzle rabbit's own convex hull above which it is the special
#: glyph washed white by its breathing glow (fixture: 29..105 at white/lavender
#: .3..0.6), not a white puzzle rabbit (595 recorded: max 15, a rabbit on
#: blue-purple flower petals; every other one 0).
PUZZLE_MAX_HULL_PURPLE = 24


def _local_purple_area(bgr, hsv, center, scale):
    # Thirteen pixels covers the rabbit itself, not the rim/terrain 18..42px away.
    r = 13 * scale
    cx, cy = center
    x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
    x1, y1 = min(bgr.shape[1], math.ceil(cx + r)), min(bgr.shape[0], math.ceil(cy + r))
    mask = _purple_mask(bgr[y0:y1, x0:x1], hsv[y0:y1, x0:x1])
    if mask.size == 0:
        return 0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask &= (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0


def _has_local_purple(bgr, hsv, center, scale):
    return _local_purple_area(bgr, hsv, center, scale) >= max(2, round(2 * scale * scale))


def _egg_shells(bgr, scale, *, world=False):
    """Return (center, white area, INNER gold area, bbox) in crop coordinates.

    Dim and bright shell masks handle shaded shell edges without treating nearby
    terrain as part of the rabbit. A convex hull only bridges anti-aliased shell
    gaps: gold must also have actual white on its left, right, top AND bottom.
    Large connected interior gold and a white oval perimeter distinguish it from
    the two tiny terrain-coloured eye holes of a white puzzle rabbit.
    """
    hsv = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    gold = (h >= 15) & (h <= 38) & (s >= 70) & (v >= 130)
    bright = (s <= 90) & (v >= 205)
    area_scale = scale * scale
    out = []
    for level in (170, 190, 205):
        white = (s <= 90) & (v >= level)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
        for i in range(1, n):
            x, y, w, bh, area = map(int, stats[i])
            if not (80 if world else 45) * area_scale <= area <= (2200 if world else 650) * area_scale:
                continue
            if not (.55 <= w / max(1, bh) <= 1.12 and
                    (17 if world else 10) * scale <= w <= (46 if world else 28) * scale and
                    (22 if world else 15) * scale <= bh <= (58 if world else 34) * scale):
                continue
            shell = (labels[y:y + bh, x:x + w] == i).astype(np.uint8)
            # World shells are neutral white, not pink/yellow stained glass.
            # Minimap glow can tint the shell, so do not impose this on glare.
            if world and float((s[y:y + bh, x:x + w][shell.astype(bool)] <= 40).mean()) < .60:
                continue
            contours, _ = cv2.findContours(shell, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = np.zeros_like(shell)
            cv2.fillConvexPoly(hull, cv2.convexHull(np.concatenate(contours)), 1)
            hull_area = int(hull.sum())
            if hull_area < .60 * w * bh or int(bright[y:y + bh, x:x + w].sum()) < .18 * hull_area:
                continue
            margin = max(1, round(scale))
            inner = cv2.erode(hull, np.ones((2 * margin + 1,) * 2, np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
            core = cv2.erode(hull, np.ones((4 * margin + 1,) * 2, np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
            perimeter = hull.astype(bool) & ~core
            if not perimeter.any() or float(shell[perimeter].mean()) < .65:
                continue
            inside_gold = gold[y:y + bh, x:x + w] & inner
            gn, gl, gs, gc = cv2.connectedComponentsWithStats(inside_gold.astype(np.uint8), 8)
            if gn <= 1:
                continue
            j = 1 + int(np.argmax(gs[1:, cv2.CC_STAT_AREA]))
            _, _, gw, gh, ga = map(int, gs[j])
            gx, gy = gc[j]
            if (ga < max((25 if world else 12) * area_scale, .12 * hull_area) or
                    not .32 <= gx / w <= .68 or not .30 <= gy / bh <= .78 or
                    not .22 <= gw / w <= .75 or not .25 <= gh / bh <= .75 or
                    ga < .45 * gw * gh):
                continue
            enclosed = (np.maximum.accumulate(shell, axis=1) &
                        np.maximum.accumulate(shell[:, ::-1], axis=1)[:, ::-1] &
                        np.maximum.accumulate(shell, axis=0) &
                        np.maximum.accumulate(shell[::-1], axis=0)[::-1]).astype(bool)
            if int((enclosed & (gl == j)).sum()) < .78 * ga:
                continue
            center = (x + w / 2, y + bh / 2)
            if _has_local_purple(bgr, hsv, center, scale):
                continue  # contradictory purple/glare: keep as suspected special
            if all(math.dist(center, item[0]) > 8 * scale for item in out):
                out.append((center, area, ga, (x, y, w, bh)))
    return out


def _puzzle_rabbits(bgr, scale):
    """Conservative white rabbit evidence: a head with two small aligned eye holes."""
    hsv = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] <= 90) & (hsv[:, :, 2] >= 205)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, bh, area = map(int, stats[i])
        if not (70 * scale * scale <= area <= 550 * scale * scale and
                10 * scale <= w <= 25 * scale and 14 * scale <= bh <= 34 * scale):
            continue
        shell = (labels[y:y + bh, x:x + w] == i).astype(np.uint8)
        contours, hierarchy = cv2.findContours(shell, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = []
        for j, contour in enumerate(contours):
            if hierarchy[0, j, 3] < 0:
                continue
            hx, hy, hw, hh = cv2.boundingRect(contour)
            if (.10 * w <= hw <= .36 * w and .08 * bh <= hh <= .28 * bh and
                    .8 * scale * scale <= cv2.contourArea(contour) <= .07 * area):
                holes.append((hx + hw / 2, hy + hh / 2))
        for a in holes:
            for b in holes:
                if not (.25 * w <= b[0] - a[0] <= .65 * w and
                        abs(a[1] - b[1]) <= 2 * scale and
                        .25 * w <= (a[0] + b[0]) / 2 <= .75 * w):
                    continue
                eye_y = int((a[1] + b[1]) / 2)
                # Solid white face around both eyes, not two arbitrary holes in text.
                face = shell[max(0, eye_y - round(3 * scale)):
                             min(bh, eye_y + round(4 * scale))]
                if face.size and float(face.mean()) >= .60:
                    out.append(((x + w / 2, y + bh / 2), (x, y, w, bh)))
                    break
            else:
                continue
            break
    return out


def _hull_purple(bgr, hsv, box, scale):
    """Purple pixels inside the convex hull of the white body occupying ``box``."""
    x, y, w, h = box
    sub_hsv = hsv[y:y + h, x:x + w]
    white = ((sub_hsv[:, :, 1] <= 90) & (sub_hsv[:, :, 2] >= 205)).astype(np.uint8)
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    hull = np.zeros_like(white)
    cv2.drawContours(hull, [cv2.convexHull(np.vstack(contours))], -1, 1, -1)
    purple = _purple_mask(bgr[y:y + h, x:x + w], sub_hsv)
    return int((purple & hull.astype(bool)).sum())


def _boss_portrait(hsv, local, scale):
    """Round boss portrait: grey/white disc (r<=24) wrapped by a blue/teal dragon (r 18..32).

    Separates the blue dragon-frame boss (whose scales ARE purple) from the special
    glyph. Recorded dragon boss: ring blue 603..630, grey disc 473..484. Fixture
    special incl. white/gold/lavender glows: ring blue <=76, grey disc <=221.
    """
    lx, ly = local
    yy, xx = np.mgrid[0:hsv.shape[0], 0:hsv.shape[1]]
    d = np.hypot(xx - lx, yy - ly)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blue = (h >= 85) & (h <= 125) & (s >= 60) & (v >= 120)
    if int((blue & (d >= 18 * scale) & (d <= 32 * scale)).sum()) < 300 * scale * scale:
        return False
    grey = ((s <= 45) & (v >= 165) & (d <= 24 * scale)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(grey, 8)
    return n > 1 and int(stats[1:, cv2.CC_STAT_AREA].max()) >= 300 * scale * scale


def _is_dragon_boss(roi, hsv, local, scale):
    """检测龙形金框普通 boss 图标（非传送 boss，蓝芯+外圈龙形金框）。"""
    if roi.size == 0:
        return False
    lx, ly = local
    # 1) 蓝芯区域：H: 88..126, S: 35..145, V: 125..225
    mblue = ((hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 126) &
             (hsv[:, :, 1] >= 35) & (hsv[:, :, 1] <= 145) &
             (hsv[:, :, 2] >= 125) & (hsv[:, :, 2] <= 225))
    yy, xx = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
    near_core = ((xx - lx) ** 2 + (yy - ly) ** 2) <= (16 * scale) ** 2
    blue_area = int((mblue & near_core).sum())
    if blue_area < 50 * scale * scale:
        return False
    # 蓝芯质心
    by, bx = np.where(mblue & near_core)
    bcx, bcy = float(bx.mean()), float(by.mean())
    # 2) 外围龙形金框环带：半径 16..29 * scale
    dist_sq = (xx - bcx) ** 2 + (yy - bcy) ** 2
    outer_ring = (dist_sq >= (16 * scale) ** 2) & (dist_sq <= (29 * scale) ** 2)
    gold = ((hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 38) &
            (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 115))
    gold_in_ring = int((gold & outer_ring).sum())
    ring_total = int(outer_ring.sum())
    if ring_total == 0:
        return False
    gold_ratio = gold_in_ring / ring_total
    return gold_in_ring >= 70 * scale * scale and gold_ratio >= 0.12


def classify_minimap_candidate(frame, center, *, world_visible=True):
    """Classify one absolute screen center: special / egg / puzzle / boss / unknown.

    'special' means local purple evidence, NOT confirmed creature identity.
    Only egg/puzzle/boss are exclusion evidence; unknown (including total glare) is
    deliberately not a negative. Pass the SAME frame as the observed center.
    """
    if (not world_visible or frame is None or getattr(frame, "ndim", 0) != 3 or
            frame.shape[2] < 3):
        return "unknown"
    height, width = frame.shape[:2]
    scale = height / 1080.0
    cx, cy = map(float, center)
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return "unknown"
    map_center = (width * CENTER[0] / 1920, height * CENTER[1] / 1080)
    if math.dist((cx, cy), map_center) > (MINIMAP_RADIUS_PX + 6) * scale:
        return "unknown"
    r = 30 * scale
    x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
    x1, y1 = min(width, math.ceil(cx + r)), min(height, math.ceil(cy + r))
    roi = frame[y0:y1, x0:x1, :3]
    if roi.size == 0:
        return "unknown"
    local = (cx - x0, cy - y0)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    purple_area = _local_purple_area(roi, hsv, local, scale)
    # Colour-only boss rule: the special glyph itself passes it, so strong local
    # purple vetoes the boss exclusion -- unless the round portrait structure is
    # there (the blue dragon frame has purple scales of its own).
    if _is_dragon_boss(roi, hsv, local, scale) and (
            purple_area < BOSS_MAX_LOCAL_PURPLE * scale * scale or
            _boss_portrait(hsv, local, scale)):
        return "boss"
    for _, _, _, (x, y, w, h) in _egg_shells(roi, scale):
        if x - 2 * scale <= local[0] <= x + w + 2 * scale and y - 2 * scale <= local[1] <= y + h + 2 * scale:
            return "egg"
    for _, (x, y, w, h) in _puzzle_rabbits(roi, scale):
        if not (x - 2 * scale <= local[0] <= x + w + 2 * scale and
                y - 2 * scale <= local[1] <= y + h + 2 * scale):
            continue
        # A breathing white glow turns the special body into a white rabbit with
        # two dark eyes; its purple survives inside the silhouette, or a strong
        # golden starburst aura surrounds it at peak whiteout.
        if (_hull_purple(roi, hsv, (x, y, w, h), scale) > PUZZLE_MAX_HULL_PURPLE * scale * scale
                or _has_golden_starburst_aura(roi, hsv, local, scale)):
            continue
        return "puzzle"
    if purple_area >= max(2, round(2 * scale * scale)):
        return "special"
    return "unknown"


def can_exclude_special_minimap(frame, center, *, world_visible=True):
    """True ONLY for a clear egg/puzzle/boss at this center, never for absent evidence."""
    return classify_minimap_candidate(frame, center, world_visible=world_visible) in ("egg", "puzzle", "boss")


def _candidate_rejection(frame, center):
    """Position first (cheap), then the egg/puzzle/boss exclusion classes."""
    reason = minimap_icon_rejection(center, frame.shape)
    if reason is not None:
        return reason
    kind = classify_minimap_candidate(frame, center)
    return kind if kind in ("egg", "puzzle", "boss") else None


def detect_special_minimap(frame, *, world_visible=True, rejected=None):
    """检测小地图上的特殊奇波紫标记;返回 MinimapIconObservation 列表。

    ``rejected``：可选 list；通过形状门槛、但被位置或排除类别否决的候选以
    ``(center, mode, reason)`` 追加进去，供候选快照复查（不影响返回值）。
    """
    if not world_visible or frame is None or getattr(frame, "ndim", 0) != 3:
        return []
    height, width = frame.shape[:2]
    scale = height / 1080.0
    cx, cy = width * CENTER[0] / 1920, height * CENTER[1] / 1080
    radius = MINIMAP_RADIUS_PX * scale
    x0, y0 = max(0, int(cx - radius - 26 * scale)), max(0, int(cy - radius - 30 * scale))
    x1 = min(width, math.ceil(cx + radius + 26 * scale))
    y1 = min(height, math.ceil(cy + radius + 6 * scale))
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
    rcx, rcy = cx - x0, cy - y0
    disc = ((xx - rcx) ** 2 + (yy - rcy) ** 2) <= (radius + 4 * scale) ** 2

    purple = _purple_mask(roi, hsv) & disc
    purple_glare = _purple_glare_mask(roi, hsv) & disc
    orange = ((hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 25) &
              (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 140) & disc)

    def polar(gx, gy, mode, confidence):
        px, py = gx + x0, gy + y0
        dx, dy = px - cx, py - cy
        return MinimapIconObservation(
            center=(px, py), pixel_offset=(dx, dy),
            bearing_deg=math.degrees(math.atan2(dx, -dy)) % 360,
            edge_clamped=minimap_icon_edge_clamped((dx, dy), scale=scale),
            confidence=confidence, mode=mode)

    out = []
    oy2, ox2 = np.nonzero(orange)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(
        purple.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw, bh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        if not (24 * scale * scale <= area <= 450 * scale * scale and
                5 * scale <= bw <= 30 * scale and 7 * scale <= bh <= 34 * scale):
            continue
        # A clear rabbit has a genuinely purple part as well as a blue-lit side.
        # Blue rim/wing overlays have none; glare uses the separate recall path.
        if int(((labels == i) & (hsv[:, :, 0] >= 120)).sum()) < max(3, round(4 * scale * scale)):
            continue
        gx, gy = float(cents[i][0]), float(cents[i][1])
        # The multicolour pad is immediately BELOW the purple body, not merely
        # orange terrain within a broad 34px window.
        near = int(((np.abs(ox2 - gx) < 13 * scale) &
                    (oy2 > gy + 2 * scale) &
                    (oy2 - gy < 20 * scale)).sum())
        if near < 8 * scale * scale:
            continue
        reason = _candidate_rejection(frame, (gx + x0, gy + y0))
        if reason is not None:
            if rejected is not None:
                rejected.append(((gx + x0, gy + y0), "clear", reason))
            continue
        out.append(polar(gx, gy, "clear", min(1.0, area / (300.0 * scale * scale))))

    # L2 遮挡帧：白核 + 暖环 + LOCAL 紫残迹（公测呼吸峰值星芒可达 ~810 px^2，
    # 且白光会把紫色冲淡到低饱和淡紫）。Also search when another clear icon exists.
    white_core = (hsv[:, :, 2] >= 245) & disc
    warm = ((hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 50) &
            (hsv[:, :, 1] >= 30) & (hsv[:, :, 2] >= 110) & disc)
    warm_strong = ((hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 45) &
                   (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 160) & disc)
    wn, _, wst, wc = cv2.connectedComponentsWithStats(
        white_core.astype(np.uint8), connectivity=8)
    for i in range(1, wn):
        area = int(wst[i, cv2.CC_STAT_AREA])
        w, h = int(wst[i, cv2.CC_STAT_WIDTH]), int(wst[i, cv2.CC_STAT_HEIGHT])
        if not 30 * scale * scale <= area <= 950 * scale * scale:
            continue
        aspect = w / max(1, h)
        if not 0.5 <= aspect <= 2.0:
            continue
        gx, gy = float(wc[i][0]), float(wc[i][1])
        d2 = (xx - gx) ** 2 + (yy - gy) ** 2
        ring = (d2 >= (6 * scale) ** 2) & (d2 <= (30 * scale) ** 2) & disc
        if ring.sum() == 0:
            continue
        warm_ring_val = float(warm[ring].mean())
        if warm_ring_val < 0.24:
            continue
        local = purple & (d2 <= (13 * scale) ** 2)
        pn, _, ps, _ = cv2.connectedComponentsWithStats(local.astype(np.uint8), 8)
        resid = int(ps[1:, cv2.CC_STAT_AREA].max()) if pn > 1 else 0
        ok = resid >= max(2, round(2 * scale * scale))
        if not ok and warm_ring_val >= 0.50 and 0.72 <= aspect <= 1.38:
            local_g = purple_glare & (d2 <= (18 * scale) ** 2)
            gn, _, gs, _ = cv2.connectedComponentsWithStats(local_g.astype(np.uint8), 8)
            g_resid = int(gs[1:, cv2.CC_STAT_AREA].max()) if gn > 1 else 0
            inner = (d2 >= (5 * scale) ** 2) & (d2 <= (18 * scale) ** 2) & disc
            warm_in = float(warm_strong[inner].mean()) if inner.any() else 0.0
            if g_resid >= max(2, round(2 * scale * scale)) and warm_in >= 0.42:
                ok = True
            elif area >= 220 * scale * scale and warm_in >= 0.55 and int(local_g.sum()) >= 1:
                ok = True
        if not ok:
            continue
        center = (gx + x0, gy + y0)
        if any(math.dist(center, item.center) < 26 * scale for item in out):
            continue
        reason = _candidate_rejection(frame, center)
        if reason is not None:
            if rejected is not None:
                rejected.append((center, "occluded", reason))
            continue
        out.append(polar(gx, gy, "occluded", min(1.0, 0.3 + resid / (40.0 * scale * scale))))
    return out


_SPECIAL_WORLD_TEMPLATES: dict[float, tuple[np.ndarray, np.ndarray]] = {}


def _get_special_world_template(scale: float):
    key = round(scale, 3)
    if key in _SPECIAL_WORLD_TEMPLATES:
        return _SPECIAL_WORLD_TEMPLATES[key]
    from pathlib import Path
    candidates = [
        Path(__file__).resolve().parents[2] / "assets" / "map" / "special_world_buoy_rgba.png",
        Path.cwd() / "assets" / "map" / "special_world_buoy_rgba.png",
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return None
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] < 4:
        return None
    th = max(12, round(raw.shape[0] * scale))
    tw = max(10, round(raw.shape[1] * scale))
    resized = cv2.resize(raw, (tw, th), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    bgr = resized[:, :, :3]
    mask = (resized[:, :, 3] >= 200).astype(np.uint8) * 255
    _SPECIAL_WORLD_TEMPLATES[key] = (bgr, mask)
    return _SPECIAL_WORLD_TEMPLATES[key]


def detect_world_marker(frame, *, world_visible=True):
    """世界画面紫奇波浮标检测（两阶段极速检索：半分辨率颜色连通域初筛 + 原分辨率多尺度带掩码高清模板匹配）。

    Returns:
        [(center_xy, score_or_area)] —— 浮标是屏幕空间 3D 指示器；下游由 OCR 距离严格复核。
    """
    if not world_visible or frame is None or getattr(frame, "ndim", 0) != 3:
        return []
    height, width = frame.shape[:2]
    if height < 400 or width < 400:
        return []
    sy, sx = height / 1080.0, width / 1920.0
    rx0, ry0 = max(0, int(40 * sx)), max(0, int(70 * sy))
    rx1, ry1 = min(width, int(1890 * sx)), min(height, int(960 * sy))

    def _in_ui_excl(cx: float, cy: float) -> bool:
        if cy < 245 * sy and cx < 275 * sx:
            return True
        if cy < 115 * sy and cx > 1280 * sx:
            return True
        if 200 * sy < cy < 470 * sy and cx > 1700 * sx:
            return True
        if cy > 940 * sy or (cy > 630 * sy and cx > 1440 * sx):
            return True
        return False

    raw_hits = []
    tpls = []
    if rx1 - rx0 >= 40 and ry1 - ry0 >= 40:
        roi_full = frame[ry0:ry1, rx0:rx1, :3]
        fh, fw = roi_full.shape[:2]
        roi = cv2.resize(roi_full, (fw // 2, fh // 2), interpolation=cv2.INTER_AREA)
        rh, rw = roi.shape[:2]
        # 阶段一：半分辨率紫/洋红连通域快速初筛（适度放宽低饱和/远距雾化容忍，仍由阶段二掩码模板严格把关）
        hsv_half = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        purple_h = ((hsv_half[:, :, 0] >= 112) & (hsv_half[:, :, 0] <= 162) &
                    (hsv_half[:, :, 1] >= 42) & (hsv_half[:, :, 2] >= 85))
        n_c, _, stats_c, cents_c = cv2.connectedComponentsWithStats(purple_h.astype(np.uint8), connectivity=8)
        cands = []
        for idx in range(1, n_c):
            area_c = int(stats_c[idx, cv2.CC_STAT_AREA])
            bw_c = int(stats_c[idx, cv2.CC_STAT_WIDTH])
            bh_c = int(stats_c[idx, cv2.CC_STAT_HEIGHT])
            if not (4 <= area_c <= 460 and bw_c <= 40 and bh_c <= 44):
                continue
            gx_h, gy_h = float(cents_c[idx][0]), float(cents_c[idx][1])
            cx_f, cy_f = gx_h * 2.0 + rx0, gy_h * 2.0 + ry0
            if _in_ui_excl(cx_f, cy_f):
                continue
            cands.append((abs(area_c - 65), gx_h, gy_h))
        cands.sort(key=lambda t: t[0])
        uniq_cands = []
        for _d, gx_h, gy_h in cands:
            if all(math.hypot(gx_h - ox, gy_h - oy) > 16.0 for ox, oy in uniq_cands):
                uniq_cands.append((gx_h, gy_h))
            if len(uniq_cands) >= 20:
                break
        # 阶段二：原分辨率局部多尺度带掩码模板匹配（1.00 优先 + 高分/极低分早停，大幅降耗）
        patch_r = max(32, int(round(40 * sy)))
        tpls = [t for t in (_get_special_world_template(sy * s) for s in (1.00, 0.92, 1.08, 0.84)) if t is not None]
        for gx_h, gy_h in uniq_cands:
            gx_f, gy_f = gx_h * 2.0, gy_h * 2.0
            px0 = max(0, int(round(gx_f)) - patch_r)
            py0 = max(0, int(round(gy_f)) - patch_r)
            px1 = min(fw, int(round(gx_f)) + patch_r)
            py1 = min(fh, int(round(gy_f)) + patch_r)
            patch = roi_full[py0:py1, px0:px1]
            best_score, best_xy, best_th, best_tw = -1.0, None, 31, 25
            for s_idx, (tpl_bgr, tpl_mask) in enumerate(tpls):
                th, tw = tpl_bgr.shape[:2]
                if patch.shape[0] < th + 1 or patch.shape[1] < tw + 1:
                    continue
                res = cv2.matchTemplate(patch, tpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tpl_mask)
                res = np.where(np.isfinite(res), res, -1.0)
                _, mx, _, loc = cv2.minMaxLoc(res)
                if np.isfinite(mx) and mx > best_score:
                    best_score = float(mx)
                    best_xy = (float(px0 + loc[0] + tw / 2.0 + rx0),
                               float(py0 + loc[1] + th / 2.0 + ry0))
                    best_th, best_tw = th, tw
                if s_idx == 0 and (best_score >= 0.80 or best_score < 0.38):
                    break
            if best_xy is not None and not _in_ui_excl(best_xy[0], best_xy[1]):
                if best_score >= 0.65:
                    raw_hits.append((best_xy, round(best_score, 4)))
                elif best_score >= 0.60:
                    # 轻度背光/半遮挡时，若下方存在清晰白色距离文字带则予以放行
                    cx_b, cy_b = best_xy
                    by0 = min(height, int(cy_b + best_th * 0.45) + int(4 * sy))
                    by1 = min(height, int(cy_b + best_th * 0.45) + int(46 * sy))
                    bx0 = max(0, int(cx_b - best_tw * 0.7) - int(14 * sx))
                    bx1 = min(width, int(cx_b + best_tw * 0.7) + int(14 * sx))
                    band_bgr = frame[by0:by1, bx0:bx1, :3]
                    if band_bgr.size > 0:
                        bhsv = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2HSV)
                        wcnt = int(((bhsv[:, :, 2] >= 220) & (bhsv[:, :, 1] <= 70)).sum())
                        if wcnt >= 20 * sy * sx:
                            raw_hits.append((best_xy, round(best_score, 4)))
    if raw_hits:
        raw_hits.sort(key=lambda item: item[1], reverse=True)
        out = []
        dedup_r = max(20.0, 28.0 * sy)
        for center, score in raw_hits:
            if all(math.hypot(center[0] - oc[0], center[1] - oc[1]) > dedup_r for oc, _ in out):
                out.append((center, score))
            if len(out) >= 4:
                break
        return out
    # 仅在模板资源缺失时才启用旧纯颜色结构兜底，避免正常情况下背景误报漏入
    if tpls or rx1 - rx0 < 40 or ry1 - ry0 < 40:
        return []
    purple_strict = ((hsv_half[:, :, 0] >= 108) & (hsv_half[:, :, 0] <= 142) &
                     (hsv_half[:, :, 1] >= 75) & (hsv_half[:, :, 2] >= 100))
    warm_h = (((hsv_half[:, :, 0] <= 26) | (hsv_half[:, :, 0] >= 168)) &
              (hsv_half[:, :, 1] >= 75) & (hsv_half[:, :, 2] >= 115))
    white_h = (hsv_half[:, :, 2] >= 235) & (hsv_half[:, :, 1] <= 60)
    n, _, stats, cents = cv2.connectedComponentsWithStats(warm_h.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        gx_h, gy_h = float(cents[i][0]), float(cents[i][1])
        bx_h = int(stats[i, cv2.CC_STAT_LEFT])
        by_h = int(stats[i, cv2.CC_STAT_TOP])
        cx_f, cy_f = gx_h * 2.0 + rx0, gy_h * 2.0 + ry0
        if _in_ui_excl(cx_f, cy_f):
            continue
        if not (10 * sy * sx <= area <= 65 * sy * sx and 0.5 <= bw / max(1, bh) <= 2.5):
            continue
        y0 = max(0, by_h - int(28 * sy))
        xa = max(0, bx_h - 4)
        xb = min(rw, bx_h + bw + 4)
        win = purple_strict[y0:by_h, xa:xb]
        if int(win.sum()) < 26 * sy * sx:
            continue
        rows = win.sum(axis=1)
        nz = np.nonzero(rows > 1)[0]
        if len(nz) == 0 or (by_h - (y0 + int(nz[-1]))) > 8 * sy:
            continue
        ax0 = min(rw, bx_h + bw)
        ax1 = min(rw, bx_h + bw + int(22 * sx))
        wv = white_h[max(0, by_h - int(15 * sy)):by_h + bh + int(15 * sy), ax0:ax1]
        has_arrow = 6 * sy * sx <= int(wv.sum()) <= 70 * sy * sx
        if not has_arrow:
            continue
        out.append(((round(cx_f), round(cy_f)), area * 4))
    out.sort(key=lambda item: item[1], reverse=True)
    return out[:2]


_DISTANCE_RE = re.compile(r"^(\d{1,3})\s*m$")


def find_distance_labels(frame, ocr_results):
    """从 OCR 结果里筛出奇波追踪浮标的距离标签（如「75m」）。

    ocr_results: 框架 ``ocr()`` 返回的 box 列表（含 x/y/width/height/name）。
    纯数字+单位 m、1..999,宽度/高度比例约束排除长句。
    """
    out = []
    for r in ocr_results or []:
        text = (getattr(r, "name", "") or "").strip().lower()
        m = _DISTANCE_RE.match(text)
        if not m:
            continue
        w, h = float(getattr(r, "width", 0)), float(getattr(r, "height", 0))
        if not 8 <= h <= 40 or not 1.0 <= w / max(1.0, h) <= 6.0:
            continue
        out.append(((float(r.x) + w / 2, float(r.y) + h / 2), int(m.group(1))))
    return out


def verify_marker_above(frame, label_center, distance_m):
    """距离标签上方窗口内的紫体+橙垫结构验证（世界浮标 OCR 方案第二步）。

    返回 {'icon_xy', 'orange_px', 'distance_m'} 或 None。~1-8ms。
    """
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return None
    height, width = frame.shape[:2]
    cx, cy = int(label_center[0]), int(label_center[1])
    y0, y1 = max(0, cy - 115), max(0, cy - 15)
    x0, x1 = max(0, cx - 45), min(width, cx + 45)
    if y1 - y0 < 20 or x1 - x0 < 20:
        return None
    win = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    purple = ((hsv[:, :, 0] >= 96) & (hsv[:, :, 0] <= 130) &
              (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 110))
    orange = ((hsv[:, :, 0] <= 25) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 120))
    n, _, stats, cents = cv2.connectedComponentsWithStats(
        purple.astype(np.uint8), connectivity=8)
    oy, ox = np.nonzero(orange)
    best = None
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not 60 <= area <= 4000:
            continue
        gx, gy = float(cents[i][0]), float(cents[i][1])
        near = int(((np.abs(ox - gx) < 26) & (oy > gy) & (oy - gy < 46)).sum())
        if near < 20:
            continue
        score = area + near * 3
        if best is None or score > best[0]:
            best = (score, (gx + x0, gy + y0), near)
    if best is None:
        return None
    return {"icon_xy": best[1], "orange_px": best[2], "distance_m": int(distance_m)}


_EGG_TEMPLATES: dict[float, tuple[np.ndarray, np.ndarray]] = {}


def _get_egg_template(scale: float):
    key = round(scale, 3)
    if key in _EGG_TEMPLATES:
        return _EGG_TEMPLATES[key]
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "assets" / "map" / "egg_icon_rgba.png"
    if not path.exists():
        path = Path(__file__).resolve().parents[2] / "assets" / "icons" / "kibo_egg" / "egg_icon_rgba.png"
    if not path.exists():
        return None
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] < 4:
        return None
    th = max(8, round(raw.shape[0] * scale))
    tw = max(8, round(raw.shape[1] * scale))
    resized = cv2.resize(raw, (tw, th), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    bgr = resized[:, :, :3]
    mask = resized[:, :, 3]
    _EGG_TEMPLATES[key] = (bgr, mask)
    return _EGG_TEMPLATES[key]


def detect_egg_minimap(frame, *, world_visible=True):
    """White oval shell enclosing a gold rabbit; not a white rabbit on gold terrain.

    Returns the existing tuples [(absolute center, white area, interior gold area)].
    Combines direct normalized template correlation with contour heuristics.
    """
    if (not world_visible or frame is None or getattr(frame, "ndim", 0) != 3 or
            frame.shape[2] < 3):
        return []
    height, width = frame.shape[:2]
    scale = height / 1080.0
    cx, cy = width * CENTER[0] / 1920, height * CENTER[1] / 1080
    radius = (MINIMAP_RADIUS_PX + 20) * scale
    x0, y0 = max(0, int(cx - radius)), max(0, int(cy - radius))
    roi = frame[y0:min(height, math.ceil(cy + radius)),
                x0:min(width, math.ceil(cx + radius)), :3]
    if roi.size == 0:
        return []
    out = []

    # 1. 优先使用真实蛋模板进行归一化互相关（TM_CCOEFF_NORMED）检测
    tmpl_data = _get_egg_template(scale)
    if tmpl_data is not None:
        bgr_t, mask_t = tmpl_data
        th, tw = bgr_t.shape[:2]
        if roi.shape[0] >= th and roi.shape[1] >= tw:
            res = cv2.matchTemplate(roi, bgr_t, cv2.TM_CCOEFF_NORMED, mask=mask_t)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            for _ in range(16):
                min_v, max_v, min_l, max_l = cv2.minMaxLoc(res)
                if max_v < 0.70:
                    break
                lx, ly = max_l
                cv2.circle(res, (lx, ly), max(tw, th), -1.0, -1)
                center_x = round(lx + tw / 2 + x0)
                center_y = round(ly + th / 2 + y0)
                radial = math.dist((center_x, center_y), (cx, cy))
                if 10 * scale <= radial <= (MINIMAP_RADIUS_PX + 8) * scale:
                    c_pt = (center_x, center_y)
                    if all(math.dist(c_pt, existing[0]) > 8 * scale for existing in out):
                        out.append((c_pt, int(120 * scale * scale), int(45 * scale * scale)))

    # 2. 结合形态学启发式补充检测（去重保护）
    for (gx, gy), area, inner, _ in _egg_shells(roi, scale):
        center = (gx + x0, gy + y0)
        radial = math.dist(center, (cx, cy))
        if not 10 * scale <= radial <= (MINIMAP_RADIUS_PX + 5) * scale:
            continue
        c_round = (round(center[0]), round(center[1]))
        if any(math.dist(c_round, existing[0]) <= 8 * scale for existing in out):
            continue
        out.append((c_round, area, inner))
    return out


_EGG_WORLD_TEMPLATES: dict[float, tuple[np.ndarray, np.ndarray]] = {}


def _get_egg_world_template(scale: float):
    from pathlib import Path
    key = round(scale, 3)
    if key in _EGG_WORLD_TEMPLATES:
        return _EGG_WORLD_TEMPLATES[key]
    for path in (
        Path(__file__).resolve().parents[2] / "assets" / "map" / "egg_world_buoy_rgba.png",
        Path.cwd() / "assets" / "map" / "egg_world_buoy_rgba.png",
    ):
        if path.is_file():
            raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is not None and raw.ndim == 3 and raw.shape[2] == 4:
                nw = max(10, int(round(raw.shape[1] * scale)))
                nh = max(12, int(round(raw.shape[0] * scale)))
                resized = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
                bgr = resized[:, :, :3]
                mask = (resized[:, :, 3] >= 200).astype(np.uint8) * 255
                _EGG_WORLD_TEMPLATES[key] = (bgr, mask)
                return _EGG_WORLD_TEMPLATES[key]
    return None


def detect_egg_world(frame, *, world_visible=True):
    """World egg marker: multi-scale full-res crisp template matching + enclosed shell/gold structure.

    Returns [(absolute center, white area, interior gold area)], as before.
    The text band is supporting evidence, not OCR or a measured distance.
    """
    if (not world_visible or frame is None or getattr(frame, "ndim", 0) != 3 or
            frame.shape[2] < 3):
        return []
    height, width = frame.shape[:2]
    if height < 400 or width < 400:
        return []
    scale = height / 1080.0
    sy, sx = scale, width / 1920.0
    hsv = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 2] >= 225) & (hsv[:, :, 1] <= 70)
    out = []
    # 1. 两阶段极速蛋浮标模板匹配（半分辨率白+金连通域按接近真实尺寸初筛 <2ms + 原分辨率局部多尺度带掩码高清匹配）
    rx0, ry0 = max(0, int(40 * sx)), max(0, int(100 * sy))
    rx1, ry1 = min(width, int(1890 * sx)), min(height, int(940 * sy))
    if rx1 - rx0 >= 40 and ry1 - ry0 >= 40:
        roi_full = frame[ry0:ry1, rx0:rx1, :3]
        fh, fw = roi_full.shape[:2]
        roi = cv2.resize(roi_full, (fw // 2, fh // 2), interpolation=cv2.INTER_AREA)
        hsv_h = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gold_h = ((hsv_h[:, :, 0] >= 10) & (hsv_h[:, :, 0] <= 42) &
                  (hsv_h[:, :, 1] >= 40) & (hsv_h[:, :, 2] >= 100))
        white_h = (hsv_h[:, :, 2] >= 200) & (hsv_h[:, :, 1] <= 85)
        egg_seed = white_h & (cv2.dilate(gold_h.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        n_e, _, stats_e, cents_e = cv2.connectedComponentsWithStats(egg_seed.astype(np.uint8), connectivity=8)
        e_cands = []
        for idx in range(1, n_e):
            area_e = int(stats_e[idx, cv2.CC_STAT_AREA])
            bw_e = int(stats_e[idx, cv2.CC_STAT_WIDTH])
            bh_e = int(stats_e[idx, cv2.CC_STAT_HEIGHT])
            if not (5 <= area_e <= 450 and bw_e <= 36 and bh_e <= 40):
                continue
            gx_h, gy_h = float(cents_e[idx][0]), float(cents_e[idx][1])
            cx_f, cy_f = gx_h * 2.0 + rx0, gy_h * 2.0 + ry0
            if (cy_f < 245 * sy and cx_f < 275 * sx) or (cy_f < 115 * sy and cx_f > 1280 * sx):
                continue
            if (200 * sy < cy_f < 470 * sy and cx_f > 1700 * sx) or cy_f > 940 * sy or (cy_f > 630 * sy and cx_f > 1440 * sx):
                continue
            e_cands.append((abs(area_e - 85), gx_h, gy_h))
        e_cands.sort(key=lambda t: t[0])
        uniq_ec = []
        for _d, gx_h, gy_h in e_cands:
            if all(math.hypot(gx_h - ox, gy_h - oy) > 16.0 for ox, oy in uniq_ec):
                uniq_ec.append((gx_h, gy_h))
            if len(uniq_ec) >= 24:
                break
        patch_r = max(32, int(round(40 * sy)))
        etpls = [t for t in (_get_egg_world_template(sy * s) for s in (1.00, 0.92, 1.08, 0.84)) if t is not None]
        tpl_hits = []
        for gx_h, gy_h in uniq_ec:
            gx_f, gy_f = gx_h * 2.0, gy_h * 2.0
            px0 = max(0, int(round(gx_f)) - patch_r)
            py0 = max(0, int(round(gy_f)) - patch_r)
            px1 = min(fw, int(round(gx_f)) + patch_r)
            py1 = min(fh, int(round(gy_f)) + patch_r)
            patch = roi_full[py0:py1, px0:px1]
            best_score, best_xy, best_th, best_tw = -1.0, None, 31, 25
            for s_idx, (tb, tm) in enumerate(etpls):
                th, tw = tb.shape[:2]
                if patch.shape[0] < th + 1 or patch.shape[1] < tw + 1:
                    continue
                res = cv2.matchTemplate(patch, tb, cv2.TM_CCOEFF_NORMED, mask=tm)
                res = np.where(np.isfinite(res), res, -1.0)
                _, mx, _, loc = cv2.minMaxLoc(res)
                if np.isfinite(mx) and mx > best_score:
                    best_score = float(mx)
                    best_xy = (float(px0 + loc[0] + tw / 2.0 + rx0),
                               float(py0 + loc[1] + th / 2.0 + ry0))
                    best_th, best_tw = th, tw
                if s_idx == 0 and (best_score >= 0.80 or best_score < 0.38):
                    break
            if best_xy is not None and best_score >= 0.64:
                cx, cy = best_xy
                if best_score >= 0.74:
                    tpl_hits.append(((round(cx), round(cy)), round(best_score, 4)))
                else:
                    band = white[min(height, int(cy + best_th * 0.5) + int(4 * sy)):min(height, int(cy + best_th * 0.5) + int(48 * sy)),
                                 max(0, int(cx - best_tw * 0.6) - int(12 * sx)):min(width, int(cx + best_tw * 0.6) + int(12 * sx))]
                    if int(band.sum()) >= 20 * sy * sx:
                        tpl_hits.append(((round(cx), round(cy)), round(best_score, 4)))
        tpl_hits.sort(key=lambda item: item[1], reverse=True)
        for center, _score in tpl_hits:
            if all(math.hypot(center[0] - oc[0], center[1] - oc[1]) > 24.0 * sy for oc, _, _ in out):
                out.append((center, int(180 * sy * sx), int(60 * sy * sx)))
    # 2. 形态学白壳+金核+下方文字带结构兜底（尺度不变，去重补充）
    for (gx, gy), area, inner, (bx, by, bw, bh) in _egg_shells(frame, scale, world=True):
        if by < 150 * scale or by > 940 * scale:
            continue
        if bx < 275 * width / 1920 and by < 245 * scale:
            continue  # minimap glyphs are not world markers
        band = white[min(height, by + bh + int(5 * scale)):
                     min(height, by + bh + int(48 * scale)),
                     max(0, bx - round(12 * scale)):min(width, bx + bw + round(12 * scale))]
        if int(band.sum()) < 30 * scale * scale:
            continue
        c_pt = (round(gx), round(gy))
        if all(math.hypot(c_pt[0] - oc[0], c_pt[1] - oc[1]) > 24.0 * sy for oc, _, _ in out):
            out.append((c_pt, area, inner))
    return out
