"""Center-constrained rotation matching for the north-facing player sprite.

OpenCV's positive rotation is counterclockwise: world heading is (90 + angle)
modulo 360 (east=0, north=90). Color and alpha always undergo the same transform;
there is no highlight-based heading flip.

Limitations: the crop must be centered on the player, and its sprite must resemble
these assets. The discrete scale bank is independent of the minimap/crop size, not
an estimate of live UI scale; callers should supply calibrated candidates when
needed. Rotation/scale interpolation, occlusion, lighting and unknown UI scales
can cause rejection. Scores are correlations, not probabilities; defaults have
not been calibrated against a labeled live-frame dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

_SPRITE_DIR = Path(__file__).resolve().parents[2] / "assets" / "map"
SPRITE_BGR_PATH = _SPRITE_DIR / "arrow_sprite_bgr.png"
SPRITE_ALPHA_PATH = _SPRITE_DIR / "arrow_sprite_alpha.png"
ANGLE_STEP = 10
MATCH_THRESHOLD = 0.80
MIN_MARGIN = 0.04
DEFAULT_SCALES = (0.5, 0.75, 1.0, 1.25)


@dataclass(frozen=True)
class ArrowHeadingResult:
    """Diagnostics even on rejection; only an accepted match has a heading.

    Center is in crop pixel coordinates (x, y). Runner-up is the best *distinct*
    direction, at least max(30, 2*angle_step) degrees away, across all scales and
    positions. Nearby angle samples and alternative scales are not independent
    competitors. Missing candidates have score/margin zero and center/scale None.
    """

    heading: float | None = None
    score: float = 0.0
    runner_up_margin: float = 0.0
    center: tuple[float, float] | None = None
    scale: float | None = None


@lru_cache(maxsize=1)
def _load_sprite() -> tuple[np.ndarray, np.ndarray] | None:
    bgr = cv2.imread(str(SPRITE_BGR_PATH), cv2.IMREAD_COLOR)
    alpha = cv2.imread(str(SPRITE_ALPHA_PATH), cv2.IMREAD_GRAYSCALE)
    if bgr is None or alpha is None or bgr.shape[:2] != alpha.shape or not np.any(alpha):
        return None
    return bgr.astype(np.float32), alpha.astype(np.float32) / 255.0


def _rotate_template(sprite, alpha, angle, scale):
    """Rotate premultiplied color and soft alpha on an unclipped shared canvas."""
    h, w = alpha.shape
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, scale)
    c, s = abs(matrix[0, 0]), abs(matrix[0, 1])
    rw = int(np.ceil(w * c + h * s - 1e-8))
    rh = int(np.ceil(h * c + w * s - 1e-8))
    matrix[:, 2] += ((rw - w) / 2, (rh - h) / 2)
    mask = cv2.warpAffine(alpha, matrix, (rw, rh), flags=cv2.INTER_LINEAR)
    color = cv2.warpAffine(sprite * alpha[..., None], matrix, (rw, rh), flags=cv2.INTER_LINEAR)
    color = np.divide(color, mask[..., None], out=np.zeros_like(color), where=mask[..., None] > 1e-6)
    return color, mask


def match_arrow_sprite(
    minimap_content: np.ndarray,
    angle_step: int = ANGLE_STEP,
    *,
    scales: tuple[float, ...] = DEFAULT_SCALES,
    center_tolerance: float = 2.0,
    min_score: float = MATCH_THRESHOLD,
    min_margin: float = MIN_MARGIN,
    template_rgba: np.ndarray | None = None,
    source_heading: float = 90.0,
) -> ArrowHeadingResult:
    """Match BGR/grayscale uint8 crops, returning confidence and accepted heading.

    Search template canvas centers only within ``center_tolerance`` pixels of
    the crop center, never the entire minimap. Scores are alpha-weighted,
    per-channel mean-subtracted correlations. Flat patches are rejected rather
    than being accepted for sharing the sprite's bright average color.
    Ambiguous distinct directions are rejected, not arbitrarily flipped.
    ``template_rgba`` explicitly supplies a uint8 BGRA foreground reference;
    ``source_heading`` labels its unrotated direction (SOUTH=270). Defaults keep
    the original NORTH assets and behavior. Screenshot backgrounds need alpha
    extraction before being supplied; no automatic background matching occurs.
    """
    if not isinstance(angle_step, int) or not 1 <= angle_step <= 90:
        raise ValueError("angle_step 必须是 1～90 的整数")
    if not scales or any(not np.isfinite(s) or s <= 0 for s in scales):
        raise ValueError("scales 必须是正的有限数值")
    if not np.isfinite(center_tolerance) or center_tolerance < 0:
        raise ValueError("center_tolerance 必须是非负有限数值")
    if not 0 <= min_score <= 1 or not 0 <= min_margin <= 2:
        raise ValueError("分数或间隔阈值无效")
    empty = ArrowHeadingResult()
    if minimap_content is None or minimap_content.size == 0:
        return empty
    if minimap_content.dtype != np.uint8:
        raise ValueError("minimap_content 必须是 uint8 图像")
    if minimap_content.ndim == 2:
        search = cv2.cvtColor(minimap_content, cv2.COLOR_GRAY2BGR)
    elif minimap_content.ndim == 3 and minimap_content.shape[2] == 3:
        search = minimap_content
    else:
        raise ValueError("minimap_content 必须是灰度或 BGR 图像")
    if not np.isfinite(source_heading) or not 0 <= source_heading < 360:
        raise ValueError("source_heading 必须是 [0, 360) 内的有限数值")
    if template_rgba is None:
        loaded = _load_sprite()
        if loaded is None:
            return empty
        sprite, alpha = loaded
    else:
        # OpenCV channel order: BGRA, despite the conventional RGBA asset name.
        if (template_rgba.dtype != np.uint8 or template_rgba.ndim != 3
                or template_rgba.shape[2] != 4 or not np.any(template_rgba[..., 3])):
            raise ValueError("template_rgba 必须是带前景透明度的非空 uint8 BGRA 图像")
        sprite = template_rgba[..., :3].astype(np.float32)
        alpha = template_rgba[..., 3].astype(np.float32) / 255.0
    sh, sw = search.shape[:2]
    search = search.astype(np.float32)
    candidates = []
    for scale in scales:
        for angle in range(0, 360, angle_step):
            template, mask = _rotate_template(sprite, alpha, angle, scale)
            rh, rw = mask.shape
            if rh > sh or rw > sw:
                continue
            # Pixel-center convention agrees with cv2.rotate for even/odd sizes.
            xmid, ymid = (sw - rw) / 2, (sh - rh) / 2
            x0 = max(0, int(np.ceil(xmid - center_tolerance)))
            x1 = min(sw - rw, int(np.floor(xmid + center_tolerance)))
            y0 = max(0, int(np.ceil(ymid - center_tolerance)))
            y1 = min(sh - rh, int(np.floor(ymid + center_tolerance)))
            weight = mask[..., None]
            mass = float(mask.sum())
            if mass < 4:
                continue
            centered = template - (template * weight).sum(axis=(0, 1)) / mass
            energy = float((centered * centered * weight).sum())
            if energy < 1e-6:
                continue
            best = None
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    if np.hypot(x - xmid, y - ymid) > center_tolerance:
                        continue
                    patch = search[y:y + rh, x:x + rw]
                    residual = patch - (patch * weight).sum(axis=(0, 1)) / mass
                    patch_energy = float((residual * residual * weight).sum())
                    # At least 10 intensity levels RMS contrast per channel.
                    if patch_energy < mass * 3 * 100:
                        continue
                    score = float(np.clip((centered * residual * weight).sum()
                                          / np.sqrt(energy * patch_energy), -1, 1))
                    if best is None or score > best[0]:
                        best = (score, angle, (x + (rw - 1) / 2, y + (rh - 1) / 2), scale)
            if best is not None:
                candidates.append(best)
    if not candidates:
        return empty
    score, angle, center, scale = max(candidates, key=lambda c: c[0])
    separation = max(30, 2 * angle_step)
    runner_up = max((c[0] for c in candidates
                     if abs((c[1] - angle + 180) % 360 - 180) >= separation), default=score)
    margin = score - runner_up
    heading = float((source_heading + angle) % 360) if score >= min_score and margin >= min_margin else None
    return ArrowHeadingResult(heading, score, margin, center, scale)


def heading_from_arrow_sprite(
    minimap_content: np.ndarray,
    angle_step: int = ANGLE_STEP,
) -> float | None:
    """Compatibility wrapper; see ``match_arrow_sprite`` for diagnostics/scales."""
    return match_arrow_sprite(minimap_content, angle_step).heading


__all__ = ["MATCH_THRESHOLD", "ArrowHeadingResult", "heading_from_arrow_sprite", "match_arrow_sprite"]
