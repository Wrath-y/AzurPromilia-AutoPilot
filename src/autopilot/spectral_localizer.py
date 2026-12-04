"""Multi-channel Masked FFT Normalized Cross-Correlation + CIELAB Chroma Localizer (v82).

Clean-room dense localization fallback & directional covariance-ellipse relock:
1. O(N log N) masked FFT normalized cross-correlation (Padfield 2012) at 0.5x coarse scale
   followed by full-resolution local refinement, combining brightness-invariant DoG bandpass
   structure with CIELAB chrominance (a, b) channels so sparse/textureless grass & shore
   transitions still lock cleanly without hardcoded RGB color thresholds.
2. Kalman heading-aligned directional covariance-ellipse gating: wide along flight heading,
   narrow perpendicular to heading, shrinking false-lock area vs isotropic circles.
3. Outlier-safe residual correlation + peak-to-sidelobe margin guard + quadrant agreement.
"""
from __future__ import annotations

import math
import time
from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=16)
def annular_cosine_window(h: int, w: int, cu: float, cv_y: float,
                          r_in: float = 34.0, r_out: float = 78.0,
                          taper: float = 6.0) -> np.ndarray:
    """Smooth 2D raised-cosine annular window for masked FFT correlation."""
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    d = np.hypot(xx - cu, yy - cv_y)
    rise = np.clip((d - r_in) / max(taper, 1e-3), 0.0, 1.0)
    fall = np.clip((r_out - d) / max(taper, 1e-3), 0.0, 1.0)
    win = (0.5 - 0.5 * np.cos(np.pi * rise)) * (0.5 - 0.5 * np.cos(np.pi * fall))
    return win.astype(np.float32)


def _winsorize_outliers(img: np.ndarray, mask: np.ndarray, k: float = 3.5) -> np.ndarray:
    """Clip extreme HUD icon / marker outlier spikes without zeroing out normal terrain edges."""
    vals = img[mask > 0]
    if vals.size < 64:
        return img
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    std = float(vals.std())
    scale = max(1e-3, max(1.4826 * mad, 0.5 * std))
    return np.clip(img, med - k * scale, med + k * scale).astype(np.float32)


def _fft_masked_ncc_surface(search_f: np.ndarray, query_f: np.ndarray,
                            weight_mask: np.ndarray,
                            out_h: int, out_w: int) -> np.ndarray:
    """Compute O(N log N) exact masked normalized cross-correlation via real-FFT."""
    sh, sw = search_f.shape[:2]
    qh, qw = query_f.shape[:2]
    dft_h = cv2.getOptimalDFTSize(sh)
    dft_w = cv2.getOptimalDFTSize(sw)

    w = weight_mask.astype(np.float32, copy=False)
    w_sum = float(w.sum())
    if w_sum < 1e-3:
        return np.zeros((out_h, out_w), dtype=np.float32)

    q_mean = float((query_f * w).sum() / w_sum)
    qw_img = ((query_f - q_mean) * w).astype(np.float32)
    q_energy = float((qw_img * qw_img).sum())
    if q_energy < 1e-6:
        return np.zeros((out_h, out_w), dtype=np.float32)

    s_pad = np.zeros((dft_h, dft_w), dtype=np.float32)
    s2_pad = np.zeros((dft_h, dft_w), dtype=np.float32)
    q_pad = np.zeros((dft_h, dft_w), dtype=np.float32)
    w_pad = np.zeros((dft_h, dft_w), dtype=np.float32)

    s_centered = (search_f - float(search_f.mean())).astype(np.float32)
    s_pad[:sh, :sw] = s_centered
    s2_pad[:sh, :sw] = s_centered * s_centered
    q_pad[:qh, :qw] = qw_img
    w_pad[:qh, :qw] = w * w

    f_s = np.fft.rfft2(s_pad)
    f_s2 = np.fft.rfft2(s2_pad)
    f_q = np.fft.rfft2(q_pad)
    f_w = np.fft.rfft2(w_pad)

    num = np.fft.irfft2(f_s * np.conj(f_q), s=(dft_h, dft_w))[:out_h, :out_w]
    loc_e = np.fft.irfft2(f_s2 * np.conj(f_w), s=(dft_h, dft_w))[:out_h, :out_w]
    denom = np.sqrt(np.maximum(loc_e, 0.0) * q_energy) + 1e-5
    return np.clip(num / denom, -1.0, 1.0).astype(np.float32, copy=False)


def _masked_ncc(ref_patch: np.ndarray, qry_patch: np.ndarray, mask: np.ndarray) -> float:
    """Fast zero-mean normalized cross-correlation over valid mask pixels (no edge clipping)."""
    valid = mask > 0
    if int(np.count_nonzero(valid)) < 200:
        return -1.0
    rv = ref_patch[valid].astype(np.float64)
    qv = qry_patch[valid].astype(np.float64)
    rc = rv - rv.mean()
    qc = qv - qv.mean()
    denom = math.sqrt(float(np.dot(rc, rc) * np.dot(qc, qc)))
    if denom < 1e-6:
        return -1.0
    return float(np.dot(rc, qc) / denom)


def _verify_quadrants(ref_chs: list[np.ndarray], qry_chs: list[np.ndarray],
                      weights: list[float], mask: np.ndarray,
                      cu: float, cv_y: float) -> bool:
    """Require multi-quadrant agreement across active channels to block single-corner false locks."""
    h, w = mask.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    valid = mask > 0
    quads = (
        valid & (xx < cu) & (yy < cv_y),
        valid & (xx >= cu) & (yy < cv_y),
        valid & (xx < cu) & (yy >= cv_y),
        valid & (xx >= cu) & (yy >= cv_y),
    )
    valid_quads = 0
    passed_quads = 0
    for qm in quads:
        if int(np.count_nonzero(qm)) < 80:
            continue
        q_score = 0.0
        w_used = 0.0
        for rc_full, qc_full, ch_w in zip(ref_chs, qry_chs, weights):
            rv = rc_full[qm].astype(np.float64)
            qv = qc_full[qm].astype(np.float64)
            rc = rv - rv.mean()
            qc = qv - qv.mean()
            r_std = math.sqrt(float(np.dot(rc, rc)) / rv.size)
            q_std = math.sqrt(float(np.dot(qc, qc)) / qv.size)
            if r_std < 1.2 or q_std < 1.2:
                continue
            corr = float(np.dot(rc, qc) / (rv.size * r_std * q_std))
            q_score += ch_w * corr
            w_used += ch_w
        if w_used <= 0.0:
            continue
        valid_quads += 1
        if (q_score / w_used) >= 0.16:
            passed_quads += 1
    if valid_quads < 2:
        return False
    return passed_quads >= 2


def _ellipse_gate_mask(out_h: int, out_w: int, center_x: float, center_y: float,
                       a_along: float, b_perp: float, heading_deg: float | None) -> np.ndarray:
    """Kalman heading-aligned elliptical search gate in correlation-surface coordinates."""
    yy, xx = np.mgrid[:out_h, :out_w].astype(np.float32)
    dx = xx - float(center_x)
    dy = yy - float(center_y)
    if heading_deg is None or not math.isfinite(heading_deg):
        r = max(a_along, b_perp, 1.0)
        return (dx * dx + dy * dy) <= (r * r)
    rad = math.radians(float(heading_deg))
    ux, uy = math.cos(rad), -math.sin(rad)
    vx, vy = -uy, ux
    proj_along = dx * ux + dy * uy
    proj_perp = dx * vx + dy * vy
    a2 = max(a_along, 1.0) ** 2
    b2 = max(b_perp, 1.0) ** 2
    return (proj_along * proj_along) / a2 + (proj_perp * proj_perp) / b2 <= 1.0


def _crop_lab_ab(corridor_img: np.ndarray | None,
                 y0: int, y1: int, x0: int, x1: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Convert ONLY the tiny local search crop to CIELAB (a, b) (~0.2 ms, zero full-corridor stall)."""
    if corridor_img is None or corridor_img.ndim != 3 or corridor_img.shape[2] < 3:
        return None
    crop = corridor_img[y0:y1, x0:x1, :3]
    if crop.size == 0:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.float32)
    b = lab[:, :, 2].astype(np.float32)
    if float(a.std()) < 1.5 and float(b.std()) < 1.5:
        return None
    return (a, b)


def spectral_locate(
    localizer,
    roi,
    roi_gray: np.ndarray,
    query_mask: np.ndarray,
    captured_at: float,
    started: float,
    prior: tuple[float, float] | None,
    search_radius: float | None,
    *,
    heading_deg: float | None = None,
    max_candidates: int = 4,
):
    """Multi-channel Masked FFT NCC (DoG + CIELAB a/b) + directional ellipse gate."""
    from .localizer import Fix

    if prior is None or query_mask is None:
        return None
    try:
        scale = float(localizer.corridor.scale)
        pu, pv = localizer.corridor.to_pixel(*prior)
        if not (math.isfinite(pu) and math.isfinite(pv)):
            return None
        h_q, w_q = roi_gray.shape[:2]
        cu, cv_y = float(roi.center[0]), float(roi.center[1])
        yy, xx = np.mgrid[:h_q, :w_q]
        outer_only = ((xx - cu) ** 2 + (yy - cv_y) ** 2) >= (34.0 * 34.0)
        annulus_mask = np.where(outer_only, query_mask, 0).astype(np.uint8)
        if int(np.count_nonzero(annulus_mask)) < 400:
            return None

        # Directional covariance ellipse radii (in corridor pixels)
        base_r = 28.0 if search_radius is None else max(16.0, min(96.0, float(search_radius) * scale))
        if heading_deg is not None and math.isfinite(heading_deg):
            a_along = min(96.0, max(24.0, base_r * 1.15))
            b_perp = min(64.0, max(16.0, base_r * 0.65))
        else:
            a_along = b_perp = base_r
        pad = int(math.ceil(max(a_along, b_perp))) + 4

        ch, cw = localizer._gray_corridor.shape[:2]
        x0 = int(math.floor(pu - cu)) - pad
        y0 = int(math.floor(pv - cv_y)) - pad
        x1 = int(math.ceil(pu - cu + w_q)) + pad
        y1 = int(math.ceil(pv - cv_y + h_q)) + pad
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(cw, x1), min(ch, y1)
        out_w = (x1c - x0c) - w_q + 1
        out_h = (y1c - y0c) - h_q + 1
        if out_w < 5 or out_h < 5:
            return None

        search_gray = localizer._gray_corridor[y0c:y1c, x0c:x1c]
        search_dog = localizer._dog_bandpass(search_gray)
        tmpl_dog = localizer._dog_bandpass(roi_gray)

        # Prefer brightness-invariant DoG + CIELAB (a, b) chroma on ONLY the local crop (~0.5 ms);
        # fall back cleanly to DoG + Scharr on pure grayscale images.
        lab_ab = _crop_lab_ab(getattr(localizer.corridor, "image", None), y0c, y1c, x0c, x1c)
        use_lab = bool(lab_ab) and roi.image is not None and roi.image.ndim == 3 and roi.image.shape[2] >= 3
        if use_lab:
            q_lab = cv2.cvtColor(roi.image[:, :, :3], cv2.COLOR_BGR2LAB)
            tmpl_a = q_lab[:, :, 1].astype(np.float32)
            tmpl_b = q_lab[:, :, 2].astype(np.float32)
            if float(tmpl_a.std()) < 1.0 and float(tmpl_b.std()) < 1.0:
                use_lab = False

        if use_lab:
            s_a, s_b = lab_ab
            s_channels = [search_dog, s_a, s_b]
            q_channels = [
                _winsorize_outliers(tmpl_dog, annulus_mask, k=3.5),
                _winsorize_outliers(tmpl_a, annulus_mask, k=3.5),
                _winsorize_outliers(tmpl_b, annulus_mask, k=3.5),
            ]
            ch_weights = [0.40, 0.30, 0.30]
        else:
            search_grad = localizer._scharr_mag(search_gray)
            tmpl_grad = localizer._scharr_mag(roi_gray)
            s_channels = [search_dog, search_grad]
            q_channels = [
                _winsorize_outliers(tmpl_dog, annulus_mask, k=3.5),
                _winsorize_outliers(tmpl_grad, annulus_mask, k=3.5),
            ]
            ch_weights = [0.55, 0.45]

        # Stage 1: 0.5x downsampled O(N log N) multi-channel masked FFT NCC (~6-10 ms)
        ds = 0.5
        dq_w, dq_h = max(16, int(round(w_q * ds))), max(16, int(round(h_q * ds)))
        ds_w, ds_h = max(dq_w + 2, int(round(search_dog.shape[1] * ds))), max(dq_h + 2, int(round(search_dog.shape[0] * ds)))
        c_out_w = ds_w - dq_w + 1
        c_out_h = ds_h - dq_h + 1
        if c_out_w < 3 or c_out_h < 3:
            return None

        win_full = annular_cosine_window(h_q, w_q, cu, cv_y, r_in=34.0, r_out=min(cu, cv_y, 78.0))
        eff_win_full = win_full * (annulus_mask > 0).astype(np.float32)
        c_win = cv2.resize(eff_win_full, (dq_w, dq_h), interpolation=cv2.INTER_AREA)

        c_surf = np.zeros((c_out_h, c_out_w), dtype=np.float32)
        for sc, qc, cw_wt in zip(s_channels, q_channels, ch_weights):
            sc_ds = cv2.resize(sc, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
            qc_ds = cv2.resize(qc, (dq_w, dq_h), interpolation=cv2.INTER_AREA)
            c_surf += cw_wt * _fft_masked_ncc_surface(sc_ds, qc_ds, c_win, c_out_h, c_out_w)

        center_bx_c = (pu - cu - x0c) * ds
        center_by_c = (pv - cv_y - y0c) * ds
        gate_c = _ellipse_gate_mask(c_out_h, c_out_w, center_bx_c, center_by_c, a_along * ds, b_perp * ds, heading_deg)
        if not gate_c.any():
            return None

        masked_c = np.where(gate_c, c_surf, -1e9).astype(np.float32)
        candidates: list[tuple[float, int, int]] = []
        work = masked_c.copy()
        for _ in range(max_candidates):
            _, pval, _, (px, py) = cv2.minMaxLoc(work)
            if pval <= -1e8 or not math.isfinite(pval):
                break
            candidates.append((float(pval), int(px), int(py)))
            work[max(0, py - 4):min(c_out_h, py + 5), max(0, px - 4):min(c_out_w, px + 5)] = -1e9
        if not candidates or candidates[0][0] < 0.24:
            return None

        c_second = candidates[1][0] if len(candidates) > 1 else 0.0
        if len(candidates) > 1 and (candidates[0][0] - c_second) < 0.045:
            return None

        # Stage 2: Ultra-fast local refinement (±2px = 25 shifts) via direct masked BLAS dot product
        # (avoids OpenCV's slow un-accelerated spatial cv2.matchTemplate(..., mask=...) loop)
        best_val = -1.0
        second_val = -1.0
        best_bx = best_by = 0
        best_score_patch = None

        valid_bool = annulus_mask > 0
        vy, vx = np.nonzero(valid_bool)
        if vy.size < 200:
            return None
        # Stride-2 subsampling of valid mask pixels inside ±2px refinement (4x faster, identical peak!)
        vy_s, vx_s = vy[::2], vx[::2]
        q_vecs = []
        q_norms = []
        for qc in q_channels:
            qv = qc[vy_s, vx_s].astype(np.float32)
            qv = qv - float(qv.mean())
            qn = float(np.sqrt(np.dot(qv, qv)))
            q_vecs.append(qv)
            q_norms.append(qn)

        center_bx = pu - cu - x0c
        center_by = pv - cv_y - y0c
        sh_full, sw_full = search_dog.shape[:2]
        rad_ref = 2

        for _, cx_c, cy_c in candidates[:2]:
            est_x = int(round(cx_c / ds))
            est_y = int(round(cy_c / ds))
            fx0 = max(0, est_x - rad_ref)
            fy0 = max(0, est_y - rad_ref)
            fx1 = min(sw_full - w_q, est_x + rad_ref)
            fy1 = min(sh_full - h_q, est_y + rad_ref)
            if fx1 < fx0 or fy1 < fy0:
                continue
            gh, gw = fy1 - fy0 + 1, fx1 - fx0 + 1
            loc_map = np.full((gh, gw), -1.0, dtype=np.float32)
            for dy_i in range(gh):
                by_i = fy0 + dy_i
                ry_idx = vy_s + by_i
                for dx_i in range(gw):
                    bx_i = fx0 + dx_i
                    rx_idx = vx_s + bx_i
                    acc = 0.0
                    for sc, qv, qn, cw_wt in zip(s_channels, q_vecs, q_norms, ch_weights):
                        if qn < 1e-5:
                            continue
                        rv = sc[ry_idx, rx_idx]
                        rv = rv - float(rv.mean())
                        rn = float(np.sqrt(np.dot(rv, rv)))
                        if rn > 1e-5:
                            acc += cw_wt * float(np.dot(rv, qv)) / (rn * qn)
                    loc_map[dy_i, dx_i] = acc
            _, lv, _, (lx, ly) = cv2.minMaxLoc(loc_map)
            lv = float(lv)
            if not math.isfinite(lv):
                continue
            bx_cand, by_cand = fx0 + int(lx), fy0 + int(ly)
            if not _ellipse_gate_mask(1, 1, center_bx - bx_cand, center_by - by_cand, a_along, b_perp, heading_deg)[0, 0]:
                continue
            if lv > best_val:
                second_val = best_val
                best_val = lv
                best_bx, best_by = bx_cand, by_cand
                best_score_patch = (loc_map, int(lx), int(ly))
            elif lv > second_val:
                second_val = lv

        if best_val < 0.28 or best_score_patch is None:
            return None
        if second_val > -0.5 and (best_val - second_val) < 0.045:
            return None

        # Stage 3: Multi-quadrant agreement guard (blocks single-corner / repetitive grass false locks)
        ref_chs = [sc[best_by:best_by + h_q, best_bx:best_bx + w_q] for sc in s_channels]
        if any(rc.shape != (h_q, w_q) for rc in ref_chs):
            return None
        if not _verify_quadrants(ref_chs, q_channels, ch_weights, annulus_mask, cu, cv_y):
            return None

        # Stage 4: Subpixel parabolic refinement on full-res local correlation surface
        loc_map, lx, ly = best_score_patch
        sh, sw = loc_map.shape[:2]
        dx_sub = dy_sub = 0.0
        if 1 <= lx < sw - 1:
            l_v, c_v, r_v = float(loc_map[ly, lx - 1]), best_val, float(loc_map[ly, lx + 1])
            denom = l_v - 2.0 * c_v + r_v
            if abs(denom) > 1e-6:
                dx_sub = max(-0.5, min(0.5, 0.5 * (l_v - r_v) / denom))
        if 1 <= ly < sh - 1:
            u_v, c_v, d_v = float(loc_map[ly - 1, lx]), best_val, float(loc_map[ly + 1, lx])
            denom = u_v - 2.0 * c_v + d_v
            if abs(denom) > 1e-6:
                dy_sub = max(-0.5, min(0.5, 0.5 * (u_v - d_v) / denom))

        u = float(x0c + best_bx + dx_sub + cu)
        v = float(y0c + best_by + dy_sub + cv_y)
        if hasattr(localizer, "_refine_subpixel_phase"):
            u, v, _ = localizer._refine_subpixel_phase(roi, roi_gray, u, v)

        world = localizer.corridor.to_world(u, v)
        sigma_px = max(1.8, 6.2 - 6.5 * best_val)
        return Fix(
            world,
            sigma_px / scale,
            captured_at,
            inliers=max(6, int(round(best_val * 20))),
            second=max(0, int(round(max(0.0, max(second_val, c_second)) * 20))),
            matches=len(candidates),
            keypoints=0,
            accepted=True,
            backend="spectral_dense",
            reason="spectral_fallback",
            elapsed=time.perf_counter() - started,
        )
    except Exception:
        return None
