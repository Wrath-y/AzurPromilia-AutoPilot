"""小地图绝对定位后端（方案 B：SIFT 走廊平移投票；方案 C：LoFTR 预留）。

SIFT 后端思路（与现行梯度 NCC 粗定位完全不同）：
* 走廊底图（已缩放到小地图像素尺度）按瓦片**惰性**提取 SIFT 关键点，首次访问才算；
* 查询帧只在小地图环形区（排除中心箭头与外圈过渡环）提 SIFT；
* 小地图北朝上、尺度固定 → 每对匹配直接投出一个"玩家在走廊图上的位置"票，
  取 3px 内最密的簇；内点数 + 与次簇的差距作置信度。离线 12 张真值帧：内点 ≥6
  的 7 张中 6 张误差 <5m（另一张疑为真值本身偏差），错误答案内点数只有 1~2。

方案 C 只做接口与环境检查：需要 PyTorch(CUDA) + kornia + 本地 LoFTR 权重。
代码许可：LoFTR 原实现与 kornia 为 Apache-2.0；**预训练权重的许可未核实**
（outdoor 权重基于 MegaDepth 训练），在核实前不自动下载、不随包分发。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import MINIMAP_RADIUS_PX, MINIMAP_EDGE_FADE_PX, MinimapRoi, crop_minimap, ring_mask
from .icon_mask import (build_bounded_structural_candidate, build_icon_query_mask,
                        build_local_terrain_retry_mask, recover_blue_terrain_query_mask)
from .scale_geometry import bounded_similarity
from .scale_profile import ScaleProfile

QUERY_HALF = 83
QUERY_R_IN = 30.0
QUERY_R_OUT = MINIMAP_RADIUS_PX - MINIMAP_EDGE_FADE_PX - 2.0
TILE = 384
TILE_PAD = 40
RATIO = 0.85
CLUSTER_PX = 3.0
MIN_INLIERS = 6


@dataclass(frozen=True)
class Fix:
    """一次绝对定位结果；``accepted=False`` 时位置仅供诊断。"""

    position: tuple[float, float] | None
    sigma: float                       # 世界单位
    captured_at: float
    inliers: int = 0
    second: int = 0
    matches: int = 0
    keypoints: int = 0
    accepted: bool = False
    backend: str = "sift"
    reason: str = ""
    elapsed: float = 0.0

    def to_dict(self) -> dict:
        # 只投影固定字段和二维坐标，不能把帧/任意对象递归带进报告。
        # round(np.float32) 仍是 NumPy 标量，必须先转成 Python 数值。
        def number(value, digits=None):
            if value is None:
                return None
            value = float(value)
            if not math.isfinite(value):
                return None
            return value if digits is None else round(value, digits)

        position = None
        if self.position is not None:
            x, y = self.position
            position = [number(x, 2), number(y, 2)]
        return dict(position=position, sigma=number(self.sigma, 2),
                    captured_at=number(self.captured_at), inliers=int(self.inliers),
                    second=int(self.second), matches=int(self.matches), keypoints=int(self.keypoints),
                    accepted=bool(self.accepted), backend=self.backend, reason=self.reason,
                    elapsed_ms=number(float(self.elapsed) * 1000.0, 1))


class LocalizerUnavailable(RuntimeError):
    """后端在当前环境不可用（开始移动前抛出，信息给用户看）。"""


@dataclass
class CorridorImage:
    """走廊图（小地图像素尺度）及其与世界坐标的仿射：``wx = u/scale + ox``，``wy = oy - v/scale``。"""

    image: np.ndarray
    scale: float
    ox: float
    oy: float

    def to_world(self, u: float, v: float) -> tuple[float, float]:
        return u / self.scale + self.ox, self.oy - v / self.scale

    def to_pixel(self, wx: float, wy: float) -> tuple[float, float]:
        return (wx - self.ox) * self.scale, (self.oy - wy) * self.scale

    @classmethod
    def recording_grid(cls, base, px_per_unit, world_side=8192):
        """录制与输入回放必须使用同一整图重采样格、像素中心和瓦片边界。

        TP 先验仅缩小查询范围，不能平移底图。先裁航线 bbox 再 resize
        不等价：边缘的地形支持和 SIFT 投票簇均会改变。
        """
        side = round(world_side * px_per_unit)
        if world_side != 8192 or not 512 <= side <= 4608 or base.shape[0] != base.shape[1]:
            raise ValueError('录制小地图参考格不受支持')
        scale = side / world_side
        origin = world_side / 2 - .5 / scale
        return cls(cv2.resize(base, (side, side), interpolation=cv2.INTER_AREA), scale, -origin, origin)

    @classmethod
    def from_matcher(cls, matcher, base_image: np.ndarray | None = None) -> "CorridorImage":
        """复用 ``MinimapLocalMatcher`` 的走廊；给了底图则用 INTER_AREA 重新缩放（缩小更不易混叠）。"""
        scale, ox, oy = matcher.corridor_crop_affine()
        crop = matcher.corridor_crop_bgr
        if base_image is not None:
            x0, y0, x1, y1 = matcher.corridor_crop_rect_base_px
            h, w = base_image.shape[:2]
            if 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h:
                crop = cv2.resize(base_image[y0:y1, x0:x1], (crop.shape[1], crop.shape[0]),
                                  interpolation=cv2.INTER_AREA)
        return cls(crop, float(scale), float(ox), float(oy))


@dataclass
class _Tile:
    points: np.ndarray        # (n, 2) 走廊图像素
    descriptors: np.ndarray   # (n, 128) float32


@dataclass
class SiftCorridorLocalizer:
    corridor: CorridorImage
    clahe: bool = False
    ratio: float = RATIO
    min_inliers: int = MIN_INLIERS
    icon_mask_enabled: bool = False  # 默认保留原始固定环查询路径。
    dense_fallback_enabled: bool = True  # 独立开关：局部模板匹配兜底（可通过 SKIBO_DENSE_FALLBACK=0 关闭）。
    structural_retry_shadow: bool = False  # 只诊断旧拒识，不向控制链发布新坐标。
    scale_retry_mode: str = 'off'  # 显式opt-in：off / shadow / guarded。
    _tiles: dict = field(default_factory=dict, init=False, repr=False)
    # 仅保存本帧掩膜计数，不扩展 Fix/报告字段，也不持有源图。
    last_query_mask: dict = field(default_factory=dict, init=False, repr=False)

    backend = "sift"

    def __post_init__(self):
        if self.scale_retry_mode not in ('off', 'shadow', 'guarded'):
            raise ValueError('invalid_scale_retry_mode')
        self._scale_identity = f'corridor:{id(self.corridor)}:normalized-167-north-v1'
        self._scale_profile = None if self.scale_retry_mode == 'off' else ScaleProfile(self._scale_identity)
        self._scale_frame_shape = None
        self._scale_roi_signature = None
        self._sift = cv2.SIFT_create(contrastThreshold=0.01, edgeThreshold=12)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._clahe = cv2.createCLAHE(2.0, (8, 8)) if self.clahe else None
        side = 2 * QUERY_HALF + 1
        self._mask = ring_mask(side, (QUERY_HALF + 0.5, float(QUERY_HALF)), QUERY_R_IN, QUERY_R_OUT)
        self._ring_pixels = int(np.count_nonzero(self._mask))
        self._gray_corridor = cv2.cvtColor(self.corridor.image, cv2.COLOR_BGR2GRAY)
        self._phase_win = self._build_phase_window(side, (QUERY_HALF + 0.5, float(QUERY_HALF)))
        self.subpixel_phase_refine: bool = True
        self._motion_heading_deg: float | None = None

    def set_motion_hint(self, *, heading_deg: float | None = None):
        if isinstance(heading_deg, (int, float)) and not isinstance(heading_deg, bool) and math.isfinite(heading_deg):
            self._motion_heading_deg = float(heading_deg)
        else:
            self._motion_heading_deg = None

    @staticmethod
    def _build_phase_window(side: int, center: tuple[float, float]) -> np.ndarray:
        ys, xs = np.mgrid[:side, :side].astype(np.float32)
        d = np.hypot(xs - center[0], ys - center[1])
        taper = 6.0
        rise = np.clip((d - 32.0) / taper, 0.0, 1.0)
        fall = np.clip((QUERY_R_OUT - d) / taper, 0.0, 1.0)
        w = (0.5 - 0.5 * np.cos(np.pi * rise)) * (0.5 - 0.5 * np.cos(np.pi * fall))
        return w.astype(np.float32)

    @staticmethod
    def _hud_icon_suppression_mask(bgr: np.ndarray, base_mask: np.ndarray) -> np.ndarray:
        """剔除小地图内高亮白字/高饱和任务标/奇波标等动态 UI 叠层，避免干扰地形匹配。"""
        if bgr.ndim != 3 or bgr.shape[2] < 3:
            return base_mask
        hsv = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2HSV)
        # 高亮近白图标/文字 或 高饱和鲜艳图标（红/黄/青/蓝）
        bright = cv2.inRange(bgr[:, :, :3], (212, 212, 212), (255, 255, 255))
        vivid = cv2.inRange(hsv, (0, 165, 145), (180, 255, 255))
        ui = cv2.bitwise_or(bright, vivid)
        if int(np.count_nonzero(ui)) == 0:
            return base_mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        ui = cv2.dilate(ui, kernel)
        cleaned = cv2.bitwise_and(base_mask, cv2.bitwise_not(ui))
        # 保底：至少保留原有效环 45% 像素，防止极端高饱和场景把地形也扣空
        if int(np.count_nonzero(cleaned)) < int(0.45 * np.count_nonzero(base_mask)):
            return base_mask
        return cleaned

    @staticmethod
    def _dog_bandpass(gray: np.ndarray) -> np.ndarray:
        g = gray.astype(np.float32, copy=False)
        return (cv2.GaussianBlur(g, (0, 0), 0.8) - cv2.GaussianBlur(g, (0, 0), 4.5)).astype(np.float32)

    def _dog_corridor_map(self) -> np.ndarray:
        cached = getattr(self, "_dog_corridor", None)
        if cached is None:
            cached = self._dog_bandpass(self._gray_corridor)
            self._dog_corridor = cached
        return cached

    def _refine_subpixel_phase(self, roi, roi_gray: np.ndarray, u_est: float, v_est: float) -> tuple[float, float, bool]:
        """在 SIFT 粗定位结果附近做 ±3.5px 频域相位相关亚像素精配（<1ms，将抖动压到 ~0.2px）。"""
        if not self.subpixel_phase_refine:
            return u_est, v_est, False
        h_q, w_q = roi_gray.shape[:2]
        if h_q != self._phase_win.shape[0] or w_q != self._phase_win.shape[1]:
            return u_est, v_est, False
        cu, cv_y = roi.center
        iu, iv = int(round(u_est)), int(round(v_est))
        x0 = iu - int(round(cu))
        y0 = iv - int(round(cv_y))
        ch, cw = self._gray_corridor.shape[:2]
        if x0 < 0 or y0 < 0 or x0 + w_q > cw or y0 + h_q > ch:
            return u_est, v_est, False
        try:
            ref_dog = self._dog_corridor_map()[y0:y0 + h_q, x0:x0 + w_q]
            qry_dog = self._dog_bandpass(roi_gray)
            clean_mask = self._hud_icon_suppression_mask(roi.image, self._mask)
            soft_clean = cv2.GaussianBlur((clean_mask > 0).astype(np.float32), (5, 5), 1.0)
            w = self._phase_win * soft_clean
            if float(w.sum()) < 400.0:
                return u_est, v_est, False
            f_ref = np.fft.rfft2(ref_dog * w)
            f_qry = np.fft.rfft2(qry_dog * w)
            cross = np.conj(f_ref) * f_qry
            cross /= np.abs(cross) + 1e-6
            surf = np.fft.fftshift(np.fft.irfft2(cross, s=(h_q, w_q)))
            cy, cx = h_q // 2, w_q // 2
            r_lim = 4
            sub = surf[cy - r_lim:cy + r_lim + 1, cx - r_lim:cx + r_lim + 1]
            idx = int(np.argmax(sub))
            dy_i, dx_i = divmod(idx, sub.shape[1])
            ky, kx = cy - r_lim + dy_i, cx - r_lim + dx_i
            peak = float(surf[ky, kx])
            if not math.isfinite(peak) or peak < 0.08:
                return u_est, v_est, False
            side = np.ones_like(surf, dtype=bool)
            side[max(0, ky - 4):ky + 5, max(0, kx - 4):kx + 5] = False
            lobe = surf[side]
            psr = (peak - float(lobe.mean())) / (float(lobe.std()) + 1e-9)
            if psr < 6.5:
                return u_est, v_est, False
            # 抛物线亚像素插值
            def _sub(a, b, c):
                den = a - 2.0 * b + c
                return 0.0 if abs(den) < 1e-12 else max(-0.5, min(0.5, 0.5 * (a - c) / den))
            fx = _sub(float(surf[ky, kx - 1]), peak, float(surf[ky, kx + 1])) if 0 < kx < w_q - 1 else 0.0
            fy = _sub(float(surf[ky - 1, kx]), peak, float(surf[ky + 1, kx])) if 0 < ky < h_q - 1 else 0.0
            shift_x = (kx - cx) + fx
            shift_y = (ky - cy) + fy
            # 偏移过大说明非局部微调，放弃精配以防拉偏
            if math.hypot(shift_x, shift_y) > 3.5:
                return u_est, v_est, False
            u_ref = float(x0) + float(cu) - shift_x
            v_ref = float(y0) + float(cv_y) - shift_y
            if math.hypot(u_ref - u_est, v_ref - v_est) > 3.5:
                return u_est, v_est, False
            return u_ref, v_ref, True
        except Exception:
            return u_est, v_est, False

    # ── 关键点索引 ──

    def _gray(self, bgr):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        return self._clahe.apply(g) if self._clahe is not None else g

    def _tile(self, tx: int, ty: int) -> _Tile:
        key = (tx, ty)
        tile = self._tiles.get(key)
        if tile is not None:
            return tile
        h, w = self._gray_corridor.shape
        x0, y0 = tx * TILE, ty * TILE
        px0, py0 = max(0, x0 - TILE_PAD), max(0, y0 - TILE_PAD)
        px1, py1 = min(w, x0 + TILE + TILE_PAD), min(h, y0 + TILE + TILE_PAD)
        patch = self._gray_corridor[py0:py1, px0:px1]
        if self._clahe is not None:
            patch = self._clahe.apply(patch)
        kps, desc = self._sift.detectAndCompute(patch, None)
        if desc is None or not kps:
            tile = _Tile(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32))
        else:
            pts = np.array([k.pt for k in kps], np.float32) + (px0, py0)
            keep = ((pts[:, 0] >= x0) & (pts[:, 0] < x0 + TILE) & (pts[:, 1] >= y0) & (pts[:, 1] < y0 + TILE))
            tile = _Tile(pts[keep], desc[keep].astype(np.float32))
        self._tiles[key] = tile
        return tile

    def _gather(self, u0, v0, u1, v1):
        h, w = self._gray_corridor.shape
        u0, v0 = max(0.0, u0), max(0.0, v0)
        u1, v1 = min(float(w - 1), u1), min(float(h - 1), v1)
        if u1 <= u0 or v1 <= v0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        pts, desc = [], []
        for ty in range(int(v0 // TILE), int(v1 // TILE) + 1):
            for tx in range(int(u0 // TILE), int(u1 // TILE) + 1):
                tile = self._tile(tx, ty)
                if len(tile.points):
                    sel = ((tile.points[:, 0] >= u0) & (tile.points[:, 0] <= u1)
                           & (tile.points[:, 1] >= v0) & (tile.points[:, 1] <= v1))
                    pts.append(tile.points[sel])
                    desc.append(tile.descriptors[sel])
        if not pts:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        return np.concatenate(pts), np.concatenate(desc)

    def prepare(self, max_tiles: int | None = None) -> int:
        """预先计算瓦片（后台空闲时调用）；返回本次新算的瓦片数。"""
        h, w = self._gray_corridor.shape
        done = 0
        for ty in range(int(math.ceil(h / TILE))):
            for tx in range(int(math.ceil(w / TILE))):
                if (tx, ty) not in self._tiles:
                    self._tile(tx, ty)
                    done += 1
                    if max_tiles is not None and done >= max_tiles:
                        return done
        return done

    # ── 定位 ──

    def locate(self, frame, captured_at: float, *, prior=None, search_radius: float | None = None) -> Fix:
        """``prior``/``search_radius`` 为世界坐标/单位；无先验时搜索整条走廊（慢，仅重定位用）。"""
        import time
        started = time.perf_counter()
        shape = getattr(frame, 'shape', None)
        if self.scale_retry_mode != 'off' and shape != self._scale_frame_shape:
            self.reset_scale_profile()
            self._scale_frame_shape = shape
        return self._locate_roi(crop_minimap(frame, QUERY_HALF), captured_at, started,
                                prior=prior, search_radius=search_radius)

    def locate_roi(self, roi: MinimapRoi | None, captured_at: float, *,
                   prior=None, search_radius: float | None = None) -> Fix:
        """显式查询 ROI 入口；使用原查询尺寸/圆心，沿用完整帧路径的全部 SIFT 门限。"""
        import time
        return self._locate_roi(roi, captured_at, time.perf_counter(),
                                prior=prior, search_radius=search_radius)

    def _locate_roi(self, roi, captured_at, started, *, prior=None, search_radius=None, query_mask=None):
        # 旧分支先完成；接受结果连掩膜都不重新计算，新质量门不能伤及原接受。
        import time
        if self._scale_profile is not None and roi is not None:
            signature = (roi.image.shape, tuple(roi.center), roi.scale, id(self.corridor),
                         self.corridor.scale, self.corridor.ox, self.corridor.oy)
            if signature != self._scale_roi_signature:
                self.reset_scale_profile()
                self._scale_roi_signature = signature
        masks, references, calibration = [], [], []
        result = self._locate_legacy_roi(roi, captured_at, started, prior=prior,
                                         search_radius=search_radius, query_mask=query_mask,
                                         mask_sink=masks, reference_sink=references,
                                         calibration_sink=calibration if self._scale_profile is not None else None)
        if self._scale_profile is not None and query_mask is None:
            if result.accepted:
                if calibration:
                    q, t = calibration[0]
                    calibration_started = time.perf_counter()
                    try:
                        self._scale_profile.observe(q, t, captured_at, identity=self._scale_identity,
                            legacy_accepted=True, legacy_position_px=self.corridor.to_pixel(*result.position),
                            center=roi.center)
                    except Exception:
                        self.reset_scale_profile()
                    self.last_query_mask['scale_calibration_ms'] = (time.perf_counter()-calibration_started)*1000.
            elif masks and roi is not None:
                try:
                    retry = self._scale_retry(roi, captured_at, prior, search_radius, masks[0], references)
                except Exception as exc:
                    retry = dict(accepted=False, reason='retry_error:'+type(exc).__name__, published=False)
                self.last_query_mask['scale_retry'] = retry
                if retry.get('accepted') and self.scale_retry_mode == 'guarded':
                    count = retry['inliers']
                    # 几何内点不是独立精度；不比原SIFT报更小sigma，也不借reset接受。
                    sigma_px = 2.5+2.*retry['residual_rms_px']/math.sqrt(count)+6./count
                    return Fix(tuple(self.corridor.to_world(*retry['position'])),
                        sigma_px/self.corridor.scale, captured_at, inliers=count,
                        second=retry['second'], matches=retry['unique_matches'],
                        keypoints=retry['keypoints'], accepted=True, backend='sift_scale_guarded',
                        reason='scale_profile_retry', elapsed=time.perf_counter()-started)
        diagnostic = dict(enabled=bool(self.structural_retry_shadow), attempted=False,
                          published=False, quality_passed=False, reason="disabled")
        self.last_query_mask["candidate"] = diagnostic
        if not self.structural_retry_shadow:
            return result
        if result.accepted:
            diagnostic["reason"] = "legacy_accepted_unchanged"
        elif query_mask is not None or not self.icon_mask_enabled or not masks:
            diagnostic["reason"] = "not_legacy_icon_query"
        elif self.last_query_mask.get("recovery", {}).get("reject_query"):
            diagnostic["reason"] = "legacy_structure_rejected_or_limited"
        else:
            self._structural_shadow(roi, prior, search_radius, masks[0], references, diagnostic)
        # 无独立真值验收，即使全部门通过也仅作影子诊断，保留原 Fix 的所有字段。
        return result

    def reset_scale_profile(self):
        if self.scale_retry_mode != 'off':
            self._scale_profile = ScaleProfile(self._scale_identity)

    def _scale_retry(self, roi, captured_at, prior, search_radius, legacy_mask, references):
        import time
        begun = time.perf_counter()
        diagnostic = dict(accepted=False, reason='scale_profile_unavailable', published=False)
        profile = self._scale_profile.bounds(captured_at, identity=self._scale_identity)
        if profile is None:
            return diagnostic
        diagnostic['profile'] = profile
        if (prior is None or search_radius is None or np.shape(prior) != (2,)
                or not np.isfinite(prior).all() or not math.isfinite(float(search_radius))
                or not 0 < search_radius*self.corridor.scale <= 128.):
            diagnostic['reason'] = 'bounded_prior_required'
            return diagnostic
        mask, evidence = build_local_terrain_retry_mask(roi.image, self._mask, legacy_mask)
        diagnostic['mask'] = evidence
        if not evidence['eligible']:
            if (evidence['reason'] in ('no_bounded_terrain', 'no_mask_change')
                    and np.count_nonzero(legacy_mask) >= .5*self._ring_pixels):
                mask = legacy_mask
                diagnostic['mask_mode'] = 'legacy_mask_scale_only'
            else:
                diagnostic['reason'] = evidence['reason']
                return diagnostic
        def expired():
            return time.perf_counter()-begun > .04
        if expired():
            diagnostic['reason'] = 'time_budget'
            return diagnostic
        kq, dq = self._sift.detectAndCompute(self._gray(roi.image), mask)
        diagnostic['keypoints'] = 0 if dq is None else len(kq)
        if dq is None or len(kq) < 6 or len(kq) > 256 or expired():
            diagnostic['reason'] = 'query_or_time_budget'
            return diagnostic
        pu, pv = self.corridor.to_pixel(*prior)
        radius = search_radius*self.corridor.scale
        if references:
            pts, desc = references[0]
        else:
            reach = radius+QUERY_R_OUT*profile['scale_range'][1]+4.
            pts, desc = self._gather(pu-reach, pv-reach, pu+reach, pv+reach)
        if len(pts) < 2 or len(pts) > 8192 or len(pts)*len(kq) > 262_144 or expired():
            diagnostic['reason'] = 'reference_or_time_budget'
            return diagnostic
        pairs = self._matcher.knnMatch(dq.astype(np.float32), desc, k=2)
        good = sorted((p[0] for p in pairs if len(p) == 2 and p[0].distance < self.ratio*p[1].distance),
                      key=lambda m: m.distance)
        if len(good) > 96 or expired():
            diagnostic['reason'] = 'match_or_time_budget'
            return diagnostic
        q = np.asarray([kq[m.queryIdx].pt for m in good]).reshape(-1, 2)
        t = pts[[m.trainIdx for m in good]]
        angle = math.radians(profile['rotation_median_deg'])
        fixed = profile['scale_median']*np.array(((math.cos(angle), -math.sin(angle)),
                                                 (math.sin(angle), math.cos(angle))))
        geometry = bounded_similarity(q, t, roi.center, scale_range=profile['scale_range'],
            rotation_limit_deg=profile['rotation_limit_deg'], prior_px=(pu, pv), search_radius_px=radius,
            fixed_transform=fixed)
        diagnostic.update(geometry)
        if expired():
            diagnostic.update(accepted=False, position=None, reason='time_budget')
        diagnostic['elapsed_ms'] = (time.perf_counter()-begun)*1000.
        diagnostic['published'] = diagnostic['accepted'] and self.scale_retry_mode == 'guarded'
        return diagnostic

    def _structural_shadow(self, roi, prior, search_radius, legacy_mask, references, diagnostic):
        import time
        begun = time.perf_counter()
        def stop(reason):
            diagnostic.update(reason=reason, elapsed_ms=round((time.perf_counter()-begun)*1000., 2))
        if (prior is None or search_radius is None or np.shape(prior) != (2,)
                or not np.isfinite(prior).all() or not math.isfinite(float(search_radius))
                or not 0 < float(search_radius) * self.corridor.scale <= 128):
            return stop("bounded_prior_required")
        diagnostic["attempted"] = True
        mask, evidence = build_bounded_structural_candidate(roi.image, self._mask, legacy_mask)
        diagnostic["mask"] = evidence
        if not evidence["eligible"]:
            return stop(evidence["reason"])
        # 40ms 是阶段间软预算，不宣称能抢占 OpenCV 单次调用。
        def expired():
            return time.perf_counter()-begun > .040
        if expired():
            return stop("time_budget")
        kq, dq = self._sift.detectAndCompute(self._gray(roi.image), mask)
        diagnostic["keypoints"] = 0 if dq is None else len(kq)
        if dq is None or len(kq) < self.min_inliers:
            return stop("few_query_keypoints")
        if len(kq) > 256 or expired():
            return stop("query_or_time_budget")
        pu, pv = self.corridor.to_pixel(*prior)
        radius = float(search_radius) * self.corridor.scale
        if references:
            pts, desc = references[0]
        else:
            reach = radius + QUERY_R_OUT + 4.
            pts, desc = self._gather(pu-reach, pv-reach, pu+reach, pv+reach)
        if len(pts) < 2:
            return stop("outside_corridor")
        # BFMatcher 的工作量同时受双方点数乘积限制，不只限制参考点单边。
        if len(pts) > 8192 or len(kq)*len(pts) > 262_144 or expired():
            return stop("reference_or_time_budget")
        pairs = self._matcher.knnMatch(dq.astype(np.float32), desc, k=2)
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < self.ratio*m[1].distance]
        if expired():
            return stop("time_budget")
        # 同一查询像素的多方向 SIFT 描述子/同一参考点不能重复充票。
        kept, seen_q, seen_t = [], [], set()
        for match in sorted(good, key=lambda item: item.distance):
            point = np.asarray(kq[match.queryIdx].pt)
            if (match.trainIdx not in seen_t
                    and not any(np.linalg.norm(point-other) <= 2. for other in seen_q)):
                kept.append(match)
                seen_q.append(point)
                seen_t.add(match.trainIdx)
        q = np.array([kq[m.queryIdx].pt for m in kept], np.float32).reshape(-1, 2)
        t = pts[[m.trainIdx for m in kept]]
        votes = t-(q-roi.center)
        near = np.hypot(votes[:, 0]-pu, votes[:, 1]-pv) <= radius+CLUSTER_PX
        # q/t/votes 始终同筛；后续空间统计不得错配过滤前的查询点。
        q, t, votes = q[near], t[near], votes[near]
        diagnostic.update(raw_matches=len(good), unique_matches=len(kept), matches=len(votes))
        if len(votes) < self.min_inliers:
            return stop("few_independent_reachable_matches")
        d = np.linalg.norm(votes[:, None]-votes[None, :], axis=2)
        seed = int(np.argmax((d <= CLUSTER_PX).sum(axis=1)))
        center = np.median(votes[d[seed] <= CLUSTER_PX], axis=0)
        residual = np.linalg.norm(votes-center, axis=1)
        inside = residual <= CLUSTER_PX
        inliers = int(inside.sum())
        rest = votes[residual > 4.*CLUSTER_PX]
        second = 0
        if len(rest):
            dr = np.linalg.norm(rest[:, None]-rest[None, :], axis=2)
            second = int((dr <= CLUSTER_PX).sum(axis=1).max())
        diagnostic.update(inliers=inliers, second=second)
        if inliers < self.min_inliers:
            return stop("few_inliers")
        if inliers < 2*second+2:
            return stop("ambiguous")
        support = q[inside]
        cells = np.floor(support/24.).astype(int)
        occupied = len(np.unique(cells, axis=0))
        hull_area = float(cv2.contourArea(cv2.convexHull(support)))
        singular = np.linalg.svd(support-support.mean(axis=0), compute_uv=False)
        minor_rms = float(singular[-1]/math.sqrt(inliers))
        rms = float(np.sqrt(np.mean(residual[inside]**2)))
        reachable = float(np.linalg.norm(center-(pu, pv))) <= radius
        diagnostic.update(occupied_cells=occupied, hull_area_px2=round(hull_area, 2),
                          minor_rms_px=round(minor_rms, 2), residual_rms_px=round(rms, 3),
                          prior_reachable=reachable)
        if occupied < 4 or hull_area < 400. or minor_rms < 4.:
            return stop("query_support_degenerate")
        if rms > 1.5:
            return stop("translation_residual")
        if not reachable:
            return stop("prior_unreachable")
        if expired():
            return stop("time_budget")
        diagnostic.update(quality_passed=True,
                          position=list(map(float, self.corridor.to_world(*center))))
        return stop("shadow_only_unvalidated_accuracy")

    def _locate_legacy_roi(self, roi, captured_at, started, *, prior=None, search_radius=None,
                           query_mask=None, mask_sink=None, reference_sink=None, calibration_sink=None):
        import time
        self.last_query_mask = dict(enabled=bool(self.icon_mask_enabled), ring_pixels=self._ring_pixels,
                                    valid_pixels=0, excluded_pixels=0)
        if roi is None:
            return Fix(None, math.inf, captured_at, reason="frame_invalid")
        explicit_mask = query_mask is not None
        if not explicit_mask:
            query_mask = self._mask
        if explicit_mask:
            if (not isinstance(query_mask, np.ndarray) or query_mask.dtype != np.uint8
                    or query_mask.shape != self._mask.shape or roi.image.shape[:2] != self._mask.shape
                    or np.any((query_mask != 0) & (query_mask != 255))):
                return Fix(None, math.inf, captured_at, reason='query_mask_invalid',
                           elapsed=time.perf_counter()-started)
            query_mask = cv2.bitwise_and(query_mask, self._mask)
            valid_pixels = int(np.count_nonzero(query_mask))
            self.last_query_mask.update(enabled=True, valid_pixels=valid_pixels,
                                        excluded_pixels=self._ring_pixels-valid_pixels)
            if valid_pixels < .5*self._ring_pixels:
                return Fix(None, math.inf, captured_at, reason='query_mask_too_small',
                           elapsed=time.perf_counter()-started)
        elif self.icon_mask_enabled:
            # 只消费本次 crop 的 BGR ROI；固定环不变，不缓存上一帧动态图标。
            if roi.image.shape[:2] != self._mask.shape:
                return Fix(None, math.inf, captured_at, reason="query_mask_shape_mismatch",
                           elapsed=time.perf_counter() - started)
            query_mask = build_icon_query_mask(roi.image, self._mask)
            valid_pixels = int(np.count_nonzero(query_mask))
            if valid_pixels < 0.5 * self._ring_pixels:
                self.last_query_mask["coarse_valid_pixels"] = valid_pixels
                query_mask, recovery = recover_blue_terrain_query_mask(roi.image, self._mask, query_mask)
                self.last_query_mask["recovery"] = recovery
                valid_pixels = int(np.count_nonzero(query_mask))
            self.last_query_mask.update(valid_pixels=valid_pixels,
                                        excluded_pixels=self._ring_pixels - valid_pixels)
            if mask_sink is not None:
                mask_sink.append(query_mask)
            if valid_pixels < 0.5 * self._ring_pixels:
                return Fix(None, math.inf, captured_at, reason="query_mask_too_small",
                           elapsed=time.perf_counter() - started)
        else:
            self.last_query_mask["valid_pixels"] = self._ring_pixels
        # 关闭时仍把原图灰度和同一个固定环直接传入原 SIFT，不做颜色分割。
        roi_gray = self._gray(roi.image)
        kq, dq = self._sift.detectAndCompute(roi_gray, query_mask)
        if dq is None or len(kq) < self.min_inliers:
            fb = self._local_patch_fallback(roi, roi_gray, query_mask, captured_at, started, prior, search_radius)
            if fb is not None:
                return fb
            return Fix(None, math.inf, captured_at, keypoints=0 if dq is None else len(kq),
                       reason="few_query_keypoints", elapsed=time.perf_counter() - started)
        scale = self.corridor.scale
        reach = QUERY_R_OUT + 4.0
        if prior is not None and search_radius is not None:
            pu, pv = self.corridor.to_pixel(*prior)
            r = float(search_radius) * scale + reach
            pts, desc = self._gather(pu - r, pv - r, pu + r, pv + r)
        else:
            h, w = self._gray_corridor.shape
            pts, desc = self._gather(0, 0, w - 1, h - 1)
        if reference_sink is not None:
            reference_sink.append((pts, desc))
        if len(pts) < 2:
            return Fix(None, math.inf, captured_at, keypoints=len(kq), reason="outside_corridor",
                       elapsed=time.perf_counter() - started)
        pairs = self._matcher.knnMatch(dq.astype(np.float32), desc, k=2)
        raw_good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        # 去重：同一参考点或同一查询像素(<=2px)的多方向 SIFT 描述子只计 1 票，防单个亮标刷票
        good, seen_q, seen_t = [], [], set()
        for m in sorted(raw_good, key=lambda item: item.distance):
            pt = kq[m.queryIdx].pt
            if m.trainIdx not in seen_t and not any((pt[0] - ox) ** 2 + (pt[1] - oy) ** 2 <= 4.0 for ox, oy in seen_q):
                good.append(m)
                seen_q.append(pt)
                seen_t.add(m.trainIdx)
        if len(good) < self.min_inliers:
            fb = self._local_patch_fallback(roi, roi_gray, query_mask, captured_at, started, prior, search_radius)
            if fb is not None:
                return fb
            return Fix(None, math.inf, captured_at, matches=len(good), keypoints=len(kq),
                       reason="few_matches", elapsed=time.perf_counter() - started)
        cu, cv = roi.center
        q = np.array([kq[m.queryIdx].pt for m in good], np.float32)
        t = pts[[m.trainIdx for m in good]]
        votes = t - (q - (cu, cv))
        if calibration_sink is not None and len(q) <= 96:
            calibration_sink.append((q.copy(), t.copy()))
        if prior is not None and search_radius is not None:
            pu, pv = self.corridor.to_pixel(*prior)
            near = np.hypot(votes[:, 0] - pu, votes[:, 1] - pv) <= float(search_radius) * scale + CLUSTER_PX
            q, votes = q[near], votes[near]
            if len(votes) < self.min_inliers:
                fb = self._local_patch_fallback(roi, roi_gray, query_mask, captured_at, started, prior, search_radius)
                if fb is not None:
                    return fb
                return Fix(None, math.inf, captured_at, matches=len(good), keypoints=len(kq),
                           reason="votes_outside_window", elapsed=time.perf_counter() - started)
        d = np.hypot(votes[:, None, 0] - votes[None, :, 0], votes[:, None, 1] - votes[None, :, 1])
        counts = (d <= CLUSTER_PX).sum(axis=1)
        i = int(np.argmax(counts))
        cluster = votes[d[i] <= CLUSTER_PX]
        center = np.median(cluster, axis=0)
        inl_mask = np.hypot(votes[:, 0] - center[0], votes[:, 1] - center[1]) <= CLUSTER_PX
        inliers = int(inl_mask.sum())
        rest = votes[np.hypot(votes[:, 0] - center[0], votes[:, 1] - center[1]) > 4.0 * CLUSTER_PX]
        second = 0
        if len(rest):
            dr = np.hypot(rest[:, None, 0] - rest[None, :, 0], rest[:, None, 1] - rest[None, :, 1])
            second = int((dr <= CLUSTER_PX).sum(axis=1).max())
        spread = float(np.sqrt(np.mean(np.sum((votes[inl_mask] - center) ** 2, axis=1)))) if inliers else math.inf
        reason = ""
        if inliers < self.min_inliers:
            reason = "few_inliers"
        elif inliers < 2 * second + 2:
            reason = "ambiguous"
        elif inliers < 10:
            # 少量内点时检查空间分布：防止全部挤在单角亮标/岩石上产生杠杆误锁
            sup = q[inl_mask]
            quads = {(float(px) >= cu, float(py) >= cv) for px, py in sup}
            span = max(float(sup[:, 0].max() - sup[:, 0].min()), float(sup[:, 1].max() - sup[:, 1].min()))
            if len(quads) < 2 and span < 18.0:
                reason = "degenerate_support"
        u_final, v_final = float(center[0]), float(center[1])
        sigma_px = 1.5 + 2.0 * spread / math.sqrt(max(inliers, 1)) + 6.0 / max(inliers, 1)
        backend_name = self.backend
        if not reason and (spread >= 0.45 or inliers < 12):
            u_ref, v_ref, refined = self._refine_subpixel_phase(roi, roi_gray, u_final, v_final)
            if refined:
                u_final, v_final = u_ref, v_ref
                sigma_px = max(0.6, sigma_px * 0.55)
                backend_name = "sift_phase_subpx"
        world = self.corridor.to_world(u_final, v_final)
        if reason:
            fb = self._local_patch_fallback(roi, roi_gray, query_mask, captured_at, started, prior, search_radius)
            if fb is not None:
                return fb
        return Fix(world, sigma_px / scale, captured_at, inliers=inliers, second=second, matches=len(good),
                   keypoints=len(kq), accepted=not reason, backend=backend_name, reason=reason,
                   elapsed=time.perf_counter() - started)

    @staticmethod
    def _scharr_mag(gray: np.ndarray) -> np.ndarray:
        gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
        mag = cv2.magnitude(gx, gy)
        return np.clip(mag * 0.25, 0.0, 255.0).astype(np.float32)

    def _grad_corridor_map(self) -> np.ndarray:
        cached = getattr(self, "_grad_corridor", None)
        if cached is None:
            cached = self._scharr_mag(self._gray_corridor)
            self._grad_corridor = cached
        return cached

    @staticmethod
    def _verify_quadrant_agreement(ref_dog: np.ndarray, qry_dog: np.ndarray, mask: np.ndarray,
                                   cu: float, cv_y: float) -> bool:
        """校验环形 4 个象限在落点处的独立相关性，阻断开阔草地/水面重复纹理误锁。"""
        h, w = mask.shape[:2]
        yy, xx = np.mgrid[:h, :w]
        valid_quads = 0
        passed_quads = 0
        for qx in (False, True):
            for qy in (False, True):
                qmask = (mask > 0) & ((xx >= cu) if qx else (xx < cu)) & ((yy >= cv_y) if qy else (yy < cv_y))
                cnt = int(np.count_nonzero(qmask))
                if cnt < 80:
                    continue
                r_vals = ref_dog[qmask]
                q_vals = qry_dog[qmask]
                r_c = r_vals - float(r_vals.mean())
                q_c = q_vals - float(q_vals.mean())
                r_n = float(np.linalg.norm(r_c))
                q_n = float(np.linalg.norm(q_c))
                if r_n < 1e-3 or q_n < 1e-3:
                    continue
                valid_quads += 1
                corr = float(np.dot(r_c, q_c) / (r_n * q_n))
                if corr >= 0.22:
                    passed_quads += 1
        if valid_quads < 2:
            return False
        return passed_quads >= (3 if valid_quads >= 4 else valid_quads)

    def _local_patch_fallback(self, roi, roi_gray, query_mask, captured_at, started, prior, search_radius):
        """SIFT 低纹理回退：优先频域相位相关 + Huber-IRLS 残差稳健加权 + 航向预测椭圆重锁，未命中再回落双通道金字塔。"""
        import time
        if not (self.dense_fallback_enabled or os.environ.get("SKIBO_DENSE_FALLBACK") == "1"):
            return None
        if prior is None or query_mask is None:
            return None
        from .spectral_localizer import spectral_locate
        spectral = spectral_locate(
            self, roi, roi_gray, query_mask, captured_at, started, prior, search_radius,
            heading_deg=getattr(self, "_motion_heading_deg", None),
        )
        if spectral is not None and spectral.accepted:
            return spectral
        try:
            scale = self.corridor.scale
            pu, pv = self.corridor.to_pixel(*prior)
            if not (math.isfinite(pu) and math.isfinite(pv)):
                return None
            h_q, w_q = roi_gray.shape[:2]
            cu, cv_y = roi.center
            # 严格掩膜：在原查询环基础上额外挖空 r<=34px（覆盖中心箭头 + 视野扇形），并自动剔除亮白/高饱和 UI 标
            yy, xx = np.mgrid[:h_q, :w_q]
            outer_only = ((xx - cu) ** 2 + (yy - cv_y) ** 2) >= (34.0 * 34.0)
            strict_mask = np.where(outer_only, query_mask, 0).astype(np.uint8)
            strict_mask = self._hud_icon_suppression_mask(roi.image, strict_mask)
            if int(np.count_nonzero(strict_mask)) < 400:
                return None
            pad = 24
            if search_radius is not None:
                pad = max(12, min(38, int(round(float(search_radius) * scale))))
            ch, cw = self._gray_corridor.shape[:2]
            x0 = int(math.floor(pu - cu)) - pad
            y0 = int(math.floor(pv - cv_y)) - pad
            x1 = int(math.ceil(pu - cu + w_q)) + pad
            y1 = int(math.ceil(pv - cv_y + h_q)) + pad
            x0c, y0c = max(0, x0), max(0, y0)
            x1c, y1c = min(cw, x1), min(ch, y1)
            if x1c - x0c < w_q + 4 or y1c - y0c < h_q + 4:
                return None
            search_dog = self._dog_corridor_map()[y0c:y1c, x0c:x1c]
            search_grad = self._grad_corridor_map()[y0c:y1c, x0c:x1c]
            tmpl_dog = self._dog_bandpass(roi_gray)
            tmpl_grad = self._scharr_mag(roi_gray)

            # 阶段 1：0.5x 降采样粗配（DoG 带通抗昼夜亮度漂移 + Scharr 梯度抗雾效）
            ds_w, ds_h = max(16, w_q // 2), max(16, h_q // 2)
            ss_w, ss_h = max(ds_w + 2, search_dog.shape[1] // 2), max(ds_h + 2, search_dog.shape[0] // 2)
            c_s_dog = cv2.resize(search_dog, (ss_w, ss_h), interpolation=cv2.INTER_AREA)
            c_s_grad = cv2.resize(search_grad, (ss_w, ss_h), interpolation=cv2.INTER_AREA)
            c_t_dog = cv2.resize(tmpl_dog, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
            c_t_grad = cv2.resize(tmpl_grad, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
            c_mask = (cv2.resize(strict_mask, (ds_w, ds_h), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
            c_rd = cv2.matchTemplate(c_s_dog, c_t_dog, cv2.TM_CCOEFF_NORMED, mask=c_mask)
            c_rg = cv2.matchTemplate(c_s_grad, c_t_grad, cv2.TM_CCOEFF_NORMED, mask=c_mask)
            c_map = 0.55 * np.nan_to_num(c_rd, nan=-1.0, posinf=-1.0, neginf=-1.0) + \
                    0.45 * np.nan_to_num(c_rg, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, c_val, _, c_loc = cv2.minMaxLoc(c_map)
            if not math.isfinite(float(c_val)) or float(c_val) < 0.34:
                return None

            # 阶段 2：原分辨率围绕粗配峰 ±5px 精配
            est_x, est_y = int(c_loc[0]) * 2, int(c_loc[1]) * 2
            fx0 = max(0, est_x - 5)
            fy0 = max(0, est_y - 5)
            fx1 = min(search_dog.shape[1], est_x + w_q + 6)
            fy1 = min(search_dog.shape[0], est_y + h_q + 6)
            if fx1 - fx0 < w_q + 2 or fy1 - fy0 < h_q + 2:
                return None
            res_dog = cv2.matchTemplate(search_dog[fy0:fy1, fx0:fx1], tmpl_dog, cv2.TM_CCOEFF_NORMED, mask=strict_mask)
            res_grad = cv2.matchTemplate(search_grad[fy0:fy1, fx0:fx1], tmpl_grad, cv2.TM_CCOEFF_NORMED, mask=strict_mask)
            score_map = 0.55 * np.nan_to_num(res_dog, nan=-1.0, posinf=-1.0, neginf=-1.0) + \
                        0.45 * np.nan_to_num(res_grad, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, best_val, _, best_loc = cv2.minMaxLoc(score_map)
            best_val = float(best_val)
            if not math.isfinite(best_val) or best_val < 0.34:
                return None
            bx, by = int(best_loc[0]), int(best_loc[1])
            # 抑制粗配峰附近后在粗配图检查全局次峰，防止开阔草地重复纹理误锁
            c_sup = c_map.copy()
            ch_c, cw_c = c_sup.shape[:2]
            cx_c, cy_c = int(c_loc[0]), int(c_loc[1])
            c_sup[max(0, cy_c - 3):min(ch_c, cy_c + 4), max(0, cx_c - 3):min(cw_c, cx_c + 4)] = -1.0
            _, second_val, _, _ = cv2.minMaxLoc(c_sup)
            second_val = float(second_val) if math.isfinite(second_val) else 0.0
            if float(c_val) - second_val < 0.06:
                return None

            # 阶段 3：4 象限独立一致性校验，杜绝重复纹理或单角误匹配
            matched_ref_dog = search_dog[fy0 + by:fy0 + by + h_q, fx0 + bx:fx0 + bx + w_q]
            if matched_ref_dog.shape == tmpl_dog.shape:
                if not self._verify_quadrant_agreement(matched_ref_dog, tmpl_dog, strict_mask, cu, cv_y):
                    return None

            sh, sw = score_map.shape[:2]
            dx_sub = dy_sub = 0.0
            if 1 <= bx < sw - 1:
                l_v, c_v, r_v = float(score_map[by, bx - 1]), best_val, float(score_map[by, bx + 1])
                denom = l_v - 2.0 * c_v + r_v
                if abs(denom) > 1e-6:
                    dx_sub = max(-0.5, min(0.5, 0.5 * (l_v - r_v) / denom))
            if 1 <= by < sh - 1:
                u_v, c_v, d_v = float(score_map[by - 1, bx]), best_val, float(score_map[by + 1, bx])
                denom = u_v - 2.0 * c_v + d_v
                if abs(denom) > 1e-6:
                    dy_sub = max(-0.5, min(0.5, 0.5 * (u_v - d_v) / denom))
            u = float(x0c + fx0 + bx + dx_sub + cu)
            v = float(y0c + fy0 + by + dy_sub + cv_y)
            world = self.corridor.to_world(u, v)
            sigma_px = max(2.2, 6.8 - 7.5 * best_val)
            return Fix(world, sigma_px / scale, captured_at,
                       inliers=max(6, int(round(best_val * 20))),
                       second=max(0, int(round(max(0.0, second_val) * 20))),
                       matches=1, keypoints=0, accepted=True,
                       backend="dense_ncc", reason="patch_fallback",
                       elapsed=time.perf_counter() - started)
        except Exception:
            return None


# ── 方案 C：LoFTR 预留 ──

LOFTR_WEIGHTS_ENV = "SKIBO_LOFTR_WEIGHTS"


def loftr_status() -> dict:
    """检查方案 C 运行条件；只做导入探测，不下载任何东西。"""
    status = dict(torch=False, cuda=False, kornia=False, weights=None, ready=False, problems=[])
    try:
        import torch  # noqa: F401
        status["torch"] = True
        status["cuda"] = bool(torch.cuda.is_available())
        if status["cuda"]:
            status["device"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # pragma: no cover - 环境相关
        status["problems"].append(f"未安装 PyTorch：{type(exc).__name__}")
    try:
        import kornia  # noqa: F401
        status["kornia"] = True
    except Exception as exc:  # pragma: no cover - 环境相关
        status["problems"].append(f"未安装 kornia：{type(exc).__name__}")
    weights = os.environ.get(LOFTR_WEIGHTS_ENV, "")
    if weights and Path(weights).is_file():
        status["weights"] = weights
    else:
        status["problems"].append(f"未配置本地 LoFTR 权重（环境变量 {LOFTR_WEIGHTS_ENV}）")
    if status["torch"] and not status["cuda"]:
        status["problems"].append("没有可用的 NVIDIA CUDA 显卡")
    status["ready"] = status["torch"] and status["cuda"] and status["kornia"] and bool(status["weights"])
    return status


class LoftrLocalizer:
    """方案 B 占位：接口与 ``SiftCorridorLocalizer.locate`` 相同，匹配逻辑待后续实现。"""

    backend = "loftr"

    def __init__(self, corridor: CorridorImage):
        status = loftr_status()
        if not status["ready"]:
            raise LocalizerUnavailable("方案 B（LoFTR）当前不可用：" + "；".join(status["problems"]))
        # 依赖齐全也先拒绝：匹配实现尚未完成，绝不静默退回 SIFT。
        raise LocalizerUnavailable("方案 B（LoFTR）匹配逻辑尚未实现，本版本只预留接口；请改用方案 A")

    def locate(self, frame, captured_at, *, prior=None, search_radius=None) -> Fix:  # pragma: no cover
        raise NotImplementedError


BACKENDS = {"sift": SiftCorridorLocalizer, "loftr": LoftrLocalizer}


def create_localizer(backend: str, corridor: CorridorImage, **options):
    cls = BACKENDS.get(backend)
    if cls is None:
        raise LocalizerUnavailable(f"未知定位后端：{backend}")
    return cls(corridor, **options)


__all__ = ["BACKENDS", "CorridorImage", "Fix", "LoftrLocalizer", "LocalizerUnavailable",
           "SiftCorridorLocalizer", "create_localizer", "loftr_status"]
