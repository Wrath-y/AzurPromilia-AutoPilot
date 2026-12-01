"""陆行同源双层小地图定位器 v73（纯自研）：
1. 抗半透明双通道 ±20px 小窗口快层：同时计算 Scharr 边缘梯度幅值图（滤除小地图半透明透景亮度干扰，
   锁死道路/崖壁/水域轮廓）与灰度图，按 0.65 梯度 + 0.35 灰度融合响应并做亚像素抛物线细化（~3~4ms/帧）；
2. 恒定地速航位推算 + 自适应平滑滤波：结合小地图箭头朝向与已知/自适应地速，每帧先预测当前位置作为
   ±20px 搜索中心，视觉命中时做平滑融合抑制单帧抖动，短时低纹理盲区（≤1.6s）平滑滑行不乱跳；
3. 慢层 SIFT 绝对锚定：与路线录制共用同一套 8192->recording_grid 坐标系，每 0.4s 融合锚定消除累计漂移。
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from pathlib import Path
import time

import cv2
import numpy as np

from .arrow import ArrowReader
from .geometry import MINIMAP_RADIUS_PX, crop_minimap, ring_mask, unit
from .icon_template_mask import apply_template_icon_mask
from .localizer import CorridorImage, QUERY_HALF, QUERY_R_IN, QUERY_R_OUT, SiftCorridorLocalizer


class _BoundedTileCache(OrderedDict):
    """只保留最近访问的 16 张 SIFT 瓦片，防止长陆行路线内存膨胀。"""
    def __init__(self, max_tiles: int = 16):
        super().__init__()
        self._max_tiles = max(4, int(max_tiles))

    def get(self, key, default=None):
        if key in self:
            self.move_to_end(key)
        return super().get(key, default)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        while len(self) > self._max_tiles:
            self.popitem(last=False)


@dataclass(frozen=True)
class GroundFix:
    position: tuple[float, float] | None
    accepted: bool
    backend: str
    captured_at: float
    heading: float | None = None
    score: float = 0.0
    margin: float = 0.0
    inliers: int = 0
    error_units: float = 0.0
    elapsed_ms: float = 0.0
    blind_seconds: float = 0.0
    speed_u_s: float = 0.0
    reason: str = ''


def _scharr_magnitude_u8(gray: np.ndarray) -> np.ndarray:
    """计算抗半透明透景的 Scharr 边缘梯度幅值图（uint8），突出道路/岸线/建筑轮廓。"""
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    # 按 98 分位温和归一化，避免偶发高亮图标压缩整体动态范围
    p98 = float(np.percentile(mag, 98)) if mag.size else 1.0
    scale = 255.0 / max(p98, 25.0)
    return np.clip(mag * scale, 0.0, 255.0).astype(np.uint8)


def _subpixel_peak(res: np.ndarray, mx: int, my: int) -> tuple[float, float]:
    """在 3×3 响应邻域内做一维抛物线插值，返回亚像素偏移 (dx, dy) ∈ [-0.5, 0.5]。"""
    h, w = res.shape
    dx = 0.0
    dy = 0.0
    if 0 < mx < w - 1:
        left, mid, right = float(res[my, mx - 1]), float(res[my, mx]), float(res[my, mx + 1])
        denom = left - 2.0 * mid + right
        if abs(denom) > 1e-6:
            dx = max(-0.5, min(0.5, 0.5 * (left - right) / denom))
    if 0 < my < h - 1:
        up, mid, down = float(res[my - 1, mx]), float(res[my, mx]), float(res[my + 1, mx])
        denom = up - 2.0 * mid + down
        if abs(denom) > 1e-6:
            dy = max(-0.5, min(0.5, 0.5 * (up - down) / denom))
    return dx, dy


class GroundHybridLocalizer:
    """陆行双层混合定位器：抗半透明梯度+灰度 ±20px 快层 + 地速预测滤波 + SIFT 绝对锚定。"""

    FAST_SEARCH_PX = 20
    FAST_MIN_SCORE = 0.36
    FAST_HIGH_SCORE = 0.58
    FAST_MIN_MARGIN = 0.035
    GRAD_WEIGHT = 0.65
    GRAY_WEIGHT = 0.35
    SIFT_CADENCE_SECONDS = 0.40
    SIFT_SEARCH_ANCHORED = 110.0
    SIFT_SEARCH_RECOVERY = 260.0
    MAX_BLIND_COAST_SECONDS = 1.60
    DEFAULT_SPEED_M_S = 6.4

    def __init__(
        self,
        corridor: CorridorImage,
        *,
        units_per_meter: float = 3.2768,
        asset_dir: Path | None = None,
        icon_mask_enabled: bool = True,
        ground_speed_units_per_sec: float | None = None,
    ):
        self.corridor = corridor
        self.units_per_meter = float(units_per_meter or 3.2768)
        self.icon_mask_enabled = bool(icon_mask_enabled)
        self._asset_dir = Path(asset_dir) if asset_dir is not None else None
        self.sift = SiftCorridorLocalizer(corridor, icon_mask_enabled=icon_mask_enabled)
        self.sift._tiles = _BoundedTileCache(16)
        self.arrow = ArrowReader(asset_dir=asset_dir) if asset_dir is not None else ArrowReader()
        self._gray_corridor = self.sift._gray_corridor
        self._grad_corridor = _scharr_magnitude_u8(self._gray_corridor)
        side = 2 * QUERY_HALF + 1
        self._ring_mask = ring_mask(side, (QUERY_HALF + 0.5, float(QUERY_HALF)), QUERY_R_IN, QUERY_R_OUT)
        self._ring_pixels = int(np.count_nonzero(self._ring_mask))
        default_u_s = self.DEFAULT_SPEED_M_S * self.units_per_meter
        if (isinstance(ground_speed_units_per_sec, (int, float))
                and math.isfinite(ground_speed_units_per_sec)
                and 4.0 <= float(ground_speed_units_per_sec) <= 120.0):
            self._base_speed_u_s = float(ground_speed_units_per_sec)
        else:
            self._base_speed_u_s = default_u_s
        self.reset()

    @classmethod
    def from_world(
        cls,
        world,
        *,
        units_per_meter: float = 3.2768,
        asset_dir: Path | None = None,
        icon_mask_enabled: bool = True,
        ground_speed_units_per_sec: float | None = None,
    ) -> 'GroundHybridLocalizer':
        from src.image.detection_assets import read_image
        path = getattr(world, 'base_image_path', None)
        if not path:
            raise ValueError('当前地图缺少底图路径，无法初始化陆行同源定位器')
        base = read_image(path, cv2.IMREAD_COLOR)
        if base is None:
            raise ValueError('当前地图底图无法解码，无法初始化陆行同源定位器')
        px_per_unit = MINIMAP_RADIUS_PX / (float(world.minimap.radius_m) * float(units_per_meter))
        grid = CorridorImage.recording_grid(base, px_per_unit)
        del base
        return cls(
            grid,
            units_per_meter=units_per_meter,
            asset_dir=asset_dir,
            icon_mask_enabled=icon_mask_enabled,
            ground_speed_units_per_sec=ground_speed_units_per_sec,
        )

    def reset(self) -> None:
        self._last_sift_at = -math.inf
        self._last_visual_at = -math.inf
        self._last_pose_at = -math.inf
        self._last_visual_pos: tuple[float, float] | None = None
        self._last_heading: float | None = None
        self._speed_u_s = self._base_speed_u_s

    def _predict_position(
        self,
        prior: tuple[float, float] | None,
        stamp: float,
        *,
        moving: bool,
        heading: float | None,
    ) -> tuple[float, float] | None:
        if prior is None:
            return None
        if not moving or heading is None or not math.isfinite(self._last_pose_at):
            return prior
        dt = float(stamp - self._last_pose_at)
        if not (0.0 < dt <= 0.6):
            return prior
        ux, uy = unit(heading)
        step = self._speed_u_s * dt
        return (float(prior[0]) + ux * step, float(prior[1]) + uy * step)

    def _update_speed_ema(self, new_pos: tuple[float, float], stamp: float, *, moving: bool) -> None:
        if (moving and self._last_visual_pos is not None
                and math.isfinite(self._last_visual_at)):
            dt = float(stamp - self._last_visual_at)
            if 0.04 <= dt <= 0.8:
                dist = math.hypot(new_pos[0] - self._last_visual_pos[0],
                                  new_pos[1] - self._last_visual_pos[1])
                measured = dist / dt
                lo = 2.5 * self.units_per_meter
                hi = 22.0 * self.units_per_meter
                if lo <= measured <= hi:
                    self._speed_u_s = 0.85 * self._speed_u_s + 0.15 * measured
        self._last_visual_pos = new_pos
        self._last_visual_at = stamp

    def _fast_track(self, frame: np.ndarray, center_world: tuple[float, float], search_px: int | None = None):
        """在预测中心 ±20px 内执行抗半透明梯度+灰度融合模板匹配与亚像素细化。"""
        roi = crop_minimap(frame, QUERY_HALF)
        if roi is None or roi.image is None:
            return None, 0.0, 0.0, 'bad_minimap_crop'
        q_bgr = roi.image
        if q_bgr.shape[0] != 2 * QUERY_HALF + 1 or q_bgr.shape[1] != 2 * QUERY_HALF + 1:
            return None, 0.0, 0.0, 'bad_minimap_crop'
        q_gray = cv2.cvtColor(q_bgr, cv2.COLOR_BGR2GRAY) if q_bgr.ndim == 3 else q_bgr
        q_grad = _scharr_magnitude_u8(q_gray)
        pu, pv = self.corridor.to_pixel(float(center_world[0]), float(center_world[1]))
        h, w = self._gray_corridor.shape
        rad = int(search_px or self.FAST_SEARCH_PX)
        x0 = max(0, int(round(pu)) - QUERY_HALF - rad)
        y0 = max(0, int(round(pv)) - QUERY_HALF - rad)
        x1 = min(w, int(round(pu)) + QUERY_HALF + rad + 1)
        y1 = min(h, int(round(pv)) + QUERY_HALF + rad + 1)
        qh, qw = q_gray.shape[:2]
        if (x1 - x0) < qw + 2 or (y1 - y0) < qh + 2:
            return None, 0.0, 0.0, 'out_of_corridor_bounds'

        ref_grad = self._grad_corridor[y0:y1, x0:x1]
        ref_gray = self._gray_corridor[y0:y1, x0:x1]
        eff_mask = self._ring_mask
        if self.icon_mask_enabled and q_bgr.ndim == 3 and q_bgr.shape[2] == 3:
            try:
                tpl_mask, tpl_hits = apply_template_icon_mask(
                    q_bgr, self._ring_mask, asset_dir=self._asset_dir)
                if tpl_hits and int(np.count_nonzero(tpl_mask)) >= int(0.45 * self._ring_pixels):
                    eff_mask = tpl_mask
            except Exception:
                eff_mask = self._ring_mask
        res_grad = cv2.matchTemplate(ref_grad, q_grad, cv2.TM_CCOEFF_NORMED, mask=eff_mask)
        res_gray = cv2.matchTemplate(ref_gray, q_gray, cv2.TM_CCOEFF_NORMED, mask=eff_mask)
        if res_grad is None or res_gray is None or res_grad.size == 0:
            return None, 0.0, 0.0, 'invalid_response'
        rg = np.where(np.isfinite(res_grad), res_grad, -1.0)
        ry = np.where(np.isfinite(res_gray), res_gray, -1.0)
        res_clean = self.GRAD_WEIGHT * rg + self.GRAY_WEIGHT * ry

        _, max_val, _, max_loc = cv2.minMaxLoc(res_clean)
        mx, my = int(max_loc[0]), int(max_loc[1])
        score = float(max_val)
        suppressed = res_clean.copy()
        sy0, sy1 = max(0, my - 7), min(suppressed.shape[0], my + 8)
        sx0, sx1 = max(0, mx - 7), min(suppressed.shape[1], mx + 8)
        suppressed[sy0:sy1, sx0:sx1] = -1.0
        second = float(np.max(suppressed)) if suppressed.size else -1.0
        margin = score - max(0.0, second)
        if score < self.FAST_MIN_SCORE or (score < self.FAST_HIGH_SCORE and margin < self.FAST_MIN_MARGIN):
            return None, score, margin, 'low_score_or_margin'
        dx, dy = _subpixel_peak(res_clean, mx, my)
        u = x0 + mx + float(roi.center[0]) + dx
        v = y0 + my + float(roi.center[1]) + dy
        wx, wy = self.corridor.to_world(u, v)
        if not (math.isfinite(wx) and math.isfinite(wy)):
            return None, score, margin, 'non_finite_world'
        return (float(wx), float(wy)), score, margin, 'ok'

    def locate(
        self,
        frame: np.ndarray,
        stamp: float,
        prior: tuple[float, float] | None,
        *,
        force_sift: bool = False,
        moving: bool = False,
        heading_hint: float | None = None,
    ) -> GroundFix:
        t0 = time.perf_counter()
        heading = None
        try:
            arr = self.arrow.read_frame(frame)
            if arr.accepted and arr.heading is not None and math.isfinite(arr.heading):
                heading = float(arr.heading) % 360.0
                self._last_heading = heading
        except Exception:
            heading = None
        eff_heading = heading if heading is not None else (heading_hint if heading_hint is not None else self._last_heading)

        pred_pos = self._predict_position(prior, stamp, moving=moving, heading=eff_heading)
        search_center = pred_pos if pred_pos is not None else prior

        fast_pos = None
        fast_score = 0.0
        fast_margin = 0.0
        fast_reason = 'no_prior'
        if search_center is not None and not force_sift:
            fast_pos, fast_score, fast_margin, fast_reason = self._fast_track(frame, search_center)
            if fast_pos is not None:
                dt = max(0.08, float(stamp - self._last_pose_at)) if math.isfinite(self._last_pose_at) else 0.5
                max_step = max(18.0, 24.0 * self.units_per_meter * min(dt, 2.0))
                if math.hypot(fast_pos[0] - search_center[0], fast_pos[1] - search_center[1]) > max_step:
                    fast_pos = None
                    fast_reason = 'step_exceeded'

        need_sift = (
            force_sift
            or fast_pos is None
            or not math.isfinite(self._last_sift_at)
            or (stamp - self._last_sift_at) >= self.SIFT_CADENCE_SECONDS
        )
        sift_fix = None
        if need_sift:
            sift_prior = fast_pos if fast_pos is not None else search_center
            search_r = self.SIFT_SEARCH_ANCHORED if fast_pos is not None else self.SIFT_SEARCH_RECOVERY
            try:
                sift_fix = self.sift.locate(frame, stamp, prior=sift_prior, search_radius=search_r)
            except Exception:
                sift_fix = None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if sift_fix is not None and sift_fix.accepted and sift_fix.position is not None:
            sx, sy = float(sift_fix.position[0]), float(sift_fix.position[1])
            self._last_sift_at = stamp
            self._last_pose_at = stamp
            if fast_pos is not None and math.hypot(sx - fast_pos[0], sy - fast_pos[1]) <= 12.0 * self.units_per_meter:
                fx = 0.72 * sx + 0.28 * fast_pos[0]
                fy = 0.72 * sy + 0.28 * fast_pos[1]
                out_pos = (fx, fy)
                backend = 'sift_fused'
            elif pred_pos is not None and math.hypot(sx - pred_pos[0], sy - pred_pos[1]) <= 10.0 * self.units_per_meter:
                fx = 0.85 * sx + 0.15 * pred_pos[0]
                fy = 0.85 * sy + 0.15 * pred_pos[1]
                out_pos = (fx, fy)
                backend = 'sift_anchor'
            else:
                out_pos = (sx, sy)
                backend = 'sift_anchor'
            self._update_speed_ema(out_pos, stamp, moving=moving)
            return GroundFix(
                position=out_pos, accepted=True, backend=backend,
                captured_at=stamp, heading=heading, score=fast_score, margin=fast_margin,
                inliers=int(sift_fix.inliers), error_units=min(3.5, float(sift_fix.sigma or 3.0)),
                elapsed_ms=elapsed_ms, blind_seconds=0.0, speed_u_s=self._speed_u_s, reason='ok',
            )

        if fast_pos is not None:
            # 轻度 α-β 平滑滤波：抑制单帧 1~2px 跳动，保持高速响应
            if pred_pos is not None and math.hypot(fast_pos[0] - pred_pos[0], fast_pos[1] - pred_pos[1]) <= 8.0 * self.units_per_meter:
                out_pos = (0.72 * fast_pos[0] + 0.28 * pred_pos[0],
                           0.72 * fast_pos[1] + 0.28 * pred_pos[1])
            else:
                out_pos = fast_pos
            self._last_pose_at = stamp
            self._update_speed_ema(out_pos, stamp, moving=moving)
            return GroundFix(
                position=out_pos, accepted=True, backend='fast_patch',
                captured_at=stamp, heading=heading, score=fast_score, margin=fast_margin,
                inliers=0, error_units=4.5, elapsed_ms=elapsed_ms,
                blind_seconds=0.0, speed_u_s=self._speed_u_s, reason='ok',
            )

        # 低纹理/半透明短时盲区：使用恒定地速航位推算平滑滑行（上限 1.6s），防止乱跳或急停
        blind_s = float(stamp - self._last_visual_at) if math.isfinite(self._last_visual_at) else math.inf
        if moving and pred_pos is not None and 0.0 <= blind_s <= self.MAX_BLIND_COAST_SECONDS:
            self._last_pose_at = stamp
            return GroundFix(
                position=pred_pos, accepted=True, backend='dead_reckoning',
                captured_at=stamp, heading=heading, score=fast_score, margin=fast_margin,
                inliers=0, error_units=6.0 + blind_s * 4.0, elapsed_ms=elapsed_ms,
                blind_seconds=blind_s, speed_u_s=self._speed_u_s, reason='blind_coast',
            )

        return GroundFix(
            position=None, accepted=False, backend='hybrid_miss',
            captured_at=stamp, heading=heading, score=fast_score, margin=fast_margin,
            inliers=int(getattr(sift_fix, 'inliers', 0) or 0), error_units=0.0,
            elapsed_ms=elapsed_ms, blind_seconds=blind_s if math.isfinite(blind_s) else 0.0,
            speed_u_s=self._speed_u_s, reason=getattr(sift_fix, 'reason', '') or fast_reason,
        )
