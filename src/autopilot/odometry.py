"""小地图视觉里程计：环形窗相位相关测地形平移 → 世界速度（方案 B 感知层）。

小地图北朝上、比例固定，所以两帧之间地形只做平移：玩家向东飞，地形向西（左）
移；向北飞，地形向下移。对"当前帧 vs 约 0.5s 前的关键帧"做相位相关，得到亚像素
平移，再换算为世界速度。与绝对定位（SIFT）互补：

* 不依赖底图与小地图渲染是否一致，弱纹理区也常有可用峰；
* 直接给出"对地航迹角"，可以独立校验箭头朝向与镜头朝向。

静态叠加物（箭头、视野扇形、圆环）会在零位移处产生假峰，所以：中心 ``INNER_R``
内与外圈过渡环用窗函数屏蔽；预测在动时，零位移附近不参与找峰。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .geometry import crop_minimap

HALF = 80               # ROI 161×161（1080p）
FFT_SIDE = 160
INNER_R = 26.0          # 屏蔽箭头与扇形根部
OUTER_R = 80.0          # 有效半径 84.8 内留余量
TAPER = 8.0
KEY_AGE = (0.30, 1.20)  # 关键帧年龄窗口（秒）
TARGET_AGE = 0.55
MIN_INTERVAL = 0.20     # 两次输出的最小间隔（可能共享关键帧/区间，不能视作独立证据）
PSR_MIN = 7.0
PEAK_MIN = 0.06
ZERO_EXCLUDE_PX = 1.6


@dataclass(frozen=True)
class OdometryReading:
    """``shift_px``：当前帧相对关键帧的地形平移（x 右、y 下）；``velocity`` 为世界单位/秒。"""

    captured_at: float          # 区间中点（perf_counter 秒）
    dt: float
    shift_px: tuple[float, float]
    velocity: tuple[float, float]
    sigma: float                # 速度标准差（单位/秒，各向同性近似）
    peak: float
    psr: float
    zero_excluded: bool
    accepted: bool
    reason: str = ""
    # 以下仅为来源/质量诊断，不扩大原 PSR/peak 接受门，不声称是独立观测。
    source_start: float | None = None
    source_end: float | None = None
    key_id: int | None = None
    frame_id: int | None = None
    key_uses: int = 0
    overlap_seconds: float = 0.0
    texture_rms: tuple[float, float] | None = None
    texture_fraction: tuple[float, float] | None = None
    prediction_residual_px: float | None = None
    search_limited: bool = False

    @property
    def speed(self) -> float:
        return math.hypot(*self.velocity)

    def to_dict(self) -> dict:
        return dict(captured_at=self.captured_at, dt=round(self.dt, 3),
                    shift_px=[round(v, 2) for v in self.shift_px],
                    velocity=[round(v, 2) for v in self.velocity], sigma=round(self.sigma, 2),
                    peak=round(self.peak, 3), psr=round(self.psr, 2), zero_excluded=self.zero_excluded,
                    accepted=self.accepted, reason=self.reason,
                    source_start=self.source_start, source_end=self.source_end,
                    key_id=self.key_id, frame_id=self.frame_id, key_uses=self.key_uses,
                    overlap_seconds=round(self.overlap_seconds, 3),
                    texture_rms=None if self.texture_rms is None else [round(v, 3) for v in self.texture_rms],
                    texture_fraction=None if self.texture_fraction is None else [round(v, 3) for v in self.texture_fraction],
                    prediction_residual_px=self.prediction_residual_px, search_limited=self.search_limited,
                    quality_mode="diagnostics_only", independent_camera_evidence=False)


def _window() -> np.ndarray:
    n = FFT_SIDE
    c = (n - 1) / 2.0
    ys, xs = np.mgrid[:n, :n].astype(np.float32)
    d = np.hypot(xs - c, ys - c)
    rise = np.clip((d - INNER_R) / TAPER, 0.0, 1.0)
    fall = np.clip((OUTER_R - d) / TAPER, 0.0, 1.0)
    w = 0.5 - 0.5 * np.cos(np.pi * rise)
    w *= 0.5 - 0.5 * np.cos(np.pi * fall)
    return w.astype(np.float32)


class MinimapOdometry:
    """线程不安全；按帧顺序调用 ``update``。"""

    def __init__(self, px_per_unit: float, *, key_age=KEY_AGE, target_age=TARGET_AGE,
                 min_interval=MIN_INTERVAL, psr_min=PSR_MIN, peak_min=PEAK_MIN):
        if not px_per_unit > 0:
            raise ValueError("px_per_unit 必须为正")
        self.px_per_unit = float(px_per_unit)
        self.key_age = key_age
        self.target_age = float(target_age)
        self.min_interval = float(min_interval)
        self.psr_min = float(psr_min)
        self.peak_min = float(peak_min)
        self._window = _window()
        self._history: deque = deque(maxlen=48)
        self._last_output_at = -math.inf
        self._last_interval = None
        self._frame_id = 0  # reset 后也不复用来源身份
        self._last_input_at = -math.inf
        self._texture_mask = self._window > 0.5
        n = FFT_SIDE
        ys, xs = np.mgrid[:n, :n]
        self._dx = (xs - n // 2).astype(np.float32)
        self._dy = (ys - n // 2).astype(np.float32)
        self._radius = np.hypot(self._dx, self._dy)

    def reset(self):
        self._history.clear()
        self._last_output_at = -math.inf
        self._last_interval = None
        self._last_input_at = -math.inf

    def _spectrum(self, frame):
        side = 2 * HALF + 1
        if (isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[0] == side
                and frame.shape[1] == side and frame.shape[2] == 3 and frame.dtype == np.uint8):
            bgr = frame
        else:
            roi = crop_minimap(frame, HALF)
            if roi is None:
                return None
            bgr = roi.image
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # 带通：去掉亮度/光照的低频，保留地形纹理
        gray = cv2.GaussianBlur(gray, (0, 0), 0.8) - cv2.GaussianBlur(gray, (0, 0), 6.0)
        gray = gray[:FFT_SIDE, :FFT_SIDE]
        # 软抑制高亮白字与高饱和 UI 图标（奇波标/任务标/传送点），避免在频谱里产生伪峰
        eff_window = self._window
        if bgr.ndim == 3 and bgr.shape[2] >= 3:
            sub_bgr = bgr[:FFT_SIDE, :FFT_SIDE, :3]
            hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
            bright = cv2.inRange(sub_bgr, (215, 215, 215), (255, 255, 255))
            vivid = cv2.inRange(hsv, (0, 170, 150), (180, 255, 255))
            ui = cv2.bitwise_or(bright, vivid)
            if int(np.count_nonzero(ui)) > 0:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                ui = cv2.dilate(ui, kernel)
                keep_ratio = 1.0 - float(np.count_nonzero(ui & (self._texture_mask.astype(np.uint8) * 255))) / max(1, int(np.count_nonzero(self._texture_mask)))
                if keep_ratio >= 0.45:
                    soft = 1.0 - cv2.GaussianBlur((ui > 0).astype(np.float32), (5, 5), 1.0)
                    eff_window = self._window * soft
        terrain = gray[self._texture_mask]
        # 有效环带通能量与覆盖率；不能由相关峰高反推水域/真实纹理质量。
        rms = float(np.sqrt(np.mean(terrain ** 2)))
        fraction = float(np.mean(np.abs(terrain) >= 2.0))
        return np.fft.rfft2(gray * eff_window), rms, fraction

    def _adaptive_target_age(self, predicted_velocity) -> float:
        """按当前速度自适应选择关键帧间隔：慢速徒步拉长提信噪比，高速飞行缩短保重叠率。"""
        if predicted_velocity is None:
            return self.target_age
        speed_px = math.hypot(*predicted_velocity) * self.px_per_unit
        if not math.isfinite(speed_px) or speed_px <= 1e-3:
            return min(self.key_age[1], max(self.target_age, 0.85))
        # 目标帧间位移 ~14px：地面慢走(4px/s)->~0.95s，骑坐骑(15px/s)->~0.75s，高速飞行(45px/s)->~0.31s
        ideal = 14.0 / speed_px
        return float(max(self.key_age[0], min(self.key_age[1], ideal)))

    def update(self, frame, captured_at: float, *, predicted_velocity=None,
               moving_expected: bool = False, predicted_sigma: float | None = None) -> OdometryReading | None:
        """喂入一帧；到达输出间隔且有合适关键帧时返回读数（可能 ``accepted=False``）。

        ``predicted_velocity``：估计器给出的世界速度（单位/秒），用于约束搜索区域。
        """
        if (isinstance(captured_at, bool) or not isinstance(captured_at, (int, float))
                or not math.isfinite(captured_at) or captured_at <= self._last_input_at):
            return None
        sample = self._spectrum(frame)
        if sample is None:
            return None
        spec, rms, fraction = sample
        t = float(captured_at)
        self._last_input_at = t
        self._frame_id += 1
        key = None
        if t - self._last_output_at >= self.min_interval:
            desired_age = self._adaptive_target_age(predicted_velocity)
            best = math.inf
            for previous in self._history:
                age = t - previous['t']
                score = abs(age - desired_age)
                if self.key_age[0] <= age <= self.key_age[1] and score < best:
                    best, key = score, previous
        self._history.append(dict(t=t, spec=spec, rms=rms, fraction=fraction, id=self._frame_id, uses=0))
        if key is None:
            return None
        self._last_output_at = t
        key['uses'] += 1
        overlap = (0.0 if self._last_interval is None else
                   max(0.0, min(t, self._last_interval[1]) - max(key['t'], self._last_interval[0])))
        self._last_interval = (key['t'], t)
        reading = self._correlate(key['t'], key['spec'], t, spec,
                                  predicted_velocity, moving_expected, predicted_sigma)
        residual = None
        if predicted_velocity is not None:
            expected = (-predicted_velocity[0] * self.px_per_unit * reading.dt,
                        predicted_velocity[1] * self.px_per_unit * reading.dt)
            residual = math.dist(reading.shift_px, expected)
        return replace(reading, source_start=key['t'], source_end=t, key_id=key['id'],
                       frame_id=self._frame_id, key_uses=key['uses'], overlap_seconds=overlap,
                       texture_rms=(key['rms'], rms), texture_fraction=(key['fraction'], fraction),
                       prediction_residual_px=residual, search_limited=predicted_velocity is not None)

    def _correlate(self, t0, s0, t1, s1, predicted_velocity, moving_expected, predicted_sigma):
        dt = t1 - t0
        cross = np.conj(s0) * s1
        cross /= np.abs(cross) + 1e-6
        surface = np.fft.irfft2(cross, s=(FFT_SIDE, FFT_SIDE))
        surface = np.fft.fftshift(surface)   # 零位移在 (n/2, n/2)
        n = FFT_SIDE
        c = n // 2
        dx_grid, dy_grid = self._dx, self._dy
        # 搜索限制：最大合理位移 + 预测附近
        allowed = self._radius <= 0.45 * n
        predicted_shift = None
        if predicted_velocity is not None:
            pvx, pvy = predicted_velocity
            px = -pvx * self.px_per_unit * dt
            py = pvy * self.px_per_unit * dt
            spread = 6.0 + (0.0 if predicted_sigma is None else 2.5 * predicted_sigma * self.px_per_unit * dt)
            spread = max(6.0, min(spread, 40.0))
            allowed &= np.hypot(dx_grid - px, dy_grid - py) <= spread
            predicted_shift = math.hypot(px, py)
        zero_excluded = False
        # 预期在动（持 W 或估计速度足够）时，静态叠加物的零位移峰不参与；
        # 预测位移本身很小时保留零附近，避免把真实的慢速/悬停排除掉。
        if moving_expected and (predicted_shift is None or predicted_shift > 3.0 * ZERO_EXCLUDE_PX):
            allowed &= self._radius > ZERO_EXCLUDE_PX
            zero_excluded = True
        masked = np.where(allowed, surface, -np.inf)
        k = int(np.argmax(masked))
        ky, kx = divmod(k, n)
        peak = float(surface[ky, kx])
        if not math.isfinite(peak):
            return OdometryReading(0.5 * (t0 + t1), dt, (0.0, 0.0), (0.0, 0.0), math.inf, 0.0, 0.0,
                                   zero_excluded, False, "no_peak")
        fx = self._subpixel(surface[ky, kx - 1] if kx > 0 else peak, peak,
                            surface[ky, kx + 1] if kx < n - 1 else peak)
        fy = self._subpixel(surface[ky - 1, kx] if ky > 0 else peak, peak,
                            surface[ky + 1, kx] if ky < n - 1 else peak)
        sx, sy = (kx - c) + fx, (ky - c) + fy
        side = np.ones_like(surface, dtype=bool)
        side[max(0, ky - 5):ky + 6, max(0, kx - 5):kx + 6] = False
        side[c - 2:c + 3, c - 2:c + 3] = False
        lobe = surface[side]
        psr = (peak - float(lobe.mean())) / (float(lobe.std()) + 1e-9)
        vx = -sx / self.px_per_unit / dt
        vy = sy / self.px_per_unit / dt
        sigma_px = 0.25 + 3.0 / max(psr, 1.0)
        sigma = sigma_px / self.px_per_unit / dt
        reason = ""
        if psr < self.psr_min:
            reason = "psr"
        elif peak < self.peak_min:
            reason = "peak"
        return OdometryReading(0.5 * (t0 + t1), dt, (float(sx), float(sy)), (float(vx), float(vy)),
                               float(sigma), peak, float(psr), zero_excluded, not reason, reason)

    @staticmethod
    def _subpixel(a, b, c):
        den = a - 2.0 * b + c
        if not math.isfinite(den) or abs(den) < 1e-12:
            return 0.0
        return float(max(-0.5, min(0.5, 0.5 * (a - c) / den)))


__all__ = ["MinimapOdometry", "OdometryReading"]
