"""小地图角色箭头朝向：金色软掩膜 + 极坐标模板圆周相关（方案 B 感知层）。

做法（与现行轮廓/剪影模板库完全不同）：
1. HSV 软隶属度提取金色填充（连续权重，不做硬阈值二值化）。
2. 4× 上采样后，在圆心窗口内找"中心金色质量最大"的连通域；若与金色地形粘连，
   逐级腐蚀切断细桥再按原掩膜重建，直到面积回到合理范围。
3. 以连通域的软质心为极点做极坐标展开（行 = 角度，列 = 半径），与高分辨率
   精灵（``assets/map/arrow_sprite_*.png``，朝北）渲染出的参考做沿角度轴的
   FFT 圆周互相关，抛物线插值到亚度级。
4. 门控：归一化相关峰 ``score``、与 ±30° 外次峰的差 ``margin``、面积比。

质心随形状一起旋转，所以无需知道游戏里箭头的真实旋转中心。实测见
``docs/AUTOPILOT_SCHEME_B.md``：合成旋转 600 帧通过门控 485 帧，p50≈1.0°、p99≈4.2°
（偶发的大角度错读留给估计器门控）；2026-11-05 实机两条航线共 3174 帧，通过率随地形
在 47%～82% 之间，直飞稳态下与 SIFT 航迹角差 p50≈2°、p90≈6～7°（含参照自身噪声）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from .geometry import crop_minimap

_ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "map"
SPRITE_BGR = "arrow_sprite_bgr.png"
SPRITE_ALPHA = "arrow_sprite_alpha.png"

ROI_HALF = 16           # 1080p 下 33×33 ROI
UPSAMPLE = 4
N_ANGLE = 360
N_RADIUS = 56
R_MAX = 14.0            # 极坐标最大半径（1080p 像素）
WINDOW_R = 13.0         # 只看圆心附近，屏蔽远处金色地物
INNER_R = 5.0           # 连通域选择：在此半径内的金色质量
REFERENCE_SCALES = (0.46,)  # 精灵 → 1080p 小地图箭头的缩放（实测 0.46）
# 不用多尺度参考：实机帧上换参考尺度会带来 ~4° 的系统偏差（箭头白边/阴影与精灵不完全一致），
# 非 1080p 帧已先重采样到 1080p 尺度，单一尺度足够。
CENTER_TOLERANCE = 4.0  # 软质心离 ROI 圆心的最大距离（1080p 像素）
SCORE_MIN = 0.80
MARGIN_MIN = 0.05
AREA_RATIO = (0.55, 1.6)
RIVAL_EXCLUSION_DEG = 30


def _read_image(path: Path, flags) -> np.ndarray | None:
    """中文路径安全读取。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def gold_membership(bgr: np.ndarray) -> np.ndarray:
    """金色软隶属度 [0,1]：色相 ~[13,41]、饱和度 >~75、亮度 >~145 时接近 1。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue = np.clip(np.minimum(h - 9.0, 45.0 - h) / 4.0, 0.0, 1.0)
    return hue * np.clip((s - 55.0) / 40.0, 0.0, 1.0) * np.clip((v - 125.0) / 40.0, 0.0, 1.0)


@dataclass(frozen=True)
class ArrowReading:
    """一次读数。被拒时 ``heading`` 为 None，但诊断字段照常填写。"""

    heading: float | None
    score: float = 0.0
    margin: float = 0.0
    area: float = 0.0
    area_ratio: float = 0.0
    centroid: tuple[float, float] | None = None  # ROI 1080p 像素
    rival_heading: float | None = None
    raw_heading: float | None = None             # 未经门控的最佳角度
    scale: float | None = None
    sigma_deg: float = 180.0
    reason: str = ""
    source: str = ""  # 旧读数的序列化合同不变；只有备用测量带来源标记。

    @property
    def accepted(self) -> bool:
        return self.heading is not None and math.isfinite(self.heading)

    def to_dict(self) -> dict:
        # 固定字段投影，不展开图像或内部参考；无效数值只能以 null 留作诊断。
        def number(value, digits=None):
            if value is None:
                return None
            value = float(value)
            if not math.isfinite(value):
                return None
            return value if digits is None else round(value, digits)

        return dict(heading=number(self.heading), score=number(self.score, 4),
                    margin=number(self.margin, 4), area=number(self.area, 1),
                    area_ratio=number(self.area_ratio, 3), raw_heading=number(self.raw_heading, 2),
                    rival_heading=number(self.rival_heading, 1), scale=number(self.scale),
                    sigma_deg=number(self.sigma_deg, 2), reason=self.reason,
                    **({"source": self.source} if self.source else {}))


@dataclass
class _Reference:
    scale: float
    polar: np.ndarray       # 已去均值
    spectrum: np.ndarray    # rfft(axis=0)
    norm: float
    area: float


@dataclass
class ArrowReader:
    """线程不安全（复用缓冲区）；每个线程各建一个实例。"""

    asset_dir: Path = _ASSET_DIR
    scales: tuple[float, ...] = REFERENCE_SCALES
    score_min: float = SCORE_MIN
    margin_min: float = MARGIN_MIN
    area_ratio: tuple[float, float] = AREA_RATIO
    cnn_enabled: bool = True
    _refs: list = field(default_factory=list, init=False, repr=False)
    _grid: tuple = field(default=None, init=False, repr=False)
    _cnn_reader: object = field(default=None, init=False, repr=False)

    def __post_init__(self):
        bgr = _read_image(Path(self.asset_dir) / SPRITE_BGR, cv2.IMREAD_COLOR)
        alpha = _read_image(Path(self.asset_dir) / SPRITE_ALPHA, cv2.IMREAD_GRAYSCALE)
        if bgr is None or alpha is None or bgr.shape[:2] != alpha.shape:
            raise FileNotFoundError("箭头精灵素材缺失：assets/map/arrow_sprite_bgr.png / _alpha.png")
        self._sprite = bgr.astype(np.float32)
        self._alpha = alpha.astype(np.float32) / 255.0
        side = 2 * ROI_HALF + 1
        n = side * UPSAMPLE
        ys, xs = np.mgrid[:n, :n].astype(np.float32)
        c = n / 2.0
        dist = np.hypot(xs - c, ys - c)
        r = (np.arange(N_RADIUS, dtype=np.float32) + 0.5) / N_RADIUS * R_MAX
        self._grid = (xs, ys, (dist <= WINDOW_R * UPSAMPLE), (dist <= INNER_R * UPSAMPLE),
                      np.sqrt(r)[None, :])
        for s in self.scales:
            self._refs.append(self._reference(s))
        self._altitude_matcher = None
        self._altitude_unavailable = False
        self._follow_outline = None

    def _reference(self, scale, *, bright_core=False):
        iso = self._isolate(self.render(90.0, scale), area_max=float("inf"), bright_core=bright_core)
        if iso is None:
            raise RuntimeError(f"箭头参考渲染失败（scale={scale}）")
        weight, centroid, area = iso
        p = self._polar(weight, centroid)
        p = p - p.mean()
        return _Reference(scale, p, np.fft.rfft(p, axis=0), float(np.linalg.norm(p)), area)

    # ── 渲染（也供测试/仿真使用）──

    def render(self, world_deg: float, scale: float, *, dx: float = 0.0, dy: float = 0.0,
               background=(90, 150, 110), side: int = 2 * ROI_HALF + 1, return_alpha: bool = False):
        """把朝北精灵旋转到 ``world_deg`` 并按面积缩小，贴到纯色背景（或返回预乘色+alpha）。"""
        h, w = self._alpha.shape
        k = 8
        m = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), world_deg - 90.0, scale * k)
        big = side * k
        m[0, 2] += big / 2.0 - (w - 1) / 2.0 + dx * k
        m[1, 2] += big / 2.0 - (h - 1) / 2.0 + dy * k
        col = cv2.warpAffine(self._sprite * self._alpha[..., None], m, (big, big), flags=cv2.INTER_LINEAR)
        al = cv2.warpAffine(self._alpha, m, (big, big), flags=cv2.INTER_LINEAR)
        col = cv2.resize(col, (side, side), interpolation=cv2.INTER_AREA)
        al = cv2.resize(al, (side, side), interpolation=cv2.INTER_AREA)
        if return_alpha:
            return col, al
        bg = np.empty((side, side, 3), np.float32)
        bg[:] = background
        return np.clip(col + bg * (1.0 - al[..., None]), 0, 255).astype(np.uint8)

    # ── 主入口 ──

    def read_frame(self, frame: np.ndarray) -> ArrowReading:
        roi = crop_minimap(frame, ROI_HALF)
        if roi is None:
            return ArrowReading(None, reason="frame_invalid")
        return self.read_roi(roi.image)

    def read_robust_frame(self, frame: np.ndarray) -> ArrowReading:
        """常规读数被黄色路面或黄图标干扰时，回退到亮金核心 + 固定圆心三色精灵（白边+金芯+尾纹）匹配。"""
        roi = crop_minimap(frame, ROI_HALF)
        if roi is None:
            return ArrowReading(None, reason="frame_invalid")
        base = self.read_roi(roi.image)
        if base.accepted or base.reason not in ("score", "margin", "area", "off_center", "no_gold_component"):
            return base
        if REFERENCE_SCALES[0] not in self.scales or self._altitude_unavailable:
            return base
        if self._altitude_matcher is None:
            try:
                self._altitude_matcher = _CoreSprite(self)
            except RuntimeError:
                self._altitude_unavailable = True
                return base
        core = self._altitude_matcher.read(self, roi.image, min_score=0.88)
        if core is not None and core.accepted:
            return replace(core, source="robust_core_sprite", sigma_deg=max(4.5, core.sigma_deg))
        direct = self._altitude_matcher.match_direct(roi.image)
        if direct is not None and direct.accepted:
            return direct
        if self._follow_outline is None:
            try:
                self._follow_outline = _FollowOutline(self, self._altitude_matcher)
            except RuntimeError:
                self._follow_outline = None
        if self._follow_outline is not None:
            outline = self._follow_outline.read(roi.image)
            if outline.accepted:
                return replace(outline, source="robust_center_outline", sigma_deg=max(7.0, outline.sigma_deg))
        import os
        if self.cnn_enabled and os.environ.get("SKIBO_HEADING_CNN", "1") != "0":
            # 优先使用 v76 纯 NumPy 箭头朝向回归 CNN（零 OpenVINO/ONNX 依赖，全地形+真机联合训练）
            if not hasattr(self, "_tiny_arrow_cnn"):
                self._tiny_arrow_cnn = False
                model_p = Path(__file__).resolve().parents[2] / "models" / "arrow_cnn.npz"
                if model_p.is_file():
                    try:
                        from src.perception.arrow_cnn import TinyArrowRegressor
                        self._tiny_arrow_cnn = TinyArrowRegressor.load(model_p)
                    except Exception:
                        self._tiny_arrow_cnn = False
            if self._tiny_arrow_cnn:
                try:
                    p32 = cv2.resize(roi.image, (32, 32), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(p32, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
                    ang, conf = self._tiny_arrow_cnn.predict_patch(np.transpose(rgb, (2, 0, 1)))
                    if conf >= 0.70 and math.isfinite(ang):
                        return ArrowReading(
                            float(ang), score=float(conf), margin=float(conf),
                            area=0.0, area_ratio=1.0, centroid=(16.5, 16.0),
                            raw_heading=float(ang), scale=REFERENCE_SCALES[0],
                            sigma_deg=max(4.0, (1.0 - float(conf)) * 20.0),
                            source="tiny_arrow_cnn_v76",
                        )
                except Exception:
                    pass
            if self._cnn_reader is None:
                try:
                    from .heading_cnn import HeadingCNNReader
                    self._cnn_reader = HeadingCNNReader()
                except Exception:
                    self._cnn_reader = False
            if self._cnn_reader:
                cnn_res = self._cnn_reader.read_frame(frame)
                if cnn_res is not None and cnn_res.accepted:
                    return cnn_res
        return base

    def read_roi(self, roi: np.ndarray) -> ArrowReading:
        side = 2 * ROI_HALF + 1
        if roi is None or roi.shape[:2] != (side, side):
            return ArrowReading(None, reason="roi_shape")
        return self._read_polar(roi, self._refs)

    def read_altitude_frame(self, frame: np.ndarray, *, captured_at: float, not_before: float) -> ArrowReading:
        """仅显式升降动作窗口调用；调用方核实帧身份、年龄、窗口归属。绝不外推旧朝向。"""
        if not (math.isfinite(captured_at) and math.isfinite(not_before) and captured_at > not_before):
            return ArrowReading(None, reason="stale_frame")
        roi = crop_minimap(frame, ROI_HALF)
        if roi is None:
            return ArrowReading(None, reason="frame_invalid")
        return self._read_bright_core(roi.image, self.read_roi(roi.image))

    def read_follow_core(self, frame: np.ndarray, baseline: ArrowReading, *, allow_isolated=False) -> ArrowReading:
        """跟飞调用方只在已验证的同帧空中位置上复核箭头。"""
        if baseline.reason not in ('off_center', 'score'):
            return baseline
        roi = crop_minimap(frame, ROI_HALF)
        return (self._read_bright_core(roi.image, baseline, follow=True, allow_isolated=allow_isolated)
                if roi is not None else baseline)

    def prepare_follow_outline(self) -> bool:
        if self._follow_outline is not None:
            return True
        if REFERENCE_SCALES[0] not in self.scales or self._altitude_unavailable:
            return False
        try:
            if self._altitude_matcher is None:
                self._altitude_matcher = _CoreSprite(self)
            self._follow_outline = _FollowOutline(self,self._altitude_matcher)
        except RuntimeError:
            return False  # 现有主读数和备用读数继续适用，不为轮廓重新扫描。
        return True

    def read_follow_outline(self, frame: np.ndarray) -> ArrowReading:
        """已预热的固定圆心平面轮廓；与常规和升降箭头入口分开。"""
        roi = crop_minimap(frame, ROI_HALF) if self._follow_outline is not None else None
        return (self._follow_outline.read(roi.image) if roi is not None
                else ArrowReading(None, reason='outline_unavailable'))

    def read_follow_corroborated_outline(self, frame: np.ndarray) -> ArrowReading:
        """同一原帧须通过两个现有读法；运动证据不参与找角度。"""
        if self._follow_outline is None or self._altitude_matcher is None:
            return ArrowReading(None, reason='outline_unavailable')
        roi = crop_minimap(frame,ROI_HALF)
        if roi is None:
            return ArrowReading(None, reason='frame_invalid')
        outline = self._follow_outline.read(roi.image)
        if not outline.accepted:
            return outline
        core = self._altitude_matcher.read(self,roi.image)
        if core is None or abs((outline.heading-core.heading+180.) % 360.-180.) > 6.:
            return replace(outline,heading=None,source='',reason='outline_core_disagreement')
        return replace(outline,source='follow_motion_corroborated_outline')

    def _read_bright_core(self, roi, baseline, *, follow=False, allow_isolated=False):
        score_case = follow and baseline.reason == 'score'
        # 金色边缘会产生竞争峰。主峰差不足时，只让更强的同帧亮芯和配色裁定。
        mild_score = (score_case and 1. <= baseline.area_ratio < 1.25
                      and .70 <= baseline.score < SCORE_MIN and baseline.margin >= .025)
        weak_margin = mild_score and baseline.margin < .08
        if ((baseline.reason != 'off_center' and not score_case)
                or (baseline.area_ratio < 1.25 and not mild_score)
                or REFERENCE_SCALES[0] not in self.scales or self._altitude_unavailable):
            return baseline
        if self._altitude_matcher is None:
            try:
                self._altitude_matcher = _CoreSprite(self)
            except RuntimeError:
                # 自定义参考可能能读普通金色，却没有可用于备用识别的亮金核心。
                self._altitude_unavailable = True
                return baseline
        score_floor = .96 if weak_margin else .93 if mild_score or not score_case else .90
        core = self._altitude_matcher.read(self, roi, min_score=score_floor)
        if core is None:
            return baseline
        if weak_margin and (core.margin < .18 or math.dist(core.centroid, (16.5, 16.)) > 1.2):
            return baseline
        if score_case:
            tolerance = 6 if weak_margin else 8 if mild_score else 12
            if baseline.raw_heading is None or not math.isfinite(baseline.raw_heading):
                return baseline
            source = 'follow_tight_core_sprite' if weak_margin else 'follow_core_sprite'
            if abs((core.heading - baseline.raw_heading + 180) % 360 - 180) > tolerance:
                # 低分、无明确胜峰且明显膨胀的金色团可能主要是地形，不能否决居中的精灵。
                # 此处分支仍要求上面的完整配色复核，并且亮芯自身须有更明显的唯一峰。
                if not (allow_isolated and 1.25 <= baseline.area_ratio <= self.area_ratio[1]
                        and baseline.score < .70 and baseline.margin < MARGIN_MIN
                        and core.score >= .95 and core.margin >= .18
                        and math.dist(core.centroid, (16.5, 16.)) <= 1.2):
                    return baseline
                source = 'follow_isolated_core_sprite'
            return replace(core, source=source, sigma_deg=max(10., core.sigma_deg))
        return core

    def _read_polar(self, roi, refs, *, bright_core=False):
        area_max = self.area_ratio[1] * max(ref.area for ref in refs)
        iso = self._isolate(roi, area_max=area_max, bright_core=bright_core)
        if iso is None:
            return ArrowReading(None, reason="no_gold_component")
        weight, centroid, area = iso
        query = self._polar(weight, centroid)
        query = query - query.mean()
        qnorm = float(np.linalg.norm(query))
        if qnorm <= 1e-9:
            return ArrowReading(None, reason="empty_polar")
        qspec = np.conj(np.fft.rfft(query, axis=0))
        best = None
        for ref in refs:
            cc = np.fft.irfft((qspec * ref.spectrum).sum(axis=1), N_ANGLE) / (qnorm * ref.norm + 1e-9)
            k = int(np.argmax(cc))
            if best is None or cc[k] > best[1][best[0]]:
                best = (k, cc, ref)
        k, cc, ref = best
        a, b, c = cc[(k - 1) % N_ANGLE], cc[k], cc[(k + 1) % N_ANGLE]
        den = a - 2.0 * b + c
        offset = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
        shift = (k + max(-0.5, min(0.5, offset))) * 360.0 / N_ANGLE
        mask = np.ones(N_ANGLE, bool)
        mask[[(k + j) % N_ANGLE for j in range(-RIVAL_EXCLUSION_DEG, RIVAL_EXCLUSION_DEG + 1)]] = False
        k2 = int(np.argmax(np.where(mask, cc, -np.inf)))
        score = float(b)
        margin = float(b - cc[k2])
        # NumPy 2 的 FFT 插值仍为 float32；只在读出边界转型，不改角度运算。
        heading = float((90.0 + shift) % 360.0)
        rival = (90.0 + k2 * 360.0 / N_ANGLE) % 360.0
        ratio = area / ref.area if ref.area > 0 else 0.0
        centroid_px = (centroid[0] / UPSAMPLE, centroid[1] / UPSAMPLE)
        reason = ""
        off_center = math.hypot(centroid_px[0] - (ROI_HALF + 0.5), centroid_px[1] - ROI_HALF)
        if off_center > CENTER_TOLERANCE:
            reason = "off_center"
        elif score < self.score_min:
            reason = "score"
        elif margin < self.margin_min:
            reason = "margin"
        elif not self.area_ratio[0] <= ratio <= self.area_ratio[1]:
            reason = "area"
        sigma = 1.5 + 25.0 * max(0.0, 0.92 - score) + 20.0 * max(0.0, 0.1 - margin)
        if not math.isfinite(heading):
            heading = None
            reason = reason or "nonfinite_heading"
        return ArrowReading(None if reason else heading, score=score, margin=margin, area=area,
                            area_ratio=ratio, centroid=centroid_px, rival_heading=rival,
                            raw_heading=heading, scale=ref.scale, sigma_deg=sigma, reason=reason)

    # ── 内部 ──

    def _isolate(self, roi, *, area_max, bright_core=False):
        xs, ys, window, inner, _ = self._grid
        soft = gold_membership(roi)
        if bright_core:
            # 只保留精灵近高光的金色；对查询和参考使用同一隶属度，不拿小核心比整箭面积。
            soft *= np.clip((roi[..., 2].astype(np.float32) - 195.) / 40., 0., 1.)
        soft = cv2.resize(soft, None, fx=UPSAMPLE, fy=UPSAMPLE,
                          interpolation=cv2.INTER_LINEAR)
        if soft.shape != window.shape:
            return None
        soft = soft * window
        base = (soft >= 0.45).astype(np.uint8)
        base = cv2.morphologyEx(base, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        limit = area_max * UPSAMPLE * UPSAMPLE
        comp = None
        for erode in range(0, 5):
            kernel = np.ones((2 * erode + 1, 2 * erode + 1), np.uint8)
            mask = base if erode == 0 else cv2.erode(base, kernel)
            n, labels = cv2.connectedComponents(mask)
            if n < 2:
                break
            mass = np.bincount(labels[inner].ravel(), weights=soft[inner].ravel(), minlength=n)
            mass[0] = 0.0
            pick = int(np.argmax(mass))
            if mass[pick] <= 0:
                break
            cand = (labels == pick).astype(np.uint8)
            if erode:
                cand = cv2.dilate(cand, kernel) & base
            comp = cand
            if cand.sum() <= limit:
                break
        if comp is None:
            return None
        area = float(comp.sum()) / (UPSAMPLE * UPSAMPLE)
        weight = soft * cv2.dilate(comp, np.ones((3, 3), np.uint8))
        total = float(weight.sum())
        if total <= 0:
            return None
        centroid = (float((xs * weight).sum() / total), float((ys * weight).sum() / total))
        return weight, centroid, area

    def _polar(self, weight, centroid):
        sqrt_r = self._grid[4]
        p = cv2.warpPolar(weight.astype(np.float32), (N_RADIUS, N_ANGLE), centroid, R_MAX * UPSAMPLE,
                          cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR + cv2.WARP_FILL_OUTLIERS)
        return p * sqrt_r


class _CoreSprite:
    """亮金核心的极坐标轮廓须与固定圆心的整幅精灵配色独立吻合；不平移寻找地物。"""

    def __init__(self, reader):
        scale = REFERENCE_SCALES[0]
        self.refs = (reader._reference(scale, bright_core=True),)
        # render 的 8× 栅格对齐到 (16,16) 后，围绕真实圆心 (16.5,16) 反向采样。
        fg, alpha = reader.render(90., scale, dx=-1/16, dy=-1/16, return_alpha=True)
        y, x = np.nonzero(alpha > .85)
        self.color = fg[y, x] / alpha[y, x, None]
        b, g, r = self.color.T
        gold = (r > 245) & (g > 185) & (b < 170)
        rim = (b > 175) & (r > 210) & (g > 195)
        glyph = (r < 205) & (g < 155) & (b < 115) & (abs(x-16) <= 2) & (y > 16) & (y < 23)
        self.groups = (gold, rim, glyph, ~(gold | rim | glyph))
        self.angles = np.arange(0, 360, 5)
        theta = np.deg2rad(self.angles[:, None] - 90)
        mx = 16.5 + np.cos(theta)*(x-16) + np.sin(theta)*(y-16)
        my = 16.0 - np.sin(theta)*(x-16) + np.cos(theta)*(y-16)
        self.maps = cv2.convertMaps(mx.astype(np.float32), my.astype(np.float32), cv2.CV_16SC2)

    def _matches_pigment(self, roi, heading, *, outline=False):
        if any(not np.any(group) for group in self.groups):
            return False
        if outline:
            # 轮廓已在完整角域排过竞争峰；这里只在其角度附近确认白边与尾纹，不再找新朝向。
            distance = np.abs((self.angles-heading+180) % 360-180)
            candidates = np.flatnonzero(distance <= 8.)
            mx, my = (part[candidates] for part in self.maps)
            samples = cv2.remap(roi,mx,my,cv2.INTER_LINEAR).astype(np.float32)
        else:
            samples = cv2.remap(roi, *self.maps, cv2.INTER_LINEAR).astype(np.float32)
        error = np.sqrt(np.mean(np.square(samples - self.color), axis=2))
        parts = np.stack([error[:, group].mean(axis=1) for group in self.groups], axis=1)
        if outline:
            # 底图最容易污染的是边缘混色区；只复核不易被替代的填充、白边和暗纹。
            for row in np.flatnonzero(np.all(parts[:,:3] <= (18,38,42),axis=1)):
                fill, rim, glyph = [np.median(samples[row,g],axis=0) for g in self.groups[:3]]
                if rim[0]-fill[0] >= 48 and rim[1]-glyph[1] >= 42:
                    return True
            return False
        cost = parts @ np.array([.35, .20, .25, .20], np.float32)
        k = int(np.argmin(cost))
        rival = np.abs((self.angles - self.angles[k] + 180) % 360 - 180) >= 30
        if (abs((self.angles[k] - heading + 180) % 360 - 180) > 8
                or cost[k] > 27 or cost[rival].min() - cost[k] < 12
                or np.any(parts[k] > (18, 38, 42, 40))):
            return False
        # 白边不能只是黄色填充；尾部的棕色暗纹必须与白边确有对比。
        fill, rim, glyph = [np.median(samples[k, g], axis=0) for g in self.groups[:3]]
        return bool(rim[0]-fill[0] >= 48 and rim[1]-glyph[1] >= 42)

    def read(self, reader, roi, *, min_score=.93):
        core = reader._read_polar(roi, self.refs, bright_core=True)
        if (not core.accepted or core.score < min_score or core.margin < .12
                or not .80 <= core.area_ratio <= 1.20 or math.dist(core.centroid, (16.5, 16)) > 2
                or not self._matches_pigment(roi, core.heading)):
            return None
        # 极坐标分数不是置信概率；不给一次备用识别主读数的亚度精度。
        return replace(core, source="altitude_core_sprite", sigma_deg=max(8., core.sigma_deg))

    def match_direct(self, roi):
        """不依赖黄色分割：直接用顶层三色精灵（亮金芯 + 纯白外框 + 棕色尾纹）在固定圆心全角域匹配。"""
        if any(not np.any(group) for group in self.groups[:3]):
            return None
        samples = cv2.remap(roi, *self.maps, cv2.INTER_LINEAR).astype(np.float32)
        error = np.sqrt(np.mean(np.square(samples - self.color), axis=2))
        parts = np.stack([error[:, group].mean(axis=1) for group in self.groups[:3]], axis=1)
        cost = parts @ np.array([0.40, 0.35, 0.25], np.float32)
        k = int(np.argmin(cost))
        rival = np.abs((self.angles - self.angles[k] + 180) % 360 - 180) >= 30
        best_cost = float(cost[k])
        rival_cost = float(cost[rival].min())
        if (best_cost > 26.0 or rival_cost - best_cost < 12.0
                or np.any(parts[k] > (20.0, 38.0, 42.0))):
            return None
        fill, rim, glyph = [np.median(samples[k, g], axis=0) for g in self.groups[:3]]
        if not (rim[0] - fill[0] >= 48.0 and rim[1] - glyph[1] >= 42.0):
            return None
        n = len(self.angles)
        a, b, c = float(cost[(k - 1) % n]), best_cost, float(cost[(k + 1) % n])
        den = a - 2.0 * b + c
        offset = 0.5 * (a - c) / den if abs(den) > 1e-9 and den > 0.0 else 0.0
        heading = float((self.angles[k] + max(-0.5, min(0.5, offset)) * 5.0) % 360.0)
        score = max(0.0, min(1.0, 1.0 - best_cost / 100.0))
        margin = max(0.0, min(1.0, (rival_cost - best_cost) / 100.0))
        return ArrowReading(heading, score=score, margin=margin, area=0.0, area_ratio=1.0,
                            centroid=(16.5, 16.0), raw_heading=heading,
                            scale=REFERENCE_SCALES[0], sigma_deg=6.0, source="direct_rgb_sprite")


class _FollowOutline:
    """平面上旋转自有亮金轮廓；始终围绕真圆心，不平移追逐同色地形。"""

    def __init__(self, reader, pigment):
        self.pigment = pigment
        self.angles = np.arange(0,360,3)
        self.center = (ROI_HALF+.5,float(ROI_HALF))
        side = 2*ROI_HALF+1
        y,x = np.mgrid[:side,:side].astype(np.float32)
        self.mask = (x-self.center[0])**2+(y-self.center[1])**2 <= 10.**2
        dx,dy = x[self.mask]-self.center[0],y[self.mask]-self.center[1]
        a = np.deg2rad(self.angles[:,None]-90.)
        c,s = np.cos(a),np.sin(a)
        fg,_ = reader.render(90.,REFERENCE_SCALES[0],dx=-1/16,dy=-1/16,return_alpha=True)
        ref = self._gold(np.clip(fg,0.,255.).astype(np.uint8))
        self.templates = cv2.remap(ref,(ROI_HALF+c*dx-s*dy).astype(np.float32),
                                   (ROI_HALF+s*dx+c*dy).astype(np.float32),cv2.INTER_LINEAR)
        self.mass = self.templates.sum(axis=1)
        if self.mass.min() < 8.:
            raise RuntimeError('参考精灵亮金轮廓不足')

    @staticmethod
    def _gold(roi):
        return gold_membership(roi)*np.clip((roi[...,2].astype(np.float32)-195.)/40.,0.,1.)

    def read(self, roi):
        query = self._gold(roi)[self.mask]
        mass = float(query.sum())
        # 平面掩膜交叠分：同一轮比较主峰与远角竞争峰，分值不是角度误差。
        scores = 2.*np.minimum(self.templates,query).sum(axis=1)/(self.mass+mass)
        best = int(np.argmax(scores))
        angle, score = float(self.angles[best]),float(scores[best])
        rival = np.abs((self.angles-angle+180) % 360-180) > 30.
        margin = score-float(scores[rival].max())
        ratio = mass/float(self.mass[best])
        if not (.82 <= ratio <= 1.18 and score >= .78 and margin >= .08):
            return ArrowReading(None, score=score, margin=margin, area_ratio=ratio,
                                raw_heading=angle, reason='outline_shape')
        if not self.pigment._matches_pigment(roi,angle,outline=True):
            return ArrowReading(None, score=score, margin=margin, area_ratio=ratio,
                                raw_heading=angle, reason='outline_pigment')
        return ArrowReading(angle, score=score, margin=margin, area_ratio=ratio, raw_heading=angle,
                            scale=REFERENCE_SCALES[0], sigma_deg=10., source='follow_center_outline')


__all__ = ["ArrowReader", "ArrowReading", "gold_membership", "REFERENCE_SCALES", "ROI_HALF"]
