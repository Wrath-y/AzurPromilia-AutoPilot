"""航线走廊局部小地图定位:只在当前航线附近的一小块底图里找玩家(粗定位)。

动机:2048px 整图模板匹配搜索空间大、易在相似地形上误匹配。飞行巡逻时玩家
必然贴近当前航线,因此只从底图裁出**走廊 bbox(航点包围盒 + margin)**,
用 ``INTER_CUBIC`` 放大到小地图尺度并缓存,把带环形掩膜的小地图裁图与之
匹配。搜索空间缩小约一个数量级,整图级别的误匹配(白云、大片平坦沙地)
随之消失。

掩膜设计(1080p 基准,几何常量与 :mod:`src.image.minimap_locator` 保持一致,
因该模块 import 了 ``ok`` 框架,本模块刻意只依赖 numpy + cv2,故镜像常量):

* 排除中心 ~30px 圆盘 —— 玩家箭头/骑乘模型遮挡地形;
* 排除外圈 8px 半透明过渡环(有效半径 84.8px,再内缩 2px 防抗锯齿);
* 保留的环形区域参与匹配。

两阶段匹配(OpenCV 的 ``matchTemplate`` 掩膜只支持 ``TM_SQDIFF`` 与
``TM_CCORR_NORMED``,不支持带 mask 的 ``TM_CCOEFF_NORMED``):

1. 带环形掩膜的 ``TM_CCORR_NORMED`` 粗匹配,限走廊裁图,取 top-K 峰(非极大抑制);
2. 每个峰手工计算**掩膜零均值归一化相关**(TM_CCOEFF_NORMED 的掩膜等价,带
   方差归一化)。

**实测定量结论(2026-10,felis.png + 28 张真实飞行帧)**:小地图渲染相对底图
是重度风格化/加亮的(ring 亮度 +40~50,细节被抹平),导致真位置与地形相似
的假位置的归一化相关**全部挤在 0.97~0.995**,分差只有 0.0005~0.007 ——
单靠分数无法区分真假位置(这是渲染差异造成的饱和,不是实现 bug)。
因此第 2 步之后有第 3 步:**航线先决** —— 分数落在最佳分 ``route_prior_window``
(默认 0.05)内的候选,按「到航线折线的世界距离」取最近者。玩家飞行时真实
位置就贴着当前航段(距折线 ~0-25u),而残留假峰散在走廊其它处(实测距折线
~70u+),该先决用**已知的航点几何**(不引入新信息)解决分数饱和下的平票。
``route_prior_window=0`` 可关闭先决,退化为纯最高分。

**2026-10 定案(28 真实帧分层验证)**:0.975 以上误差中位数 ~3 米(0 错);
0.96~0.975 大多不准(中位 43~108m);0.96 以下不可预测(同分数曾差 2 米与 194 米)。
动态遮挡掩膜(金蛋/龙圈/水晶 HSV 分割)在这批弱纹理帧上是**净伤害**——挖掉
遮挡像素同时削弱了本就稀疏的地形信号,假峰分数反而升高 —— 默认关闭,仅作
实验开关保留。可靠性主要靠分数分层(任务层低分连击→开大地图/停机),
连续性门控(prior_world)只对"可信分数假峰"有增量价值(实测高频假峰都在
可信线之下)。

阈值默认 0.35(用户批准的低阈值):小地图半透明渲染 + 图标遮挡下,分数只作
「有没有基本对上」的粗门槛,**本模块定位精度是走廊级粗定位**(真实帧验证
误差中位数 ~几十米,见 tests/test_minimap_local.py 的实测表),不能当精确
位置源用。

**图标干扰调研(2026-10,对标其它锄大地项目)**:

* GenshinImpact_AutoTrack / Yas 系:小地图匹配只用**中心环形 ROI**(既避
  中心玩家箭头又避外圈罗盘/指北刻度,与本模块掩膜一致);任务/传送等 UI
  图标相对小地图是**固定极角**(贴边),按极角扇区直接掩掉。对"内容叠加
  图标"(地图上任意位置的采集物图标)不特殊处理,靠运动模型拒绝跳变。
* 鸣潮 kongying-tavern 地图追踪:底图特征匹配 + **历史一致性门控**(新位置
  与速度模型偏差过大直接丢弃,保住上一帧),与本模块连续性门控同思路。
* 通用解法总结 = 环形 ROI(已有)+ 固定极角图标掩膜(BGI 图标不贴边,不
  适用)+ **UI 图标色彩分割掩膜**(本模块 ``occlusion_mask``:奇波蛋
  金圈/蓝 boss 圈与蓝水晶/红 boss 圈 HSV 三区间,G55 加白色图标(低饱和高亮)
  + 9px 膨胀;弱纹理帧净伤害故默认关,采矿场/白色图标密集区按航线开启实测;
  掩膜后无解时调用方会用无掩膜同帧重试)。

识别失败兜底次序(用户语义,2026-10 定稿):**识别失败 ≠ 卡住** —— 低分
期间位置估计由盲推照常推进,只有位置真停滞(卡住判定只看位移)才触发
脱困/重锚/传送恢复链;连续低分达上限(默认 30 次 ≈ 10.5s)才升级开大
地图锚定,绝不因识别失败直接重飞/停机。

坐标约定:世界坐标 = bwiki 地图单位(东 = +x、北 = +y),底图中心为原点;
``px/unit = 底图宽 / world_size``(felis.png 2048px 对应 8192 单位 → 0.25)。
小地图北向固定、不旋转(见 minimap_locator.py),无需旋转搜索。

尺度换算:小地图显示 ``radius_m``(felis.json: 60m)半径,
``minimap_px_per_unit = MINIMAP_RADIUS_PX / (radius_m * units_per_meter)``;
``units_per_meter`` 是运行时配置值(默认 3.27),由调用方传入。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

# ── 1080p 基准小地图几何(镜像 src/image/minimap_locator.py 的实测常量) ──

#: 小地图雷达圆心(比例坐标)
MINIMAP_CENTER_RATIO = (144.5 / 1920.0, 123.0 / 1080.0)

#: 小地图雷达半径(像素,1080p 基准;含外圈)
MINIMAP_RADIUS_PX = 92.8

#: 半透明过渡环宽度(像素,1080p 基准)——不显示地图内容,匹配时扣除
MINIMAP_EDGE_FADE_PX = 8.0

#: 中心玩家箭头/骑乘模型遮挡半径(1080p px)——匹配掩膜排除
MINIMAP_CENTER_EXCLUDE_PX = 30.0

#: 有效半径再内缩量(px,1080p 基准),防抗锯齿过渡像素混入
MINIMAP_MASK_RIM_PX = 2.0

#: 默认匹配阈值(掩膜归一化相关,用户批准的低阈值;只作粗门槛)
DEFAULT_THRESHOLD = 0.35

#: 小地图显示半径(米,felis.json minimap.radius_m)
DEFAULT_RADIUS_M = 60.0

#: 默认 米↔单位 换算(运行时配置值,按调用方传入为准)
DEFAULT_UNITS_PER_METER = 3.27

#: 默认走廊外扩(地图单位):略大于小地图直径(~392 单位),玩家偏离航线
#: 一整个小地图视野仍能命中
DEFAULT_MARGIN_UNITS = 400.0

#: 底图覆盖的世界尺寸(单位,felis.json world_size)
DEFAULT_BASE_WORLD_SIZE = 8192.0

#: 粗匹配后复分的候选峰数量
DEFAULT_MAX_PEAKS = 24

#: 航线先决窗口:分数 ≥ 最佳分 - window 的候选按距航线距离平票(0 = 关闭)
DEFAULT_ROUTE_PRIOR_WINDOW = 0.05

#: 白色图标（白色奇波、帐篷/旋转木马等低饱和高亮 UI 图标）的 HSV 上下限。
#: G55：202 停机帧小地图上白色图标密集，无掩膜最高分 0.15（拒绝）；把白色像素一并
#: 挖除后真峰 0.335、次峰 0.10，落点距 4s 前大地图实测 2.8m。69 张起飞帧（大地图
#: 实测真值）同阈值回归：有先验时 1 帧变好、0 帧变差。
WHITE_ICON_MAX_SATURATION = 50
WHITE_ICON_MIN_VALUE = 205

_METHOD_PRIOR = "corridor_route_prior"
_METHOD_PLAIN = "corridor_masked_ncc"


def _masked_ncc(patch: np.ndarray, template: np.ndarray, mask: np.ndarray) -> float:
    """掩膜零均值归一化相关(TM_CCOEFF_NORMED 的掩膜等价,手算)。

    只统计 ``mask`` (>0) 覆盖的像素;分母退化或结果非有限时返回 NaN。
    """
    m = mask.astype(np.float64)
    n = float(m.sum())
    if n < 16.0:
        return float("nan")
    p = patch.astype(np.float64)
    t = template.astype(np.float64)
    p0 = (p - (p * m).sum() / n) * m
    t0 = (t - (t * m).sum() / n) * m
    denom = math.sqrt(float((p0 * p0).sum()) * float((t0 * t0).sum()))
    if not math.isfinite(denom) or denom < 1e-9:
        return float("nan")
    score = float((p0 * t0).sum()) / denom
    return score if math.isfinite(score) else float("nan")


def grad_domain(gray):
    """Sobel 幅度图：匹配在结构(边缘)而非亮度上做,消除渲染提亮导致的分数饱和。"""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def minimap_motion_sample(frame):
    """Terrain-only evidence for stuck checks; textureless/occluded frames are unknown."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    scale = frame.shape[0] / 1080.0
    cx = round(MINIMAP_CENTER_RATIO[0] * frame.shape[1])
    cy = round(MINIMAP_CENTER_RATIO[1] * frame.shape[0])
    radius = round(MINIMAP_RADIUS_PX * scale)
    roi = frame[cy-radius:cy+radius, cx-radius:cx+radius]
    if roi.shape[:2] != (2*radius, 2*radius):
        return None
    yy, xx = np.ogrid[-radius:radius, -radius:radius]
    annulus = ((xx*xx + yy*yy >= (34*scale)**2)
               & (xx*xx + yy*yy <= (78*scale)**2))
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    icons = (((h >= 15) & (h <= 35) & (s >= 150) & (v >= 200))
             | ((h >= 88) & (h <= 135) & (s >= 120) & (v >= 120))
             | (((h <= 10) | (h >= 170)) & (s >= 140) & (v >= 150))
             | ((s < 50) & (v > 225)))
    icons = cv2.dilate(icons.astype(np.uint8), np.ones((7, 7), np.uint8)) != 0
    valid = annulus & ~icons
    if np.count_nonzero(valid) < .5 * np.count_nonzero(annulus):
        return None
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    if float(gray[valid].std()) < 5.0 or float(grad_domain(gray)[valid].mean()) < 3.0:
        return None
    return gray.copy(), valid


def minimap_terrain_unchanged(before, after):
    """Only positive visual stability is evidence; unknown is not stationary."""
    if before is None or after is None or before[0].shape != after[0].shape:
        return None
    valid = before[1] & after[1]
    if np.count_nonzero(valid) < .5 * max(np.count_nonzero(before[1]),
                                         np.count_nonzero(after[1])):
        return None
    diff = np.abs(before[0].astype(np.float32) - after[0].astype(np.float32))[valid]
    return bool(np.percentile(diff, 90) <= 3.0 and np.mean(diff > 6.0) <= .03)


def _top_peaks(
    score_map: np.ndarray, count: int, suppression_px: int
) -> list[tuple[int, int, float]]:
    """取响应图 top-K 局部极大(简单非极大抑制),按分数降序。"""
    work = np.nan_to_num(score_map, nan=-1.0, posinf=-1.0, neginf=-1.0)
    peaks: list[tuple[int, int, float]] = []
    for _ in range(count):
        _, max_val, _, max_loc = cv2.minMaxLoc(work)
        if not math.isfinite(max_val) or max_val <= -1.0:
            break
        px, py = max_loc
        peaks.append((px, py, float(max_val)))
        x0 = max(0, px - suppression_px)
        y0 = max(0, py - suppression_px)
        x1 = min(work.shape[1], px + suppression_px + 1)
        y1 = min(work.shape[0], py + suppression_px + 1)
        work[y0:y1, x0:x1] = -1.0
    return peaks


class MinimapLocalMatcher:
    """把小地图匹配限制在当前航线走廊内的局部粗定位器。

    Args:
        base_image_bgr: 2048px 级底图(BGR,如 ``assets/map/felis.png``)。
        waypoints: 航线世界坐标,元素为 ``(x, y)`` 序列或含 ``x``/``y`` 键的 dict;
            同时用于走廊 bbox 与航线先决。
        units_per_meter: 米↔单位换算(运行时配置值,默认 3.27)。
        radius_m: 小地图显示半径(米)。
        margin_units: 走廊 bbox 四周外扩(地图单位)。
        minimap_px_per_unit: 小地图尺度;``None`` 时按半径常量与
            ``radius_m * units_per_meter`` 自动推导。
        base_world_size: 底图覆盖的世界尺寸(单位)。
        threshold: ``locate`` 默认匹配阈值(粗门槛)。
        max_peaks: 粗匹配候选峰数量。
        route_prior_window: 分数平票窗口(见模块 docstring);``0`` 关闭先决。
        landmarks: 已知固定图标的世界坐标与类别,``[(world_xy, kind), ...]``。
            kind: ``"blue_ring"``(柯瑞夏/阿玛尔蒂亚 boss 圈)、``"red_ring"``
            (雷冠牦/炎鬃霸主)、``"blue_crystal"``(采矿场水晶)。
            图标出现在小地图上时其像素偏移反推出一个独立定位锚。
    """

    def __init__(
        self,
        base_image_bgr: np.ndarray,
        waypoints,
        *,
        units_per_meter: float = DEFAULT_UNITS_PER_METER,
        radius_m: float = DEFAULT_RADIUS_M,
        margin_units: float = DEFAULT_MARGIN_UNITS,
        minimap_px_per_unit: float | None = None,
        base_world_size: float = DEFAULT_BASE_WORLD_SIZE,
        threshold: float = DEFAULT_THRESHOLD,
        max_peaks: int = DEFAULT_MAX_PEAKS,
        route_prior_window: float = DEFAULT_ROUTE_PRIOR_WINDOW,
        landmarks=None,
        occlusion_mask: bool = False,  # 实测对弱纹理帧是净伤害，默认关闭
    ) -> None:
        if base_image_bgr is None or getattr(base_image_bgr, "ndim", 0) < 2:
            raise ValueError("base_image_bgr 必须是有效图像")
        pts = self._normalize_waypoints(waypoints)
        if pts.size == 0:
            raise ValueError("waypoints 不能为空")
        if not all(
            math.isfinite(v)
            for v in (
                units_per_meter, radius_m, margin_units, base_world_size,
                threshold, route_prior_window,
            )
        ):
            raise ValueError("标量参数必须有限")
        if units_per_meter <= 0 or radius_m <= 0 or base_world_size <= 0:
            raise ValueError("units_per_meter / radius_m / base_world_size 必须为正")

        # 只有 shape 在走廊裁剪之后仍被使用（_world_to_base_px/_corridor_rect_px）；
        # 保留整张底图引用会让飞行期常驻 200MB（8192px 时代），这里只存形状。
        self._base_shape = base_image_bgr.shape[:2]
        self._waypoints = pts
        self._units_per_meter = float(units_per_meter)
        self._radius_m = float(radius_m)
        self._margin_units = float(margin_units)
        self._base_world_size = float(base_world_size)
        self._threshold = float(threshold)
        self._max_peaks = max(1, int(max_peaks))
        self._route_prior_window = float(route_prior_window)

        base_h, base_w = self._base_shape
        self._base_px_per_unit = float(base_w) / self._base_world_size
        if minimap_px_per_unit is None:
            minimap_px_per_unit = MINIMAP_RADIUS_PX / (
                self._radius_m * self._units_per_meter
            )
        self._minimap_px_per_unit = float(minimap_px_per_unit)
        self._upscale = self._minimap_px_per_unit / self._base_px_per_unit

        self._crop_rect = self._corridor_rect_px(base_w, base_h)
        x0, y0, x1, y1 = self._crop_rect
        crop = base_image_bgr[y0:y1, x0:x1]
        # 保证至少能放下 1080p 小地图模板;走廊过小时用边缘复制补齐
        min_side = int(math.ceil(2.0 * MINIMAP_RADIUS_PX))
        pad_x = max(0, min_side - crop.shape[1])
        pad_y = max(0, min_side - crop.shape[0])
        if pad_x or pad_y:
            crop = cv2.copyMakeBorder(
                crop, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE
            )
            self._crop_rect = (x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y)
        self._crop_bgr = cv2.resize(
            crop, None, fx=self._upscale, fy=self._upscale,
            interpolation=cv2.INTER_CUBIC,
        )
        self._crop_gray = cv2.cvtColor(self._crop_bgr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(self._crop_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(self._crop_gray, cv2.CV_32F, 0, 1, ksize=3)
        # 梯度域走廊：小地图渲染相对底图整体提亮(+40~50)，灰度 NCC 分数饱和
        # (0.97~0.995 真假难分)；梯度只保留结构,实测 28 帧真位置误差全部 <4m。
        self._crop_grad = cv2.magnitude(gx, gy)
        self._crop_structure = None
        self.last_localization_diagnostics = {}

        # 已知固定图标(世界坐标, 单位)——定位锚点：图标出现在小地图上时,
        # 其像素偏移独立于地形匹配给出玩家位置(遮挡越重越有价值)。
        self._landmarks: tuple[tuple[tuple[float, float], str], ...] = tuple(
            ((float(w), float(h)), str(k)) for (w, h), k in (landmarks or ())
        )
        self._occlusion_mask_default = bool(occlusion_mask)

    # ── 对外只读信息 ──

    @property
    def corridor_bbox_world(self) -> tuple[float, float, float, float]:
        """走廊世界 bbox ``(x0, y0, x1, y1)``(已含 margin,未裁到地图边界)。"""
        pts = self._waypoints
        return (
            float(pts[:, 0].min() - self._margin_units),
            float(pts[:, 1].min() - self._margin_units),
            float(pts[:, 0].max() + self._margin_units),
            float(pts[:, 1].max() + self._margin_units),
        )

    @property
    def corridor_crop_bgr(self) -> np.ndarray:
        """放大到小地图尺度后的走廊裁图(缓存结果)。"""
        return self._crop_bgr

    @property
    def minimap_px_per_unit(self) -> float:
        return self._minimap_px_per_unit

    @property
    def corridor_crop_rect_base_px(self) -> tuple[int, int, int, int]:
        """走廊裁图在底图上的像素矩形 ``(x0, y0, x1, y1)``（含过小走廊的补边）。"""
        return tuple(int(v) for v in self._crop_rect)

    def corridor_crop_affine(self) -> tuple[float, float, float]:
        """走廊裁图像素（像素中心约定）→ 世界坐标的仿射 ``(scale, ox, oy)``。

        ``wx = u / scale + ox``，``wy = oy - v / scale``；``scale`` 即小地图像素/单位。
        只读，不改变任何匹配行为（方案 B 的 SIFT 定位器复用同一走廊）。
        """
        base_h, base_w = self._base_shape
        x0, y0 = self._crop_rect[0], self._crop_rect[1]
        half = 0.5 / self._upscale
        ox = (x0 + half - base_w / 2.0) / self._base_px_per_unit
        oy = (base_h / 2.0 - y0 - half) / self._base_px_per_unit
        return self._minimap_px_per_unit, ox, oy

    # ── 主入口 ──

    def locate_structure(self, frame, **kwargs):
        """弱纹理的低频结构补充；分数域不同，调用者必须保留粗定位身份。"""
        return self.locate(frame, terrain_band='structure', **kwargs)

    def locate(
        self,
        frame: np.ndarray,
        *,
        world_visible: bool = True,
        threshold: float | None = None,
        occlusion_mask: bool | None = None,
        prior_world: tuple[float, float] | None = None,
        prior_dt: float | None = None,
        max_jump_units_per_s: float | None = None,
        max_distance_units: float | None = None,
        terrain_band: str = 'fine',
    ) -> tuple[tuple[float, float], float, str] | None:
        """在一帧世界画面里粗定位玩家。

        Args:
            frame: 1080p 基准的世界画面(BGR;按帧高线性缩放,同 minimap_locator)。
            world_visible: ``False`` 时直接返回 ``None``(大地图/过场中不可信)。
            threshold: 本次匹配阈值;``None`` 用构造时的默认值。
            occlusion_mask: None 沿用构造参数；显式 True/False 覆盖本次设置。
                排除金蛋光圈、蓝/红 boss 圈、蓝水晶等高饱和 UI 图标。
            prior_world / prior_dt / max_jump_units_per_s: 连续性门控——给出
                上次可信位置与间隔秒数后,隐含速度超过上限的候选被否决
                (错峰跳变 100-230m 的那类结果);所有候选都越界时返回
                ``None``(调用方应保留航位推算，不得把旧测量当新测量)。
            max_distance_units: 围绕 prior_world 的搜索半径；传入时替代速度×时间。
                用于只按实际水平移动扩大范围，排除加载/开图/爬升耗时。

        Returns:
            ``(world_xy, score, method)``;无有效匹配(分数不足或非有限)返回
            ``None``。``score`` 是**最终选中候选**的归一化相关;``method`` 为
            ``corridor_route_prior`` / ``corridor_masked_ncc`` /
            ``landmark_<kind>``(图标锚定)。

        注意:分数饱和(见模块 docstring)意味着 score 高不等于位置准 ——
        本结果只应作走廊级粗定位使用。
        """
        self.last_localization_diagnostics = {'band': terrain_band, 'accepted': False, 'reason': 'unavailable'}
        if terrain_band not in ('fine', 'structure'):
            raise ValueError('未知地形频段')
        if not world_visible or frame is None or getattr(frame, "ndim", 0) < 2:
            return None
        limit = self._threshold if threshold is None else float(threshold)
        if terrain_band == 'structure':
            limit = max(.4, limit)  # 新频段不能沿用低分阈值自动升级可信度。

        if occlusion_mask is None:
            occlusion_mask = self._occlusion_mask_default
        reach = max_distance_units
        if prior_world is not None:
            if not all(math.isfinite(v) for v in prior_world):
                return None
            if reach is None:
                if prior_dt is None or not math.isfinite(prior_dt) or prior_dt <= 0:
                    return None
                speed_cap = (max_jump_units_per_s if max_jump_units_per_s is not None
                             else 60.0 * self._units_per_meter)
                reach = speed_cap * prior_dt
            if not math.isfinite(reach) or reach <= 0:
                return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = frame.shape[0] / 1080.0
        radius = MINIMAP_RADIUS_PX * scale
        cx = MINIMAP_CENTER_RATIO[0] * frame.shape[1]
        cy = MINIMAP_CENTER_RATIO[1] * frame.shape[0]
        side = int(round(2.0 * radius))
        half = side // 2
        icx, icy = int(round(cx)), int(round(cy))
        tx0, ty0 = icx - half, icy - half
        if tx0 < 0 or ty0 < 0 or tx0 + side > frame.shape[1] or ty0 + side > frame.shape[0]:
            return None
        terrain_gray = gray[ty0:ty0 + side, tx0:tx0 + side]
        if terrain_band == 'structure':
            terrain_gray = cv2.GaussianBlur(terrain_gray, (0, 0), 1.2*scale)
        template = grad_domain(terrain_gray)

        # 环形掩膜:排除中心遮挡盘与外圈半透明过渡环
        eff_r = (MINIMAP_RADIUS_PX - MINIMAP_EDGE_FADE_PX - MINIMAP_MASK_RIM_PX) * scale
        excl_r = MINIMAP_CENTER_EXCLUDE_PX * scale
        mask = np.zeros((side, side), np.uint8)
        cv2.circle(mask, (half, half), int(round(eff_r)), 255, -1)
        cv2.circle(mask, (half, half), int(round(excl_r)), 0, -1)
        if int(round(eff_r)) - int(round(excl_r)) < 8:
            return None

        # 动态遮挡掩膜：把 UI 图标像素从匹配中挖除（BGI MaskCalculator 思路的
        # 色彩分割变体，HSV 区间来自本仓库真实错帧实测,见模块 docstring）。
        occluder_px = 0
        if occlusion_mask:
            roi_bgr = frame[ty0:ty0 + side, tx0:tx0 + side]
            hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            golden = (h >= 15) & (h <= 35) & (s >= 150) & (v >= 200)   # 奇波蛋金光圈
            blue = (h >= 88) & (h <= 135) & (s >= 120) & (v >= 120)    # 蓝 boss 圈 / 水晶
            red = ((h <= 10) | (h >= 170)) & (s >= 140) & (v >= 150)   # 红 boss 圈
            white = (s <= WHITE_ICON_MAX_SATURATION) & (v >= WHITE_ICON_MIN_VALUE)  # 白色奇波/帐篷等图标
            # 先按环形掩膜裁剪再做色彩分割：小地图外的 UI 边框（大地图同款
            # 蓝色圆环）绝不能算遮挡或地标。
            dynamic = ((golden | blue | red | white).astype(np.uint8)) * 255 & mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            dynamic = cv2.dilate(dynamic, kernel) & mask
            occluder_px = int(np.count_nonzero(dynamic))
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(dynamic))
            # 有效掩膜不足环的一半：几乎全被遮挡,放弃本帧而不是硬配。
            if np.count_nonzero(mask) < 0.5 * (np.count_nonzero(mask) + occluder_px):
                return None

        if terrain_band == 'structure':
            # 环中真实结构不足时保持未知；不把海面/亮度均匀当成可靠匹配。
            valid = mask > 0
            contrast = float(terrain_gray[valid].std()) if np.any(valid) else 0.
            edge_ratio = float(np.mean(template[valid] > 8.)) if np.any(valid) else 0.
            self.last_localization_diagnostics.update(texture_std=contrast, edge_ratio=edge_ratio)
            if contrast < 4. or edge_ratio < .08:
                self.last_localization_diagnostics['reason'] = 'textureless'
                return None
            if self._crop_structure is None:
                self._crop_structure = grad_domain(cv2.GaussianBlur(self._crop_gray, (0,0), 1.2))
            search = self._crop_structure
        else:
            search = self._crop_grad
        if search.shape[0] < side or search.shape[1] < side:
            return None
        # 先裁到先验的可达矩形再做相关，避免为整条航线计算无用响应。
        sx = sy = 0
        local_search = search
        if prior_world is not None:
            bx, by = self._world_to_base_px(*prior_world)
            px = (bx-self._crop_rect[0])*self._upscale-side/2.
            py = (by-self._crop_rect[1])*self._upscale-side/2.
            reach_px = reach*self._minimap_px_per_unit
            sx, sy = max(0, int(math.ceil(px-reach_px))), max(0, int(math.ceil(py-reach_px)))
            ex = min(search.shape[1]-side, int(math.floor(px+reach_px)))
            ey = min(search.shape[0]-side, int(math.floor(py+reach_px)))
            if ex < sx or ey < sy:
                self.last_localization_diagnostics['reason'] = 'prior_outside_crop'
                return None
            local_search = search[sy:ey+side, sx:ex+side]
        response = cv2.matchTemplate(local_search, template, cv2.TM_CCORR_NORMED, mask=mask)
        response = np.asarray(response, dtype=np.float32)
        if response.size == 0:
            return None
        self.last_localization_diagnostics.update(response_pixels=int(response.size),
            full_response_pixels=int((search.shape[0]-side+1)*(search.shape[1]-side+1)))
        if prior_world is not None:
            yy, xx = np.ogrid[:response.shape[0], :response.shape[1]]
            reachable = (xx+sx-px)**2+(yy+sy-py)**2 <= reach_px**2
            response[~reachable] = -1.
        suppression = max(4, side // 3)
        peaks = [(x+sx, y+sy, score) for x,y,score in _top_peaks(response, self._max_peaks, suppression)]
        if not peaks:
            return None

        mfloat = mask.astype(np.float64) / 255.0
        scored: list[tuple[float, int, int]] = []
        for px, py, _coarse in peaks:
            patch = search[py:py + side, px:px + side]
            score = _masked_ncc(patch, template, mfloat)
            if math.isfinite(score) and score >= limit:
                scored.append((score, px, py))
        if not scored:
            return None

        picked: tuple[float, int, int] | None = None
        method = _METHOD_PLAIN
        if prior_world is not None:
            picked = max(scored, key=lambda c: c[0])
            best_world = self._peak_to_world(picked[1], picked[2], side)
            for candidate in scored:
                candidate_world = self._peak_to_world(candidate[1], candidate[2], side)
                if (candidate[0] >= picked[0] - 0.05
                        and math.dist(best_world, candidate_world) > 20 * self._units_per_meter):
                    return None
            method = "anchored_masked_ncc"
        elif self._route_prior_window > 0.0 and scored:
            best = max(s for s, _, _ in scored)
            pool = [c for c in scored if c[0] >= best - self._route_prior_window]
            picked = min(pool, key=lambda c: self._route_distance_world(
                self._peak_to_world(c[1], c[2], side)
            ))
            method = _METHOD_PRIOR
        else:
            picked = max(scored, key=lambda c: c[0])
        score, px, py = picked
        if not math.isfinite(score) or score < limit:
            return None

        world = self._peak_to_world(px, py, side)
        if world is None or not all(math.isfinite(v) for v in world):
            return None

        if prior_world is not None and math.dist(world, prior_world) > reach:
            return None

        if terrain_band == 'structure':
            method = 'structure_' + method
        self.last_localization_diagnostics.update(accepted=True, reason='accepted',
            score=float(score), method=method, candidate_count=len(scored))
        return world, float(score), method

    def locate_landmark(
        self,
        frame: np.ndarray,
        *,
        world_visible: bool = True,
    ) -> tuple[tuple[float, float], float, str] | None:
        """用已知固定图标的色彩特征独立定位（不依赖地形匹配）。

        图标世界坐标已知,其在小地图上的像素偏移 = 玩家到图标的反向向量。
        地形重复/遮挡导致模板匹配失效时,这是独立的第二证据源。
        """
        if not world_visible or frame is None or getattr(frame, "ndim", 0) < 2:
            return None
        if not self._landmarks:
            return None
        scale = frame.shape[0] / 1080.0
        cx = MINIMAP_CENTER_RATIO[0] * frame.shape[1]
        cy = MINIMAP_CENTER_RATIO[1] * frame.shape[0]
        radius = MINIMAP_RADIUS_PX * scale
        # 只在有效环内找图标
        x0 = int(round(cx - radius)), int(round(cy - radius))
        side = int(round(2 * radius))
        if x0[0] < 0 or x0[1] < 0 or x0[0] + side > frame.shape[1] or x0[1] + side > frame.shape[0]:
            return None
        roi = frame[x0[1]:x0[1] + side, x0[0]:x0[0] + side]
        if roi.size == 0:
            return None
        roi_cx, roi_cy = cx - x0[0], cy - x0[1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # 圆形有效区：ROI 四角是 UI 边框,不裁圆会把边框当地标/遮挡。
        yy, xx = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
        eff = MINIMAP_RADIUS_PX * scale - MINIMAP_EDGE_FADE_PX * scale
        circ = ((xx - roi_cx)**2 + (yy - roi_cy)**2) <= eff**2
        best = None
        for (lw, lh), kind in self._landmarks:
            if kind == "blue_ring" or kind == "blue_crystal":
                hit = ((hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 135) &
                       (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 120) & circ)
            elif kind == "red_ring":
                hit = (((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) &
                       (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 150) & circ)
            else:
                continue
            count = int(np.count_nonzero(hit))
            if count < 40:  # 太少：图标不在视野或被完全遮挡
                continue
            ys, xs = np.nonzero(hit)
            # 贴边检测：boss 图标超出小地图范围时会 clamp 在边缘显示,
            # 偏移量与距离不再成比例 —— 质心贴近边缘(>0.85 有效半径)时弃用。
            cen_off = math.hypot(xs.mean() - roi_cx, ys.mean() - roi_cy) / eff
            if cen_off > 0.85:
                continue
            # 图标像素质心相对小地图中心的偏移（放大图 px）→ 世界单位
            off_px = (xs.mean() + x0[0] - cx, ys.mean() + x0[1] - cy)
            off_units = (off_px[0] / self._minimap_px_per_unit,
                         -off_px[1] / self._minimap_px_per_unit)  # 图像 y 向下,世界 y 向上
            world = (lw - off_units[0], lh - off_units[1])
            score = min(1.0, count / 400.0)
            if best is None or score > best[1]:
                best = (world, score, f"landmark_{kind}")
        return best

    # ── 内部 ──

    @staticmethod
    def _normalize_waypoints(waypoints) -> np.ndarray:
        pts: list[tuple[float, float]] = []
        for wp in waypoints or ():
            if isinstance(wp, dict):
                wx, wy = wp.get("x"), wp.get("y")
            else:
                wx, wy = wp[0], wp[1]
            if wx is None or wy is None:
                continue
            fx, fy = float(wx), float(wy)
            if math.isfinite(fx) and math.isfinite(fy):
                pts.append((fx, fy))
        return np.asarray(pts, dtype=np.float64).reshape(-1, 2)

    def _world_to_base_px(self, wx: float, wy: float) -> tuple[float, float]:
        base_h, base_w = self._base_shape
        px = wx * self._base_px_per_unit + base_w / 2.0
        py = base_h / 2.0 - wy * self._base_px_per_unit
        return px, py

    def _corridor_rect_px(
        self, base_w: int, base_h: int
    ) -> tuple[int, int, int, int]:
        x0w, y0w, x1w, y1w = self.corridor_bbox_world
        ax, ay = self._world_to_base_px(x0w, y1w)  # 左上:西 + 南
        bx, by = self._world_to_base_px(x1w, y0w)  # 右下:东 + 北
        x0, x1 = sorted((ax, bx))
        y0, y1 = sorted((ay, by))
        x0 = int(max(0.0, math.floor(x0)))
        y0 = int(max(0.0, math.floor(y0)))
        x1 = int(min(float(base_w), math.ceil(x1)))
        y1 = int(min(float(base_h), math.ceil(y1)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            raise ValueError("走廊 bbox 落在底图外,检查 waypoints / base_world_size")
        return x0, y0, x1, y1

    def _peak_to_world(
        self, px: int, py: int, template_side: int
    ) -> tuple[float, float] | None:
        """走廊裁图上的模板左上角 → 玩家(模板中心)世界坐标。"""
        base_h, base_w = self._base_shape
        crop_x0, crop_y0 = self._crop_rect[0], self._crop_rect[1]
        up_cx = px + template_side / 2.0
        up_cy = py + template_side / 2.0
        base_px = crop_x0 + up_cx / self._upscale
        base_py = crop_y0 + up_cy / self._upscale
        wx = (base_px - base_w / 2.0) / self._base_px_per_unit
        wy = (base_h / 2.0 - base_py) / self._base_px_per_unit
        return wx, wy

    def _route_distance_world(self, world) -> float:
        """世界点到航线折线的距离(地图单位);先决平票用。"""
        if world is None:
            return float("inf")
        px, py = world
        pts = self._waypoints
        best = float("inf")
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            abx, aby = bx - ax, by - ay
            denom = abx * abx + aby * aby
            t = 0.0 if denom <= 0 else max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
            dx = px - (ax + t * abx)
            dy = py - (ay + t * aby)
            d = dx * dx + dy * dy
            if d < best:
                best = d
        return math.sqrt(best)


__all__ = [
    "DEFAULT_BASE_WORLD_SIZE",
    "DEFAULT_MARGIN_UNITS",
    "DEFAULT_MAX_PEAKS",
    "DEFAULT_RADIUS_M",
    "DEFAULT_ROUTE_PRIOR_WINDOW",
    "DEFAULT_THRESHOLD",
    "DEFAULT_UNITS_PER_METER",
    "MINIMAP_CENTER_EXCLUDE_PX",
    "MINIMAP_CENTER_RATIO",
    "MINIMAP_EDGE_FADE_PX",
    "MINIMAP_MASK_RIM_PX",
    "MINIMAP_RADIUS_PX",
    "MinimapLocalMatcher",
]
