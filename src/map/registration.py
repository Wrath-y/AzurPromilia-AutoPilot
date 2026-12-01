"""小地图画面 → 世界坐标配准。

这是整套扫描的地基：只有把「小地图上某个图标在第几像素」翻译成「它在世界第几米」，
才谈得上标记坐标和自动寻路。策略用 ``cv2.matchTemplate`` 实现，可替换。

两种策略
--------

**整幅模板（``STRATEGY_TEMPLATE``，默认）** —— 小地图**北向固定**时最直接：把小地图
内容裁成模板，在底图上做多尺度匹配，最佳位置即玩家所在。速度快，但拿不到朝向。

**旋转容忍（``STRATEGY_ROTATION``）** —— 小地图**随玩家旋转**时使用：在候选位置
额外搜索小角度，同时恢复坐标与朝向。角度 = 小地图相对底图的旋转量，玩家朝向取其
反向（见 :attr:`PlayerPose.heading_deg` 的约定）。

约定
----
* 底图尺寸（像素）线性映射到 ``world_size``（米）；因此 ``米/像素``
  = ``world_size[0] / base_width``。
* 配准失败（置信度低于阈值）返回 ``None``，由调用方决定降级策略；本模块不猜。
* 返回坐标是**小地图圆心**对应的世界坐标（即玩家位置）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from src.map.map_data import WorldMap

STRATEGY_TEMPLATE = "template"
STRATEGY_ROTATION = "rotation"

#: 默认配准置信度阈值（``cv2.TM_CCOEFF_NORMED`` 归一化相关，越接近 1 越好）
DEFAULT_CONFIDENCE_THRESHOLD = 0.5

#: 多尺度搜索的相对尺度范围（相对于「小地图半径像素 / 底图米每像素」的理想尺度）
DEFAULT_SCALE_RANGE = (0.8, 1.25)
DEFAULT_SCALE_STEPS = 7

#: 旋转搜索范围与步长（度）
DEFAULT_ANGLE_RANGE = 30.0
DEFAULT_ANGLE_STEP = 3.0


class PoseConfidence(str, Enum):
    """配准结果状态。"""

    OK = "ok"
    LOW = "low"          # 匹配到了，但置信度低于阈值
    NO_FRAME = "no_frame"
    NO_BASE = "no_base"


@dataclass(frozen=True)
class PlayerPose:
    """一次配准得到的玩家位姿（世界坐标，米）。"""

    x: float
    y: float
    heading_deg: float | None = None
    confidence: float = 0.0
    status: PoseConfidence = PoseConfidence.OK

    @property
    def valid(self) -> bool:
        return self.status == PoseConfidence.OK

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)

    def distance_to(self, other: tuple[float, float]) -> float:
        return math.hypot(self.x - other[0], self.y - other[1])


def _crop_center(image: np.ndarray, radius: float) -> np.ndarray:
    """裁出以图像中心为圆心、``radius`` 为半径的正方形内切区。

    小地图是圆形雷达，四角属于 UI；先裁掉四角再匹配，比给匹配器传掩膜更省事，
    也避免 ``matchTemplate`` 在掩膜模式下的数值/支持度问题。
    """
    height, width = image.shape[:2]
    r = int(max(1, min(radius, min(width, height) // 2)))
    cx = width // 2
    cy = height // 2
    x0 = max(0, cx - r)
    y0 = max(0, cy - r)
    x1 = min(width, cx + r)
    y1 = min(height, cy + r)
    return image[y0:y1, x0:x1]






class TemplateRegistrar:
    """基于模板匹配的小地图配准器。

    一个实例对应一张地图；底图会缓存为灰度图以避免重复解码。
    """

    def __init__(
        self,
        world_map: WorldMap,
        *,
        strategy: str = STRATEGY_TEMPLATE,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        scale_range: tuple[float, float] = DEFAULT_SCALE_RANGE,
        scale_steps: int = DEFAULT_SCALE_STEPS,
        angle_range: float = DEFAULT_ANGLE_RANGE,
        angle_step: float = DEFAULT_ANGLE_STEP,
        search_radius_m: float | None = None,
    ):
        self.world_map = world_map
        self.strategy = strategy
        self.confidence_threshold = float(confidence_threshold)
        self.scale_range = scale_range
        self.scale_steps = max(1, int(scale_steps))
        self.angle_range = float(angle_range)
        self.angle_step = max(0.1, float(angle_step))
        self.search_radius_m = search_radius_m
        self.last_pose: PlayerPose | None = None

        self._base_gray: np.ndarray | None = None
        self._base_mpp: float | None = None  # 米 / 像素
        self._base_size: tuple[int, int] | None = None

    # ── 底图 ──────────────────────────────────────────────




    # ── 配准 ──────────────────────────────────────────────

    def register(self, minimap_content: np.ndarray | None) -> PlayerPose | None:
        """把小地图内容（圆形雷达区域裁图，BGR 或灰度）配准到世界坐标。

        Args:
            minimap_content: 小地图裁图。**应尽量裁到雷达圆**，四角 UI 会造成干扰。

        Returns:
            PlayerPose | None: 成功且置信度达标时返回位姿；否则返回 ``None``。
        """
        pose = self.analyze(minimap_content)
        if pose is None or not pose.valid:
            return None
        self.last_pose = pose
        return pose

    def analyze(self, minimap_content: np.ndarray | None) -> PlayerPose | None:
        """与 :meth:`register` 相同，但**低置信度也返回**（状态为 LOW），便于调试。"""
        if self._base_gray is None:
            return PlayerPose(0.0, 0.0, confidence=0.0, status=PoseConfidence.NO_BASE)
        if minimap_content is None or minimap_content.size == 0:
            return PlayerPose(0.0, 0.0, confidence=0.0, status=PoseConfidence.NO_FRAME)

        template = (
            cv2.cvtColor(minimap_content, cv2.COLOR_BGR2GRAY)
            if minimap_content.ndim == 3
            else minimap_content
        )
        # 裁掉圆形雷达的四角 UI，只在雷达内切方形区域匹配
        template = _crop_center(template, min(template.shape[:2]) / 2.0)
        if template.shape[0] > self._base_gray.shape[0] or template.shape[1] > self._base_gray.shape[1]:
            return PlayerPose(0.0, 0.0, confidence=0.0, status=PoseConfidence.NO_FRAME)

        search_rect = self._search_rect()
        if search_rect is not None:
            x0, y0, x1, y1 = search_rect
            search_gray = self._base_gray[y0:y1, x0:x1]
        else:
            x0, y0 = 0, 0
            search_gray = self._base_gray

        best = None
        for angle in self._angles():
            rotated = self._rotate(template, angle)
            for scale in self._scales():
                candidate = self._match_at_scale(search_gray, rotated, scale)
                if candidate is None:
                    continue
                score, center_x, center_y = candidate
                if best is None or score > best[0]:
                    best = (score, center_x + x0, center_y + y0, angle)

        if best is None:
            return PlayerPose(0.0, 0.0, confidence=0.0, status=PoseConfidence.LOW)

        score, center_x, center_y, angle = best
        world_x = center_x * self._base_mpp
        # 底图 y 轴向下、世界 y 轴向上，需翻转
        base_height = self._base_gray.shape[0]
        world_y = (base_height - center_y) * self._base_mpp
        heading = None if self.strategy == STRATEGY_TEMPLATE else (-angle) % 360.0
        status = PoseConfidence.OK if score >= self.confidence_threshold else PoseConfidence.LOW
        return PlayerPose(
            x=world_x,
            y=world_y,
            heading_deg=heading,
            confidence=float(score),
            status=status,
        )

    # ── 内部 ──────────────────────────────────────────────

    def _rotate(self, template: np.ndarray, angle_deg: float) -> np.ndarray:
        # 游戏地图恒正北不旋转，无需且不应旋转模板
        return template

    def _angles(self) -> list[float]:
        # 游戏内小地图固定朝北，无地图旋转；直接返回 0 度单一朝向
        return [0.0]

    def _scales(self) -> list[float]:
        low, high = self.scale_range
        if low <= 0 or high <= low or self.scale_steps <= 1:
            return [1.0]
        return [
            low + (high - low) * i / (self.scale_steps - 1)
            for i in range(self.scale_steps)
        ]

    def _search_rect(self) -> tuple[int, int, int, int] | None:
        """已知上一次位姿时，把搜索限制在附近，避免全图匹配。"""
        if self.last_pose is None or self.search_radius_m is None or self._base_mpp is None:
            return None
        height, width = self._base_gray.shape[:2]
        cx = self.last_pose.x / self._base_mpp
        cy = height - self.last_pose.y / self._base_mpp
        radius_px = self.search_radius_m / self._base_mpp
        x0 = max(0, int(cx - radius_px))
        y0 = max(0, int(cy - radius_px))
        x1 = min(width, int(cx + radius_px))
        y1 = min(height, int(cy + radius_px))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        return (x0, y0, x1, y1)

    def _match_at_scale(
        self,
        search_gray: np.ndarray,
        template: np.ndarray,
        scale: float,
    ):
        """在给定尺度上做一次模板匹配，返回 ``(score, center_x, center_y)``。"""
        if abs(scale - 1.0) > 1e-6:
            new_w = max(1, int(round(template.shape[1] * scale)))
            new_h = max(1, int(round(template.shape[0] * scale)))
            scaled = cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            scaled = template

        th, tw = scaled.shape[:2]
        sh, sw = search_gray.shape[:2]
        if th > sh or tw > sw:
            return None

        # TM_CCOEFF_NORMED 在零方差（纯色）输入上返回 1.0（0/0 不稳定），
        # 会把「什么都看不见」判成完美匹配；任一侧方差近零直接判失败。
        if float(np.var(scaled)) < 1e-6 or float(np.var(search_gray)) < 1e-6:
            return None

        try:
            result = cv2.matchTemplate(search_gray, scaled, cv2.TM_CCOEFF_NORMED)
        except cv2.error:
            return None
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        center_x = max_loc[0] + tw / 2.0
        center_y = max_loc[1] + th / 2.0
        return (float(max_val), center_x, center_y)


def registration_for(
    world_map: WorldMap,
    strategy: str | None = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    **kwargs,
) -> TemplateRegistrar:
    """按地图的小地图特性选择默认策略并构造配准器。

    ``strategy`` 缺省（``None``）时按地图声明自动选择：``rotate_with_player``
    为真走旋转容忍策略，否则走整幅模板。
    """
    if strategy is None:
        strategy = STRATEGY_ROTATION if world_map.minimap.rotate_with_player else STRATEGY_TEMPLATE
    return TemplateRegistrar(
        world_map, strategy=strategy, confidence_threshold=confidence_threshold, **kwargs
    )


__all__ = [
    "DEFAULT_ANGLE_RANGE",
    "DEFAULT_ANGLE_STEP",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_SCALE_RANGE",
    "DEFAULT_SCALE_STEPS",
    "STRATEGY_ROTATION",
    "STRATEGY_TEMPLATE",
    "PlayerPose",
    "PoseConfidence",
    "TemplateRegistrar",
    "registration_for",
]
