"""自研几何与边界框数据结构（替换 ok.Box 与 sort_boxes）。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np


class Box:
    """矩形边界框与识别命中结果。"""

    def __init__(
        self,
        x: float = 0,
        y: float = 0,
        width: float = 0,
        height: float = 0,
        confidence: float = 1.0,
        name: str = "",
        to_x: float | None = None,
        to_y: float | None = None,
    ):
        self.x = int(round(x))
        self.y = int(round(y))
        if to_x is not None:
            self.width = max(0, int(round(to_x)) - self.x)
        else:
            self.width = max(0, int(round(width)))
        if to_y is not None:
            self.height = max(0, int(round(to_y)) - self.y)
        else:
            self.height = max(0, int(round(height)))
        self.confidence = float(confidence)
        self.name = str(name or "")

    @property
    def x1(self) -> int:
        return self.x

    @property
    def y1(self) -> int:
        return self.y

    @property
    def x2(self) -> int:
        return self.x + self.width

    @property
    def y2(self) -> int:
        return self.y + self.height

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)

    @property
    def center_x(self) -> int:
        return self.x + self.width // 2

    @property
    def center_y(self) -> int:
        return self.y + self.height // 2

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def scale(self, sx: float, sy: float | None = None) -> Box:
        """缩放边界框坐标与尺寸。"""
        if sy is None:
            sy = sx
        return Box(
            x=int(round(self.x * sx)),
            y=int(round(self.y * sy)),
            width=int(round(self.width * sx)),
            height=int(round(self.height * sy)),
            confidence=self.confidence,
            name=self.name,
        )

    def crop(self, frame: np.ndarray) -> np.ndarray:
        """从图像帧中裁切当前框所在区域。"""
        if frame is None or frame.size == 0:
            return np.zeros((0, 0, 3), dtype=np.uint8)
        h, w = frame.shape[:2]
        x1 = max(0, min(w, self.x))
        y1 = max(0, min(h, self.y))
        x2 = max(0, min(w, self.x + self.width))
        y2 = max(0, min(h, self.y + self.height))
        if x2 <= x1 or y2 <= y1:
            return np.zeros((0, 0, 3), dtype=frame.dtype)
        return frame[y1:y2, x1:x2]

    def contains(self, px: float, py: float) -> bool:
        """判定点 (px, py) 是否在框内。"""
        return self.x <= px <= self.x + self.width and self.y <= py <= self.y + self.height

    def distance_to(self, other: Box | Tuple[float, float]) -> float:
        """计算中心点欧氏距离。"""
        cx, cy = self.center
        if isinstance(other, Box):
            ox, oy = other.center
        else:
            ox, oy = other[0], other[1]
        return math.hypot(cx - ox, cy - oy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "confidence": self.confidence,
            "name": self.name,
        }

    def __repr__(self) -> str:
        return (f"Box(name='{self.name}', x={self.x}, y={self.y}, "
                f"w={self.width}, h={self.height}, conf={self.confidence:.2f})")


def sort_boxes(boxes: list[Box], row_threshold: int = 15) -> list[Box]:
    """对检测框按行优先、自左至右进行稳定排序。"""
    if not boxes:
        return []
    # 按 Y 分桶或分组排序
    sorted_by_y = sorted(boxes, key=lambda b: b.y)
    rows: list[list[Box]] = []
    current_row: list[Box] = []
    last_y: int | None = None

    for box in sorted_by_y:
        if last_y is None or abs(box.y - last_y) <= row_threshold:
            current_row.append(box)
            last_y = box.y if last_y is None else min(last_y, box.y)
        else:
            rows.append(sorted(current_row, key=lambda b: b.x))
            current_row = [box]
            last_y = box.y

    if current_row:
        rows.append(sorted(current_row, key=lambda b: b.x))

    result = []
    for row in rows:
        result.extend(row)
    return result
