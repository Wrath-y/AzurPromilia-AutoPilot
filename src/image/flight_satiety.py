"""飞行饱食度（翅膀 HUD 右侧进度条）检测。

坐标来源（实机 2026-10-26，14 个 airborne 帧交叉验证）：

    进度条带区  x 1115 .. 1208 ,  y 833 .. 839   （1080p 客户端坐标）
    已填充段    x 1115 .. 1164  （实测恒为 50px，色 RGB(73,209,159)）
    档位判据    看**最左侧** x≈1118 的颜色，与用户要求一致

    绿色 RGB(73,209,159)  H≈79  -> 满速 100%
    黄色（待取色）               -> 降速  80%
    红色（待取色）               -> 降速  50%

注意：绿色与 ``flight_pixel_detector`` 的 ``#49D19F`` 是同一个颜色，二者是
同一组 HUD 元素（翅膀图标 + 右侧饱食度条）。这也是为什么本模块的坐标必须
贴着 (1103,835) 那个食物 buff 图标向右找。

**当前限制（不得当成已验证）**：黄色与红色的实际取值尚未在游戏里采到。
本模块因此把它们做成可配置阈值，并在未标定时只区分"绿 / 非绿"，
绝不猜一个颜色就宣称能分出三档。进度条只用于**提示与降速预警**，
不参与定位判定。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: 饱食度进度条带区（1080p 客户端绝对坐标，含两端）。
BAR_X0, BAR_X1 = 1115, 1208
BAR_Y0, BAR_Y1 = 833, 839

#: 判定档位用的采样列：贴近最左端（用户要求看最左侧颜色）。
SAMPLE_X = 1118
SAMPLE_Y = 836

#: 绿色档（满速）。实机 14 帧恒为 RGB(73,209,159)。
GREEN_RGB = (73, 209, 159)
#: 黄色档（饥饿 80% 速）。实机 2026-11-29 3 帧交叉验证恒为 RGB(255,235,167..168) (#FFEBA7, HSV 23/87/255)。
YELLOW_RGB = (255, 235, 167)
RGB_TOLERANCE = 22

#: 三档速度倍率。绿=满速，黄=80%，红=50%。
SPEED_RATIO = {"green": 1.00, "yellow": 0.80, "red": 0.50, "unknown": None}

#: 色相窗口（OpenCV H 取 0..180）。
_HUE_GREEN = (60, 95)
_HUE_YELLOW = (15, 35)
_HUE_RED_A = (0, 10)
_HUE_RED_B = (170, 180)

MIN_SATURATION = 75
MIN_VALUE = 80


@dataclass(frozen=True)
class SatietyState:
    """一帧的饱食度判定。"""

    level: str          # green / yellow / red / unknown
    speed_ratio: float | None
    filled_px: int      # 绿色填充段长度（诊断用）
    rgb: tuple[int, int, int] | None
    reason: str

    @property
    def is_full_speed(self) -> bool:
        return self.level == "green"


def _hsv(px):
    import cv2
    b, g, r = int(px[0]), int(px[1]), int(px[2])
    h, s, v = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
    return int(h), int(s), int(v)


def classify_satiety(frame, *, airborne: bool, sample_x: int = SAMPLE_X,
                     sample_y: int = SAMPLE_Y) -> SatietyState:
    """按最左侧采样点判定饱食度档位。

    ``airborne`` 是**硬前置**：饱食度条只在飞行 HUD 出现。地面/大地图画面里
    该坐标是游戏场景（实测 ground_origin 帧会读出 RGB(165,122,79) 这类
    土黄色，若不加前置会被误判成 yellow）。调用方须先用
    ``detect_flight_pixels(...).status == 'airborne'`` 确认。

    只做颜色档位判定：绿 / 黄 / 红。黄红阈值未标定时，遇到非绿非黄非红
    返回 ``unknown`` 并写明原因——不猜。
    """
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3:
        return SatietyState("unknown", None, 0, None, "invalid frame")
    if not airborne:
        return SatietyState("unknown", None, 0, None,
                            "not airborne; satiety bar is not on screen")
    if not (0 <= sample_y < frame.shape[0] and 0 <= sample_x < frame.shape[1]):
        return SatietyState("unknown", None, 0, None, "sample outside frame")

    px = frame[sample_y, sample_x]
    rgb = (int(px[2]), int(px[1]), int(px[0]))
    h, s, v = _hsv(px)

    filled = green_length(frame)
    # 优先精确匹配已标定的绿色 (#49D19F) 与黄色饥饿 (#FFEBA7) RGB，避免黄色低饱和度 (S=87) 被误拒
    if all(abs(rgb[i] - GREEN_RGB[i]) <= RGB_TOLERANCE for i in range(3)):
        return SatietyState("green", SPEED_RATIO["green"], filled, rgb,
                            f"green bar RGB={rgb} H={h} S={s} V={v}")
    if all(abs(rgb[i] - YELLOW_RGB[i]) <= RGB_TOLERANCE for i in range(3)):
        return SatietyState("yellow", SPEED_RATIO["yellow"], filled, rgb,
                            f"yellow bar RGB={rgb} H={h} S={s} V={v}")
    if s < MIN_SATURATION or v < MIN_VALUE:
        return SatietyState("unknown", None, filled, rgb,
                            f"low saturation/value H={h} S={s} V={v}")

    if _HUE_GREEN[0] <= h <= _HUE_GREEN[1]:
        return SatietyState("green", SPEED_RATIO["green"], filled, rgb,
                            f"green bar H={h} S={s} V={v}")
    if _HUE_YELLOW[0] <= h <= _HUE_YELLOW[1]:
        return SatietyState("yellow", SPEED_RATIO["yellow"], filled, rgb,
                            f"yellow bar H={h} S={s} V={v}")
    if _HUE_RED_A[0] <= h <= _HUE_RED_A[1] or _HUE_RED_B[0] <= h <= _HUE_RED_B[1]:
        return SatietyState("red", SPEED_RATIO["red"], filled, rgb,
                            f"red bar H={h} S={s} V={v}")
    return SatietyState("unknown", None, filled, rgb,
                        f"unrecognised hue H={h} S={s} V={v}")


def green_length(frame, *, x0: int = BAR_X0, x1: int = BAR_X1,
                 y: int = SAMPLE_Y) -> int:
    """从条带左端起连续绿色像素的数量（填充程度，诊断用）。"""
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return 0
    if not (0 <= y < frame.shape[0]):
        return 0
    x0 = max(0, x0)
    x1 = min(frame.shape[1] - 1, x1)
    if x1 < x0:
        return 0
    import cv2
    row = frame[y, x0:x1 + 1]
    hsv = cv2.cvtColor(row.reshape(1, -1, 3), cv2.COLOR_BGR2HSV)[0]
    count = 0
    for h, s, v in hsv:
        if (_HUE_GREEN[0] <= h <= _HUE_GREEN[1]
                and s >= MIN_SATURATION and v >= MIN_VALUE):
            count += 1
        else:
            break   # 只数从左端起连续的那一段
    return count


def describe(state: SatietyState) -> str:
    """给 UI 用的一句话提示。"""
    if state.level == "green":
        return "饱食度充足 · 满速"
    if state.level == "yellow":
        return "饱食度偏低 · 速度 80%"
    if state.level == "red":
        return "饱食度危险 · 速度 50%，请进食"
    return "饱食度未知（未标定颜色）"
