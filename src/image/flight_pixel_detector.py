"""Exact client-frame flight indicator; never scales or guesses coordinates."""
from dataclasses import dataclass

import numpy as np

#: 飞行 HUD 主指示点（翅膀图标）与可选食物 buff 图标的 1080p 客户端坐标。
FLIGHT_CENTER_MAIN = (1097, 795)
FLIGHT_CENTER_BUFF = (1103, 835)
#: 指示点颜色（绿色满速 RGB #49D19F / 黄色饥饿 80% 速 RGB #FFEBA7）与逐通道容差。
FLIGHT_RGB = "49D19F"
FLIGHT_RGB_YELLOW = "FFEBA7"
FLIGHT_TOLERANCE = 22


@dataclass(frozen=True)
class FlightPixelResult:
    status: str  # airborne, ground (indicator absent), unavailable
    matches: tuple[bool, ...]
    reason: str


def detect_flight_pixels(frame, centers=(FLIGHT_CENTER_MAIN, FLIGHT_CENTER_BUFF), *,
                         tolerance=FLIGHT_TOLERANCE, channel_order="BGR"):
    """Each center independently needs any matching pixel in its 5x5 area.

    Wing indicator at (1097, 795) is the primary flight HUD indicator; supports
    both normal green (#49D19F, 100% speed) and hungry yellow (#FFEBA7, 80% speed).
    The optional food buff at (1103, 835) is tracked for diagnostics.
    """
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
            or channel_order not in ("RGB", "BGR") or not 0 <= tolerance <= 255
            or len(centers) != 2):
        return FlightPixelResult("unavailable", (), "invalid frame or detector settings")
    h, w = frame.shape[:2]
    for x, y in centers:
        if (not isinstance(x, (int, np.integer)) or not isinstance(y, (int, np.integer))
                or not (2 <= x < w-2 and 2 <= y < h-2)):
            return FlightPixelResult("unavailable", (),
                f"full 5x5 region at {(x, y)} outside {w}x{h}; absolute client coordinates required")
    target_green = np.array((73, 209, 159) if channel_order == "RGB" else (159, 209, 73), dtype=np.int16)
    target_yellow = np.array((255, 235, 167) if channel_order == "RGB" else (167, 235, 255), dtype=np.int16)
    green_hits = tuple(bool(np.any(np.all(np.abs(
        frame[y-2:y+3, x-2:x+3].astype(np.int16)-target_green) <= tolerance, axis=2)))
        for x, y in centers)
    yellow_hits = tuple(bool(np.any(np.all(np.abs(
        frame[y-2:y+3, x-2:x+3].astype(np.int16)-target_yellow) <= tolerance, axis=2)))
        for x, y in centers)
    matches = tuple(g or y for g, y in zip(green_hits, yellow_hits))
    # Wing indicator matches[0] is the definitive flight status indicator
    is_airborne = matches[0]
    if is_airborne:
        reason = "检测到翅膀飞行标识（黄色饱食度偏低）" if (yellow_hits[0] and not green_hits[0]) else "检测到翅膀飞行标识"
    else:
        reason = "wing flight indicator absent"
    return FlightPixelResult("airborne" if is_airborne else "ground", matches, reason)
