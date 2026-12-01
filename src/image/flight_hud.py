"""飞行 HUD 的周期性监测：速度 OCR（慢）+ 饱食度像素（快）。

延迟实测（2026-10-26，本机 OpenVINO CPU）：

    速度区 OCR (x1120..1300, y780..822)   median 19.0 ms   p90 34.1 ms
    饱食度纯像素                          median  0.074 ms
    飞行HUD纯像素                          median  0.037 ms

两者相差约 250 倍，所以**不能共用一个采样周期**：

* 饱食度：纯像素，接近免费，按帧或 0.5s 采一次都行。
* 速度：19~34ms/次，按用户可接受的 30s 上限内取值。

选定默认周期：

    SATIETY_INTERVAL  0.5s   档位变化要能及时提醒，但不必每帧算
    SPEED_INTERVAL   10s     速度只在换坐骑/冲刺/饱食度掉档时变化，
                             10s 足以反映变化，单次 19ms 可忽略

两者都做成可配置，且**失败绝不抛错**——监测是附加信息，不能拖垮巡航。
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

from src.image.flight_satiety import SatietyState, classify_satiety, describe

#: 速度读数所在区域（1080p 客户端绝对坐标）。实测是翅膀图标右侧的白色数字。
SPEED_BOX = (1120, 780, 1300, 822)

#: 速度数字的合法范围（游戏内飞行速度面板值）。
SPEED_MIN, SPEED_MAX = 1, 9999

#: 默认采样周期（秒）。
SATIETY_INTERVAL = 0.5
SPEED_INTERVAL = 10.0
#: 用户明确表示 30s 以内可接受，超过则认为是配置错误。
SPEED_INTERVAL_MAX = 30.0

_DIGITS = re.compile(r"^\d{1,4}$")


@dataclass
class HudSample:
    """一次监测的结果快照。"""

    satiety: SatietyState | None = None
    speed: int | None = None
    speed_raw: str = ""
    speed_stamp: float = 0.0
    satiety_stamp: float = 0.0
    errors: list[str] = field(default_factory=list)
    # 真实帧的perf_counter采集时间；旧调用没传时保持None，不冒充采集时刻。
    speed_captured_at: float | None = None
    satiety_captured_at: float | None = None


class FlightHudMonitor:
    """按各自周期采样速度与饱食度；任何异常都只记录不抛出。"""

    def __init__(self, ocr=None, *, satiety_interval: float = SATIETY_INTERVAL,
                 speed_interval: float = SPEED_INTERVAL):
        self._ocr = ocr
        self.satiety_interval = max(0.0, float(satiety_interval))
        self.speed_interval = min(SPEED_INTERVAL_MAX, max(0.0, float(speed_interval)))
        self._last_satiety = 0.0
        self._last_speed = 0.0
        self._satiety: SatietyState | None = None
        self._speed: int | None = None
        self._speed_raw = ""
        self.samples = 0
        self.speed_reads = 0

    # ── 对外 ────────────────────────────────────────────────
    @property
    def satiety(self) -> SatietyState | None:
        return self._satiety

    @property
    def speed(self) -> int | None:
        return self._speed

    def due(self, *, now: float | None = None) -> tuple[bool, bool]:
        """返回 (该采饱食度, 该采速度)。"""
        now = time.monotonic() if now is None else now
        return (now - self._last_satiety >= self.satiety_interval,
                now - self._last_speed >= self.speed_interval)

    def poll(self, frame, *, airborne: bool, now: float | None = None,
             captured_at: float | None = None) -> HudSample | None:
        """按周期采样；返回本次实际更新的样本，没有更新则返回 None。"""
        now = time.monotonic() if now is None else now
        sat_due, spd_due = self.due(now=now)
        if not sat_due and not spd_due:
            return None

        sample = HudSample()
        capture = captured_at
        if capture is not None and (isinstance(capture, bool) or not isinstance(capture, (int, float))
                or not math.isfinite(capture) or capture < 0.):
            capture = None
            sample.errors.append("capture: 原帧采集时刻非法，不用于速度推算")
        if sat_due:
            try:
                self._satiety = classify_satiety(frame, airborne=airborne)
                self._last_satiety = now
                sample.satiety = self._satiety
                sample.satiety_stamp = now
                sample.satiety_captured_at = capture
            except Exception as exc:                      # 监测永不影响主链
                sample.errors.append(f"satiety: {type(exc).__name__}: {exc}")

        if spd_due:
            # 速度数字只在飞行 HUD 可见时才有意义；不飞就跳过，也算"已采样"，
            # 免得地面时每帧都去试 OCR。
            self._last_speed = now
            if airborne:
                try:
                    value, raw = read_speed(self._ocr, frame)
                    if value is not None:
                        self._speed = value
                        self._speed_raw = raw
                        self.speed_reads += 1
                        sample.speed = value
                        sample.speed_raw = raw
                        sample.speed_stamp = now
                        sample.speed_captured_at = capture
                except Exception as exc:
                    sample.errors.append(f"speed: {type(exc).__name__}: {exc}")

        self.samples += 1
        return sample


def read_speed(ocr, frame, *, box=SPEED_BOX) -> tuple[int | None, str]:
    """读翅膀右侧的速度数字；返回 (速度, 原始文本)。

    容忍 OCR 的小瑕疵：只接受纯 1~4 位数字，且落在合理区间。
    读到 ``0`` 或乱码一律视为无效（起飞前 HUD 会显示 0）。
    """
    if ocr is None or frame is None or getattr(frame, "ndim", 0) != 3:
        return None, ""
    x0, y0, x1, y1 = box
    h, w = frame.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return None, ""
    crop = frame[y0:y1, x0:x1]
    try:
        results = ocr(crop)
    except Exception:
        return None, ""
    best = None
    for item in results or ():
        text = str(getattr(item, "name", "") or "").strip()
        try:
            conf = float(getattr(item, "confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        if conf < 0.55 or not _DIGITS.match(text):
            continue
        value = int(text)
        if not SPEED_MIN <= value <= SPEED_MAX:
            continue
        if best is None or conf > best[0]:
            best = (conf, value, text)
    if best is None:
        return None, ""
    return best[1], best[2]


def satiety_hint(state: SatietyState | None) -> str:
    return describe(state) if state is not None else "饱食度待采样"
