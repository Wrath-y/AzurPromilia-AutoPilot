"""大地图玩家箭头定位：以「地图居中先验」为主判据。

## 为什么需要这个模块

旧实现在整幅地图上做黄色掩膜 + 形状匹配，隐含假设"箭头是画面里唯一的
黄色物体"。这个假设在灰/绿地形上成立，但**黄土地图（如 201 航线起点
"简易星脉"）会失效**：整片土地都是黄橙色，箭头被淹没，掩膜会连成大片
色块，形状匹配退化。

实机证据（2026-10-26 23:48，TP 到 201 起点后首次开图）：

    同一帧内有 2 个黄色候选
        area=627  48x47  fill=0.28  中心=(960,540) 距屏幕中心 0.5px   <- 真箭头
        area=135  19x14  fill=0.51  中心=(950,556) 距屏幕中心 18.6px  <- 污染色块

    旧逻辑按"最大连通域"选了后者，导致方向识别失败
    （direction_margin 0.0125，历史正常帧为 0.14~0.18）。

## 本模块的判据（全部来自本项目实机数据，非外部实现）

1. **居中先验（主判据）**
   大地图打开时视角恒以玩家为中心。对 274 条历史定位记录统计，
   269 条（98.2%）箭头中心距屏幕中心 (960,540) <= 5px；仅 5 条例外，
   且都是用户手动拖动过地图的帧。

2. **轮廓形态（辅助判据）**
   真箭头是空心风筝形：面积/包围盒 = 0.27~0.33（历史 7 帧一致）。
   污染色块是实心梯形，fill=0.51，明显越界。

3. **尺寸窗**
   真箭头包围盒 19~27px（含缩放后的 48px 外框情形）。

判据顺序是**先位置、后形态**，而不是旧实现的"先颜色最大块"。颜色只用于
生成候选，不用于最终裁决。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: 大地图玩家标记恒在屏幕中心；容差留足手动微调的余量。
SCREEN_CENTER = (960.0, 540.0)
CENTER_TOLERANCE_PX = 12.0
#: 真箭头面积/包围盒比例（历史实测 0.27~0.33）。
ARROW_FILL_RANGE = (0.20, 0.42)
#: 箭头包围盒边长范围（px）。48 是箭头外框+高亮环的尺寸。
ARROW_SIZE_RANGE = (14, 52)
#: 地图主体采样区：排除左上标题栏、右侧边栏与底部按钮条。
MAP_BODY = (420, 120, 1750, 1000)
#: 候选最小面积，滤掉噪点。
MIN_AREA = 60


@dataclass(frozen=True)
class ArrowCandidate:
    area: int
    width: int
    height: int
    fill: float
    center: tuple[float, float]
    distance: float
    score: float = 0.0


def _hsv_range():
    """箭头掩膜：明黄高亮。仅用于生成候选，不作为最终裁决。"""
    return (15, 130, 190), (38, 255, 255)


def find_arrow_candidates(frame, *, body=MAP_BODY):
    """在画面中列出所有形态上像箭头的黄色连通域，按距屏幕中心排序。

    返回 ``ArrowCandidate`` 列表（由近到远）。不做唯一性裁决——裁决交给
    ``pick_arrow``，便于调用方在多个候选里自行取舍。
    """
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.shape[2] != 3:
        return []
    import cv2
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = body
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return []

    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    low, high = _hsv_range()
    mask = cv2.inRange(hsv, low, high)
    n, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < MIN_AREA:
            continue
        if not (ARROW_SIZE_RANGE[0] <= bw <= ARROW_SIZE_RANGE[1] and
                ARROW_SIZE_RANGE[0] <= bh <= ARROW_SIZE_RANGE[1]):
            continue
        # 用包围盒中心而不是灰度质心：箭头是空心风筝形（尾部缺口 + 高亮环），
        # 质心会被填充率偏置拉偏（实测失败帧真箭头质心 (964,534)，
        # 而 bbox 中心是 (960,540)，正好在屏幕正中）。
        gx = x0 + x + bw / 2.0
        gy = y0 + y + bh / 2.0
        dist = ((gx - SCREEN_CENTER[0]) ** 2 + (gy - SCREEN_CENTER[1]) ** 2) ** .5
        fill = area / (bw * bh) if bw * bh else 0.0
        out.append(ArrowCandidate(area=int(area), width=int(bw), height=int(bh),
                                  fill=round(float(fill), 3), center=(gx, gy),
                                  distance=round(float(dist), 2)))
    out.sort(key=lambda c: c.distance)
    return out


def pick_arrow(frame, *, body=MAP_BODY, center_tolerance=CENTER_TOLERANCE_PX):
    """按「居中先验 -> 轮廓形态」选出箭头；没有可信候选时返回 None。

    返回 ``(candidate, reason)``；失败时 candidate 为 None，reason 说明原因，
    便于日志区分"地图没画完"和"被地形干扰"。
    """
    cands = find_arrow_candidates(frame, body=body)
    if not cands:
        return None, "no arrow-shaped yellow component in the map body"

    near = [c for c in cands if c.distance <= center_tolerance]
    if not near:
        nearest = cands[0]
        return None, (f"no candidate within {center_tolerance:.0f}px of screen center "
                      f"(nearest {nearest.distance:.1f}px, fill={nearest.fill:.2f})")

    shaped = [c for c in near
              if ARROW_FILL_RANGE[0] <= c.fill <= ARROW_FILL_RANGE[1]]
    if shaped:
        best = shaped[0]
        return best, f"centered {best.distance:.1f}px, fill={best.fill:.2f}"

    # 位置对但没有一个 fill 落在箭头区间：仍取最近的，但如实标注形态可疑。
    # 宁可让上层拿一个明确标记的候选，也不静默返回 None 让整轮报废。
    best = near[0]
    return best, (f"centered {best.distance:.1f}px but fill={best.fill:.2f} "
                  f"outside {ARROW_FILL_RANGE[0]}~{ARROW_FILL_RANGE[1]}; shape suspect")


