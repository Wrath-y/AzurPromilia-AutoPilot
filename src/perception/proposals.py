"""轻量候选区域生成；仅离线，候选不是检测确认。"""
from __future__ import annotations

import cv2
import numpy as np


def icon_proposals(image, *, max_candidates=48, valid_mask=None):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] != 3 or not image.size or max(image.shape[:2]) > 512):
        raise ValueError('候选生成仅接受尺寸不超过512px的BGR小地图ROI')
    if type(max_candidates) is not int or not 1 <= max_candidates <= 128:
        raise ValueError('候选上限须为1～128')
    if valid_mask is not None and (not isinstance(valid_mask, np.ndarray)
            or valid_mask.dtype != np.uint8 or valid_mask.shape != image.shape[:2]):
        raise ValueError('候选有效区域须为同帧uint8掩膜')
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    white = (s <= 90) & (v >= 160)
    gold = (h >= 10) & (h <= 45) & (s >= 65) & (v >= 130)
    purple = (h >= 110) & (h <= 179) & (s >= 50) & (v >= 110)
    proposed = []
    for source, pixels in (('white_component', white), ('gold_component', gold), ('purple_component', purple)):
        count, _, stats, centers = cv2.connectedComponentsWithStats(pixels.astype(np.uint8), 8)
        for index in range(1, count):
            x, y, width, height, area = [int(value) for value in stats[index]]
            if not 5 <= area <= 1000 or not 2 <= width <= 44 or not 2 <= height <= 44:
                continue
            cx, cy = centers[index]
            if source == 'gold_component':
                cy -= 2  # 图案通常略低于外壳中心；这是候选假设，不作定位真值。
            if valid_mask is not None:
                px, py = int(round(cx)), int(round(cy))
                if not (0 <= px < image.shape[1] and 0 <= py < image.shape[0]) or not valid_mask[py, px]:
                    continue
            # 两个候选尺度兼顾不同轮廓；类别由下游判定，避免颜色直接当真值。
            for size in (32, 38):
                left, top = int(round(cx-size/2)), int(round(cy-size/2))
                if left < 0 or top < 0 or left+size > image.shape[1] or top+size > image.shape[0]:
                    continue
                proposed.append(dict(bbox=[left, top, size, size], center=[float(cx), float(cy)],
                                     source=source, area=area, status='proposal'))
    proposed.sort(key=lambda row: (-row['area'], row['source'], row['bbox']))
    kept = []
    for row in proposed:
        if any(row['bbox'][2:] == old['bbox'][2:] and
               np.hypot(row['center'][0]-old['center'][0], row['center'][1]-old['center'][1]) < 3
               for old in kept):
            continue
        kept.append(row)
        if len(kept) >= max_candidates:
            break
    return kept
