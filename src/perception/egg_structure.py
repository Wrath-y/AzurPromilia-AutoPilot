"""试验蛋的局部结构证据；不改变旧检测器或导航掩膜。"""
from __future__ import annotations

import math

import cv2
import numpy as np

from src.image.minimap_special_icon import _boss_portrait, _egg_shells


VERSION = 'egg-shell-witness-v1'


def egg_candidate_evidence(frame, center, visual_class):
    """颜色冲突不是结构证明；未知/发光帧需轨迹中的清晰蛋壳证据才能确认。"""
    height, width = frame.shape[:2]
    scale = height/1080.
    cx, cy = map(float, center)
    radius = 30*scale
    left, top = max(0, int(cx-radius)), max(0, int(cy-radius))
    right, bottom = min(width, math.ceil(cx+radius)), min(height, math.ceil(cy+radius))
    crop = frame[top:bottom, left:right, :3]
    result = dict(version=VERSION, shell=False, conflict=None, color_conflict=False)
    if not crop.size:
        result['conflict'] = 'invalid_crop'
        return result
    if visual_class == 'egg':
        # 旧分类明确为egg时已经走过相同蛋壳结构检查，无须重复计算。
        result['shell'] = True
        return result
    if visual_class == 'puzzle':
        result['conflict'] = 'puzzle'
        return result
    if visual_class != 'boss':
        return result
    local = cx-left, cy-top
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if _boss_portrait(hsv, local, scale):
        result['conflict'] = 'boss_portrait'
        return result
    # 原分类先判蓝+金环；只有同中心的完整白壳/金纹结构才能单帧推翻颜色冲突。
    for _, _, _, (x, y, w, h) in _egg_shells(crop, scale):
        if x-2*scale <= local[0] <= x+w+2*scale and y-2*scale <= local[1] <= y+h+2*scale:
            result['shell'] = True
            return result
    h, s, v = cv2.split(hsv)
    yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
    core = (xx-local[0])**2 + (yy-local[1])**2 <= (8*scale)**2
    blue = ((h >= 88) & (h <= 126) & (s >= 35) & (s <= 145) & (v >= 125) & (v <= 225))
    # 金框Boss的蓝芯必须位于候选自身中心，不能借用半径16px外围的水面。
    if int((blue & core).sum()) >= max(12*scale*scale, .20*int(core.sum())):
        result['conflict'] = 'boss_core'
        return result
    result['color_conflict'] = True
    return result


def has_recent_model_shell(evidence):
    """只认同一确认历史内的蛋壳票，不把一个非空frame列表当成证明。"""
    if not isinstance(evidence, dict):
        return False
    temporal, source = evidence.get('temporal'), evidence.get('source')
    if not isinstance(temporal, dict) or not isinstance(source, dict):
        return False
    history, claimed = temporal.get('history'), temporal.get('shell_witness_frame_ids')
    if (not isinstance(history, (tuple, list)) or not 2 <= len(history) <= 16
            or not isinstance(claimed, (tuple, list)) or not claimed):
        return False
    ids, shells, previous = set(), [], -math.inf
    stamp = source.get('captured_at')
    if type(stamp) not in (int, float) or not math.isfinite(stamp):
        return False
    for hit in history:
        if not isinstance(hit, dict):
            return False
        identity, captured = hit.get('frame_id'), hit.get('captured_at')
        if (type(identity) not in (str, int) or identity in ids
                or type(captured) not in (int, float) or not math.isfinite(captured)
                or not previous < captured <= stamp or stamp-captured > 3.):
            return False
        ids.add(identity)
        previous = captured
        if hit.get('shell_witness') is True:
            shells.append(identity)
    return (history[-1].get('frame_id') == source.get('frame_id') and previous == stamp
            and bool(shells) and list(claimed) == shells)
