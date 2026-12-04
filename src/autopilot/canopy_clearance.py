"""从世界画面的两翼判断可见树冠的开口方向，不能判定时返回 None。"""
from typing import Literal

import cv2
import numpy as np


# 以 640×360 统一叶缘尺度。避开中央角色和坐骑躯干、左右 HUD、顶部和底部。
_COLUMNS = ((154, 208), (208, 262), (390, 448), (448, 505))
_BANDS = ((43, 136), (216, 302))
_NEIGHBORHOOD = np.ones((5, 5), np.uint8)
_STRAIGHT_EDGE = np.ones((1, 9), np.uint8)
_OPENING_CORE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def _color_masks(tile):
    hue, sat, value = cv2.split(cv2.cvtColor(tile, cv2.COLOR_BGR2HSV))
    leaves = ((hue >= 32) & (hue <= 88) & (sat >= 40)
              & (value >= 3) & (value <= 87)).astype(np.uint8)
    distant = ((hue >= 89) & (hue <= 123) & (sat >= 45) & (value >= 65)).astype(np.uint8)
    return leaves, distant, value


def _landscape_texture(gray, values, interior, area):
    # 只数开口内部的边缘；叶片/山脊本身的轮廓不能为空旷远景提供纹理票。
    edges = cv2.Canny(gray, 24, 65)
    edges[~interior] = 0
    edge_count = np.count_nonzero(edges)
    if edge_count <= .025 * area:
        return False
    low, high = np.percentile(values, (15, 85))
    if high - low <= 22.:
        return False
    # 重复砖缝和格栅也有丰富纹理；集中在长直线上的纹理不能证明开阔。
    horizontal = cv2.morphologyEx(edges, cv2.MORPH_OPEN, _STRAIGHT_EDGE)
    vertical = cv2.morphologyEx(edges, cv2.MORPH_OPEN, _STRAIGHT_EDGE.T)
    return np.count_nonzero(horizontal | vertical) < .68 * edge_count


def _tile_evidence(tile):
    leaves, distant, value = _color_masks(tile)
    green, blue = leaves.mean(), distant.mean()
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    if green >= .20 and blue >= .09 and (value < 54).mean() >= .33:
        # 仅取暗绿叶片与冷色远景交界的强边缘。枝叶的斜缘应朝两个方向，
        # 且分布在多个高度，以排除孤立地平线、平墙直边和成片阴影。
        borders = cv2.dilate(leaves, _NEIGHBORHOOD) & cv2.dilate(distant, _NEIGHBORHOOD)
        gx = cv2.Sobel(leaves, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(leaves, cv2.CV_32F, 0, 1)
        contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, _NEIGHBORHOOD)
        edge = (borders != 0) & (cv2.magnitude(gx, gy) > .5) & (contrast >= 35)
        angle = cv2.phase(gx, gy, angleInDegrees=True) % 180.
        if ((edge & (angle > 15) & (angle < 75)).mean() >= .015
                and (edge & (angle > 105) & (angle < 165)).mean() >= .015
                and sum(strip.mean() > .012 for strip in np.array_split(edge, 4)) >= 3):
            return 'leaves'
    if blue > .76 and green < .12 and (value < 50).mean() < .13:
        interior = cv2.erode(distant, _NEIGHBORHOOD) != 0
        if _landscape_texture(gray, value, interior, value.size):
            return 'open'
    if green >= .78 and (value < 65).mean() >= .80:
        # 近处叶片遮满世界画面时，密叶内部仍有层叠纹理。其归属另由两翼叶缘验证。
        interior = cv2.erode(leaves, _NEIGHBORHOOD) != 0
        if ((cv2.Canny(gray, 8, 24) != 0) & interior).mean() >= .05:
            return 'dense'
    return None


def _connected_opening(tile):
    _, distant, value = _color_masks(tile)
    if distant.mean() < .32:
        return False
    # 先移除窄缝再找连通域。不能合并被叶片隔开的几块蓝斑来凑面积。
    core = cv2.erode(distant, _OPENING_CORE, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    if count < 2:
        return False
    region = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    _, _, width, height, area = stats[region]
    if area < .10 * core.size or width < .33 * core.shape[1] or height < .42 * core.shape[0]:
        return False
    inside = labels == region
    if cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5).max() < 12.:
        return False
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    return _landscape_texture(gray, value[inside], inside, area)


def escape_direction(frame: np.ndarray) -> Literal['down', 'up'] | None:
    """输入 BGR 世界全帧；只在一侧树冠与对侧连续开口同时成立时给出方向。"""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3):
        return None
    h, w = frame.shape[:2]
    if h < 360 or w < 640 or abs(w / h - 16 / 9) > .015:
        return None
    small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    bands = [[_tile_evidence(small[top:bottom, left:right]) for left, right in _COLUMNS]
             for top, bottom in _BANDS]
    for blocked, clear, direction in ((bands[0], bands[1], 'down'), (bands[1], bands[0], 'up')):
        # 四块中至少三块有叶缘，左右翼都有独立证据。开口须在同一翼横向连续，
        # 不能用分居角色两旁的两个狭小孔隙拼凑一条路。
        if (blocked.count('leaves') >= 3 and 'open' not in blocked
                and (clear[:2] == ['open', 'open'] or clear[2:] == ['open', 'open'])):
            return direction
    if bands[0].count('dense') >= 3 and 'open' not in bands[0]:
        # 上方密叶本身看不到天光。沿两翼分别寻找插入远景的叶缘，另在下方同一翼
        # 确认一整块有宽度和纵深的远景；外侧取景避开人物、小地图和底栏。
        middle = [_tile_evidence(small[136:216, left:right]) for left, right in _COLUMNS]
        margins = [bottom == 'leaves' or mid == 'leaves' for bottom, mid in zip(bands[1], middle)]
        if any(margins[:2]) and any(margins[2:]):
            if any(_connected_opening(small[237:324, left:right])
                   for left, right in ((72, 262), (378, 525))):
                return 'down'
    return None
