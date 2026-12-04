"""以两张已由原生 SIFT 定位的小地图直接测量当前地形平移，不累积帧间运动。"""

import hashlib
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .localizer import Fix, QUERY_HALF


_SIDE = 2 * QUERY_HALF + 1
_Y, _X = np.ogrid[:_SIDE, :_SIDE]
_R = np.hypot(_X - QUERY_HALF - .5, _Y - QUERY_HALF)
_RING = ((_R > 30.) & (_R < 81.)).astype(np.uint8)
_DILATE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


def _layers(image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.shape not in ((_SIDE, _SIDE, 3), (193, 193, 3))):
        return None
    start = (image.shape[0] - _SIDE) // 2
    image = image[start:start + _SIDE, start:start + _SIDE]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    band = (cv2.GaussianBlur(gray, (0, 0), .9) - cv2.GaussianBlur(gray, (0, 0), 3.5)).clip(-18., 18.)
    bright = cv2.inRange(image, (196, 196, 196), (255, 255, 255))
    vivid = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (0, 151, 121), (180, 255, 255))
    overlay = cv2.dilate(cv2.bitwise_or(bright, vivid), _DILATE)
    mask = ((_RING != 0) & (overlay == 0)).astype(np.float32)
    return mask, band * mask, band * band * mask


@dataclass(frozen=True)
class _Prepared:
    layers: tuple
    signature: bytes


@dataclass(frozen=True)
class _Anchor:
    stamp: float
    position: tuple
    sigma: float
    layers: tuple
    signature: bytes


class AnchoredTerrainMatcher:
    """单次运行拥有实例。调用者仅将同一采集帧上已实际融合的原生定位交给 remember。"""

    def __init__(self, scale, units, speed):
        self.scale = float(scale)
        self.units = float(units)
        self.speed = float(speed)
        if not all(math.isfinite(v) and v > 0 for v in (self.scale, self.units, self.speed)):
            raise ValueError('无效的小地图比例或速度')
        self._anchors = ()

    @property
    def anchor_times(self):
        return tuple(anchor.stamp for anchor in self._anchors)

    def clear(self):
        self._anchors = ()

    @staticmethod
    def prepare(roi_image):
        """在原生定位工作线程上准备同一源图；重复画面的签名只覆盖有效地形响应。"""
        layers = _layers(roi_image)
        if layers is None:
            return None
        # 将透明区的 -0 与 +0 统一，保持与原数值数组相等判断相同的重复帧语义。
        signature = hashlib.sha256(layers[1] + np.float32(0.)).digest()
        for layer in layers:
            layer.flags.writeable = False
        return _Prepared(layers, signature)

    def remember(self, roi_image, fix):
        self.remember_prepared(self.prepare(roi_image), fix)

    def remember_prepared(self, prepared, fix):
        """在原生定位实际融合后登记；控制线程仅检查标量、签名并转移引用。"""
        if (not isinstance(prepared, _Prepared) or not fix.accepted
                or fix.backend != 'sift' or fix.reason or fix.inliers < 6
                or fix.inliers - fix.second < 2 or fix.position is None
                or not all(map(math.isfinite, (*fix.position, fix.captured_at, fix.sigma)))
                or not 0 < fix.sigma <= 3. * self.units):
            return
        previous = self._anchors[-1] if self._anchors else None
        gap = fix.captured_at - previous.stamp if previous else 0.
        if previous and (gap < .14 or previous.signature == prepared.signature):
            return
        current = _Anchor(fix.captured_at, tuple(fix.position), fix.sigma, prepared.layers, prepared.signature)
        if (previous and gap <= 1.5
                and math.dist(previous.position, current.position) <= 1.35 * self.speed * gap + 2. * self.units):
            self._anchors = (previous, current)
        else:
            self._anchors = (current,)

    def match(self, roi_image, captured_at, prior, search_radius):
        started = time.perf_counter()
        anchors = self._anchors
        if (len(anchors) != 2 or prior is None or len(prior) != 2 or search_radius is None
                or not all(map(math.isfinite, (*prior, captured_at, search_radius)))
                or not 0. < search_radius <= 24. * self.units
                or captured_at <= anchors[-1].stamp or captured_at - anchors[0].stamp > 4.):
            return None
        query = _layers(roi_image)
        if query is None:
            return None
        positions = []
        for anchor in anchors:
            position = self._position(anchor, query, captured_at, prior, search_radius)
            if position is None:
                return None
            positions.append(position)
        spread = math.dist(*positions)
        if spread > 2. * self.units:
            return None
        # 两锚可能有共同底图误差；不把它们或左右区当独立测量来缩小原生 sigma。
        sigma = max(a.sigma for a in anchors) + 2.5 / self.scale + spread / 2.
        midpoint = tuple((a + b) / 2. for a, b in zip(*positions))
        return Fix(midpoint, sigma, captured_at, accepted=True, backend='anchored_terrain',
                   elapsed=time.perf_counter() - started)

    def _position(self, anchor, query, stamp, prior, radius):
        cx = (anchor.position[0] - prior[0]) * self.scale
        cy = (prior[1] - anchor.position[1]) * self.scale
        r = radius * self.scale
        reach = min(81., ((stamp - anchor.stamp) * 1.35 * self.speed + 2. * self.units) * self.scale)
        x0 = math.ceil(max(-reach, cx - r))
        x1 = math.floor(min(reach, cx + r))
        y0 = math.ceil(max(-reach, cy - r))
        y1 = math.floor(min(reach, cy + r))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        yy, xx = np.ogrid[y0:y1 + 1, x0:x1 + 1]
        valid = ((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r) & (xx * xx + yy * yy <= reach * reach)
        pad = max(0, -x0, x1, -y0, y1)
        padded = [cv2.copyMakeBorder(layer, pad, pad, pad, pad, cv2.BORDER_CONSTANT) for layer in query]
        offsets = []
        # 两侧各自搜索整个允许窗，中间留出 13px，避免同一条边在分界两边投票。
        for left, right in ((0, QUERY_HALF - 6), (QUERY_HALF + 7, _SIDE)):
            a = [layer[:, left:right] for layer in anchor.layers]
            b = [layer[pad + y0:pad + y1 + _SIDE, pad + x0 + left:pad + x1 + right] for layer in padded]
            shift = self._half_peak(a, b, valid)
            if shift is None:
                return None
            offsets.append(shift)
        if math.dist(*offsets) > 1.5:
            return None
        dx = x0 + (offsets[0][0] + offsets[1][0]) / 2.
        dy = y0 + (offsets[0][1] + offsets[1][1]) / 2.
        return anchor.position[0] - dx / self.scale, anchor.position[1] + dy / self.scale

    @staticmethod
    def _half_peak(a, b, valid):
        # 每个位移只用两图同时有效的像素；静态 HUD 或遮罩轮廓本身不参与相关。
        def correlate(source, template):
            return cv2.matchTemplate(source, template, cv2.TM_CCORR)

        count = correlate(b[0], a[0]).clip(1.)
        sa, sb = correlate(b[0], a[1]), correlate(b[1], a[0])
        va = correlate(b[0], a[2]) - sa * sa / count
        vb = correlate(b[2], a[0]) - sb * sb / count
        eligible = valid & (count >= 900.) & (va >= 6. * count) & (vb >= 6. * count)
        if not np.any(eligible):
            return None
        correlation = (correlate(b[1], a[1]) - sa * sb / count) / np.sqrt((va * vb).clip(1.))
        scores = np.where(eligible, correlation, -1.)
        y, x = np.unravel_index(np.argmax(scores), scores.shape)
        peak = scores[y, x]
        if peak < .75:
            return None
        sy, sx = np.ogrid[:scores.shape[0], :scores.shape[1]]
        rivals = eligible & ((sy - y) ** 2 + (sx - x) ** 2 >= 7 ** 2)
        if not np.any(rivals) or peak - np.max(scores[rivals]) < .12:
            return None
        return int(x), int(y)
