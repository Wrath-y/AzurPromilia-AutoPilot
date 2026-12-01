"""二值轮廓的固定候选批量计数；只加速原评分，不改变颜色、角度或接受门。

模板/支持区与允许平移预编译为 uint64 位图，每帧仅做交集计数和一次积分图。
只接受0/1前景；非二值或过大的候选布局交回原相关实现，不隐式量化输入。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


MAX_KERNEL_BYTES = 8 * 1024**2


def _packed(values):
    bits = np.packbits(np.asarray(values, dtype=np.uint8), axis=-1)
    padding = (-bits.shape[-1]) % 8
    return np.ascontiguousarray(np.pad(bits, ((0, 0), (0, padding)))).view(np.uint64)


@dataclass(frozen=True)
class PackedCandidates:
    scores: np.ndarray
    headings: np.ndarray
    centers: np.ndarray
    position_ties: np.ndarray


class PackedSilhouettes:
    """一个裁图尺寸/中心容差的只读布局，内存上限包含候选坐标和两个位图库。"""

    def __init__(self, regions, *, max_bytes=MAX_KERNEL_BYTES):
        usable = [entry for entry in regions if np.any(entry[-1])]
        if not usable:
            raise ValueError('没有可编译的轮廓位置')
        left = min(entry[4] for entry in usable)
        top = min(entry[5] for entry in usable)
        right = max(entry[6]+entry[0].shape[1] for entry in usable)
        bottom = max(entry[7]+entry[0].shape[0] for entry in usable)
        height, width = bottom-top, right-left
        count = sum(int(np.count_nonzero(entry[-1])) for entry in usable)
        words = (height*width+63)//64
        # 两个位图、矩形和中心索引，加上每模板的分组元数据。
        required = count*(2*words*8+4*4+2*4+4)+len(usable)*(8+8+8)
        if required > max_bytes:
            raise ValueError('轮廓候选超过编译内存预算')
        templates = np.empty((count, words), dtype=np.uint64)
        supports = np.empty_like(templates)
        boxes = np.empty((count, 4), dtype=np.int32)
        centers = np.empty((count, 2), dtype=np.float32)
        starts, headings, masses = [], [], []
        offset = 0
        for template, support, heading, mass, x0, y0, _, _, allowed in usable:
            if not (np.all((template == 0.) | (template == 1.))
                    and np.all((support == 0.) | (support == 1.))):
                raise ValueError('模板不是二值轮廓')
            starts.append(offset)
            headings.append(heading)
            masses.append(mass)
            th, tw = template.shape
            positions = np.argwhere(allowed)
            end = offset+len(positions)
            # 同一模板的平移一次打包，避免上万次 pad/packbits 的冷启动开销。
            canvases = np.zeros((len(positions), height, width), dtype=np.uint8)
            contexts = np.zeros_like(canvases)
            for index, (dy, dx) in enumerate(positions):
                x, y = int(x0+dx), int(y0+dy)
                canvases[index, y-top:y-top+th, x-left:x-left+tw] = template
                contexts[index, y-top:y-top+th, x-left:x-left+tw] = support
                boxes[offset+index] = x, y, tw, th
                centers[offset+index] = x+(tw-1)/2., y+(th-1)/2.
            templates[offset:end] = _packed(canvases.reshape(len(positions), -1))
            supports[offset:end] = _packed(contexts.reshape(len(positions), -1))
            offset = end
        self.bounds = top, bottom, left, right
        self.templates, self.supports = templates, supports
        self.boxes, self.centers = boxes, centers
        self.starts = np.asarray(starts, dtype=np.intp)
        self.ends = np.r_[self.starts[1:], count]
        self.headings = np.asarray(headings, dtype=np.float64)
        self.masses = np.repeat(np.asarray(masses, dtype=np.float32), self.ends-self.starts)
        self.nbytes = sum(array.nbytes for array in (self.templates, self.supports, self.boxes,
            self.centers, self.starts, self.ends, self.headings, self.masses))
        for array in (self.templates, self.supports, self.boxes, self.centers, self.starts,
                      self.ends, self.headings, self.masses):
            array.flags.writeable = False

    def responses(self, foreground):
        """每个合法模板/位置的原始评分；联合证据必须在同一位置比较。"""
        if foreground.ndim != 2 or not np.all((foreground == 0.) | (foreground == 1.)):
            raise ValueError('批量计数只接受二值前景')
        top, bottom, left, right = self.bounds
        near = cv2.dilate(foreground, np.ones((3, 3), np.uint8))
        pixels = _packed(foreground[top:bottom, left:right].reshape(1, -1))
        dilated = _packed(near[top:bottom, left:right].reshape(1, -1))

        def overlap(bank, frame):
            return np.bitwise_count(np.bitwise_and(bank, frame)).sum(axis=1).astype(np.float32)

        hits = overlap(self.templates, pixels)
        x, y, width, height = self.boxes.T
        integral = cv2.integral(foreground)
        sums = (integral[y+height, x+width]-integral[y, x+width]
                -integral[y+height, x]+integral[y, x])
        recall = (.65*hits+.35*overlap(self.templates, dilated))/self.masses
        precision = (.65*hits+.35*overlap(self.supports, pixels))/np.maximum(sums, 1.)
        return (2.*recall*precision/np.maximum(recall+precision, 1e-6)).astype(np.float32)

    def reduce(self, response):
        maxima = np.maximum.reduceat(response, self.starts)
        # 保留模板顺序及行优先候选顺序；并列位置交由调用方的原实现复核。
        indices, ties = [], []
        for start, end, maximum in zip(self.starts, self.ends, maxima):
            values = response[start:end]
            indices.append(start+int(np.argmax(values)))
            ties.append(np.count_nonzero(np.abs(values-maximum) <= 2e-6) > 1)
        return PackedCandidates(np.minimum(maxima, 1.), self.headings,
                                self.centers[indices], np.asarray(ties))

    def match(self, foreground):
        return self.reduce(self.responses(foreground))
