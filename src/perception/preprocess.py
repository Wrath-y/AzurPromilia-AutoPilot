"""离线图标模型的版本化预处理；不读取截图、任务或模型运行时。"""
from __future__ import annotations

import math

import cv2
import numpy as np

PREPROCESSING = 'icon-letterbox-v1'
INPUT_SIZE = 32


def prepare_patch(image, *, mask=None, size=INPUT_SIZE):
    """BGR uint8 → RGB NCHW float32 /255；不扭曲长宽比。

    掩膜可选，表示已审核的前景支持。先清除无效像素，再缩放图像和支持度，
    只保留完全来自有效输入的输出像素，防止先插值后遮罩导致背景泄漏。
    """
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] != 3 or not image.size or max(image.shape[:2]) > 4096):
        raise ValueError('图标预处理需要非空、尺寸受限的BGR uint8图像')
    if type(size) is not int or not 8 <= size <= 128:
        raise ValueError('模型输入尺寸须为8～128整数')
    if mask is not None and (not isinstance(mask, np.ndarray) or mask.dtype != np.uint8
                             or mask.shape != image.shape[:2] or not np.any(mask)):
        raise ValueError('前景掩膜必须与原图同尺寸且非空')
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    resized_w = max(1, min(size, round(width * scale)))
    resized_h = max(1, min(size, round(height * scale)))
    left, top = (size-resized_w)//2, (size-resized_h)//2
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    pixels = image.astype(np.float32)
    valid = np.ones((height, width), np.float32) if mask is None else (mask > 0).astype(np.float32)
    pixels *= valid[..., None]
    pixels = cv2.resize(pixels, (resized_w, resized_h), interpolation=interpolation)
    coverage = cv2.resize(valid, (resized_w, resized_h), interpolation=interpolation)
    support = coverage >= 1.-1e-6
    pixels[~support] = 0.
    output = np.zeros((size, size, 3), np.float32)
    output[top:top+resized_h, left:left+resized_w] = pixels[..., ::-1] / 255.
    restored_mask = np.zeros((size, size), np.uint8)
    restored_mask[top:top+resized_h, left:left+resized_w] = support.astype(np.uint8)*255
    tensor = np.ascontiguousarray(output.transpose(2, 0, 1)[None], dtype=np.float32)
    transform = dict(preprocessing=PREPROCESSING, original_size=[width, height],
                     input_size=[size, size], resized_size=[resized_w, resized_h],
                     padding=[left, top], scale_xy=[resized_w/width, resized_h/height],
                     color='RGB', layout='NCHW', range=[0., 1.], masked=mask is not None)
    return tensor, transform, restored_mask


class ModelPreprocessor:
    """每个离线模型持有一份已校验掩膜；循环内不读盘，尺寸缓存有界。"""
    def __init__(self, model):
        import hashlib
        from pathlib import Path
        self.mask = None
        self.digest = None
        self._scaled = {}
        declaration = model.document.get('provenance', {}).get('foreground_mask')
        if declaration is None:
            return
        if not isinstance(declaration, dict) or declaration.get('mode') != 'candidate_foreground_v1':
            raise ValueError('未知的模型前景预处理声明')
        path = model.artifact('foreground_mask')
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != declaration.get('sha256'):
            raise ValueError('模型前景掩膜哈希不一致')
        mask = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if (mask is None or mask.ndim != 2 or mask.dtype != np.uint8 or max(mask.shape) > 128
                or not np.isin(mask, (0, 255)).all() or not mask.any()):
            raise ValueError('模型前景掩膜无效')
        self.mask, self.digest = mask, declaration['sha256']
        self.mask.setflags(write=False)

    def __call__(self, image):
        mask = self.mask
        if mask is not None and mask.shape != image.shape[:2]:
            shape = tuple(image.shape[:2])
            mask = self._scaled.get(shape)
            if mask is None:
                mask = cv2.resize(self.mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                if len(self._scaled) >= 8:
                    self._scaled.clear()
                self._scaled[shape] = mask
        tensor, transform, support = prepare_patch(image, mask=mask)
        if self.digest is not None:
            transform['foreground_mask_sha256'] = self.digest
        return tensor, transform, support


def prepare_model_patch(image, model):
    """单次便捷入口；连续回放使用ModelPreprocessor避免每块重复读盘。"""
    return ModelPreprocessor(model)(image)


def restore_point(point, transform):
    if len(point) != 2 or any(type(value) not in (float, int) or not math.isfinite(value) for value in point):
        raise ValueError('坐标必须为有限数值')
    return tuple((float(value)-pad)/scale for value, pad, scale in
                 zip(point, transform['padding'], transform['scale_xy']))
