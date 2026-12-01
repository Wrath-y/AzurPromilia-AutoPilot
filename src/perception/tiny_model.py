"""自主微型CNN与线性基线；仅离线训练/回放，运行包无需训练框架。"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

ARCHITECTURE = 'skibo-icon-tinyconv-v1'
LINEAR_ARCHITECTURE = 'skibo-icon-linear-v1'


def _check_input(images):
    images = np.asarray(images)
    if (images.dtype != np.float32 or images.ndim != 4 or images.shape[1:] != (3, 32, 32)
            or images.shape[0] < 1 or not np.isfinite(images).all()
            or images.min() < 0 or images.max() > 1):
        raise ValueError('模型输入须为[batch,3,32,32]、0～1的float32')
    return images


def _conv(x, weight, bias, stride):
    windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(2, 3))
    patches = windows[:, :, ::stride, ::stride]
    n, channels, height, width, _, _ = patches.shape
    columns = patches.transpose(0, 2, 3, 1, 4, 5).reshape(n*height*width, channels*9)
    result = (columns @ weight.reshape(weight.shape[0], -1).T + bias).reshape(n, height, width, -1)
    return result.transpose(0, 3, 1, 2), (x.shape, columns, height, width, stride)


def _conv_backward(gradient, weight, cache):
    shape, columns, height, width, stride = cache
    n, channels, _, _ = shape
    flat = gradient.transpose(0, 2, 3, 1).reshape(-1, weight.shape[0])
    dw = (flat.T @ columns).reshape(weight.shape)
    db = flat.sum(axis=0)
    dc = (flat @ weight.reshape(weight.shape[0], -1)).reshape(n, height, width, channels, 3, 3)
    dx = np.zeros(shape, np.float32)
    for row in range(3):
        for col in range(3):
            dx[:, :, row:row+height*stride:stride, col:col+width*stride:stride] += dc[..., row, col].transpose(0, 3, 1, 2)
    return dx, dw, db


def probabilities(logits):
    logits = np.asarray(logits, dtype=np.float32)
    shifted = logits-logits.max(axis=1, keepdims=True)
    result = np.exp(shifted)
    return result / result.sum(axis=1, keepdims=True)


@dataclass
class TinyIconClassifier:
    parameters: dict
    architecture: str = ARCHITECTURE

    @classmethod
    def initialize(cls, classes, *, seed=0, architecture=ARCHITECTURE):
        if type(classes) is not int or not 2 <= classes <= 32:
            raise ValueError('分类模型须有2～32类')
        random = np.random.default_rng(seed)
        def weight(shape, fan_in):
            return (random.normal(size=shape)*math.sqrt(2/fan_in)).astype(np.float32)
        if architecture == ARCHITECTURE:
            params = dict(w1=weight((8, 3, 3, 3), 27), b1=np.zeros(8, np.float32),
                          w2=weight((12, 8, 3, 3), 72), b2=np.zeros(12, np.float32),
                          w3=weight((classes, 108), 108), b3=np.zeros(classes, np.float32))
        elif architecture == LINEAR_ARCHITECTURE:
            params = dict(w3=weight((classes, 192), 192), b3=np.zeros(classes, np.float32))
        else:
            raise ValueError('未知的图标网络结构')
        return cls(params, architecture)

    @property
    def parameter_count(self):
        return sum(int(value.size) for value in self.parameters.values())

    def forward(self, images, *, training=False):
        images = _check_input(images)
        p = self.parameters
        if self.architecture == LINEAR_ARCHITECTURE:
            features = images.reshape(len(images), 3, 8, 4, 8, 4).mean(axis=(3, 5)).reshape(len(images), -1)
            cache = features
        else:
            first, c1 = _conv(images, p['w1'], p['b1'], 2)
            relu1 = np.maximum(first, 0)
            pooled = relu1.reshape(len(images), 8, 5, 3, 5, 3).mean(axis=(3, 5))
            second, c2 = _conv(pooled, p['w2'], p['b2'], 1)
            features = np.maximum(second, 0).reshape(len(images), -1)
            cache = (first, c1, second, c2, features)
        logits = features @ p['w3'].T + p['b3']
        return (logits, cache) if training else logits

    def loss_and_gradients(self, images, labels, *, weight_decay=1e-4):
        labels = np.asarray(labels)
        if (labels.shape != (len(images),) or labels.dtype.kind not in 'iu'
                or labels.min() < 0 or labels.max() >= len(self.parameters['b3'])):
            raise ValueError('类别索引与样本不一致')
        logits, cache = self.forward(images, training=True)
        probs = probabilities(logits)
        loss = -np.log(np.maximum(probs[np.arange(len(labels)), labels], 1e-8)).mean()
        delta = probs.copy()
        delta[np.arange(len(labels)), labels] -= 1
        delta /= len(labels)
        features = cache if self.architecture == LINEAR_ARCHITECTURE else cache[-1]
        gradients = dict(w3=delta.T@features, b3=delta.sum(axis=0))
        if self.architecture == ARCHITECTURE:
            first, c1, second, c2, _ = cache
            dsecond = (delta@self.parameters['w3']).reshape(second.shape)*(second > 0)
            dpool, gradients['w2'], gradients['b2'] = _conv_backward(dsecond, self.parameters['w2'], c2)
            dfirst = np.repeat(np.repeat(dpool, 3, axis=2), 3, axis=3)/9.
            dfirst *= first > 0
            _, gradients['w1'], gradients['b1'] = _conv_backward(dfirst, self.parameters['w1'], c1)
        for key, value in self.parameters.items():
            if key.startswith('w'):
                loss += .5*weight_decay*float((value*value).sum())
                gradients[key] += weight_decay*value
        return float(loss), gradients


def train_classifier(images, labels, *, classes, architecture=ARCHITECTURE, seed=0,
                     epochs=30, batch_size=16, learning_rate=.005, max_seconds=60., clock=time.perf_counter):
    """固定种子和预算；不自动GPU、不下载、不扩训练集。"""
    images = _check_input(images)
    if (type(epochs) is not int or not 1 <= epochs <= 200 or type(batch_size) is not int
            or not 1 <= batch_size <= 64 or not 0 < learning_rate <= .1
            or not math.isfinite(max_seconds) or not 0 < max_seconds <= 600
            or len(images) > 5000):
        raise ValueError('训练配置超出小模型离线预算')
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != (len(images),) or set(labels.tolist()) != set(range(classes)):
        raise ValueError('训练集必须覆盖全部类别且索引连续')
    model = TinyIconClassifier.initialize(classes, seed=seed, architecture=architecture)
    random = np.random.default_rng(seed)
    first = {key: np.zeros_like(value) for key, value in model.parameters.items()}
    second = {key: np.zeros_like(value) for key, value in model.parameters.items()}
    step, history = 0, []
    started = clock()
    stopped = False
    for epoch in range(epochs):
        order = random.permutation(len(images))
        losses = []
        for offset in range(0, len(order), batch_size):
            if clock()-started >= max_seconds:
                stopped = True
                break
            chosen = order[offset:offset+batch_size]
            loss, gradients = model.loss_and_gradients(images[chosen], labels[chosen])
            if not math.isfinite(loss) or any(not np.isfinite(g).all() for g in gradients.values()):
                raise ValueError('训练产生非有限数值，候选模型不可用')
            step += 1
            for key, gradient in gradients.items():
                first[key] = .9*first[key]+.1*gradient
                second[key] = .999*second[key]+.001*gradient*gradient
                model.parameters[key] -= learning_rate*(first[key]/(1-.9**step))/(np.sqrt(second[key]/(1-.999**step))+1e-8)
            losses.append(loss)
        history.append(dict(epoch=epoch+1, completed=not stopped,
                            mean_loss=float(np.mean(losses)) if losses else None))
        if stopped:
            break
    return model, dict(architecture=architecture, seed=seed, epochs_requested=epochs, history=history,
                       steps=step, elapsed_seconds=clock()-started, budget_exhausted=stopped,
                       parameter_count=model.parameter_count,
                       weights_bytes=sum(p.nbytes for p in model.parameters.values()),
                       production_enabled=False)


def to_openvino(model):
    """用公开算子从本项目权重构建IR；OpenVINO只在显式导出时载入。"""
    import openvino as ov
    from openvino import opset13 as ops
    p = model.parameters
    node = ops.parameter([1, 3, 32, 32], np.float32, name='image')
    value = node
    if model.architecture == ARCHITECTURE:
        for index, stride in ((1, 2), (2, 1)):
            value = ops.convolution(value, ops.constant(p[f'w{index}']), [stride, stride], [0, 0], [0, 0], [1, 1])
            value = ops.relu(ops.add(value, ops.constant(p[f'b{index}'].reshape(1, -1, 1, 1))))
            if index == 1:
                value = ops.avg_pool(value, [3, 3], [0, 0], [0, 0], [3, 3], True, 'floor', 'explicit')
    else:
        value = ops.avg_pool(value, [4, 4], [0, 0], [0, 0], [4, 4], True, 'floor', 'explicit')
    value = ops.reshape(value, ops.constant(np.array([1, -1], np.int64)), False)
    value = ops.add(ops.matmul(value, ops.constant(p['w3']), False, True), ops.constant(p['b3']))
    value.output(0).get_tensor().set_names({'logits'})
    node.output(0).get_tensor().set_names({'image'})
    return ov.Model([value], [node], name=model.architecture)
