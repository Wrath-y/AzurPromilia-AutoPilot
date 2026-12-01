"""离线实验输出与模型导出；只创建新目录，不覆盖运行数据。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def new_output(path):
    path = Path(path).absolute()
    for parent in (path, *path.parents):
        if parent.is_symlink() or getattr(parent, 'is_junction', lambda: False)():
            raise ValueError('输出不能经过符号链接或目录联接')
    for directory in ('configs', 'checkpoints', 'special_kibo_outputs', 'logs', 'cache', '.venv'):
        if path.resolve().is_relative_to(ROOT/directory):
            raise ValueError('实验输出不能写入用户运行数据或现有环境')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(exist_ok=False)
    return path


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def save_weights(directory, model):
    path = Path(directory)/'training-weights.json'
    write_json(path, dict(schema=1, architecture=model.architecture,
                          parameters={key: value.tolist() for key, value in model.parameters.items()}))
    return path


def load_weights(path):
    import numpy as np
    from src.perception.tiny_model import ARCHITECTURE, LINEAR_ARCHITECTURE, TinyIconClassifier
    path = Path(path)
    if path.stat().st_size > 8*1024*1024:
        raise ValueError('权重JSON超过8MiB上限')
    document = json.loads(path.read_text(encoding='utf-8'))
    architecture = document.get('architecture')
    if document.get('schema') != 1 or architecture not in (ARCHITECTURE, LINEAR_ARCHITECTURE):
        raise ValueError('未知权重格式')
    raw = document.get('parameters', {})
    if not isinstance(raw, dict) or not isinstance(raw.get('b3'), list):
        raise ValueError('缺少类别权重')
    reference = TinyIconClassifier.initialize(len(raw['b3']), architecture=architecture)
    if set(raw) != set(reference.parameters):
        raise ValueError('权重键集合与网络不一致')
    params = {}
    for key, expected in reference.parameters.items():
        value = np.asarray(raw[key], dtype=np.float32)
        if value.shape != expected.shape or not np.isfinite(value).all():
            raise ValueError(f'权重{key}尺寸或数值无效')
        params[key] = value
    return TinyIconClassifier(params, architecture)


def export_model(directory, model, classes, *, model_id, provenance, evaluation, foreground_mask=None):
    """导出到调用方已创建的新目录；不自动转换外部权重。"""
    import openvino as ov
    from src.perception.tiny_model import to_openvino
    directory = Path(directory)
    if (not re.fullmatch(r'[a-z0-9][a-z0-9_.-]{0,63}', model_id)
            or not isinstance(classes, list) or len(classes) != len(set(classes))
            or any(not isinstance(label, str) or not label for label in classes)
            or len(classes) != len(model.parameters['b3'])):
        raise ValueError('模型身份或类别顺序无效')
    xml = directory/'model.xml'
    binary = directory/'model.bin'
    if xml.exists() or binary.exists():
        raise FileExistsError('模型输出已存在')
    ov.save_model(to_openvino(model), xml, compress_to_fp16=False)
    manifest = dict(schema=1, model_id=model_id, version='1.0.0', task='classification',
                    adapter='icon_classifier',
                    artifacts=[dict(path=path.name, role=role, bytes=path.stat().st_size,
                                    sha256=sha256(path)) for path, role in ((xml, 'model'), (binary, 'weights'))],
                    input=dict(name='image', shape=[1, 3, 32, 32], dtype='float32', layout='NCHW',
                               color='RGB', preprocessing='icon-letterbox-v1'),
                    outputs=[dict(name='logits', shape=[1, len(classes)], dtype='float32')],
                    classes=classes,
                    provenance={**provenance, 'architecture': model.architecture,
                                'preprocessing': dict(version='icon-letterbox-v1', padding_value=0,
                                    normalization='divide_255', interpolation='area_down_linear_up')},
                    evaluation={**evaluation, 'production_enabled': False})
    if foreground_mask is not None:
        import cv2
        import numpy as np
        mask = np.asarray(foreground_mask)
        if (mask.dtype != np.uint8 or mask.ndim != 2 or not mask.any()
                or not np.isin(mask, (0, 255)).all() or max(mask.shape) > 128):
            raise ValueError('只导出已审核且不超过128px的二值前景掩膜')
        ok, encoded = cv2.imencode('.png', mask)
        if not ok:
            raise ValueError('前景掩膜编码失败')
        mask_path = directory/'foreground-mask.png'
        with mask_path.open('xb') as output:
            output.write(encoded.tobytes())
        digest = sha256(mask_path)
        manifest['artifacts'].append(dict(path=mask_path.name, role='foreground_mask',
                                          bytes=mask_path.stat().st_size, sha256=digest))
        manifest['provenance']['foreground_mask'] = dict(mode='candidate_foreground_v1', sha256=digest,
                                                        size=list(mask.shape[::-1]))
    path = directory/'manifest.json'
    write_json(path, manifest)
    from src.inference.manifest import load_manifest
    load_manifest(path, verify=True)
    return path
