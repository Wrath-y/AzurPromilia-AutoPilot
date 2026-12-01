"""显式离线后端选择；CPU默认OpenVINO，不自动安装或热切换。"""
from __future__ import annotations


def create_model(path, *, backend='openvino', device='CPU', allow_cpu_fallback=False):
    if backend == 'openvino':
        from .adapters.openvino import OpenVINOModel
        return OpenVINOModel(path, device=device, allow_cpu_fallback=allow_cpu_fallback)
    if backend not in ('ort_cuda', 'ort_directml'):
        raise ValueError('未知模型后端')
    if allow_cpu_fallback:
        raise ValueError('ORT试验为严格显式后端；需要CPU请另选OpenVINO，不静默混用')
    from .adapters.onnxruntime import OnnxRuntimeModel
    selected = 'CUDA' if backend == 'ort_cuda' else 'DML'
    if device not in ('CPU', selected):
        raise ValueError('device与所选ORT后端不一致')
    return OnnxRuntimeModel(path, device=selected)
