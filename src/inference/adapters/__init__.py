"""适配器类可安全导入；计算库和旧 OCR 只在显式初始化时加载。"""
from .legacy_ocr import LegacyOcrAdapter
from .onnxruntime import OnnxRuntimeModel
from .openvino import OpenVINOModel

__all__ = ["LegacyOcrAdapter", "OnnxRuntimeModel", "OpenVINOModel"]
