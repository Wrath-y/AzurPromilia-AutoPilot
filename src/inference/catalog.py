"""只检查发行包元数据，不探测设备、不导入任何计算后端。"""
from __future__ import annotations

from importlib import metadata
from typing import Callable


def inspect_catalog(version_reader: Callable[[str], str] | None = None) -> list[dict]:
    """available 只表示已实装且依赖元数据齐全，设备可用性需显式初始化。"""
    read_version = version_reader or metadata.version
    definitions = (
        ("openvino_cpu", "icon_classifier", "CPU", True, ("openvino", "numpy")),
        ("openvino_gpu", "icon_classifier", "GPU", True, ("openvino", "numpy")),
        ("ort_cuda", "icon_classifier", "CUDA", True, ("onnxruntime-gpu", "numpy")),
        ("ort_directml", "icon_classifier", "DML", True, ("onnxruntime-directml", "numpy")),
        ("legacy_ocr", "legacy_ocr", None, True, ("onnxocr-ppocrv5", "openvino", "numpy")),
        ("loftr", "matching", None, False, ("torch", "kornia")),
    )
    versions: dict[str, str | None] = {}
    result = []
    for key, adapter, device, implemented, dependencies in definitions:
        for dependency in dependencies:
            if dependency not in versions:
                try:
                    versions[dependency] = read_version(dependency)
                except metadata.PackageNotFoundError:
                    versions[dependency] = None
        missing = [dep for dep in dependencies if versions[dep] is None]
        result.append({
            "id": key, "adapter": adapter, "requested_device": device,
            "implemented": implemented, "available": implemented and not missing,
            "dependencies": {dep: versions[dep] for dep in dependencies},
            "missing_dependencies": missing, "device_verified": False,
            "reason": "not_implemented" if not implemented else "missing_dependencies" if missing else "initialization_required",
        })
    return result
