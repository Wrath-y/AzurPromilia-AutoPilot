"""schema 1 本地模型清单校验；仅使用标准库，不导入模型运行时。"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_MANIFEST_BYTES = 1_048_576
MAX_ARTIFACTS = 32
MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024
MAX_CLASSES = 4096
_VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?\Z")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_ROLES = {"model", "weights", "classes", "vocabulary", "config", "foreground_mask"}
_RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    f"{name}{number}" for name in ("COM", "LPT") for number in "123456789¹²³"
}


class ManifestError(ValueError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ManifestError(message)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    seen: set[str] = set()
    for key, value in pairs:
        folded = key.casefold()
        _require(folded not in seen, f"JSON 键重复（忽略大小写）：{key}")
        seen.add(folded)
        result[key] = value
    return result


def _json(raw: bytes) -> Any:
    try:
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=_object)
        _finite_json(result)
        return result
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ManifestError(f"清单 JSON 无效：{exc}") from exc


def _finite_json(value: Any, depth: int = 0) -> None:
    _require(depth <= 24, "JSON 嵌套过深")
    if isinstance(value, dict):
        for item in value.values():
            _finite_json(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _finite_json(item, depth + 1)
    elif type(value) is float:
        _require(math.isfinite(value), "JSON 不允许 NaN / Infinity")
    elif type(value) is int:
        _require(abs(value) <= 2**53 - 1, "JSON 整数超出安全精度")


def _no_links(path: Path) -> None:
    """逐级检查 reparse point，覆盖 Windows 符号链接和目录 junction。"""
    for candidate in (*reversed(path.parents), path):
        info = candidate.lstat()
        _require(not stat.S_ISLNK(info.st_mode), f"不允许符号链接：{candidate}")
        _require(not (getattr(info, "st_file_attributes", 0) & 0x400),
                 f"不允许 reparse point / junction：{candidate}")


def _relative(value: Any) -> str:
    _require(isinstance(value, str) and 0 < len(value) <= 240, "artifact.path 长度无效")
    _require(value == unicodedata.normalize("NFC", value), "路径必须使用 NFC 字符")
    _require(not any(ord(c) < 32 or c in '\\:*?"<>|' for c in value), "路径含非法字符")
    parts = value.split("/")
    for part in parts:
        _require(part not in ("", ".", "..") and part == part.strip()
                 and not part.endswith("."), "路径必须为规范的相对 POSIX 路径")
        _require(part.split(".")[0].upper() not in _RESERVED, "路径使用保留设备名")
    return value


def _local(root: Path, relative: str) -> Path:
    path = root.joinpath(*relative.split("/"))
    _no_links(path)
    _require(path.resolve().is_relative_to(root.resolve()), "artifact 路径逃逸")
    _require(stat.S_ISREG(path.stat().st_mode), "artifact 必须为普通文件")
    return path


def _read(path: Path, limit: int) -> bytes:
    _no_links(path)
    _require(stat.S_ISREG(path.stat().st_mode), "必须为普通文件")
    _require(path.stat().st_size <= limit, "文件超过大小限制")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    _require(len(data) <= limit, "文件超过大小限制")
    return data


def _tensor(value: Any, *, image: bool = False) -> None:
    keys = {"name", "shape", "dtype"} | ({"layout", "color", "preprocessing"} if image else set())
    _require(isinstance(value, dict) and set(value) == keys, "张量字段无效")
    _require(isinstance(value["name"], str) and bool(_IDENTIFIER.fullmatch(value["name"])), "张量名称无效")
    shape = value["shape"]
    _require(isinstance(shape, list) and 1 <= len(shape) <= 6, "张量 shape 无效")
    _require(all(type(n) is int and 0 < n <= 65536 for n in shape), "只支持有限正整数静态 shape")
    _require(math.prod(shape) <= 16_777_216, "张量元素过多")
    _require(value["dtype"] in ("float32", "float16", "uint8", "int32", "int64"), "dtype 无效")
    if image:
        _require(value["layout"] in ("NCHW", "NHWC"), "layout 无效")
        _require(value["color"] in ("RGB", "BGR", "GRAY"), "color 无效")
        _require(isinstance(value["preprocessing"], str)
                 and bool(_IDENTIFIER.fullmatch(value["preprocessing"])), "preprocessing 标识无效")


@dataclass(frozen=True)
class ValidatedModel:
    document: dict[str, Any]
    root: Path
    digest: str
    _artifacts: dict[str, str] = field(repr=False)

    def artifact(self, role: str) -> Path:
        """返回本地文件路径；缺失角色抛 KeyError。"""
        return _local(self.root, self._artifacts[role])


def load_manifest(path: str | Path, verify: bool = True) -> ValidatedModel:
    """verify=False 仍校验结构、路径与文件大小，仅跳过哈希及外部类别表内容。"""
    try:
        manifest_path = Path(os.path.abspath(path))
        raw = _read(manifest_path, MAX_MANIFEST_BYTES)
        document = _json(raw)
        required = {"schema", "model_id", "version", "task", "adapter", "artifacts",
                    "input", "outputs", "classes", "provenance", "evaluation"}
        _require(isinstance(document, dict) and set(document) == required, "清单字段不符合 schema 1")
        _require(type(document["schema"]) is int and document["schema"] == 1, "不支持的 schema")
        _require(isinstance(document["model_id"], str)
                 and bool(_IDENTIFIER.fullmatch(document["model_id"])), "model_id 无效")
        _require(isinstance(document["version"], str) and len(document["version"]) <= 128
                 and bool(_VERSION.fullmatch(document["version"])), "version 必须为语义版本号")
        _require(document["task"] in ("classification", "detection", "ocr", "matching"), "未知 task")
        _require((document["adapter"], document["task"]) in (
            ("icon_classifier", "classification"), ("legacy_ocr", "ocr")), "adapter 与 task 不兼容")
        _require(isinstance(document["provenance"], dict), "provenance 必须为对象")
        evaluation = document["evaluation"]
        _require(isinstance(evaluation, dict) and evaluation.get("status") in ("development", "unvalidated"),
                 "evaluation.status 必须为 development 或 unvalidated")
        _tensor(document["input"], image=True)
        outputs = document["outputs"]
        _require(isinstance(outputs, list) and 1 <= len(outputs) <= 16, "outputs 数量无效")
        for output in outputs:
            _tensor(output)
        _require(len({o["name"].casefold() for o in outputs}) == len(outputs), "输出名称重复")
        classes = document["classes"]
        _require(isinstance(classes, list) and len(classes) <= MAX_CLASSES, "classes 数量无效")
        _require(all(isinstance(c, str) and 0 < len(c) <= 256 and c == c.strip()
                     and c == unicodedata.normalize("NFC", c) and not any(ord(ch) < 32 for ch in c)
                     for c in classes), "classes 必须为非空规范字符串")
        _require(len({c.casefold() for c in classes}) == len(classes), "classes 重复")
        if document["adapter"] == "icon_classifier":
            _require(document["input"] == {"name": "image", "shape": [1, 3, 32, 32],
                     "dtype": "float32", "layout": "NCHW", "color": "RGB", "preprocessing": "icon-letterbox-v1"},
                     "icon_classifier 输入契约不匹配")
            _require(bool(classes) and outputs == [{"name": "logits", "shape": [1, len(classes)], "dtype": "float32"}],
                     "logits shape 必须匹配有序 classes")
        entries = document["artifacts"]
        _require(isinstance(entries, list) and len(entries) <= MAX_ARTIFACTS, "artifact 数量超限")
        root = manifest_path.parent
        roles: dict[str, str] = {}
        spellings: dict[str, str] = {}
        paths: set[str] = {manifest_path.name.casefold()}
        total = 0
        for entry in entries:
            _require(isinstance(entry, dict) and set(entry) == {"path", "role", "sha256", "bytes"}, "artifact 字段无效")
            role = entry["role"]
            _require(isinstance(role, str) and role in _ROLES and role not in roles, "artifact role 无效或重复")
            relative = _relative(entry["path"])
            _require(relative.casefold() not in paths, "artifact 路径重复（忽略大小写）")
            paths.add(relative.casefold())
            components = relative.split("/")
            for index in range(1, len(components) + 1):
                prefix = "/".join(components[:index])
                key = prefix.casefold()
                _require(key not in spellings or spellings[key] == prefix, "路径组件大小写不一致")
                spellings[key] = prefix
            size = entry["bytes"]
            _require(type(size) is int and 0 < size <= MAX_ARTIFACT_BYTES, "artifact 大小无效")
            total += size
            _require(total <= MAX_TOTAL_BYTES, "artifact 总大小超限")
            digest = entry["sha256"]
            _require(isinstance(digest, str) and bool(re.fullmatch(r"[0-9a-f]{64}", digest)), "sha256 必须为小写十六进制")
            artifact = _local(root, relative)
            _require(artifact.stat().st_size == size, f"artifact 大小不符：{relative}")
            if verify:
                hasher = hashlib.sha256()
                count = 0
                with artifact.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        count += len(chunk)
                        _require(count <= size, "artifact 在校验时变大")
                        hasher.update(chunk)
                _require(count == size and hasher.hexdigest() == digest, f"artifact SHA-256 不符：{relative}")
                if role == "classes":
                    _require(_json(_read(artifact, MAX_MANIFEST_BYTES)) == classes, "外部 classes 与清单顺序不一致")
            roles[role] = relative
        if "model" in roles:
            suffix = Path(roles["model"]).suffix.lower()
            _require(suffix in (".onnx", ".xml"), "仅支持本地 ONNX 或 OpenVINO IR")
            if suffix == ".xml":
                _require("weights" in roles and Path(roles["weights"]).suffix.lower() == ".bin", "IR 缺少 .bin weights")
            else:
                _require("weights" not in roles, "ONNX 清单不支持外部 weights")
        else:
            _require(document["adapter"] == "legacy_ocr" and not roles, "缺少 model artifact")
        return ValidatedModel(document, root, hashlib.sha256(raw).hexdigest(), roles)
    except ManifestError:
        raise
    except (OSError, TypeError, OverflowError, RecursionError) as exc:
        raise ManifestError(f"无法读取模型清单：{exc}") from exc
