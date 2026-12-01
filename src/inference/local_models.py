"""独立的本地蛋模型管理；只读查询不导入计算后端，也不创建用户目录。"""
from __future__ import annotations

import copy
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import stat

from src.perception.selection import EXISTING, POLICY, selection
from .manifest import MAX_MANIFEST_BYTES, ManifestError, ValidatedModel, load_manifest

MAX_MODELS = 32
MAX_DIRECTORY_ENTRIES = 4096
MAX_INSTALL_BYTES = 512 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024
_CLASSES = ["egg", "other_icon", "background"]
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    f"{prefix}{number}" for prefix in ("COM", "LPT") for number in "123456789"
}
_PROTECTED = {"configs", "logs", "checkpoints", "special_kibo_outputs", "cache"}


class ModelSelectionError(ValueError):
    """可直接展示的无绝对路径错误；reason 是稳定的机器可读原因。"""

    def __init__(self, message: str, *, reason: str = "invalid_model"):
        super().__init__(message)
        self.reason = reason


def _require(condition: bool, message: str, reason: str) -> None:
    if not condition:
        raise ModelSelectionError(message, reason=reason)


def _identifier(value) -> str:
    _require(isinstance(value, str) and bool(_ID.fullmatch(value))
             and not value.endswith(".") and ".." not in value
             and value.split(".")[0].upper() not in _RESERVED,
             "模型标识必须是规范的单个本地目录名", "invalid_model_id")
    return value


def _absolute(value) -> Path:
    try:
        path = Path(value)
        _require(".." not in path.parts, "路径不允许包含父目录跳转", "unsafe_path")
        return Path(os.path.abspath(path))
    except (OSError, TypeError, ValueError) as exc:
        if isinstance(exc, ModelSelectionError):
            raise
        raise ModelSelectionError("本地路径无效", reason="unsafe_path") from None


def _no_links(path: Path):
    """lstat 覆盖所有祖先，拒绝符号链接及 Windows junction/reparse point。"""
    info = None
    for component in (*reversed(path.parents), path):
        info = component.lstat()
        _require(not stat.S_ISLNK(info.st_mode)
                 and not (getattr(info, "st_file_attributes", 0) & 0x400),
                 "本地模型路径不允许链接或 junction", "unsafe_path")
    return info


def _names(directory: Path) -> dict[str, list[str]]:
    _require(stat.S_ISDIR(_no_links(directory).st_mode), "模型父路径必须为目录", "unsafe_path")
    names: dict[str, list[str]] = {}
    with os.scandir(directory) as entries:
        for count, entry in enumerate(entries, 1):
            _require(count <= MAX_DIRECTORY_ENTRIES, "模型目录条目过多", "directory_limit")
            names.setdefault(entry.name.casefold(), []).append(entry.name)
    return names


def _child(directory: Path, name: str, names: dict | None = None) -> Path | None:
    matches = (names if names is not None else _names(directory)).get(name.casefold(), [])
    _require(len(matches) <= 1 and (not matches or matches[0] == name),
             "本地模型路径有大小写冲突或拼写不一致", "case_collision")
    return directory / name if matches else None


def _mkdir(path: Path) -> None:
    """仅安装入口使用；逐级检查既有父目录，不跟随链接创建目录。"""
    for directory in (*reversed(path.parents), path):
        if directory == directory.parent:
            _no_links(directory)
            continue
        if _child(directory.parent, directory.name) is None:
            directory.mkdir()  # 不使用 exist_ok；并发出现的同名目录也拒绝复用。
        _require(stat.S_ISDIR(_no_links(directory).st_mode), "安装父路径必须为目录", "unsafe_path")


def _store(data_root, *, create: bool = False) -> Path | None:
    root = _absolute(data_root)
    if create:
        _require(not any(part.rstrip(" .").casefold() in _PROTECTED for part in root.parts),
                 "不能将模型安装到配置、日志或其他受保护数据目录", "protected_destination")
        _mkdir(root)
    else:
        try:
            _require(stat.S_ISDIR(_no_links(root).st_mode), "数据根路径必须为目录", "unsafe_path")
        except FileNotFoundError:
            return None
    for name in ("models", "perception"):
        child = _child(root, name)
        if child is None:
            if not create:
                return None
            child = root / name
            child.mkdir()
        _require(stat.S_ISDIR(_no_links(child).st_mode), "本地模型库必须为目录", "unsafe_path")
        root = child
    return root


def _asset_paths(model: ValidatedModel, manifest: Path) -> None:
    """只检查清单声明的路径；同时拒绝磁盘上未声明的大小写别名。"""
    indexes: dict[Path, dict] = {}
    for relative in (manifest.name, *(entry["path"] for entry in model.document["artifacts"])):
        parent = model.root
        for component in relative.split("/"):
            if parent not in indexes:
                indexes[parent] = _names(parent)
            child = _child(parent, component, indexes[parent])
            _require(child is not None, "清单声明的本地文件不存在", "missing_artifact")
            _no_links(child)
            parent = child


def _contract(model: ValidatedModel) -> None:
    document = model.document
    _require(document["adapter"] == "icon_classifier" and document["task"] == "classification",
             "蛋模型只支持 32×32 RGB icon_classifier", "incompatible_model")
    _require(document["classes"] == _CLASSES,
             "蛋模型有序类别必须为 egg、other_icon、background", "incompatible_classes")
    mask = next((entry for entry in document["artifacts"] if entry["role"] == "foreground_mask"), None)
    declaration = document["provenance"].get("foreground_mask")
    _require(mask is not None, "蛋模型必须声明 foreground_mask 资源", "missing_foreground_mask")
    _require(isinstance(declaration, dict)
             and declaration.get("mode") == "candidate_foreground_v1"
             and declaration.get("sha256") == mask["sha256"],
             "前景掩膜声明及 SHA-256 必须与资源一致", "invalid_mask_metadata")
    size = declaration.get("size")
    _require(isinstance(size, list) and len(size) == 2
             and all(type(value) is int and 0 < value <= 128 for value in size),
             "前景掩膜必须声明不超过 128×128 的整数尺寸", "invalid_mask_metadata")


def _load(path: Path, *, verify: bool) -> ValidatedModel:
    try:
        model = load_manifest(path, verify=verify)
        _asset_paths(model, path)
        _contract(model)
        return model
    except ManifestError:
        # 原始 loader 的异常可能包含绝对路径；列表与选择错误不传播该路径。
        raise ModelSelectionError("模型清单或资源的结构、大小、路径或哈希校验失败",
                                  reason="invalid_manifest") from None


def _dependency_reason() -> str:
    """只读发行包元数据；测试可替换 metadata.version，不探测设备。"""
    for name in ("openvino", "numpy"):
        try:
            value = metadata.version(name)
            if not isinstance(value, str) or not value.strip():
                return "missing_dependencies"
        except metadata.PackageNotFoundError:
            return "missing_dependencies"
        except (OSError, ValueError):
            return "invalid_dependency_metadata"
    return ""


def _identity(reference: str, model: ValidatedModel) -> dict:
    document = model.document
    return {
        "id": reference, "model_id": document["model_id"], "version": document["version"],
        "manifest_sha256": model.digest, "task": document["task"], "adapter": document["adapter"],
        "classes": list(document["classes"]), "artifacts": copy.deepcopy(document["artifacts"]),
        "development": True, "backend": "openvino", "device": "CPU", "policy_version": POLICY["version"],
    }


def _row(reference: str, model: ValidatedModel | None, reason: str = "") -> dict:
    document = model.document if model is not None else {}
    model_id, version = document.get("model_id"), document.get("version")
    return {
        "id": reference, "label": f"开发试用 · {model_id or reference} {version or ''}（未作生产验证）",
        "model_id": model_id, "version": version, "manifest_sha256": model.digest if model else None,
        "usable": model is not None and not reason, "reason": reason or "development_only",
        "development": True, "backend": "openvino", "device": "CPU", "policy_version": POLICY["version"],
    }


def list_models(data_root) -> list[dict]:
    """只枚举 models/perception/<id>/manifest.json，最多验证并返回 32 项。

    不递归查找模型，不创建目录；usable 仅表示清单及依赖元数据齐全，
    不代表设备已初始化、模型已获生产批准或其识别准确率已被验证。
    """
    try:
        store = _store(data_root)
        if store is None:
            return []
        names = _names(store)
        rows = []
        dependency_reason = None
        for reference in sorted((name for group in names.values() for name in group), key=lambda n: (n.casefold(), n)):
            if len(rows) >= MAX_MODELS:
                break
            try:
                _identifier(reference)
            except ModelSelectionError:
                continue
            directory = store / reference
            info = directory.lstat()
            if not (stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & 0x400):
                continue
            model = None
            try:
                _child(store, reference, names)
                _no_links(directory)
                path = _child(directory, "manifest.json")
                if path is None:
                    continue
                model = _load(path, verify=True)
                if dependency_reason is None:
                    dependency_reason = _dependency_reason()
                reason = dependency_reason
            except ModelSelectionError as exc:
                reason = exc.reason
            except OSError:
                reason = "unreadable_model"
            rows.append(_row(reference, model, reason))
        return rows
    except OSError:
        raise ModelSelectionError("无法读取本地模型目录", reason="unreadable_model_store") from None


def _fingerprint(mode: str, reference: str, model: ValidatedModel | None, policy: dict) -> str:
    value = {
        "mode": mode, "model_ref": reference, "manifest_sha256": model.digest if model else None,
        "artifacts": sorted(model.document["artifacts"], key=lambda entry: entry["path"]) if model else [],
        "policy": policy,
    }
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def resolve_selection(data_root, config, *, verify: bool = True) -> dict:
    """显式解析一次，调用者在启动时缓存；循环内不应反复校验文件。

    model_path 是供模型适配器使用的绝对清单路径，只在此显式详情接口返回。
    verify=False 只跳过资源内容哈希，不跳过结构、大小、路径、掩膜声明或依赖检查。
    existing 忽略之前保留的模型标识，不访问模型目录或依赖元数据。
    """
    try:
        mode, reference = selection(config)
    except (ValueError, TypeError, AttributeError):
        raise ModelSelectionError("发现识别方式或模型配置无效", reason="invalid_selection") from None
    policy = copy.deepcopy(POLICY)
    model = None
    path = None
    if mode == EXISTING:
        reference = ""
    else:
        _identifier(reference)
        _require(type(verify) is bool, "verify 必须为布尔值", "invalid_selection")
        try:
            store = _store(data_root)
            _require(store is not None, "尚未安装所选本地蛋模型", "missing_model")
            directory = _child(store, reference)
            _require(directory is not None, "所选本地蛋模型不存在", "missing_model")
            _require(stat.S_ISDIR(_no_links(directory).st_mode), "模型标识必须对应目录", "unsafe_path")
            path = _child(directory, "manifest.json")
            _require(path is not None, "所选本地蛋模型缺少 manifest.json", "missing_model")
            model = _load(path, verify=verify)
            reason = _dependency_reason()
            _require(not reason, "OpenVINO CPU 试用所需的 openvino / numpy 发行包元数据不完整", reason)
        except OSError:
            raise ModelSelectionError("无法读取所选本地蛋模型", reason="unreadable_model") from None
    return {
        "mode": mode, "model_ref": reference, "fingerprint": _fingerprint(mode, reference, model, policy),
        "model_path": str(path) if path else None,
        "model_identity": _identity(reference, model) if model else None, "policy": policy,
    }


def _stamp(info) -> tuple:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _same_opened_file(before, opened) -> bool:
    # Windows 的路径 stat 与句柄 fstat 对 ctime 的语义可能不同，不能跨来源比较。
    if (before.st_size, before.st_mtime_ns) != (opened.st_size, opened.st_mtime_ns):
        return False
    if os.name != "nt":
        return (before.st_dev, before.st_ino) == (opened.st_dev, opened.st_ino)
    return True  # 路径前后身份检查和内容 SHA-256 校验仍分别执行。


def _manifest_bytes(path: Path, digest: str) -> bytes:
    before = _no_links(path)
    with path.open("rb") as stream:
        _require(_same_opened_file(before, os.fstat(stream.fileno())),
                 "源清单在打开时发生变化", "source_changed")
        raw = stream.read(MAX_MANIFEST_BYTES + 1)
    _require(len(raw) <= MAX_MANIFEST_BYTES and hashlib.sha256(raw).hexdigest() == digest
             and _stamp(_no_links(path)) == _stamp(before),
             "源清单在读取时发生变化", "source_changed")
    return raw


def _copy_asset(source: Path, target: Path, entry: dict) -> None:
    _mkdir(target.parent)
    before = _no_links(source)
    digest = hashlib.sha256()
    count = 0
    with source.open("rb") as reader, target.open("xb") as writer:
        _require(_same_opened_file(before, os.fstat(reader.fileno())),
                 "源资源在打开时发生变化", "source_changed")
        while chunk := reader.read(min(_CHUNK_BYTES, entry["bytes"] - count + 1)):
            count += len(chunk)
            _require(count <= entry["bytes"], "源资源在复制时增大", "source_changed")
            digest.update(chunk)
            writer.write(chunk)
    _require(count == entry["bytes"] and digest.hexdigest() == entry["sha256"]
             and _stamp(_no_links(source)) == _stamp(before),
             "源资源在复制时发生变化或哈希不符", "source_changed")
    _no_links(target)


def install_model(source_manifest, data_root, *, artifact_id: str | None = None) -> dict:
    """显式安装已验证的本地清单；只新建一个模型目录，绝不覆盖或选择模型。

    先验证源，再逐个独占创建声明资源，复验源后最后写入原始 manifest.json。
    中途失败保留不完整目录，重试必须换一个新标识或由用户自行处理该目录。
    安装不要求运行时已安装；返回行会如实标记缺失的依赖元数据。
    """
    try:
        source = _absolute(source_manifest)
        model = _load(source, verify=True)
        raw = _manifest_bytes(source, model.digest)
        entries = model.document["artifacts"]
        _require(len(raw) + sum(entry["bytes"] for entry in entries) <= MAX_INSTALL_BYTES,
                 "安装内容总大小不能超过 512 MiB", "size_limit")
        for entry in entries:
            parts = entry["path"].split("/")
            _require(parts[0].casefold() != "manifest.json"
                     and not any(part.casefold() in _PROTECTED for part in parts),
                     "声明资源与清单或受保护数据目录冲突", "protected_destination")
        if artifact_id is None:
            prefix = re.sub(r"[^a-z0-9_.-]", "-", f'{model.document["model_id"]}-{model.document["version"]}'.lower())
            prefix = re.sub(r"\.{2,}", "-", prefix)
            if prefix.split(".")[0].upper() in _RESERVED:
                prefix = "model-" + prefix
            artifact_id = f'{prefix[:114].rstrip(".-_")}-{model.digest[:12]}'
        reference = _identifier(artifact_id)
        _require(reference.casefold() not in _PROTECTED, "安装标识不能使用受保护数据目录名", "protected_destination")
        store = _store(data_root, create=True)
        _require(_child(store, reference) is None, "模型目录已存在；安装不会覆盖它", "destination_exists")
        destination = store / reference
        destination.mkdir()  # 独占占用最终标识；失败时不删除任何已创建内容。
        for entry in entries:
            _copy_asset(model.root.joinpath(*entry["path"].split("/")),
                        destination.joinpath(*entry["path"].split("/")), entry)
        after = _load(source, verify=True)
        _require(after.digest == model.digest, "源清单在安装期间发生变化", "source_changed")
        _manifest_bytes(source, model.digest)
        _no_links(destination)
        target = destination / "manifest.json"
        with target.open("xb") as writer:
            writer.write(raw)
        installed = _load(target, verify=True)
        _require(installed.digest == model.digest, "已安装清单与源清单不一致", "source_changed")
        return _row(reference, installed, _dependency_reason())
    except ModelSelectionError:
        raise
    except OSError:
        raise ModelSelectionError("本地安装失败；已创建的不完整目录会保留且不会被覆盖", reason="installation_io_error") from None
