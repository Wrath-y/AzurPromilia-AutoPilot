"""白壳模板的显式开发安装；保留原始清单，不改变识别或影子选择。"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import stat

import cv2

from src import experiment_registry as registry
from src.inference.local_models import (
    ModelSelectionError, _absolute, _child, _no_links, _PROTECTED,
    _require, _same_opened_file, _stamp,
)
from src.inference.manifest import ManifestError, _json, _relative
from .baseline import load_template
from .local_verify import MAX_TEMPLATE_SIDE


# 与分类安装器共用可展示错误类型和路径机制，不复用分类清单/schema 合同。
ShellTemplateInstallError = ModelSelectionError
_CHUNK_BYTES = 64 * 1024


def _checked_path(path: Path, *, missing: bool = False) -> None:
    components = list(reversed(path.parents)) + [path]
    for component in components:
        if component != component.parent:
            _relative(component.name)
    for component in components:
        if component == component.parent:
            _no_links(component)
            continue
        child = _child(component.parent, component.name)
        if child is None:
            _require(missing, "白壳声明文件不存在", "missing_asset")
            return
        _no_links(child)


def _read(path: Path, limit: int, *, expected: dict | None = None) -> tuple[bytes, tuple]:
    before = _no_links(path)
    _require(stat.S_ISREG(before.st_mode), "白壳素材必须为普通文件", "unsafe_path")
    _require(0 < before.st_size <= limit, "白壳清单或素材超过大小预算", "size_limit")
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        _require(_same_opened_file(before, opened), "源文件在打开时发生变化", "source_changed")
        raw = stream.read(limit + 1)
        _require(_stamp(os.fstat(stream.fileno())) == _stamp(opened),
                 "源文件在读取时发生变化", "source_changed")
    _require(len(raw) == before.st_size and _stamp(_no_links(path)) == _stamp(before),
             "源文件在读取时发生变化", "source_changed")
    if expected is not None:
        _require(hashlib.sha256(raw).hexdigest() == expected["sha256"],
                 "白壳素材 SHA256 校验失败", "invalid_manifest")
    return raw, _stamp(before)


def _inspect(source: Path) -> tuple[bytes, dict, list[dict], dict]:
    """先完成所有声明资源的路径、大小、哈希检查，再调用图像合同。"""
    _checked_path(source)
    raw, stamp = _read(source, registry.SHELL_MANIFEST_MAX_BYTES)
    document = _json(raw)
    _require(isinstance(document, dict), "白壳清单必须为对象", "invalid_manifest")
    assets = document.get("assets")
    _require(isinstance(assets, dict) and 0 < len(assets) <= registry.SHELL_MAX_ASSETS,
             "白壳清单最多声明 16 项素材", "asset_limit")
    entries, states, declared = [], {source: stamp}, {}
    total = 0
    # 同时检查完整文件名与祖先拼写，拒绝 a/x 与 A/y、文件/目录重叠。
    for record in assets.values():
        _require(isinstance(record, dict) and set(record) == {"path", "sha256"},
                 "白壳素材记录必须包含 path 和 sha256", "invalid_manifest")
        relative = _relative(record["path"])
        parts = relative.split("/")
        _require(parts[0].casefold() not in {"manifest.json", source.name.casefold()}
                 and not any(part.casefold() in _PROTECTED for part in parts),
                 "白壳素材路径与清单或受保护目录冲突", "unsafe_path")
        for index in range(1, len(parts) + 1):
            prefix = "/".join(parts[:index])
            kind = "file" if index == len(parts) else "directory"
            previous = declared.get(prefix.casefold())
            _require(previous is None or (previous == (prefix, kind) and kind == "directory"),
                     "白壳素材声明有大小写、重复或文件目录冲突", "case_collision")
            declared[prefix.casefold()] = (prefix, kind)
        _require(isinstance(record["sha256"], str)
                 and re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is not None,
                 "白壳素材 SHA256 格式无效", "invalid_manifest")
        asset = source.parent.joinpath(*parts)
        _checked_path(asset)
        size = _no_links(asset).st_size
        total += size
        _require(0 < size <= registry.SHELL_MAX_ASSET_BYTES
                 and total <= registry.SHELL_MAX_TOTAL_BYTES,
                 "白壳素材总大小不能超过 8 MB", "size_limit")
        blob, states[asset] = _read(asset, size, expected=record)
        entries.append({"path": relative, "sha256": record["sha256"], "bytes": len(blob)})
    return raw, document, entries, states


def _unchanged(source: Path, raw: bytes, entries: list[dict], states: dict) -> None:
    try:
        _checked_path(source)
        current, stamp = _read(source, registry.SHELL_MANIFEST_MAX_BYTES)
        _require(current == raw and stamp == states[source], "源清单发生变化", "source_changed")
        for entry in entries:
            path = source.parent.joinpath(*entry["path"].split("/"))
            _checked_path(path)
            _, stamp = _read(path, entry["bytes"], expected=entry)
            _require(stamp == states[path], "源素材发生变化", "source_changed")
    except (OSError, ValueError):
        raise ShellTemplateInstallError("源文件在安装期间发生变化", reason="source_changed") from None


def _load(source: Path):
    template = load_template(source)
    _require(max(template.mask.shape) <= MAX_TEMPLATE_SIDE,
             "白壳模板每边最多 64px", "size_limit")
    _require(template.label == "egg", "固定白壳入口只接受 egg 模板", "invalid_manifest")
    return template


def _identity(info) -> tuple:
    return info.st_dev, info.st_ino


def _mkdir_owned(path: Path, directories: list) -> None:
    _checked_path(path, missing=True)
    for directory in (*reversed(path.parents), path):
        if directory == directory.parent:
            continue
        if _child(directory.parent, directory.name) is None:
            directory.mkdir()
            directories.append((directory, _identity(directory.lstat())))
        _require(stat.S_ISDIR(_no_links(directory).st_mode),
                 "安装祖先必须是目录", "unsafe_path")


def _copy_asset(source: Path, target: Path, entry: dict, files: list) -> None:
    before = _no_links(source)
    digest, count = hashlib.sha256(), 0
    _no_links(target.parent)
    with source.open("rb") as reader, target.open("xb") as writer:
        files.append((target, _identity(_no_links(target))))
        opened = os.fstat(reader.fileno())
        _require(_same_opened_file(before, opened), "源素材在打开时发生变化", "source_changed")
        while chunk := reader.read(min(_CHUNK_BYTES, entry["bytes"] - count + 1)):
            count += len(chunk)
            _require(count <= entry["bytes"], "源素材在复制时增大", "source_changed")
            digest.update(chunk)
            writer.write(chunk)
        _require(_stamp(os.fstat(reader.fileno())) == _stamp(opened),
                 "源素材在复制时发生变化", "source_changed")
    _require(count == entry["bytes"] and digest.hexdigest() == entry["sha256"]
             and _stamp(_no_links(source)) == _stamp(before),
             "源素材在复制时发生变化或哈希不符", "source_changed")
    _no_links(target)


def _cleanup(files: list, directories: list) -> None:
    # 不递归删除；只回收仍是本次创建身份的文件和空目录，保留外部新建内容。
    for path, identity in reversed(files):
        try:
            if _identity(_no_links(path)) == identity:
                path.unlink()
        except (OSError, ModelSelectionError):
            pass
    for path, identity in reversed(directories):
        try:
            if _identity(_no_links(path)) == identity:
                path.rmdir()
        except (OSError, ModelSelectionError):
            pass


def install_shell_template(manifest_path, data_root) -> dict:
    """固定位置、独占安装开发影子模板；清单最后发布，失败回收自建内容。

    仅处理 assets，source.path 只是保留的来源元数据，不读取其指向的文件。
    校验成功不代表校准、许可或发布批准，也不修改任何模块选择。
    """
    files, directories = [], []
    try:
        source, root = _absolute(manifest_path), _absolute(data_root)
        _require(not any(part.rstrip(" .").casefold() in _PROTECTED for part in root.parts),
                 "不能安装到配置、日志或其他受保护目录", "protected_destination")
        target = root / registry.SHELL_TEMPLATE_RELATIVE
        destination = target.parent
        _checked_path(destination, missing=True)
        _require(not destination.exists(), "白壳目录已存在；安装不会覆盖它", "destination_exists")
        raw, document, entries, states = _inspect(source)
        template = _load(source)
        _unchanged(source, raw, entries, states)
        _mkdir_owned(destination.parent, directories)
        _require(_child(destination.parent, destination.name) is None,
                 "白壳目录已存在；安装不会覆盖它", "destination_exists")
        destination.mkdir()  # 不用 exist_ok；并发安装不能共享最终目录。
        directories.append((destination, _identity(destination.lstat())))
        for entry in entries:
            output = destination.joinpath(*entry["path"].split("/"))
            _mkdir_owned(output.parent, directories)
            _copy_asset(source.parent.joinpath(*entry["path"].split("/")), output, entry, files)
        _unchanged(source, raw, entries, states)
        _no_links(destination)
        with target.open("xb") as writer:
            files.append((target, _identity(_no_links(target))))
            writer.write(raw)
        installed_raw, _, _, _ = _inspect(target)
        installed = _load(target)
        _require(installed_raw == raw and installed.template_id == template.template_id,
                 "安装后的白壳模板与源模板不一致", "installation_verification_failed")
        _unchanged(source, raw, entries, states)
        return {"kind": "shell", "id": destination.name, "template_id": installed.template_id,
                "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                "manifest_relative": registry.SHELL_TEMPLATE_RELATIVE,
                "development": True, "status": document.get("status"),
                "calibration": document.get("calibration"), "selection_changed": False,
                "message": "白壳开发影子模板已安装；未改变模块选择；不代表校准、许可或发布批准"}
    except BaseException as exc:
        _cleanup(files, directories)
        if isinstance(exc, ModelSelectionError):
            raise
        if isinstance(exc, OSError):
            raise ShellTemplateInstallError("白壳本地安装失败", reason="installation_io_error") from None
        if isinstance(exc, (ManifestError, ValueError, TypeError, KeyError, AttributeError, RecursionError, cv2.error)):
            raise ShellTemplateInstallError("白壳清单或模板合同无效", reason="invalid_manifest") from None
        raise
