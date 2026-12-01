"""按包内清单部署通用资源；不下载地图、不创建配置、不覆盖旧文件。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

def ensure_builtin_resources(root, resources):
    root, resources = Path(root).resolve(), Path(resources).resolve()
    if not (resources / 'builtin-resource-manifest.json').is_file():
        return {'ok': True, 'copied': 0}
    from skibo.resource_setup import safe_path, install_path, MAX_BYTES
    manifest = safe_path(resources, 'builtin-resource-manifest.json')
    if manifest.stat().st_size > 1_000_000:
        raise ValueError('内置资源清单过大')
    data = json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or data.get('redistribution') != 'not_approved' or not isinstance(data.get('files'), list):
        raise ValueError('内置资源清单无效')
    entries = data['files']
    if not 1 <= len(entries) <= 512:
        raise ValueError('内置资源数量无效')
    source = resources.parent
    seen, checked, total = set(), [], 0
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('path'), str):
            raise ValueError('内置资源条目无效')
        name = entry['path']
        if not install_path(name) or name in {f'assets/map/{mid}{suffix}' for mid in ('felis', 'sprout_valley') for suffix in ('.png', '_display.png')}:
            raise ValueError('非通用资源不能自动部署')
        if name.casefold() in seen:
            raise ValueError('内置资源目标重复')
        seen.add(name.casefold())
        if type(entry.get('size')) is not int or not 0 < entry['size'] <= MAX_BYTES:
            raise ValueError('内置资源大小无效')
        total += entry['size']
        if total > MAX_BYTES:
            raise ValueError('内置资源总量超限')
        path = safe_path(source, name)
        destination = safe_path(root, name)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if len(raw) != entry['size'] or digest != entry.get('sha256'):
            raise ValueError('内置资源校验失败：' + name)
        if destination.exists():
            # 同一路径只校验一次；不同文件仍逐个核完整SHA256，不跨启动缓存。
            same_file = path == destination or os.path.samefile(path, destination)
            if not same_file and (destination.stat().st_size != entry['size']
                    or hashlib.sha256(destination.read_bytes()).hexdigest() != digest):
                raise ValueError('已有不同版本内置资源，原文件保持不变，请使用新的数据目录：' + name)
        else:
            checked.append((name, raw, digest))
    installed = []
    try:
        for name, raw, digest in checked:
            destination = safe_path(root, name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as writer:
                    temporary = Path(writer.name)
                    writer.write(raw)
                    writer.flush()
                    os.fsync(writer.fileno())
                os.link(temporary, destination)
                identity = destination.stat()
                installed.append((destination, identity.st_ino, identity.st_size, digest))
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        return {'ok': True, 'copied': len(installed)}
    except Exception:
        for path, inode, size, digest in reversed(installed):
            if path.exists() and path.stat().st_ino == inode and path.stat().st_size == size and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                path.unlink()
        raise
