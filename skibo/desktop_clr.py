"""启动引擎前准备原生CLR；源码环境只缓存经安装清单校验的原版组件。"""
from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile


class DesktopRuntimeError(RuntimeError):
    pass


_RUNTIME_FILES = (
    ('pythonnet', 'pythonnet/__init__.py'),
    ('pythonnet', 'pythonnet/runtime/Python.Runtime.dll'),
    ('pywebview', 'webview/lib/Microsoft.Web.WebView2.Core.dll'),
    ('pywebview', 'webview/lib/Microsoft.Web.WebView2.WinForms.dll'),
)
_MAX_COMPONENT_BYTES = 8 * 1024 * 1024
_prepared = None


def _check_local_path(path):
    for item in (path, *path.parents):
        if not item.exists() and not item.is_symlink():
            continue
        info = item.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise DesktopRuntimeError(f'原生组件路径不能是链接或重解析点：{item}')


def _verified_components():
    components = []
    for package, relative in _RUNTIME_FILES:
        distribution = importlib.metadata.distribution(package)
        entries = [entry for entry in distribution.files or ()
                   if str(entry).replace('\\', '/') == relative]
        if len(entries) != 1:
            raise DesktopRuntimeError(f'原生组件安装清单缺失或重复：{relative}')
        entry = entries[0]
        if not entry.hash or entry.hash.mode != 'sha256' or entry.size is None:
            raise DesktopRuntimeError(f'原生组件缺少SHA256/长度：{relative}')
        source = Path(distribution.locate_file(entry))
        _check_local_path(source)
        if not source.is_file() or not 0 < source.stat().st_size <= _MAX_COMPONENT_BYTES:
            raise DesktopRuntimeError(f'原生组件文件大小异常：{relative}')
        with source.open('rb') as stream:
            data = stream.read(_MAX_COMPONENT_BYTES + 1)
        digest = hashlib.sha256(data).digest()
        if len(data) != entry.size or base64.urlsafe_b64encode(digest).decode().rstrip('=') != entry.hash.value:
            raise DesktopRuntimeError(f'原生组件与安装清单不符：{relative}')
        components.append((relative, data, digest.hex(), distribution.version))
    return components


def _frozen_components():
    root=Path(sys._MEIPASS).resolve()
    manifest=root/'native-runtime-manifest.json'
    if manifest.stat().st_size>65536:raise DesktopRuntimeError('原生组件清单超限')
    rows=json.loads(manifest.read_text(encoding='utf-8'))
    if (not isinstance(rows,list) or len(rows)!=len(_RUNTIME_FILES)
            or any(not isinstance(row,dict) for row in rows)
            or set(row.get('path') for row in rows)!=set(relative for _,relative in _RUNTIME_FILES)):
        raise DesktopRuntimeError('原生组件清单不完整')
    components=[]
    for row in rows:
        path=root/row['path'];_check_local_path(path)
        if not path.is_file() or not 0<path.stat().st_size<=_MAX_COMPONENT_BYTES:
            raise DesktopRuntimeError('冻结原生组件大小异常')
        data=path.read_bytes()
        if not 0<len(data)<=_MAX_COMPONENT_BYTES or len(data)!=row['size'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise DesktopRuntimeError('冻结原生组件校验失败')
        components.append((row['path'],data,row['sha256'],'frozen'))
    return components


def _prepare_local_cache(components=None):
    components = _verified_components() if components is None else components
    identity = hashlib.sha256()
    for relative, _data, digest, version in components:
        identity.update(f'{relative}\0{version}\0{digest}\n'.encode('utf-8'))
    # 源码 CMD 会把界面配置放在交付盘；该盘即使有盘符，也可能被 .NET 判为 Internet 区。
    # 只让已校验的程序集使用启动前的用户本地目录，不改变默认信任策略或 WebView 配置。
    local = os.environ.get('SKIBO_NATIVE_LOCALAPPDATA', os.environ.get('LOCALAPPDATA'))
    if not local or not Path(local).is_absolute() or str(local).startswith(('\\\\', '//')):
        raise DesktopRuntimeError('无法确定本机用户组件缓存目录。')
    parent = Path(local) / 'APAP' / 'native-runtime'
    _check_local_path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    # 目录名仅作索引；每个文件仍核完整SHA256，缩短.NET程序集路径。
    cache = parent / identity.hexdigest()[:24]
    _check_local_path(cache)
    if not cache.exists():
        staging = Path(tempfile.mkdtemp(prefix='prepare-', dir=parent))
        try:
            for relative, data, _digest, _version in components:
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(data)
            try:
                staging.rename(cache)
            except OSError:
                if not cache.is_dir():
                    raise
        finally:
            # 仅清理本次独占目录里的四个已知文件，不清理既有缓存。
            if staging.exists():
                for relative, _data, _digest, _version in reversed(components):
                    (staging / relative).unlink(missing_ok=True)
                for relative in ('pythonnet/runtime', 'pythonnet', 'webview/lib', 'webview'):
                    directory = staging / relative
                    if directory.is_dir():
                        directory.rmdir()
                staging.rmdir()
    for relative, data, digest, _version in components:
        target = cache / relative
        _check_local_path(target)
        if not target.is_file() or target.stat().st_size != len(data):
            raise DesktopRuntimeError(f'本机组件缓存大小异常：{relative}')
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise DesktopRuntimeError(f'本机组件缓存校验失败：{relative}')
    return cache


def _load_cached_pythonnet(cache):
    package = cache / 'pythonnet'
    spec = importlib.util.spec_from_file_location(
        'pythonnet', package / '__init__.py', submodule_search_locations=[str(package)])
    if spec is None or spec.loader is None:
        raise DesktopRuntimeError('无法载入本机pythonnet包。')
    module = importlib.util.module_from_spec(spec)
    sys.modules['pythonnet'] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop('pythonnet', None)
        raise
    return module


def prepare_desktop_clr():
    """不创建窗口或游戏通道，不修改系统执行策略和程序集信任。"""
    global _prepared
    if sys.platform != 'win32':
        return {'backend': 'not_windows'}
    if _prepared is not None:
        return dict(_prepared)
    try:
        cache = None
        if 'pythonnet' not in sys.modules and 'clr' not in sys.modules:
            cache = (_prepare_local_cache(_frozen_components()) if getattr(sys, 'frozen', False)
                     else _prepare_local_cache())
            pythonnet = _load_cached_pythonnet(cache)
            pythonnet.load('netfx')
        else:
            import pythonnet
            pythonnet.load()
        import clr
        clr.AddReference('System.Windows.Forms')
        if cache is not None:
            for _package, relative in _RUNTIME_FILES[2:]:
                clr.AddReference(str(cache / relative))
    except Exception as exc:
        raise DesktopRuntimeError(
            '原生桌面.NET组件加载失败：' + str(exc)
            + '。尚未启动引擎；可显式使用浏览器备用入口。') from exc
    info = pythonnet.get_runtime_info()
    _prepared = {'backend': getattr(info, 'kind', 'unknown')}
    if cache is not None:
        _prepared['component_cache'] = str(cache)
    return dict(_prepared)
