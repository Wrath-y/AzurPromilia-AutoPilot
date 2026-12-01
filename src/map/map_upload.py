"""第三代地图上传：内存校验、预览版本与可回滚发布；不下载素材。"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import threading
import warnings

from PIL import Image
from src.map.map_data import _parse_map, load_maps, MAP_NAME_ALIASES

MAX_MAP_FILE = 64 * 1024 * 1024
MAX_MAP_BATCH = 96 * 1024 * 1024
MAX_MAP_REQUEST = 140 * 1024 * 1024
_LOCK = threading.RLock()
_IMAGES = {'.png': 'PNG', '.jpg': 'JPEG', '.jpeg': 'JPEG', '.webp': 'WEBP', '.bmp': 'BMP'}


def safe_name(name):
    if not isinstance(name, str) or not name or len(name) > 240 or '\\' in name:
        raise ValueError('文件名必须是地图目录内的相对路径')
    parts = name.split('/')
    for part in parts:
        if (not part or part in ('.', '..') or len(part) > 120 or part.endswith((' ', '.'))
                or re.search(r'[<>:"\\|?*\x00-\x1f]', part)
                or re.fullmatch(r'(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?', part)):
            raise ValueError('文件名包含非法路径或Windows保留名称')
    return PurePosixPath(name).as_posix()


def _target(base, name):
    path = base / safe_name(name)
    if (not path.resolve().is_relative_to(base.resolve()) or path.is_dir()
            or any(part.is_symlink() or getattr(part, 'is_junction', lambda: False)() for part in [path, *path.parents] if part != base.parent)):
        raise ValueError('目标文件不能越出地图目录或覆盖目录')
    return path


def _image(data, name):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                if min(width, height) < 1 or max(width, height) > 32768 or width * height > 80_000_000:
                    raise ValueError('图片尺寸超限（最大32768边长 / 8000万像素）')
                if image.format != _IMAGES.get(Path(name).suffix.lower()):
                    raise ValueError('图片内容与扩展名不一致')
                image.verify()
            with Image.open(io.BytesIO(data)) as decoded:
                decoded.load()
        return width, height
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError(f'底图损坏或不支持：{name}') from exc


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare_map_upload(root, files):
    """只读预览；不创建目录、不写临时文件，也不改坐标定义。"""
    root = Path(root).resolve()
    base = root / 'assets/map'
    if not base.resolve().is_relative_to(root):
        raise ValueError('地图目录不能位于数据目录之外')
    if not isinstance(files, list) or not 1 <= len(files) <= 16:
        raise ValueError('每批请选择1～16个JSON或底图文件')
    uploaded, folded, total = {}, set(), 0
    for item in files:
        if not isinstance(item, dict):
            raise ValueError('文件描述必须是对象')
        name = safe_name(item.get('name'))
        suffix = Path(name).suffix.lower()
        if suffix not in {'.json', *_IMAGES}:
            raise ValueError('仅支持地图JSON及PNG/JPEG/WebP/BMP底图')
        if suffix == '.json' and ('/' in name or Path(name).stem.lower().startswith('patrol_')):
            raise ValueError('地图定义JSON应放在地图目录根部，不能覆盖点位目录文件')
        if name.casefold() in folded:
            raise ValueError('同一批文件名不能重复（忽略大小写）')
        encoded = item.get('content')
        if not isinstance(encoded, str) or len(encoded) > (MAX_MAP_FILE + 2) // 3 * 4:
            raise ValueError('单文件不能超过64MiB')
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError('文件编码不是合法base64') from exc
        total += len(data)
        if not data or len(data) > MAX_MAP_FILE or total > MAX_MAP_BATCH:
            raise ValueError('文件为空或超过限制（单文件64MiB，每批96MiB）')
        if suffix == '.json' and len(data) > 2 * 1024 * 1024:
            raise ValueError('单份地图JSON不能超过2MiB')
        uploaded[name] = data
        folded.add(name.casefold())
    definitions = {}
    for name, data in uploaded.items():
        if Path(name).suffix.lower() == '.json':
            try:
                document = json.loads(data.decode('utf-8-sig'), parse_constant=lambda value: (_ for _ in ()).throw(ValueError('JSON不能含NaN/Infinity')))
            except (UnicodeError, ValueError, RecursionError) as exc:
                raise ValueError(f'地图JSON损坏：{name}') from exc
            if not isinstance(document, dict) or not document.get('world_size'):
                raise ValueError('地图定义必须明确提供world_size，不能从图片猜世界坐标')
            boundary, holes = document.get('boundary', []), document.get('holes') or []
            if (not isinstance(holes, list) or len(holes) > 128 or (isinstance(boundary, list) and len(boundary) + sum(len(hole) for hole in holes if isinstance(hole, list)) > 2048)):
                raise ValueError('地图边界最多2048个顶点、128个禁区，请先简化几何')
            if not isinstance(document.get('name'), str) or not document['name'].strip():
                raise ValueError('地图名称必须是非空文本')
            world_map = _parse_map(document, base / name)
            if not world_map.name.strip():
                raise ValueError('地图名称不能为空')
            values = [*world_map.world_size, *(number for point in [*world_map.boundary, *[point for hole in world_map.holes for point in hole]] for number in point)]
            if any(abs(value) > 1e12 for value in values):
                raise ValueError('地图范围超出可支持的世界坐标范围')
            definitions[name] = world_map
    existing = {m.source_path.name: m for m in load_maps(base)}
    combined = {**existing, **definitions}
    names = [m.name for m in combined.values()]
    if len(names) != len(set(names)):
        raise ValueError('地图名称与其他定义重复，请使用不同名称')
    for filename, world_map in combined.items():
        if any(world_map.name == Path(other).stem for other in combined if other != filename) or (world_map.name in MAP_NAME_ALIASES and MAP_NAME_ALIASES[world_map.name] != world_map.name):
            raise ValueError('地图名称不能与其他地图ID或保留别名冲突')
    target_refs = set()
    for filename, world_map in combined.items():
        if definitions and filename not in definitions:
            continue
        if world_map.base_image:
            relative = safe_name(world_map.base_image.replace('\\', '/'))
            target_refs.update([relative, f'{Path(relative).with_suffix("").as_posix()}_display.png'])
    image_sources = {}
    for name in uploaded:
        if Path(name).suffix.lower() not in _IMAGES:
            continue
        matches = [name] if name in target_refs else [reference for reference in target_refs if Path(reference).name == Path(name).name]
        if len(matches) > 1:
            raise ValueError('底图文件名对应多个子目录，请同时选择目标地图JSON以明确范围')
        if matches:
            image_sources[matches[0]] = name
    planned = {name: data for name, data in uploaded.items() if name in definitions}
    used, dependencies, summaries, notes = set(), {}, [], []
    for filename, world_map in combined.items():
        if not world_map.base_image:
            if filename in definitions:
                notes.append(f'{world_map.name}没有底图，只显示几何内容；不会自动生成点位或航线。')
                summaries.append({'id': Path(filename).stem, 'name': world_map.name, 'world_size': list(world_map.world_size), 'image_size': None})
            continue
        reference = safe_name(world_map.base_image.replace('\\', '/'))
        candidates = [reference, f'{Path(reference).with_suffix("").as_posix()}_display.png']
        for relative in candidates:
            source = image_sources.get(relative)
            if source is not None:
                if Path(source).suffix.lower() not in _IMAGES:
                    raise ValueError('地图底图必须是支持的图片文件')
                if relative in planned and planned[relative] != uploaded[source]:
                    raise ValueError('多张地图的底图目标发生冲突')
                planned[relative] = uploaded[source]
                used.add(source)
        if filename not in definitions and not any(relative in planned for relative in candidates):
            continue
        dimensions = None
        for relative in candidates:
            if relative in planned:
                image_data = planned[relative]
            elif relative == reference and _target(base, relative).is_file():
                image_data = _target(base, relative).read_bytes()
                dependencies[relative] = _digest(image_data)
            else:
                continue
            size = _image(image_data, relative)
            if world_map.world_size:
                ratio = size[0] * world_map.world_size[1] / (size[1] * world_map.world_size[0])
                if not 0.995 <= ratio <= 1.005:
                    raise ValueError(f'{world_map.name}的底图宽高比与world_size不一致')
            dimensions = size if relative == reference else dimensions
        if filename in definitions and dimensions is None:
            raise ValueError(f'{filename}引用的底图未选择且当前目录不存在：{reference}')
        summaries.append({'id': Path(filename).stem, 'name': world_map.name,
                          'world_size': list(world_map.world_size or []), 'image_size': dimensions})
    unused = [name for name in uploaded if Path(name).suffix.lower() in _IMAGES and name not in used]
    if unused:
        raise ValueError('底图没有对应的地图定义，请同时选择JSON或使用已有定义引用的文件名：' + '、'.join(unused))
    if sum(len(data) for data in planned.values()) > MAX_MAP_BATCH:
        raise ValueError('发布文件总量不能超过96MiB')
    fingerprints, rows, changes, conflicts = {}, [], {}, []
    for name, data in planned.items():
        target = _target(base, name)
        # Windows下不允许用不同大小写制造同名文件。
        if target.parent.exists():
            for sibling in target.parent.iterdir():
                if sibling.name.casefold() == target.name.casefold() and sibling.name != target.name:
                    raise ValueError('目标文件大小写与已有文件不同，请统一名称')
        original = target.read_bytes() if target.is_file() else None
        fingerprints[name] = _digest(original) if original is not None else None
        same = original == data
        if not same:
            changes[name] = data
            if original is not None:
                conflicts.append(name)
        rows.append({'name': name, 'size': len(data), 'action': '相同，保留' if same else '替换' if original is not None else '新增'})
    catalog_versions = {name: _digest((base / name).read_bytes()) for name in existing}
    version = _digest(json.dumps({'uploads': {name: _digest(data) for name, data in uploaded.items()},
                                'targets': fingerprints, 'maps': catalog_versions, 'images': dependencies},
                               ensure_ascii=True, sort_keys=True).encode())
    return {'base': base, 'changes': changes, 'revision': version, 'fingerprints': fingerprints,
            'preview': {'files': rows, 'conflicts': conflicts, 'planned_maps': summaries, 'notes': notes}}


def commit_map_upload(plan, *, replace=False, expected_revision=None):
    """逐文件原子替换，发生异常回滚；不承诺断电时的跨文件事务。"""
    if expected_revision != plan['revision']:
        raise ValueError('文件或目标目录已变化，请重新校验后再导入')
    if plan['preview']['conflicts'] and not replace:
        raise ValueError('同名文件需要明确允许替换，当前文件未修改')
    if not plan['changes']:
        return []
    base = plan['base']
    with _LOCK:
        for name, expected in plan['fingerprints'].items():
            target = _target(base, name)
            actual = _digest(target.read_bytes()) if target.is_file() else None
            if actual != expected:
                raise ValueError('目标文件已变化，请重新校验')
        base.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.kibo-map-import-', dir=base.parent) as directory:
            work = Path(directory)
            for name, data in plan['changes'].items():
                staged = _target(work / 'new', name)
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_bytes(data)
                target = _target(base, name)
                if target.is_file():
                    backup = _target(work / 'old', name)
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, backup)
            installed = []
            try:
                for name in plan['changes']:
                    target = _target(base, name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(work / 'new' / name, target)
                    installed.append(name)
            except OSError:
                for name in reversed(installed):
                    target = _target(base, name)
                    backup = _target(work / 'old', name)
                    if backup.is_file():
                        os.replace(backup, target)
                    else:
                        target.unlink(missing_ok=True)
                raise
    return installed
