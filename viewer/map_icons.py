"""目录图标只读白名单；不联网，不接受文件路径，不传播本机目录。"""
import hashlib
import json
from pathlib import Path
import re

from src.map.habitat_catalog import safe_path


def read_map_icon(root, key):
    if not isinstance(key, str) or not re.fullmatch(r'(?:tex_icon_pet_[0-9]+_[0-9]+|col_[a-z0-9_]+|egg|special)', key):
        return None
    try:
        directory = safe_path(Path(root) / 'assets/map/portraits')
        manifest = safe_path(directory / 'manifest.json')
        if not manifest.is_file() or manifest.stat().st_size > 512 * 1024:
            return None
        doc = json.loads(manifest.read_text(encoding='utf-8'))
        assets = doc.get('assets')
        if doc.get('schema') != 1 or not isinstance(assets, dict) or len(assets) > 1024:
            return None
        item = assets.get(key)
        if not isinstance(item, dict):
            return None
        name = item.get('path')
        if name not in (key + '.png', key + '.webp'):
            return None
        path = safe_path(directory / name)
        if not path.is_file() or not 0 < path.stat().st_size <= 1024 * 1024:
            return None
        raw = path.read_bytes()
        if len(raw) != item.get('bytes') or hashlib.sha256(raw).hexdigest() != item.get('sha256'):
            return None
        if raw.startswith(b'\x89PNG\r\n\x1a\n'):
            media = 'image/png'
        elif raw.startswith(b'RIFF') and raw[8:12] == b'WEBP':
            media = 'image/webp'
        else:
            return None
        return raw, media
    except (OSError, ValueError, TypeError):
        return None
