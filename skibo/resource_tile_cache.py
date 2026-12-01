"""内容寻址瓦片缓存：每次使用均复核完整hash及WEBP解码，不信任跨重启元数据。"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import uuid

from skibo.map_download import _decode_tile, valid_digest


class TileCache:
    def __init__(self, root, *, safe_path):
        self.root, self.safe_path = Path(root), safe_path
        self.verified = {}

    def _remember(self, path, tile):
        from skibo.map_display import file_identity
        self.verified[tile['sha256']] = file_identity(path)

    def path(self, tile):
        if not valid_digest(tile.get('sha256')):
            raise ValueError('地图瓦片缓存身份无效')
        return self.safe_path(self.root, 'resource_setup/objects/' + tile['sha256'] + '.webp')

    @staticmethod
    def verify(raw, tile, tile_size):
        if len(raw) != tile['size'] or hashlib.sha256(raw).hexdigest() != tile['sha256']:
            raise ValueError('地图瓦片大小或SHA256校验不符')
        with _decode_tile(raw, tile_size):
            pass
        return raw

    def load(self, tile, tile_size):
        path = self.path(tile)
        if not path.exists():
            return None
        try:
            if not path.is_file() or path.stat().st_size != tile['size']:
                raise ValueError('地图瓦片缓存大小不符')
            with path.open('rb') as handle:
                raw = handle.read(tile['size'] + 1)
            result = self.verify(raw, tile, tile_size)
            self._remember(path, tile)
            return result
        except (OSError, ValueError):
            # 仅删除该受控对象；损坏缓存绝不成为已完成进度。
            path.unlink(missing_ok=True)
            return None

    def store(self, raw, tile, tile_size):
        self.verify(raw, tile, tile_size)
        path = self.path(tile)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path(tile)  # 创建目录后再次拒绝链接/目录替换。
        temporary = path.with_name('.' + uuid.uuid4().hex + '.part')
        try:
            with temporary.open('xb') as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            self.path(tile)
            os.replace(temporary, path)
            self._remember(path, tile)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def require(self, tile, tile_size):
        raw = self.load(tile, tile_size)
        if raw is None:
            raise ValueError('地图瓦片缓存复核失败；可重新准备')
        return raw
