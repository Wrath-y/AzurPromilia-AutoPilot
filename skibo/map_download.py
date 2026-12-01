"""网站瓦片配方：逐块校验后拼成 RGB PNG；不负责网络或安装目标。"""
from __future__ import annotations

import hashlib
import io
import re

MAX_DIMENSION = 8192
MAX_TILE_SIZE = 512
MAX_TILES = 1024
MAX_TILE_BYTES = 2 * 1024 * 1024


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value) is not None


def tile_urls(tile):
    """旧单地址或同一身份的候选地址；只读取，不改写配方。"""
    if 'url' in tile and 'urls' in tile:
        raise ValueError('地图瓦片不能混用单地址和候选地址')
    urls = [tile['url']] if 'url' in tile else tile.get('urls')
    if (not isinstance(urls, list) or not 1 <= len(urls) <= 8
            or any(not isinstance(url, str) or not url for url in urls)
            or len(set(urls)) != len(urls)):
        raise ValueError('地图瓦片需声明唯一下载地址或候选地址')
    return tuple(urls)


def validate_recipe(entry, *, validate_url, max_bytes):
    """尺寸为最终像素数，坐标为瓦片索引；源路径不参与安装。"""
    recipe = entry.get('tiles')
    if not isinstance(recipe, dict):
        raise ValueError('地图瓦片配方无效')
    width, height, tile_size = (recipe.get(key) for key in ('width', 'height', 'tile_size'))
    if (any(type(value) is not int for value in (width, height, tile_size))
            or not 1 <= width <= MAX_DIMENSION or not 1 <= height <= MAX_DIMENSION
            or not 1 <= tile_size <= MAX_TILE_SIZE
            or width % tile_size or height % tile_size
            or width // tile_size > 32 or height // tile_size > 32):
        raise ValueError('地图瓦片网格尺寸无效')
    files = recipe.get('files')
    if (not isinstance(files, list) or not 1 <= len(files) <= MAX_TILES
            or len(files) != (width // tile_size) * (height // tile_size)):
        raise ValueError('地图瓦片网格不完整')
    positions = set()
    total = 0
    for tile in files:
        if not isinstance(tile, dict):
            raise ValueError('地图瓦片条目无效')
        x, y = tile.get('x'), tile.get('y')
        if (type(x) is not int or type(y) is not int
                or not 0 <= x < width // tile_size or not 0 <= y < height // tile_size
                or (x, y) in positions):
            raise ValueError('地图瓦片坐标重复或越界')
        positions.add((x, y))
        if (type(tile.get('size')) is not int or not 0 < tile['size'] <= min(MAX_TILE_BYTES, max_bytes)
                or not valid_digest(tile.get('sha256'))):
            raise ValueError('地图瓦片大小或校验值无效')
        if 'bundled_path' in tile:
            raise ValueError('地图瓦片需声明唯一下载地址')
        for url in tile_urls(tile):
            validate_url(url)
        total += tile['size']
    if total > max_bytes:
        raise ValueError('地图瓦片总大小超限')
    if 'pixel_sha256' in recipe and not valid_digest(recipe['pixel_sha256']):
        raise ValueError('地图像素校验值无效')
    return total


def _decode_tile(raw, tile_size):
    from PIL import Image

    is_webp = (
        len(raw) >= 30
        and raw[:4] == b'RIFF'
        and raw[8:12] == b'WEBP'
        and int.from_bytes(raw[4:8], 'little') + 8 == len(raw)
    )
    is_png = (
        len(raw) >= 33
        and raw[:8] == b'\x89PNG\r\n\x1a\n'
        and b'IEND' in raw[-16:]
    )
    if not (is_webp or is_png):
        raise ValueError('地图瓦片格式不符、声明长度不符或文件截断')
    expected_format = 'WEBP' if is_webp else 'PNG'
    try:
        with Image.open(io.BytesIO(raw)) as tile:
            if tile.format != expected_format or tile.size != (tile_size, tile_size) or getattr(tile, 'n_frames', 1) != 1:
                raise ValueError('地图瓦片编码、尺寸或帧数不符')
            tile.load()  # 必须完整解码，不启用截断容忍。
            return tile.convert('RGB')
    except (OSError, SyntaxError) as exc:
        raise ValueError('地图瓦片完整解码失败') from exc


def validated_tile(raw, tile, tile_size):
    """先核对字节身份再完整解码；调用方负责关闭返回的RGB图像。"""
    if len(raw) != tile['size'] or hashlib.sha256(raw).hexdigest() != tile['sha256']:
        raise ValueError('地图瓦片大小或SHA256校验不符')
    return _decode_tile(raw, tile_size)


class _PNGWriter:
    """限制输出体积，在编码写入时响应取消并计算最终文件身份。"""
    def __init__(self, handle, size, check_cancel):
        self.handle, self.size, self.check_cancel = handle, size, check_cancel
        self.count, self.digest = 0, hashlib.sha256()

    def write(self, data):
        self.check_cancel()
        self.count += len(data)
        if self.count > self.size:
            raise ValueError('地图PNG大小或SHA256与清单不符，请核对Pillow/PNG编码版本；未安装')
        result = self.handle.write(data)
        self.digest.update(data)
        return result

    def flush(self):
        self.handle.flush()


def assemble(entry, output, *, fetch_tile, check_cancel, phase):
    """fetch_tile只取受信源；每块先验size/hash再解码，最终PNG仍须exact校验。"""
    from PIL import Image

    recipe = entry['tiles']
    check_cancel()
    with Image.new('RGB', (recipe['width'], recipe['height'])) as image:
        phase('downloading')
        for tile in recipe['files']:
            check_cancel()
            raw = fetch_tile(tile)
            check_cancel()
            with validated_tile(raw, tile, recipe['tile_size']) as decoded:
                image.paste(decoded, (tile['x'] * recipe['tile_size'], tile['y'] * recipe['tile_size']))
            check_cancel()
        phase('assembling')
        if 'pixel_sha256' in recipe:
            digest = hashlib.sha256()
            # RGB、从左到右/从上到下；分带避免再复制一份8192全图。
            for y in range(0, image.height, 64):
                check_cancel()
                with image.crop((0, y, image.width, min(y + 64, image.height))) as band:
                    digest.update(band.tobytes())
            if digest.hexdigest() != recipe['pixel_sha256']:
                raise ValueError('地图RGB像素SHA256校验不符')
        check_cancel()
        has_pixel_digest = 'pixel_sha256' in recipe
        max_png_bytes = max(entry['size'] * 2, 256 * 1024 * 1024) if has_pixel_digest else entry['size']
        with output.open('xb') as handle:
            writer = _PNGWriter(handle, max_png_bytes, check_cancel)
            image.save(writer, format='PNG', compress_level=3)
        phase('verifying')
        check_cancel()
        if has_pixel_digest:
            if writer.count <= 0:
                raise ValueError('地图PNG生成为空；未安装')
        elif writer.count != entry['size'] or writer.digest.hexdigest() != entry['sha256']:
            raise ValueError('地图PNG大小或SHA256与清单不符，请核对Pillow/PNG编码版本；未安装')
