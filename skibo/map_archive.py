"""地图瓦片ZIP：仅受调用方控制的网络、身份绑定续传和不落地解包读取。"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import ssl
import stat
import struct
from urllib.error import HTTPError, URLError
import zipfile

from skibo.map_download import MAX_TILE_BYTES, MAX_TILES, valid_digest, validate_recipe

CHUNK = 128 * 1024
MAX_ARCHIVE_BYTES = MAX_TILES * MAX_TILE_BYTES + 128 * 1024
ATTEMPTS_PER_URL = 3
RETRY_HTTP = frozenset({429, 500, 502, 503, 504})


class ArchiveUnavailable(ValueError):
    """候选归档暂不可用；调用方可明确退回原瓦片下载，不泄漏地址或凭据。"""


class _TransferError(Exception):
    pass


def validate_archive(recipe, *, validate_url, max_bytes):
    """recipe是entry['tiles']；空urls是本地专用身份，不代表可匿名下载。"""
    if not isinstance(recipe, dict):
        raise ValueError('地图瓦片配方无效')
    if 'archive' not in recipe:
        return 0
    archive = recipe['archive']
    if (not isinstance(archive, dict) or type(archive.get('size')) is not int
            or not 0 < archive['size'] <= min(max_bytes, MAX_ARCHIVE_BYTES)
            or not valid_digest(archive.get('sha256'))):
        raise ValueError('地图归档大小或SHA256无效')
    urls = archive.get('urls', [])
    if (not isinstance(urls, list) or len(urls) > 8
            or any(not isinstance(url, str) or not url for url in urls)
            or len(set(urls)) != len(urls) or 'url' in archive or 'bundled_path' in archive):
        raise ValueError('地图归档候选地址无效')
    for url in urls:
        validate_url(url)
    return archive['size']


def _linked(path):
    return path.is_symlink() or getattr(path, 'is_junction', lambda: False)()


def _plain_path(path):
    path = Path(path).absolute()
    if any(_linked(part) for part in (path, *path.parents)):
        raise ValueError('地图归档路径不可包含链接')
    return path


def _matches(path, size, digest, check_cancel):
    if not path.is_file() or path.stat().st_size != size:
        return False
    actual = hashlib.sha256()
    with path.open('rb') as handle:
        while True:
            check_cancel()
            chunk = handle.read(CHUNK)
            if not chunk:
                break
            actual.update(chunk)
    check_cancel()
    return actual.hexdigest() == digest


def _strong_etag(value):
    # RFC 9110 opaque-tag；弱标签和控制字符不能用于If-Range。
    return (isinstance(value, str) and len(value) <= 1024
            and re.fullmatch(r'"[\x21\x23-\x7e\x80-\xff]*"', value) is not None)


def _header(headers, name):
    if headers is None:
        return None
    values = [value for key, value in headers.items() if key.lower() == name.lower()]
    if len(values) > 1:
        raise _TransferError('地图归档响应头重复')
    return values[0] if values else None


def _fingerprint(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _cause(exc):
    for _ in range(8):
        if isinstance(exc, URLError) and not isinstance(exc, HTTPError) and isinstance(exc.reason, BaseException):
            exc = exc.reason
        else:
            break
    return exc


def _retryable(exc):
    cause = _cause(exc)
    if isinstance(cause, (ssl.SSLEOFError, ssl.SSLZeroReturnError)):
        return True
    if isinstance(cause, (InterruptedError, ValueError, ssl.SSLError, PermissionError, FileNotFoundError)):
        return False
    if isinstance(cause, HTTPError):
        return cause.code in RETRY_HTTP
    return isinstance(cause, (OSError, URLError))


def download_archive(archive, cache_dir, *, open_url, validate_url, check_cancel, progress):
    """open_url(url, headers)提供CM；进度为绝对量，重下/换线可回退到0。"""
    validate_archive({'archive': archive}, validate_url=validate_url, max_bytes=MAX_ARCHIVE_BYTES)
    check_cancel()
    root = _plain_path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    size, digest = archive['size'], archive['sha256']
    final = _plain_path(root / (digest + '.zip'))
    part = _plain_path(root / (digest + '.part'))
    metadata = _plain_path(root / (digest + '.resume.json'))
    if _matches(final, size, digest, check_cancel):
        progress(size, size)
        return final
    if not archive.get('urls'):
        raise ArchiveUnavailable('地图归档未配置可下载地址，可改用逐块下载。')

    def clear():
        part.unlink(missing_ok=True)
        metadata.unlink(missing_ok=True)

    def promote():
        check_cancel()
        part.replace(final)
        metadata.unlink(missing_ok=True)
        progress(size, size)
        return final

    for url in archive['urls']:
        check_cancel()
        validate_url(url)
        for _ in range(ATTEMPTS_PER_URL):
            check_cancel()
            saved = {}
            if metadata.is_file() and metadata.stat().st_size <= 4096:
                try:
                    saved = json.loads(metadata.read_text(encoding='utf-8'))
                except (OSError, ValueError, UnicodeError):
                    saved = {}
            if not isinstance(saved, dict):
                saved = {}
            prefix = part.stat().st_size if part.is_file() else 0
            if prefix == size and _matches(part, size, digest, check_cancel):
                return promote()
            if (not 0 < prefix <= size or saved.get('source') != _fingerprint(url)
                    or not _strong_etag(saved.get('etag')) or not valid_digest(saved.get('final'))):
                clear()
                prefix = 0
                saved = {}
            progress(prefix, size)
            headers = {'Accept-Encoding': 'identity'}
            if prefix:
                headers.update({'Range': f'bytes={prefix}-', 'If-Range': saved['etag']})
            try:
                try:
                    response = open_url(url, headers)
                except HTTPError as exc:
                    try:
                        # urllib将416作为异常；仍只允许完整、正确身份的文件。
                        if exc.code == 416:
                            validate_url(exc.geturl())
                            if (_header(exc.headers, 'Content-Range') == f'bytes */{size}'
                                    and _matches(part, size, digest, check_cancel)):
                                return promote()
                            clear()
                            continue
                        raise
                    finally:
                        exc.close()
                with response:
                    check_cancel()
                    final_url = response.geturl()
                    validate_url(final_url)
                    status = response.status
                    if status == 416:
                        if (_header(response.headers, 'Content-Range') == f'bytes */{size}'
                                and _matches(part, size, digest, check_cancel)):
                            return promote()
                        clear()
                        continue
                    if status not in (200, 206):
                        if status in RETRY_HTTP:
                            raise _TransferError('地图归档服务暂不可用')
                        break
                    encoding = _header(response.headers, 'Content-Encoding')
                    if encoding not in (None, '', 'identity'):
                        raise _TransferError('地图归档响应编码不符')
                    etag = _header(response.headers, 'ETag')
                    if status == 206:
                        expected = f'bytes {prefix}-{size - 1}/{size}'
                        if (not prefix or _header(response.headers, 'Content-Range') != expected
                                or not _strong_etag(etag) or etag != saved.get('etag')
                                or _fingerprint(final_url) != saved.get('final')):
                            clear()
                            raise _TransferError('地图归档续传身份或范围不符')
                    else:
                        # If-Range不匹配/不支持Range时返回200，绝不追加旧前缀。
                        if _header(response.headers, 'Content-Range') is not None:
                            raise _TransferError('地图归档完整响应范围不符')
                        prefix = 0
                        clear()
                        progress(0, size)
                    length = _header(response.headers, 'Content-Length')
                    if length is not None and (not isinstance(length, str) or not re.fullmatch(r'[0-9]+', length)
                                               or int(length) != size - prefix):
                        clear()
                        raise _TransferError('地图归档响应长度不符')
                    saved = {'source': _fingerprint(url), 'final': _fingerprint(final_url), 'etag': etag}
                    if _strong_etag(etag):
                        metadata.write_text(json.dumps(saved, sort_keys=True), encoding='utf-8')
                    count = prefix
                    with part.open('ab' if prefix else 'wb') as handle:
                        while True:
                            check_cancel()
                            chunk = response.read(min(CHUNK, size - count + 1))
                            check_cancel()
                            if not chunk:
                                break
                            if count + len(chunk) > size:
                                handle.close()
                                clear()
                                raise _TransferError('地图归档响应超出声明大小')
                            handle.write(chunk)
                            count += len(chunk)
                            progress(count, size)
                    if count != size:
                        raise _TransferError('地图归档响应截断')
                if not _matches(part, size, digest, check_cancel):
                    clear()
                    break  # 完整错误身份不在同一线路反复请求。
                return promote()
            except InterruptedError:
                raise
            except _TransferError:
                continue
            except (OSError, URLError) as exc:
                cause = _cause(exc)
                if isinstance(cause, InterruptedError):
                    raise
                if isinstance(cause, ssl.SSLError):
                    # SSLCertVerificationError同时是ValueError；证书/协议错误绝不重试，
                    # 只有明确的TLS断流（SSLEOF/ZeroReturn）可继续尝试。
                    if not _retryable(exc):
                        break
                elif isinstance(cause, ValueError):
                    raise cause
                elif not _retryable(exc):
                    break
    raise ArchiveUnavailable('地图归档下载未完成或校验失败，可改用逐块下载。')


def _directory(handle, expected_count):
    """先限中央目录再交给zipfile，拒绝多卷、ZIP64、前后缀与目录膨胀。"""
    handle.seek(0, 2)
    length = handle.tell()
    if length < 22:
        raise ValueError('地图ZIP目录无效')
    handle.seek(length - 22)
    fields = struct.unpack('<4s4H2LH', handle.read(22))
    signature, disk, directory_disk, disk_count, count, directory_size, offset, comment = fields
    if (signature != b'PK\x05\x06' or disk or directory_disk or comment
            or disk_count != count or count != expected_count
            or directory_size > expected_count * 512 or offset + directory_size + 22 != length):
        raise ValueError('地图ZIP目录数量、范围或格式不符')
    return offset


@contextmanager
def archive_source(entry, path, check_cancel=lambda: None):
    """不extractall；仅暴露配方中tiles/{x}_{y}.webp的有界读取函数。"""
    recipe = entry['tiles']
    validate_recipe(entry, validate_url=lambda url: None, max_bytes=MAX_ARCHIVE_BYTES)
    validate_archive(recipe, validate_url=lambda url: None, max_bytes=MAX_ARCHIVE_BYTES)
    path = _plain_path(path)
    check_cancel()
    tiles = {f"tiles/{tile['x']}_{tile['y']}.webp": tile for tile in recipe['files']}
    if path.stat().st_size > sum(tile['size'] for tile in tiles.values()) + 128 * 1024:
        raise ValueError('地图ZIP体积超出瓦片与目录上限')
    if 'archive' in recipe and not _matches(path, recipe['archive']['size'], recipe['archive']['sha256'], check_cancel):
        raise ValueError('地图ZIP大小或SHA256校验不符')
    try:
        with path.open('rb') as handle:
            directory_offset = _directory(handle, len(tiles))
            handle.seek(0)
            with zipfile.ZipFile(handle, 'r') as archive:
                infos = archive.infolist()
                if len(infos) != len(tiles) or len({info.filename for info in infos}) != len(tiles):
                    raise ValueError('地图ZIP含重复或额外条目')
                offset = 0
                members = {}
                for info in sorted(infos, key=lambda item: item.header_offset):
                    check_cancel()
                    tile = tiles.get(info.filename)
                    mode = stat.S_IFMT(info.external_attr >> 16)
                    if (tile is None or info.orig_filename != info.filename or info.is_dir()
                            or info.flag_bits & ~0x800 or info.compress_type != zipfile.ZIP_STORED
                            or info.file_size != tile['size'] or info.compress_size != tile['size']
                            or mode not in (0, stat.S_IFREG) or info.external_attr & 0x10
                            or info.extra or info.comment or info.volume or info.header_offset != offset):
                        raise ValueError('地图ZIP路径、类型、编码或大小不符')
                    handle.seek(offset)
                    header = handle.read(30)
                    if len(header) != 30:
                        raise ValueError('地图ZIP本地头截断')
                    fields = struct.unpack('<4s5H3L2H', header)
                    sig, version, flags, method, _, _, crc, compressed, uncompressed, name_size, extra_size = fields
                    name = info.filename.encode('utf-8' if flags & 0x800 else 'ascii')
                    if (sig != b'PK\x03\x04' or version > 20 or flags != info.flag_bits or method != 0
                            or crc != info.CRC or compressed != tile['size'] or uncompressed != tile['size']
                            or name_size != len(name) or extra_size or handle.read(name_size) != name):
                        raise ValueError('地图ZIP本地头与目录不一致')
                    offset += 30 + name_size + tile['size']
                    if offset > directory_offset:
                        raise ValueError('地图ZIP条目重叠或越界')
                    members[info.filename] = info
                if offset != directory_offset:
                    raise ValueError('地图ZIP含额外数据')

                def fetch_tile(tile):
                    check_cancel()
                    name = f"tiles/{tile.get('x')}_{tile.get('y')}.webp"
                    known = tiles.get(name)
                    if known is None or any(tile.get(key) != known[key] for key in ('x', 'y', 'size', 'sha256')):
                        raise ValueError('地图ZIP读取条目不在配方内')
                    try:
                        with archive.open(members[name], 'r') as member:
                            raw = member.read(known['size'] + 1)
                    except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
                        raise ValueError('地图ZIP瓦片读取失败') from exc
                    check_cancel()
                    if len(raw) != known['size'] or hashlib.sha256(raw).hexdigest() != known['sha256']:
                        raise ValueError('地图ZIP瓦片大小或SHA256校验不符')
                    return raw

                yield fetch_tile
    except (zipfile.BadZipFile, zipfile.LargeZipFile, struct.error, UnicodeError) as exc:
        raise ValueError('地图ZIP结构无效') from exc
