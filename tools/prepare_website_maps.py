"""显式下载网站两图的固定瓦片，逐图拼接；仅生成新本机资源，不更改导航。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from PIL import Image

MAPS = {'felis': '101000', 'sprout_valley': '100000'}
HOST = 'ap-tiles.csxylic.com'


def _valid_tile(raw):
    """RIFF声明长度必须与实际字节一致且可解码，杜绝截断文件进入拼图。"""
    if len(raw) < 30 or raw[:4] != b'RIFF' or raw[8:12] != b'WEBP':
        return False
    if int.from_bytes(raw[4:8], 'little') + 8 != len(raw):
        return False
    try:
        with Image.open(io.BytesIO(raw)) as tile:
            tile.load()
            return tile.size == (512, 512)
    except OSError:
        return False


def prepare(output, assemble_only=False):
    output = Path(output).absolute()
    if not assemble_only and output.exists():
        raise ValueError('下载输出必须是新目录')
    output.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for mid, code in MAPS.items():
        folder = output / mid
        folder.mkdir(exist_ok=True)

        def download(position):
            x, y = position
            url = f'https://{HOST}/{code}/4/{x}_{y}.webp'
            path = folder / f'{x}_{y}.webp'
            for attempt in range(4):
                try:
                    if attempt == 0 and path.exists():
                        raw = path.read_bytes()
                        if _valid_tile(raw):
                            return dict(x=x, y=y, url=url, path=f'{mid}/{path.name}', size=len(raw),
                                        sha256=hashlib.sha256(raw).hexdigest())
                    with urlopen(Request(url, headers={'User-Agent': 'APAP-resource-check/0.1'}), timeout=20) as response:
                        final = urlsplit(response.url)
                        if final.scheme != 'https' or final.hostname != HOST or final.port not in (None, 443):
                            raise ValueError('瓦片跳转到非预期来源')
                        raw = response.read(2 * 1024 * 1024 + 1)
                        if len(raw) > 2 * 1024 * 1024 or response.headers.get_content_type() != 'image/webp':
                            raise ValueError('瓦片响应大小或类型不符')
                        if not _valid_tile(raw):
                            raise ValueError('瓦片声明长度与实际不符或无法解码')
                    with path.open('wb') as handle:
                        handle.write(raw)
                    return dict(x=x, y=y, url=url, path=f'{mid}/{path.name}', size=len(raw),
                                sha256=hashlib.sha256(raw).hexdigest())
                except (OSError, TimeoutError, ValueError):
                    if attempt == 3:
                        raise
                    time.sleep(attempt + 1)
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = []
            for row in pool.map(download, ((x, y) for y in range(16) for x in range(16))):
                rows.append(row)
                if len(rows) % 32 == 0:
                    print(f'{mid}: {len(rows)}/256', flush=True)
        (folder / 'tiles-manifest.json').write_text(
            json.dumps(dict(schema=1, source_url='https://ap-map.csxylic.com/', files=rows), indent=2) + '\n',
            encoding='utf-8')
        image = Image.new('RGB', (8192, 8192))
        for row in rows:
            with Image.open(output / row['path']) as tile:
                if tile.format != 'WEBP' or tile.size != (512, 512):
                    raise ValueError('瓦片编码或尺寸不符')
                image.paste(tile.convert('RGB'), (row['x'] * 512, row['y'] * 512))
        destination = output / f'{mid}.png'
        image.save(destination, compress_level=3)
        image.close()
        digest = hashlib.sha256()
        with destination.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        all_rows.append(dict(path=destination.name, size=destination.stat().st_size,
                             sha256=digest.hexdigest(), origin='map_website',
                             source_url='https://ap-map.csxylic.com/', tile_manifest=f'{mid}/tiles-manifest.json',
                             redistribution='not_approved', compatibility='requires_independent_validation'))
        print(f'{mid}: assembled', flush=True)
    (output / 'maps-manifest.json').write_text(json.dumps(dict(schema=1, files=all_rows), indent=2) + '\n', encoding='utf-8')
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--assemble-only', action='store_true', help='复用已下载瓦片校验后拼图；缺失或损坏的瓦片会重新下载')
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, assemble_only=args.assemble_only), ensure_ascii=False))


if __name__ == '__main__':
    main()
