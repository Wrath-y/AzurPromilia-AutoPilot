"""下载用户指定网站的目录头像；串行有界，只写全新素材目录，保留来源哈希。"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('素材目录已存在，不覆盖')
    keys = set()
    for mid in ('felis', 'sprout_valley'):
        doc = json.loads((args.catalog / f'{mid}.json').read_text(encoding='utf-8'))
        keys.update(row['portrait_key'] for row in doc['species'])
    if len(keys) > 512 or any(not re.fullmatch(r'tex_icon_pet_[0-9]+_[0-9]+', key) for key in keys):
        raise ValueError('头像目录非法或过大')
    args.output.mkdir(parents=True, exist_ok=False)
    entries, errors, total = {}, [], 0
    targets = [(key, f'https://ap-map.csxylic.com/icons/pet_pixels/{key}.png') for key in sorted(keys)]
    targets += [('egg', 'https://ap-map.csxylic.com/icons/individual/tex_icon_mapnode_kiboegg.webp'),
                ('special', 'https://ap-map.csxylic.com/icons/individual/tex_icon_mapnode_mutant_kibo.webp')]
    for key, url in targets:
        try:
            request = Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://ap-map.csxylic.com/'})
            with urlopen(request, timeout=20) as response:
                if response.geturl() != url:
                    raise ValueError('不接受跨地址重定向')
                raw = response.read(1024 * 1024 + 1)
            png = raw.startswith(b'\x89PNG\r\n\x1a\n')
            webp = raw.startswith(b'RIFF') and raw[8:12] == b'WEBP'
            if not 0 < len(raw) <= 1024 * 1024 or not (png or webp):
                raise ValueError('图片格式或大小不符')
            total += len(raw)
            if total > 64 * 1024 * 1024:
                raise ValueError('下载总量超过64MiB')
            name = key + ('.png' if png else '.webp')
            (args.output / name).open('xb').write(raw)
            entries[key] = dict(path=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                                media_type='image/png' if png else 'image/webp', source_url=url)
        except Exception as exc:
            errors.append(dict(key=key, url=url, error=type(exc).__name__, detail=str(exc)[:200]))
        time.sleep(.04)
    manifest = dict(schema=1, source_url='https://ap-map.csxylic.com/',
        usage='user_requested_local_reference', redistribution='not_approved',
        assets=entries, errors=errors, total_bytes=total)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(downloaded=len(entries), failed=len(errors), total_bytes=total, errors=errors), ensure_ascii=False))
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
