"""从用户指定的透明原图导出应用图标；不改变素材授权状态。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    targets = [root / 'assets/brand/apap-icon.png', root / 'assets/brand/apap.ico',
               root / 'frontend/public/apap-icon.png', root / 'frontend/public/apap.ico',
               root / 'assets/brand/apap-source.json']
    if any(path.exists() for path in targets):
        raise SystemExit('目标已存在，拒绝覆盖')
    with Image.open(args.source) as original:
        image = original.convert('RGBA')
        if image.getchannel('A').getextrema()[0] == 255:
            raise SystemExit('需要透明背景原图')
        canvas = Image.new('RGBA', (512, 512))
        image.thumbnail((496, 496), Image.Resampling.LANCZOS)
        canvas.alpha_composite(image, ((512-image.width)//2, (512-image.height)//2))
        for target in (targets[0], targets[2]):
            target.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(target)
        for target in (targets[1], targets[3]):
            canvas.save(target, sizes=[(s, s) for s in (16, 20, 24, 32, 48, 64, 128, 256)])
    manifest = dict(schema=1, source_name=args.source.name,
        source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        source_alpha_preserved=True, redistribution='not_approved',
        scope='用户指定的本机品牌素材；不代表拥有著作权或已获得公开再分发许可',
        files=[dict(path=path.relative_to(root).as_posix(),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in targets[:-1]])
    targets[-1].write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('已导出透明PNG和8尺寸ICO；素材分发状态仍为not_approved')


if __name__ == '__main__':
    main()
