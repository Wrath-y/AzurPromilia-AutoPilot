"""生成v4打包图片清单与可视化对照表；枚举交付包内全部图片，输出到 image-review/。"""
from pathlib import Path
import json, hashlib
from PIL import Image, ImageDraw, ImageFont

BUNDLE = Path(r'D:\Code\Project-SPECIALkibo\APAP-GitHub-Source\out\exe-release-i1jegz56\final-delivery-5\APAP-Windows-x64-实机测试-v5')
OUT = Path(r'D:\Code\Project-SPECIALkibo\APAP-GitHub-Source\out\exe-release-i1jegz56\final-delivery-5\image-review')
IMG_EXT = {'.png', '.webp', '.jpg', '.jpeg', '.ico'}
USER_CAPTURE = {'arrow_sprite_bgr.png', 'arrow_sprite_alpha.png', 'egg_icon_rgba.png',
                'special_kibo_core8_source.png', 'bigmap_arrow_south.png',
                'bigmap_arrow_south_mask.png', 'minimap_arrow_south.png', 'char_button-1.png'}

def origin(rel: str) -> str:
    name = rel.rsplit('/', 1)[-1]
    if rel.startswith(('assets/images/', 'assets/map/')) and name in USER_CAPTURE:
        return 'user_capture'
    # 冻结包内的模块相对副本（_internal/assets/map）与数据根来源相同。
    if rel.startswith('_internal/assets/map/') and name in USER_CAPTURE:
        return 'user_capture'
    if rel.startswith('assets/'):
        return 'map_website'
    if rel.startswith(('_internal/assets/brand/', '_internal/frontend/dist/')):
        return 'program'
    return 'program'

rows = []
for path in sorted(BUNDLE.rglob('*')):
    if not path.is_file() or path.suffix.lower() not in IMG_EXT:
        continue
    rel = path.relative_to(BUNDLE).as_posix()
    raw = path.read_bytes()
    rows.append({'file': rel, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
                 'origin': origin(rel)})
OUT.mkdir(parents=True, exist_ok=True)
(OUT / '打包图片清单.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
print('清单', len(rows), '张')
from collections import Counter
print(Counter(r['origin'] for r in rows))

try:
    FONT = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 13)
    BIG = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 18)
except Exception:
    FONT = BIG = ImageFont.load_default()

def sheet(tiles, path, title, pad=6):
    tiles = [(im, label) for im, label in tiles if isinstance(im, Image.Image)]
    if not tiles:
        print('skip(empty)', path.name); return
    tw = max(im.width for im, _ in tiles); th = max(im.height for im, _ in tiles)
    lh = 22; cols = min(len(tiles), 8); rowsn = (len(tiles) + cols - 1) // cols
    W = cols * (tw + pad * 2) + pad; H = rowsn * (th + lh + pad * 2) + pad + 30
    s = Image.new('RGB', (W, H), (24, 26, 30)); d = ImageDraw.Draw(s)
    d.text((pad, 8), title, fill=(220, 230, 240), font=BIG)
    for i, (im, label) in enumerate(tiles):
        cx = pad + (i % cols) * (tw + pad * 2); cy = 30 + (i // cols) * (th + lh + pad * 2)
        tile = Image.new('RGB', (tw, th), (250, 250, 250) if i % 2 == 0 else (235, 238, 242))
        rgba = im.convert('RGBA')
        tile.paste(rgba, ((tw - rgba.width) // 2, (th - rgba.height) // 2), rgba)
        s.paste(tile, (cx, cy))
        d.text((cx, cy + th + 2), label, fill=(180, 190, 200), font=FONT)
    s.save(path)
    print('OK', path.name, s.size, 'tiles', len(tiles))

ORIG = OUT / '原图'
refs = ['arrow_sprite_bgr.png', 'arrow_sprite_alpha.png', 'egg_icon_rgba.png',
        'special_kibo_core8_source.png', 'bigmap_arrow_south.png', 'bigmap_arrow_south_mask.png',
        'minimap_arrow_south.png', 'char_button-1.png']
tiles = []
for name in refs:
    p = BUNDLE / 'assets/map' / name
    if not p.exists():
        p = BUNDLE / 'assets/images' / name
    if not p.exists():
        print('MISS', name); continue
    im = Image.open(p)
    tiles.append((im.resize((im.width * 8, im.height * 8), Image.NEAREST),
                  f'{name}（原图{im.width}×{im.height}）'))
    d = ORIG / '程序识别资产'; d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(p.read_bytes())
sheet(tiles, OUT / '对照表-1-识别参考图-放大8倍.png',
      '识别参考图（箭头精灵/蛋图标/特殊奇波模板/南方箭头）——原图尺寸见标签')

tiles = []
d2 = ORIG / '数据根随包'
for p in sorted((BUNDLE / 'assets/map/portraits').iterdir()):
    if p.suffix.lower() not in IMG_EXT: continue
    tiles.append((Image.open(p), p.name[:20]))
    d = d2 / 'portraits'; d.mkdir(parents=True, exist_ok=True)
    if not (d / p.name).exists():
        (d / p.name).write_bytes(p.read_bytes())
for name in ('egg.webp', 'special.webp'):
    p = BUNDLE / 'assets/map' / name
    if p.exists():
        tiles.append((Image.open(p), name))
        if not (d2 / name).exists():
            (d2 / name).write_bytes(p.read_bytes())
sheet(tiles, OUT / '对照表-2-栖息地与发现小地图图标.png',
      '小地图图标（栖息地头像/蛋/特殊奇波）——共%d张' % len(tiles))

tiles = []
for rel in ('assets/images/char_button-1.png', '_internal/assets/brand/apap.ico',
            '_internal/frontend/dist/apap-icon.png'):
    p = BUNDLE / rel
    if p.exists():
        try: im = Image.open(p)
        except Exception: continue
        tiles.append((im, rel.rsplit('/', 1)[-1]))
        d = ORIG / '品牌与前端'; d.mkdir(parents=True, exist_ok=True)
        if not (d / p.name).exists():
            (d / p.name).write_bytes(p.read_bytes())
sheet(tiles, OUT / '对照表-3-模板与品牌图标.png', '启动模板与品牌图标')

md = [' # 打包图片清单（v4交付包，共%d张）' % len(rows), '',
      '| 文件 | 大小B | origin | sha256前16 |', '|---|---|---|---|']
for r in rows:
    md.append('| %s | %d | %s | %s |' % (r['file'], r['bytes'], r['origin'], r['sha256'][:16]))
md += ['',
       'origin=user_capture 为游戏画面截图/提取的识别参考（含箭头精灵成对bgr+alpha、南方箭头参考+掩膜、蛋图标、特殊奇波8×8模板、启动按钮模板）；',
       'origin=map_website 为地图来源网站图（栖息地与发现小地图图标）；',
       'origin=program 为软件品牌与前端图标。品牌图权利记录见 assets/brand/apap-source.json（not_approved）。',
       '', '## 查看方式', '',
       '- 对照表PNG：本目录下三张，直接打开看全貌（对照表-1把小图放大8倍便于检查是否残缺）。',
       '- 原图/：按类别保存的原始文件，可逐张打开。',
       '- 打包图片清单.json：机器可读全量清单（含完整sha256）。']
md[0] = md[0].replace(' # ', '# ')
(OUT / '打包图片清单.md').write_text('\n'.join(md), encoding='utf-8')
print('MD done')
