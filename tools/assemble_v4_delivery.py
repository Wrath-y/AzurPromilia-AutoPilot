"""组装v4交付：复制就绪包、打zip、SHA256与验收记录；只读源包，不改批准状态。"""
from pathlib import Path
import hashlib, json, shutil, zipfile

ROOT = Path(r'D:\Code\Project-SPECIALkibo\APAP-Release-exe-release-i1jegz56')
READY = ROOT / 'out' / 'APAP-v4-ready'
DEST = Path(r'D:\Code\Project-SPECIALkibo\APAP-GitHub-Source\out\exe-release-i1jegz56\final-delivery-4')
NAME = 'APAP-Windows-x64-实机测试-v4'

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

target = DEST / NAME
archive = DEST / (NAME + '.zip')
if not target.exists():
    DEST.mkdir(parents=True, exist_ok=True)
    print('复制就绪包…')
    shutil.copytree(READY, target)
files = sorted(p for p in target.rglob('*') if p.is_file())
print('文件数', len(files))

if not archive.exists():
    print('打zip…')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in files:
            zf.write(path, NAME / path.relative_to(target))
print('zip完成', archive.stat().st_size, 'bytes')

exes = {p.name: sha256_file(p) for p in target.glob('*.exe')}
lines = [f'{sha256_file(archive)}  {NAME}.zip ({archive.stat().st_size} bytes)']
for name in sorted(exes):
    path = target / name
    lines.append(f'{exes[name]}  {name} ({path.stat().st_size} bytes)')
(DEST / 'SHA256.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')

import subprocess
commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                        text=True, encoding='utf-8', errors='replace').stdout.strip()
record = {
    'commit': commit,
    'archive': str(archive),
    'bytes': archive.stat().st_size,
    'sha256': sha256_file(archive),
    'builtin_files': 180,
    'program_assets_in_internal': ['arrow_sprite_bgr.png', 'arrow_sprite_alpha.png',
        'egg_icon_rgba.png', 'special_kibo_core8_source.png',
        'bigmap_arrow_south.png', 'bigmap_arrow_south_mask.png'],
    'lang_files_in_internal': ['patrol.json', 'home.json', 'example.json'],
    'fixes': [
        '首次真实起飞确认弹窗（Segmented双击/长按，确认后写_起飞方式已确认再启动；后端requires_takeoff_setup门兜底）',
        '设置页非隐藏drop_down≤3选项改为分段选择滑块（>3选项保持下拉）',
        '箭头精灵等6个程序识别资产随EXE打包（_internal/assets/map）+ 预检拦截缺失',
        'OCR语言文件随包（assets/lang）+ 面板循环3次快速停止（承接v3）',
        '重启按钮（承接v3）',
    ],
    'verified': {
        'ci_equivalent': '16模式全部通过+前端typecheck/lint/build',
        'browser_ui': '522+538项检查通过（含起飞弹窗未破坏演示流）',
        'frozen_download': {
            'tiles': '512/512', 'seconds': 24.1, 'speed_bps': 784502,
            'maps_sha256': {
                'felis': '1ad56a5794130c507f1fb130bef639c9714d69e42e0fa96999a24a4da12d540b',
                'sprout_valley': '6ca421be2bda517be05fef9638bc88d1a4782028409fb14334f16f5c4f062074'},
            'routes': {'felis': 12, 'sprout_valley': 12},
            'navigation_decode': '弗利斯城邦 8192×8192×3', 'preflight_ok': True},
    },
    'real_game_tested': False,
    'commercial_status': 'unapproved',
}
(DEST / '验收记录.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                    encoding='utf-8')
print('验收记录与SHA256完成')
