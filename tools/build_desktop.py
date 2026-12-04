"""构建新的目录式本地验收包；不复制用户数据，不发布，不修改商业批准状态。"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
PRODUCT_NAME = 'AzurPromilia-AutoPilot'
LEGACY_PRODUCT_NAME = 'SPECIAL-Kibo-Scan'
# 最小启动/构建合同；其余项目Python源码仍按原有三个代码目录收集。
REQUIRED_INPUTS = (
    'app_desktop.py', 'LICENSE', 'NOTICE', 'LICENSE_SCOPE.md',
    'LICENSES/collection-manifest.json', 'pyproject.toml', 'uv.lock', 'frontend/package.json',
    'frontend/package-lock.json', 'packaging/desktop.spec', 'tools/build_desktop.py',
    'resources/setup-catalog.json', 'skibo/resource_setup.py', 'release-policy.json',
    'special_kibo_outputs/patrol_routes_baseline.json',
    'frontend/dist/index.html', 'skibo/desktop.py', 'skibo/desktop_network.py',
    'skibo/desktop_clr.py', 'skibo/desktop_chrome.py', 'skibo/desktop_close.py',
    'skibo/runtime_identity.py', 'skibo/engine.py', 'skibo/live_setup.py',
    'skibo/hud_host.py', 'skibo/hud_model.py', 'skibo/hud_render.py',
    'skibo/hud_surface.py', 'skibo/patrol_hud.py',
    'skibo/server/app.py', 'skibo/server/api.py', 'skibo/server/contract.py',
    'skibo/server/mock_runtime.py', 'skibo/server/event_loop.py', 'skibo/server/events.py',
    'assets/lang/patrol.json', 'assets/lang/home.json', 'assets/lang/example.json',
    # 模块相对读取的程序资产（arrow.py/arrow_heading.py/bigmap_marker.py/
    # minimap_special_icon.py/actual_special_kibo.py），随程序进 _internal，
    # 不在用户数据目录：缺失会让推荐导航/蛋检测/箭头bank在起飞后崩溃。
    'assets/map/arrow_sprite_bgr.png', 'assets/map/arrow_sprite_alpha.png',
    'assets/map/egg_icon_rgba.png', 'assets/map/special_kibo_core8_source.png',
    'assets/map/special_world_buoy_rgba.png', 'assets/map/egg_world_buoy_rgba.png',
    'assets/map/special_kibo_cnn.npz',
    'assets/map/bigmap_arrow_south.png', 'assets/map/bigmap_arrow_south_mask.png',
    'assets/map/heading_tinyconv_v1.xml', 'assets/map/heading_tinyconv_v1.bin',
    'assets/map/elevation/sprout_valley.json', 'assets/map/elevation/felis.json',
    'assets/map/official_tables/map_scale_and_tp.json',
    'assets/map/kibo_nameplate_ring.png',
    'assets/images/esc_menu_close_x.png',
)
PROGRAM_MAP_ASSETS = frozenset((
    'assets/map/arrow_sprite_bgr.png', 'assets/map/arrow_sprite_alpha.png',
    'assets/map/egg_icon_rgba.png', 'assets/map/special_kibo_core8_source.png',
    'assets/map/special_world_buoy_rgba.png', 'assets/map/egg_world_buoy_rgba.png',
    'assets/map/special_kibo_cnn.npz',
    'assets/map/bigmap_arrow_south.png', 'assets/map/bigmap_arrow_south_mask.png',
    'assets/map/heading_tinyconv_v1.xml', 'assets/map/heading_tinyconv_v1.bin',
    'assets/map/elevation/sprout_valley.json', 'assets/map/elevation/felis.json',
    'assets/map/official_tables/map_scale_and_tp.json',
    'assets/map/kibo_nameplate_ring.png',
    'assets/images/esc_menu_close_x.png',
))
RESOURCE_SUFFIXES = {'.ico', '.png', '.jpg', '.jpeg', '.webp', '.gif', '.svg', '.woff', '.woff2', '.ttf', '.otf', '.mp3'}


def forbidden_payload(relative):
    """按实际目录/依赖名拦截，不以ui/static等通用词误删当前源码。"""
    if not isinstance(relative, str) or not relative:
        return True
    normalized = relative.replace('\\', '/')
    parts = tuple(part.casefold() for part in normalized.split('/'))
    if any(part in ('', '.', '..') or ':' in part for part in parts):
        return True
    scoped = parts[1:] if parts[0] == '_internal' else parts
    if not scoped or '_internal' in scoped:
        return True
    suffix = Path(normalized).suffix.casefold()
    if scoped[0] in ('third-party', 'licenses'):
        return suffix in {'.exe', '.dll', '.pyd', '.onnx', '.pth', '.pt'}
    if scoped == ('special_kibo_outputs', 'patrol_routes_baseline.json'):
        return False  # 只豁免随包基线，不开放同目录用户数据。
    asset_path = normalized.split('/', 1)[1] if parts[0] == '_internal' else normalized
    if asset_path in PROGRAM_MAP_ASSETS:
        return False  # 模块相对读取的程序资产；缺失会让起飞后箭头/蛋检测崩溃。
    dependencies = ('pyside2', 'pyside6', 'pyqt5', 'pyqt6', 'shiboken2', 'shiboken6',
                    'qtpy', 'httpx', 'httpcore', 'certifi')
    return (any(part in {'configs', 'checkpoints', 'logs', 'cache', 'special_kibo_outputs', 'node_modules'} for part in scoped)
            or any(part == name or part.startswith(name + '-') or part.startswith(name + '.')
                   for part in scoped for name in dependencies)
            or any(part.startswith(('qt5', 'qt6')) and part.endswith(('.dll', '.pyd')) for part in scoped)
            or suffix in {'.onnx', '.pth', '.pt'}
            or any(scoped[index:index + 2] == ('assets', 'map') for index in range(len(scoped) - 1))
            or scoped[:2] in {('assets', 'map'), ('skibo', 'ui'), ('skibo', 'webui')})


def resource_failures(root, relatives, *, policy_root=None, local_brand=False):
    """素材只接受现有精确路径/哈希；用户指定使用不等于可再分发。"""
    resources = [value for value in relatives
                 if (value.startswith('assets/') and value != 'assets/brand/apap-source.json'
                     and not value.startswith('assets/lang/')
                     and value not in PROGRAM_MAP_ASSETS)
                 or (value.startswith('frontend/dist/') and Path(value).suffix.casefold() in RESOURCE_SUFFIXES)]
    if not resources:
        return []
    policy_root = policy_root or root
    try:
        policy = json.loads((policy_root / 'release-policy.json').read_text(encoding='utf-8'))
        pinned = {item['path']: item for item in policy['files']}
        provenance_path = policy_root / 'assets/brand/apap-source.json'
        provenance = json.loads(provenance_path.read_text(encoding='utf-8')) if provenance_path.is_file() else {}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return ['缺少可核对的素材权利/精确哈希记录：' + str(exc)]
    failures = []
    for relative in resources:
        item = pinned.get(relative, {})
        apap_paths = {'assets/brand/apap.ico', 'frontend/dist/apap.ico', 'frontend/dist/apap-icon.png'}
        apap = relative in apap_paths
        digest = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if local_brand and relative == 'frontend/dist/favicon.svg' and item.get('sha256') == digest and item.get('category') == 'brand-original':
            continue  # 仅本机构建保留已固定原图；不改变NOASSERTION或分发批准。
        if local_brand and apap:
            original = relative.replace('frontend/dist/', 'frontend/public/')
            source = next((entry for entry in provenance.get('files', []) if entry.get('path') == original), {})
            if source.get('sha256') == digest and provenance.get('redistribution') == 'not_approved':
                continue  # 仅本机使用，制品仍明确not_approved，不继承release白名单权利。
            failures.append('本机品牌来源/哈希不符：' + relative)
            continue
        if apap and (provenance.get('redistribution') != 'approved' or item.get('category') == 'brand-original'):
            failures.append('素材再分发未批准（不得冒充原创）：' + relative)
            continue
        if item.get('sha256') != digest or not item.get('license') or 'NOASSERTION' in item['license']:
            failures.append('素材不在精确许可/哈希白名单：' + relative)
    return failures


def validate_stage(root, relatives, *, local_brand=False):
    relatives = set(relatives)
    failures = ['缺少必要构建输入：' + value for value in REQUIRED_INPUTS if value not in relatives]
    failures += ['禁止构建输入：' + value for value in sorted(relatives) if forbidden_payload(value)]
    failures += resource_failures(root, relatives, local_brand=local_brand)
    if failures:
        raise RuntimeError('\n'.join(failures))


def stage_sources(target, *, local_brand=False):
    """先核输入与素材门，再复制；不接触用户运行数据。"""
    files = [ROOT / value for value in REQUIRED_INPUTS]
    for directory in ('src', 'skibo', 'viewer'):
        files.extend(path for path in (ROOT / directory).rglob('*.py')
                     if '__pycache__' not in path.parts
                     and path.relative_to(ROOT).parts[:2] not in {('skibo', 'ui'), ('skibo', 'webui')})
    files.extend(path for path in (ROOT / 'frontend/dist').rglob('*') if path.is_file())
    files.extend(path for path in (ROOT / 'LICENSES').rglob('*') if path.is_file())
    files = sorted(set(files))
    if local_brand and (ROOT / 'assets/brand/apap.ico').is_file():
        files += [ROOT / 'assets/brand/apap.ico', ROOT / 'assets/brand/apap-source.json']
        files = sorted(set(files))
    for source in files:
        if not source.is_file():
            raise RuntimeError('缺少必要构建输入：' + source.relative_to(ROOT).as_posix())
        for part in (source, *source.relative_to(ROOT).parents):
            path = part if part.is_absolute() else ROOT / part
            if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
                raise RuntimeError(f'不复制链接：{path}')
    validate_stage(ROOT, [source.relative_to(ROOT).as_posix() for source in files], local_brand=local_brand)
    for source in files:
        destination = target / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='out/ 下尚不存在的新目录，默认按时间创建')
    parser.add_argument('--offline', action='store_true', help='仅使用本机已缓存的锁定依赖，不联网安装')
    parser.add_argument('--local-brand', action='store_true', help='仅本机使用已记录哈希的APAP素材；仍not_approved，禁止作为分发批准')
    args = parser.parse_args()
    out = ROOT / 'out'
    out.mkdir(exist_ok=True)
    target = (args.output or out / ('desktop-' + time.strftime('%Y%m%d-%H%M%S'))).resolve()
    if target == out.resolve() or not target.is_relative_to(out.resolve()) or target.exists():
        raise SystemExit('构建输出须为项目 out/ 下尚不存在的新目录；拒绝覆盖或删除已有目录。')
    target.mkdir()
    stage = target / 'staging'
    stage.mkdir()
    stage_sources(stage, local_brand=args.local_brand)
    source_files = [{'path': path.relative_to(stage).as_posix(), 'size': path.stat().st_size,
                     'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                    for path in sorted(stage.rglob('*')) if path.is_file()]
    sys.path.insert(0, str(ROOT))
    from skibo.runtime_identity import make_build_info
    version = tomllib.loads((stage / 'pyproject.toml').read_text(encoding='utf-8'))['project']['version']
    build_info = make_build_info(version, source_files)
    build_info_path = target / 'build-info.json'
    build_info_path.write_text(json.dumps(build_info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['UV_PROJECT_ENVIRONMENT'] = str(target / 'build-env')
    # 干净环境只含运行依赖 + 构建组，不收 httpx / certifi 等测试依赖。
    env['UV_CONCURRENT_INSTALLS'] = '1'
    subprocess.run(['uv', 'sync', '--locked', '--no-dev', '--group', 'build', *(['--offline'] if args.offline else [])], cwd=stage, env=env, check=True)
    python = target / 'build-env/Scripts/python.exe'
    env['KIBO_STAGE_ROOT'] = str(stage)
    env['KIBO_BUILD_INFO'] = str(build_info_path)
    env['APAP_LOCAL_BRAND'] = '1' if args.local_brand else '0'
    subprocess.run([str(python), '-B', '-m', 'PyInstaller', '--noconfirm', '--clean',
        '--distpath', str(target / 'dist'), '--workpath', str(target / 'work'),
        str(stage / 'packaging/desktop.spec')], cwd=stage, env=env, check=True)
    bundle = target / 'dist' / PRODUCT_NAME
    notices = bundle / 'THIRD-PARTY'
    notices.mkdir()
    # 仅复制已存在的许可文本并记录来源；不把 metadata 当作法律清权。
    inventory_code = r"""
import json, sys, shutil
from importlib import metadata
from pathlib import Path
notices=Path(sys.argv[1]); distributions=[]
for d in metadata.distributions():
    name=d.metadata.get('Name', 'unknown'); licenses=[]
    for f in d.files or []:
        if '.dist-info/' in str(f).replace('\\','/') and any(part.lower().startswith(('license','copying','notice')) for part in f.parts):
            source=Path(d.locate_file(f)); destination=notices/name/Path(*f.parts[1:])
            if source.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source,destination)
                licenses.append(destination.relative_to(notices).as_posix())
    distributions.append({'name':name,'version':d.version,'license':d.metadata.get('License-Expression') or d.metadata.get('License') or 'NOASSERTION','license_files':licenses})
(notices/'build-environment.json').write_text(json.dumps({'scope':'构建环境分发清单，并非逐项确认已入包或商业放行','distributions':distributions},ensure_ascii=False,indent=2),encoding='utf-8')
"""
    subprocess.run([str(python), '-B', '-c', inventory_code, str(notices)], cwd=stage, env=env, check=True)
    # P2：追加前端生产包实际附带的通知；缺失正文只记录，不编造。
    frontend_notice = ROOT / 'docs/frontend/PRODUCTION-licenses.json'
    if frontend_notice.is_file():
        payload = json.loads(frontend_notice.read_text(encoding='utf-8'))
        shutil.copyfile(frontend_notice, notices / 'frontend-production.json')
        for package in payload['packages']:
            for item in package.get('license_files', []):
                source = (ROOT / 'frontend' / item['path']).resolve()
                if not source.is_relative_to((ROOT / 'frontend/node_modules').resolve()):
                    raise RuntimeError('前端许可证路径越界')
                if hashlib.sha256(source.read_bytes()).hexdigest() != item['sha256']:
                    raise RuntimeError('前端许可证哈希已变动，请重新核对清单')
                destination = notices / 'npm' / package['name'].replace('/', '__') / source.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
    python_notice = ROOT / 'docs/frontend/PYTHON-licenses.json'
    if python_notice.is_file():
        shutil.copyfile(python_notice, notices / 'new-python-components.json')
    shutil.copyfile(ROOT / 'docs/THIRD_PARTY.md', notices / 'PROJECT-THIRD-PARTY.md')
    shutil.copyfile(ROOT / 'docs/COMMERCIAL_RELEASE.md', notices / 'COMMERCIAL-BOUNDARY.md')
    (bundle / '工程验收说明.txt').write_text(
        '本包仅供本地工程验收，不代表已获商业发布授权。\n'
        '双击 AzurPromilia-AutoPilot.exe：MockRuntime 演示，不发送游戏输入。\n'
        '双击 APAP-实机.exe：请求管理员权限，进入真实界面，选地图和航线后点开始；不自动执行航线。\n'
        'AzurPromilia-AutoPilot-Admin.exe 为兼容入口，直接双击仍为演示。\n'
        '未附地图、点位、游戏素材或OCR权重；OCR代码与运行依赖已包含，用户须指定私有模型目录。\n'
        '用户可在 exe 同级 assets/map 放入自有授权地图，数据默认保存在 exe 旁；也可用 --data-root 指向可写目录。\n'
        '需要 Windows WebView2 Evergreen Runtime，缺失时会给出官方下载提示。\n'
        '不要把本工程验收包当成已许可的商业发行包。详见 THIRD-PARTY。\n', encoding='utf-8')
    shutil.copyfile(stage / 'release-policy.json', bundle / '_internal/release-policy.json')
    if (stage / 'assets/brand/apap-source.json').is_file():
        provenance = bundle / '_internal/assets/brand/apap-source.json'
        provenance.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(stage / 'assets/brand/apap-source.json', provenance)
    files=[]
    for path in sorted(bundle.rglob('*')):
        if path.is_file():
            files.append({'path':path.relative_to(bundle).as_posix(),'size':path.stat().st_size,
                          'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest={'schema':1,'commercial_status':'unapproved','scope':'本地工程验收目录包，不是发布批准',
              'local_brand':args.local_brand,'brand_redistribution':'not_approved' if args.local_brand else 'policy_checked',
              'build_info':build_info,'build_info_sha256':hashlib.sha256(build_info_path.read_bytes()).hexdigest(),
              'pyinstaller':'6.22.3','source_files':source_files,'files':files,'unavailable':['未经授权游戏素材','OCR权重须用户私有目录提供','真实输入及巡航未验证']}
    (target / 'artifact-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'ok':True,'build_id':build_info['build_id'],'bundle':str(bundle),'manifest':str(target/'artifact-manifest.json'),
                      'files':len(files),'bytes':sum(f['size'] for f in files)},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
