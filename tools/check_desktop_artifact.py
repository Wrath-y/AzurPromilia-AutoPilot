"""目录包静态检查、原生窗口及可选双data-root验收；仅默认Mock，不启动管理员入口。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import socket
import subprocess
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    import sys
    sys.path.insert(0, str(ROOT))
from tools.build_desktop import (PRODUCT_NAME, LEGACY_PRODUCT_NAME, forbidden_payload,
                                 resource_failures, validate_stage)


def manifest_level(executable):
    import pefile
    pe = pefile.PE(str(executable), fast_load=False)
    try:
        for entry in pe.DIRECTORY_ENTRY_RESOURCE.entries:
            if entry.id != 24:
                continue
            for resource in entry.directory.entries:
                for language in resource.directory.entries:
                    data = language.data.struct
                    root = ET.fromstring(pe.get_data(data.OffsetToData, data.Size))
                    for element in root.iter():
                        if element.tag.endswith('requestedExecutionLevel'):
                            return element.attrib.get('level')
    finally:
        pe.close()
    return None


def local_path(root, relative):
    value = PurePosixPath(relative)
    if value.is_absolute() or not value.parts or any(part in ('.', '..') for part in value.parts) or '\\' in relative or ':' in relative:
        raise ValueError('制品清单路径无效：' + relative)
    target = root.joinpath(*value.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError('制品清单路径越界：' + relative)
    for index in range(1, len(value.parts) + 1):
        part = root.joinpath(*value.parts[:index])
        if part.is_symlink() or getattr(part, 'is_junction', lambda: False)():
            raise ValueError('制品清单不能包含链接：' + relative)
    return target


def inspect_bundle(bundle, manifest, *, legacy=False, local_brand=False):
    product = LEGACY_PRODUCT_NAME if legacy else PRODUCT_NAME
    payload = json.loads(manifest.read_text(encoding='utf-8'))
    failures, listed, seen = [], set(), set()
    for item in payload['files']:
        try:
            path = local_path(bundle, item['path'])
            if item['path'].casefold() in seen:
                failures.append('重复清单路径：' + item['path'])
            seen.add(item['path'].casefold())
            listed.add(item['path'])
            matches = (path.is_file() and path.stat().st_size == item['size']
                       and hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'])
            if not matches:
                failures.append('文件缺失或大小/哈希不符：' + item['path'])
        except (OSError, ValueError) as exc:
            failures.append(str(exc))
    actual = {path.relative_to(bundle).as_posix() for path in bundle.rglob('*') if path.is_file()}
    if actual - listed:
        failures.append('存在清单外文件：' + ', '.join(sorted(actual - listed)[:10]))
    names = (product + '.exe', product + '-Admin.exe')
    levels = {}
    for name in names:
        try:
            levels[name] = manifest_level(bundle / name) if (bundle / name).is_file() else None
        except Exception as exc:
            levels[name] = None
            failures.append('EXE权限清单无法读取：' + name + '：' + str(exc))
    if levels[names[0]] != 'asInvoker' or levels[names[1]] != 'requireAdministrator':
        failures.append('EXE权限清单不符合普通/管理员分离约定')
    if not legacy and 'APAP-实机.exe' in actual:
        try:
            levels['APAP-实机.exe'] = manifest_level(bundle / 'APAP-实机.exe')
            if levels['APAP-实机.exe'] != 'requireAdministrator':
                failures.append('实机入口必须声明管理员权限')
        except Exception as exc:
            failures.append('实机入口权限清单无法读取：' + str(exc))
    other = PRODUCT_NAME if legacy else LEGACY_PRODUCT_NAME
    if any((bundle / (other + suffix)).exists() for suffix in ('.exe', '-Admin.exe')):
        failures.append('目录混入另一产品命名的EXE，不能作为当前身份验收')
    banned = sorted(relative for relative in actual if forbidden_payload(relative))
    if banned:
        failures.append('目录包含禁止内容：' + ', '.join(banned[:10]))
    # 前端素材必须与已核对的staging资源一致；不能靠files哈希将无权素材合法化。
    resources = [relative.removeprefix('_internal/') for relative in actual
                 if relative.startswith(('_internal/frontend/dist/', '_internal/assets/', 'assets/'))]
    if not legacy:
        failures += resource_failures(bundle / '_internal', resources, local_brand=local_brand)
    if payload.get('local_brand') and (not local_brand or payload.get('brand_redistribution') != 'not_approved'):
        failures.append('本机品牌包须显式按local-brand核对，且保持not_approved')
    if payload.get('commercial_status') != 'unapproved':
        failures.append('工程包商业状态必须保持unapproved')
    return {'ok': not failures, 'files': len(payload['files']), 'bytes': sum(item['size'] for item in payload['files']),
            'levels': levels, 'failures': failures, 'commercial_status': payload.get('commercial_status'),
            'product': product, 'current_product': not legacy}


def inspect_sources(build, project_root=ROOT, *, legacy=False, local_brand=False):
    """当前包强制最小真实输入合同；旧包只作显式历史核对，不证明当前源码。"""
    product = LEGACY_PRODUCT_NAME if legacy else PRODUCT_NAME
    embedded = build / 'dist' / product / '_internal'
    payload = json.loads((build / 'artifact-manifest.json').read_text(encoding='utf-8'))
    sources = payload.get('source_files', [])
    failures = []
    if not sources:
        failures.append('制品缺少构建输入哈希，请重新构建')
    source_paths = [item['path'] for item in sources]
    staged_paths = {path.relative_to(build / 'staging').as_posix()
                    for path in (build / 'staging').rglob('*') if path.is_file()}
    if len(source_paths) != len(set(source_paths)) or set(source_paths) != staged_paths:
        failures.append('构建输入清单不完整或包含重复路径')
    if not legacy:
        try:
            validate_stage(build / 'staging', source_paths, local_brand=local_brand)
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append(str(exc))
        if 'build_info' not in payload:
            failures.append('当前制品缺少构建身份，请重新构建')
    for item in sources:
        roots = [('staging', build / 'staging'), ('工作区', project_root)]
        if item['path'].startswith('frontend/dist/'):
            roots.append(('包内前端', embedded))
        for label, root in roots:
            try:
                path = local_path(root, item['path'])
                if (not path.is_file() or path.stat().st_size != item.get('size')
                        or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']):
                    failures.append(label + '输入哈希不符：' + item['path'])
            except (OSError, ValueError) as exc:
                failures.append(str(exc))
    if 'build_info' in payload:
        from skibo.runtime_identity import BUILD_INFO_NAME, make_build_info, valid_build_info
        info = payload['build_info']
        try:
            if not valid_build_info(info) or info != make_build_info(info['app_version'], sources, info['built_at']):
                raise ValueError('构建身份与实际输入不一致')
            if not legacy:
                import tomllib
                version = tomllib.loads((build / 'staging/pyproject.toml').read_text(encoding='utf-8'))['project']['version']
                if info['app_version'] != version:
                    raise ValueError('构建版本与staging pyproject不一致')
            for path in (build / BUILD_INFO_NAME, embedded / BUILD_INFO_NAME):
                if json.loads(path.read_text(encoding='utf-8')) != info or hashlib.sha256(path.read_bytes()).hexdigest() != payload.get('build_info_sha256'):
                    raise ValueError('构建身份文件/哈希与清单不一致')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append('构建身份核对失败：' + str(exc))
    return {'ok': not failures, 'files': len(sources), 'failures': failures}


def isolated_environment(directory):
    directory.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ('HOME', 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'TEMP', 'TMP', 'TMPDIR'):
        env[key] = str(directory)
    env['PATH'] = os.environ.get('SystemRoot', r'C:\Windows') + r'\System32'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    # 不继承项目解释器和固定令牌，冻结EXE的依赖只能来自目录包。
    for key in ('PYTHONPATH', 'PYTHONHOME', 'KIBO_TOKEN', 'KIBO_STAGE_ROOT'):
        env.pop(key, None)
    return env


def stop_owned_process(process):
    if process.poll() is None:
        if os.name == 'nt':
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, timeout=15)
        else:
            process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def window_smoke(executable, data, work, *, close_guard=False):
    label = 'close' if close_guard else 'basic'
    output = work / (label + '-window.json')
    command = [str(executable), '--data-root', str(data), '--smoke-test', '--smoke-result', str(output)]
    if close_guard:
        command += ['--smoke-case', 'close-guard']
    environment = isolated_environment(work / (label + '-environment'))
    with (work / (label + '-window.log')).open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=work, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            code = process.wait(timeout=85)
            result = json.loads(output.read_text(encoding='utf-8')) if output.exists() else {'ok': False, 'reason': '未生成窗口结果'}
            result['exit_code'] = code
            result['ok'] = bool(result.get('ok') and code == 0)
            return result
        except subprocess.TimeoutExpired:
            return {'ok': False, 'reason': '冻结窗口验收超时'}
        finally:
            stop_owned_process(process)


def request_api(base, path, *, body=None, token=None, host=None):
    headers = {}
    if token:
        headers['X-Kibo-Token'] = token
    if host:
        headers['Host'] = host
    if body is not None:
        headers['Content-Type'] = 'application/json'
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
    # 本机检查不走环境代理，令牌不出本机。
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(Request(base + path, data=data, headers=headers), timeout=6) as response:
            return response.status, response.read()
    except HTTPError as exc:
        return exc.code, exc.read()


def data_root_smoke(executable, root, fixture, work, *, explicit=True):
    from tools.desktop_fixture import snapshot_tree, verify_fixture

    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    token = secrets.token_urlsafe(24)
    command = [str(executable), '--serve-only', '--port', str(port), '--token', token]
    if explicit:
        command += ['--data-root', str(root)]
    env = isolated_environment(work / 'environment')
    before = snapshot_tree(root)
    result = {'ok': False, 'label': fixture['label']}
    with (work / 'server.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            base = f'http://127.0.0.1:{port}'

            def get_json(path):
                status, raw = request_api(base, path)
                if status != 200:
                    raise AssertionError(f'HTTP读取失败：{path}，状态{status}')
                value = json.loads(raw)
                if value.get('ok') is False:
                    raise AssertionError(f'业务读取失败：{path}，{value.get("error")}')
                return value

            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError('冻结后端提前退出')
                try:
                    schema = get_json('/api/config/schema')
                    if schema.get('ready') is True:
                        break
                    if schema.get('hint') and '加载中' not in schema['hint']:
                        raise RuntimeError('冻结任务元数据不可用：' + schema['hint'])
                except (OSError, URLError, ValueError, AssertionError):
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError('冻结任务元数据等待超时')

            def get_bytes(path):
                status, raw = request_api(base, path)
                if status != 200:
                    raise AssertionError('文件读取失败：' + path)
                return raw

            def post_json(path, body):
                status, raw = request_api(base, path, body=body, token=token)
                if status != 200:
                    raise AssertionError('写请求状态错误：' + path)
                return json.loads(raw)

            result = verify_fixture(get_json, get_bytes, post_json, fixture)
            unauthenticated, _ = request_api(base, '/api/config', body={})
            forbidden_host, _ = request_api(base, '/api/health', host='evil.example')
            if unauthenticated != 401 or forbidden_host != 403:
                raise AssertionError('冻结包令牌/Host保护未保持')
            index = get_bytes('/').decode('utf-8')
            if 'root' not in index or '/assets/' not in index:
                raise AssertionError('冻结包未读取静态第三代前端')
            status, raw = request_api(base, '/api/environment', token=token)
            environment = json.loads(raw)
            if (status != 200 or environment.get('build', {}).get('kind') != 'frozen' or
                    environment['build'].get('metadata_status') != 'available' or
                    environment.get('frontend_matches_build') is not True or
                    environment['paths']['data_root'] != str(root.resolve()) or
                    environment['paths']['resources'] != str((executable.parent / '_internal').resolve())):
                raise AssertionError('冻结环境身份/前端摘要/数据或资源根不符')
            if str(root) in environment['redacted_summary'] or token in environment['redacted_summary']:
                raise AssertionError('默认摘要泄漏本机路径或令牌')
            private_status, _ = request_api(base, '/api/environment')
            if private_status != 401:
                raise AssertionError('环境详情读取没有令牌保护')
            result['environment_identity'] = {'ok': True, 'build_id': environment['build']['build_id'],
                'frontend_matches_build': True, 'private_get_status': private_status}
            result.update(default_root=not explicit, auth_status=unauthenticated, host_status=forbidden_host)
        except Exception as exc:
            result.update(ok=False, reason=str(exc))
        finally:
            stop_owned_process(process)
    result['read_only_data'] = snapshot_tree(root) == before
    result['ok'] = bool(result.get('ok') and result['read_only_data'])
    return result


def check_data_roots(executable, extracted, work):
    from tools.desktop_fixture import seed_fixture, snapshot_tree

    # 资源目录故意放同ID的错误数据，用来捕获_internal误读，全部仅在新解压副本。
    seed_fixture(extracted / '_internal', '错误资源', 999)
    default = seed_fixture(extracted, '默认数据', 31)
    explicit_roots = [(work / '用户数据甲', '独立甲', 21), (work / '用户数据乙', '独立乙', 42)]
    fixtures = [(extracted, default, False)]
    for root, label, marker in explicit_roots:
        fixtures.append((root, seed_fixture(root, label, marker), True))
    resource_before = snapshot_tree(extracted)
    roots_before = [snapshot_tree(root) for root, _fixture, _explicit in fixtures]
    results = []
    for index, (root, fixture, explicit) in enumerate(fixtures):
        run_work = work / f'场景{index}'
        run_work.mkdir()
        seed_fixture(run_work, '错误工作目录', 777)
        before_work = snapshot_tree(run_work)
        # 环境/日志在子目录生成，不应改动CWD中的诱饵业务数据。
        result = data_root_smoke(executable, root, fixture, run_work, explicit=explicit)
        after_work = snapshot_tree(run_work)
        result['cwd_decoy_unchanged'] = all(after_work.get(key) == value for key, value in before_work.items())
        result['ok'] = result['ok'] and result['cwd_decoy_unchanged']
        results.append(result)
    unchanged = resource_before == snapshot_tree(extracted)
    all_unchanged = all(before == snapshot_tree(root)
                        for before, (root, _fixture, _explicit) in zip(roots_before, fixtures))
    return {'ok': all(result['ok'] for result in results) and unchanged and all_unchanged, 'cases': results,
            'resources_and_default_unchanged': unchanged, 'all_data_roots_unchanged': all_unchanged}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true', help='干净解压后的基础原生窗口验收')
    parser.add_argument('--data-roots', action='store_true', help='含G9原生关闭、默认/双中文目录和资源诱饵隔离检查')
    parser.add_argument('--legacy', action='store_true', help='仅核对旧SPECIAL包，不作为当前APAP验收')
    parser.add_argument('--local-brand', action='store_true', help='核对仅本机not_approved品牌素材，不能作为分发放行')
    args = parser.parse_args()
    build = args.build.resolve()
    product = LEGACY_PRODUCT_NAME if args.legacy else PRODUCT_NAME
    bundle = build / 'dist' / product
    result = inspect_bundle(bundle, build / 'artifact-manifest.json', legacy=args.legacy, local_brand=args.local_brand)
    if not args.legacy or args.data_roots:
        result['sources'] = inspect_sources(build, legacy=args.legacy, local_brand=args.local_brand)
        result['ok'] = result['ok'] and result['sources']['ok']
    if (args.smoke or args.data_roots) and result['ok']:
        work = build / ('clean-unpack-' + time.strftime('%H%M%S') + '-' + uuid.uuid4().hex[:6])
        work.mkdir()
        archive = work / (product + '.zip')
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as handle:
            for path in bundle.rglob('*'):
                if path.is_file():
                    handle.write(path, Path(product) / path.relative_to(bundle))
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(work / '干净解压目录')
        extracted = work / '干净解压目录' / product
        result['unpacked'] = inspect_bundle(extracted, build / 'artifact-manifest.json', legacy=args.legacy, local_brand=args.local_brand)
        if result['unpacked']['ok']:
            sandbox = work / '空数据目录'
            sandbox.mkdir()
            result['window'] = window_smoke(extracted / (product + '.exe'), sandbox, work)
            result['smoke_exit'] = result['window'].get('exit_code')
            result['ok'] = result['unpacked']['ok'] and result['window']['ok']
            if args.data_roots and result['ok']:
                from tools.desktop_fixture import seed_fixture, snapshot_tree
                close_data = work / '原生关窗数据'
                seed_fixture(close_data, '原生关闭', 23)
                before = snapshot_tree(close_data)
                result['close_window'] = window_smoke(extracted / (product + '.exe'), close_data, work, close_guard=True)
                result['close_window']['read_only_data'] = snapshot_tree(close_data) == before
                result['data_roots'] = check_data_roots(extracted / (product + '.exe'), extracted, work)
                result['ok'] = bool(result['ok'] and result['close_window']['ok'] and result['close_window']['read_only_data'] and result['data_roots']['ok'])
        else:
            result['ok'] = False
        result['unpacked_dir'] = str(extracted)
        result['isolation'] = '新中文解压目录、System32 PATH、独立HOME/TEMP、MockRuntime；资源/数据诱饵只写临时副本'
    output = build / 'verification.json'
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    # 直接脚本执行时仍能导入tools夹具，不依赖PYTHONPATH环境变量。
    import sys
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
