"""有界核验冻结EXE的资源API与本机侧包；默认Mock，不发送游戏输入。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request


def _expected_catalog(bundle):
    """以构建内受信清单为准，不硬编码包数量；逐文件核大小与哈希。"""
    catalog_path = bundle / '_internal' / 'resources' / 'setup-catalog.json'
    data = json.loads(catalog_path.read_text(encoding='utf-8'))
    if data.get('schema') != 1 or not isinstance(data.get('packages'), list):
        raise ValueError('冻结包内置资源清单无效')
    files = {}
    for package in data['packages']:
        for entry in package['files']:
            raw = (bundle / '_internal' / entry['bundled_path']).read_bytes()
            if len(raw) != entry['size'] or hashlib.sha256(raw).hexdigest() != entry['sha256']:
                raise ValueError('内置资源哈希不符：' + entry['bundled_path'])
            files[entry['path']] = entry
    return {package['id']: package for package in data['packages']}, files


def verify(bundle, output):
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('拒绝覆盖验证目录')
    output.mkdir(parents=True)
    data = output / 'data'
    data.mkdir()
    token = secrets.token_urlsafe(24)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    opener = build_opener(ProxyHandler({}))
    env = dict(os.environ, KIBO_TOKEN=token)
    checks = []
    log_path = output / 'server.log'
    with log_path.open('wb') as log:
        process = subprocess.Popen([str(bundle/'AzurPromilia-AutoPilot.exe'), '--serve-only',
            '--port', str(port), '--data-root', str(data)], cwd=bundle, env=env,
            stdout=subprocess.DEVNULL, stderr=log)
        def request(path, body=None, authorized=True):
            headers = {'X-Kibo-Token': token} if authorized else {}
            raw = None if body is None else json.dumps(body).encode()
            if raw is not None:
                headers['Content-Type'] = 'application/json'
            try:
                with opener.open(Request(f'http://127.0.0.1:{port}'+path, data=raw, headers=headers), timeout=5) as response:
                    return response.status, json.loads(response.read(2_000_000))
            except HTTPError as exc:
                return exc.code, {}
        try:
            deadline = time.monotonic()+25
            while time.monotonic()<deadline:
                if process.poll() is not None:
                    raise RuntimeError('冻结服务提前退出')
                try:
                    code, health = request('/api/health')
                    if code == 200:
                        break
                except (OSError, URLError):
                    pass
                time.sleep(.1)
            else:
                raise RuntimeError('冻结服务启动超时')
            checks.append(dict(name='frozen_mock', passed=health.get('simulate') is True and health.get('build', {}).get('kind') == 'frozen'))
            expected_packages, expected_files = _expected_catalog(bundle)
            code, _ = request('/api/setup/resources', authorized=False)
            checks.append(dict(name='resource_token_guard', passed=code == 401))
            code, before = request('/api/setup/resources')
            ids = [item['id'] for item in before['packages'] if item['available']]
            checks.append(dict(name='trusted_sidecar_packages',
                passed=code == 200 and set(ids) == set(expected_packages) and len(ids) == len(expected_packages)))
            code, _ = request('/api/setup/resources/start', {'package_ids': ids})
            checks.append(dict(name='explicit_install_start', passed=code == 200))
            deadline = time.monotonic()+120
            while time.monotonic()<deadline:
                _, status = request('/api/setup/resources')
                if status['status'] not in ('running', 'cancelling'):
                    break
                time.sleep(.2)
            checks.append(dict(name='all_package_hashes_verified', passed=status['status'] == 'completed' and all(p['installed'] for p in status['packages'])))
            checks.append(dict(name='fixed_site_catalogs_present', passed=all((data/'assets/map/fixed_sites'/name).is_file() for name in ('felis.json','sprout_valley.json'))))
        finally:
            process.terminate()
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(3)
    log_path.write_bytes(log_path.read_bytes().replace(token.encode(), b'<redacted-session-token>'))
    result = dict(ok=all(item['passed'] for item in checks), checks=checks, no_game_io=True,
        scope='冻结EXE资源API与本机侧包安装；不是远程下载、原生页面点击或真实巡航验收')
    (output/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.bundle, args.output)
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0 if result['ok'] else 1)


if __name__ == '__main__':
    main()
