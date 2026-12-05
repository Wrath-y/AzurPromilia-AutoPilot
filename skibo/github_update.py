"""内置 GitHub Releases 版本检查与更新包下载（仅访问官方仓库白名单）。"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import zipfile

GITHUB_OWNER = 'xeKapw'
GITHUB_REPO = 'AzurPromilia-AutoPilot'
REPO_URL = f'https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}'
RELEASES_API_URL = f'https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/releases?per_page=15'
RELEASES_PAGE_URL = f'{REPO_URL}/releases'
OBT_MAP_RELEASE_URL = f'{REPO_URL}/releases/tag/obt'
CURRENT_VERSION = 'v0.2.6-84'
_VERIFIED_ASSETS_LOCK = threading.RLock()
_VERIFIED_RELEASE_ASSETS: dict[str, dict] = {}
_SHA256_RE = re.compile(r'^[0-9a-fA-F]{64}$')

_ALLOWED_DOWNLOAD_HOSTS = frozenset({
    'github.com',
    'objects.githubusercontent.com',
    'release-assets.githubusercontent.com',
})
_VERSION_TAG_RE = re.compile(r'^v?(\d+)\.(\d+)\.(\d+)(?:[-._](\d+)(?:[-._](\d+))?)?$')


def _parse_version(tag: str) -> tuple[int, ...] | None:
    m = _VERSION_TAG_RE.match((tag or '').strip())
    if not m:
        return None
    parts = [int(g) for g in m.groups() if g is not None]
    while len(parts) < 5:
        parts.append(0)
    return tuple(parts)


def _is_newer(latest: str, current: str) -> bool:
    lv = _parse_version(latest)
    cv = _parse_version(current)
    if lv is None or cv is None:
        return bool(latest and latest.strip() != current.strip())
    return lv > cv


def _validate_download_url(url: str) -> str:
    parsed = urlsplit(url)
    host = (parsed.hostname or '').lower()
    if parsed.scheme != 'https' or host not in _ALLOWED_DOWNLOAD_HOSTS:
        raise ValueError('仅允许从官方 GitHub Releases 下载更新文件')
    if host == 'github.com' and not parsed.path.startswith(f'/{GITHUB_OWNER}/{GITHUB_REPO}/releases/download/'):
        raise ValueError('下载地址不属于当前官方仓库')
    return url


def check_github_updates(current_version: str = CURRENT_VERSION, timeout: float = 12.0) -> dict:
    checked_at = datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')
    req = Request(
        RELEASES_API_URL,
        headers={
            'Accept': 'application/vnd.github+json',
            'User-Agent': f'AzurPromilia-AutoPilot/{current_version}',
        },
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read(2 * 1024 * 1024)
        releases = json.loads(raw.decode('utf-8'))
    except HTTPError as exc:
        raise RuntimeError(f'GitHub 接口返回 HTTP {exc.code}，请稍后再试或直接访问 Releases 页面。') from exc
    except (URLError, OSError, TimeoutError) as exc:
        raise RuntimeError('无法连接 GitHub（请检查网络或代理设置），也可手动前往 Releases 页面查看。') from exc
    except (ValueError, UnicodeError) as exc:
        raise RuntimeError('GitHub 返回数据解析失败。') from exc

    if not isinstance(releases, list):
        raise RuntimeError('GitHub Releases 数据格式异常。')

    app_releases = []
    map_release = None
    for rel in releases:
        if not isinstance(rel, dict) or rel.get('draft'):
            continue
        tag = str(rel.get('tag_name') or '').strip()
        if tag.lower() == 'obt':
            map_release = rel
            continue
        if _parse_version(tag) is not None:
            app_releases.append(rel)

    app_releases.sort(key=lambda r: _parse_version(str(r.get('tag_name') or '')) or (0,), reverse=True)
    latest = app_releases[0] if app_releases else None

    assets = []
    verified_map: dict[str, dict] = {}
    if latest:
        for asset in latest.get('assets') or []:
            if not isinstance(asset, dict):
                continue
            name = str(asset.get('name') or '')
            url = str(asset.get('browser_download_url') or '')
            if not name or not url:
                continue
            raw_digest = str(asset.get('digest') or '').strip()
            sha256 = ''
            if raw_digest.lower().startswith('sha256:'):
                cand = raw_digest.split(':', 1)[1].strip().lower()
                if _SHA256_RE.fullmatch(cand):
                    sha256 = cand
            row = {
                'id': asset.get('id'),
                'name': name,
                'size': int(asset.get('size') or 0),
                'download_url': url,
                'sha256': sha256,
            }
            assets.append(row)
            verified_map[url] = row
    if verified_map:
        with _VERIFIED_ASSETS_LOCK:
            _VERIFIED_RELEASE_ASSETS.clear()
            _VERIFIED_RELEASE_ASSETS.update(verified_map)

    latest_tag = str(latest.get('tag_name') or '').strip() if latest else ''
    return {
        'ok': True,
        'checked_at': checked_at,
        'current_version': current_version,
        'latest_version': latest_tag or current_version,
        'has_update': bool(latest_tag and _is_newer(latest_tag, current_version)),
        'release_found': latest is not None,
        'release_name': str(latest.get('name') or latest_tag) if latest else '',
        'release_url': str(latest.get('html_url') or RELEASES_PAGE_URL) if latest else RELEASES_PAGE_URL,
        'published_at': str(latest.get('published_at') or '') if latest else '',
        'notes': str(latest.get('body') or '')[:4000] if latest else '',
        'assets': assets,
        'map_release_url': str(map_release.get('html_url') or OBT_MAP_RELEASE_URL) if map_release else OBT_MAP_RELEASE_URL,
        'repo_url': REPO_URL,
    }


class UpdateDownloader:
    """单任务后台下载 GitHub Release 资产到数据目录 downloads/。"""

    def __init__(self, data_root: Path):
        self.data_root = Path(data_root).resolve()
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self._state = {
            'status': 'idle',
            'file_name': '',
            'saved_path': '',
            'downloaded_bytes': 0,
            'total_bytes': 0,
            'error': '',
        }

    def status(self) -> dict:
        with self._lock:
            return {'ok': True, **self._state}

    def cancel(self) -> dict:
        self._cancel.set()
        return self.status()

    def start(self, url: str, file_name: str = '') -> dict:
        _validate_download_url(url)
        with _VERIFIED_ASSETS_LOCK:
            verified = _VERIFIED_RELEASE_ASSETS.get(url)
            has_catalog = bool(_VERIFIED_RELEASE_ASSETS)
        if has_catalog and verified is None:
            raise ValueError('下载地址不在最新官方 Release 资产清单中，请先重新检查更新')
        expected_sha256 = str((verified or {}).get('sha256') or '').strip().lower()
        clean_name = Path(file_name or (verified or {}).get('name') or urlsplit(url).path.rsplit('/', 1)[-1]).name
        if not clean_name or clean_name in ('.', '..') or any(c in clean_name for c in '<>:"/\\|?*'):
            raise ValueError('下载文件名无效')
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError('已有正在进行的下载任务，请稍候。')
            self._cancel.clear()
            self._state = {
                'status': 'downloading',
                'file_name': clean_name,
                'saved_path': '',
                'downloaded_bytes': 0,
                'total_bytes': 0,
                'sha256': '',
                'sha256_verified': False,
                'error': '',
            }
            self._thread = threading.Thread(
                target=self._run,
                args=(url, clean_name, expected_sha256),
                name='apap-github-update-download',
                daemon=True,
            )
            self._thread.start()
            return {'ok': True, **self._state}

    def _run(self, url: str, file_name: str, expected_sha256: str = '') -> None:
        dest_dir = self.data_root / 'downloads'
        dest_dir.mkdir(parents=True, exist_ok=True)
        final_path = dest_dir / file_name
        part_path = dest_dir / (file_name + '.part')
        hasher = hashlib.sha256()
        try:
            req = Request(url, headers={'User-Agent': f'AzurPromilia-AutoPilot/{CURRENT_VERSION}'})
            with urlopen(req, timeout=30) as resp:
                _validate_download_url(resp.geturl())
                total = int(resp.headers.get('Content-Length') or 0)
                with self._lock:
                    self._state['total_bytes'] = total
                downloaded = 0
                with part_path.open('wb') as fh:
                    while True:
                        if self._cancel.is_set():
                            raise InterruptedError('已取消下载')
                        chunk = resp.read(128 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        with self._lock:
                            self._state['downloaded_bytes'] = downloaded
            actual_sha256 = hasher.hexdigest().lower()
            if expected_sha256 and actual_sha256 != expected_sha256:
                raise RuntimeError(f'更新包 SHA-256 校验失败（期望 {expected_sha256[:12]}，实际 {actual_sha256[:12]}），已中止保存')
            part_path.replace(final_path)
            with self._lock:
                self._state['status'] = 'done'
                self._state['saved_path'] = str(final_path)
                self._state['sha256'] = actual_sha256
                self._state['sha256_verified'] = bool(expected_sha256)
                if self._state['total_bytes'] <= 0:
                    self._state['total_bytes'] = self._state['downloaded_bytes']
        except InterruptedError:
            part_path.unlink(missing_ok=True)
            with self._lock:
                self._state['status'] = 'cancelled'
                self._state['error'] = '已取消下载'
        except Exception as exc:
            part_path.unlink(missing_ok=True)
            with self._lock:
                self._state['status'] = 'error'
                self._state['error'] = f'下载失败：{exc}'

    def apply_downloaded(self) -> dict:
        """解压已下载的 Release ZIP，启动独立更新脚本覆盖程序文件（保留大地图与用户数据）并自动重启。"""
        with self._lock:
            if self._state.get('status') != 'done' or not self._state.get('saved_path'):
                raise RuntimeError('尚未完成更新包下载，请先下载更新包。')
            zip_path = Path(self._state['saved_path']).resolve()

        downloads_dir = (self.data_root / 'downloads').resolve()
        if not zip_path.is_file() or zip_path.parent != downloads_dir or zip_path.suffix.lower() != '.zip':
            raise ValueError('更新包路径无效或文件不存在。')

        if not getattr(sys, 'frozen', False):
            raise RuntimeError('当前为源码运行模式，不支持原地覆盖 EXE；请使用 git pull 更新，或手动解压下载目录中的更新包。')

        install_dir = Path(sys.executable).resolve().parent
        exe_path = Path(sys.executable).resolve()
        if not (install_dir / '_internal').is_dir():
            raise RuntimeError('未检测到标准打包目录结构，为安全起见已取消自动覆盖，请手动解压更新包。')

        staging_dir = downloads_dir / '_staging_update'
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(zip_path, 'r') as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise RuntimeError(f'更新包校验失败（文件损坏：{bad}），请重新下载。')
                for member in zf.infolist():
                    target = (staging_dir / member.filename).resolve()
                    if not target.is_relative_to(staging_dir.resolve()):
                        raise ValueError('更新包包含非法路径，已中止安装。')
                zf.extractall(staging_dir)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        src_root = staging_dir
        if not (src_root / '_internal').is_dir():
            candidates = [p for p in staging_dir.iterdir() if p.is_dir() and (p / '_internal').is_dir()]
            if len(candidates) != 1:
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise RuntimeError('更新包目录结构不符，请手动解压安装。')
            src_root = candidates[0]

        pid = os.getpid()
        script_path = Path(tempfile.gettempdir()) / f'apap_update_{pid}.ps1'
        log_path = install_dir / 'logs' / f'update-{pid}.log'

        def _ps_quote(value: str) -> str:
            return "'" + value.replace("'", "''") + "'"

        script = f"""$ErrorActionPreference = 'Continue'
$oldPid = {pid}
$src = {_ps_quote(str(src_root))}
$dst = {_ps_quote(str(install_dir))}
$exe = {_ps_quote(str(exe_path))}
$stage = {_ps_quote(str(staging_dir))}
$log = {_ps_quote(str(log_path))}

try {{
    New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
    Add-Content -Path $log -Encoding UTF8 -Value ("[" + (Get-Date -Format 's') + "] Update helper started for PID=$oldPid")

    # Wait up to 12s for old process & any same-dir APAP processes to exit cleanly
    $dstNorm = [System.IO.Path]::GetFullPath($dst).TrimEnd('\') + '\'
    for ($i = 0; $i -lt 24; $i++) {{
        $alive = @(Get-Process -Id $oldPid -ErrorAction SilentlyContinue)
        if ($alive.Count -eq 0) {{ break }}
        Start-Sleep -Milliseconds 500
    }}
    # Force close any lingering APAP executable still locking files inside $dst
    Get-Process -ErrorAction SilentlyContinue | Where-Object {{
        try {{
            $_.Path -and $_.Path.StartsWith($dstNorm, [System.StringComparison]::OrdinalIgnoreCase)
        }} catch {{ $false }}
    }} | ForEach-Object {{
        Add-Content -Path $log -Encoding UTF8 -Value ("[" + (Get-Date -Format 's') + "] Stopping lingering PID=" + $_.Id + " (" + $_.ProcessName + ")")
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }}
    Start-Sleep -Milliseconds 800

    $rcArgs = @(
        $src, $dst, '/E', '/IS', '/IT', '/R:5', '/W:1', '/NFL', '/NDL', '/NJH', '/NJS',
        '/XD', 'downloads', 'logs', 'runs', 'recordings', 'desktop-profile', 'resource_setup', 'user_data', 'exports', 'configs', 'checkpoints',
        '/XF', 'config.json', 'user_config.json', 'sprout_valley.png', 'felis.png', 'patrol_routes.json', 'daily_patrol.json', 'persistent_scan_trail.json', 'discovery_reviews.json', 'egg_vanished.json', 'gather_config.json', 'gather_records.json', 'tp_observations.json'
    )
    $rc = Start-Process -FilePath 'robocopy.exe' -ArgumentList $rcArgs -Wait -PassThru -WindowStyle Hidden
    Add-Content -Path $log -Encoding UTF8 -Value ("[" + (Get-Date -Format 's') + "] robocopy exit=" + $rc.ExitCode)

    Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    if (-not (Test-Path -LiteralPath $exe)) {{
        $fallbackExe = Join-Path $dst 'APAP-实机.exe'
        if (Test-Path -LiteralPath $fallbackExe) {{ $exe = $fallbackExe }}
    }}
    Start-Process -FilePath $exe -WorkingDirectory $dst
    Add-Content -Path $log -Encoding UTF8 -Value ("[" + (Get-Date -Format 's') + "] Relaunched: $exe")
}} catch {{
    Add-Content -Path $log -Encoding UTF8 -Value ("[" + (Get-Date -Format 's') + "] ERROR: " + $_.Exception.Message)
}} finally {{
    Remove-Item -LiteralPath $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
}}
"""
        # UTF-8 with BOM so Windows PowerShell 5.1 reads Chinese paths cleanly
        script_path.write_text(script, encoding='utf-8-sig')

        # Use CREATE_NO_WINDOW (0x08000000) + CREATE_NEW_PROCESS_GROUP (0x00000200), NEVER mix with DETACHED_PROCESS
        creation_flags = 0x00000200 | 0x08000000
        subprocess.Popen(
            [
                'powershell.exe',
                '-NoProfile',
                '-NonInteractive',
                '-WindowStyle', 'Hidden',
                '-ExecutionPolicy', 'Bypass',
                '-File', str(script_path),
            ],
            creationflags=creation_flags,
            close_fds=True,
        )

        def _exit_soon():
            time.sleep(0.7)
            os._exit(0)

        threading.Thread(target=_exit_soon, name='apap-update-exit', daemon=True).start()
        return {
            'ok': True,
            'restarting': True,
            'message': '更新已就绪，程序将在 1 秒后自动关闭、静默覆盖更新并重新启动（已有大地图与个人配置将被保留）。',
        }
