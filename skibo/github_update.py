"""内置 GitHub Releases 版本检查与更新包下载（仅访问官方仓库白名单）。"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

GITHUB_OWNER = 'xeKapw'
GITHUB_REPO = 'AzurPromilia-AutoPilot'
REPO_URL = f'https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}'
RELEASES_API_URL = f'https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/releases?per_page=15'
RELEASES_PAGE_URL = f'{REPO_URL}/releases'
OBT_MAP_RELEASE_URL = f'{REPO_URL}/releases/tag/obt'
CURRENT_VERSION = 'v0.2.0-75.4'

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
    if latest:
        for asset in latest.get('assets') or []:
            if not isinstance(asset, dict):
                continue
            name = str(asset.get('name') or '')
            url = str(asset.get('browser_download_url') or '')
            if not name or not url:
                continue
            assets.append({
                'name': name,
                'size': int(asset.get('size') or 0),
                'download_url': url,
            })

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
        clean_name = Path(file_name or urlsplit(url).path.rsplit('/', 1)[-1]).name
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
                'error': '',
            }
            self._thread = threading.Thread(
                target=self._run,
                args=(url, clean_name),
                name='apap-github-update-download',
                daemon=True,
            )
            self._thread.start()
            return {'ok': True, **self._state}

    def _run(self, url: str, file_name: str) -> None:
        dest_dir = self.data_root / 'downloads'
        dest_dir.mkdir(parents=True, exist_ok=True)
        final_path = dest_dir / file_name
        part_path = dest_dir / (file_name + '.part')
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
                        downloaded += len(chunk)
                        with self._lock:
                            self._state['downloaded_bytes'] = downloaded
            part_path.replace(final_path)
            with self._lock:
                self._state['status'] = 'done'
                self._state['saved_path'] = str(final_path)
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
