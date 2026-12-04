"""本机特殊奇波提示音：持久设置与单路后台播放，不接触游戏输入。"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

MAX_MP3_BYTES = 5 * 1024 * 1024
_MAX_SETTINGS_BYTES = 4 * ((MAX_MP3_BYTES + 2) // 3) + 4096
_DEFAULT_FILE = 'sounds/dudu.mp3'
_DEFAULT_NAME = 'dudu.mp3'


class AlarmError(ValueError):
    """可在设置页显示，不包含本机路径。"""


def _frame_size(data, offset):
    if offset + 4 > len(data):
        return 0
    header = int.from_bytes(data[offset:offset + 4], 'big')
    version, layer = (header >> 19) & 3, (header >> 17) & 3
    rate, sample = (header >> 12) & 15, (header >> 10) & 3
    if (header & 0xffe00000 != 0xffe00000 or version == 1 or layer != 1
            or not 0 < rate < 15 or sample == 3):
        return 0
    hertz = (44100, 48000, 32000)[sample] // {3: 1, 2: 2, 0: 4}[version]
    kbps = ((32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
            if version == 3 else (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160))[rate - 1]
    return ((144000 if version == 3 else 72000) * kbps // hertz) + ((header >> 9) & 1)


def validate_mp3(name, data):
    if (not isinstance(name, str) or not 4 < len(name) <= 255 or not name.lower().endswith('.mp3')
            or any(c in name for c in '/\\:') or any(not c.isprintable() for c in name)):
        raise AlarmError('请选择 MP3 文件。')
    if not 0 < len(data) <= MAX_MP3_BYTES:
        raise AlarmError('请选择不超过 5 MB 的 MP3 文件。')
    offset = 0
    if data.startswith(b'ID3'):
        tag_size = data[6:10]
        if len(tag_size) != 4 or any(b & 0x80 for b in tag_size):
            raise AlarmError('无法识别此 MP3 文件。')
        offset = 10 + sum(b << (7 * (3 - i)) for i, b in enumerate(tag_size))
        if data[3] == 4 and data[5] & 0x10:
            offset += 10
    for start in range(offset, min(offset + 4096, len(data))):
        size = _frame_size(data, start)
        if size:
            second = _frame_size(data, start + size)
            if second and start + size + second <= len(data):
                return
    raise AlarmError('无法识别此 MP3 文件。')


def _play_mp3(path):
    # WebView 重启后也可能禁止自动播放；用系统 MP3 播放器，不改变浏览器策略。
    import ctypes
    from ctypes import wintypes

    filename = str(path)
    if any(c in filename for c in '"\r\n'):
        raise AlarmError('提示音路径无效。')
    # 转换为 Windows 8.3 短路径，避免中文路径或超长路径导致 MCI open 失败
    try:
        get_short = ctypes.windll.kernel32.GetShortPathNameW
        get_short.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
        get_short.restype = wintypes.DWORD
        buf = ctypes.create_unicode_buffer(512)
        n = get_short(filename, buf, len(buf))
        if 0 < n < len(buf):
            filename = buf.value
    except Exception:
        pass

    send = ctypes.WinDLL('winmm').mciSendStringW
    send.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.UINT, wintypes.HWND)
    send.restype = wintypes.DWORD
    alias = f'apap_special_kibo_alarm_{threading.get_ident()}'
    send(f'close {alias}', None, 0, None)
    rc_open = send(f'open "{filename}" type mpegvideo alias {alias}', None, 0, None)
    if rc_open:
        raise AlarmError(f'提示音无法打开（MCI {rc_open}）。')
    try:
        rc_play = send(f'play {alias} wait', None, 0, None)
        if rc_play:
            raise AlarmError(f'提示音无法播放（MCI {rc_play}）。')
    finally:
        send(f'close {alias}', None, 0, None)


@dataclass(frozen=True)
class _Settings:
    enabled: bool = False
    filename: str | None = None
    audio: bytes | None = None


def _confirmed(item):
    raw = item.get('raw_record') or {}
    declared = (item.get('classification_provenance') or {}).get('declared_classification')
    position = item.get('position')
    return (item.get('position_allowed') is True and not item.get('suspected') and not item.get('boss_suspect')
            and not item.get('dismissed') and not item.get('excluded_from_special')
            and item.get('classification') not in ('egg', 'puzzle', 'background', 'unknown_flashing', 'world_buoy_fallback')
            and (declared or raw.get('classification') or item.get('classification'))
                in ('special', 'special_kibo', 'special_kibo_candidate')
            and isinstance(position, (tuple, list)) and len(position) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in position))


class ConfirmedSightingGate:
    """只消费当前实时来源；归组别名去重，不让代表变化或档案复读响铃。"""
    def __init__(self):
        self._cycle = None
        self._seen = set()
        self._live = {}

    def receive(self, snapshot, data, reviews, *, cycle, armed_at):
        if cycle != self._cycle:
            self._cycle = cycle
            self._seen.clear()
        rows = {item.get('ref'): item for item in data.get('sightings', ())}
        live = {}
        for ref, item in rows.items():
            provenance = item.get('source_provenance') or {}
            if (item.get('run_id') == snapshot.run_id and provenance.get('storage') == 'live'
                    and provenance.get('published_at') == snapshot.published_at):
                live[ref] = item.get('raw_record')
        changed = {ref for ref, raw in live.items() if raw != self._live.get(ref)}
        self._live = live
        play = False
        for group in data.get('groups', ()):
            if group.get('cycle_start') != cycle or not _confirmed(group):
                continue
            members = [rows[p['ref']] for p in group.get('members', ()) if p.get('ref') in rows]
            refs = {p['ref'] for p in members}
            review = reviews.get(f"sightings:{group.get('group_id') or group.get('ref')}") or {}
            already = bool(refs & self._seen) or review.get('status') in ('captured', 'false_positive')
            fresh = False
            for item in members:
                first = item.get('first_seen')
                if not (type(first) in (float, int) and math.isfinite(first) and first > 1_000_000_000.0):
                    alt = item.get('last_seen')
                    first = alt if (type(alt) in (float, int) and math.isfinite(alt) and alt > 1_000_000_000.0) else snapshot.published_at
                declared = (item.get('raw_record') or {}).get('classification')
                if (item['ref'] in changed and type(first) in (float, int) and math.isfinite(first)
                        and armed_at <= first <= snapshot.published_at and not item.get('excluded_from_special')
                        and not item.get('dismissed') and not item.get('boss_suspect')
                        and item.get('position_source') != 'user_confirmed_sidecar'
                        and (item.get('classification_provenance') or {}).get('kind') != 'sidecar'
                        and declared in ('special', 'special_kibo', 'special_kibo_candidate')):
                    fresh = True
                elif (item['ref'] not in live or (type(first) in (float, int) and first < armed_at)) and _confirmed(item):
                    already = True
            play |= bool(fresh and not already)
            self._seen.update(refs)
        return play


class SpecialKiboAlarm:
    def __init__(self, root, program_root, *, readonly=False, clock=time.time, player=_play_mp3):
        self._path = Path(root) / 'config' / 'special_kibo_alarm.json'
        self._program_root = Path(program_root)
        self.readonly = readonly
        self._clock, self._player = clock, player
        self._lock = threading.RLock()
        self._settings = None
        self._error = None
        self._armed_at = clock()
        self._pending = False
        self._closed = False
        self._worker = None

    def _check_path(self):
        for part in (self._path, self._path.parent):
            if part.is_symlink() or getattr(part, 'is_junction', lambda: False)():
                raise AlarmError('提示音设置必须保存在普通本地目录。')

    def _load(self):
        if self._settings is not None:
            if self._error:
                raise self._error
            return self._settings
        try:
            self._check_path()
            with self._path.open('rb') as source:
                data = source.read(_MAX_SETTINGS_BYTES + 1)
            if len(data) > _MAX_SETTINGS_BYTES:
                raise ValueError('settings size')
            doc = json.loads(data)
            if not isinstance(doc, dict) or doc.get('schema') != 1 or type(doc.get('enabled')) is not bool:
                raise ValueError('settings schema')
            custom = doc.get('custom')
            if custom is None:
                self._settings = _Settings(doc['enabled'])
            else:
                name = custom['filename']
                audio = base64.b64decode(custom['mp3'], validate=True)
                validate_mp3(name, audio)
                self._settings = _Settings(doc['enabled'], name, audio)
        except FileNotFoundError:
            self._settings = _Settings()
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            self._settings = _Settings()
            self._error = AlarmError('提示音设置无法读取，原文件未修改。')
            raise self._error from None
        return self._settings

    def _save(self, value):
        self._check_path()
        custom = (dict(filename=value.filename, mp3=base64.b64encode(value.audio).decode('ascii'))
                  if value.audio is not None else None)
        pending = None
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='.special-kibo-alarm-',
                                             dir=self._path.parent, delete=False) as stream:
                pending = Path(stream.name)
                json.dump(dict(schema=1, enabled=value.enabled, custom=custom), stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pending, self._path)
        except OSError:
            raise AlarmError('提示音设置保存失败。') from None
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)
        self._settings = value

    def _view(self, settings):
        return dict(ok=True, readonly=self.readonly, enabled=settings.enabled,
                    filename=settings.filename, default_name=_DEFAULT_NAME)

    def read(self):
        with self._lock:
            return self._view(self._load())

    def _change(self, change):
        with self._lock:
            if self.readonly:
                raise AlarmError('只读模式不能修改提示音。')
            current = self._load()
            value = change(current)
            if value != current:
                self._save(value)
                if value.enabled != current.enabled:
                    self._armed_at = self._clock()
                if not value.enabled:
                    self._pending = False
            return self._view(value)

    def set_enabled(self, enabled):
        if type(enabled) is not bool:
            raise AlarmError('提示音开关无效。')
        return self._change(lambda current: _Settings(enabled, current.filename, current.audio))

    def set_sound(self, filename, audio):
        validate_mp3(filename, audio)
        return self._change(lambda current: _Settings(current.enabled, filename, bytes(audio)))

    def reset_sound(self):
        return self._change(lambda current: _Settings(current.enabled))

    def armed_at(self):
        with self._lock:
            if self.readonly or self._closed:
                return None
            try:
                return self._armed_at if self._load().enabled else None
            except AlarmError:
                return None

    def notify(self, armed_at):
        with self._lock:
            if sys.platform != 'win32' or armed_at is None or self.armed_at() != armed_at:
                return
            self._pending = True
            if self._worker is None:
                self._worker = threading.Thread(target=self._play_pending, name='apap-special-kibo-alarm', daemon=True)
                self._worker.start()

    def _play_pending(self):
        while True:
            with self._lock:
                if not self._pending or self.armed_at() is None:
                    self._pending = False
                    self._worker = None
                    return
                self._pending = False
                clip = self._settings.audio
            try:
                if clip is None:
                    path = self._program_root / 'frontend/dist' / _DEFAULT_FILE
                    if not path.is_file():
                        path = self._program_root / 'frontend/public' / _DEFAULT_FILE
                    self._player(path)
                else:
                    with tempfile.TemporaryDirectory(prefix='apap-kibo-alarm-') as directory:
                        path = Path(directory) / 'alarm.mp3'
                        path.write_bytes(clip)
                        self._player(path)
            except (OSError, AlarmError) as exc:
                logging.getLogger(__name__).warning('特殊奇波提示音播放失败：%s', exc)

    def test_play(self):
        with self._lock:
            if self._closed:
                raise AlarmError('提示音服务已关闭。')
            settings = self._load()
            clip = settings.audio
        if sys.platform != 'win32':
            raise AlarmError('当前平台不支持提示音播放。')
        def _worker():
            try:
                if clip is None:
                    path = self._program_root / 'frontend/dist' / _DEFAULT_FILE
                    if not path.is_file():
                        path = self._program_root / 'frontend/public' / _DEFAULT_FILE
                    self._player(path)
                else:
                    with tempfile.TemporaryDirectory(prefix='apap-kibo-alarm-') as directory:
                        path = Path(directory) / 'alarm.mp3'
                        path.write_bytes(clip)
                        self._player(path)
            except (OSError, AlarmError) as exc:
                logging.getLogger(__name__).warning('特殊奇波提示音试听失败：%s', exc)
        threading.Thread(target=_worker, name='apap-special-kibo-alarm-test', daemon=True).start()
        return {'ok': True}

    def close(self):
        with self._lock:
            self._closed = True
            self._pending = False
