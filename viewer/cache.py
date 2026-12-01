"""Bounded, file-version JSON cache; callers never share mutable parsed values."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import json
from pathlib import Path
import threading


class JsonFileCache:
    """Cache by absolute path + ns timestamps + size (and replacement identity).

    A bounded set of striped locks serializes reads of the same file version.
    Stat checks remain live; missing/deleted files evict the previous entry.
    Only parsing is cached, not map filtering, current-period or dismissal views.
    """

    def __init__(self, max_entries=2048, max_bytes=64 * 1024 * 1024, *, project=None):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        # 历史索引只保留小投影，不让循环扫描的大报告挤掉当前航迹。
        self._project = project
        self._entries = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self._file_locks = [threading.Lock() for _ in range(64)]
        self._counts = {'hits': 0, 'misses': 0, 'parses': 0}

    @staticmethod
    def _version(stat):
        return (stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns, stat.st_ino)

    def _discard_locked(self, key):
        old = self._entries.pop(key, None)
        if old is not None:
            self._bytes -= old[2]

    def read(self, path, default=None, *, copy=True):
        """copy=False 返回缓存内的共享对象，调用方只能读、不得修改或外传。"""
        path = Path(path).absolute()
        key = str(path)
        with self._file_locks[hash(key) % len(self._file_locks)]:
            for _ in range(4):
                try:
                    version = self._version(path.stat())
                except FileNotFoundError:
                    with self._lock:
                        self._discard_locked(key)
                    return deepcopy(default)
                if version[1] > 32 * 1024 * 1024:
                    raise ValueError('JSON 文件超过读取上限')
                with self._lock:
                    entry = self._entries.get(key)
                    if entry is not None and entry[0] == version:
                        self._entries.move_to_end(key)
                        self._counts['hits'] += 1
                        value = entry[1]
                        hit = True
                    else:
                        self._discard_locked(key)
                        self._counts['misses'] += 1
                        hit = False
                if hit:
                    return deepcopy(value) if copy else value
                try:
                    text = path.read_text(encoding='utf-8')
                    if self._version(path.stat()) != version:
                        continue  # A writer replaced this file while it was read.
                except FileNotFoundError:
                    continue
                with self._lock:
                    self._counts['parses'] += 1
                value = json.loads(text)
                if self._project is not None:
                    value = self._project(value)
                if self._version(path.stat()) != version:
                    continue
                size = (version[1] if self._project is None else
                        len(json.dumps(value, ensure_ascii=False).encode('utf-8')))
                with self._lock:
                    if size <= self.max_bytes:
                        self._entries[key] = (version, value, size)
                        self._bytes += size
                        while len(self._entries) > self.max_entries or self._bytes > self.max_bytes:
                            self._discard_locked(next(iter(self._entries)))
                return deepcopy(value) if copy else value
        raise OSError(f'读取期间 JSON 文件持续变化：{path}')

    def info(self):
        with self._lock:
            return {**self._counts, 'entries': len(self._entries), 'bytes': self._bytes}


def indexed_json_files(base, pattern, *, limit=None):
    """Live file index; deletion/replacement races do not abort an entire poll."""
    found = []
    for path in Path(base).glob(pattern):
        try:
            if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
                continue
            stat = path.stat()
            if path.is_file():
                found.append((path, stat))
        except OSError:
            continue
    found.sort(key=lambda item: (item[1].st_mtime_ns, str(item[0])), reverse=True)
    return found[:limit] if limit is not None else found
