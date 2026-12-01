"""仅保存地图/会话归档索引，不移动或改写任何报告与证据。"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import threading
import time

from src.core.file_util import atomic_write_json


_LOCK = threading.RLock()


def safe_index_path(root, name):
    root = Path(root).resolve()
    path = root / 'special_kibo_outputs' / name
    if (any(p.is_symlink() or getattr(p, 'is_junction', lambda: False)()
            for p in (path, *path.parents) if p != root and root in p.parents)
            or not path.resolve().is_relative_to(root)):
        raise ValueError('管理索引路径不能是链接或位于数据目录之外')
    return path


class RunArchiveStore:
    """进程内跨实例串行，落盘成功才发布；读坏索引时拒绝覆盖。"""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def _read_locked(self):
        import json
        path = safe_index_path(self.root, 'viewer_archives.json')
        if not path.exists():
            return {'schema': 1, 'maps': {}}
        if path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError('归档索引超过读取上限')
        data = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(data, dict) or type(data.get('schema')) is not int
                or data['schema'] != 1 or not isinstance(data.get('maps'), dict)
                or any(not isinstance(table, dict) or any(
                    not isinstance(rid, str) or not isinstance(entry, dict)
                    or not isinstance(entry.get('archived_at'), (int, float))
                    for rid, entry in table.items()) for table in data['maps'].values())):
            raise ValueError('归档索引损坏，拒绝覆盖')
        return data

    def archived(self, mid):
        with _LOCK:
            return deepcopy(self._read_locked()['maps'].get(mid, {}))

    def change(self, mid, ids, action):
        with _LOCK:
            previous = self._read_locked()
            data = deepcopy(previous)
            table = data['maps'].setdefault(mid, {})
            changed = []
            for rid in ids:
                if action == 'archive' and rid not in table:
                    table[rid] = {'archived_at': time.time()}
                    changed.append(rid)
                elif action == 'restore' and rid in table:
                    table.pop(rid)
                    changed.append(rid)
            if changed:
                atomic_write_json(safe_index_path(self.root, 'viewer_archives.json'), data)
            return changed
