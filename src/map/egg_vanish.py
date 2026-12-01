"""奇波蛋 40m 范围内复扫未见时标记“已消失”的持久化存储与判定。"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time

SCHEMA_VERSION = 1
VANISH_CHECK_RADIUS_M = 40.0
VANISH_MATCH_RADIUS_M = 25.0
EGG_SEEN_GUARD_RADIUS_M = 45.0
MIN_ABSENT_FRAMES = 3
RECENT_GRACE_SECONDS = 15.0
_LOCK = threading.RLock()


def _store_path(root: str | Path) -> Path:
    return Path(root).resolve() / 'special_kibo_outputs' / 'egg_vanished.json'


def _read_store(path: Path) -> dict:
    if not path.is_file():
        return {'schema_version': SCHEMA_VERSION, 'maps': {}}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or not isinstance(data.get('maps'), dict):
            return {'schema_version': SCHEMA_VERSION, 'maps': {}}
        return data
    except (OSError, ValueError):
        return {'schema_version': SCHEMA_VERSION, 'maps': {}}


def _write_store(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    fd, tmp_name = tempfile.mkstemp(prefix='.egg-vanished-', suffix='.tmp', dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def load_vanished_eggs(root: str | Path, map_id: str) -> list[dict]:
    with _LOCK:
        data = _read_store(_store_path(root))
        rows = data.get('maps', {}).get(map_id, [])
        if not isinstance(rows, list):
            return []
        return [dict(r) for r in rows if isinstance(r, dict)
                and isinstance(r.get('x'), (int, float))
                and isinstance(r.get('y'), (int, float))
                and isinstance(r.get('vanished_at'), (int, float))]


def find_vanished_match(records: list[dict], x: float, y: float, last_seen: float | None, *,
                        units_per_meter: float = 3.2768,
                        match_radius_m: float = VANISH_MATCH_RADIUS_M) -> dict | None:
    if not records or not (math.isfinite(x) and math.isfinite(y)):
        return None
    limit = float(match_radius_m) * float(units_per_meter or 3.2768)
    seen_ts = float(last_seen) if isinstance(last_seen, (int, float)) and math.isfinite(last_seen) else 0.0
    best = None
    best_ts = seen_ts
    for rec in records:
        rx, ry = float(rec['x']), float(rec['y'])
        ts = float(rec['vanished_at'])
        if ts <= best_ts:
            continue
        if math.hypot(rx - x, ry - y) <= limit:
            best = rec
            best_ts = ts
    return best


def mark_egg_vanished(root: str | Path, map_id: str, x: float, y: float, *,
                      vanished_at: float | None = None,
                      reason: str = 'absent_within_40m',
                      units_per_meter: float = 3.2768) -> dict:
    ts = float(time.time() if vanished_at is None else vanished_at)
    merge_limit = float(VANISH_MATCH_RADIUS_M) * float(units_per_meter or 3.2768)
    path = _store_path(root)
    with _LOCK:
        data = _read_store(path)
        maps = data.setdefault('maps', {})
        rows = maps.get(map_id)
        if not isinstance(rows, list):
            rows = []
            maps[map_id] = rows
        for rec in rows:
            if (isinstance(rec, dict)
                    and isinstance(rec.get('x'), (int, float))
                    and isinstance(rec.get('y'), (int, float))
                    and math.hypot(float(rec['x']) - x, float(rec['y']) - y) <= merge_limit):
                rec['x'] = round(float(x), 2)
                rec['y'] = round(float(y), 2)
                rec['vanished_at'] = max(float(rec.get('vanished_at') or 0.0), ts)
                rec['reason'] = reason
                _write_store(path, data)
                return dict(rec)
        entry = {'x': round(float(x), 2), 'y': round(float(y), 2),
                 'vanished_at': ts, 'reason': reason}
        rows.append(entry)
        _write_store(path, data)
        return dict(entry)


def evaluate_patrol_egg_vanish(root: str | Path, map_id: str, units_per_meter: float,
                               verified_positions: list[tuple[float, float]],
                               detected_egg_positions: list[tuple[float, float]],
                               known_eggs: list[dict], *,
                               now: float | None = None,
                               radius_m: float = VANISH_CHECK_RADIUS_M,
                               min_frames: int = MIN_ABSENT_FRAMES,
                               grace_seconds: float = RECENT_GRACE_SECONDS) -> int:
    """航线结算时纯距离比对（<1ms），零飞行开销：经过已知活跃蛋 40m 内多帧仍未扫到则标记已消失。"""
    if not verified_positions or not known_eggs:
        return 0
    ts = float(time.time() if now is None else now)
    units = float(units_per_meter or 3.2768)
    check_r = float(radius_m) * units
    seen_r = float(EGG_SEEN_GUARD_RADIUS_M) * units
    marked = 0
    for egg in known_eggs:
        if egg.get('vanished'):
            continue
        pos = egg.get('position')
        if not isinstance(pos, (list, tuple)) or len(pos) != 2:
            continue
        ex, ey = float(pos[0]), float(pos[1])
        if not (math.isfinite(ex) and math.isfinite(ey)):
            continue
        last_seen = egg.get('last_seen')
        if isinstance(last_seen, (int, float)) and ts - float(last_seen) < grace_seconds:
            continue
        if any(math.hypot(dx - ex, dy - ey) <= seen_r for dx, dy in detected_egg_positions):
            continue
        hits = sum(1 for px, py in verified_positions if math.hypot(px - ex, py - ey) <= check_r)
        if hits >= min_frames:
            mark_egg_vanished(root, map_id, ex, ey, vanished_at=ts,
                              reason='patrol_absent_within_40m', units_per_meter=units)
            marked += 1
    return marked


class LiveEggVanishTracker:
    """常驻扫描实时 40m 未见判定：连续多帧在 40m 内未扫到已知活跃蛋时标记已消失。"""

    def __init__(self, root: str | Path, map_id: str, units_per_meter: float, *,
                 radius_m: float = VANISH_CHECK_RADIUS_M,
                 min_frames: int = MIN_ABSENT_FRAMES,
                 grace_seconds: float = RECENT_GRACE_SECONDS):
        self.root = Path(root).resolve()
        self.map_id = map_id
        self.units = float(units_per_meter or 3.2768)
        self.check_r = float(radius_m) * self.units
        self.seen_r = float(EGG_SEEN_GUARD_RADIUS_M) * self.units
        self.min_frames = int(min_frames)
        self.grace_seconds = float(grace_seconds)
        self._targets: list[dict] = []
        self._counts: dict[int, int] = {}
        self._last_reload = 0.0
        self.marked_count = 0

    def reload(self, active_eggs: list[dict]) -> None:
        fresh = []
        for egg in active_eggs or ():
            if egg.get('vanished'):
                continue
            pos = egg.get('position')
            if not isinstance(pos, (list, tuple)) or len(pos) != 2:
                continue
            ex, ey = float(pos[0]), float(pos[1])
            if math.isfinite(ex) and math.isfinite(ey):
                fresh.append({'x': ex, 'y': ey, 'last_seen': float(egg.get('last_seen') or 0.0)})
        self._targets = fresh
        self._counts.clear()
        self._last_reload = time.monotonic()

    def needs_reload(self, interval: float = 15.0) -> bool:
        return (time.monotonic() - self._last_reload) >= interval

    def observe(self, pos: tuple[float, float], detected_eggs: list[tuple[float, float]], *,
                now: float | None = None) -> int:
        if not self._targets:
            return 0
        ts = float(time.time() if now is None else now)
        px, py = float(pos[0]), float(pos[1])
        newly_marked = 0
        remaining = []
        for idx, egg in enumerate(self._targets):
            ex, ey = egg['x'], egg['y']
            if any(math.hypot(dx - ex, dy - ey) <= self.seen_r for dx, dy in detected_eggs):
                self._counts.pop(idx, None)
                egg['last_seen'] = ts
                remaining.append(egg)
                continue
            if ts - egg['last_seen'] < self.grace_seconds:
                remaining.append(egg)
                continue
            if math.hypot(px - ex, py - ey) <= self.check_r:
                count = self._counts.get(idx, 0) + 1
                if count >= self.min_frames:
                    mark_egg_vanished(self.root, self.map_id, ex, ey, vanished_at=ts,
                                      reason='persistent_scan_absent_within_40m',
                                      units_per_meter=self.units)
                    self.marked_count += 1
                    newly_marked += 1
                    self._counts.pop(idx, None)
                    continue
                self._counts[idx] = count
            remaining.append(egg)
        if newly_marked:
            self._targets = remaining
            self._counts.clear()
        return newly_marked
