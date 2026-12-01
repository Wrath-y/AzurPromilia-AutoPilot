"""输入轨的静止原点证据；不平均坐标、不把箭头搬到另一帧，也不从动作反推姿势。"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

POLICY = 'stable_v1'
ORIGIN_ISSUE = '首个按键或鼠标转向前缺少稳定的同帧位置与原点朝向；请静止等待原点就绪再操作。'
FRAMES = 3
MAX_DRIFT = 1.0  # 世界单位，不是米
MAX_TURN = 4.0  # 度，按圆周距离计算
MAX_GAP = 1.25


@dataclass(frozen=True)
class Origin:
    index: int
    source_start: float
    x: float
    y: float
    heading: float
    phase: str
    confirmed_at: float
    snapshot: bool = False


def _valid(p):
    return (p.get('phase') in ('air', 'ground') and all(type(p.get(k)) in (float, int)
            and math.isfinite(p[k]) for k in ('x', 'y', 't', 'heading')))


def _near(a, b):
    return (a['segment'] == b['segment'] and a['phase'] == b['phase']
            and math.hypot(a['x']-b['x'], a['y']-b['y']) <= MAX_DRIFT
            and abs((a['heading']-b['heading']+180) % 360-180) <= MAX_TURN)


def _origin(i, p, confirmed, snapshot=False):
    return Origin(i, p['t'], p['x'], p['y'], p['heading'], p['phase'], confirmed, snapshot)


class OriginWindow:
    """同一静止姿势的连续世界帧；过时、未知、相位变化或漂移都要重新取得证据。"""
    def __init__(self):
        self.window = deque(maxlen=FRAMES)
        self.origin = self.anchor = self.last = None

    def observe(self, i, p):
        valid = _valid(p)
        if not valid or (self.last is not None and not 0 < p['t']-self.last <= MAX_GAP):
            self.window.clear()
            self.origin = self.anchor = None
        self.last = p['t']
        if not valid:
            return
        if self.anchor is not None and not _near(self.anchor, p):
            self.window.clear()
            self.origin = self.anchor = None
        while self.window and not all(_near(q, p) for _, q in self.window):
            self.window.popleft()
            self.origin = self.anchor = None
        self.window.append((i, p))
        if self.origin is None and len(self.window) == FRAMES:
            first, self.anchor = self.window[0]
            self.origin = _origin(first, self.anchor, p['t'])


def resolve_origin(samples, first_input=math.inf, *, legacy_snapshot=False):
    """源域严格读取 t < first_input 的帧。返回稳定簇的首帧，而非就绪帧。

    仅无新规则字段的旧轨：输入前不足三帧、t=0 已有完整快照且无矛盾时保留原点。
    t=0 输入只能用同刻已存快照，不会查看任何更晚帧来补朝向。
    """
    window = OriginWindow()
    count = 0
    for i, p in enumerate(samples):
        if p['t'] >= first_input:
            break
        window.observe(i, p)
        count += 1
    if count and first_input != math.inf and first_input-window.last > MAX_GAP:
        return None
    if window.origin is not None:
        return window.origin
    if legacy_snapshot and samples and count < FRAMES:
        p = samples[0]
        if (p['t'] == 0 and p['t'] <= first_input and _valid(p)
                and all(_valid(q) and _near(p, q) for q in samples[1:count])):
            return _origin(0, p, p['t'], True)
    return None


def track_origin(raw):
    first = min(min((a['start'] for a in raw['intervals']), default=math.inf),
                min((r['t'] for r in raw['turns']), default=math.inf))
    return resolve_origin(raw['samples'], first, legacy_snapshot='origin_policy' not in raw)


def departure_digest(route):
    """显式声明绑定原轨、路线 ID、目录点；调用者先 validate_route（不含旧声明）。"""
    import hashlib
    import json
    from src.map.input_track import input_track_replay_issues
    raw = route.get('input_track')
    problems = input_track_replay_issues(raw)
    if problems:
        raise ValueError('输入轨不完整，不能确认地面长按起飞：' + '；'.join(problems))
    ref = route['waypoints'][0].get('departure_ref')
    origin = track_origin(raw)
    actions = raw['intervals']
    first = actions[0]
    if (not ref or origin.snapshot or first['key'] != 'Space' or first['phase'] != 'air'
            or any(p['phase'] != 'air' for p in raw['samples'][origin.index:])
            or any(a['phase'] != 'air' for a in actions)
            or first['end']-first['start'] < .45
            or (len(actions)>1 and actions[1]['start']-first['start'] < .45)
            or any(r['t'] <= first['start'] for r in raw['turns'])):
        raise ValueError('需明确的本图传送点、稳定原点和单独起始的空中长按 Space（至少 0.45 秒），不能推测起飞。')
    def canonical(v):
        if isinstance(v, dict):
            return {k:canonical(x) for k,x in v.items()}
        if isinstance(v, list):
            return [canonical(x) for x in v]
        return int(v) if isinstance(v, float) and v.is_integer() else v
    payload = canonical(['ground_space_confirmed.v1', route['id'], ref, raw])
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
