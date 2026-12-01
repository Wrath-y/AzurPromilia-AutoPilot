"""只读原型：XY 节点与独立升降输入秒数，不定义真实高度。"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import math

from src.autopilot.guidance import project
from src.map.input_track import MAX_SAMPLE_GAP, number, validate_input_track


@dataclass(frozen=True)
class FlightNode:
    t: float
    xy: tuple[float, float]
    phase: str
    segment: int
    required: bool = False


@dataclass(frozen=True)
class VerticalAction:
    source_id: str
    key: str
    start_t: float
    end_t: float
    seconds: float
    status: str
    phase: str


@dataclass(frozen=True)
class FlightPlan:
    nodes: tuple[FlightNode, ...]
    actions: tuple[VerticalAction, ...]
    until: float
    gaps: tuple[tuple[float, float], ...]
    source_issues: tuple[str, ...]
    forward_start: float | None
    forward_end: float | None

    @property
    def progress(self):
        result = [0.]
        for a, b in zip(self.nodes, self.nodes[1:]):
            result.append(result[-1]+math.dist(a.xy, b.xy))
        return tuple(result)


def _continuous(a, b):
    return (a['segment'] == b['segment'] and a['phase'] == b['phase'] != 'unknown'
            and b['t']-a['t'] <= MAX_SAMPLE_GAP)


def _simplify(nodes, locked, tolerance):
    # 守住已批准的时间边界，再在每个连续小片段内用横向距离精简。
    keep = set(locked)
    stack = list(zip(locked, locked[1:]))
    while stack:
        left, right = stack.pop()
        a, b = nodes[left].xy, nodes[right].xy
        if right-left < 2:
            continue
        error, split = max((math.dist(nodes[i].xy, project(nodes[i].xy, a, b)[1]), i)
                           for i in range(left+1, right))
        if error > tolerance:
            keep.add(split)
            stack.extend(((left, split), (split, right)))
    return tuple(nodes[i] for i in sorted(keep))


def compile_nodes(track, waypoints=(), *, until=20., edits=None, tolerance=2.0):
    """源时间前缀；edits 仅是选定源节点的局部 XY 预览，不变更原始数据。"""
    raw = validate_input_track(track)
    samples = raw['samples']
    if len(samples) < 2 or not number(until, 0.001, 20.) or not number(tolerance, 0., 10.):
        raise ValueError('需要有效采样；离线原型只支持前 20 秒。')
    times = [r['t'] for r in samples]
    until = min(float(until), raw['duration'])
    if until <= times[0]:
        raise ValueError('原型时窗内没有位置。')
    gaps = [(a['t'], min(b['t'], until)) for a, b in zip(samples, samples[1:])
            if a['t'] < until and not _continuous(a, b)]
    if times[0] > 0:
        gaps.insert(0, (0., times[0]))
    if times[-1] < until:
        gaps.append((times[-1], until))

    def sample(t, required=False):
        i = bisect_left(times, t)
        if i < len(times) and times[i] == t:
            r = samples[i]
            return FlightNode(t, (r['x'], r['y']), r['phase'], r['segment'], required)
        if not 0 < i < len(times) or not _continuous(samples[i-1], samples[i]):
            return None
        a, b = samples[i-1], samples[i]
        f = (t-a['t'])/(b['t']-a['t'])
        return FlightNode(t, tuple(a[k]+f*(b[k]-a[k]) for k in ('x', 'y')), a['phase'], a['segment'], required)

    knots = {t for t in times if t <= until}
    pinned = {min(knots), max(knots), until}
    required = {w.get('track_t') for w in waypoints if w.get('must_reach') and w.get('track_t') is not None
                and times[0] <= w['track_t'] <= until}
    pinned.update(required)
    pinned.update(t for gap in gaps for t in gap if times[0] <= t <= until)
    actions = []
    for row in raw['intervals']:
        start, end = row['start'], row['end']
        if start >= until:
            break
        pinned.update((start, min(end, until)))
        if row['key'] not in ('Space', 'Ctrl'):
            continue
        a, b = sample(start), sample(min(end, until))
        if end > until:
            status = 'window_cut'
        elif not a or not b or any(lo < end and start < hi for lo, hi in gaps):
            status = 'missing_evidence'
        elif row['phase'] != 'air' or a.phase != 'air' or b.phase != 'air':
            status = 'unsupported_phase'
        elif math.dist(a.xy, b.xy) < 1.:
            status = 'stationary'
        else:
            status = 'ready'
        actions.append(VerticalAction(row['id'], row['key'], start, end, end-start, status, row['phase']))

    edits = {} if edits is None else edits
    if any(not number(t, times[0], until) for t in edits):
        raise ValueError('预览节点不在离线时窗。')
    pinned.update(edits)
    nodes, locked = [], []
    for t in sorted(knots | pinned):
        node = sample(t, t in required)
        if node is None:
            if t in required or t in edits:
                raise ValueError('节点没有连续源位置证据。')
            continue
        if t in edits:
            xy = edits[t]
            if not isinstance(xy, (tuple, list)) or len(xy) != 2 or not all(number(v, -100000, 100000) for v in xy):
                raise ValueError('预览节点坐标无效。')
            node = FlightNode(t, tuple(xy), node.phase, node.segment, node.required)
        if t in pinned:
            locked.append(len(nodes))
        nodes.append(node)
    if len(nodes) < 2:
        raise ValueError('原型时窗内至少需要两个位置。')
    forward = [r for r in raw['intervals'] if r['key'] == 'W' and r['phase'] == 'air' and r['start'] < until]
    unsupported = any(r['key'] not in ('W', 'Space', 'Ctrl') and r['start'] < until for r in raw['intervals'])
    issues = tuple(raw['issues'])
    if len(forward) != 1 or unsupported:
        issues += ('离线原型只支持单段空中连续前进。',)
    start, end = (forward[0]['start'], forward[0]['end']) if len(forward) == 1 else (None, None)
    # 同一直线上的折返也必须保留，垂距为零不代表能直通。
    for i, (a, b, c) in enumerate(zip(nodes, nodes[1:], nodes[2:]), 1):
        incoming = (b.xy[0]-a.xy[0], b.xy[1]-a.xy[1])
        outgoing = (c.xy[0]-b.xy[0], c.xy[1]-b.xy[1])
        if min(math.hypot(*incoming), math.hypot(*outgoing)) >= 1. and sum(x*y for x, y in zip(incoming, outgoing)) < 0:
            locked.append(i)
    return FlightPlan(_simplify(nodes, sorted(set(locked) | {0, len(nodes)-1}), tolerance),
                      tuple(actions), until, tuple(gaps), issues, start, end)
