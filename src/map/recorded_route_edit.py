"""录制几何派生：原输入只读，所选直线区间使用空中净升降。"""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re


VERSION = 1
_ID = re.compile(r'^[A-Za-z0-9_-]{1,80}$')


def source_digest(track):
    def canonical(value):
        if isinstance(value, dict):
            return {key: canonical(item) for key, item in value.items()}
        if isinstance(value, list):
            return [canonical(item) for item in value]
        return int(value) if isinstance(value, float) and value.is_integer() else value
    return sha256(json.dumps(canonical(track), sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def net_vertical(track, start, end):
    return sum(max(0., min(end, action['end']) - max(start, action['start'])) *
               (1. if action['key'] == 'Space' else -1.) for action in track['intervals']
               if action['phase'] == 'air' and action['key'] in ('Space', 'Ctrl'))


def canonical_edit(track, points, edit, *, preview=False):
    if track is None or not isinstance(edit, dict) or set(edit) != {'version', 'source_digest', 'spans'}:
        raise ValueError('派生编辑需要完整原输入轨及版本、源指纹、区间。')
    if type(edit['version']) is not int or edit['version'] != VERSION:
        raise ValueError('未知的录制编辑版本。')
    digest = source_digest(track)
    if edit['source_digest'] != digest and not (preview and edit['source_digest'] == ''):
        raise ValueError('录制源指纹已变化，请恢复匹配的原输入轨。')
    spans = edit['spans']
    if not isinstance(spans, list) or not 0 < len(spans) <= 2048:
        raise ValueError('派生录制须有1～2048个编辑区间。')
    timed = [p for p in points if p.get('track_t') is not None]
    adjacent = {(a['id'], b['id']): (a['track_t'], b['track_t']) for a, b in zip(timed, timed[1:])}
    ids, pairs, result = set(), set(), []
    previous = -1.
    for row in spans:
        required = {'id', 'start_t', 'end_t', 'start_id', 'end_id'}
        if not isinstance(row, dict) or not required <= set(row) <= required | {'net_vertical_seconds'}:
            raise ValueError('派生区间字段无效。')
        identity, start, end = row['id'], row['start_t'], row['end_t']
        pair = row['start_id'], row['end_id']
        if not isinstance(identity, str) or not _ID.fullmatch(identity) or identity in ids or pair in pairs:
            raise ValueError('派生区间ID无效或重复。')
        if (type(start) not in (int, float) or type(end) not in (int, float)
                or not 0 <= start < end <= track['duration'] or start < previous
                or adjacent.get(pair) != (start, end)):
            raise ValueError('派生区间必须按源时间排列并连接相邻保留点。')
        value = net_vertical(track, start, end)
        if not preview and (type(row.get('net_vertical_seconds')) not in (int, float)
                            or not math.isclose(row['net_vertical_seconds'], value, rel_tol=0., abs_tol=1e-7)):
            raise ValueError('派生净升降与原始空中输入不一致。')
        result.append(dict(id=identity, start_t=start, end_t=end, start_id=pair[0], end_id=pair[1],
                           net_vertical_seconds=value))
        previous = end
        ids.add(identity)
        pairs.add(pair)
    return dict(version=VERSION, source_digest=digest, spans=result)


def preview_edit(route, candidate, *, world_map=None):
    from src.map.patrol_routes import RouteError, validate_route
    original = validate_route(route, world_map).to_dict()
    if not isinstance(candidate, dict) or candidate.get('input_track') != original.get('input_track'):
        raise RouteError('几何编辑不能改写原输入轨。')
    if candidate.get('id') != original['id']:
        raise RouteError('编辑期间线路身份已变化。')
    result = deepcopy(candidate)
    if 'recorded_vertical' in original:
        result['recorded_vertical'] = original['recorded_vertical']
    else:
        result.pop('recorded_vertical', None)
    try:
        result['recorded_edit'] = canonical_edit(original.get('input_track'), result.get('waypoints', []),
                                                result.get('recorded_edit'), preview=True)
    except (ValueError, TypeError, KeyError) as exc:
        raise RouteError(str(exc)) from exc
    # 不允许把拖动／删点藏在没有调度信息的区间；既有派生仍须带着保存。
    old = [p for p in original['waypoints'] if p.get('track_t') is not None]
    new = [p for p in result['waypoints'] if p.get('track_t') is not None]
    before = {p['id']: (i, p) for i, p in enumerate(old)}
    changed = {(s['start_id'], s['end_id']) for s in result['recorded_edit']['spans']}
    prior = original.get('recorded_edit', {}).get('spans', [])
    for a, b in zip(new, new[1:]):
        if a['id'] not in before or b['id'] not in before:
            raise RouteError('录制几何编辑只能保留原有采样点。')
        ia, pa = before[a['id']]
        ib, pb = before[b['id']]
        inherited = any(s['start_t'] < b['track_t'] and a['track_t'] < s['end_t'] for s in prior)
        moved = any(p[k] != q[k] for p, q in ((a, pa), (b, pb)) for k in ('x', 'y'))
        if (ib != ia + 1 or moved or inherited) and (a['id'], b['id']) not in changed:
            raise RouteError('删点或拖点须同步保存相邻执行区间。')
    if not new or not old or (new[0]['id'], new[-1]['id']) != (old[0]['id'], old[-1]['id']):
        raise RouteError('起点和终点请使用专门入口，不能从内部选区删除。')
    canonical = validate_route(result, world_map).to_dict()
    plan = project(canonical)
    return dict(ok=True, route=canonical, source_digest=canonical['recorded_edit']['source_digest'],
                execution=dict(mode='derived_feedback', version='recorded-feedback-v1', legs=len(plan),
                    departure=departure_geometry(canonical['input_track'], plan),
                    edited_spans=len(canonical['recorded_edit']['spans']),
                    net_vertical_seconds=sum(s['net_vertical_seconds'] for s in canonical['recorded_edit']['spans']),
                    height_source='air_input_seconds'))


@dataclass(frozen=True)
class FeedbackLeg:
    start_t: float
    end_t: float
    start: tuple[float, float]
    end: tuple[float, float]
    phase: str
    segment: int
    edited: bool
    intervals: tuple[dict, ...]
    net_seconds: float | None = None
    boundary: bool = False
    gap: bool = False

    @property
    def length(self):
        return math.dist(self.start, self.end)

    def vertical_due(self, progress, elapsed):
        progress = min(1., max(0., progress))
        if self.net_seconds is not None:
            # 原地升降用局部时钟；有水平长度则随实际进度，不在终点才一次补做。
            fraction = min(1., max(0., elapsed) / max(abs(self.net_seconds), 1e-9)) if self.length < 1e-7 else progress
            return {'Space': max(0., self.net_seconds) * fraction,
                    'Ctrl': max(0., -self.net_seconds) * fraction}
        local = self.start_t + min(max(0., elapsed), self.end_t - self.start_t) if self.length < 1e-7 else (
            self.start_t + (self.end_t - self.start_t) * progress)
        return {key: sum(max(0., min(local, row['end']) - max(self.start_t, row['start']))
                         for row in self.intervals if row['phase'] == 'air' and row['key'] == key)
                for key in ('Space', 'Ctrl')}


def _xy_at(points, t):
    times = [p['track_t'] for p in points]
    index = max(0, min(len(points) - 2, bisect_right(times, t) - 1))
    a, b = points[index:index + 2]
    f = min(1., max(0., (t - a['track_t']) / max(1e-9, b['track_t'] - a['track_t'])))
    return a['x'] + (b['x'] - a['x']) * f, a['y'] + (b['y'] - a['y']) * f


def departure_geometry(track, legs, *, units=3.2768):
    """首段方向仅用于计划预检；稳定源箭头不是现场镜头方向。"""
    from src.map.input_origin import MAX_GAP, track_origin

    origin = track_origin(track)
    if origin is None:
        return None
    samples = track['samples']
    horizontal = next((a['start'] for a in track['intervals']
                       if a['key'] in ('W', 'A', 'S', 'D') and a['end'] > origin.source_start), None)
    start_xy = (origin.x, origin.y)
    if horizontal is None:
        return None

    def heading(a, b):
        return math.degrees(math.atan2(b[1]-a[1], b[0]-a[0])) % 360.

    source_bearing = None
    previous = samples[origin.index]
    for point in samples[origin.index+1:]:
        if (point['segment'] != previous['segment'] or point['phase'] == 'unknown'
                or point['t']-previous['t'] > MAX_GAP or point['t'] > horizontal + 4.):
            break
        previous = point
        if point['t'] < horizontal:
            continue
        xy = (point['x'], point['y'])
        if math.dist(start_xy, xy) >= 2. * units:
            source_bearing = heading(start_xy, xy)
            break
    if source_bearing is None:
        return None

    for leg in legs:
        if leg.gap or leg.phase == 'unknown':
            return None
        if leg.end_t <= origin.source_start or math.dist(start_xy, leg.end) < .75 * units:
            continue
        target = heading(start_xy, leg.end)
        delta = abs((target-source_bearing+180.) % 360.-180.)
        turn = abs((target-origin.heading+180.) % 360.-180.)
        distance = math.dist(start_xy, leg.end) / units
        # 保护短出发段，不能把编辑后的近距离折返交给原地转身预算硬闯。
        blocked = leg.phase == 'air' and delta >= 90. and turn >= 100. and distance <= 25.
        reason = (f'编辑后首段需转向约 {turn:.0f}°（原始首段约 {source_bearing:.0f}°，'
                  f'编辑后约 {target:.0f}°）。请保留原起步段，把平滑范围移到起飞后。') if blocked else None
        return dict(source_bearing=source_bearing, target_bearing=target, source_heading=origin.heading,
                    change_deg=delta, turn_deg=turn, distance_m=distance, blocked=blocked, reason=reason)
    return None


def check_departure_geometry(route, *, units):
    legs = project(route)
    if any(leg.phase == 'unknown' or leg.gap for leg in legs):
        raise ValueError('派生路线含未知空地阶段或真实采样缺口。')
    return departure_geometry(route['input_track'], legs, units=units)


def project(route):
    """只在当前有序区间投影，不以整条路线最近点跨过交叉与折返。"""
    track = route['input_track']
    points = [p for p in route['waypoints'] if p.get('track_t') is not None]
    if len(points) < 2:
        raise ValueError('派生执行至少需要两个带源时间的点。')
    edit = canonical_edit(track, route['waypoints'], route['recorded_edit'])
    samples, intervals = track['samples'], track['intervals']
    sample_times = [p['t'] for p in samples]
    cuts = {p['track_t'] for p in points}
    for a, b in zip(samples, samples[1:]):
        if a['x'] == b['x'] and a['y'] == b['y']:
            cuts.update((a['t'], b['t']))
        if a['phase'] != b['phase'] or a['segment'] != b['segment'] or b['t'] - a['t'] > 1.25:
            cuts.update((a['t'], b['t']))
    for action in intervals:
        cuts.update((action['start'], action['end']))
    lo, hi = points[0]['track_t'], points[-1]['track_t']
    ordered = sorted(t for t in cuts if lo <= t <= hi)
    result = []
    for start, end in zip(ordered, ordered[1:]):
        at = min(len(samples) - 1, max(0, bisect_right(sample_times, (start + end) * .5) - 1))
        sample = samples[at]
        span = next((s for s in edit['spans'] if s['start_t'] <= start and end <= s['end_t']), None)
        rows = tuple(dict(a, start=max(start, a['start']), end=min(end, a['end'])) for a in intervals
                     if a['start'] < end and start < a['end'])
        phase = sample['phase']
        # 手势边界保独立，不能把地面Space、降落Ctrl并为空中净量。
        boundary = any(a['phase'] in ('takeoff', 'landing') for a in rows)
        if boundary:
            phase = 'ground' if any(a['phase'] == 'landing' for a in rows) else 'air'
        net = net_vertical(track, start, end) if span is not None and phase == 'air' and not boundary else None
        source_gap = any(a['t'] < end and start < b['t'] and (
            a['segment'] != b['segment'] or b['t'] - a['t'] > 1.25) for a, b in zip(samples, samples[1:]))
        result.append(FeedbackLeg(start, end, _xy_at(points, start), _xy_at(points, end), phase,
                                  sample['segment'], span is not None, rows, net, boundary, source_gap))
    # 同一用户直线内没有动作边界的碎片合并；净量沿整段均匀完成而非沿旧峰谷分配。
    merged = []
    for leg in result:
        span = next((s for s in edit['spans'] if s['start_t'] <= leg.start_t and leg.end_t <= s['end_t']), None)
        previous_span = (next((s for s in edit['spans'] if s['start_t'] <= merged[-1].start_t
                              and merged[-1].end_t <= s['end_t']), None) if merged else None)
        if (merged and span is not None and span is previous_span and leg.net_seconds is not None
                and merged[-1].net_seconds is not None and leg.phase == merged[-1].phase
                and (leg.length < 1e-7) == (merged[-1].length < 1e-7)
                and leg.segment == merged[-1].segment and not leg.gap and not merged[-1].gap
                and leg.start_t == merged[-1].end_t):
            a = merged.pop()
            merged.append(FeedbackLeg(a.start_t, leg.end_t, a.start, leg.end, leg.phase, leg.segment, True,
                                      a.intervals + leg.intervals, a.net_seconds + leg.net_seconds))
        else:
            merged.append(leg)
    return tuple(merged)
