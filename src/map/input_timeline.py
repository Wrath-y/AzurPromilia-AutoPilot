"""手飞轨原始输入时间线＋源内比较参考；参考不改时钟、不发布为实测位置。"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace

from src.map.input_origin import ORIGIN_ISSUE, track_origin
from statistics import median

from src.map.input_track import input_track_replay_issues, number

HORIZONTAL = frozenset('WASD')
VERTICAL = frozenset(('Space', 'Ctrl'))


class ReplayDenied(RuntimeError):
    pass


def require(condition, why):
    if not condition:
        raise ReplayDenied('输入轨回放：' + why)


@dataclass(frozen=True)
class Edge:
    at: float
    kind: str
    value: object
    phase: str = ''
    until: float = 0.
    source_at: float | None = None  # 原始鼠标时间戳，仅完全同源同刻的包可成组。


REFERENCE_VERSION = 'recording-local-bounce-reference-v25'
REFERENCE_FLANK = 3
REFERENCE_MAX_BOUNCE_SECONDS = .45
REFERENCE_MAX_WINDOW_SECONDS = 2.0
CHANNEL_WINDOW_SECONDS = 1.0
CHANNEL_MAX_HALF_WIDTH = 8.0  # 世界单位；源录制的不确定范围，不能当成8米现场门。
CHANNEL_MAX_SAMPLES = 24


@dataclass(frozen=True)
class SourceChannel:
    center_xy: tuple
    normal: tuple
    half_width: float
    velocity: tuple
    support_indices: tuple
    cluster_indices: tuple
    cluster_offsets: tuple
    cluster_spreads: tuple
    cluster_velocities: tuple
    along_residual_bound: float
    heading_span: float
    turn_counts: tuple
    keys: tuple
    source_window: tuple
    geometry_clearance_world: float
    geometry_reserve_world: float
    geometry_margin_world: float

    def to_dict(self):
        return dict(center_xy=list(self.center_xy), normal=list(self.normal),
                    source_uncertainty_world=self.half_width, velocity=list(self.velocity),
                    support_raw_indices=list(self.support_indices),
                    cluster_raw_indices=[list(g) for g in self.cluster_indices],
                    cluster_offsets=list(self.cluster_offsets), cluster_spreads=list(self.cluster_spreads),
                    cluster_velocities=[list(v) for v in self.cluster_velocities],
                    along_residual_bound=self.along_residual_bound, heading_span=self.heading_span,
                    relative_turn_counts=list(self.turn_counts), keys=list(self.keys),
                    source_window=list(self.source_window), geometry_clearance_world=self.geometry_clearance_world,
                    geometry_reserve_world=self.geometry_reserve_world, geometry_margin_world=self.geometry_margin_world,
                    uncertainty_role='source_support_envelope_not_position_sigma')


@dataclass(frozen=True)
class ComparisonChannel:
    center_xy: tuple
    normal: tuple
    half_width: float
    provenance: tuple

    @property
    def endpoints(self):
        return tuple(tuple(c+s*self.half_width*n for c, n in zip(self.center_xy, self.normal)) for s in (-1., 1.))

    def distance(self, xy):
        dx, dy = (a-b for a, b in zip(xy, self.center_xy))
        cross = dx*self.normal[0]+dy*self.normal[1]
        along = dx*self.normal[1]-dy*self.normal[0]
        return math.hypot(along, max(0., abs(cross)-self.half_width))

    def to_dict(self):
        return dict(center_xy=list(self.center_xy), normal=list(self.normal),
                    source_uncertainty_world=self.half_width, half_width_cap_world=CHANNEL_MAX_HALF_WIDTH,
                    endpoints=[list(p) for p in self.endpoints],
                    provenance=[p.to_dict() for p in self.provenance],
                    ambiguity='two_source_clusters_same_progress_no_branch_selected')


@dataclass(frozen=True)
class ReferencePoint:
    """原录制样本的比较用途副本；spread 是源内一致性范围，绝不是定位 sigma。"""
    index: int
    raw_index: int
    source_t: float
    raw_xy: tuple
    reference_xy: tuple
    reason: str
    support_indices: tuple = ()
    keys: tuple = ()
    turn_counts: tuple = ()
    support_spread: float = 0.
    trend_xy: tuple | None = None
    trend_radius: float = 0.
    clusters: tuple = ()  # (样本数, 法向残差中心, 最大簇内残差)，不选择其中一簇。
    phase: str = ''
    segment: int = 0
    channel: SourceChannel | None = None
    channel_reason: str = 'not_evaluated'

    @property
    def adjusted(self):
        return self.reference_xy != self.raw_xy

    def to_dict(self):
        return dict(source=('source_channel' if self.channel is not None else
                            'source_reference' if self.adjusted else 'source_raw'),
                    source_index=self.index, source_raw_index=self.raw_index, source_t=self.source_t,
                    phase=self.phase, segment=self.segment,
                    raw_xy=list(self.raw_xy), reference_xy=list(self.reference_xy), reason=self.reason,
                    support_raw_indices=list(self.support_indices), keys=list(self.keys),
                    relative_turn_counts=list(self.turn_counts), support_spread_world=self.support_spread,
                    trend_xy=list(self.trend_xy) if self.trend_xy is not None else None,
                    trend_radius_world=self.trend_radius,
                    clusters=[dict(count=n, normal_residual_center=c, radius_world=r) for n, c, r in self.clusters],
                    channel=self.channel.to_dict() if self.channel is not None else None,
                    channel_reason=self.channel_reason,
                    residual_world=math.dist(self.raw_xy, self.reference_xy))


@dataclass(frozen=True)
class ComparisonReading:
    raw_xy: tuple
    reference_xy: tuple
    phase: str
    source: str
    source_t: float
    source_indices: tuple
    source_fraction: float
    provenance: tuple = ()
    channel: ComparisonChannel | None = None

    def distance(self, xy):
        return self.channel.distance(xy) if self.channel is not None else math.dist(xy, self.reference_xy)

    def acceptance_expansion_world(self):
        """同一距离半径下，新可接受集合超出raw圆的最大定向距离。"""
        targets = self.channel.endpoints if self.channel is not None else (self.reference_xy,)
        return max(math.dist(self.raw_xy, p) for p in targets)

    def to_dict(self):
        return dict(version=REFERENCE_VERSION, source=self.source, raw_xy=list(self.raw_xy),
                    reference_xy=list(self.reference_xy), source_t=self.source_t,
                    source_indices=list(self.source_indices), source_fraction=self.source_fraction,
                    residual_xy=[b-a for a, b in zip(self.raw_xy, self.reference_xy)],
                    acceptance_expansion_world=self.acceptance_expansion_world(),
                    residual_world=math.dist(self.raw_xy, self.reference_xy),
                    channel=self.channel.to_dict() if self.channel is not None else None,
                    provenance=[p.to_dict() for p in self.provenance])


@dataclass(frozen=True)
class ComparisonReference:
    """源位置模型与资格证据；速度映射、航点、显示、live 坐标不参与构建。"""
    source_times: tuple
    points: tuple
    source_index_offset: int
    version: str = REFERENCE_VERSION
    channel_authority: bool = False

    def summary(self):
        reasons = defaultdict(int)
        for p in self.points:
            reasons[p.reason] += 1
        changed = [p for p in self.points if p.adjusted]
        return dict(version=self.version, policy='source_only_bounce_and_bounded_error_channel',
                    sample_count=len(self.points), adjusted_samples=len(changed),
                    adjusted_raw_indices=[p.raw_index for p in changed], reasons=dict(reasons),
                    channel_samples=sum(p.channel is not None for p in self.points),
                    channel_authority=self.channel_authority, channel_half_width_cap_world=CHANNEL_MAX_HALF_WIDTH,
                    channel_window_seconds=CHANNEL_WINDOW_SECONDS,
                    channel_reasons=dict((reason, sum(p.channel_reason == reason for p in self.points))
                                         for reason in sorted({p.channel_reason for p in self.points})),
                    max_residual_world=max((math.dist(p.raw_xy, p.reference_xy) for p in changed), default=0.),
                    spread_role='source_consistency_only_not_position_sigma',
                    uses_live=False, uses_shape=False, changes_input_clock=False)


def _xy(p):
    return p['x'], p['y']


def _local_trend(samples, lo, hi, at):
    """有界源内 Theil–Sen 诊断；双簇只报告歧义，不作拟合目标或门宽。"""
    rows = samples[lo:hi+1]
    if len(rows) < 4:
        return None, 0., (), False
    slopes = [tuple((q[k]-p[k])/(q['t']-p['t']) for k in ('x', 'y'))
              for i, p in enumerate(rows) for q in rows[i+1:]]
    vx, vy = (median(v[k] for v in slopes) for k in (0, 1))
    trend = tuple(median(p[k]-v*(p['t']-at) for p in rows) for k, v in zip(('x', 'y'), (vx, vy)))
    residuals = [tuple(p[k]-c-v*(p['t']-at) for k, c, v in zip(('x', 'y'), trend, (vx, vy)))
                 for p in rows]
    radius = max(math.hypot(*r) for r in residuals)
    speed = math.hypot(vx, vy)
    if speed <= 1e-8:
        return trend, radius, (), False
    offsets = sorted((-vy*x+vx*y)/speed for x, y in residuals)
    # 两组均须有至少两票；单张离群点不自行构成第二条可靠轨道。
    splits = [(offsets[i]-offsets[i-1], i) for i in range(2, len(offsets)-1)]
    gap, cut = max(splits)
    clusters = tuple((len(g), median(g), max(abs(x-median(g)) for x in g))
                     for g in (offsets[:cut], offsets[cut:]))
    ambiguous = (min(c[0] for c in clusters) >= .3*len(rows)
                 and gap > 3. and abs(clusters[1][1]-clusters[0][1]) > 4.*min(c[2] for c in clusters)
                 and abs(clusters[1][1]-clusters[0][1]) > 2.*max(c[2] for c in clusters))
    return trend, radius, clusters, ambiguous


def _source_channel(samples, i, actions, turns, boundaries, turn_times, raw_offset, allowed, clearance):
    """固定源±1秒窗，只接受时间交错、同进度的两个有界误差簇，不选择真簇。"""
    p, n = samples[i], len(samples)
    if i in (0, n-1):
        return None, 'raw_endpoint'
    ts = [q['t'] for q in samples]
    lo, stop = bisect_left(ts, p['t']-CHANNEL_WINDOW_SECONDS), bisect_right(ts, p['t']+CHANNEL_WINDOW_SECONDS)
    rows = samples[lo:stop]
    if not 8 <= len(rows) <= CHANNEL_MAX_SAMPLES or not lo <= i-3 < i+3 < stop:
        return None, 'insufficient_fixed_window'
    if p['phase'] not in ('air', 'ground'):
        return None, 'unknown_source_phase'
    if any(q['segment'] != p['segment'] or q['phase'] != p['phase'] for q in rows):
        return None, 'phase_or_segment_boundary'
    if any(not 0 < b['t']-a['t'] <= .35 for a, b in zip(rows, rows[1:])):
        return None, 'sparse_source_window'
    bi = bisect_left(boundaries, p['t']-CHANNEL_WINDOW_SECONDS)
    if bi < len(boundaries) and boundaries[bi] <= p['t']+CHANNEL_WINDOW_SECONDS:
        return None, 'input_boundary'
    active = [a for a in actions if a['start'] <= rows[0]['t'] and a['end'] >= rows[-1]['t']]
    keys = tuple(sorted(a['key'] for a in active))
    if (not HORIZONTAL.intersection(keys) or 'Shift' in keys
            or any(a['phase'] != p['phase'] or a['segment'] != p['segment'] for a in active)):
        return None, 'hover_or_unconfirmed_input'
    heading_rows = [q for q in rows if 'heading' in q]
    if (len(heading_rows) < 6 or sum(q['t'] < p['t'] for q in heading_rows) < 2
            or sum(q['t'] > p['t'] for q in heading_rows) < 2):
        return None, 'missing_multiframe_heading'
    h0 = heading_rows[0]['heading']
    headings = [((q['heading']-h0+180) % 360)-180 for q in heading_rows]
    span = max(headings)-min(headings)
    if span > 18. or any(abs(b-a) > 8. for a, b in zip(headings, headings[1:])):
        return None, 'sharp_or_return_heading'
    a, b = bisect_left(turn_times, rows[0]['t']), bisect_right(turn_times, rows[-1]['t'])
    local_turns = turns[a:b]
    counts = (sum(r['dx'] for r in local_turns), sum(r['dy'] for r in local_turns),
              sum(abs(r['dx']) for r in local_turns), sum(abs(r['dy']) for r in local_turns))
    if (any(r['segment'] != p['segment'] for r in local_turns) or counts[2] > 256 or counts[3] > 64
            or counts[2]-abs(counts[0]) > max(8., .15*counts[2])
            or abs(headings[-1]-headings[0]) > 3. and (not counts[0] or (headings[-1]-headings[0])*counts[0] >= 0)):
        return None, 'relative_turn_disagreement'
    pairs = [(a, b) for j, a in enumerate(rows) for b in rows[j+1:]]
    velocity = tuple(median((b[k]-a[k])/(b['t']-a['t']) for a, b in pairs) for k in ('x', 'y'))
    speed = math.hypot(*velocity)
    if not 3. <= speed <= 60.:
        return None, 'source_speed_unresolved'
    tangent, normal = tuple(v/speed for v in velocity), (-velocity[1]/speed, velocity[0]/speed)
    forward, side = int('W' in keys)-int('S' in keys), int('D' in keys)-int('A' in keys)
    command_angle = math.radians(h0+median(headings))+math.atan2(side, forward)
    command = (math.cos(command_angle), math.sin(command_angle))
    if sum(a*b for a, b in zip(tangent, command)) < .94:
        return None, 'input_heading_direction_disagreement'
    trend = tuple(median(q[k]-v*(q['t']-p['t']) for q in rows) for k, v in zip(('x', 'y'), velocity))
    residuals = [tuple(q[k]-c-v*(q['t']-p['t']) for k, c, v in zip(('x', 'y'), trend, velocity)) for q in rows]
    offsets = sorted((sum(a*b for a, b in zip(d, normal)), lo+j) for j, d in enumerate(residuals))
    gap, cut = max((offsets[j][0]-offsets[j-1][0], j) for j in range(3, len(offsets)-2))
    groups = (offsets[:cut], offsets[cut:])
    centers = tuple(median(x for x, _ in g) for g in groups)
    spreads = tuple(max(abs(x-c) for x, _ in g) for c, g in zip(centers, groups))
    separation = centers[1]-centers[0]
    if (gap <= 3. or not 4. <= separation <= 2.*CHANNEL_MAX_HALF_WIDTH
            or min(len(g) for g in groups) < .3*len(rows)
            or min(spreads) > .25*separation or max(spreads) > .6*separation):
        return None, 'unresolved_or_wide_source_clusters'
    group_rows = [sorted((samples[j] for _, j in g), key=lambda q: q['t']) for g in groups]
    cluster_velocities = []
    for g in group_rows:
        if (g[0]['t'] >= p['t'] or g[-1]['t'] <= p['t'] or g[-1]['t']-g[0]['t'] < .6
                or sum('heading' in q for q in g) < 2):
            return None, 'clusters_without_common_time_progress'
        vpairs = [(a, b) for j, a in enumerate(g) for b in g[j+1:]]
        v = tuple(median((b[k]-a[k])/(b['t']-a['t']) for a, b in vpairs) for k in ('x', 'y'))
        vs = math.hypot(*v)
        if not .5*speed <= vs <= 1.5*speed or sum(a*b for a, b in zip(v, tangent)) < .94*vs:
            return None, 'clusters_have_different_progress'
        cluster_velocities.append(v)
    if math.dist(*cluster_velocities) > .5*speed:
        return None, 'clusters_have_different_progress'
    labels = [next(k for k, g in enumerate(groups) if any(j == lo+a for _, j in g)) for a in range(len(rows))]
    if sum(a != b for a, b in zip(labels, labels[1:])) < 3:
        return None, 'possible_real_lateral_branch'
    # 每簇三个时间窗都要有同向净进展；不能用跨簇跳跃证明移动。
    for g in group_rows:
        if sum((g[-1][k]-g[0][k])*v for k, v in zip(('x', 'y'), tangent)) <= .5*speed*(g[-1]['t']-g[0]['t']):
            return None, 'source_progress_unresolved'
    along_bound = max(abs(sum(a*b for a, b in zip(d, tangent))) for d in residuals)
    if along_bound > min(12., .6*speed):
        return None, 'source_progress_too_uncertain'
    # 通道只包两簇中心；簇内未解释误差不会增加宽度，也不从当前live sigma扣除。
    shift, width = .5*(centers[0]+centers[1]), .5*separation
    center = tuple(c+shift*n for c, n in zip(trend, normal))
    endpoints = tuple(tuple(c+s*width*n for c, n in zip(center, normal)) for s in (-1., 1.))
    if allowed is None or clearance is None:
        return None, 'missing_authoritative_geometry'
    # 整个源窗的外接圆有权威净空才授权通道；不把“中心线可走”当整带可走。
    reserve = max(math.dist(center, _xy(q)) for q in rows)
    reserve = max(reserve, max(math.hypot(speed*(q['t']-p['t']), width) for q in (rows[0], rows[-1])))
    clear = clearance(center)
    if not math.isfinite(clear) or not clear > reserve:
        return None, 'channel_clearance_insufficient'
    # 原轨、横截面及首末横截面相连的整条带状区均须由权威多边形判可达。
    first_center = tuple(c+v*(rows[0]['t']-p['t']) for c, v in zip(center, velocity))
    last_center = tuple(c+v*(rows[-1]['t']-p['t']) for c, v in zip(center, velocity))
    corners = [tuple(c+s*width*n for c, n in zip(at, normal))
               for at in (first_center, last_center) for s in (-1., 1.)]
    segments = [(a, b) for j, a in enumerate(corners) for b in corners[j+1:]]
    segments.extend((endpoint, endpoint) for endpoint in endpoints)
    segments.append(endpoints)
    if not all(allowed(a, b) for a, b in segments):
        return None, 'channel_crosses_authoritative_geometry'
    return SourceChannel(center, normal, width, velocity, tuple(j+raw_offset for j in range(lo, stop)),
                         tuple(tuple(j+raw_offset for _, j in g) for g in groups), centers, spreads,
                         tuple(cluster_velocities), along_bound, span, counts, keys,
                         (rows[0]['t'], rows[-1]['t']), clear, reserve, clear-reserve), 'source_supported_parallel_error_clusters'


def build_comparison_reference(raw, *, start_index=0, allowed=None, clearance=None):
    """独立冻结的源内比较证据：孤立反跳点与有权威净空的有限误差通道。

    孤立反跳只用两侧各三张原帧唯一支持；不迭代、不用修正点为下一次投票。
    双簇仅在固定±1秒源窗、同输入/相位、跨时交错、各自同向进度、缓转和权威
    整窗净空均确认后生成法向通道；它改变比较可接受集合，半宽上限8世界单位。
    不选择真簇，不减live sigma，不改8米数值，不给原点、终点、到点或高度证明。
    起终点、动作边界、真实持续侧移/转向/反向或进度不唯一仍用raw；鼠标计数仅
    为否决证据，未标定时绝不把像素换成真实转角。allowed/clearance只判资格。
    """
    samples = raw['samples'][start_index:]
    times = tuple(p['t'] for p in samples)
    n = len(samples)
    actions, turns = raw['intervals'], raw['turns']
    boundaries = sorted({t for a in actions for t in (a['start'], a['end'])})
    turn_times = [r['t'] for r in turns]
    diagnostics = []
    for i, p in enumerate(samples):
        lo, hi = max(0, i-4), min(n-1, i+4)
        while lo < i and (p['t']-times[lo] > 1.2 or samples[lo]['segment'] != p['segment']
                         or samples[lo]['phase'] != p['phase']):
            lo += 1
        while hi > i and (times[hi]-p['t'] > 1.2 or samples[hi]['segment'] != p['segment']
                         or samples[hi]['phase'] != p['phase']):
            hi -= 1
        diagnostics.append(_local_trend(samples, lo, hi, p['t']))
    reasons = ['insufficient_flank_support']*n
    if n:
        reasons[0] = reasons[-1] = 'raw_endpoint'
    proposals = []

    def evaluate(i, end):
        lo, hi = i-REFERENCE_FLANK, end+REFERENCE_FLANK
        rows = samples[lo:hi+1]
        phase, segment = rows[0]['phase'], rows[0]['segment']
        if any(p['phase'] != phase or p['segment'] != segment for p in rows):
            return 'phase_or_segment_boundary'
        if (times[hi]-times[lo] > REFERENCE_MAX_WINDOW_SECONDS
                or any(not 0 < b['t']-a['t'] <= .35 for a, b in zip(rows, rows[1:]))):
            return 'sparse_source_window'
        if times[end+1]-times[i-1] > REFERENCE_MAX_BOUNCE_SECONDS:
            return 'sustained_source_motion'
        # 与边界同刻的样本也不能被另一侧工况借票。
        bi = bisect_left(boundaries, times[lo])
        if bi < len(boundaries) and boundaries[bi] <= times[hi]:
            return 'input_boundary'
        active = [a for a in actions if a['start'] <= times[lo] and a['end'] >= times[hi]]
        keys = tuple(sorted(a['key'] for a in active))
        if (not HORIZONTAL.intersection(keys) or any(a['phase'] != phase or a['segment'] != segment for a in active)):
            return 'hover_or_unconfirmed_input'
        if any(diagnostics[j][3] for j in range(i, end+1)):
            return 'ambiguous_source_clusters'
        left, right = samples[lo:i], samples[end+1:hi+1]
        if any(sum('heading' in p for p in g) < 2 for g in (left, right)):
            return 'missing_multiframe_heading'
        hs = [p['heading'] for p in rows if 'heading' in p]
        hs = [((h-hs[0]+180) % 360)-180 for h in hs]
        if max(hs)-min(hs) > 12.:
            return 'sustained_heading_change'
        a, b = bisect_left(turn_times, times[lo]), bisect_right(turn_times, times[hi])
        local_turns = turns[a:b]
        if any(r['segment'] != segment for r in local_turns):
            return 'relative_turn_segment'
        turn_counts = (sum(r['dx'] for r in local_turns), sum(r['dy'] for r in local_turns),
                       sum(abs(r['dx']) for r in local_turns), sum(abs(r['dy']) for r in local_turns))
        if turn_counts[2] > 48 or turn_counts[3] > 32:
            return 'relative_turn_not_small'
        velocities = []
        for group in (left, right):
            velocities.append(tuple(median((q[k]-p[k])/(q['t']-p['t'])
                                          for j, p in enumerate(group) for q in group[j+1:]) for k in ('x', 'y')))
        va, vb = velocities
        sa, sb = math.hypot(*va), math.hypot(*vb)
        if min(sa, sb)*(min(left[-1]['t']-left[0]['t'], right[-1]['t']-right[0]['t'])) <= 1.:
            return 'hover_or_unresolved_direction'
        if not .5 <= sa/sb <= 2. or sum(x*y for x, y in zip(va, vb)) < .94*sa*sb:
            return 'flank_direction_disagreement'
        forward, side = int('W' in keys)-int('S' in keys), int('D' in keys)-int('A' in keys)
        heading_base = next(p['heading'] for p in rows if 'heading' in p)
        angle = math.radians(heading_base+median(hs))+math.atan2(side, forward)
        commanded = (math.cos(angle), math.sin(angle))
        if any(sum(x*y for x, y in zip(v, commanded)) < .94*s for v, s in zip(velocities, (sa, sb))):
            return 'input_heading_direction_disagreement'
        velocity = tuple((a+b)/2. for a, b in zip(va, vb))
        support = (*left, *right)
        intercept = tuple(median(p[k]-v*p['t'] for p in support) for k, v in zip(('x', 'y'), velocity))
        def predict(t):
            return tuple(c+v*t for c, v in zip(intercept, velocity))
        spread = max(math.dist(_xy(p), predict(p['t'])) for p in support)
        step = .5*(sa+sb)*median(q['t']-p['t'] for group in (left, right) for p, q in zip(group, group[1:]))
        if spread > max(1., .5*step):
            return 'ambiguous_local_support'
        residuals = [tuple(p[k]-v for k, v in zip(('x', 'y'), predict(p['t']))) for p in samples[i:end+1]]
        lengths = [math.hypot(*v) for v in residuals]
        if min(lengths) <= max(3., 4.*spread, 1.5*step):
            return 'no_isolated_bounce'
        if any(sum(x*y for x, y in zip(v, residuals[0])) < .9*length*lengths[0]
               for v, length in zip(residuals, lengths)):
            return 'sustained_or_opposed_residual'
        values = tuple(predict(p['t']) for p in samples[i:end+1])
        if allowed is not None:
            path = (_xy(samples[i-1]), *values, _xy(samples[end+1]))
            if (not all(allowed(a, b) for a, b in zip(path, path[1:]))
                    or not all(allowed(xy, xy) for xy in values)):
                return 'reference_crosses_authoritative_geometry'
        proposals.append((i, end, tuple(range(lo, i))+tuple(range(end+1, hi+1)), keys,
                          turn_counts, spread, values))
        return 'isolated_source_bounce'

    for i in range(REFERENCE_FLANK, n-REFERENCE_FLANK):
        for end in range(i, min(i+2, n-REFERENCE_FLANK)):
            reason = evaluate(i, end)
            if end == i:
                reasons[i] = reason
    candidates = defaultdict(list)
    all_bounces = {j for i, end, *_ in proposals for j in range(i, end+1)}
    for proposal in proposals:
        i, end, support, *_ = proposal
        if all_bounces.intersection(support):
            for j in range(i, end+1):
                reasons[j] = 'support_contains_another_bounce'
            continue
        for j in range(i, end+1):
            candidates[j].append(proposal)
    points = []
    for i, p in enumerate(samples):
        xy, reference = _xy(p), _xy(p)
        support, keys, counts, spread = (), (), (), 0.
        lo, hi = max(0, i-REFERENCE_FLANK), min(n-1, i+REFERENCE_FLANK)
        keys = tuple(sorted(a['key'] for a in actions if a['start'] <= times[lo] and a['end'] >= times[hi]
                            and a['segment'] == p['segment'] and a['phase'] == p['phase']))
        ta, tb = bisect_left(turn_times, times[lo]), bisect_right(turn_times, times[hi])
        counts = (sum(r['dx'] for r in turns[ta:tb]), sum(r['dy'] for r in turns[ta:tb]),
                  sum(abs(r['dx']) for r in turns[ta:tb]), sum(abs(r['dy']) for r in turns[ta:tb]))
        options = candidates[i]
        if len(options) == 1:
            a, b, support, keys, counts, spread, values = options[0]
            reference, reasons[i] = values[i-a], 'isolated_source_bounce'
        elif options:
            reasons[i] = 'ambiguous_source_repairs'
        trend, radius, clusters, ambiguous = diagnostics[i]
        if reference == xy and ambiguous and reasons[i] not in ('raw_endpoint', 'input_boundary', 'phase_or_segment_boundary'):
            reasons[i] = 'ambiguous_source_clusters'
        channel, channel_reason = _source_channel(samples, i, actions, turns, boundaries, turn_times,
                                                   start_index, allowed, clearance)
        points.append(ReferencePoint(i, i+start_index, p['t'], xy, reference, reasons[i],
                                     tuple(j+start_index for j in support), keys, counts, spread,
                                     trend, radius, clusters, p['phase'], p['segment'], channel, channel_reason))
    # 多处独立修正也只核最终参考折线，不让各自合格却在连接处切过孔/凹边。
    if allowed is not None:
        denied = set()
        for a, b in zip(points, points[1:]):
            if (a.adjusted or b.adjusted) and not allowed(a.reference_xy, b.reference_xy):
                denied.update(p.index for p in (a, b) if p.adjusted)
        if denied:
            points = [replace(p, reference_xy=p.raw_xy, reason='reference_crosses_authoritative_geometry')
                      if p.index in denied else p for p in points]
    return ComparisonReference(times, tuple(points), start_index,
                               channel_authority=allowed is not None and clearance is not None)


@dataclass(frozen=True)
class Timeline:
    times: tuple
    samples: tuple
    edges: tuple
    shape: tuple
    duration: float
    scaled_seconds: float
    origin_heading: float
    required_points: frozenset
    source_start: float  # samples[].t、航点 track_t 仍是原始源时钟；times/edges 是执行时钟。

    departure_ref: dict | None = None
    ground_space_confirmed: bool = False
    stable_origin: bool = False
    comparison_reference: ComparisonReference | None = None
    origin_heading_source: str = 'recorded'

    def _source_position(self, t):
        i = min(len(self.times)-1, max(0, bisect_right(self.times, t)-1))
        j = min(i+1, len(self.times)-1)
        fraction = max(0., min(1., (t-self.times[i])/(self.times[j]-self.times[i]))) if i != j else 0.
        return i, j, fraction

    def expected(self, t):
        """原始样本插值；保持历史合同，不把比较参考标成实测或原轨。"""
        i, j, fraction = self._source_position(t)
        a, b = self.samples[i], self.samples[j]
        return (a['x']+fraction*(b['x']-a['x']), a['y']+fraction*(b['y']-a['y'])), a['phase']

    def raw_expected(self, t):
        return self.expected(t)

    def comparison(self, t):
        i, j, fraction = self._source_position(t)
        xy, phase = self.raw_expected(t)
        a, b = self.samples[i], self.samples[j]
        source_t = a['t']+fraction*(b['t']-a['t'])
        ref = self.comparison_reference
        # replace(Timeline, samples=...) 的离线替身也不能错接旧参考；逐端点核源身份。
        valid = (ref is not None and len(ref.points) == len(self.samples)
                 and all(ref.points[k].source_t == self.samples[k]['t']
                         and ref.points[k].raw_xy == _xy(self.samples[k])
                         and ref.points[k].phase == self.samples[k]['phase']
                         and ref.points[k].segment == self.samples[k].get('segment', 0) for k in (i, j)))
        if not valid:
            return ComparisonReading(xy, xy, phase, 'source_raw', source_t, (i, j), fraction)
        pa, pb = ref.points[i], ref.points[j]
        reference = tuple(x+fraction*(y-x) for x, y in zip(pa.reference_xy, pb.reference_xy))
        provenance = (pa,) if i == j else (pa, pb)
        source = 'source_reference' if reference != xy else 'source_raw'
        ca, cb = pa.channel, pb.channel
        channel = None
        if (ca is not None and cb is not None and ca.keys == cb.keys
                and sum(a*b for a, b in zip(ca.normal, cb.normal)) >= .985
                and max(ca.half_width, cb.half_width) <= CHANNEL_MAX_HALF_WIDTH
                and math.dist(ca.center_xy, cb.center_xy)+max(ca.half_width, cb.half_width)
                    < min(ca.geometry_clearance_world, cb.geometry_clearance_world)):
            center = tuple(a+fraction*(b-a) for a, b in zip(ca.center_xy, cb.center_xy))
            normal = tuple(a+fraction*(b-a) for a, b in zip(ca.normal, cb.normal))
            length = math.hypot(*normal)
            normal = tuple(v/length for v in normal)
            width = ca.half_width+fraction*(cb.half_width-ca.half_width)
            channel = ComparisonChannel(center, normal, width, (ca,) if i == j else (ca, cb))
            reference, source = center, 'source_channel'
        return ComparisonReading(xy, reference, phase, source, source_t, (i, j), fraction, provenance, channel)


def compile_timeline(raw, waypoints, *, air_speed, ground_speed=None, allowed=None, clearance=None):
    issues = input_track_replay_issues(raw)
    require(not issues, '；'.join(issues))
    origin = track_origin(raw)
    require(origin is not None, ORIGIN_ISSUE)
    base = origin.source_start
    samples, actions = raw['samples'][origin.index:], raw['intervals']
    ts = [p['t'] for p in samples]
    source_times = {p['t'] for p in raw['samples']}
    prev = -1.
    if allowed is not None:
        require(all(allowed((a['x'], a['y']), (b['x'], b['y'])) for a,b in zip(samples,samples[1:])),
                '原始轨迹越过地图边界或禁区')
    # 形状只和原样本绑定，不能反向改写动作；目录 TP 不充当录制样本。
    shape = []
    required = set()
    for i, wp in enumerate(waypoints):
        require(not (wp.get('altitude_seconds') or wp.get('sprint_intervals') or wp.get('landing_seconds')
                     or wp.get('recording_gap_before')), '不能混用编辑航点动作或录制缺口')
        if i == 0 and wp.get('departure_ref') and 'track_t' not in wp:
            continue
        t = wp.get('track_t')
        if t is None:
            require(not wp.get('must_reach'), '必达形状点缺少原始时间关联')
            continue
        require(t in source_times and t > prev, '形状点时间不是有序原样本')
        prev = t
        if t < base:
            require(not wp.get('must_reach'), '必达点位于无输入准备期，不能截去')
            continue
        idx = bisect_left(ts, t)
        require(idx < len(ts) and ts[idx] == t and (not shape or idx > shape[-1][0]), '形状点时间不是有序原样本')
        pid = wp.get('point_id', wp.get('id'))
        shape.append((idx, pid, (wp['x'],wp['y'])))
        if wp.get('must_reach'):
            required.add(pid)

    starts, stops = defaultdict(list), defaultdict(list)
    ratios = {}
    for row in actions:
        key, phase = row['key'], row['phase']
        if phase in ('takeoff', 'landing'):
            require(key == 'Space' if phase == 'takeoff' else key in ('Ctrl', 'T'), '未确认的起落组合')
        elif key in VERTICAL:
            require(phase == 'air', '未确认的地面升降输入')
        if key in HORIZONTAL and phase not in ratios:
            if phase == 'air':
                ref, current = raw['reference_speed'], air_speed
                require(number(current, 1, 9999) and number(ref, 1, 9999), f'{phase} 缺少独立的当前或录制速度')
                ratios[phase] = ref / current
            else:
                ref, current = raw.get('ground_reference_speed'), ground_speed
                if ref is None:
                    ratios[phase] = 1.0
                else:
                    require(number(current, 1, 9999) and number(ref, 1, 9999), f'{phase} 缺少独立的当前或录制速度')
                    ratios[phase] = ref / current
        starts[row['start']].append(row)
        stops[row['end']].append(row)

    turns = {r['t'] for r in raw['turns']}
    turn_samples = {max(0, bisect_right(ts, t)-1) for t in turns}
    cuts = sorted(set(ts) | set(starts) | set(stops) | turns)
    mapped, active, scaled = {base: 0.}, {}, 0.
    for a, b in zip(cuts, cuts[1:]):
        for row in stops[a]:
            del active[row['key']]
        for row in starts[a]:
            active[row['key']] = row
        keys = active.keys()
        require(not ({'W','S'} <= keys or {'A','D'} <= keys or VERTICAL <= keys), '相反方向的键重叠')
        i = bisect_right(ts, a)-1
        p,q = samples[i:i+2]
        phase = p['phase']
        for row in active.values():
            expected = {'takeoff':'ground', 'landing':'air'}.get(row['phase'],row['phase'])
            landing_tail = (row['phase'] == 'landing' and phase == 'ground'
                            and samples[bisect_right(ts,row['start'])-1]['phase'] == 'air')
            require(phase == expected or landing_tail, '按键与同段空地观测不符')
        horizontal = HORIZONTAL & keys
        ratio = ratios.get(phase, 1.) if horizontal else 1.
        if ratio != 1.:
            # 仅接受实测、同相位、同向的直线；起步无位移、转弯、冲刺均不能推定速度比。
            vx, vy = q['x']-p['x'], q['y']-p['y']
            reliable = (q['phase'] == phase and 'Shift' not in keys and math.hypot(vx, vy) >= 1.
                        and i not in turn_samples and b not in turns
                        and all(r['phase'] == phase for r in active.values()))
            if reliable and i and samples[i-1]['phase'] == phase:
                ux, uy = p['x']-samples[i-1]['x'], p['y']-samples[i-1]['y']
                norm = math.hypot(ux,uy)*math.hypot(vx,vy)
                reliable = norm == 0 or ux*vx+uy*vy >= math.cos(math.radians(15))*norm
            require(reliable, '速度不同，当前平移段缺少可靠直线工况（转弯、冲刺、起落或无位移）')
            scaled += b-a
        # 完全相同的工况使用原始绝对偏移，包括所有空闲和首段爬升。
        mapped[b] = b-base if not scaled else mapped[a] + (b-a)*ratio
    # 每一次真实相位转换都要有相应录制手势。允许松开后短暂 HUD 显现延迟。
    transitions = {'air':[], 'ground':[]}
    for p,q in zip(samples,samples[1:]):
        if p['phase'] != q['phase']:
            transitions[q['phase']].append(q['t'])
    for r in actions:
        if r['phase'] in ('takeoff','landing'):
            target = 'air' if r['phase']=='takeoff' else 'ground'
            times = transitions[target]
            i = bisect_right(times,r['start'])
            if target == 'ground':
                require(i < len(times) and abs(r['end']-times[i]) <= .35+1e-9, '落地 Ctrl 与实测着陆时刻不相符')
            else:
                require(i < len(times) and times[i] <= r['end']+.9, '起飞手势缺少实测相位转换')

    edges = []
    by_key = defaultdict(list)
    for row in actions:
        a,b,key = row['start'],row['end'],row['key']
        end = mapped[b]
        if key in VERTICAL:
            # 非缩放升降以原始按住时长结束，永不挪到过障点以后补做。
            fixed = mapped[a]+(b-a)
            require(fixed <= end + 1e-8, '升降实际时长与变速后的空间截止冲突，不延后或缩短')
            end = min(end, fixed) if scaled else end
        stack = by_key[key]
        if stack and stack[-1][1] == mapped[a]:
            # 长按起飞跨入爬升、平移跨相位等：分类分开，连续物理按键不产生第二次边沿。
            stack[-1] = (stack[-1][0], end, stack[-1][2])
        else:
            stack.append((mapped[a], end, row['phase']))
    for key, spans in by_key.items():
        for start,end,phase in spans:
            edges.extend((Edge(start,'down',key,phase,end), Edge(end,'up',key)))
    edges.extend(Edge(mapped[r['t']], 'turn', (r['dx'],r['dy']), source_at=r['t']) for r in raw['turns'])
    order = {'up':0, 'down':1, 'turn':2}
    edges.sort(key=lambda e:(e.at, order[e.kind]))
    dep_ref = waypoints[0].get('departure_ref') if waypoints else None
    from src.map.tp_baseline import official_heading_for_departure_ref
    official_h = official_heading_for_departure_ref(dep_ref)
    resolved_heading = official_h if official_h is not None else origin.heading
    heading_src = 'official_table' if official_h is not None else 'recorded'
    return Timeline(tuple(mapped[t] for t in ts), tuple(samples), tuple(edges), tuple(shape),
                    mapped[ts[-1]], scaled, resolved_heading, frozenset(required), base,
                    departure_ref=dep_ref,
                    stable_origin=not origin.snapshot,
                    comparison_reference=build_comparison_reference(raw, start_index=origin.index,
                                                                     allowed=allowed, clearance=clearance),
                    origin_heading_source=heading_src)
