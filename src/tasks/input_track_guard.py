"""仅原始输入轨使用的短暂定位跳出隔离；不产生位置、方向、租期或输入。"""
from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
import math
from statistics import median

from src.map.geometry import point_in_polygon
from src.map.input_timeline import ReplayDenied, require
from src.map.planner import _point_segment_distance

HOLD_SECONDS = .12
HISTORY_SECONDS = .8
HISTORY_SIZE = 64


class PoseDeviation(ReplayDenied):
    pass


@dataclass(frozen=True)
class ReplayRoom:
    """prepare 时冻结的权威边界；余量只覆盖几何，不宣称地形可通行。"""
    rings: tuple
    speed: float

    @classmethod
    def freeze(cls, world, speed, units):
        rings = tuple(tuple(tuple(map(float, xy)) for xy in ring)
                      for ring in (world.boundary, *world.holes))
        require(all(len(ring) >= 3 and all(math.isfinite(v) for xy in ring for v in xy)
                    for ring in rings), '输入轨等待边界无效')
        # 复用导航面板速度先验的换算；这里只取两倍与局部实测上界的较大值。
        nominal = float(speed)/894.*12.96*units
        require(math.isfinite(nominal) and nominal > 0, '输入轨等待速度先验无效')
        return cls(rings, nominal)

    def clearance(self, xy):
        if (not point_in_polygon(xy, self.rings[0])
                or any(point_in_polygon(xy, ring) for ring in self.rings[1:])):
            return 0.
        return min(_point_segment_distance(xy, a, b) for ring in self.rings
                   for a, b in zip(ring, ring[1:]+ring[:1]))


def source_reading(plan, elapsed):
    """执行时钟反查原样本时钟；字段永远是 raw，与 comparison.reference 分开。"""
    i, j, fraction = plan._source_position(elapsed)
    a, b = plan.samples[i], plan.samples[j]
    ref = plan.comparison_reference
    offset = ref.source_index_offset if ref is not None else 0
    return dict(source_t=a['t']+fraction*(b['t']-a['t']), source_indices=[i, j],
                source_raw_indices=[i+offset, j+offset], source_fraction=fraction,
                source_samples=[dict(t=p['t'], xy=[p['x'], p['y']], phase=p['phase'])
                                for p in (a, b)])


def measured_reading(fix):
    return dict(xy=list(fix.xy), sigma=fix.sigma, stamp=fix.stamp,
                world_stamp=fix.world_stamp, phase=fix.phase,
                source=getattr(fix, 'source', None), frame_seq=getattr(fix, 'frame_seq', None),
                frame_id=getattr(fix, 'frame_id', None), run_id=getattr(fix, 'run_id', None),
                route_id=getattr(fix, 'route_id', None), map_id=getattr(fix, 'map_id', None))


def pose_reading(plan, fix, elapsed, units, *, now, last=None):
    comparison = plan.comparison(elapsed)
    expected, phase = comparison.reference_xy, comparison.phase
    reference_distance, raw_distance = (math.dist(fix.xy, xy) for xy in (expected, comparison.raw_xy))
    distance = comparison.distance(fix.xy)
    total = distance+fix.sigma
    return dict(measured=measured_reading(fix), expected_xy=list(expected), expected_phase=phase,
                expected_source=comparison.source, raw_expected_xy=list(comparison.raw_xy),
                reference_xy=list(expected), comparison=comparison.to_dict(),
                reference_distance=reference_distance, reference_distance_plus_sigma=reference_distance+fix.sigma,
                channel_distance=distance if comparison.channel is not None else None,
                source_uncertainty_world=comparison.channel.half_width if comparison.channel is not None else 0.,
                acceptance_expansion_world=comparison.acceptance_expansion_world(),
                acceptance_expansion_meters=comparison.acceptance_expansion_world()/units,
                raw_distance=raw_distance, raw_distance_plus_sigma=raw_distance+fix.sigma,
                raw_margin_world=8.*units-raw_distance-fix.sigma,
                residual_xy=[a-b for a, b in zip(fix.xy, expected)],
                raw_residual_xy=[a-b for a, b in zip(fix.xy, comparison.raw_xy)],
                elapsed=elapsed, **source_reading(plan, elapsed), distance=distance,
                distance_plus_sigma=total, limit_world=8.*units, margin_world=8.*units-total,
                evaluated_at=now, age_seconds=now-fix.stamp,
                last_accepted=measured_reading(last) if last is not None else None)


class NativeFixHold:
    """一次异常只等下一独立原生帧；原门外第二帧、反向或期限到点立即拒绝。"""
    def __init__(self, plan, first, *, start, units, room, report):
        self.plan, self.start, self.units, self.room = plan, start, units, room
        self.history = deque([first], maxlen=HISTORY_SIZE)
        self.pending = None
        self.rearm_at = -math.inf
        policy = dict(policy='native_jump_hold_no_yaw_v24', hold_seconds=HOLD_SECONDS,
                      first_rejection=None, held=0, recovered=0, recent=[])
        if plan.comparison_reference is not None:
            policy.update(comparison_reference=plan.comparison_reference.summary(),
                          comparison_evaluations=0, reference_evaluations=0,
                          first_reference=None, last_reference=None)
        self.report = report.setdefault('pose_gate', policy)

    def comparison(self, fix, elapsed, *, now):
        """只保留首/末修正读数；不生成位置、不改变 owner 租期或历史原生帧。"""
        if self.plan.comparison_reference is None:
            return
        self.report['comparison_evaluations'] += 1
        if self.plan.comparison(elapsed).source in ('source_reference', 'source_channel'):
            row = pose_reading(self.plan, fix, elapsed, self.units, now=now, last=self.history[-1])
            self.report['reference_evaluations'] += 1
            if self.report['first_reference'] is None:
                self.report['first_reference'] = row
            self.report['last_reference'] = row

    def rejection(self, fix, elapsed, *, now, reason):
        row = pose_reading(self.plan, fix, elapsed, self.units, now=now, last=self.history[-1])
        row['reason'] = reason
        if self.report['first_rejection'] is None:
            self.report['first_rejection'] = row
        self.report['last_rejection'] = row
        return row

    @staticmethod
    def native(fix):
        return (getattr(fix, 'source', None) == 'input_track_sift'
                and getattr(fix, 'token', None) is not None
                and type(getattr(fix, 'frame_seq', None)) is int)

    def _motion(self, fix, last):
        """两个不重叠的近期原生窗取中值，不让前一张跳峰定义运动方向。"""
        rows = [p for p in self.history if 0 <= last.stamp-p.stamp <= HISTORY_SECONDS]
        a = [p for p in rows if .35 <= last.stamp-p.stamp <= .75]
        b = [p for p in rows if 0 <= last.stamp-p.stamp <= .12]
        if len(a) < 3 or len(b) < 3:
            return None
        ta, tb = (median(p.stamp for p in group) for group in (a, b))
        if tb-ta < .2:
            return None
        pa, pb = (tuple(median(p.xy[k] for p in group) for k in (0, 1)) for group in (a, b))
        dx, dy = pb[0]-pa[0], pb[1]-pa[1]
        length = math.hypot(dx, dy)
        ea, eb = (self.plan.expected(t-self.start)[0] for t in (ta, tb))
        sx, sy = eb[0]-ea[0], eb[1]-ea[1]
        source_length = math.hypot(sx, sy)
        noise = math.hypot(median(p.sigma for p in a), median(p.sigma for p in b))
        if (length <= max(self.units, noise) or source_length <= self.units
                or dx*sx+dy*sy < .7*length*source_length):
            return None
        lo = max(0, bisect_right(self.plan.times, ta-self.start-.2)-1)
        hi = min(len(self.plan.times)-1, bisect_right(self.plan.times, fix.stamp-self.start+.2))
        if hi-lo > 96:
            return None  # 过密源样本不把审核成本带进持键期限。
        rates = [math.dist((p['x'], p['y']), (q['x'], q['y']))/(t-s)
                 for s, t, p, q in zip(self.plan.times[lo:hi], self.plan.times[lo+1:hi+1],
                                       self.plan.samples[lo:hi], self.plan.samples[lo+1:hi+1])]
        if not rates:
            return None
        speed = max(2.*self.room.speed, 2.*length/(tb-ta), 1.5*max(rates))
        if not math.isfinite(speed) or not 0 < speed <= 40.*self.units:
            return None
        return dict(direction=(dx/length, dy/length), speed=speed, span=tb-ta,
                    observed_distance=length, source_distance=source_length)

    def begin(self, fix, elapsed, *, now, owner, processed, eligible):
        last, u = self.history[-1], self.units
        row = self.report['last_rejection']
        def deny(why):
            row.update(action='stop', hold_rejection=why)
            return False
        if self.pending is not None:
            return deny('下一独立定位仍在原门外')
        if fix.stamp < self.rearm_at:
            return deny('上次等待后尚无完整独立稳定窗口，不能滚动延长')
        if (not eligible or not isinstance(self.room, ReplayRoom) or self.plan.scaled_seconds != 0
                or not self.native(fix) or not self.native(last)):
            return deny('缺少同源正常巡航、原时轴或冻结地图空间')
        if (fix.token != last.token or fix.phase != last.phase
                or fix.frame_seq <= last.frame_seq or not 0 < fix.stamp-last.stamp <= .08
                or (fix.frame_id is not None and last.frame_id is not None and fix.frame_id <= last.frame_id)
                or any(not self.native(p) or p.token != last.token or p.phase != last.phase
                       for p in self.history)):
            return deny('身份、相位或独立原生帧不连续')
        if (not now < min(owner.valid_until, last.expires, owner.deadline, fix.expires)
                or getattr(owner, 'submitting', False)
                or not 0 <= now-fix.stamp < .08
                or not owner.held or not owner.held.keys() <= {'W', 'Space', 'Ctrl'} or 'W' not in owner.held):
            return deny('最后合格世界/位置、既有持键或租期已不可用')
        if not row['distance_plus_sigma'] <= (8.+1.)*u:
            return deny('超出可隔离的小跳出范围')
        motion = self._motion(fix, last)
        if motion is None:
            return deny('缺少独立局部顺轨运动共识')
        speed, direction = motion['speed'], motion['direction']
        delta = tuple(b-a for a, b in zip(last.xy, fix.xy))
        along = sum(a*b for a, b in zip(delta, direction))
        noise = last.sigma+fix.sigma
        jump_limit = noise+speed*(fix.stamp-last.stamp)
        if math.hypot(*delta) <= jump_limit or along < -noise:
            return deny('连续偏移或反向，不符合短暂定位跳变')
        next_input = next((self.start+self.plan.edges[i].at for i in range(processed, len(self.plan.edges))
                           if self.plan.edges[i].kind != 'up'), math.inf)
        until = min(fix.stamp+HOLD_SECONDS, owner.valid_until, last.expires,
                    owner.deadline, next_input)
        if not now < until:
            return deny('下一原动作或已有绝对截止已到')
        # 完整全向运动圆仍须留在原8米管道内；逐源分段端点给出整段距离上界。
        reserve = last.sigma+speed*(until-last.stamp)
        refs = [self.plan.expected(last.stamp-self.start)[0], self.plan.expected(until-self.start)[0]]
        lo, hi = (bisect_right(self.plan.times, t-self.start) for t in (last.stamp, until))
        if hi-lo > 32:
            return deny('等待窗内源样本过密，审核预算不足')
        refs.extend((p['x'], p['y']) for p in self.plan.samples[lo:hi])
        track_bound = max(math.dist(last.xy, xy) for xy in refs)+reserve
        clear_last, clear_jump = self.room.clearance(last.xy), self.room.clearance(fix.xy)
        if (track_bound > 8.*u or clear_last <= reserve+2.*u
                or clear_jump <= fix.sigma+speed*(until-fix.stamp)+2.*u):
            return deny('原轨管道或权威边界/禁区余量不足')
        # 所有者锁由调用方持有；不会改 valid_until、held、按键 until 或原时轴。
        owner.suspended, owner.hold_until = True, until
        self.pending = dict(fix=fix, last=last, until=until, lease=owner.valid_until, motion=motion)
        row.update(action='hold_last_no_yaw', hold_until=until, frozen_valid_until=owner.valid_until,
                   held=dict(owner.held), next_input_at=next_input if math.isfinite(next_input) else None,
                   motion=motion, jump_distance=math.hypot(*delta), jump_limit=jump_limit,
                   original_track_bound=track_bound, clearance_last=clear_last, clearance_jump=clear_jump)
        self.report['held'] += 1
        self.report['recent'].append(row)
        del self.report['recent'][:-8]
        return True

    def verify_recovery(self, fix, *, now):
        if self.pending is None:
            return
        p = self.pending
        require(now < p['until'], '短暂定位跳出等待已到绝对截止，不补发')
        require(self.native(fix) and fix.token == p['last'].token
                and fix.frame_seq > p['fix'].frame_seq and fix.stamp > p['fix'].stamp
                and (fix.frame_id is None or p['fix'].frame_id is None or fix.frame_id > p['fix'].frame_id)
                and fix.phase == p['last'].phase, '等待后的定位不是同身份下一独立原生帧')
        delta = tuple(b-a for a, b in zip(p['last'].xy, fix.xy))
        limit = p['last'].sigma+fix.sigma+p['motion']['speed']*(fix.stamp-p['last'].stamp)
        along = sum(a*b for a, b in zip(delta, p['motion']['direction']))
        require(math.hypot(*delta) <= limit and along >= -(p['last'].sigma+fix.sigma),
                '等待后仍持续偏移或反向，不接受新锚')

    def accept(self, fix, owner):
        if self.pending is not None:
            self.report['recovered'] += 1
            self.report['recent'][-1]['recovered'] = measured_reading(fix)
            self.rearm_at = fix.stamp+HISTORY_SECONDS
            self.pending = None
            self.history.clear()  # 下次隔离须有恢复后完整独立运动窗口。
            owner.suspended, owner.hold_until = False, math.inf
        self.history.append(fix)
        while len(self.history) > 1 and fix.stamp-self.history[0].stamp > HISTORY_SECONDS:
            self.history.popleft()
