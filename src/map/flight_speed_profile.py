"""离线速度可行性：固定锚点速度下的条件证书，不生成设备输入。"""
from bisect import bisect_right
from dataclasses import dataclass
import math

from src.autopilot.geometry import angle_diff


@dataclass(frozen=True)
class SpeedLimits:
    floor: float = 2.
    ceiling: float = 12.
    accel: float = 3.
    brake: float = 4.
    yaw_deg_s: float = 65.
    lateral_accel: float = 8.

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()) or self.floor > self.ceiling:
            raise ValueError('速度边界无效。')


def travel_time(profile):
    """各节点为 (米, 速度平方)；常加速度段按空间积分。"""
    return sum(2*(b-a)/(math.sqrt(u)+math.sqrt(v)) for (a, u), (b, v) in zip(profile, profile[1:]))


def _envelope(lengths, q_bounds, start, end, up, down, fastest):
    # 左/右两遍分别传播可达上包络或必须维持的下包络。
    choose = min if fastest else max
    slope, back = (up, down) if fastest else (-down, -up)
    knots = [q_bounds[0], *(choose(a, b) for a, b in zip(q_bounds, q_bounds[1:])), q_bounds[-1]]
    knots[0], knots[-1] = start, end
    for i, length in enumerate(lengths):
        knots[i+1] = choose(knots[i+1], knots[i]+slope*length)
    for i in reversed(range(len(lengths))):
        knots[i] = choose(knots[i], knots[i+1]+back*lengths[i])
    if not math.isclose(knots[0], start, abs_tol=1e-8) or not math.isclose(knots[-1], end, abs_tol=1e-8):
        raise ValueError('固定边界速度无法在该段加减速衔接。')
    result, origin = [(0., start)], 0.
    for length, cap, left, right in zip(lengths, q_bounds, knots, knots[1:]):
        lines = ((left, slope), (right+back*length, -back), (cap, 0.))
        # 包络可能在原片段内部相交，必须保留交点而非只用两端速度。
        points = {length}
        for i, (offset, rate) in enumerate(lines):
            for other, speed in lines[i+1:]:
                if rate != speed:
                    x = (other-offset)/(rate-speed)
                    if 1e-9 < x < length-1e-9:
                        points.add(x)
        result.extend((origin+x, choose(a+b*x for a,b in lines)) for x in sorted(points))
        origin += length
    return result


def solve_interval(lengths, caps, speed_in, speed_out, limits, *, target=None):
    """返回固定入/出速度下的精确时长包络；target 为空时给最快证书。"""
    if (not lengths or len(lengths) != len(caps)
            or not all(math.isfinite(d) and d > 0 for d in lengths)
            or not all(math.isfinite(v) and limits.floor <= v <= limits.ceiling for v in caps)
            or not limits.floor <= speed_in <= caps[0] or not limits.floor <= speed_out <= caps[-1]):
        raise ValueError('速度边界或分段限速不满足正速度约束。')
    q_in, q_out = speed_in**2, speed_out**2
    up, down = 2*limits.accel, 2*limits.brake
    fast = _envelope(lengths, [v*v for v in caps], q_in, q_out, up, down, True)
    slow = _envelope(lengths, [limits.floor**2]*len(lengths), q_in, q_out, up, down, False)
    low, high = travel_time(fast), travel_time(slow)
    row = dict(min_seconds=low, max_seconds=high, status='feasible')
    if target is None:
        return dict(row, profile=fast)
    if not math.isfinite(target) or target <= 0:
        raise ValueError('动作时长无效。')
    if target < low-1e-8 or target > high+1e-8:
        return dict(row, status='too_short' if target < low else 'too_long', profile=None)

    def value(profile, x):
        i = bisect_right(profile, (x, math.inf))-1
        a, u = profile[i]
        if i == len(profile)-1:
            return u
        b, v = profile[i+1]
        return u+(v-u)*(x-a)/(b-a)

    knots = [(x, value(fast, x), value(slow, x)) for x in sorted({x for x,_ in [*fast, *slow]})]
    a, b = 0., 1.
    for _ in range(48):
        weight = (a+b)/2
        profile = [(x, u+(v-u)*weight) for x,u,v in knots]
        if travel_time(profile) < target:
            a = weight
        else:
            b = weight
    return dict(row, profile=profile)


def anchor_at(chain, t):
    match = next(((n, s) for n, s in zip(chain.source.nodes, chain.source.progress) if n.t == t), None)
    if match is None:
        raise ValueError('动作缺少源节点。')
    source_node, mileage = match
    for i, p in enumerate(chain.pieces):
        if p.source_start-1e-8 <= mileage <= p.source_end+1e-8:
            fraction = max(0., min(1., (mileage-p.source_start)/(p.source_end-p.source_start)))
            xy, _ = p.point(fraction)
            return dict(m=(chain.distances[i]+p.length*fraction)/chain.units, xy=xy,
                        source_xy=source_node.xy, error_m=math.dist(xy, source_node.xy)/chain.units)
    raise ValueError('动作锚点不在离线链内。')


def assess_speed(chain, limits, *, boundary_speed=6., baseline_speed=6., anchor_limit_m=.5,
                 anchor_speeds=None):
    """端速仅是候选假设；相同源锚点在动作和间隙间共用一个速度。"""
    anchor_speeds = {} if anchor_speeds is None else anchor_speeds
    allowed_times = {t for a in chain.source.actions for t in (a.start_t, a.end_t)}
    if any(t not in allowed_times or not math.isfinite(speed) or speed <= 0
           for t, speed in anchor_speeds.items()):
        raise ValueError('无效的动作端速候选。')
    nominated = {}
    for t, speed in anchor_speeds.items():
        location = anchor_at(chain, t)['m']
        if location in nominated and nominated[location] != speed:
            raise ValueError('同一里程不能使用不同端速。')
        nominated[location] = speed
    if not all(math.isfinite(v) and v > 0 for v in (boundary_speed, baseline_speed, anchor_limit_m)):
        raise ValueError('离线比较参数无效。')
    xs = [d/chain.units for d in chain.distances]
    def speed_cap(piece):
        choices = [(limits.ceiling, 'speed_ceiling')]
        if piece.center is not None:
            radius = piece.radius/chain.units
            choices.extend(((radius*math.radians(limits.yaw_deg_s), 'yaw_rate'),
                            (math.sqrt(radius*limits.lateral_accel), 'lateral_acceleration')))
        return min(choices)

    caps = [speed_cap(p) for p in chain.pieces]
    kinks = [dict(m=xs[i], degrees=angle_diff(b.heading, a.heading+a.turn))
             for i,(a,b) in enumerate(zip(chain.pieces, chain.pieces[1:]), 1)
             if abs(angle_diff(b.heading, a.heading+a.turn)) > 1e-6]

    def speed_at(x):
        nearby = [cap for i, (cap, _) in enumerate(caps) if xs[i]-1e-8 <= x <= xs[i+1]+1e-8]
        if x in nominated:
            return nominated[x]  # 超限须拒绝，不能悄悄裁成另一套候选速度。
        return min(boundary_speed, *nearby)

    def interval(lo, hi, target=None):
        v_in, v_out = speed_at(lo), speed_at(hi)
        if hi-lo < 1e-8:
            return dict(status='shared_boundary', speed_in=v_in, speed_out=v_out)
        segments = [(min(b, hi)-max(a, lo), cap, reason) for a,b,(cap,reason) in zip(xs,xs[1:],caps)
                    if min(b,hi)-max(a,lo) > 1e-9]
        lengths, bounds, reasons = map(list, zip(*segments))
        try:
            solved = solve_interval(lengths, bounds, v_in, v_out, limits, target=target)
        except ValueError as exc:
            solved = dict(status='boundary_infeasible', reason=str(exc), profile=None)
        profile = solved['profile']
        low_cap, restriction = min(zip(bounds, reasons))
        # 放掉加减速及固定端速后的乐观下界，只用于区分阻塞条件，不能作为通过证书。
        cap_only = sum(length/cap for length, cap in zip(lengths, bounds))
        blocker = {'too_long': 'positive_speed_and_boundary',
                   'boundary_infeasible': 'incompatible_speed_bounds'}.get(solved['status'])
        if solved['status'] == 'too_short':
            blocker = 'segment_caps' if target < cap_only-1e-8 else 'fixed_boundary_and_acceleration'
        return dict(solved, speed_in=v_in, speed_out=v_out, lowest_local_cap=low_cap,
                    cap_source=restriction, cap_only_lower_seconds=cap_only, blocker=blocker,
                    seconds=None if profile is None else travel_time(profile))

    def source_m_at(distance):
        i = min(len(xs)-2, max(0, bisect_right(xs, distance)-1))
        p = chain.pieces[i]
        fraction = max(0., min(1., (distance-xs[i])/(xs[i+1]-xs[i])))
        return (p.source_start+(p.source_end-p.source_start)*fraction)/chain.units

    actions, gaps, cursor = [], [], 0.
    for action in chain.source.actions:
        start, end = anchor_at(chain, action.start_t), anchor_at(chain, action.end_t)
        lo, hi = start['m'], end['m']
        if lo < cursor-1e-8 or hi <= lo:
            raise ValueError('动作重叠或里程无效。')
        gaps.append(dict(start_m=cursor, end_m=lo, **interval(cursor, lo)))
        result = interval(lo, hi, action.seconds)
        actions.append(dict(source_id=action.source_id, key=action.key, target_seconds=action.seconds,
                            start=start, end=end, anchors_ok=max(start['error_m'],end['error_m']) <= anchor_limit_m,
                            baseline_along_error_m=source_m_at(lo+baseline_speed*action.seconds)-source_m_at(hi),
                            internal_kinks=[k for k in kinks if lo < k['m'] < hi], **result))
        cursor = hi
    gaps.append(dict(start_m=cursor, end_m=xs[-1], **interval(cursor, xs[-1])))
    speed_ok = (all(a['status']=='feasible' for a in actions)
                and all(g['status'] in ('feasible', 'shared_boundary') for g in gaps))
    return dict(limits=vars(limits).copy(), boundary_speed=boundary_speed, baseline_speed=baseline_speed,
                anchor_limit_m=anchor_limit_m, actions=actions, gaps=gaps, kinks=kinks, speed_profile_ok=speed_ok,
                continuous_certificate=speed_ok and not kinks and all(a['anchors_ok'] for a in actions))
