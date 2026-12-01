"""AA 短时直航与移动升降共用的保守几何条件，不提供定位或到点证据。"""
from __future__ import annotations

from dataclasses import dataclass, replace

import math

from src.map.geometry import Point

from .geometry import angle_diff, bearing, unit
from .guidance import cross_track, lookahead, plan_corner, project, pursuit_course, stop_distance


def recorded_lookahead(st, points, *, speed, guidance, controller):
    """看向最多两个后续小弯，不越过受保护点；各原航点仍由原到点判定逐个推进。"""
    a, wp, *following = points
    b = wp.xy
    p, _, length = project(st.position, a, b)
    budget = lookahead(guidance, speed) - (1.-p)*length
    if (not following or length <= guidance.units or budget <= 0
            or cross_track(st.position, a, b) > 3.*guidance.units):
        return None
    incoming = bearing(b[0]-a[0], b[1]-a[1])
    vertices = []
    for nxt in following:
        c = nxt.xy
        leg = math.dist(b, c)
        outgoing = bearing(c[0]-b[0], c[1]-b[1])
        if leg <= guidance.units or abs(angle_diff(outgoing, incoming)) > guidance.straight_turn_deg:
            break
        dx, dy = unit(outgoing)
        advance = min(leg, budget)
        aim = (b[0]+dx*advance, b[1]+dy*advance)
        vertices.append(wp)
        budget -= advance
        if budget <= 0 or nxt.must_reach or nxt.has_action or nxt.final:
            break
        wp, b = nxt, c
    if not vertices or math.dist(st.position, aim) <= 2.*guidance.units:
        return None
    angle = bearing(aim[0]-st.position[0], aim[1]-st.position[1])
    # 弦不能切出原到达区，不为抄近道改写半径或生成到达证据。
    if (abs(angle_diff(angle, incoming)) > guidance.straight_turn_deg
            or any(cross_track(v.xy, st.position, aim)+st.position_sigma > v.radius*.4 for v in vertices)):
        return None
    here, there = Point(*st.position), Point(*aim)
    if not (callable(getattr(controller, 'safe_leg', None)) and callable(getattr(controller, 'clearance', None))
            and controller.safe_leg(here, there)):
        return None
    length = math.dist(st.position, aim)
    n = max(1, math.ceil(length/(4.*guidance.units)))
    margin = 2.*guidance.units + st.position_sigma + length/(2*n)
    return angle if all(controller.clearance(Point(here.x+(there.x-here.x)*i/n, here.y+(there.y-here.y)*i/n))
                        >= margin for i in range(n+1)) else None


@dataclass(frozen=True)
class ShapeWindow:
    # 原顶点是里程零；前负后正。不从整条路线寻找最近点（发夹/重叠段会跳游标）。
    paths: tuple
    width: float
    course: float

    def locate(self, xy):
        candidates = []
        for a, b, start in self.paths:
            p, q, length = project(xy, a, b)
            candidates.append((math.dist(xy, q), start+p*length))
        return min(candidates)


def shape_window(brain, i, st, speed, *, at_vertex=False):
    """录制细弯的有限弧长窗口；只允许普通顶点，动作可作端点但不可跨越。"""
    if (not brain.cfg.arc_enabled or not brain._recorded_clear_at(st) or i < 1 or i+1 >= len(brain.route)
            or not math.isfinite(st.position_sigma) or not 0 <= st.position_sigma <= 3.*brain.g.units):
        return None
    controller, entries = brain.recorded_context
    wp = brain.route[i]
    if wp.must_reach or wp.has_action or wp.final:
        return None
    def barrier(j):
        return entries[j].get('ground_arrival') or entries[j].get('recording_gap_before')
    if barrier(i) or barrier(i+1):
        return None
    # 路线起步、重锚后使用实际进入段，不越过缺口去借用之前的航向。
    a, b = brain.leg(i)
    incoming = math.dist(a, b)
    u = brain.g.units
    if not math.isfinite(incoming) or incoming <= u:
        return None
    heading = bearing(b[0]-a[0], b[1]-a[1]); total_turn = 0.
    paths = [(a, b, -incoming)]; stations = [(0., wp)]
    width = min(.8*wp.radius, 9.*u)
    along = 0.
    for j in range(i+1, min(len(brain.route), i+5)):
        if barrier(j):
            break
        nxt = brain.route[j]; c = nxt.xy; length = math.dist(b, c)
        course = bearing(c[0]-b[0], c[1]-b[1]); turn = abs(angle_diff(course, heading))
        if not math.isfinite(length+turn) or length <= u or turn > 50. or total_turn+turn > 70.:
            break
        total_turn += turn
        paths.append((b,c,along)); along += length
        stations.append((along,nxt))
        if nxt.has_action or nxt.must_reach or nxt.final:
            break
        b, heading = c, course
    if (len(paths) < 2 or total_turn <= brain.g.straight_turn_deg
            or min(incoming, math.dist(*paths[1][:2])) > lookahead(brain.g, speed)):
        return None
    # 给上一个已通过的普通点留有限接入距离；禁止投影到远处未来段或无限外推。
    here = wp.xy if at_vertex else st.position
    candidates = []
    for a,b,start in paths[:2]:
        p,q,length = project(here,a,b)
        candidates.append((math.dist(here,q),start+p*length))
    offset, s = min(candidates)
    if offset+st.position_sigma > width or s > wp.radius:
        return None
    end = min(along, s+lookahead(brain.g,speed))
    if end <= 0. or end <= s+u:
        return None
    for a,b,start in paths[1:]:
        length = math.dist(a,b)
        if end <= start+length:
            k = (end-start)/length
            aim = a[0]+k*(b[0]-a[0]), a[1]+k*(b[1]-a[1])
            break
    else:
        return None
    distance = math.dist(here,aim)
    if distance <= u or distance > lookahead(brain.g,speed)+width:
        return None
    # 弦上的每处都在有限折线的管道内：构造按弧长同步的折线路径，在分段端点
    # 核两条路径的距离即给出整段上界；不以朝向角或只看弦端点代替此检查。
    for station, vertex in stations:
        if s <= station <= end:
            k = (station-s)/(end-s)
            chord = (here[0]+k*(aim[0]-here[0]),here[1]+k*(aim[1]-here[1]))
            if math.dist(chord,vertex.xy)+st.position_sigma > min(width,.4*vertex.radius):
                return None
    n = max(1,math.ceil(distance/(4.*u))); margin = 2.*u+st.position_sigma+distance/(2*n)
    if (n > 20 or not callable(getattr(controller,'safe_leg',None)) or not callable(getattr(controller,'clearance',None))
            or not controller.safe_leg(Point(*here),Point(*aim))
            or not all(controller.clearance(Point(here[0]+(aim[0]-here[0])*j/n,here[1]+(aim[1]-here[1])*j/n)) >= margin
                       for j in range(n+1))):
        return None
    return ShapeWindow(tuple(paths[:2]), width, bearing(aim[0]-here[0],aim[1]-here[1]))


def shape_pause_room(window, st, fix, *, seconds, speed, units, controller):
    """拒绝帧不推测角色朝向。用全向位移圆覆盖截止内最坏移动及定位误差。"""
    if (not 0 < seconds <= .24 or not math.isfinite(speed) or speed <= 0
            or not callable(getattr(controller, 'clearance', None))):
        return False
    a,b,_ = window.paths[0]; _,c,_ = window.paths[1]
    reach = speed*seconds
    for xy,sigma,age in ((st.position,st.position_sigma,0.),
                         (fix['position'],fix['sigma'],st.t-fix['captured_at'])):
        if not 0 <= age <= .35 or not all(math.isfinite(v) for v in xy):
            return False
        offset,station = window.locate(xy)
        reserve = sigma+speed*age+reach
        if (not offset+reserve <= window.width or station-reserve < -math.dist(a,b)
                or station+reserve > math.dist(b,c)
                or not controller.clearance(Point(*xy)) >= reserve+2.*units):
            return False
    return True


def shape_corner(plan, window, wp, g):
    """不是扩大半径/转速：用已验的管道弦代替必须放入两条短腿的内切弧。"""
    if (window is not None and (plan.mode != 'stop' or plan.reason == 'legs_too_short')
            and plan.cut+2.*g.units <= wp.radius*g.arc_cut_ratio and plan.dwell_s >= g.arc_min_dwell_s):
        return replace(plan, mode='straight', lead=0., reason='recorded_shape_corridor')
    return plan


def shape_proof(window, wp, st, fixes, since, cfg):
    """两次各自入原圈的原生定位；仅用实测投影确认顺向进展，当前估计/弦线不作证。"""
    rows = []
    if (not st.holding or not math.isfinite(st.speed) or not 0 <= st.position_sigma < window.width
            or not math.isfinite(st.hold_seconds) or st.hold_seconds <= 0):
        return None
    since = max(since, st.t-st.hold_seconds)
    for f in fixes:
        at = f['captured_at']
        if not since < at <= st.t or st.t-at > cfg.arrival_fix_max_age:
            continue
        if (f['source'] != 'sift' or f.get('reset') or not 0 < f['sigma'] <= 2.5*cfg.units
                or not all(math.isfinite(v) for v in f['position']) or (rows and at <= rows[-1][0])):
            rows.clear()
            continue
        xy = f['position']; offset,s = window.locate(xy)
        if math.dist(xy,wp.xy) > wp.radius or offset+f['sigma'] > window.width:
            rows.clear()
            continue
        if rows:
            prev,s0,sigma0,xy0 = rows[-1]
            dt = at-prev
            # 不拼接掉帧、逆行或异常跳变前的进度；重获后须重新积累独立实测。
            if (dt > .55 or s <= s0 or math.dist(xy,xy0) >
                    1.5*max(cfg.cruise_speed,st.speed)*dt+math.hypot(sigma0,f['sigma'])):
                rows.clear()
        rows.append((at,s,f['sigma'],xy))
    if len(rows) < 2 or rows[-1][0] != st.last_fix_at or not 0 <= st.t-st.last_fix_at <= .6:
        return None
    last,s1,sigma1,xy = rows[-1]
    # 同时跨过转角平分法线的横截面、投影至后段。不让弯内侧的近邻投影或圈重叠提前交接。
    a,b,_ = window.paths[0]; _,c,_ = window.paths[1]
    h1 = bearing(b[0]-a[0], b[1]-a[1]); h2 = bearing(c[0]-b[0], c[1]-b[1])
    ux,uy = unit(h1+angle_diff(h2,h1)/2.)
    if s1 <= 0 or (xy[0]-b[0])*ux+(xy[1]-b[1])*uy < 0:
        return None
    if any(last-at >= cfg.arrival_min_span and s1-s > max(cfg.units, math.hypot(sigma,sigma1))
           for at,s,sigma,_ in rows[:-1]):
        return last
    return None


def sift_speed(st, fixes, *, since, prior, units):
    """一次连续持 W 内的原生绝对定位测速。只供规划，不改 KF、定位、箭头或到点。"""
    if (not st.steady or not st.holding or st.hold_seconds < 2.2 or st.last_fix_at is None
            or st.arrow_heading is None or st.arrow_sigma is None or not 0 < st.arrow_sigma <= 8.
            or st.arrow_captured_at is None or not 0 <= st.t-st.arrow_captured_at <= .3):
        return None
    start = max(since, st.t-st.hold_seconds+1., st.t-2.4)
    rows = [f for f in fixes if f['captured_at'] >= start]
    if (len(rows) < 5 or rows[-1]['captured_at'] != st.last_fix_at or not 0 <= st.t-st.last_fix_at <= .4
            or any(f['source'] != 'sift' or f.get('reset') for f in rows)):
        return None
    times = [f['captured_at'] for f in rows]
    pts = [f['position'] for f in rows]
    if (times[-1]-times[0] < 1.2 or any(not 0 < b-a <= .55 for a,b in zip(times,times[1:]))
            or not all(math.isfinite(x) for p in pts for x in p)):
        return None
    direction = bearing(pts[-1][0]-pts[0][0], pts[-1][1]-pts[0][1])
    if (not all(abs(angle_diff(direction, h)) <= 8. for h in (st.camera_yaw, st.arrow_heading, bearing(*st.velocity)))
            or max(cross_track(p, pts[0], pts[-1]) for p in pts) > 1.5*units):
        return None
    mid = len(pts)//2
    rates = [math.dist(pts[i],pts[j])/(times[j]-times[i]) for i,j in ((0,mid),(mid,-1),(0,-1))]
    # 两半独立位移须一致；每半段位移明显大于端点定位误差，拒绝转弯/加速/卡住。
    if (not all(.6*prior <= v <= 1.4*prior for v in rates) or max(rates)-min(rates) > .12*prior
            or any(not math.isfinite(f['sigma']) or not 0 < f['sigma'] <= 2.5*units for f in rows)
            or any(math.dist(pts[i],pts[j]) < 2*math.hypot(rows[i]['sigma'],rows[j]['sigma']) for i,j in ((0,mid),(mid,-1)))):
        return None
    return max(rates)


def native_progress(fixes, *, since, now, last, course, units):
    """同一次持键内用两端原生实测确认沿段位移，单张定位或预测速度不算。"""
    rows = [f for f in fixes if max(since, now-1.4) < f['captured_at'] <= now]
    if (len(rows) < 2 or rows[-1]['captured_at'] != last or not 0 <= now-last <= .4
            or any(f['source'] != 'sift' or f.get('reset') or not 0 < f['sigma'] <= 2.5*units for f in rows)):
        return False
    first, end = rows[0], rows[-1]
    dx, dy = (q-p for p,q in zip(first['position'], end['position']))
    return (end['captured_at']-first['captured_at'] >= .25
            and math.hypot(dx, dy) > max(2.*units, 2.*math.hypot(first['sigma'], end['sigma']))
            and abs(angle_diff(bearing(dx, dy), course)) <= 8.)


def straight_heading(st, a, b, units, *, angle=6., lateral_m=3., arrow_age=.6, require_steady=True):
    """只接受当前真实角色箭头与实际运动、镜头及航段同时一致。"""
    if (not st.holding or (require_steady and not st.steady) or st.hold_seconds < .5
            or st.arrow_heading is None or st.arrow_captured_at is None
            or st.arrow_sigma is None or not math.isfinite(st.arrow_sigma)
            or not 0 < st.arrow_sigma <= 8.
            or not 0 <= st.t-st.arrow_captured_at <= arrow_age
            or not math.isfinite(st.speed) or st.speed < 2.*units
            or not math.isfinite(st.position_sigma) or st.position_sigma < 0):
        return None
    p, projected, length = project(st.position, a, b)
    if length <= units or math.dist(st.position, projected) > lateral_m*units:
        return None
    desired = bearing(b[0]-a[0], b[1]-a[1])
    headings = (st.arrow_heading, st.camera_yaw, bearing(*st.velocity))
    if (any(not math.isfinite(h) or abs(angle_diff(h, desired)) > angle for h in headings)
            or abs(angle_diff(st.arrow_heading, st.camera_yaw)) > angle):
        return None
    return desired, p, length


def has_stopping_room(st, a, b, radius, heading, *, seconds, controller, cfg, guidance,
                      sweep_deg=None, speed_bound=None, credit_approach=False):
    """预计移动加停车余量必须在目标圈之前，沿航向的完整包络也须安全。"""
    p, _, length = project(st.position, a, b)
    speed = max(st.speed, 1.15*cfg.cruise_speed*max(1., st.speed_gain) if speed_bound is None else speed_bound)
    reach = speed*max(.6, seconds)+stop_distance(guidance, speed, brake=cfg.brake_enabled)
    margin = 2.*cfg.units+st.position_sigma
    room = length*(1.-p)-radius
    if credit_approach and length > cfg.units:
        # 已在动作圈内但尚未飞到圆心：从当前位置算到下一个圈切平面的保守下界。
        # 不借用邻点半径，也不为保证时长把真实起点强行挪到动作圆心。
        room = ((b[0]-st.position[0])*(b[0]-a[0])+(b[1]-st.position[1])*(b[1]-a[1]))/length-radius
    if room < reach+margin:
        return False
    here = Point(*st.position)
    dx, dy = unit(heading)
    there = Point(here.x+dx*reach, here.y+dy*reach)
    # 升降转弯时沿出段中心线验整个扇区，而非只检查转向后的细射线。
    # 对任意长度 ≤ reach 的轨迹，用两单位向量间弦长界覆盖累计方向偏差。
    reserve = .5*speed*.6 + reach*(math.sin(math.radians(6.)) if sweep_deg is None
                                    else 2.*math.sin(math.radians(sweep_deg)/2.))
    if not (callable(getattr(controller, 'safe_leg', None))
            and callable(getattr(controller, 'clearance', None))
            and controller.safe_leg(here, there) and controller.clearance(here) >= margin):
        return False
    # 不只检查远端：相邻采样间距计入余量，避免路线中段贴近已知边界。
    step = 4.*cfg.units
    count = max(1, math.ceil(reach/step))
    if count > (64 if sweep_deg is not None else 32):
        return False
    return all(controller.clearance(Point(here.x+dx*reach*i/count, here.y+dy*reach*i/count))
               >= margin+reserve+step/2 for i in range(1, count+1))


def verified_corner(plan, wp, units):
    # 短腿只是不宜按弧线提前切角。不提前切：仍须在原到达圈实测两次才改追后段。
    if (plan.reason == 'legs_too_short' and plan.turn_deg <= 35.
            and plan.cut+2.*units <= wp.radius*.4 and plan.dwell_s >= 1.):
        return replace(plan, mode='straight', lead=0., reason='turn_after_verified_arrival')
    return plan


def transit_corner(brain, i, st):
    wp = brain.route[i]
    if i+1 >= len(brain.route):
        return False
    rate = st.turn_rate if st.turn_rate_samples >= brain.cfg.turn_rate_min_samples else min(st.turn_rate, brain.cfg.turn_rate_prior)
    plan = plan_corner(brain.g, *brain.leg(i), brain.route[i+1].xy, speed=brain._planning_speed(st),
                       turn_rate=rate, arrival_radius=wp.radius, force_stop='' if brain.cfg.arc_enabled else 'arc_disabled')
    if wp.has_action:
        plan = verified_corner(plan, wp, brain.g.units)
    elif plan.reason == 'legs_too_short':
        # 动作的制动余量可查看未来普通短弯；只在该顶点重验同一走廊，绝不预记越点。
        window = shape_window(brain, i, st, brain._planning_speed(st), at_vertex=True)
        plan = shape_corner(plan, window, wp, brain.g)
    return plan.mode != 'stop'


def altitude_room(st, brain, start, seconds, controller, *, stationary, barrier):
    """以当前机位为原点，只借用确实可通行的后续航段；不用相邻动作的半径充当停车线。"""
    speed = max(st.speed, 1.15*brain.cfg.cruise_speed*max(1., st.speed_gain))
    required = speed*max(.6, seconds) + stop_distance(brain.g, speed, brake=brain.cfg.brake_enabled)
    margin = 2.*brain.g.units + st.position_sigma
    if not math.isfinite(required+margin) or required <= 0 or not math.isfinite(st.pixels_per_degree) or st.pixels_per_degree <= 0:
        return False
    p = Point(*st.position)
    # 逐段检查；硬边界按到达圈及刹停余量截断。用直线距离下界，不把切弯当成额外飞行时间。
    for i in range(start, min(len(brain.route), start+64)):
        wp = brain.route[i]
        hard = (wp.must_reach or wp.final or barrier(i) or (wp.has_action and stationary(i))
                or not transit_corner(brain, i, st))
        if barrier(i):
            return False
        distance = math.dist(st.position, wp.xy)
        if hard and distance-wp.radius < required+margin:
            return False
        q = Point(*wp.xy)
        leg = p.distance_to(q)
        steps = max(1, math.ceil(min(leg, required)/(4.*brain.g.units)))
        if steps > 128 or not controller.safe_leg(p, q):
            return False
        fraction = min(1., required/max(leg, 1e-9))
        spacing = leg*fraction/steps
        if any(controller.clearance(Point(p.x+(q.x-p.x)*fraction*j/steps, p.y+(q.y-p.y)*fraction*j/steps))
               < margin+spacing/2 for j in range(steps+1)):
            return False
        if distance >= required+margin:
            return True
        p = q
    return False
