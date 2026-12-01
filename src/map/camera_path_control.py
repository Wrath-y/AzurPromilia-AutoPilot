"""有序路径参考与纯镜头控制步；不读取时钟、传感器或输入后端。

长度、速度均使用地图单位；角为地图 atan2 度，时间为同域单调秒。
五阶 fillet 在直线接点具有相同切线和零曲率；不可行时保留原顶点停转，
不截短所需切距。进度只在当前 reference 内单调推进，不能投影到远处支路。
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from src.map.geometry import Point

VERSION = 'camera-path-control-v1'


def wrap(angle):
    return (angle + 180.) % 360. - 180.


def heading(dx, dy):
    return math.degrees(math.atan2(dy, dx)) % 360.


@dataclass(frozen=True)
class Velocity:
    vx: float = 0.
    vy: float = 0.
    captured_at: float = 0.
    residual_units: float = 0.
    quality: str = 'missing'
    valid: bool = False


@dataclass(frozen=True)
class Observation:
    now: float
    position: Point
    position_measured: bool
    role_heading_deg: float | None
    role_captured_at: float | None
    camera_heading_deg: float
    velocity: Velocity
    speed_upper: float
    moving: bool
    settled: bool
    clearance_units: float = math.inf
    position_captured_at: float | None = None
    moving_seconds: float = 0.


@dataclass(frozen=True)
class Actuator:
    max_step_deg: float = 24.
    yaw_ready: bool = True
    deadzone_deg: float = 1.5
    role_rate_deg: float = 25.
    latency_seconds: float = .35


@dataclass(frozen=True)
class PathSample:
    s: float
    position: Point
    heading_deg: float
    curvature: float


@dataclass(frozen=True)
class PathReference:
    cursor: int
    samples: tuple[PathSample, ...]
    units: float
    corner_mode: str = 'stop'
    corner_reason: str = 'route_end'
    turn_deg: float = 0.
    cut_units: float = 0.
    speed_bound: float = 0.
    max_curvature: float = 0.

    @property
    def length(self):
        return self.samples[-1].s

    def at(self, s):
        s = max(0., min(self.length, s))
        for a, b in zip(self.samples, self.samples[1:]):
            if b.s >= s:
                t = (s-a.s)/max(b.s-a.s, 1e-12)
                return PathSample(s, Point(a.position.x+t*(b.position.x-a.position.x),
                                          a.position.y+t*(b.position.y-a.position.y)),
                                  (a.heading_deg+t*wrap(b.heading_deg-a.heading_deg)) % 360.,
                                  a.curvature+t*(b.curvature-a.curvature))
        return self.samples[-1]

    def project(self, position, lower=0., upper=None):
        """只搜索当前局部前进窗；交叉线/后续航段不参与最近点竞争。"""
        upper = self.length if upper is None else min(self.length, upper)
        best = None
        for a, b in zip(self.samples, self.samples[1:]):
            if b.s < lower or a.s > upper:
                continue
            dx, dy = b.position.x-a.position.x, b.position.y-a.position.y
            l2 = dx*dx+dy*dy
            t = ((position.x-a.position.x)*dx+(position.y-a.position.y)*dy)/max(l2, 1e-12)
            lo = max(0., (lower-a.s)/max(b.s-a.s, 1e-12))
            hi = min(1., (upper-a.s)/max(b.s-a.s, 1e-12))
            t = max(lo, min(hi, t))
            s = a.s+t*(b.s-a.s)
            sample = self.at(s)
            distance = sample.position.distance_to(position)
            if best is None or distance < best[0]:
                best = distance, sample
        sample = self.at(lower) if best is None else best[1]
        a = math.radians(sample.heading_deg)
        cross = -(position.x-sample.position.x)*math.sin(a)+(position.y-sample.position.y)*math.cos(a)
        return sample, cross


@dataclass(frozen=True)
class ControlState:
    cursor: int = -1
    progress: float = 0.
    last_at: float | None = None
    phase: str = 'align'
    position_captured_at: float | None = None


@dataclass(frozen=True)
class Intent:
    heading_deg: float
    hold_w: bool
    phase: str
    reason: str
    yaw_delta_deg: float
    reference_s: float
    reference_heading_deg: float
    cross_track_units: float
    lateral_velocity: float
    velocity_quality: str
    time_quality: str
    reference_complete: bool = False


def _bezier(control, t):
    points = list(control)
    while len(points) > 1:
        points = [Point((1.-t)*a.x+t*b.x, (1.-t)*a.y+t*b.y)
                  for a, b in zip(points, points[1:])]
    return points[0]


def _curve(control, count=96):
    first = tuple(Point(5.*(b.x-a.x), 5.*(b.y-a.y)) for a, b in zip(control, control[1:]))
    second = tuple(Point(4.*(b.x-a.x), 4.*(b.y-a.y)) for a, b in zip(first, first[1:]))
    rows = []
    for i in range(count+1):
        t = i/count
        p, d, dd = _bezier(control, t), _bezier(first, t), _bezier(second, t)
        k = (d.x*dd.y-d.y*dd.x)/max(math.hypot(d.x, d.y)**3, 1e-12)
        rows.append((p, heading(d.x, d.y), k))
    return rows


def build_references(origin, route, *, units, speed_upper, allow_fillet=False,
                     clearance=None, safe_leg=None, margin_units=0., role_rate_deg=25.,
                     latency_seconds=.35):
    """构造整条有序路径；所需切距由曲率、速度上界和跟随延迟决定。

    每个 reference 属于一个原始航点：直段后完成整条 fillet 才可导航过点。
    最多使用相邻段各 40%，且不能借用受保护点的到达半径。
    """
    points = [origin] + [Point(p['x'], p['y']) for p in route]
    corners = {}
    for cursor, entry in enumerate(route[:-1]):
        a, b, c = points[cursor:cursor+3]
        lin, lout = a.distance_to(b), b.distance_to(c)
        protected = any(entry.get(k) for k in ('must_reach', 'altitude_seconds', 'ground_arrival'))
        reason = 'disabled' if not allow_fillet else 'protected_point' if protected else 'degenerate'
        rows, cut, turn, maxk = None, 0., 0., 0.
        if allow_fillet and not protected and min(lin, lout) > 1e-6:
            ux, uy = (b.x-a.x)/lin, (b.y-a.y)/lin
            vx, vy = (c.x-b.x)/lout, (c.y-b.y)/lout
            turn = abs(wrap(heading(vx, vy)-heading(ux, uy)))
            if turn < 1.:
                reason = 'collinear'
                rows = [(b, heading(ux, uy), 0.)]
            elif turn >= 100.:
                reason = 'sharp_corner_stop'
            else:
                # 单位切距的形状精确缩放，绝不把 required_cut clamp 到短段上限。
                def controls(d):
                    p = Point(b.x-d*ux, b.y-d*uy)
                    q = Point(b.x+d*vx, b.y+d*vy)
                    h = .35*d
                    return (p, Point(p.x+h*ux,p.y+h*uy), Point(p.x+2*h*ux,p.y+2*h*uy),
                            Point(q.x-2*h*vx,q.y-2*h*vy), Point(q.x-h*vx,q.y-h*vy), q)
                unit = _curve(controls(1.))
                shape_k = max(abs(row[2]) for row in unit)
                # 额外 30% 角速度余量给横向闭环，延迟在切距中单独预留。
                cut = shape_k*speed_upper/(math.radians(role_rate_deg)*.7)+speed_upper*latency_seconds
                max_cut = .4*min(lin, lout)
                if cut > max_cut:
                    reason = 'insufficient_local_length'
                else:
                    candidate = _curve(controls(cut))
                    maxk = max(abs(row[2]) for row in candidate)
                    clear = all(clearance is None or clearance(p) >= margin_units+2.*units
                                for p, _, _ in candidate)
                    clear = clear and all(safe_leg is None or safe_leg(x[0], y[0])
                                          for x,y in zip(candidate,candidate[1:]))
                    if clear:
                        rows, reason = candidate, 'feasible_fillet'
                    else:
                        reason = 'insufficient_clearance'
        corners[cursor] = rows, cut if rows else 0., turn, maxk, reason
    refs = []
    for cursor, entry in enumerate(route):
        start, end = points[cursor], points[cursor+1]
        previous = corners.get(cursor-1)
        if previous and previous[0]:
            start = previous[0][-1][0]
        corner = corners.get(cursor, (None,0.,0.,0.,'route_end'))
        curve, cut, turn, maxk, reason = corner
        line_end = curve[0][0] if curve else end
        angle = heading(line_end.x-start.x, line_end.y-start.y)
        rows = [(start, angle, 0.), (line_end, angle, 0.)]
        if curve:
            rows.extend(curve[1:])
        samples, s = [], 0.
        for p, h, k in rows:
            if samples:
                distance = p.distance_to(samples[-1].position)
                if distance < 1e-9:
                    continue
                s += distance
            samples.append(PathSample(s,p,h,k))
        if len(samples)==1:
            samples.append(PathSample(0.,end,angle,0.))
        refs.append(PathReference(cursor,tuple(samples),units,'fillet' if curve else 'stop',
                                  reason,turn,cut,speed_upper,maxk))
    return tuple(refs)


def step(state, observation, reference, actuator):
    """一个观测只产生一个航向/持键意图；调用者负责安全门和原子派发。"""
    o, a, r = observation, actuator, reference
    numbers = (o.now,o.position.x,o.position.y,o.camera_heading_deg,o.speed_upper,
               a.max_step_deg,a.role_rate_deg,a.latency_seconds)
    if not all(math.isfinite(x) for x in numbers) or o.speed_upper <= 0.:
        raise ValueError('路径控制收到非法观测')
    same = state.cursor == r.cursor
    dt = o.now-state.last_at if same and state.last_at is not None else 0.
    time_quality = ('initial' if not same or state.last_at is None else
                    'duplicate' if dt==0. else 'valid' if 0. < dt <= 1.5 else 'invalid')
    lower = state.progress if same else 0.
    # 首次也只在当前 reference 投影；后续不能用远处交叉点大幅续进度。
    upper = min(r.length,lower+max(12.*r.units,o.speed_upper*max(.35,min(1.5,dt))*2.))
    sample, cross = r.project(o.position, lower, upper)
    repeated = (time_quality=='duplicate' or (same and o.position_captured_at is not None
                and state.position_captured_at==o.position_captured_at))
    progress = lower if repeated else max(lower,sample.s)
    valid_v = (o.velocity.valid and 0. <= o.now-o.velocity.captured_at <= .75
               and all(math.isfinite(x) for x in (o.velocity.vx,o.velocity.vy,o.velocity.residual_units)))
    angle = math.radians(sample.heading_deg)
    lateral = (-o.velocity.vx*math.sin(angle)+o.velocity.vy*math.cos(angle)) if valid_v else 0.
    role_fresh = (o.role_heading_deg is not None and o.role_captured_at is not None
                  and 0. <= o.now-o.role_captured_at <= .75)
    role_error = wrap(sample.heading_deg-o.role_heading_deg) if role_fresh else 0.
    # 缺实测速度时角色仅提供响应方向，不把面板速度伪装成 velocity。
    lateral_response = (lateral if valid_v else
                        math.sin(math.radians(-role_error))*o.speed_upper*.5 if role_fresh else 0.) if o.moving else 0.
    # 预测并线交叉位置；反打提前发生于越过中心之前，而不是事后追另一个目标。
    response_seconds = .45+a.latency_seconds
    predicted_cross = cross+lateral_response*response_seconds
    correction = math.degrees(math.atan2(-.75*predicted_cross-.55*lateral_response,
                                         max(o.speed_upper*.8,2.*r.units)))
    correction = max(-25.,min(25.,correction))
    feed = r.at(progress+o.speed_upper*a.latency_seconds)
    desired = (feed.heading_deg+correction) % 360.
    # 有限停转航段的末端必须追终点，不能在投影饱和后继续追无限切线。
    # 末端窗口由作用延迟与减速距离预先界定；不回退进度、不借邻段跳点。
    terminal = r.samples[-1].position
    terminal_window = max(12.*r.units, o.speed_upper*(a.latency_seconds+1.2))
    if r.corner_mode == 'stop' and r.length-progress <= terminal_window:
        dx, dy = terminal.x-o.position.x, terminal.y-o.position.y
        if math.hypot(dx, dy) > .25*r.units:
            desired = heading(dx, dy)
    camera_error = wrap(desired-o.camera_heading_deg)
    phase, reason, hold = 'track','path_tracking',True
    if time_quality == 'invalid':
        phase, reason, hold = 'settle','invalid_time_step',False
    elif r.corner_mode=='fillet' and o.speed_upper > r.speed_bound*1.08:
        phase, reason, hold = 'settle','fillet_speed_bound_exceeded',False
    elif o.clearance_units < 2.*r.units:
        phase, reason, hold = 'settle','path_clearance',False
    elif not o.moving and abs(camera_error)>a.deadzone_deg:
        phase, reason, hold = ('align','path_alignment',False) if o.settled else ('settle','coast_before_alignment',False)
    elif o.moving and role_fresh and abs(role_error)>45.:
        # 静止转镜头不会转角色；新W必须给真实25°/s响应时间，不能0.1s重刹。
        acquire_limit=min(8.,abs(wrap(o.camera_heading_deg-o.role_heading_deg))/a.role_rate_deg+1.2)
        if o.moving_seconds<acquire_limit:
            phase, reason = 'acquire','role_acquisition'
        else:
            phase, reason, hold = 'settle','role_response_infeasible',False
    elif o.moving and abs(camera_error)>35.:
        phase, reason, hold = 'settle','camera_response_infeasible',False
    elif not role_fresh or not valid_v:
        reason = 'bounded_path_follow'
    complete = (r.corner_mode=='fillet' and o.position_measured
                and progress >= r.length-max(1.*r.units,o.speed_upper*.12)
                and abs(cross)<=5.*r.units)
    delta = max(-a.max_step_deg,min(a.max_step_deg,camera_error))
    if not a.yaw_ready or abs(camera_error)<=a.deadzone_deg or phase in ('settle','acquire') or repeated:
        delta = 0.
    return (ControlState(r.cursor,progress,o.now,phase,o.position_captured_at),
            Intent(desired,hold,phase,reason,delta,progress,sample.heading_deg,cross,lateral,
                   o.velocity.quality if valid_v else 'unavailable',time_quality,complete))
