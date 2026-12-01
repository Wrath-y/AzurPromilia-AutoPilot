"""急折返的条件几何参考；不发送输入，也不构成动力学可行性证明。

局部入线为+x。L270/R90以一次原点邻域捕获换取原线返回，避免从角点
直接转180°时把整段位移推向同一侧。半径须来自独立可达证据，不能为过门
擅自选小；本模块绝不接入当前生产巡航。
"""
from dataclasses import dataclass
import math

from src.map.geometry import Point


@dataclass(frozen=True)
class TurnSample:
    position: Point
    heading_deg: float
    curvature: float
    arc: int


@dataclass(frozen=True)
class HairpinReference:
    samples: tuple[TurnSample, ...]
    entry: Point
    exit: Point
    radius: float
    length: float
    capture_distance: float
    corridor_distance: float
    straight_peak: float
    feasible_geometry: bool
    reason: str
    dynamics_verified: bool = False


@dataclass(frozen=True)
class StopPose:
    position: Point
    heading_deg: float
    on_seconds: float
    goal_deg: float
    length: float


@dataclass(frozen=True)
class StopPosePlan:
    samples: tuple[TurnSample, ...]
    stops: tuple[StopPose, ...]
    length: float
    preparation_lower_bound: float
    capture_distance: float
    corridor_distance: float
    exit_cross: float
    exit_heading_error: float
    feasible: bool
    failures: tuple[str, ...]
    preparation_verified: bool = False


def integrate_stop_macro(position, heading_deg, goal_deg, on_seconds, *,
                         acceleration, speed_cap, role_lag, role_rate,
                         brake_seconds=.12, coast_seconds=4.8, dt=.005):
    """声明模型的中点积分：停稳起步、W角色滞后、松W滑行、S结束停住。

    不读模拟器或真值，也不把预测作为实测证据。返回整个宏内轨迹，不能只
    检查stop端点而漏掉宏中原角点捕获或越廊。
    """
    values = (heading_deg, goal_deg, on_seconds, acceleration, speed_cap, role_lag,
              role_rate, brake_seconds, coast_seconds, dt, position.x, position.y)
    if (not all(math.isfinite(v) for v in values) or
            min(on_seconds, acceleration, speed_cap, role_rate, coast_seconds, dt) <= 0.
            or min(role_lag, brake_seconds) < 0.):
        raise ValueError('停止位姿积分参数无效')
    delta = (goal_deg-heading_deg+180.) % 360.-180.
    sign = 1. if delta >= 0. else -1.
    end_heading = heading_deg+sign*min(abs(delta), role_rate*max(0., on_seconds-role_lag))
    x, y, length = position.x, position.y, 0.
    samples = [TurnSample(position, heading_deg % 360., 0., 0)]
    for phase, duration in ((0, on_seconds), (1, brake_seconds)):
        count = max(1, math.ceil(duration/dt))
        width = duration/count
        for index in range(count):
            t = (index+.5)*width
            if phase == 0:
                speed = min(speed_cap, acceleration*t)
                heading = heading_deg+sign*min(abs(delta), role_rate*max(0., t-role_lag))
            else:
                speed = min(speed_cap, acceleration*on_seconds)*max(0., 1.-t/coast_seconds)
                heading = end_heading
            a = math.radians(heading)
            x, y = x+speed*math.cos(a)*width, y+speed*math.sin(a)*width
            length += speed*width
            samples.append(TurnSample(Point(x, y), heading % 360., 0., phase))
    stop = StopPose(Point(x, y), end_heading % 360., on_seconds, goal_deg % 360., length)
    return stop, tuple(samples)


def build_stop_pose_seed(corner, incoming_deg, outgoing_deg, *, acceleration,
                         speed_cap, role_lag, role_rate, entry_local=(-15., -5.),
                         brake_seconds=.12, coast_seconds=4.8,
                         preparation_lower_bound=None, target_offsets=(0., 31., 0.)):
    """有限种子：转到出线、再多转31°回线、再回出线；不是任意参数搜索。

    入口准备尚未求解时至少计入原直线到entry的横向距离。该数仅为成本下界，
    不能冒充可执行entry路径，故即使数值门通过也不批准runtime动作。
    """
    delta = (outgoing_deg-incoming_deg+180.) % 360.-180.
    sign = 1. if delta >= 0. else -1.
    a = math.radians(incoming_deg)
    ca, sa = math.cos(a), math.sin(a)
    ex, ey = entry_local[0], sign*entry_local[1]
    position = Point(corner.x+ex*ca-ey*sa, corner.y+ex*sa+ey*ca)
    heading = incoming_deg
    efficient = role_lag+math.sqrt(role_lag*role_lag+2.*role_lag*brake_seconds)
    stops, samples = [], [TurnSample(position, heading % 360., 0., 0)]
    for offset in target_offsets:
        target = outgoing_deg+sign*offset
        for _ in range(40):
            gap = (target-heading+180.) % 360.-180.
            if abs(gap) < 1e-7:
                break
            on = min(efficient, role_lag+abs(gap)/role_rate)
            stop, trace = integrate_stop_macro(position, heading, target, on,
                acceleration=acceleration, speed_cap=speed_cap, role_lag=role_lag,
                role_rate=role_rate, brake_seconds=brake_seconds, coast_seconds=coast_seconds)
            stops.append(stop)
            samples.extend(trace[1:])
            position, heading = stop.position, stop.heading_deg
    out = math.radians(outgoing_deg)
    ox, oy = math.cos(out), math.sin(out)
    capture, corridor = math.inf, 0.
    captured = False
    for sample in samples:
        px, py = sample.position.x-corner.x, sample.position.y-corner.y
        distance = math.hypot(px, py)
        capture = min(capture, distance)
        captured = captured or distance <= 3.
        inc = math.hypot(-px*sa+py*ca, max(0., px*ca+py*sa))
        out_dist = math.hypot(-px*oy+py*ox, max(0., -(px*ox+py*oy)))
        corridor = max(corridor, min(inc, out_dist) if captured else inc)
    cross = -(position.x-corner.x)*oy+(position.y-corner.y)*ox
    gap = abs((heading-outgoing_deg+180.) % 360.-180.)
    lower = abs(ey) if preparation_lower_bound is None else preparation_lower_bound
    if not math.isfinite(lower) or lower < abs(ey):
        raise ValueError('入口准备下界不能小于横向位移')
    length = sum(stop.length for stop in stops)
    failures = tuple(name for name, good in (
        ('capture', capture <= 3.), ('corridor', corridor <= 15.),
        ('terminal_cross', abs(cross) <= 3.), ('terminal_heading', gap <= 10.),
        ('whole_motion_length_lower_bound', length+lower <= 60.),
        ('preparation_unverified', False)) if not good)
    return StopPosePlan(tuple(samples), tuple(stops), length, lower, capture,
                        corridor, cross, gap, not failures, failures)


def build_turn_reference(corner, incoming_deg, outgoing_deg, radius, *,
                         capture_radius=3., corridor_radius=15.):
    """求解相切Lα/Rβ，α-β=出角，exit落原出线上；仍仅是条件几何。"""
    if radius <= 0. or not math.isfinite(radius):
        raise ValueError('转向半径无效')
    delta = (outgoing_deg-incoming_deg+180.) % 360.-180.
    sign = 1 if delta >= 0. else -1
    d = math.radians(abs(delta))
    # 相同曲率提前入弯，给真实捕获留余量；不是缩小半径假设。
    cx = (-4.8 if abs(delta) >= 175. else -7.2)*radius/9.2
    cy = (4.7 if abs(delta) >= 175. else 5.)*radius/9.2
    cross = -cx*math.sin(d)+cy*math.cos(d)
    value = (radius+cross)/(2.*radius)
    if not -1. <= value <= 1.:
        raise ValueError('此双弧参考不能相切回线')
    alpha = d+math.acos(value)
    beta = alpha-d
    c2x, c2y = cx+2.*radius*math.sin(alpha), cy-2.*radius*math.cos(alpha)
    a = math.radians(incoming_deg)
    ca, sa = math.cos(a), math.sin(a)
    local = []
    for arc, sweep in ((0, alpha), (1, beta)):
        count = math.ceil(math.degrees(sweep)*2.)
        for j in range(count+1):
            t = sweep*j/count
            if arc == 0:
                x, y, heading = cx+radius*math.sin(t), cy-radius*math.cos(t), t
            else:
                heading = alpha-t
                x, y = c2x-radius*math.sin(heading), c2y+radius*math.cos(heading)
            local.append((Point(x, y), heading, arc))
    capture = min(p.distance_to(Point(0., 0.)) for p, _, _ in local)
    def corridor_at(p):
        incoming = math.hypot(max(0., p.x), p.y)
        along = p.x*math.cos(d)+p.y*math.sin(d)
        outgoing = math.hypot(-p.x*math.sin(d)+p.y*math.cos(d), max(0., -along))
        return min(incoming, outgoing)
    corridor = max(corridor_at(p) for p, _, _ in local)
    length = radius*(alpha+beta)
    samples = tuple(TurnSample(Point(corner.x+p.x*ca-sign*p.y*sa,
                                    corner.y+p.x*sa+sign*p.y*ca),
                     (incoming_deg+sign*math.degrees(h)) % 360.,
                     (1. if arc == 0 else -1.)*sign/radius, arc) for p, h, arc in local)
    straight = max((abs(p.y) for p, _, _ in local if p.x <= -corridor_radius), default=0.)
    feasible = (capture <= capture_radius and corridor <= corridor_radius and
                length <= 60. and straight <= 5.)
    return HairpinReference(samples, samples[0].position, samples[-1].position,
            radius, length, capture, corridor, straight, feasible,
            'conditional_geometry_only' if feasible else 'turn_geometry_gate')


def build_hairpin_reference(corner, incoming_deg, radius, *, mirror=1,
                            capture_radius=3., corridor_radius=15.,
                            straight_limit=5., turn_length_limit=60.):
    """给定同域长度单位，构造两相切圆弧并检查预声明的有限线段门。

    默认门使用米；若传地图单位，调用者须同时换算所有门。结果只证明几何，
    不把S制动、响应延迟、观测噪声或预置/出弯并线成本隐去。
    """
    if (not all(math.isfinite(v) for v in (incoming_deg, radius, capture_radius,
            corridor_radius, straight_limit, turn_length_limit)) or radius <= 0.
            or mirror not in (-1, 1) or min(capture_radius, corridor_radius,
                straight_limit, turn_length_limit) <= 0.):
        raise ValueError('折返几何参数无效')
    scale = radius/9.2
    c1, c2 = Point(-4.*scale, 5.*scale), Point(-22.4*scale, 5.*scale)
    angle = math.radians(incoming_deg)
    ca, sa = math.cos(angle), math.sin(angle)

    def world(p):
        x, y = p.x, p.y*mirror
        return Point(corner.x+x*ca-y*sa, corner.y+x*sa+y*ca)

    local = []
    for index in range(541):
        t = 1.5*math.pi*index/540
        local.append((Point(c1.x+radius*math.sin(t), c1.y-radius*math.cos(t)),
                      math.degrees(t), 1./radius, 0))
    for index in range(1, 181):
        t = .5*math.pi*index/180
        local.append((Point(c2.x+radius*math.cos(t), c2.y-radius*math.sin(t)),
                      270.-math.degrees(t), -1./radius, 1))
    # 最近捕获距离用圆的解析距离，不把稀疏采样的最小距离误当安全保证。
    capture = abs(math.hypot(c1.x, c1.y)-radius)
    # 180°出入有限段共用负x半轴，x>0区使用到有限端点的欧氏距离。
    corridor = max(math.hypot(max(0., p.x), p.y) for p, *_ in local)
    straight = max((abs(p.y) for p, *_ in local if p.x <= -corridor_radius), default=0.)
    # 在评分窗口交点加入解析检查，避免采样错过x=-corridor_radius处的峰值。
    boundary = -corridor_radius
    for center in (c1, c2):
        offset = boundary-center.x
        if abs(offset) <= radius:
            root = math.sqrt(max(0., radius*radius-offset*offset))
            for y in (center.y-root, center.y+root):
                t1 = math.atan2(offset, -(y-center.y)) % (2.*math.pi)
                t2 = math.atan2(-(y-center.y), offset) % (2.*math.pi)
                if ((center == c1 and t1 <= 1.5*math.pi+1e-9)
                        or (center == c2 and t2 <= .5*math.pi+1e-9)):
                    straight = max(straight, abs(y))
    length = 2.*math.pi*radius
    failures = [name for name, good in (
        ('capture', capture <= capture_radius), ('corridor', corridor <= corridor_radius),
        ('straight', straight <= straight_limit), ('length', length <= turn_length_limit)) if not good]
    samples = tuple(TurnSample(world(p), (incoming_deg+mirror*h) % 360.,
                               mirror*k, arc) for p, h, k, arc in local)
    return HairpinReference(samples, samples[0].position, samples[-1].position,
        radius, length, capture, corridor, straight, not failures,
        'conditional_geometry_only' if not failures else ','.join(failures))
