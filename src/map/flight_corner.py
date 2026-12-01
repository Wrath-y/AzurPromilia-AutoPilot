"""单弯离线圆弧；不移动源节点或重新计时升降。"""
from __future__ import annotations

from dataclasses import dataclass
import math

from src.autopilot.geometry import angle_diff, bearing, unit
from src.map.flight_nodes import FlightNode, FlightPlan


def add(p, direction, distance):
    return tuple(x+d*distance for x, d in zip(p, direction))


def along(p, origin, direction):
    return sum((x-o)*d for x, o, d in zip(p, origin, direction))


@dataclass(frozen=True)
class FlightCorner:
    index: int  # 顶点在源节点序列中的索引
    entry: tuple[float, float]
    exit: tuple[float, float]
    center: tuple[float, float]
    incoming: float
    turn: float
    radius: float
    cut: float
    preview: float
    length: float
    units: float
    anchors: tuple[FlightNode, FlightNode, FlightNode]
    source: FlightPlan

    @property
    def sign(self):
        return math.copysign(1., self.turn)

    def point(self, fraction):
        tangent = self.incoming+self.turn*fraction
        return add(self.center, unit(tangent-90*self.sign), self.radius), tangent


def compile_corner(plan, index, *, speed, delay, rate, units):
    """speed 用米/秒，rate 是 Mock 可实现的度/秒；几何本身用地图单位。"""
    if (type(index) is not int or not 0 < index < len(plan.nodes)-1
            or not all(math.isfinite(x) and x > 0 for x in (speed, delay, rate, units))):
        raise ValueError('离线弯道参数无效。')
    a, b, c = plan.nodes[index-1:index+2]
    if (b.required or not (a.phase == b.phase == c.phase == 'air' and a.segment == b.segment == c.segment)
            or any(lo < c.t and a.t < hi for lo, hi in plan.gaps)
            or plan.forward_start is None or plan.forward_end is None
            or not plan.forward_start <= a.t < c.t <= plan.forward_end
            or any(a.t < t < c.t for action in plan.actions for t in (action.start_t, action.end_t))):
        raise ValueError('弯道包含必达点、阶段或升降边界。')
    incoming = bearing(b.xy[0]-a.xy[0], b.xy[1]-a.xy[1])
    outgoing = bearing(c.xy[0]-b.xy[0], c.xy[1]-b.xy[1])
    turn = angle_diff(outgoing, incoming)
    if not 45 < abs(turn) <= 75:
        raise ValueError('离线试验只接受有界急弯，不接受折返。')
    radius = speed*units/math.radians(rate)
    half = math.radians(abs(turn)/2)
    cut = radius*math.tan(half)
    preview = speed*units*delay
    # 取原节点到弧线的距离作为保守的改线预算；不是地形净空。
    if (cut+preview > .8*math.dist(a.xy, b.xy) or cut > .8*math.dist(b.xy, c.xy)
            or radius*(1/math.cos(half)-1) > units):
        raise ValueError('弧线、延迟前视或几何偏移超过本弯预算。')
    entry = add(b.xy, unit(incoming), -cut)
    exit = add(b.xy, unit(outgoing), cut)
    center = add(entry, unit(incoming+math.copysign(90., turn)), radius)
    return FlightCorner(index, entry, exit, center, incoming, turn, radius, cut, preview,
                        radius*math.radians(abs(turn)), units, (a, b, c), plan)
