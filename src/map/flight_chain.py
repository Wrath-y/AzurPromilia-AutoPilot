"""仅供离线前缀试验的连续切线链；动作仍绑定到原路线里程。"""
from bisect import bisect_right
from dataclasses import dataclass
import math

from src.autopilot.geometry import angle_diff, bearing, unit
from src.map.flight_corner import add, along
from src.map.flight_nodes import FlightPlan


@dataclass(frozen=True)
class Piece:
    start: tuple
    end: tuple
    heading: float
    length: float
    source_start: float
    source_end: float
    turn: float = 0.
    center: tuple | None = None
    radius: float = 0.

    def point(self, fraction):
        heading = self.heading+self.turn*fraction
        if self.center is None:
            return add(self.start, unit(heading), self.length*fraction), heading
        return add(self.center, unit(heading-math.copysign(90., self.turn)), self.radius), heading

    def project(self, xy):
        if self.center is None:
            fraction = along(xy, self.start, unit(self.heading))/self.length
        else:
            radial = bearing(*(x-y for x, y in zip(xy, self.center)))
            fraction = angle_diff(radial+math.copysign(90., self.turn), self.heading)/self.turn
        return max(0., min(1., fraction))


@dataclass(frozen=True)
class FlightChain:
    source: FlightPlan
    units: float
    pieces: tuple[Piece, ...]
    distances: tuple[float, ...]
    preview: float

    def aim(self, distance):
        i = min(len(self.pieces)-1, bisect_right(self.distances, distance)-1)
        p = self.pieces[i]
        return p.point(max(0., min(1., (distance-self.distances[i])/p.length)))[1]


def compile_chain(plan, *, speed, delay, rate, units=3.2768, radii_m=None):
    """速度和角速度只配置 Mock 模型，不变更源轨或真实导航策略。"""
    if not all(math.isfinite(v) and v > 0 for v in (speed, delay, rate, units)):
        raise ValueError('无效的离线转弯模型。')
    if (plan.gaps or plan.source_issues or plan.forward_start is None or plan.forward_end is None
            or plan.forward_end < plan.until):
        raise ValueError('源路线存在缺口或不是连续前进。')
    first = next((i for i, n in enumerate(plan.nodes) if n.t == plan.forward_start), None)
    if first is None:
        raise ValueError('没有可确认的前进起点。')
    # 原型未接必达点的逐点确认，不能让最近投影冒充已到达。
    if any(n.required for n in plan.nodes):
        raise ValueError('包含必达点，离线链不能跳过确认。')
    nodes = plan.nodes[first:]
    if len(nodes) < 2 or any(n.phase != 'air' or n.segment != nodes[0].segment for n in nodes):
        raise ValueError('离线链不跨空地或采样分段。')
    if any(a.status != 'ready' or not plan.forward_start <= a.start_t < a.end_t <= plan.until for a in plan.actions):
        raise ValueError('源升降不完整或超出前进时窗。')
    progress = plan.progress[first:]
    lengths = [b-a for a, b in zip(progress, progress[1:])]
    if min(lengths) <= 1e-8:
        raise ValueError('离线链有定点段，不能假设连续飞行。')
    headings = [bearing(*(y-x for x, y in zip(a.xy, b.xy))) for a, b in zip(nodes, nodes[1:])]
    base_radius = speed/math.radians(rate)
    overrides = {} if radii_m is None else dict(radii_m)
    if any(not math.isfinite(radius) or radius <= 0 for radius in overrides.values()):
        raise ValueError('逐弯半径必须为有限正数。')
    cuts = [0.]*len(nodes)
    arcs = {}
    for i in range(1, len(nodes)-1):
        turn = angle_diff(headings[i], headings[i-1])
        # 微短采样锚点保留原两条线，不强塞半径；模型仍限速处理微小切向差。
        if abs(turn) < 1e-7 or (abs(turn) <= 3. and min(lengths[i-1:i+1]) <= .25*units):
            continue
        if abs(turn) > 75.:
            raise ValueError(f'源节点 {nodes[i].t:.3f}s 折返或转角过大，不能切角。')
        radius = overrides.pop(nodes[i].t, base_radius)*units
        half = math.radians(abs(turn)/2)
        cut = radius*math.tan(half)
        if radius*(1/math.cos(half)-1) > units:
            raise ValueError(f'源节点 {nodes[i].t:.3f}s 切角偏移超过 1m。')
        cuts[i] = cut
        before = headings[i-1]
        a = add(nodes[i].xy, unit(before), -cut)
        b = add(nodes[i].xy, unit(headings[i]), cut)
        center = add(a, unit(before+math.copysign(90., turn)), radius)
        arcs[i] = Piece(a, b, before, radius*math.radians(abs(turn)), progress[i]-cut,
                        progress[i]+cut, turn, center, radius)
    if overrides:
        raise ValueError('逐弯半径必须绑定实际编译的弯道源时刻。')
    pieces = []
    for i, length in enumerate(lengths):
        if cuts[i]+cuts[i+1] > .90*length:
            raise ValueError(f'源段 {nodes[i].t:.3f}s 相邻圆弧没有足够间隔。')
        a = arcs[i].end if i in arcs else nodes[i].xy
        b = arcs[i+1].start if i+1 in arcs else nodes[i+1].xy
        pieces.append(Piece(a, b, headings[i], math.dist(a, b), progress[i]+cuts[i], progress[i+1]-cuts[i+1]))
        if i+1 in arcs:
            pieces.append(arcs[i+1])
    distances = [0.]
    for p in pieces:
        distances.append(distances[-1]+p.length)
    return FlightChain(plan, units, tuple(pieces), tuple(distances), speed*units*delay)
