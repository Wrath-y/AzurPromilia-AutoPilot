"""前 20 秒离线跟线试验；只输出意图，绝不调用设备。"""
from __future__ import annotations

from dataclasses import dataclass
import math

from src.autopilot.geometry import angle_diff, bearing, unit
from src.autopilot.guidance import project
from src.map.flight_corner import add, along


@dataclass(frozen=True)
class Observation:
    stamp: float
    frame: int
    xy: tuple[float, float]
    phase: str
    sigma: float
    heading: float | None = None
    course: float | None = None  # 独立位移估计；不是预测镜头
    world: bool = True


@dataclass(frozen=True)
class Intent:
    forward: bool = False
    yaw: float = 0.
    vertical: str | None = None
    reason: str = ''
    progress: float = 0.
    cross_track: float | None = None


class FlightPilot:
    def __init__(self, plan, *, start=0., units=3.2768, corner=None):
        self.plan, self.units = plan, units
        if corner is not None and (corner.units != units or corner.source != plan):
            raise ValueError('离线圆弧与当前源节点不匹配。')
        self.corner = corner
        self.corner_fraction = 0.
        self.corner_entered = self.corner_passed = False
        self.corner_preview_heading = corner.incoming if corner is not None else None
        self.deadline = start+plan.until
        self.forward_at = None if plan.forward_start is None else start+plan.forward_start
        self.forward_until = None if plan.forward_end is None else start+plan.forward_end
        self.distances = plan.progress
        coordinates = {n.t: self.distances[i] for i, n in enumerate(plan.nodes)}
        self.actions = [(a, coordinates.get(a.start_t), coordinates.get(a.end_t)) for a in plan.actions]
        self.forward_index = next((i for i, n in enumerate(plan.nodes) if n.t == plan.forward_start), 0)
        self.index = self.action_index = 0
        self.started_forward = False
        self.progress = 0.
        self.last = None
        self.active = None
        self.waiting_release = None
        self.credited = []
        self.closed = ''
        self.cross_track = None
        self.previous_error = None
        self.blocked_source = bool(plan.source_issues or plan.gaps or any(
            a.phase != 'air' or a.segment != b.segment for a, b in zip(plan.nodes, plan.nodes[1:]))
            or plan.nodes[-1].phase != 'air')

    def _stop(self, reason):
        self.closed = self.closed or reason
        if self.active is not None:
            self.waiting_release = self.active
            self.active = None
        return self._intent(False, 0., self.closed)

    def _intent(self, forward, yaw=0., reason=''):
        return Intent(forward, yaw, self.active[0].key if self.active else None, reason,
                      self.progress, self.cross_track)

    def release_receipt(self, source_id, seconds, *, confirmed):
        """只接收 Mock 松键回执；不从意图自行推断动作完成。"""
        if self.waiting_release is None or self.waiting_release[0].source_id != source_id:
            self._stop('unexpected_receipt')
            return False
        action, _, complete = self.waiting_release
        self.waiting_release = None
        if not confirmed or not math.isfinite(seconds) or seconds < 0:
            self._stop('unknown_receipt')
            return False
        if not complete or abs(seconds-action.seconds) > .005:
            self._stop('incomplete_action')
            return False
        self.credited.append(action.source_id)
        return True

    def _vertical(self, now):
        if self.active is not None:
            action, end, _ = self.active
            if now >= end:
                self.waiting_release, self.active = (action, end, True), None
        if self.waiting_release is not None:
            return 'release_timeout' if now > self.waiting_release[1]+.10 else 'await_release'
        if self.action_index == len(self.actions):
            return ''
        action, start, end = self.actions[self.action_index]
        if start is None or end is None and action.status == 'ready':
            return 'unlocated_action'
        if self.progress+1e-8 < start:
            return ''
        if self.active is not None or action.status != 'ready':
            return 'unsupported_action'
        if end <= start or self.progress >= end or now+action.seconds > self.deadline:
            return 'missed_action'
        self.active = (action, now+action.seconds, False)
        self.action_index += 1
        return ''

    def _round_corner(self, fix, last, now):
        corner = self.corner
        a, b, c = corner.anchors
        incoming = unit(corner.incoming)
        outgoing = unit(corner.incoming+corner.turn)
        before = along(fix.xy, corner.entry, incoming)
        if before < -corner.preview and not self.corner_entered:
            return None
        if self.waiting_release is not None and now > self.waiting_release[1]+.10:
            return self._stop('release_timeout')
        if (last is None or fix.heading is None or fix.course is None
                or not all(math.isfinite(v) for v in (fix.heading, fix.course))
                or abs(angle_diff(fix.heading, fix.course)) > 15.):
            return self._stop('corner_heading_unconfirmed')
        dx, dy = (x-y for x, y in zip(fix.xy, last.xy))
        if math.hypot(dx, dy) < .02*self.units or abs(angle_diff(bearing(dx, dy), fix.course)) > 12.:
            return self._stop('corner_course_unconfirmed')
        if not self.corner_entered and before >= 0.:
            if math.dist(fix.xy, corner.entry) > .8*self.units:
                return self._stop('corner_entry_missed')
            self.corner_entered = True
        after = along(fix.xy, corner.exit, outgoing)

        def distance_to(p, q):
            return math.dist(fix.xy, project(fix.xy, p, q)[1])
        original_error = min(distance_to(a.xy, b.xy), distance_to(b.xy, c.xy))
        if original_error > 1.6*self.units:
            return self._stop('corner_outside_source')
        if self.corner_entered:
            rx, ry = (x-y for x, y in zip(fix.xy, corner.center))
            arc_heading = bearing(rx, ry)+90*corner.sign
            fraction = max(0., min(1., angle_diff(arc_heading, corner.incoming)/corner.turn))
            if (fraction-self.corner_fraction)*corner.length > math.hypot(dx, dy)+.35*self.units:
                return self._stop('corner_progress_jump')
            if fraction+.10 < self.corner_fraction:
                return self._stop('corner_reverse_progress')
            self.corner_fraction = max(fraction, self.corner_fraction)
            point, tangent = corner.point(fraction)
            if after >= 0. and fraction >= .9:
                if (distance_to(corner.exit, c.xy) > .8*self.units
                        or abs(angle_diff(fix.course, corner.incoming+corner.turn)) > 15.):
                    return self._stop('corner_exit_unconfirmed')
                if self.waiting_release is not None:
                    return self._stop('corner_release_unconfirmed')
                if self.active is not None and now >= self.active[1]:
                    return self._intent(True, reason=self._vertical(now))
                self.corner_passed = True
                self.index = corner.index
                return None
            arc_distance = fraction*corner.length
        else:
            point, tangent = add(corner.entry, incoming, min(0., before)), corner.incoming
            arc_distance = before
        if (math.dist(fix.xy, point) > .8*self.units
                or abs(angle_diff(fix.course, tangent)) > 28.):
            return self._stop('corner_tracking_lost')
        preview = max(0., min(1., (arc_distance+corner.preview)/corner.length))
        _, desired = corner.point(preview)
        yaw = angle_diff(desired, self.corner_preview_heading)
        self.corner_preview_heading = desired
        normal = unit(tangent+90.)
        self.cross_track = along(fix.xy, point, normal)/self.units
        yaw -= .22*self.cross_track
        # 把圆弧进度映射回同一个源角两侧；原始升降锚点与秒数仍保持不变。
        source = self.distances[corner.index]-corner.cut
        source += min(0., before) if not self.corner_entered else 2*corner.cut*self.corner_fraction
        self.progress = max(self.progress, source)
        action = self._vertical(now)
        if action and action != 'await_release':
            return self._stop(action)
        return self._intent(True, max(-5., min(5., yaw)), action)

    def step(self, fix, now):
        if self.closed:
            return self._intent(False, reason=self.closed)
        if now >= self.deadline:
            return self._stop('window_end')
        if self.blocked_source:
            return self._stop('source_barrier')
        if not (fix.world and fix.phase == 'air' and 0 <= now-fix.stamp <= .35
                and all(math.isfinite(v) for v in fix.xy) and 0 <= fix.sigma <= 2*self.units):
            return self._stop('invalid_observation')
        last, nodes = self.last, self.plan.nodes
        if last is not None:
            if fix.frame <= last.frame or fix.stamp <= last.stamp:
                return self._stop('nonfresh_observation')
            dt = fix.stamp-last.stamp
            if dt > .5 or math.dist(fix.xy, last.xy) > (28*dt+2)*self.units:
                return self._stop('unconfirmed_progress')
        elif math.dist(fix.xy, nodes[0].xy) > 3*self.units:
            return self._stop('off_start')
        self.last = fix
        if self.forward_at is None:
            return self._stop('no_forward_evidence')
        if now < self.forward_at:
            return self._intent(False, reason='recorded_preparation')
        if now >= self.forward_until:
            return self._stop('forward_window_end')
        if not self.started_forward:
            if math.dist(fix.xy, nodes[self.forward_index].xy) > 3*self.units:
                return self._stop('off_forward_start')
            self.index = self.forward_index
            if (self.index+1 >= len(nodes) or any(n.required for n in nodes[:self.index])
                    or any(a.start_t < self.plan.forward_start for a in self.plan.actions)):
                return self._stop('unsupported_origin')
            self.started_forward = True
        # 只顺序穿过已到达的节点。防止交叉处凭最近点跳到后续分支。
        for _ in range(8):
            approaching_corner = self.corner is not None and self.index+1 == self.corner.index
            if approaching_corner:
                rounded = self._round_corner(fix, last, now)
                if rounded is not None:
                    return rounded
                approaching_corner = not self.corner_passed
            a, b = nodes[self.index:self.index+2]
            frac, point, length = project(fix.xy, a.xy, b.xy)
            if length < 1e-8:
                signed, passed = 0., math.dist(fix.xy, b.xy) < self.units
            else:
                dx, dy = (b.xy[0]-a.xy[0])/length, (b.xy[1]-a.xy[1])/length
                px, py = fix.xy[0]-a.xy[0], fix.xy[1]-a.xy[1]
                signed = (dx*py-dy*px)/self.units
                passed = dx*px+dy*py >= length
            self.cross_track = signed
            deviation = math.dist(fix.xy, point)/self.units
            if deviation > 10.:
                return self._stop('outside_corridor')
            if not passed:
                break
            if b.required and math.dist(fix.xy, b.xy) > 2*self.units:
                return self._stop('required_node_missed')
            if length > 1e-8 and fix.course is not None:
                if not math.isfinite(fix.course) or abs(angle_diff(fix.course, bearing(dx, dy))) > 45.:
                    return self._stop('ambiguous_passage')
            if self.index+2 == len(nodes):
                self.progress = self.distances[-1]
                if self.action_index < len(self.actions) or self.active or self.waiting_release:
                    return self._stop('unfinished_at_endpoint')
                return self._stop('path_end')
            c = nodes[self.index+2]
            if length > 1e-8 and math.dist(b.xy, c.xy) > 1e-8:
                turn = abs(angle_diff(bearing(c.xy[0]-b.xy[0], c.xy[1]-b.xy[1]), bearing(dx, dy)))
                if turn > 45 or (deviation > 2. and turn > 12):
                    return self._stop('unverified_turn')
            if deviation > 5.:
                return self._stop('off_node_passage')
            self.index += 1
        else:
            return self._stop('too_many_nodes')
        self.progress = max(self.progress, self.distances[self.index]+frac*length)
        action = self._vertical(now)
        if action and action != 'await_release':
            return self._stop(action)
        if length < 1e-8:
            return self._stop('stationary_segment')
        yaw = 0.
        heading_ok = (fix.heading is not None and fix.course is not None and math.isfinite(fix.heading)
                      and math.isfinite(fix.course) and abs(angle_diff(fix.heading, fix.course)) <= 15.)
        next_turn = 0.
        if self.index+2 < len(nodes):
            c = nodes[self.index+2]
            if c.xy != b.xy:
                next_turn = abs(angle_diff(bearing(c.xy[0]-b.xy[0], c.xy[1]-b.xy[1]), bearing(dx, dy)))
        room = (1.-frac)*length/self.units
        if next_turn > 45. and room <= 4.+1e-8 and not approaching_corner:
            return self._stop('unverified_turn')
        previous, self.previous_error = self.previous_error, (self.index, signed)
        same_side = previous is not None and previous[0] == self.index and previous[1]*signed > 0
        if (heading_ok and same_side and abs(signed) > max(0.8, fix.sigma/self.units)
                and next_turn <= 12. and room > 4. and not self.active and not self.waiting_release):
            path_heading = bearing(dx, dy)
            if abs(angle_diff(path_heading, fix.course)) <= 25.:
                # 切向＋有界法向分量；从不把身后的节点当作转向目标。
                offset = math.degrees(math.atan2(-signed, 12.))
                desired = path_heading+max(-12., min(12., offset))
                yaw = max(-5., min(5., angle_diff(desired, fix.heading)))
        return self._intent(True, yaw, action)
