"""前缀运动试验：只产生意图，独立 Mock 时钟不进入实际巡航。"""
import math

from src.autopilot.flight_nodes import FlightPilot
from src.autopilot.geometry import angle_diff, bearing, unit
from src.map.flight_corner import along


class ChainPilot(FlightPilot):
    def __init__(self, chain, *, start=0., mock_seconds=45.):
        super().__init__(chain.source, start=start, units=chain.units)
        if not math.isfinite(mock_seconds) or not 0 < mock_seconds <= 60.:
            raise ValueError('无效的离线仿真时限。')
        self.chain = chain
        self.deadline = start+mock_seconds
        self.cursor = 0
        self.travel = 0.
        self.initial_heading = chain.pieces[0].heading
        self.commanded = self.initial_heading
        self.release_offsets = []

    def step(self, fix, now):
        if self.closed:
            return self._intent(False, reason=self.closed)
        if now >= self.deadline:
            return self._stop('mock_deadline')
        if self.blocked_source:
            return self._stop('source_barrier')
        if not (fix.world and fix.phase == 'air' and 0 <= now-fix.stamp <= .35
                and all(math.isfinite(v) for v in fix.xy) and 0 <= fix.sigma <= 2*self.units):
            return self._stop('invalid_observation')
        last, self.last = self.last, fix
        moved = 0.
        if last is not None:
            dt = fix.stamp-last.stamp
            moved = math.dist(fix.xy, last.xy)
            if fix.frame <= last.frame or not 0 < dt <= .5:
                return self._stop('nonfresh_observation')
            if moved > (28*dt+2)*self.units:
                return self._stop('unconfirmed_progress')
        if now < self.forward_at:
            return self._intent(False, reason='recorded_preparation')
        if fix.heading is None or not math.isfinite(fix.heading):
            return self._stop('heading_unconfirmed')
        if not self.started_forward:
            if (math.dist(fix.xy, self.chain.pieces[0].start) > .35*self.units
                    or abs(angle_diff(fix.heading, self.initial_heading)) > 12.):
                return self._stop('off_forward_start')
            self.started_forward = True
            return self._intent(True)
        if (moved < .015*self.units or fix.course is None or not math.isfinite(fix.course)
                or abs(angle_diff(fix.heading, fix.course)) > 15.
                or abs(angle_diff(fix.course, bearing(*(x-y for x, y in zip(fix.xy, last.xy))))) > 12.):
            return self._stop('course_unconfirmed')
        limit = self.travel+moved+.12*self.units
        pieces, distances = self.chain.pieces, self.chain.distances
        candidates = []
        # 只看本段和这次位移足以到达的紧邻段，禁止吸附到后面的交叉线。
        for i in range(self.cursor, min(self.cursor+8, len(pieces))):
            if distances[i] > limit:
                break
            p = pieces[i]
            fraction = p.project(fix.xy)
            travel = distances[i]+fraction*p.length
            if not self.travel-.18*self.units <= travel <= limit:
                continue
            point, tangent = p.point(fraction)
            if abs(angle_diff(fix.course, tangent)) <= 30.:
                candidates.append((math.dist(fix.xy, point), i, fraction, travel, point, tangent))
        if not candidates:
            return self._stop('ordered_progress_unconfirmed')
        distance, i, fraction, travel, point, tangent = min(candidates)
        if distance > .8*self.units:
            return self._stop('chain_tracking_lost')
        # 必达路线在编译时拒绝；这里的投影只推进连续航段。
        self.cursor, self.travel = i, max(self.travel, travel)
        p = pieces[i]
        source = p.source_start+(p.source_end-p.source_start)*fraction
        self.progress = max(self.progress, source)
        self.cross_track = along(fix.xy, point, unit(tangent+90.))/self.units
        active = self.active
        action = self._vertical(now)
        if action == 'await_release' and active is not None:
            source_action = active[0]
            expected_end = self.actions[self.action_index-1][2]
            # 回执只说明按键时长；位置不符另报，不阻塞正常松键，也不补发。
            self.release_offsets.append((source_action.source_id, (self.progress-expected_end)/self.units))
        if action and action != 'await_release':
            return self._stop(action)
        if i == len(pieces)-1 and along(fix.xy, p.end, unit(tangent)) >= -1e-8:
            if self.action_index < len(self.actions) or self.active or self.waiting_release:
                return self._stop('unfinished_at_endpoint')
            return self._stop('path_end')
        aim = self.chain.aim(self.travel+self.chain.preview)
        desired = aim - max(-12., min(12., math.degrees(math.atan2(self.cross_track, 3.))))
        delta = max(-5., min(5., angle_diff(desired, self.commanded)))
        self.commanded = (self.commanded+delta) % 360.
        return self._intent(True, delta, action)
