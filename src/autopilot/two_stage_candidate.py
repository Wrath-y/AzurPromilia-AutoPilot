"""先连续大转身、再小幅修正的试用策略；仅显式开启 B 试验开关时使用。"""

import math
from dataclasses import dataclass

from .brain import ANCHOR, CRUISE, FAILED, PIVOT, SKIP, Brain, BrainConfig
from .geometry import angle_diff, bearing
from .guidance import cross_track
from .pivot import PivotResponse, fresh_arrow


@dataclass
class TwoStageConfig(BrainConfig):
    two_stage_enabled: bool = False
    two_stage_corner_deg: float = 135.0
    two_stage_gap_deg: float = 60.0
    two_stage_corridor_m: float = 12.0
    fine_seconds: float = 1.0
    fine_yaw_rate_deg_s: float = 60.0
    pivot_hold_min_s: float = 0.6
    pivot_hold_max_s: float = 1.8
    pivot_hold_travel_m: float = 12.0
    pivot_arrow_max_age_s: float = 0.4
    pivot_arrow_max_sigma_deg: float = 12.0


class TwoStageBrain(Brain):
    def _reset_point(self, t, *, keep_stalls=False):
        self._turn = None
        self._fine_until = None
        if not keep_stalls:
            self._turn_attempted = False
        super()._reset_point(t, keep_stalls=keep_stalls)

    def _eligible(self, st):
        if (not self.cfg.two_stage_enabled or self._turn_attempted
                or self.cursor < 2 or not self.passed or st.holding
                or st.speed > self.cfg.stop_speed_m * self.cfg.units):
            return False
        prev = self.passed[-1]
        if prev['cursor'] != self.cursor - 1 or prev['kind'] == 'skipped':
            return False
        a, v, b = (self.route[i].xy for i in (self.cursor - 2, self.cursor - 1, self.cursor))
        if min(math.dist(a, v), math.dist(v, b)) < 1e-6:
            return False
        turn = abs(angle_diff(bearing(b[0] - v[0], b[1] - v[1]),
                              bearing(v[0] - a[0], v[1] - a[1])))
        return (turn >= self.cfg.two_stage_corner_deg
                and math.dist(st.position, v) <= self.route[self.cursor - 1].radius)

    def _align(self, t, st, fixes, wp, dist, dt, cmd):
        super()._align(t, st, fixes, wp, dist, dt, cmd)
        gap = abs(angle_diff(st.camera_yaw, st.character_heading)) if st.character_heading is not None else 0.0
        if (self.phase == PIVOT and self._eligible(st) and gap >= self.cfg.two_stage_gap_deg
                and dist > wp.radius + self.cfg.pivot_hold_travel_m * self.cfg.units):
            self._turn_attempted = True
            self._turn = dict(entered=t, response=None, camera=st.camera_yaw)
            self.events.append(dict(event='two_stage_enter', at=t, cursor=self.cursor, gap=gap))

    def _corridor_error(self, st):
        a, v, b = (self.route[i].xy for i in (self.cursor - 2, self.cursor - 1, self.cursor))
        return min(cross_track(st.position, a, v), cross_track(st.position, v, b)) / self.cfg.units

    def _pivot_tick(self, t, st, fixes, wp, dist, dt, cmd):
        turn = self._turn
        if turn is None:
            return super()._pivot_tick(t, st, fixes, wp, dist, dt, cmd)
        response = turn['response']
        if t - turn['entered'] >= self.cfg.pivot_max_s:
            return self._end_turn(t, 'pivot_timeout')
        if abs(angle_diff(st.camera_yaw, turn['camera'])) > 10.0:
            return self._end_turn(t, 'camera_changed')
        if self._corridor_error(st) > self.cfg.two_stage_corridor_m:
            return self._end_turn(t, 'corridor_limit')
        if response is None:
            arrow = fresh_arrow(t, st, self.cfg)
            if arrow is None:
                if t - turn['entered'] >= self.cfg.pivot_arrow_max_age_s:
                    self._end_turn(t, 'arrow_unavailable')
                return
            gap = abs(angle_diff(turn['camera'], arrow[1]))
            if gap < self.cfg.two_stage_gap_deg:
                self.events.append(dict(event='two_stage_declined', at=t, cursor=self.cursor, gap=gap))
                self._turn = None
                return super()._pivot_tick(t, st, fixes, wp, dist, dt, cmd)
            response = turn['response'] = PivotResponse(self.cfg, gap)
            response.start(t, st)
            self.events.append(dict(event='two_stage_hold_start', at=t, cursor=self.cursor, gap=gap))
            cmd.hold = True
            return
        reason = response.tick(t, st, dt)
        if reason is None:
            cmd.hold = True
        elif self._end_turn(t, reason):
            self._set(CRUISE, t)
            self._progress = (self._held_total, dist)
            self._fine_until = t + self.cfg.fine_seconds
            cmd.hold = True

    def _end_turn(self, t, reason):
        turn = self._turn
        response = turn['response']
        reached = reason == 'arrow_aligned'
        self.events.append(dict(event='two_stage_end', at=t, cursor=self.cursor, reason=reason,
                                reached=reached, seconds=t - turn['entered'],
                                hold_seconds=0. if response is None else t - response.started,
                                travel_m=0. if response is None else response.travel / self.cfg.units))
        self._turn = self._pivot = None
        if not reached:
            self._fine_until = None
            self._force_brake = self.cfg.brake_enabled
            self._stall(t, reason)
            if self.phase not in (SKIP, FAILED):
                self._begin_stop(t, after=ANCHOR, reason=reason)
        return reached

    def _steer(self, t, st, cmd, dt, *, reset):
        super()._steer(t, st, cmd, dt, reset=reset)
        if self._fine_until is not None and t < self._fine_until:
            limit = int(self.cfg.fine_yaw_rate_deg_s * min(max(dt, 0.), 1. / 12.) * st.pixels_per_degree)
            cmd.yaw_pixels = max(-limit, min(limit, cmd.yaw_pixels))

    def tick(self, t, st, fixes):
        if self.phase == PIVOT and self._turn is not None and self._lost(t, st):
            self._end_turn(t, 'lost')
        return super().tick(t, st, fixes)

    def resume(self, t, reason):
        self._fine_until = None
        if self.phase == PIVOT and self._turn is not None:
            self.events.append(dict(event='brain_resume', at=t, reason=reason, cursor=self.cursor))
            self._end_turn(t, 'hold_interrupted')
            return
        super().resume(t, reason)

    def interrupt(self, t, reason, *, skip=False):
        self._fine_until = None
        if self.phase == PIVOT and self._turn is not None:
            self.events.append(dict(event='interrupt', at=t, reason=reason, skip=skip, cursor=self.cursor))
            if skip:
                self._stalls[self.cursor] = max(self._stalls.get(self.cursor, 0), self.cfg.max_stalls_per_point)
            self._end_turn(t, reason)
            return
        super().interrupt(t, reason, skip=skip)
