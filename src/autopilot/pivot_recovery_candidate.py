"""折返点短按回摆恢复候选；轨迹无退化门未通过，只用于离线评估。"""

import math
from dataclasses import dataclass

from .brain import ANCHOR, CRUISE, FAILED, PIVOT, SKIP, Brain, BrainConfig
from .geometry import angle_diff, bearing
from .pivot import PivotResponse


@dataclass
class PivotRecoveryConfig(BrainConfig):
    pivot_recovery_enabled: bool = False
    pivot_recovery_gap_deg: float = 60.0
    pivot_recovery_corner_deg: float = 135.0
    pivot_recovery_progress_deg: float = 3.0
    pivot_rebound_deg: float = 10.0
    pivot_hold_min_s: float = 0.6
    pivot_hold_max_s: float = 1.8
    pivot_hold_travel_m: float = 12.0
    pivot_arrow_max_age_s: float = 0.4
    pivot_arrow_max_sigma_deg: float = 12.0


class PivotRecoveryBrain(Brain):
    def _recovering(self):
        response = None if self._pivot is None else self._pivot.get('response')
        return self.phase == PIVOT and response is not None and response.started is not None

    def tick(self, t, st, fixes):
        if self._recovering() and self._lost(t, st):
            self._end_pivot_recovery(t, 'lost')
        return super().tick(t, st, fixes)

    def resume(self, t, reason):
        if self._recovering():
            self.events.append(dict(event='brain_resume', at=t, reason=reason, cursor=self.cursor))
            self._end_pivot_recovery(t, 'hold_interrupted')
            return
        super().resume(t, reason)

    def interrupt(self, t, reason, *, skip=False):
        if self._recovering():
            self.events.append(dict(event='interrupt', at=t, reason=reason, skip=skip, cursor=self.cursor))
            if skip:
                self._stalls[self.cursor] = max(self._stalls.get(self.cursor, 0), self.cfg.max_stalls_per_point)
            self._end_pivot_recovery(t, reason)
            return
        super().interrupt(t, reason, skip=skip)

    def _align(self, t, st, fixes, wp, dist, dt, cmd):
        super()._align(t, st, fixes, wp, dist, dt, cmd)
        if self.phase == PIVOT:
            gap = abs(angle_diff(st.camera_yaw, st.character_heading))
            self._pivot['response'] = PivotResponse(self.cfg, gap)

    def _pivot_recovery_allowed(self, st):
        if not self.cfg.pivot_recovery_enabled or self.cursor < 2 or not self.passed:
            return False
        previous = self.passed[-1]
        if previous['cursor'] != self.cursor - 1 or previous['kind'] == 'skipped':
            return False
        a, v, b = (self.route[i].xy for i in (self.cursor - 2, self.cursor - 1, self.cursor))
        if min(math.dist(a, v), math.dist(v, b)) < 1e-6:
            return False
        turn = abs(angle_diff(bearing(b[0] - v[0], b[1] - v[1]),
                              bearing(v[0] - a[0], v[1] - a[1])))
        return (turn >= self.cfg.pivot_recovery_corner_deg
                and math.dist(st.position, v) <= self.route[self.cursor - 1].radius)

    def _pivot_tick(self, t, st, fixes, wp, dist, dt, cmd):
        pv = self._pivot
        response = pv['response']
        if response.started is not None:
            self._pivot_recovery(t, st, dist, dt, cmd)
            return
        if pv['tap_until'] is not None:
            if t >= pv['tap_until']:
                response.release(t, st)
        elif t >= pv['pause_until']:
            recovery = response.next_tap(t, st)
            gap = abs(angle_diff(st.camera_yaw, st.character_heading)) if st.character_heading is not None else 0.0
            if (recovery and gap > self.cfg.pivot_exit_gap_deg and self._pivot_recovery_allowed(st)
                    and pv['taps'] < self.cfg.pivot_max_taps
                    and t - pv['started'] + self.cfg.pivot_hold_max_s <= self.cfg.pivot_max_s
                    and dist > wp.radius + self.cfg.pivot_hold_travel_m * self.cfg.units):
                response.start(t, st)
                self.events.append(dict(event='pivot_hold_start', at=t, cursor=self.cursor,
                                        taps=pv['taps'], rebounds=response.rebounds,
                                        retained_deg=round(sum(response.retained), 2),
                                        arrow_gap=round(abs(angle_diff(st.camera_yaw, response.before[1])), 1)))
                cmd.hold = True
                return
        super()._pivot_tick(t, st, fixes, wp, dist, dt, cmd)

    def _pivot_recovery(self, t, st, dist, dt, cmd):
        pv = self._pivot
        reason = ('pivot_timeout' if t - pv['started'] >= self.cfg.pivot_max_s
                  else pv['response'].tick(t, st, dt))
        if reason is None:
            cmd.hold = True
            return
        if self._end_pivot_recovery(t, reason):
            # 保持同一次 W；松键或点 S 会重新打断已完成的转向动作。
            self._set(CRUISE, t)
            self._progress = (self._held_total, dist)
            cmd.hold = True

    def _end_pivot_recovery(self, t, reason):
        pv = self._pivot
        reached = reason == 'arrow_aligned'
        self.events.append(dict(event='pivot_end', at=t, cursor=self.cursor, taps=pv['taps'],
                                seconds=round(t - pv['started'], 2), mode='hold_recovery',
                                reached=reached, reason=reason, follow_confirmed=reached,
                                window_seconds=round(t - pv['response'].started, 2),
                                travel_m=round(pv['response'].travel / self.cfg.units, 2)))
        self._pivot = None
        if not reached:
            self._force_brake = self.cfg.brake_enabled
            self._stall(t, reason)
            if self.phase not in (SKIP, FAILED):
                self._begin_stop(t, after=ANCHOR, reason=reason)
        return reached
