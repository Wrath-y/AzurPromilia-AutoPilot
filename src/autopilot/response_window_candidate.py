"""尚未通过全部轨迹门的B动作窗候选，仅离线验证，不在任务分派中使用。"""
from dataclasses import dataclass
import math

from src.autopilot.brain import Brain, BrainConfig, ALIGN, PIVOT, CRUISE, ANCHOR, SKIP, FAILED
from src.autopilot.geometry import angle_diff
from src.autopilot.guidance import pursuit_course, yaw_pixels


@dataclass
class ResponseWindowConfig(BrainConfig):
    pivot_hold_s: float = 0.3
    pivot_max_hold_s: float = 1.2
    pivot_arrow_max_age_s: float = 0.75
    pivot_arrow_max_sigma_deg: float = 12.0
    pivot_max_s: float = 15.0
    pivot_travel_m: float = 45.0


class ResponseWindowBrain(Brain):
    def __init__(self, *args, **kwargs):
        self._pivot_resume_budget = None
        self._pivot_done = False
        super().__init__(*args, **kwargs)

    def resume(self, t, reason):
        if self._pivot is not None:
            self._pivot_resume_budget = (self._pivot['started'], self._pivot['distance'])
        self._pivot = None
        self._pivot_done = False
        super().resume(t, reason)

    def _reset_point(self, t, *, keep_stalls=False):
        self._pivot_resume_budget = None
        self._pivot_done = False
        super()._reset_point(t, keep_stalls=keep_stalls)

    def _align(self, t, st, fixes, wp, dist, dt, cmd):
        a, b = self.leg()
        desired = pursuit_course(self.g, st.position, a, b, 0.0)
        self._course = desired
        if abs(angle_diff(desired, st.camera_yaw)) > self.cfg.align_tolerance_deg:
            cmd.yaw_pixels = yaw_pixels(desired, st.camera_yaw, st.pixels_per_degree,
                                        max_pixels=self.cfg.align_max_pixels, deadband_deg=0.5)
            self._aligned_since = None
            return
        if self._aligned_since is None:
            self._aligned_since = t
        if t - self._aligned_since >= self.cfg.align_settle_s:
            if not self._pivot_done and self._needs_pivot(t, st):
                budget = self._pivot_resume_budget or (t, 0.0)
                self._pivot_resume_budget = None
                self._pivot = dict(started=budget[0], taps=0, tap_until=None, pause_until=t,
                                   distance=budget[1], duration=self.cfg.pivot_hold_s,
                                   before_gap=None, release_arrow=None, resting=[], resting_since=None)
                arrow = self._fresh_arrow(t, st)
                gap = None if arrow is None else abs(angle_diff(st.camera_yaw, arrow[1]))
                self.events.append(dict(event='pivot_start', at=t, cursor=self.cursor,
                                        gap=gap, policy='offline_response_window_candidate'))
                self._set(PIVOT, t)
                return
            self._pivot_done = False
            self._set(CRUISE, t)
            self._progress = (self._held_total, dist)

    def _fresh_arrow(self, t, st):
        values = (getattr(st, 'arrow_captured_at', None), getattr(st, 'arrow_heading', None),
                  getattr(st, 'arrow_sigma', None))
        stamp, heading, sigma = values
        if (any(v is None or not math.isfinite(v) for v in values)
                or not 0.0 <= t - stamp <= self.cfg.pivot_arrow_max_age_s
                or not 0.0 < sigma <= self.cfg.pivot_arrow_max_sigma_deg):
            return None
        return stamp, heading

    def _needs_pivot(self, t, st):
        if not self.cfg.pivot_enabled:
            return False
        arrow = self._fresh_arrow(t, st)
        if arrow is None:
            return True
        gap = abs(angle_diff(st.camera_yaw, arrow[1]))
        return gap > self.cfg.pivot_exit_gap_deg and gap / max(st.turn_rate, 1.0) >= self.cfg.pivot_min_turn_s

    def _pivot_tick(self, t, st, fixes, wp, dist, dt, cmd):
        pv = self._pivot
        if pv is None:
            self._set(ALIGN, t)
            return
        if st.holding:
            pv['distance'] += max(st.speed, self.cfg.cruise_speed * 1.15) * dt
        reason = ('pivot_distance_limit' if pv['distance'] >= self.cfg.pivot_travel_m * self.cfg.units else
                  'pivot_follow_timeout' if t - pv['started'] >= self.cfg.pivot_max_s else None)
        if reason is not None:
            self.events.append(dict(event='pivot_end', at=t, cursor=self.cursor, reached=False,
                                    reason=reason, seconds=t - pv['started']))
            self._pivot = None
            self._stall(t, reason)
            if self.phase not in (SKIP, FAILED):
                self._begin_stop(t, after=ANCHOR, reason=reason)
            return
        arrow = self._fresh_arrow(t, st)
        if pv['tap_until'] is not None:
            if t < pv['tap_until']:
                cmd.hold = True
                return
            pv.update(tap_until=None, pause_until=None, resting=[], resting_since=None,
                      release_arrow=None if arrow is None else arrow[1])
            self._force_brake = self.cfg.brake_enabled
            return
        if pv['pause_until'] is None:
            pv['pause_until'] = t + self.cfg.pivot_pause_s
        if t < pv['pause_until'] or arrow is None or arrow[0] < pv['pause_until']:
            return
        if pv['taps']:
            if st.holding or st.speed > self.cfg.stop_speed_m * self.cfg.units:
                pv['resting'], pv['resting_since'] = [], None
                return
            if pv['resting_since'] is None:
                pv['resting_since'] = t
            rows = pv['resting']
            rows[:] = [r for r in rows if 0.0 <= t - r[0] <= self.cfg.pivot_arrow_max_age_s
                       and r[0] >= pv['resting_since']]
            if arrow[0] >= pv['resting_since'] and (not rows or arrow[0] > rows[-1][0]):
                rows.append(arrow)
            rows[:] = rows[-4:]
            if (len(rows) < 2 or rows[-1][0] - rows[0][0] < 0.15
                    or max(abs(angle_diff(a[1], b[1])) for a in rows for b in rows) > 8.0):
                return
        gap = abs(angle_diff(st.camera_yaw, arrow[1]))
        if gap <= self.cfg.pivot_exit_gap_deg:
            self.events.append(dict(event='pivot_departure_ready', at=t, cursor=self.cursor, gap=gap,
                                    seconds=t - pv['started'], windows=pv['taps'],
                                    evidence='fresh_arrow_after_brake', follow_confirmed=False))
            self._pivot = None
            self._pivot_done = True
            self._set(ALIGN, t)
            self._aligned_since = t - self.cfg.align_settle_s
            return
        before, released = pv['before_gap'], pv['release_arrow']
        retained = None if before is None else before - gap
        rebound = None if released is None else abs(angle_diff(arrow[1], released))
        if before is not None and (retained < 3.0 or rebound is None or rebound > 8.0):
            pv['duration'] = min(self.cfg.pivot_max_hold_s, max(0.6, pv['duration'] * 2.0))
        if before is not None:
            self.events.append(dict(event='pivot_response', at=t, cursor=self.cursor,
                                    retained_deg=retained, rebound_deg=rebound, next_hold_s=pv['duration']))
        pv['before_gap'] = gap
        pv['taps'] += 1
        pv['tap_until'] = t + pv['duration']
        self.events.append(dict(event='pivot_window', at=t, cursor=self.cursor,
                                window=pv['taps'], requested_seconds=pv['duration'], gap=gap))
        cmd.hold = True
