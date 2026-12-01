"""短按回摆证据与连续转身窗口；只消费测量，不发送输入。"""

import math

from .geometry import angle_diff


def fresh_arrow(t, st, cfg):
    values = (getattr(st, 'arrow_captured_at', None), getattr(st, 'arrow_heading', None),
              getattr(st, 'arrow_sigma', None))
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        return None
    stamp, heading, sigma = values
    if not (0.0 <= t - stamp <= cfg.pivot_arrow_max_age_s
            and 0.0 < sigma <= cfg.pivot_arrow_max_sigma_deg):
        return None
    return stamp, heading


class PivotResponse:
    def __init__(self, cfg, initial_gap):
        self.cfg = cfg
        self.initial_gap = initial_gap
        self.before = self.released = None
        self.tap_at = self.release_at = None
        self.camera = None
        self.rebounds = 0
        self.retained = []
        self.started = None
        self.origin = None
        self.travel = 0.0
        self.rows = []
        self.seen_holding = False

    def release(self, t, st):
        arrow = fresh_arrow(t, st, self.cfg)
        self.released = arrow if arrow and self.tap_at is not None and arrow[0] > self.tap_at else None
        self.release_at = t

    def next_tap(self, t, st):
        arrow = fresh_arrow(t, st, self.cfg)
        bad, retained = False, 0.0
        if (self.before and self.released and arrow and self.release_at is not None
                and arrow[0] >= self.release_at + 0.1
                and abs(angle_diff(st.camera_yaw, self.camera)) <= 3.0):
            before = angle_diff(self.camera, self.before[1])
            released = angle_diff(self.camera, self.released[1])
            after = angle_diff(self.camera, arrow[1])
            # 跨过目标的过冲或换向不是松键回摆；三次测量须在目标的同一侧。
            if before * released > 0.0 and released * after > 0.0:
                progress = abs(before) - abs(released)
                rebound = abs(after) - abs(released)
                retained = abs(before) - abs(after)
                bad = (progress >= self.cfg.pivot_rebound_deg
                       and rebound >= self.cfg.pivot_rebound_deg
                       and retained <= self.cfg.pivot_rebound_deg
                       and abs(after) > self.cfg.pivot_exit_gap_deg)
        self.rebounds = self.rebounds + 1 if bad else 0
        self.retained = (self.retained + [retained])[-2:] if bad else []
        self.before, self.camera, self.tap_at = arrow, st.camera_yaw, t
        self.released = self.release_at = None
        return (self.initial_gap >= self.cfg.pivot_recovery_gap_deg and self.rebounds >= 2
                and sum(self.retained) <= self.cfg.pivot_recovery_progress_deg)

    def start(self, t, st):
        self.started, self.origin = t, st.position
        self.camera = st.camera_yaw
        self.rows = []
        self.travel = 0.0
        self.seen_holding = False

    def tick(self, t, st, dt):
        if st.holding:
            self.seen_holding = True
            self.travel += max(0.0, st.speed) * dt
        elif self.seen_holding:
            return 'hold_interrupted'
        if max(self.travel, math.dist(st.position, self.origin)) >= self.cfg.pivot_hold_travel_m * self.cfg.units:
            return 'hold_distance_limit'
        if t - self.started >= self.cfg.pivot_hold_max_s:
            return 'hold_timeout'
        arrow = fresh_arrow(t, st, self.cfg)
        if arrow is None:
            return 'hold_arrow_stale' if t - self.started >= self.cfg.pivot_arrow_max_age_s else None
        if not st.holding:
            return None
        held_at = t - st.hold_seconds
        self.rows[:] = [r for r in self.rows if t - r[0] <= self.cfg.pivot_arrow_max_age_s
                        and r[0] >= max(self.started, held_at) + 0.2]
        if (arrow[0] >= max(self.started, held_at) + 0.2
                and (not self.rows or arrow[0] > self.rows[-1][0])):
            self.rows.append(arrow)
        if (arrow[0] - held_at < self.cfg.pivot_hold_min_s or len(self.rows) < 3
                or self.rows[-1][0] - self.rows[0][0] < 0.25):
            return None
        if all(abs(angle_diff(self.camera, r[1])) <= self.cfg.pivot_exit_gap_deg for r in self.rows):
            return 'arrow_aligned'
        return None
