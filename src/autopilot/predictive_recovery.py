"""显式试用的响应驱动转弯与预测偏航恢复；只决策，不发送输入。"""
import math
from collections import deque
from dataclasses import dataclass

from .brain import ALIGN, ANCHOR, CRUISE, FAILED, PIVOT, SKIP, Brain, BrainConfig
from .geometry import angle_diff, bearing
from .guidance import cross_track, project, pursuit_course, yaw_pixels


@dataclass
class PredictiveRecoveryConfig(BrainConfig):
    response_path_enabled: bool = False
    path_corner_deg: float = 135.
    path_gap_deg: float = 60.
    arrow_max_age_s: float = .4
    arrow_max_sigma_deg: float = 12.
    observation_max_age_s: float = 1.5
    response_evidence_age_s: float = 180.
    response_releases: int = 2
    path_timeout_s: float = 6.
    path_corridor_m: float = 12.
    deviation_m: float = 6.
    deviation_hard_m: float = 10.
    deviation_growth_m: float = .5
    prediction_seconds: float = 1.
    local_recovery_enabled: bool = True
    monitor_all_legs: bool = False
    recovery_join_timeout_s: float = 10.


def fresh_arrow(t, st, cfg):
    values = (st.arrow_captured_at, st.arrow_heading, st.arrow_sigma)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in values):
        return None
    stamp, heading, sigma = values
    if 0 <= t-stamp <= cfg.arrow_max_age_s and 0 < sigma <= cfg.arrow_max_sigma_deg:
        return stamp, heading, sigma
    return None


class PredictiveRecoveryBrain(Brain):
    def __init__(self, *args, **kwargs):
        self._response_history = []
        self._release_window = None
        self._response_policy = False
        self._entry_cursor = None
        self._arrow_history = deque(maxlen=48)
        self._motion_epoch = None
        self._motion_pressed_at = None
        self._motion_ended_at = None
        self._epoch_context = None
        self._evidence_generation = 0
        self._last_release_epoch = -1
        self._fix_epoch_at = kwargs.get('now', 0.)
        super().__init__(*args, **kwargs)

    def _reset_point(self, t, *, keep_stalls=False):
        self._path = None
        self._recovery = None
        self._managed_cursor = None
        self._capture_rows = []
        if not keep_stalls:
            self._path_attempted = False
            self._recovery_attempted = False
            self._recovery_retired = False
        super()._reset_point(t, keep_stalls=keep_stalls)

    def _clear_response(self):
        self._response_history.clear()
        self._release_window = None
        self._response_policy = False
        self._entry_cursor = None
        self._arrow_history.clear()
        self._evidence_generation += 1
        self._motion_epoch = self._motion_pressed_at = self._motion_ended_at = None
        self._epoch_context = None

    def observe_motion(self, *, epoch, pressed_at, ended_at=None, released_at=None,
                       release_confirmed=False, interrupted=False):
        """仅接受控制器回执；时刻已由runner从monotonic转换到perf_counter。"""
        if (type(epoch) is not int or epoch < 0 or isinstance(pressed_at, bool)
                or not isinstance(pressed_at, (int, float)) or not math.isfinite(pressed_at)
                or pressed_at < self._fix_epoch_at):
            return
        if interrupted:
            self._clear_response()
            return
        if self._motion_epoch is not None and epoch < self._motion_epoch:
            return
        if epoch != self._motion_epoch:
            self._motion_epoch, self._motion_pressed_at = epoch, float(pressed_at)
            self._motion_ended_at = None
            self._release_window = None
            self._epoch_context = (self.cursor, self._evidence_generation)
        if ended_at is None:
            return
        if (not isinstance(ended_at, (int, float)) or not math.isfinite(ended_at)
                or ended_at < pressed_at):
            return
        self._motion_ended_at = float(ended_at)
        if (not release_confirmed or not isinstance(released_at, (int, float))
                or not math.isfinite(released_at) or released_at < ended_at
                or epoch <= self._last_release_epoch):
            return
        self._last_release_epoch = epoch
        if self._epoch_context != (self.cursor, self._evidence_generation):
            return
        rows = [row for row in self._arrow_history
                if row['cursor'] == self.cursor and row['generation'] == self._evidence_generation
                and pressed_at <= row['arrow'][0] <= ended_at and ended_at-row['arrow'][0] <= .2]
        if not rows:
            return
        before = rows[-1]
        self._release_window = dict(released=float(released_at), epoch=epoch, cursor=self.cursor,
                                   camera=before['camera'], before=before['arrow'])

    def safety_target(self):
        """恢复截获点交给runner验证，不把局部几何计算当边界许可。"""
        return None if self._recovery is None else self._recovery['aim']

    def _record_arrow(self, t, st):
        arrow = fresh_arrow(t, st, self.cfg)
        if arrow is not None and (not self._arrow_history or arrow[0] > self._arrow_history[-1]['arrow'][0]):
            self._arrow_history.append(dict(arrow=arrow, camera=st.camera_yaw, cursor=self.cursor,
                                            generation=self._evidence_generation))

    def _observe_response(self, t, st):
        self._response_history[:] = [row for row in self._response_history
                                     if 0 <= t-row['at'] <= self.cfg.response_evidence_age_s]
        self._response_policy = len(self._response_history) >= self.cfg.response_releases
        window = self._release_window
        arrow = fresh_arrow(t, st, self.cfg)
        if window is None:
            return
        if (st.holding or window['cursor'] != self.cursor or t-window['released'] > .8
                or abs(angle_diff(st.camera_yaw, window['camera'])) > 3.):
            self._release_window = None
            return
        if arrow is None or arrow[0] < window['released'] + .1:
            return
        before = window['before']
        g0 = angle_diff(window['camera'], before[1])
        g1 = angle_diff(window['camera'], arrow[1])
        rebound = abs(g1)-abs(g0)
        uncertainty = 3.*math.hypot(before[2], arrow[2])
        if g0*g1 > 0 and rebound > max(6., uncertainty):
            row = dict(at=t, cursor=self.cursor, release_at=window['released'], epoch=window['epoch'],
                       before_at=before[0], after_at=arrow[0], rebound=rebound)
            self._response_history.append(row)
            self._response_history[:] = self._response_history[-4:]
            self._response_policy = len(self._response_history) >= self.cfg.response_releases
            self.events.append(dict(event='response_release_evidence', **row))
            self._release_window = None

    def _hairpin(self, cursor):
        if not 1 <= cursor < len(self.route)-1:
            return False
        a, v, b = (self.route[i].xy for i in (cursor-1, cursor, cursor+1))
        if min(math.dist(a, v), math.dist(v, b)) < 1e-6:
            return False
        turn = abs(angle_diff(bearing(b[0]-v[0], b[1]-v[1]), bearing(v[0]-a[0], v[1]-a[1])))
        return turn >= self.cfg.path_corner_deg

    def _geometry(self, position):
        a, b = self.route[self.cursor-1].xy, self.route[self.cursor].xy
        length = math.dist(a, b)
        u = ((b[0]-a[0])/length, (b[1]-a[1])/length)
        d = (position[0]-a[0], position[1]-a[1])
        return dict(a=a, b=b, u=u, heading=bearing(*u),
                    cross=-d[0]*u[1]+d[1]*u[0], along=d[0]*u[0]+d[1]*u[1], length=length)

    def _corridor(self, position):
        a, b = self.route[self.cursor-1].xy, self.route[self.cursor].xy
        value = cross_track(position, a, b)
        if self.cursor >= 2:
            value = min(value, cross_track(position, self.route[self.cursor-2].xy, a))
        return value/self.cfg.units

    def _fresh_fixes(self, t, fixes, *, since=None):
        cutoff = max(self._cursor_at, self._fix_epoch_at, since if since is not None else -math.inf)
        rows = {row['captured_at']: row for row in fixes
                if row['source'] == 'sift' and 0 <= t-row['captured_at'] <= self.cfg.observation_max_age_s
                and row['captured_at'] >= cutoff}
        return [rows[stamp] for stamp in sorted(rows)]

    def _prediction(self, t, st):
        arrow = fresh_arrow(t, st, self.cfg)
        if arrow is None:
            return None
        desired = pursuit_course(self.g, st.position, *self.leg(), st.speed)
        # 预测是条件分支而非独立真值：保持当前方向，与按当前名义转速响应。
        peaks, endpoints = [], []
        for response in (False, True):
            x, y = st.position
            heading = arrow[1]
            peak = self._corridor((x, y))
            dt = self.cfg.prediction_seconds/10.
            for step in range(10):
                if response and (step+1)*dt >= self.g.latency_s:
                    gap = angle_diff(desired, heading)
                    heading += max(-st.turn_rate*dt, min(st.turn_rate*dt, gap))
                x += max(0., st.speed)*math.cos(math.radians(heading))*dt
                y += max(0., st.speed)*math.sin(math.radians(heading))*dt
                peak = max(peak, self._corridor((x, y)))
            peaks.append(peak)
            endpoints.append((x, y))
        return dict(no_response_peak_m=peaks[0], nominal_peak_m=peaks[1],
                    endpoints=endpoints, horizon_s=self.cfg.prediction_seconds)

    def _deviating(self, t, st, fixes):
        if (not self.cfg.local_recovery_enabled or self._recovery_retired
                or not (self._managed_cursor == self.cursor or self.cfg.monitor_all_legs)
                or self.cursor < 1 or math.dist(self.route[self.cursor-1].xy, self.route[self.cursor].xy) < 1e-6
                or self._recovery is not None or self._switched or not st.holding):
            return None
        rows = self._fresh_fixes(t, fixes)
        if len(rows) < 2 or rows[-1]['captured_at']-rows[-2]['captured_at'] < self.cfg.arrival_min_span:
            return None
        old, new = rows[-2:]
        if self._path is None:
            geometry = self._geometry(st.position)
            vertex_margin = max(25.*self.cfg.units,
                                st.speed*self.g.latency_s+2.*st.position_sigma)
            for point in (st.position, old['position'], new['position']):
                if min(math.dist(point, geometry['a']), math.dist(point, geometry['b'])) <= vertex_margin:
                    return None
        e0, e1 = self._corridor(old['position']), self._corridor(new['position'])
        measurement_margin = 2.*max(old['sigma'], new['sigma'])/self.cfg.units
        if min(e0, e1) < max(self.cfg.deviation_m, measurement_margin):
            return None
        predicted = self._prediction(t, st)
        if predicted is None:
            return None
        growing = e1 >= e0+self.cfg.deviation_growth_m
        hard = min(e0, e1) >= self.cfg.deviation_hard_m
        if hard or (growing and predicted['nominal_peak_m'] >= e1+self.cfg.deviation_growth_m):
            return dict(first_at=old['captured_at'], last_at=new['captured_at'],
                        before_m=e0, measured_m=e1, prediction=predicted)
        return None

    def _recover(self, t, reason, evidence=None):
        if self._recovery_attempted or not self.cfg.local_recovery_enabled:
            self._abort(t, reason)
            return
        self._recovery_attempted = True
        self._path = None
        self._capture_rows.clear()
        self._recovery = dict(started=t, stage='stopping', aim=None, joined_at=None)
        self._force_brake = True
        self.events.append(dict(event='path_recovery_stop', at=t, cursor=self.cursor,
                                reason=reason, evidence=evidence))
        self._begin_stop(t, after=ALIGN, reason='path_recovery')

    def _abort(self, t, reason):
        self.events.append(dict(event='path_abort', at=t, cursor=self.cursor, reason=reason))
        self._path = self._recovery = None
        self._managed_cursor = None
        self._recovery_retired = True
        self._force_brake = True
        self._stall(t, reason)
        if self.phase not in (SKIP, FAILED):
            self._begin_stop(t, after=ANCHOR, reason=reason)

    def _align(self, t, st, fixes, wp, dist, dt, cmd):
        recovery = self._recovery
        if recovery is not None:
            if t-recovery['started'] >= self.cfg.stop_timeout_s+self.cfg.pivot_max_s:
                self._abort(t, 'recovery_alignment_timeout')
                return
            if st.holding or st.speed > self.cfg.stop_speed_m*self.cfg.units:
                self._aligned_since = None
                if t-recovery['started'] >= self.cfg.stop_timeout_s:
                    self._abort(t, 'recovery_not_stationary')
                return
            arrow = fresh_arrow(t, st, self.cfg)
            if arrow is None or not self._fresh_fixes(t, fixes, since=recovery['started']):
                if t-recovery['started'] > self.cfg.stop_timeout_s+self.cfg.stopped_wait_s:
                    self._abort(t, 'recovery_observation_unavailable')
                return
            if recovery['aim'] is None:
                geometry = self._geometry(st.position)
                fraction, q, length = project(st.position, geometry['a'], geometry['b'])
                advance = max(self.g.lookahead_min_m*self.cfg.units,
                              min(self.g.lookahead_max_m*self.cfg.units, abs(geometry['cross'])))
                along = min(length, fraction*length+advance)
                recovery['aim'] = (geometry['a'][0]+along*geometry['u'][0],
                                   geometry['a'][1]+along*geometry['u'][1])
                recovery['stage'] = 'align'
                self.events.append(dict(event='path_recovery_aim', at=t, cursor=self.cursor,
                                        position=st.position, aim=recovery['aim']))
            aim = recovery['aim']
            desired = bearing(aim[0]-st.position[0], aim[1]-st.position[1])
            if abs(angle_diff(desired, st.camera_yaw)) > self.cfg.align_tolerance_deg:
                cmd.yaw_pixels = yaw_pixels(desired, st.camera_yaw, st.pixels_per_degree,
                                            max_pixels=self.cfg.align_max_pixels, deadband_deg=.5)
                self._aligned_since = None
                return
            if self._aligned_since is None:
                self._aligned_since = t
            if t-self._aligned_since >= self.cfg.align_settle_s:
                recovery['stage'], recovery['joined_at'] = 'join', t
                recovery['initial_error_m'] = self._corridor(st.position)
                self._course = desired
                self._plan = None
                self._plan_latched = self._switched = False
                self._set(CRUISE, t)
                self._progress = (self._held_total, dist)
                self.events.append(dict(event='path_recovery_launch', at=t, cursor=self.cursor,
                                        raw=arrow[1], camera=st.camera_yaw))
            return
        eligible = (self.cfg.response_path_enabled and self._response_policy and not self._path_attempted
                    and self.cursor >= 2 and self._entry_cursor == self.cursor-1
                    and self._hairpin(self.cursor-1) and self.passed
                    and self.passed[-1]['cursor'] == self.cursor-1 and self.passed[-1]['kind'] != 'skipped'
                    and not st.holding and st.speed <= self.cfg.stop_speed_m*self.cfg.units
                    and math.dist(st.position, self.route[self.cursor-1].xy) <= self.route[self.cursor-1].radius)
        super()._align(t, st, fixes, wp, dist, dt, cmd)
        arrow = fresh_arrow(t, st, self.cfg)
        if (eligible and self.phase == PIVOT and arrow is not None
                and abs(angle_diff(st.camera_yaw, arrow[1])) >= self.cfg.path_gap_deg
                and dist > wp.radius+12.*self.cfg.units):
            self._path_attempted = True
            self._managed_cursor = self.cursor
            self._path = dict(started=t, held_at=None)
            self._pivot = None
            self._set(CRUISE, t)
            self._progress = (self._held_total, dist)
            self.events.append(dict(event='response_path_enter', at=t, cursor=self.cursor,
                                    evidence=list(self._response_history), prediction=self._prediction(t, st)))

    def _captured(self, t, st, fixes, since):
        arrow = fresh_arrow(t, st, self.cfg)
        if arrow is None or not st.holding:
            return False
        geometry = self._geometry(st.position)
        if self._motion_pressed_at is None or self._motion_ended_at is not None:
            return False
        self._capture_rows[:] = [row for row in self._capture_rows if 0 <= t-row[0] <= self.cfg.arrow_max_age_s]
        if arrow[0] >= max(since, self._motion_pressed_at)+.6 and (not self._capture_rows or arrow[0] > self._capture_rows[-1][0]):
            self._capture_rows.append((arrow[0], angle_diff(arrow[1], geometry['heading'])))
        recent = self._fresh_fixes(t, fixes, since=since)
        if len(recent) < 2:
            return False
        a, b = geometry['a'], geometry['b']
        distances = [cross_track(row['position'], a, b) for row in recent[-2:]]
        margin = min(self.cfg.deviation_m*self.cfg.units,
                     max(2.*self.cfg.units, 2.*max(row['sigma'] for row in recent[-2:])))
        # 这里只交回原巡航，不作航点到达证明；允许定位噪声内的贴线变化。
        return (len(self._capture_rows) >= 3 and self._capture_rows[-1][0]-self._capture_rows[0][0] >= .25
                and all(abs(row[1]) <= self.cfg.pivot_exit_gap_deg for row in self._capture_rows)
                and recent[-1]['captured_at']-recent[-2]['captured_at'] >= self.cfg.arrival_min_span
                and max(distances) <= margin
                and distances[-1] <= distances[0]+max(row['sigma'] for row in recent[-2:]))

    def _cruise(self, t, st, fixes, wp, dist, dt, cmd):
        if self.cfg.monitor_all_legs and self._managed_cursor is None:
            evidence = self._deviating(t, st, fixes)
            if evidence is not None:
                self._managed_cursor = self.cursor
                self._recover(t, 'measured_growing_deviation', evidence)
                return
        if self._managed_cursor == self.cursor:
            evidence = self._deviating(t, st, fixes)
            if evidence is not None:
                self._recover(t, 'measured_growing_deviation', evidence)
                return
            path, recovery = self._path, self._recovery
            active = path is not None or recovery is not None
            if active:
                held_at = path['held_at'] if path else recovery.get('held_at')
                if st.holding:
                    if self._motion_pressed_at is None or self._motion_ended_at is not None:
                        self._abort(t, 'path_motion_unconfirmed')
                        return
                    if path is not None and held_at is None:
                        path['held_at'] = self._motion_pressed_at
                    elif recovery is not None and held_at is None:
                        recovery['held_at'] = self._motion_pressed_at
                elif held_at is not None:
                    self._abort(t, 'path_hold_interrupted')
                    return
                if fresh_arrow(t, st, self.cfg) is None or not self._fresh_fixes(t, fixes):
                    self._abort(t, 'path_observation_unavailable')
                    return
                limit = (self.cfg.path_corridor_m if recovery is None else
                         max(self.cfg.path_corridor_m, recovery['initial_error_m']+3.))
                if self._corridor(st.position) > limit:
                    if recovery is None:
                        self._recover(t, 'path_corridor_limit')
                    else:
                        self._abort(t, 'recovery_corridor_limit')
                    return
                started = path['started'] if path else recovery['joined_at']
                if self._captured(t, st, fixes, started):
                    self.events.append(dict(event='path_captured', at=t, cursor=self.cursor,
                                            recovery=recovery is not None, seconds=t-started))
                    self._path = self._recovery = None
                elif t-started >= (self.cfg.path_timeout_s if path else self.cfg.recovery_join_timeout_s):
                    self._recover(t, 'path_capture_timeout')
                    return
            super()._cruise(t, st, fixes, wp, dist, dt, cmd)
            return
        if (self.cfg.response_path_enabled and self._response_policy and self._hairpin(self.cursor)
                and not (wp.final or wp.must_reach or wp.has_action) and not self._stalls.get(self.cursor)
                and st.last_fix_at is not None and 0 <= t-st.last_fix_at <= self.cfg.observation_max_age_s
                and dist+2.*st.position_sigma <= wp.radius):
            self._entry_cursor = self.cursor
            self.events.append(dict(event='response_path_entry_stop', at=t, cursor=self.cursor,
                                    distance_m=dist/self.cfg.units))
            self._begin_stop(t, after='arrive', reason='response_path_entry')
            return
        super()._cruise(t, st, fixes, wp, dist, dt, cmd)

    def _begin_stop(self, t, *, after, reason):
        if reason != 'path_recovery' and (self._path is not None or self._recovery is not None):
            self.events.append(dict(event='path_handoff', at=t, cursor=self.cursor, reason=reason))
            self._path = self._recovery = None
            self._managed_cursor = None
            self._recovery_retired = True
            self._capture_rows.clear()
        super()._begin_stop(t, after=after, reason=reason)

    def _stopped(self, t, st, fixes, wp, dist, dt, cmd):
        if self._recovery is not None and self._recovery['stage'] == 'stopping':
            if st.holding or st.speed > self.cfg.stop_speed_m*self.cfg.units:
                if t-self._recovery['started'] > self.cfg.stop_timeout_s:
                    self._abort(t, 'recovery_stop_unconfirmed')
                return
        super()._stopped(t, st, fixes, wp, dist, dt, cmd)

    def _steer(self, t, st, cmd, dt, *, reset):
        super()._steer(t, st, cmd, dt, reset=reset)
        if self._recovery is not None and self._recovery['stage'] == 'join' and not self._switched:
            # 起步前冻结截获点；接近后恢复原前视，避免追着当前位置横向来回换目标。
            aim = self._recovery['aim']
            if math.dist(st.position, aim) > self.g.lookahead_min_m*self.cfg.units:
                desired = bearing(aim[0]-st.position[0], aim[1]-st.position[1])
                self._course = desired
                cmd.yaw_pixels = yaw_pixels(desired, st.camera_yaw, st.pixels_per_degree,
                                            max_pixels=self.cfg.cruise_max_pixels,
                                            deadband_deg=self.cfg.cruise_deadband_deg)

    def tick(self, t, st, fixes):
        self._record_arrow(t, st)
        self._observe_response(t, st)
        if self._managed_cursor == self.cursor and self._lost(t, st):
            self._abort(t, 'lost')
        return super().tick(t, st, fixes)

    def on_anchor(self, t, *args, **kwargs):
        self._clear_response()
        self._fix_epoch_at = t
        super().on_anchor(t, *args, **kwargs)

    def resume(self, t, reason):
        self._clear_response()
        self._fix_epoch_at = t
        self._path = self._recovery = None
        self._managed_cursor = None
        self._recovery_retired = True
        super().resume(t, reason)

    def interrupt(self, t, reason, *, skip=False):
        self._clear_response()
        self._fix_epoch_at = t
        self._path = self._recovery = None
        self._managed_cursor = None
        self._recovery_retired = True
        super().interrupt(t, reason, skip=skip)
