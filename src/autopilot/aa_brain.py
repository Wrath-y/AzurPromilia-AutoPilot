"""AA有界连续转身：小步转镜头，持W内确认方向，不用S反复打断跟随。"""
from __future__ import annotations

from collections import deque
import math

from src.map.patrol_recovery import FailureCode

from .aa_continuity import (recorded_lookahead, shape_corner, shape_proof, shape_window,
                            straight_heading, verified_corner)
from .brain import ALIGN, CRUISE, FAILED, PIVOT, Brain, Command
from .camera_course import aa_stationary_evidence
from .geometry import angle_diff, bearing
from .guidance import pursuit_course, yaw_pixels


class AABrain(Brain):
    ARROW_MAX_AGE = 1.4
    ALIGN_BURST_DEGREES = 90.
    STATIONARY_ALIGN_BURST_DEGREES = 180.
    PIVOT_DISTANCE_M = 38.
    RECONFIRM_MAX_S = 2.5
    RECOVERY_MAX_S = 9.  # 停键＋唯一一次取证重试的墙钟硬上限，不随resume/phase重置。
    STOP_DRIFT_M = 6.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._alignment_deadline = None
        self._alignment_cursor = self.cursor
        self._alignment_origin = None
        self._yaw_burst = 0.
        self._align_turn_dir = None
        self._turn_arrows = deque(maxlen=16)
        self._reconfirm = None
        self._recovery_deadline = None
        self._retry_used = False
        self._recovery_arrows = deque(maxlen=16)
        self._post_altitude = None
        self._after_position_reanchor = False
        self._current_frame_arrow_ok = None
        self._control_frame_missing = False

    # 每步由 runner 注入当前代次的移动动作；没有准入证据时仍可制导，但不能通过。
    transit_cursor = transit_stamp = None

    _shape = _shape_state = _shape_cursor = None

    def _cruise(self, t, st, fixes, wp, dist, dt, cmd):
        self._shape_state = st
        self._shape = shape_window(self, self.cursor, st, st.speed)
        # 准入是逐帧的：不能继承旧帧的净空、箭头或落在短腿上的停车决定。
        if self._plan is not None:
            corridor = self._plan.reason == 'recorded_shape_corridor'
            if ((self._shape is None and corridor) or (not corridor and
                    shape_corner(self._plan, self._shape, wp, self.g) is not self._plan)):
                self._plan_latched = False
        return super()._cruise(t, st, fixes, wp, dist, dt, cmd)

    def _transit_plan(self, wp, plan):
        if self.transit_cursor == self.cursor:
            return verified_corner(plan, wp, self.g.units)
        adjusted = shape_corner(plan, self._shape, wp, self.g)
        if adjusted is not plan:
            self._shape_cursor = self.cursor
        return adjusted

    def _stationary_action(self, wp):
        return wp.has_action and self.transit_cursor != self.cursor

    def _transit_proof(self, t, wp, fixes):
        if wp.has_action:
            return self.transit_stamp if self.transit_cursor == self.cursor else None
        if self._shape_cursor == self.cursor:
            # 已用弯道制导的点，临时失去走廊不能退为较弱的移动过点证明；仍可依原规则停车核验。
            if self._shape is None or self._plan.reason != 'recorded_shape_corridor':
                return None
            return shape_proof(self._shape, wp, self._shape_state, fixes, self._cursor_at, self.cfg)
        return super()._transit_proof(t, wp, fixes)

    def _pass(self, t, kind, source, captured_at):
        super()._pass(t, kind, source, captured_at)
        if self.phase == CRUISE and self._shape_cursor == self.cursor and self._shape is not None:
            self.passed[-1]['arrival_evidence'] = 'native_sift_ordered_cross_section'
            self.events[-1].update(arrival_evidence=self.passed[-1]['arrival_evidence'], captured_at=captured_at)

    recorded_context = None
    recorded_clear = None
    recorded_speed = None

    def safety_target(self):
        return None  # 扇区安全检测与航段余量分开检查。

    def _planning_speed(self, st):
        if self.recorded_speed is not None:
            return max(st.speed, self.recorded_speed*1.15)
        return super()._planning_speed(st)

    def _recorded_incoming(self, a, wp, st):
        i = self.cursor
        if not self._recorded_clear_at(st) or i < 2 or i in self._leg_start or not wp.has_action or wp.must_reach or wp.final:
            return a
        _, entries = self.recorded_context
        prev = self.route[i-1]
        if (prev.has_action or prev.must_reach or prev.final or math.dist(a, wp.xy) > .5*wp.radius
                or any(e.get('recording_gap_before') or e.get('ground_arrival') for e in entries[i-1:i+2])):
            return a
        # 点已由原判据通过，但实际机位可能仍在它前面。只沿两条共线实录段投影，不无限延长。
        origin = self.leg(i-1)[0]
        c = self.route[i+1].xy
        if min(math.dist(origin,a),math.dist(a,wp.xy),math.dist(wp.xy,c)) <= self.g.units:
            return a
        h = bearing(wp.x-a[0], wp.y-a[1])
        if (abs(angle_diff(bearing(a[0]-origin[0],a[1]-origin[1]), h)) > 3.
                or abs(angle_diff(bearing(c[0]-wp.x,c[1]-wp.y), h)) > self.g.straight_turn_deg
                or straight_heading(st, origin, wp.xy, self.g.units) is None):
            return a
        return origin

    def _remaining(self, st, a, b, dist):
        a = self._recorded_incoming(a, self.target, st)
        return super()._remaining(st, a, b, dist)

    def _recorded_clear_at(self, st):
        return self.recorded_context is not None and self.recorded_clear == st.t

    def _pursuit(self, st, i, speed):
        wp = self.route[i]
        if (self._recorded_clear_at(st) and i == self.cursor and not self._switched and self.cfg.arc_enabled
                and not (wp.final or wp.must_reach) and self._recovery_deadline is None):
            controller, entries = self.recorded_context
            a = self.leg(i)[0]
            extended = self._recorded_incoming(a, wp, st)
            if extended != a:
                # 尚未确认动作到达时不要提前拉向出段，避免连续小鼠移破坏稳态认证。
                return pursuit_course(self.g, st.position, extended, wp.xy, speed)
            # _advance 会在同一 tick 改游标；不能把刚通过的窗口/证据借给新点。
            window = (self._shape if st is self._shape_state and self._plan is not None
                      else shape_window(self, i, st, speed))
            if window is not None and (self._plan is None or self._plan.reason == 'recorded_shape_corridor'):
                return window.course
            following = []
            for j in range(i+1, min(i+3, len(entries))):
                if any(e.get('ground_arrival') or e.get('recording_gap_before') for e in entries[i:j+1]):
                    break
                if self.route[j].must_reach or self.route[j].final:
                    break
                following.append(self.route[j])
            # 仅镜头看向后继段，current/next 的动作仍须分别按原刹停线及实际到点执行。
            if following and not wp.has_action:
                angle = recorded_lookahead(st, [a, wp, *following], speed=speed,
                                           guidance=self.g, controller=controller)
                if angle is not None:
                    return angle
        return super()._pursuit(st, i, speed)

    def on_action_done(self, t):
        self._align_turn_dir = None
        super().on_action_done(t)
        if self.target is not None:
            self._post_altitude = (self.cursor, t)

    def tick(self, t, st, fixes):
        # 恢复态先于基准lost/arrival处理：不能借重锚或resume绕过恢复硬期限。
        if self._recovery_deadline is not None and self.phase != FAILED:
            cmd = self._recovery_tick(t, st, fixes)
            if cmd is not None:
                self._last_t = t
                return self._finish(st, cmd)
        return super().tick(t, st, fixes)

    def _fail_alignment(self, t, st, cmd, reason, *, code=None, diagnostics=None):
        self._pivot = None
        self._pivot_done = False
        self._force_brake = bool(self.cfg.brake_enabled and st.holding)
        self.fail_reason = reason
        self.events.append(dict(event='aa_pivot_recovery_failed', at=t, cursor=self.cursor,
                                reason=reason, code=code, diagnostics=diagnostics))
        self._set(FAILED, t)
        cmd.hold, cmd.yaw_pixels = False, 0
        cmd.request, cmd.reason = 'fail', reason

    def _recovery_tick(self, t, st, fixes):
        cmd = Command()
        recovery = self._reconfirm
        if recovery is None:
            if t >= self._recovery_deadline:
                self._fail_alignment(t, st, cmd, '连续转身重确认超过恢复硬期限',
                                     code='recovery_timeout')
                return cmd
            if self._lost(t, st) or self.phase != PIVOT:
                self._fail_alignment(t, st, cmd, '连续转身取证重试定位丢失/阶段被打断',
                                     code='retry_interrupted')
                return cmd
            return None
        moved = math.dist(st.position, recovery['origin']) / self.g.units
        # 松键后的取证不能先要求KF低速：新SIFT正是修正残余速度的输入。
        # released_since只界定采样代次；quiet_since仍严格控制停稳重试准入。
        released = not st.holding
        if not released:
            recovery['released_since'] = None
        elif recovery['released_since'] is None:
            recovery['released_since'] = t
        slow = math.isfinite(st.speed) and st.speed <= self.cfg.stop_speed_m * self.g.units
        source_at = recovery.pop('quiet_source_at', None)
        rebound = recovery.pop('quiet_source_rebound', False)
        if not released or not slow or rebound:
            recovery['quiet_since'] = None
            self._recovery_arrows.clear()
        if released and slow and recovery['quiet_since'] is None:
            # 仅接收本轮 runner 证明的同帧、同松键段低速；没有证明沿用决策时刻。
            use_capture = (not rebound and source_at is not None and recovery['released_since'] <= source_at <= t
                           and t-source_at <= .3 and st.arrow_captured_at == source_at)
            recovery['quiet_since'] = source_at if use_capture else t
            recovery['quiet_origin'] = 'capture_verified' if use_capture else 'decision'
        raw = self._raw_heading(t, st)
        stamp = st.arrow_captured_at
        since = recovery['quiet_since']
        if since is not None and raw is not None and stamp >= since:
            if not self._recovery_arrows or stamp > self._recovery_arrows[-1][0]:
                self._recovery_arrows.append((stamp, raw, st.arrow_sigma or math.inf))
        diagnostics = dict(elapsed_s=t-recovery['started'],
            drift_m=moved if math.isfinite(moved) else None,
            deadline=recovery['deadline'], hard_deadline=self._recovery_deadline,
            released_since=recovery['released_since'], quiet_since=since, holding=st.holding,
            quiet_origin=recovery.get('quiet_origin') if since is not None else None,
            speed_m_s=st.speed/self.g.units if math.isfinite(st.speed) else None)
        evidence = aa_stationary_evidence(t, t if since is None else since,
            self._recovery_arrows, fixes if since is not None else [], self.g.units,
            diagnostics=diagnostics)
        reanchor = recovery.get('position_reanchor')
        if reanchor is not None:
            # 独立绝对位置仅用于本次原有重试。箭头必须来自关图后，不能用图上的角度。
            evidence = None
            if (since is not None and since >= reanchor['world_after']
                    and all(ok for gate, ok in diagnostics['gates'].items() if gate.startswith('arrow_'))
                    and self.position_reanchor_resume_allowed(t, st)):
                evidence = dict(position_source='bigmap_position_only',
                                captured_at=reanchor['captured_at'], arrow_count=diagnostics['arrow_count'],
                                purpose='retry_admission_only_not_camera_truth')
            diagnostics['position_source'] = 'bigmap_position_only'
        diagnostics['gates'].update(released=released, stop_speed=slow,
            drift=math.isfinite(moved) and moved <= self.STOP_DRIFT_M,
            reconfirm_time=t < recovery['deadline'], hard_time=t < self._recovery_deadline)
        diagnostics['failed_gates'] = [k for k, ok in diagnostics['gates'].items() if not ok]
        recovery['diagnostics'] = diagnostics
        # 只在门状态变化时记一次；失败事件始终包含当前完整指标，避免共用误导错误。
        signature = tuple(diagnostics['failed_gates'])
        if recovery.get('gate_signature') != signature:
            recovery['gate_signature'] = signature
            self.events.append(dict(event='aa_pivot_reconfirm_gate', at=t, cursor=self.cursor,
                                    diagnostics=diagnostics))
        if t >= self._recovery_deadline:
            self._fail_alignment(t, st, cmd, '连续转身重确认超过恢复硬期限',
                                 code='recovery_timeout', diagnostics=diagnostics)
            return cmd
        if not diagnostics['gates']['drift']:
            self._fail_alignment(t, st, cmd, '连续转身停键滑行越界',
                                 code='stop_drift', diagnostics=diagnostics)
            return cmd
        if (evidence is None and reanchor is None and released and slow
                and recovery['started'] + 1.75 <= t <= recovery['deadline']
                and self.position_reanchor_allowed(t, recovery)):
            cmd.request, cmd.reason = 'position_reanchor', 'reconfirm_missing_position'
            return cmd
        if t >= recovery['deadline']:
            self._fail_alignment(t, st, cmd, '连续转身停键重确认超时',
                                 code='reconfirm_timeout', diagnostics=diagnostics)
            if released and slow and since is not None:
                cmd.route_failure = FailureCode.RECONFIRM_TIMEOUT
            return cmd
        if not released or not slow or evidence is None:
            return cmd
        self.events.append(dict(event='aa_pivot_reconfirmed', at=t, cursor=self.cursor,
                                evidence=evidence, camera=st.camera_yaw))
        self._reconfirm = None
        self._alignment_deadline = min(t+self.cfg.pivot_max_s, self._recovery_deadline)
        self._alignment_origin = st.position
        if recovery.get('deferred_altitude'):
            # 静止取证只证明仍在本段；下一帧由原对准流程决定转身和起步。
            self._recovery_deadline = None
            self._pivot = None
            self._yaw_burst = 0.
            self._align_turn_dir = None
            self._turn_arrows.clear()
            self._set(ALIGN, t)
            return cmd
        if reanchor is not None:
            self._after_position_reanchor = True
        self._turn_arrows.clear()
        self._set(PIVOT, t)
        self._pivot = dict(started=t, retry=True)
        # 本tick保持松键；下tick才重新采集连续W运动证据，不使用停键前窗口。
        return cmd

    def position_reanchor_allowed(self, t, recovery):
        # 由执行器提供同源拒绝与物理输入证据，独立 Brain 不会自行开启大地图。
        return False

    def position_reanchor_resume_allowed(self, t, st):
        return False

    def on_position_reanchor(self, recovery, *, captured_at, world_after):
        if self._reconfirm is not recovery or self._recovery_deadline is None or self.phase != PIVOT:
            raise ValueError('位置复核的转身代次已变化')
        recovery.update(position_reanchor=dict(captured_at=captured_at, world_after=world_after),
                        released_since=None, quiet_since=None,
                        deadline=min(world_after+self.RECONFIRM_MAX_S, self._recovery_deadline))
        self._recovery_arrows.clear()
        # 不改 cursor、_retry_used 或持 W 的硬期限，也不调用可推进航点的 on_anchor。

    def resume(self, t, reason):
        if self.phase == FAILED:
            return  # 最终失败不可被迟到的守卫松键回调复活。
        if self._recovery_deadline is not None:
            self.events.append(dict(event='brain_resume', at=t, reason=reason, cursor=self.cursor))
            self._turn_arrows.clear()
            if self._reconfirm is not None:
                self._reconfirm['released_since'] = None
                self._reconfirm['quiet_since'] = None
                self._recovery_arrows.clear()
            self._set(PIVOT, t)
            return  # 不重新计时/补鼠标突发；继续停键确认或唯一取证重试。
        return super().resume(t, reason)

    def note_yaw(self, pixels, ppd):
        if self.phase == ALIGN:
            self._yaw_burst += abs(pixels) / max(ppd, .1)

    def _raw_heading(self, t, st):
        heading, captured = st.arrow_heading, st.arrow_captured_at
        if (type(heading) not in (int, float) or type(captured) not in (int, float)
                or not math.isfinite(heading) or not math.isfinite(captured)
                or not 0. <= t - captured <= self.ARROW_MAX_AGE):
            return None
        if self._post_altitude is not None:
            cursor, released = self._post_altitude
            if cursor == self.cursor and captured <= released:
                return None
        return heading

    def _reset_alignment_state(self):
        self._alignment_cursor = self.cursor
        self._alignment_deadline = None
        self._alignment_origin = None
        self._yaw_burst = 0.
        self._align_turn_dir = None
        self._turn_arrows.clear()
        self._retry_used = False

    def _advance(self, t):
        super()._advance(t)
        self._reset_alignment_state()

    def _alignment_budget(self, t, st, cmd):
        if self._alignment_cursor != self.cursor:
            self._reset_alignment_state()
        if self._alignment_deadline is None:
            self._alignment_deadline = t + self.cfg.pivot_max_s
            self._alignment_origin = st.position
        moved = math.dist(st.position, self._alignment_origin)
        if t < self._alignment_deadline and moved <= self.PIVOT_DISTANCE_M * self.g.units:
            return True
        raw = self._raw_heading(t, st)
        self.events.append(dict(event='aa_pivot_unconfirmed', at=t, cursor=self.cursor,
            arrow=raw, arrow_captured_at=st.arrow_captured_at, camera=st.camera_yaw,
            distance_m=moved/self.g.units,
            gap=None if raw is None else abs(angle_diff(st.camera_yaw, raw))))
        self.events[-1]['budget'] = 'time' if t >= self._alignment_deadline else 'distance'
        self.events[-1]['retry_used'] = self._retry_used
        if self._retry_used:
            self._fail_alignment(t, st, cmd, '连续转身重试仍未获得一致方向证据')
            return False
        self.begin_stationary_reconfirm(t, st)
        self._force_brake = bool(self.cfg.brake_enabled and st.holding)
        cmd.hold, cmd.yaw_pixels = False, 0
        return False

    def begin_stationary_reconfirm(self, t, st, *, deferred_altitude=False):
        """冻结停键位置，沿用当前航点唯一一次原地取证额度。"""
        self._retry_used = True
        self._recovery_deadline = t + self.RECOVERY_MAX_S
        self._reconfirm = dict(started=t, origin=tuple(st.position),
                               origin_sigma=st.position_sigma,
                               deadline=t+self.RECONFIRM_MAX_S,
                               released_since=None, quiet_since=None)
        if deferred_altitude:
            self._reconfirm['deferred_altitude'] = True
            self._anchor_reason = None
            self._set(PIVOT, t)
        self._recovery_arrows.clear()
        self._turn_arrows.clear()
        self._pivot = None
        self.events.append(dict(event='aa_pivot_reconfirm_start', at=t, cursor=self.cursor,
                                deadline=self._reconfirm['deadline'],
                                hard_deadline=self._recovery_deadline, retry_limit=1))

    def _begin_pivot(self, t, st, cmd):
        if not self._alignment_budget(t, st, cmd):
            return
        self._pivot = dict(started=t)
        self._turn_arrows.clear()
        self._pivot_done = False
        self.events.append(dict(event='pivot_start', at=t, cursor=self.cursor,
                                source='continuous_raw_arrow', yaw_burst=self._yaw_burst))
        self._set(PIVOT, t)
        cmd.hold = True

    def _align(self, t, st, fixes, wp, dist, dt, cmd):
        if self._alignment_cursor != self.cursor:
            self._reset_alignment_state()
        if self._alignment_deadline is not None and not self._alignment_budget(t, st, cmd):
            return
        if not st.holding and self._control_frame_missing:
            # 空帧不能把停稳对准推进成持 W 转身；恢复取证及上面的原有截止照常生效。
            return
        desired = self._pursuit(st, self._steer_index(), 0.)
        self._course = desired
        diff = angle_diff(desired, st.camera_yaw)
        if abs(diff) > self.cfg.align_tolerance_deg:
            stationary = not st.holding
            post_alt_blind = (self._post_altitude is not None and self._post_altitude[0] == self.cursor
                              and self._raw_heading(t, st) is None)
            target_yaw = desired
            if stationary:
                if self._align_turn_dir is None and abs(diff) >= 150.:
                    self._align_turn_dir = 1. if diff >= 0. else -1.
                elif self._align_turn_dir is not None:
                    if abs(diff) <= 135.:
                        self._align_turn_dir = None
                    elif diff * self._align_turn_dir < 0.:
                        target_yaw = (st.camera_yaw + self._align_turn_dir * min(abs(diff), 179.)) % 360.
            else:
                self._align_turn_dir = None
            burst_limit = (self.STATIONARY_ALIGN_BURST_DEGREES
                           if (stationary and not post_alt_blind)
                           else self.ALIGN_BURST_DEGREES)
            remaining = burst_limit - self._yaw_burst
            if remaining < .1:
                current_arrow_ok = (
                    self._raw_heading(t, st) is not None
                    and (self._current_frame_arrow_ok is True
                         if self._current_frame_arrow_ok is not None
                         else st.arrow_captured_at == t)
                )
                if post_alt_blind or (stationary and (abs(diff) > 35. or not current_arrow_ok)):
                    self._alignment_budget(t, st, cmd)
                else:
                    self._begin_pivot(t, st, cmd)
                return
            cmd.yaw_pixels = yaw_pixels(target_yaw, st.camera_yaw, st.pixels_per_degree,
                max_pixels=min(self.cfg.align_max_pixels, max(1, int(remaining*st.pixels_per_degree))),
                deadband_deg=.5)
            cmd.hold = st.holding
            self._aligned_since = None
            return
        self._align_turn_dir = None
        if self._aligned_since is None:
            self._aligned_since = t
        cmd.hold = st.holding
        if t - self._aligned_since < self.cfg.align_settle_s:
            return
        raw = self._raw_heading(t, st)
        if raw is None:
            if not self._lost(t, st):
                # 黄色路面/黄岛遮挡黄色箭头时，不原地死等箭头；若定位有效则直接进入持W连续转身，由 SIFT 航迹位移测向接管。
                self._begin_pivot(t, st, cmd)
                return
            self._alignment_budget(t, st, cmd)
            return
        if abs(angle_diff(desired, raw)) > self.cfg.pivot_exit_gap_deg:
            self._begin_pivot(t, st, cmd)
            return
        self._pivot_done = False
        self._alignment_deadline = self._alignment_origin = None
        self._yaw_burst = 0.
        self._set(CRUISE, t)
        self._progress = (self._held_total, dist)
        # 只在升降后本帧实测对准成立时申请普通起步；runner 仍走安全包络和执行器。
        cmd.hold = st.holding or (self._post_altitude is not None and self._post_altitude[0] == self.cursor)

    def _displacement_heading(self, t, st, fixes, *, min_dist_m=5.0):
        if not st.holding or st.hold_seconds < .85 or not fixes:
            return None
        since = t - min(st.hold_seconds, 2.2)
        pts = [f for f in fixes
               if f.get('source') in ('sift', 'dense_ncc') and not f.get('reset')
               and since <= f['captured_at'] <= t and t - f['captured_at'] <= .7
               and 0 < f.get('sigma', math.inf) <= 3.5 * self.g.units]
        if len(pts) < 2:
            return None
        first, last = pts[0], pts[-1]
        if last['captured_at'] - first['captured_at'] < .55:
            return None
        dx = last['position'][0] - first['position'][0]
        dy = last['position'][1] - first['position'][1]
        if math.hypot(dx, dy) < min_dist_m * self.g.units:
            return None
        return bearing(dx, dy)

    def _pivot_tick(self, t, st, fixes, wp, dist, dt, cmd):
        if self._after_position_reanchor and not st.holding and not self.position_reanchor_resume_allowed(t, st):
            self._fail_alignment(t, st, cmd, '大地图补位后缺少新鲜航向或安全余量', code='reanchor_resume_denied')
            return
        if not self._alignment_budget(t, st, cmd):
            return
        raw = self._raw_heading(t, st)
        if (raw is None and self._post_altitude is not None
                and self._post_altitude[0] == self.cursor and self._lost(t, st)):
            self._turn_arrows.clear()
            return  # 仅在定位也丢失时才禁止无箭头起步；定位有效时允许持 W 由 SIFT 位移测向。
        cmd.hold = True
        if not st.holding:
            self._turn_arrows.clear()
            return
        if raw is None:
            self._turn_arrows.clear()
            heading = self._displacement_heading(t, st, fixes)
            if heading is None:
                return
            evidence = dict(source='sift_displacement', course=heading)
        else:
            stamp = st.arrow_captured_at
            if not self._turn_arrows or stamp > self._turn_arrows[-1][0]:
                self._turn_arrows.append((stamp, raw))
            recent = [(at, h) for at, h in self._turn_arrows if stamp-at <= .5]
            if (st.hold_seconds < .4 or len(recent) < 3 or recent[-1][0]-recent[0][0] < .2
                    or max(angle_diff(h, raw) for _, h in recent)
                       - min(angle_diff(h, raw) for _, h in recent) > 8.):
                return
            heading = raw
            evidence = dict(source='continuous_raw_arrow', arrow_captured_at=stamp)
        gap = abs(angle_diff(st.camera_yaw, heading))
        if gap > self.cfg.pivot_exit_gap_deg:
            return  # 连续W给既有箭头+SIFT校正器取证；不凭角色稳定就冒充镜头真值。
        desired = self._pursuit(st, self._steer_index(), st.speed)
        course_gap = abs(angle_diff(desired, heading))
        evidence.update(gap=gap, desired=desired, observed=heading, course_gap=course_gap)
        self._pivot = None
        self._yaw_burst = 0.
        self._turn_arrows.clear()
        if max(course_gap, abs(angle_diff(desired, st.camera_yaw))) > self.LARGE_TURN_DEG:
            # 镜头和角色可能一起朝反方向。保留原纠偏期限，停下后再反向对准。
            self.events.append(dict(event='aa_pivot_off_course', at=t, cursor=self.cursor, **evidence))
            cmd.hold = False
            if self._recovery_deadline is not None:
                self._fail_alignment(t, st, cmd, '复试转身对准后仍背离航向', code='retry_off_course')
            else:
                self._begin_stop(t, after=ALIGN, reason='large_turn_stop')
            return
        self.events.append(dict(event='pivot_end', at=t, cursor=self.cursor, **evidence))
        self._alignment_deadline = self._alignment_origin = None
        self._recovery_deadline = self._reconfirm = None
        self._after_position_reanchor = False
        self._set(CRUISE, t)
        self._progress = (self._held_total, dist)
        # 已由真实箭头确认跟随镜头，直接接原小步制导；不松W再被S拉回。
        self._steer(t, st, cmd, dt, reset=True)
