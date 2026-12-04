"""逐 tick 决策（方案 B）：无 I/O 的状态机，实机 runner 与离线仿真共用。

阶段：``align``（静止对准镜头）→ ``pivot``（角色与镜头差角大时：短按 W + 点 S 原地转身）
→ ``cruise``（持 W 纯追踪）→ ``stopping``（松 W/点 S）
→ ``stopped``（静止判定到点/复飞）；``anchor``/``action``/``skip`` 由 runner 执行阻塞动作后回调。

到达语义与方案 A 一致：
* 普通航点：进入本航点后，2 个新鲜小地图定位落在半径内且间隔 ≥0.15s；
* 必达点：停稳后大地图确认（位置 + 误差 ≤ 半径）；
* 终点：停稳后 3 个静止小地图定位（允许"终点小地图确认"时），否则大地图确认。

刹车规则只有一处（``_finish``）：本 tick 不再持 W、此前持 W ≥1s 且仍在动 → 点 S。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.map.patrol_recovery import FailureCode

from .geometry import angle_diff
from .guidance import GuidanceConfig, plan_corner, project, pursuit_course, stop_distance, yaw_pixels

ALIGN, PIVOT, CRUISE, STOPPING, STOPPED, ANCHOR, ACTION, SKIP, DONE, FAILED = (
    "align", "pivot", "cruise", "stopping", "stopped", "anchor", "action", "skip", "done", "failed")


@dataclass(frozen=True)
class Waypoint:
    x: float
    y: float
    radius: float
    must_reach: bool = False
    has_action: bool = False
    point_id: str = ""
    final: bool = False

    @property
    def xy(self):
        return (self.x, self.y)


@dataclass
class BrainConfig:
    units: float = 3.2768
    cruise_speed: float = 29.72        # 规划转角用的稳态速度（单位/秒）
    align_max_pixels: int = 600
    cruise_max_pixels: int = 300
    align_tolerance_deg: float = 4.0
    align_settle_s: float = 0.15
    cruise_deadband_deg: float = 0.8
    pd_damping_enabled: bool = True
    cruise_kd_s: float = 0.06
    course_tau_s: float = 0.25
    arrival_fix_max_age: float = 1.5
    arrival_min_span: float = 0.15
    stop_speed_m: float = 0.8
    stop_timeout_s: float = 2.5
    coast_timeout_s: float = 6.0
    stopped_wait_s: float = 2.0
    endpoint_fixes: int = 3
    endpoint_span_s: float = 0.35
    endpoint_spread_m: float = 3.0
    endpoint_uncertainty_margin_m: float = 12.0  # 普通终点允许大地图误差余量，位置中心仍须进入原到达圈
    brake_enabled: bool = True
    brake_min_hold_s: float = 1.0
    minimap_endpoint: bool = True
    arc_enabled: bool = True
    lost_sigma_m: float = 25.0
    lost_fix_age_s: float = 14.0
    stall_window_s: float = 12.0
    stall_progress_m: float = 6.0
    max_stalls_per_point: int = 2
    allow_skip: bool = True
    miss_overshoot_m: float = 6.0
    plan_latch_s: float = 2.0
    turn_rate_prior: float = 60.0     # 转速样本不足时规划用的上限（°/s）
    turn_rate_min_samples: int = 3
    pivot_enabled: bool = True
    pivot_min_turn_s: float = 0.6     # 角色转过差角预计 ≥ 该秒数才原地转身
    pivot_exit_gap_deg: float = 20.0
    pivot_tap_s: float = 0.3
    pivot_pause_s: float = 0.15
    pivot_max_s: float = 6.0
    pivot_max_taps: int = 14


@dataclass
class Command:
    hold: bool = False
    yaw_pixels: int = 0
    brake: bool = False
    request: str | None = None      # 'anchor' | 'action' | 'skip' | 'done' | 'fail'
    reason: str = ""
    continue_only: bool = False  # 短时续航：绝不派发新的 W。
    route_failure: FailureCode | None = None


class Brain:
    LARGE_TURN_DEG = 90.0

    def __init__(self, route, cfg: BrainConfig, gcfg: GuidanceConfig, *, start_cursor=0,
                 departure=None, now=0.0):
        if not route:
            raise ValueError("航线为空")
        self.route = list(route)
        self.cfg, self.g = cfg, gcfg
        self.cursor = int(start_cursor)
        self.departure = tuple(departure) if departure is not None else self.route[0].xy
        self.phase = ALIGN if self.cursor < len(self.route) else DONE
        self.passed: list = []
        self.events: list = []
        self.fail_reason = ""
        self._leg_start = {self.cursor: self.departure}
        self._stalls: dict = {}
        self._phase_at = now
        self._last_t = now
        self._held_total = 0.0
        self._course = None
        self._prev_steer_err = None
        self._pending = None
        self._anchor_reason = None
        self._after_stop = None
        self._stop_reason = ""
        self._force_brake = False
        self._pivot = None
        self._pivot_done = False
        self._endpoint_deadline = None
        self._reset_point(now)

    # ── 公共 ──

    @property
    def target(self) -> Waypoint | None:
        return self.route[self.cursor] if self.cursor < len(self.route) else None

    def leg(self, i=None):
        i = self.cursor if i is None else i
        a = self._leg_start.get(i)
        if a is None:
            a = self.route[i - 1].xy if i > 0 else self.departure
        return a, self.route[i].xy

    def tick(self, t, st, fixes) -> Command:
        cmd = Command()
        dt = max(0.0, t - self._last_t)
        self._last_t = t
        if st.holding:
            self._held_total += dt
        if self.phase in (DONE, FAILED) or self.cursor >= len(self.route):
            if self.phase != FAILED:
                self._set(DONE, t)
            cmd.request = "fail" if self.phase == FAILED else "done"
            cmd.reason = self.fail_reason
            return self._finish(st, cmd)
        if self.phase in (ALIGN, PIVOT, CRUISE, STOPPING, STOPPED):
            wp = self.route[self.cursor]
            dist = math.dist(st.position, wp.xy)
            self._closest = min(self._closest, dist)
            if self.phase in (ALIGN, PIVOT, CRUISE) and self._lost(t, st):
                self._begin_stop(t, after=ANCHOR, reason="lost")
            else:
                {ALIGN: self._align, PIVOT: self._pivot_tick, CRUISE: self._cruise, STOPPING: self._stopping,
                 STOPPED: self._stopped}[self.phase](t, st, fixes, wp, dist, dt, cmd)
        if cmd.request is None and self._pending is not None:
            cmd.request, cmd.reason = self._pending
            self._pending = None
        return self._finish(st, cmd)

    def on_anchor(self, t, position, sigma, *, ok=True, confirm=True, captured_at=None):
        """runner 完成锚定后回调；位置/误差为世界单位。

        ``confirm=False``：仅小地图模式下的全局重定位，只更新起点，不作到点证据。
        """
        reason = self._anchor_reason
        self._anchor_reason = None
        wp = self.target
        if wp is None:
            self._set(DONE, t)
            return
        if ok and confirm and position is not None:
            distance = math.dist(position, wp.xy)
            slack = sigma if (wp.must_reach or wp.final) else 0.0
            allowed = wp.radius
            if wp.final and not wp.must_reach and not wp.has_action:
                allowed += self.cfg.endpoint_uncertainty_margin_m * self.cfg.units
            # 普通终点仅放宽误差包络；实测中心仍须在原到达圈，不能用大误差代替到达。
            if distance <= wp.radius and distance + slack <= allowed:
                self._pass(t, "bigmap_confirmed", "bigmap", t if captured_at is None else captured_at)
                self.passed[-1].update(distance_world=distance, uncertainty_world=slack,
                                       acceptance_radius_world=allowed,
                                       relaxed_endpoint=allowed > wp.radius and distance + slack > wp.radius)
                self._after_pass(t)
                return
        if confirm and reason in ("must_reach_confirmation", "route_end_confirmation"):
            self._stall(t, reason)
            if self.phase in (SKIP, FAILED):
                return
        if position is not None:
            self._leg_start[self.cursor] = tuple(position)
        self._reset_point(t, keep_stalls=True)
        self._set(ALIGN, t)

    def on_action_done(self, t):
        self._advance(t)
        self._set(ALIGN if self.cursor < len(self.route) else DONE, t)

    def on_skip_done(self, t, position):
        """runner 记录跳过后回调：已有可靠当前位置时直接停稳对准下一航点，不再强行开大地图。"""
        if self.cursor < len(self.route) and position is not None:
            self._leg_start[self.cursor] = tuple(position)
        if self.cursor >= len(self.route):
            self._set(DONE, t)
            self._pending = ("done", "")
            return
        self._begin_stop(t, after=ALIGN if position is not None else ANCHOR, reason="skip_fallback")

    def resume(self, t, reason):
        """runner 中途松键（守卫过期等）后要求从静止重新对准。"""
        self.events.append(dict(event="brain_resume", at=t, reason=reason, cursor=self.cursor))
        self._set(ALIGN, t)

    def interrupt(self, t, reason, *, skip=False):
        """runner 的独立安全判据（包络/卡住）打断当前航点。

        ``skip=False``：停稳后重锚，计一次失败；``skip=True``：几何上不可达，直接按跳过/失败处理
        （是否允许跳过由 ``_stall`` 按必达/终点规则决定）。
        """
        if self.phase not in (ALIGN, PIVOT, CRUISE, STOPPING, STOPPED):
            return
        self.events.append(dict(event="interrupt", at=t, reason=reason, skip=skip, cursor=self.cursor))
        self._pivot = None
        if skip:
            self._stalls[self.cursor] = max(self._stalls.get(self.cursor, 0), self.cfg.max_stalls_per_point)
        self._stall(t, reason)
        if self.phase not in (SKIP, FAILED):
            self._begin_stop(t, after=ANCHOR, reason=reason)

    # ── 阶段 ──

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
            if not getattr(self, "_pivot_done", False) and self._needs_pivot(st):
                self._pivot = dict(started=t, taps=0, tap_until=None, pause_until=t)
                self.events.append(dict(event="pivot_start", at=t, cursor=self.cursor,
                                        gap=round(abs(angle_diff(st.camera_yaw, st.character_heading)), 1),
                                        turn_rate=round(st.turn_rate, 1)))
                self._set(PIVOT, t)
                return
            self._pivot_done = False
            self._set(CRUISE, t)
            self._progress = (self._held_total, dist)

    def _needs_pivot(self, st):
        if not (self.cfg.pivot_enabled and self.cfg.brake_enabled) or st.character_heading is None:
            return False
        gap = abs(angle_diff(st.camera_yaw, st.character_heading))
        return gap > self.cfg.pivot_exit_gap_deg and gap / max(st.turn_rate, 1.0) >= self.cfg.pivot_min_turn_s

    def _pivot_tick(self, t, st, fixes, wp, dist, dt, cmd):
        pv = self._pivot
        gap = abs(angle_diff(st.camera_yaw, st.character_heading)) if st.character_heading is not None else 0.0
        if pv["tap_until"] is not None:
            if t < pv["tap_until"]:
                cmd.hold = True
                return
            pv["tap_until"] = None
            pv["pause_until"] = t + self.cfg.pivot_pause_s
            self._force_brake = True
            return
        if t < pv["pause_until"]:
            return
        if (gap <= self.cfg.pivot_exit_gap_deg or pv["taps"] >= self.cfg.pivot_max_taps
                or t - pv["started"] >= self.cfg.pivot_max_s):
            self.events.append(dict(event="pivot_end", at=t, cursor=self.cursor, taps=pv["taps"],
                                    gap=round(gap, 1), seconds=round(t - pv["started"], 2)))
            self._pivot = None
            self._set(ALIGN, t)       # 位置可能挪了一点：重新对准后直接进入巡航
            self._aligned_since = t - self.cfg.align_settle_s
            self._pivot_done = True
            return
        pv["taps"] += 1
        pv["tap_until"] = t + self.cfg.pivot_tap_s
        cmd.hold = True

    def _cruise(self, t, st, fixes, wp, dist, dt, cmd):
        nxt = self.route[self.cursor + 1] if self.cursor + 1 < len(self.route) else None
        a, b = self.leg()
        remaining = self._remaining(st, a, b, dist)
        plan_speed = self._planning_speed(st)
        if self._plan is None or not self._plan_latched:
            force = ("final" if wp.final else "must_reach" if wp.must_reach else
                     "action" if self._stationary_action(wp) else "" if self.cfg.arc_enabled else "arc_disabled")
            rate = st.turn_rate
            if st.turn_rate_samples < self.cfg.turn_rate_min_samples:
                rate = min(rate, self.cfg.turn_rate_prior)
            plan = plan_corner(self.g, a, b, None if nxt is None else nxt.xy, speed=plan_speed,
                               turn_rate=rate, arrival_radius=wp.radius, force_stop=force)
            plan = self._transit_plan(wp, plan)
            self._plan = plan
            horizon = max(plan.lead if math.isfinite(plan.lead) else 0.0,
                          stop_distance(self.g, plan_speed, brake=self.cfg.brake_enabled)) + plan_speed * self.cfg.plan_latch_s
            if remaining <= horizon:
                self._plan_latched = True
                self.events.append(dict(event="corner_plan", at=t, cursor=self.cursor, plan=plan.to_dict()))
        plan = self._plan
        on_the_fly = not (wp.final or wp.must_reach or self._stationary_action(wp))
        proof = self._transit_proof(t, wp, fixes) if on_the_fly else None
        if proof is not None:
            self._pass(t, "minimap_navigation_arrival", "sift", proof)
            self._advance(t)
            if plan.mode == "stop" or self.cursor >= len(self.route):
                self._begin_stop(t, after=ALIGN if self.cursor < len(self.route) else DONE,
                                 reason="corner_stop_after_arrival")
                return
            self._steer(t, st, cmd, dt, reset=True)
            return
        if plan.mode == "stop" and remaining <= (stop_distance(self.g, st.speed, brake=self.cfg.brake_enabled)
                                                 + 0.5 * self.g.units):
            self._begin_stop(t, after="arrive", reason=plan.reason or "corner_stop")
            return
        # 兜底：已在圈内且开始远离（沿航段投影在复飞/斜向逼近时不可靠）
        if plan.mode == "stop" and dist <= 0.6 * wp.radius and dist > self._closest + 0.5 * self.g.units:
            self._begin_stop(t, after="arrive", reason="closest_approach")
            return
        # 转速未确认（样本不足、规划用的是保守先验）时，按 R·tan(Δ/2) 提前转可能把弧线切到
        # 到达圈内侧之外；此时切入点封顶 0.7R_arrival，保证路径穿过到达圈。转速确认后用规划值。
        switch_at = plan.lead if math.isfinite(plan.lead) else 0.0
        if st.turn_rate_samples < self.cfg.turn_rate_min_samples:
            switch_at = min(switch_at, 0.7 * wp.radius)
        if plan.mode == "arc" and not self._switched and remaining <= switch_at:
            self._switched = True
            self.events.append(dict(event="arc_switch", at=t, cursor=self.cursor, remaining=round(remaining, 1),
                                    plan=plan.to_dict()))
        if (self._closest < 2.0 * wp.radius and dist > wp.radius
                and dist > self._closest + self.cfg.miss_overshoot_m * self.g.units):
            # 普通无动作非必达航点：曾经进入 1.5 倍半径内且已飞过远离，直接顺滑放行（大转角则停下直接对准下一点），绝不掉头回摸。
            if (not wp.must_reach and not wp.final and not wp.has_action
                    and not self._stationary_action(wp) and self._closest <= 1.5 * wp.radius):
                self._pass(t, "flyby_pass", "estimated", st.last_fix_at or t)
                self._advance(t)
                if plan.mode == "stop" or self.cursor >= len(self.route):
                    self._begin_stop(t, after=ALIGN if self.cursor < len(self.route) else DONE,
                                     reason="corner_stop_after_arrival")
                elif self.cursor < len(self.route):
                    self._steer(t, st, cmd, dt, reset=True)
                return
            # 带高度动作的非必达航点擦边通过（<= 1.5 倍半径，如 18m）时直接就地停下执行高度调整，避免折返回碰点。
            if (not wp.must_reach and not wp.final and (wp.has_action or self._stationary_action(wp))
                    and self._closest <= 1.5 * wp.radius and self.phase == CRUISE):
                self._pass(t, "flyby_action_pass", "estimated", st.last_fix_at or t)
                self._begin_stop(t, after="action", reason="action")
                return
            if plan.mode != "stop":
                self._stall(t, "miss")
                if self.phase == CRUISE:
                    self._begin_stop(t, after="arrive", reason="miss")
                return
        if dist < self._progress[1] - self.cfg.stall_progress_m * self.g.units:
            self._progress = (self._held_total, dist)
        elif self._held_total - self._progress[0] >= self.cfg.stall_window_s:
            self._stall(t, "stall")
            if self.phase == CRUISE:
                self._begin_stop(t, after=ANCHOR, reason="stall")
            return
        # 巡航中若目标航向差角 > 90° 且当前仍在高速飞行，先刹停再原地对准转弯，避免高速拉出大弧偏离航线。
        desired_now = self._pursuit(st, self._steer_index(), st.speed)
        if abs(angle_diff(desired_now, st.camera_yaw)) > self.LARGE_TURN_DEG and st.speed > 4.0 * self.g.units:
            self._begin_stop(t, after=ALIGN, reason="large_turn_stop")
            return
        self._steer(t, st, cmd, dt, reset=False)

    def _transit_plan(self, wp, plan):
        return plan

    def _stationary_action(self, wp):
        return wp.has_action

    def _transit_proof(self, t, wp, fixes):
        return t if self._minimap_arrival(t, wp, fixes) else None

    def _remaining(self, st, a, b, dist):
        tt, _, length = project(st.position, a, b)
        return max(0., (1.-tt)*length) if length > 0 else dist

    def _planning_speed(self, st):
        return max(st.speed, self.cfg.cruise_speed * st.speed_gain)

    def _pursuit(self, st, i, speed):
        a, b = self.leg(i)
        wp = self.route[i] if i < len(self.route) else None
        nxt = self.route[i + 1].xy if (i + 1 < len(self.route)) else None
        allow_blend = bool(
            wp is not None and nxt is not None
            and not wp.final and not wp.must_reach and not wp.has_action
            and not self._stationary_action(wp)
        )
        precision_mode = bool(wp is not None and wp.radius <= 6.0 * self.g.units)
        return pursuit_course(
            self.g, st.position, a, b, speed,
            next_point=nxt, allow_polyline_blend=allow_blend, precision_mode=precision_mode,
        )

    def _steer_index(self):
        return self.cursor + 1 if (self._switched and self.cursor + 1 < len(self.route)) else self.cursor

    def _steer(self, t, st, cmd, dt, *, reset):
        import os
        i = self._steer_index()
        desired = self._pursuit(st, i, st.speed)
        changed = self._switched_now(i)
        if self._course is None or reset or changed or abs(angle_diff(desired, self._course)) > 20.0:
            self._course = desired
            self._prev_steer_err = None
        else:
            k = 1.0 - math.exp(-dt / self.cfg.course_tau_s) if dt > 0 else 1.0
            self._course = (self._course + k * angle_diff(desired, self._course)) % 360.0
        cmd.hold = True
        err = angle_diff(self._course, st.camera_yaw)
        d_term = 0.0
        pd_on = bool(getattr(self.cfg, "pd_damping_enabled", False)) or os.environ.get("SKIBO_PD_DAMPING") == "1"
        kd = float(getattr(self.cfg, "cruise_kd_s", 0.06)) if pd_on else 0.0
        if (kd > 0.0 and self._prev_steer_err is not None and not reset and not changed
                and 1e-3 < dt <= 0.6):
            rate = (err - self._prev_steer_err) / dt
            limit = abs(err) * 0.45
            d_term = max(-limit, min(limit, kd * rate))
        self._prev_steer_err = err
        effective_course = (st.camera_yaw + err + d_term) % 360.0
        cmd.yaw_pixels = yaw_pixels(effective_course, st.camera_yaw, st.pixels_per_degree,
                                    max_pixels=self.cfg.cruise_max_pixels, deadband_deg=self.cfg.cruise_deadband_deg)

    def _switched_now(self, leg_index):
        changed = leg_index != self._steer_leg
        self._steer_leg = leg_index
        return changed

    def _stopping(self, t, st, fixes, wp, dist, dt, cmd):
        timeout = self.cfg.stop_timeout_s if self.cfg.brake_enabled else self.cfg.coast_timeout_s
        if st.speed <= self.cfg.stop_speed_m * self.g.units or t - self._phase_at >= timeout:
            self._stopped_at = t if not st.holding and st.speed <= self.cfg.stop_speed_m * self.g.units else None
            self._endpoint_deadline = t + self.cfg.stopped_wait_s + 1.0
            self._set(STOPPED, t)

    def _stopped(self, t, st, fixes, wp, dist, dt, cmd):
        after = self._after_stop
        if after == ANCHOR:
            self._request_anchor(t, self._stop_reason or "anchor")
            return
        if after == ALIGN:
            self._set(ALIGN, t)
            return
        if after == DONE:
            self._set(DONE, t)
            self._pending = ("done", "")
            return
        if wp.must_reach:
            self._request_anchor(t, "must_reach_confirmation")
            return
        if wp.final:
            if st.holding or st.speed > self.cfg.stop_speed_m * self.g.units:
                self._stopped_at = None
            elif self._stopped_at is None:
                self._stopped_at = t
            if self._endpoint_deadline is None:
                self._endpoint_deadline = self._phase_at + self.cfg.stopped_wait_s + 1.0
            if not self.cfg.minimap_endpoint or t >= self._endpoint_deadline:
                self._request_anchor(t, "route_end_confirmation")
                return
            proof = self._stationary_proof(t, wp, fixes)
            if proof is not None and proof[0] == "ok":
                self._pass(t, "minimap_endpoint_confirmed", "sift", proof[1])
                self._after_pass(t)
            elif proof is not None and proof[0] == "outside":
                # 飞过普通非必达无动作终点（曾经进入 1.5 倍半径内）后刹停在圈外：
                # 必须确认当前小地图实测位置仍在终点附近（<= 2.5 倍半径），防止撞山原地死推到终点后跳回仍误判完成。
                if (not wp.must_reach and not wp.has_action
                        and self._closest <= 1.5 * wp.radius
                        and dist <= 2.5 * wp.radius):
                    self._pass(t, "minimap_endpoint_flyby_confirmed", "sift", proof[1])
                    self._after_pass(t)
                else:
                    self._reapproach(t, st, "endpoint_outside")
            return
        if self._stopped_at is None and not st.holding and st.speed <= self.cfg.stop_speed_m * self.g.units:
            self._stopped_at = t
        if self._stopped_at is not None and self._minimap_arrival(t, wp, fixes, since=self._stopped_at):
            self._pass(t, "minimap_navigation_arrival", "sift", t)
            self._after_pass(t)
            return
        if t - self._phase_at >= self.cfg.stopped_wait_s:
            # 停在几乎无纹理区域时，若卡尔曼位姿精度可靠且已落入动作点制动容差内，直接放行避免反复重进死循环。
            action_radius = max(wp.radius * 1.6, wp.radius + 6.0 * self.g.units)
            if (wp.has_action and not wp.final and not st.holding
                    and st.position_sigma <= 5.0 * self.g.units and dist <= action_radius):
                self._pass(t, "minimap_navigation_arrival", "estimated", t)
                self._after_pass(t)
                return
            self._reapproach(t, st, "reapproach")

    # ── 辅助 ──

    def _finish(self, st, cmd):
        if self._force_brake and not cmd.hold:
            cmd.brake = True
        elif (not cmd.hold and st.holding and self.cfg.brake_enabled
                and st.hold_seconds >= self.cfg.brake_min_hold_s
                and st.speed > self.cfg.stop_speed_m * self.g.units):
            cmd.brake = True
        self._force_brake = False
        if self.phase not in (ALIGN, CRUISE):
            cmd.yaw_pixels = 0
        return cmd

    def _reapproach(self, t, st, reason):
        self._stall(t, reason)
        if self.phase not in (STOPPED, STOPPING, ANCHOR):
            return
        # 仅首段无前驱航点时用当前位置作起点；普通航段保留原航线 (route[i-1] -> route[i])，让纯追踪平滑靠回原航线。
        if self.cursor == 0:
            self._leg_start[self.cursor] = tuple(st.position)
        self._reset_point(t, keep_stalls=True)
        self._set(ALIGN, t)

    def _after_pass(self, t):
        if self.passed[-1].get("has_action"):
            self._set(ACTION, t)
            self._pending = ("action", self.passed[-1]["kind"])
            return
        self._advance(t)
        if self.cursor >= len(self.route):
            self._set(DONE, t)
            self._pending = ("done", "")
        else:
            self._set(ALIGN, t)

    def _pass(self, t, kind, source, captured_at):
        wp = self.route[self.cursor]
        record = dict(point_id=wp.point_id, kind=kind, position_source=source, captured_at=captured_at,
                      cursor=self.cursor, has_action=wp.has_action)
        self.passed.append(record)
        self.events.append(dict(event="waypoint_passed", at=t, point_id=wp.point_id, kind=kind,
                                cursor=self.cursor))

    def _advance(self, t):
        self.cursor += 1
        self._reset_point(t)

    def _reset_point(self, t, *, keep_stalls=False):
        self._cursor_at = t
        self._closest = math.inf
        self._progress = (self._held_total, math.inf)
        self._plan = None
        self._plan_latched = False
        self._switched = False
        self._steer_leg = None
        self._aligned_since = None
        self._stopped_at = None
        self._endpoint_deadline = None
        self._pivot = None
        self._pivot_done = False
        if not keep_stalls:
            self._stalls.pop(self.cursor, None)

    def _set(self, phase, t):
        if phase != self.phase:
            self.events.append(dict(event="phase", at=t, phase=phase, previous=self.phase, cursor=self.cursor))
        self.phase = phase
        self._phase_at = t
        if phase == ALIGN:
            self._aligned_since = None

    def _begin_stop(self, t, *, after, reason):
        self._after_stop = after
        self._stop_reason = reason
        self.events.append(dict(event="stop", at=t, reason=reason, after=after, cursor=self.cursor))
        self._set(STOPPING, t)

    def _request_anchor(self, t, reason):
        self._anchor_reason = reason
        self._set(ANCHOR, t)
        self._pending = ("anchor", reason)

    def _stall(self, t, reason):
        n = self._stalls.get(self.cursor, 0) + 1
        self._stalls[self.cursor] = n
        self.events.append(dict(event="stall", at=t, reason=reason, cursor=self.cursor, count=n))
        if n <= self.cfg.max_stalls_per_point:
            return
        wp = self.route[self.cursor]
        if self.cfg.allow_skip and not wp.must_reach and not wp.final:
            self.passed.append(dict(point_id=wp.point_id, kind="skipped", status="skipped", reason=reason,
                                    captured_at=t, cursor=self.cursor, has_action=False))
            self.events.append(dict(event="waypoint_skipped", at=t, cursor=self.cursor, reason=reason))
            self._advance(t)
            self._set(SKIP, t)
            self._pending = ("skip", reason)
        else:
            self.fail_reason = f"航点 {self.cursor + 1} 多次无法到达（{reason}）"
            self._set(FAILED, t)
            self._pending = ("fail", self.fail_reason)

    def _lost(self, t, st):
        if st.position_sigma > self.cfg.lost_sigma_m * self.g.units:
            return True
        if not st.holding:
            return False
        if st.last_fix_at is None:
            return True
        # 光流+卡尔曼融合误差稳定在 10m 内时，低纹理草地允许盲推最多 18s（~160m），避免频繁急停开大地图。
        age_limit = max(self.cfg.lost_fix_age_s, 18.0) if st.position_sigma <= 10.0 * self.g.units else self.cfg.lost_fix_age_s
        return t - st.last_fix_at > age_limit

    def _minimap_arrival(self, t, wp, fixes, *, since=None):
        return self._minimap_arrival_stamp(t, wp, fixes, since=since) is not None

    def _minimap_arrival_stamp(self, t, wp, fixes, *, since=None):
        start = self._cursor_at if since is None else max(self._cursor_at, since)
        # 带动作的中间节点刹停后允许制动滑行容差（至少 1.6× 半径或半径+6m），避免停在圈边反复触发原地重进与 180° 折返。
        radius = (
            max(wp.radius * 1.6, wp.radius + 6.0 * self.g.units)
            if (since is not None and wp.has_action and not wp.final)
            else wp.radius
        )
        inside = {f["captured_at"] for f in fixes if f["source"] in ("sift", "dense_ncc", "spectral_dense")
                  and f["captured_at"] >= start
                  and 0.0 <= t - f["captured_at"] <= self.cfg.arrival_fix_max_age
                  and math.dist(f["position"], wp.xy) <= radius}
        if len(inside) >= 2 and max(inside) - min(inside) >= self.cfg.arrival_min_span:
            return max(inside)
        return None

    def _stationary_proof(self, now, wp, fixes):
        if self._stopped_at is None:
            return None
        unique = {f["captured_at"]: f for f in fixes
                  if f["source"] in ("sift", "dense_ncc", "spectral_dense") and f["captured_at"] >= self._stopped_at + 0.05
                  and 0.0 <= now - f["captured_at"] <= self.cfg.arrival_fix_max_age}
        recent = [unique[t] for t in sorted(unique)][-self.cfg.endpoint_fixes:]
        if len(recent) < self.cfg.endpoint_fixes:
            return None
        if recent[-1]["captured_at"] - recent[0]["captured_at"] < self.cfg.endpoint_span_s:
            return None
        if max(math.dist(p["position"], q["position"]) for p in recent for q in recent) > \
                self.cfg.endpoint_spread_m * self.g.units:
            return None
        endpoint_radius = wp.radius * 1.8 if (wp.final and not wp.must_reach and not wp.has_action) else wp.radius
        inside = [math.dist(f["position"], wp.xy) <= endpoint_radius for f in recent]
        if all(inside):
            return ("ok", recent[-1]["captured_at"])
        if not any(inside):
            return ("outside", recent[-1]["captured_at"])
        return None


__all__ = ["ACTION", "ALIGN", "ANCHOR", "Brain", "BrainConfig", "CRUISE", "Command", "DONE", "FAILED",
           "PIVOT", "SKIP", "STOPPED", "STOPPING", "Waypoint"]
