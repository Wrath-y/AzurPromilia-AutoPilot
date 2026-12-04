"""Unified mobile vertical-altitude coordinator for AA autopilot (Phase 2B).

Centralizes all four mobile vertical entry/lifecycle paths under a single owner:
1. Straight-through transit smooth (`_vertical_offer`)
2. Corner / takeoff deferred smooth (`_deferred_takeoff_climb`)
3. 3D terrain closed-loop cruise boost (`_terrain_alt`)
4. Active hold safety check, braking-boundary deadline, and lock-level guard
"""
from __future__ import annotations

import math
from dataclasses import replace

from src.map.patrol_recovery import FailureCode
from .brain import ALIGN, CRUISE, Command
from .guidance import stop_distance


class MobileVerticalCoordinator:
    """Single-owner coordinator shared by all 4 mobile vertical paths on AAPatrolRunner."""

    def __init__(self, runner):
        self.r = runner

    def brake_deadline(self, st, target_cursor):
        """Return perf_counter deadline when moving at conservative speed crosses braking boundary."""
        r = self.r
        wp = r.brain.target
        if wp is None or r.brain.cursor != target_cursor:
            return None
        a, b = r.brain.leg(target_cursor)
        dist_to_wp = math.dist(st.position, wp.xy)
        remaining = r.brain._remaining(st, a, b, dist_to_wp)
        move_speed = max(st.speed, r.brain._planning_speed(st))
        brake_bound = (
            stop_distance(r.brain.g, move_speed, brake=r.brain.cfg.brake_enabled)
            + 0.5 * r.units
        )
        margin = remaining - brake_bound
        if not st.holding:
            return float('-inf') if margin <= 0.0 else None
        if margin <= 0.0:
            return float(st.t)
        return float(st.t) + margin / max(move_speed, 1e-6)

    def past_brake_boundary(self, actual, st, target_cursor):
        deadline = self.brake_deadline(st, target_cursor)
        if deadline is None:
            return False
        return float(actual) >= deadline

    def recovery_enabled(self):
        r = self.r
        return (getattr(r, 'experiment_selection', {}).get('deferred_altitude_recovery') == 'same_leg_once'
                and r._continuous_turn and not getattr(r.task, '_patrol_recorded_path', False))

    def close_deferred(self, st, cmd=None):
        r = self.r
        if cmd and cmd.brake and r.act.holding:
            released_at = r.clock.perf_counter()
            tapped = r.act.brake()
            if tapped and r.est is not None and hasattr(r.est, 'on_brake'):
                r.est.on_brake(released_at, getattr(r, 'brake_seconds', 0.12) + 0.06)
        r._queue_deferred_climb(st)
        recovery = getattr(r.brain, '_reconfirm', None) or {}
        missing_position = (cmd and cmd.route_failure == FailureCode.RECONFIRM_TIMEOUT
                            and recovery.get('diagnostics', {}).get('fix_count') == 0)
        r._vertical_failure('deferred_pivot_position_missing' if missing_position else 'deferred_smooth_window_ended')

    def begin_stopped_recovery(self, now, st, reason):
        """只在原航段原地取证；不交给可移动或可改写航段的重锚流程。"""
        r = self.r
        brain = r.brain
        deferred = r._deferred_takeoff_climb
        target = deferred.get('target_cursor', deferred['index'] + 1)
        if (brain.cursor != target or brain.target is None or self.past_brake_boundary(now, st, target)
                or 'recover_until' in deferred or brain._retry_used or brain._recovery_deadline is not None
                or r._vertical or r._vertical_queue or r._vertical_interrupted
                or r.act.cancelled() or not r.act.keys_released() or st.holding
                or st.last_fix_at is None or not 0 <= now - st.last_fix_at <= r.bcfg.lost_fix_age_s
                or not all(math.isfinite(v) for v in (*st.position, st.position_sigma)) or brain._lost(now, st)):
            self.close_deferred(st)
        brain.begin_stationary_reconfirm(now, st, deferred_altitude=True)
        deferred.update(recover_started=now, recover_until=brain._recovery_deadline, recovery_leg=brain.leg(target))
        r._event(dict(event='aa_deferred_altitude_reconfirm', at=now, cursor=target, reason=reason,
                      deadline=brain._reconfirm['deadline'], hard_deadline=brain._recovery_deadline))

    def build_active_guard(self, action, pre_brake_deadline=None):
        """Unified lock-level & watchdog guard shared by all 4 mobile vertical paths."""
        r = self.r

        def guarded():
            now_perf = r.clock.perf_counter()
            if (pre_brake_deadline is not None and not action.get('down_confirmed')
                    and now_perf >= pre_brake_deadline):
                action['guard_failure'] = 'deferred_smooth_window_ended'
                return False
            reason = (
                'flight_guard' if not r._vertical_screen_guard() else
                'evidence_deadline' if now_perf >= action['evidence_until'] else
                None
            )
            if reason:
                action['guard_failure'] = reason
            return r._vertical is action and reason is None

        return guarded

    def check_deferred_safety(self, now, st, cmd):
        """Path 2 safety gate: preserve same-leg realignment before braking boundary, close otherwise."""
        r = self.r
        deferred = r._deferred_takeoff_climb
        if deferred is None:
            return
        target_cursor = deferred.get('target_cursor', deferred['index'] + 1)
        wp = r.brain.target
        stop_reason = getattr(r.brain, '_stop_reason', None)
        past_boundary = self.past_brake_boundary(r.clock.perf_counter(), st, target_cursor)
        same_leg_realign = (
            r.brain.cursor == target_cursor
            and r.brain.phase in ('stopping', 'stopped')
            and getattr(r.brain, '_after_stop', None) == ALIGN
            and stop_reason in ('large_turn_stop', 'realign', 'pivot_reconfirm')
            and wp is not None
            and not past_boundary
        )
        recovering = 'recover_until' in deferred
        if recovering and (now >= deferred['recover_until'] or r.brain.cursor != target_cursor or past_boundary
                           or r.brain.leg(target_cursor) != deferred['recovery_leg']):
            self.close_deferred(st, cmd)
        if recovering and not st.holding and not cmd.request and (cmd.hold or cmd.yaw_pixels):
            if r._envelope(st) != 'ok':
                self.close_deferred(st, cmd)
            world = r._world_airborne()
            if (world is None or world.stamp <= deferred['recover_started']
                    or not r._current_arrow(now, st)):
                return Command()
        if self.recovery_enabled() and wp is not None and r.brain.cursor == target_cursor and not past_boundary:
            if cmd.request == 'anchor' and cmd.reason == 'stuck' and r.brain.phase == 'anchor':
                self.begin_stopped_recovery(now, st, 'stuck')
                return Command()
            if (not recovering and not cmd.request and r.brain.phase in ('stopping', 'stopped')
                    and r.brain._after_stop == 'anchor' and stop_reason == 'stuck'):
                return  # 先完成原来的刹车和停稳，再在收到重锚请求时取证。
        if (r.brain.cursor != target_cursor
                or past_boundary
                or (r.brain.phase not in (ALIGN, 'pivot', CRUISE) and not same_leg_realign)
                or cmd.request):
            self.close_deferred(st, cmd)

    def admit_and_check_active_safety(self, now, st, cmd):
        """Path 1 & Path 4 safety gate: admit transit offer and verify active/queued vertical hold."""
        r = self.r
        offer = getattr(r, '_vertical_offer', None)
        if offer:
            r._queue_vertical(offer, st)
            r._vertical_offer = None
        if not (getattr(r, '_vertical', None) or getattr(r, '_vertical_queue', None)):
            return False
        if not cmd.hold or cmd.brake or cmd.request or r.brain.phase != CRUISE:
            r._vertical_failure('navigation_interrupted')
        actual = r.clock.perf_counter()
        reason = r._live_vertical_evidence(actual, st, age=4.)
        if reason == 'current_arrow_missing' and r._vertical:
            cmd.yaw_pixels = 0
        elif reason:
            r._vertical_failure(reason)
        until = r._vertical['evidence_until'] if r._vertical else r._vertical_source_deadline(st)
        need_room = r._vertical is None or r._vertical['release_seen_at'] is None
        reason = r._vertical_path_block(actual, st, until, cmd=cmd, need_room=need_room)
        if reason:
            r._vertical_failure(reason)
        return True

    def try_dispatch_deferred(self, now, st, cmd, *, cruise_aligned):
        """Path 2 dispatch: post-yaw braking check + unified lock-level braking deadline."""
        r = self.r
        deferred = r._deferred_takeoff_climb
        if deferred is None:
            return False
        target_cursor = deferred.get('target_cursor', deferred['index'] + 1)
        if not (r.act.holding and cmd.hold and not cmd.brake and not cmd.request
                and r.brain.phase == CRUISE and r.brain.cursor == target_cursor
                and r._vertical is None and not r._vertical_queue and cruise_aligned
                and st.hold_seconds >= 0.6 and st.speed >= 3.0 * r.units):
            return False
        actual = r.clock.perf_counter()
        recovery_deadline = deferred.get('recover_until', math.inf)
        if actual >= recovery_deadline or self.past_brake_boundary(actual, st, target_cursor):
            self.close_deferred(st)
        continuation = replace(cmd, continue_only=True, yaw_pixels=0)
        if (r._live_vertical_evidence(actual, st, age=4.) is None
                and r._vertical_path_block(actual, st, r._vertical_source_deadline(st),
                                           cmd=continuation) is None):
            brake_dl = self.brake_deadline(st, target_cursor)
            if recovery_deadline < math.inf:
                brake_dl = min(brake_dl if brake_dl is not None else math.inf, recovery_deadline)
            r._queue_deferred_climb(st)
            if r._vertical_queue and brake_dl is not None:
                r._vertical_queue[-1]['pre_dispatch_brake_deadline'] = brake_dl
            r._start_vertical(now, st, continuation)
            return True
        return False

    def try_dispatch_terrain_boost(self, now, st, cmd, *, cruise_aligned):
        """Path 3 dispatch: 3D terrain boost gated by the exact same braking-boundary & path checks."""
        r = self.r
        if not (r._terrain_alt is not None and r._terrain_alt.enabled
                and not getattr(r.task, '_patrol_recorded_path', False)
                and r.act.holding and cmd.hold and not cmd.brake and not cmd.request
                and r.brain.phase == CRUISE and r._vertical is None and not r._vertical_queue
                and r._deferred_takeoff_climb is None
                and cruise_aligned and st.hold_seconds >= 0.8 and st.speed >= 4.0 * r.units):
            return False
        actual = r.clock.perf_counter()
        if r._live_vertical_evidence(actual, st, age=4.) is not None:
            return False
        if self.past_brake_boundary(actual, st, r.brain.cursor):
            return False
        hit = r._terrain_alt.check_cruise_clearance(now, st.position, st.arrow_heading)
        if hit is None:
            return False
        boost_s, clearance_m, ahead_g = hit
        r.auto_report['terrain_altitude_loop'] = r._terrain_alt.summary()
        continuation = Command(hold=True, continue_only=True)
        if (not r._room(st, r.brain.cursor, boost_s + 0.35)
                or r._vertical_path_block(actual, st, r._vertical_source_deadline(st),
                                          cmd=continuation) is not None):
            return False
        r.task.log_info(
            f"3D 地形闭环前瞻净空 {clearance_m:.1f}m < 12m（前方地表 {ahead_g:.1f}m），自动边飞边补升 {boost_s:.1f}s",
            notify=True,
        )
        r._sdiag('anomaly_cruise_boost', cursor=r.brain.cursor, st=st,
                 extra=dict(boost_s=boost_s, clearance_m=round(clearance_m, 1), ahead_g=round(ahead_g, 1)))
        brake_dl = self.brake_deadline(st, r.brain.cursor)
        offer = dict(
            cursor=r.brain.cursor,
            proof=st.last_fix_at,
            seconds=float(boost_s),
            epoch=r.act.stats['holds'],
            max_seconds=r.flight.MAX_ROUTE_VERTICAL_HOLD_SECONDS,
            is_terrain_boost=True,
            clearance_m=clearance_m,
            ahead_ground_z=ahead_g,
        )
        if brake_dl is not None:
            offer['pre_dispatch_brake_deadline'] = brake_dl
        r._queue_vertical(offer, st)
        r._start_vertical(now, st, continuation)
        return True
