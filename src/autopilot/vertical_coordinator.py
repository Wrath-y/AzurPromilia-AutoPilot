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

    def build_active_guard(self, action, pre_brake_deadline=None):
        """Unified lock-level & watchdog guard shared by all 4 mobile vertical paths."""
        r = self.r

        def guarded():
            now_perf = r.clock.perf_counter()
            if (pre_brake_deadline is not None and not action.get('down_confirmed')
                    and now_perf >= pre_brake_deadline):
                action['guard_failure'] = 'deferred_smooth_window_ended'
                return False
            # 已派发的边飞边调一口气走完固定时长，不再因定位/箭头证据到期中途打断
            reason = (
                'flight_guard' if not r._vertical_screen_guard() else
                'evidence_deadline' if (not action.get('down_confirmed') and now_perf >= action['evidence_until']) else
                None
            )
            if reason:
                action['guard_failure'] = reason
            return r._vertical is action and reason is None

        return guarded

    def check_deferred_safety(self, now, st, cmd):
        """Path 2 safety gate: preserve same-leg realignment before braking boundary, fallback safely otherwise."""
        r = self.r
        deferred = r._deferred_takeoff_climb
        if deferred is None:
            return False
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
        if (r.brain.cursor != target_cursor
                or past_boundary
                or (r.brain.phase not in (ALIGN, 'pivot', CRUISE) and not same_leg_realign)
                or cmd.request):
            if cmd.brake and r.act.holding:
                released_at = r.clock.perf_counter()
                tapped = r.act.brake()
                if tapped and r.est is not None and hasattr(r.est, 'on_brake'):
                    r.est.on_brake(released_at, getattr(r, 'brake_seconds', 0.12) + 0.06)
            r._queue_deferred_climb(st)
            item = r._vertical_queue.popleft()
            r._fallback_vertical_to_stationary(
                index=item['cursor'],
                seconds=item['seconds'],
                reason='deferred_smooth_window_ended',
                held_seconds=0.0,
                action_id=None if item.get('is_terrain_boost') else r.route[item['cursor']].get('_single_vertical_action'),
                is_terrain_boost=bool(item.get('is_terrain_boost')),
                record=item['record'],
            )
            return True
        return False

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
        elif reason == 'flight_guard':
            return self._fallback_active_or_queued('flight_guard')
        elif reason:
            r._vertical_failure(reason)
        until = r._vertical['evidence_until'] if r._vertical else r._vertical_source_deadline(st)
        need_room = r._vertical is None or r._vertical['release_seen_at'] is None
        reason = r._vertical_path_block(actual, st, until, cmd=cmd, need_room=need_room)
        if reason == 'vertical_stopping_room':
            return self._fallback_active_or_queued('vertical_stopping_room')
        if reason:
            r._vertical_failure(reason)
        return True

    def _fallback_active_or_queued(self, reason):
        """Release active/queued smooth vertical hold and safely finish remaining delta in stationary hover."""
        r = self.r
        action = getattr(r, '_vertical', None)
        if action is not None:
            r.flight.release_all()
            receipt = r.flight.vertical_hold_snapshot(action['token'])
            if receipt is None or not receipt.release_confirmed or getattr(r.flight, '_held_keys', None):
                r._vertical_failure(reason)
            held_s = float(receipt.held_seconds or 0.0)
            r._fallback_vertical_to_stationary(
                index=action['cursor'],
                seconds=action['seconds'],
                reason=reason,
                held_seconds=held_s,
                action_id=action['record'].get('action_id'),
                is_terrain_boost=bool(action.get('is_terrain_boost')),
                record=action['record'],
                allow_reset_cancel=(reason == 'flight_guard'),
            )
            return 'fallback'
        item = r._vertical_queue.popleft()
        r._fallback_vertical_to_stationary(
            index=item['cursor'],
            seconds=item['seconds'],
            reason=reason,
            held_seconds=0.0,
            action_id=None if item.get('is_terrain_boost') else r.route[item['cursor']].get('_single_vertical_action'),
            is_terrain_boost=bool(item.get('is_terrain_boost')),
            record=item['record'],
            allow_reset_cancel=(reason == 'flight_guard'),
        )
        return 'fallback'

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
        if self.past_brake_boundary(actual, st, target_cursor):
            r._queue_deferred_climb(st)
            item = r._vertical_queue.popleft()
            r._fallback_vertical_to_stationary(
                index=item['cursor'],
                seconds=item['seconds'],
                reason='deferred_smooth_window_ended',
                held_seconds=0.0,
                action_id=None if item.get('is_terrain_boost') else r.route[item['cursor']].get('_single_vertical_action'),
                is_terrain_boost=bool(item.get('is_terrain_boost')),
                record=item['record'],
            )
            return True
        continuation = replace(cmd, continue_only=True, yaw_pixels=0)
        if (r._live_vertical_evidence(actual, st, age=4.) is None
                and r._vertical_path_block(actual, st, r._vertical_source_deadline(st),
                                           cmd=continuation) is None):
            brake_dl = self.brake_deadline(st, target_cursor)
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
        continuation = Command(hold=True, continue_only=True)
        if (not r._room(st, r.brain.cursor, boost_s + 0.35)
                or r._vertical_path_block(actual, st, r._vertical_source_deadline(st),
                                          cmd=continuation) is not None):
            return False
        r.auto_report['terrain_altitude_loop'] = r._terrain_alt.summary()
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
        )
        if brake_dl is not None:
            offer['pre_dispatch_brake_deadline'] = brake_dl
        r._queue_vertical(offer, st)
        r._start_vertical(now, st, continuation)
        return True
