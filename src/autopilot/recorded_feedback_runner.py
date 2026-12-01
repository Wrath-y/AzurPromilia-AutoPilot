"""录制派生的AA跟线入口：单次TP、单个执行器和独立辅助键租约。"""
from __future__ import annotations

from dataclasses import replace
import math

from src.autopilot.aa_brain import AABrain
from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.brain import Command, CRUISE
from src.map.geometry import Point
from src.map.recorded_route_edit import project
from src.map.wasd_navigation import NavigationError
from src.tasks.recorded_feedback import LegClock
from src.tasks.input_track_replay import Owner


class FeedbackOwner(Owner):
    evidence_until = -math.inf

    def check(self, *, focus=True):
        with self.lock:
            self.valid_until = min(self.deadline, self.evidence_until) if self.held or self.submitting else self.deadline
        return super().check(focus=focus)


class RecordedFeedbackRunner(AAPatrolRunner):
    def __init__(self, task, controller, route, origin, error, *, start_counter, auxiliary_io=None, **kwargs):
        self._auxiliary_io = auxiliary_io
        self.source_route = route.to_dict() if hasattr(route, 'to_dict') else route
        self.feedback_legs = project(self.source_route)
        if not self.feedback_legs or any(leg.phase == 'unknown' or leg.gap for leg in self.feedback_legs):
            raise NavigationError('派生录制含未确认空地阶段或真实采样缺口，不能开始跟线')
        self._leg_clock = None
        self._leg_index = None
        self._feedback_owner = self._feedback_io = None
        self._feedback_pending = {}
        self._feedback_reports = []
        self._feedback_completed = set()
        self._consumed_gestures = set()
        self._takeoff_consumed = None
        entries = []
        first = self.source_route['waypoints'][0]
        if first.get('departure_ref'):
            entries.append(dict(first, point_id=first['id'], kind='waypoint'))
        else:
            origin_xy = self.feedback_legs[0].start
            entries.append(dict(point_id='feedback-origin', x=origin_xy[0], y=origin_xy[1],
                                altitude_seconds=0., kind='waypoint'))
        for i, leg in enumerate(self.feedback_legs):
            entries.append(dict(point_id=f'feedback-{i}', x=leg.end[0], y=leg.end[1], name='',
                                kind='waypoint', altitude_seconds=0., must_reach=False,
                                ground_arrival=leg.phase == 'ground', _feedback_index=i))
        super().__init__(task, controller, entries, origin, error, start_counter=start_counter, **kwargs)
        self.auto_report.update(execution_mode='derived_feedback', implementation='recorded-feedback-v1',
            source_digest=self.source_route['recorded_edit']['source_digest'],
            height_source='air_input_seconds', raw_mouse_replayed=False, feedback_actions=self._feedback_reports)
        # 每个源动作边界须先完成本地进度账本。无动作密集点沿用AA的连续过点。
        for i, entry in enumerate(self.route):
            if '_feedback_index' in entry:
                leg = self.feedback_legs[entry['_feedback_index']]
                active = leg.boundary or any(a['key'] in ('Space', 'Ctrl') for a in leg.intervals)
                if active or leg.length < 1e-7:
                    self.waypoints[i] = replace(self.waypoints[i], has_action=True)

    def _depart(self):
        position, sigma, departure = super()._depart()
        if self.cursor < len(self.route):
            leg = self.feedback_legs[self.route[self.cursor].get('_feedback_index', 0)]
            if leg.phase == 'air' and not self.task._patrol_flight_state('derived_departure'):
                from src.map.input_origin import track_origin
                source = next((a for a in self.source_route['input_track']['intervals']
                    if a['key'] == 'Space' and a['phase'] in ('air', 'takeoff')), None)
                first_origin = track_origin(self.source_route['input_track'])
                explicit = source is not None and source['phase'] == 'takeoff'
                confirmed = self.source_route.get('departure_input') == 'ground_space_confirmed'
                if source is None or not (explicit or confirmed) or (
                        first_origin is not None and source['start'] - first_origin.source_start > 5.):
                    raise NavigationError('派生录制起步缺少已确认的原始起飞Space；不会把后续爬升当起飞')
                self._source_takeoff(source)
        return position, sigma, departure

    def _source_takeoff(self, source):
        if source['id'] in self._consumed_gestures:
            return
        task = self.task
        task._patrol_budget()
        duration = source['end'] - source['start']
        if source['phase'] == 'air':
            duration = min(duration, .45)
            source = dict(source, end=source['start'] + duration)
        if not 0 < duration <= 15.:
            raise NavigationError('原始起飞Space时长无效')
        row = dict(source_id=source['id'], phase='takeoff', seconds=duration,
                   status='started', raw_mouse_replayed=False)
        self._feedback_reports.append(row)
        # 首个空中长按只借原区间前0.45秒建立起飞；余量随空间进度完成，不整段提前爬升。
        group = [source]
        if source['phase'] == 'takeoff':
            for following in self.source_route['input_track']['intervals']:
                if (following['phase'] == 'takeoff' and following['key'] == 'Space'
                        and following['segment'] == source['segment']
                        and 0 <= following['start'] - group[-1]['end'] <= .35
                        and following['id'] not in self._consumed_gestures):
                    group.append(following)
        self._consumed_gestures.update(item['id'] for item in group)
        if task._flight.release_all() is not True:
            raise NavigationError('原始起飞前松键未确认')
        for i, item in enumerate(group):
            if i:
                task.sleep(max(0., item['start'] - group[i - 1]['end']))
            if not task._flight.hold(task._flight.takeoff_key, item['end'] - item['start'],
                                     screen_guard=task._patrol_world_guard):
                row['status'] = 'dispatched_or_unknown'
                raise NavigationError('原始起飞Space未完成；不重发')
        if not task._patrol_flight_state('derived_source_takeoff_after'):
            row['status'] = 'dispatched_or_unknown'
            raise NavigationError('原始起飞Space后未确认飞行状态')
        self._takeoff_consumed = source
        row['status'] = 'completed'

    def _start(self, position, sigma, departure):
        super()._start(position, sigma, departure)
        from src.tasks.input_track_replay import ForegroundIO
        from src.tasks.input_track_policy import RECORDED_V32
        self._feedback_io = self._auxiliary_io or ForegroundIO(self.task)
        self._feedback_io.idle()
        self._feedback_owner = FeedbackOwner(self._feedback_io, self._feedback_allowed,
            self.task._patrol_deadline, clock=self.clock.perf_counter, policy=RECORDED_V32)
        self._feedback_owner.valid_until = self.task._patrol_deadline
        self._feedback_owner.watcher.start()

    def _feedback_allowed(self):
        owner = self._feedback_owner
        return (owner is not None and self._feedback_io.allowed() and
                self.task._wasd_context == self._context and
                (not owner.held or self.clock.perf_counter() < owner.valid_until))

    def _current_leg(self, now):
        if self.brain.cursor >= len(self.route):
            return None
        entry = self.route[self.brain.cursor]
        index = entry.get('_feedback_index')
        if index is None:
            return None
        if self._leg_clock is None or self._leg_index != index:
            if self._leg_clock is not None and (not self._leg_clock.complete(now)
                    or any(item[0] is self._leg_clock for item in self._feedback_pending.values())):
                raise NavigationError('派生区间升降未完成，不能跨过源进度边界')
            self._leg_index = index
            leg = self.feedback_legs[index]
            consumed = self._takeoff_consumed
            credit = 0.
            if consumed is not None and consumed['phase'] == 'air':
                start, end = max(leg.start_t, consumed['start']), min(leg.end_t, consumed['end'])
                credit = max(0., end - start)
            if credit and leg.net_seconds is not None:
                leg = replace(leg, net_seconds=leg.net_seconds - credit)
                credit = 0.
            self._leg_clock = LegClock(leg, now)
            if credit:
                self._leg_clock.credit('Space', credit)
        return self._leg_clock

    def _credit_releases(self):
        owner = self._feedback_owner
        if owner is None:
            return
        if not owner.held and not self._feedback_pending:
            owner.valid_until = self.task._patrol_deadline
        owner.check()
        for key, (clock, started, until) in tuple(self._feedback_pending.items()):
            if key in owner.held:
                continue
            row = {}
            owner.release_receipt(key, row, until)
            if row.get('state') != 'sent':
                raise NavigationError('派生升降松键未确认，不重发')
            actual = max(0., row['send_at'] - started)
            clock.credit(key, actual)
            self._feedback_reports.append(dict(key=key, start_t=clock.leg.start_t,
                end_t=clock.leg.end_t, held_seconds=actual, status='completed', release=row))
            del self._feedback_pending[key]

    def _vertical_tick(self, now, st, *, endpoint=False):
        clock = self._current_leg(now)
        if clock is None or clock.leg.phase != 'air':
            return False
        owner = self._feedback_owner
        if owner is None:
            return False
        # 只有当前原生定位和世界证据续租；计划点、旧末点和历史缓存均不续期。
        world = self._world_airborne()
        fresh = (world is not None and st.last_fix_at is not None and
                 now - st.last_fix_at <= .8 and self._tick_frame_fresh(now) and
                 any(f['source'] == 'sift' and f['captured_at'] == st.last_fix_at
                     for f in self.est.recent_fixes))
        if fresh:
            owner.evidence_until = min(world.stamp + self.guard.max_age, st.last_fix_at + .8,
                                       self._control_frame_stamp + .8)
            owner.valid_until = owner.evidence_until
        self._credit_releases()
        if fresh:
            native = next(f for f in reversed(self.est.recent_fixes) if f['source'] == 'sift'
                          and f['captured_at'] == st.last_fix_at)
            clock.observe(native['position'])
        deficit = clock.deficits(now, endpoint=endpoint)
        permitted_phase = self.brain.phase in (CRUISE, 'action') and self.brain._recovery_deadline is None
        if fresh and permitted_phase:
            from src.map.input_timeline import Edge
            for key, due in deficit.items():
                if key in self._feedback_pending or due <= .005:
                    continue
                duration = min(.12, due)
                at = self.clock.perf_counter()
                edge = Edge(0., 'down', key, until=duration)
                row = {}
                if self.clock.perf_counter() >= owner.evidence_until:
                    break
                owner.valid_until = owner.evidence_until
                owner.apply(edge, at, row, phase_ok=lambda: self._world_airborne() is not None,
                    admission=lambda _: owner.evidence_until)
                self._feedback_pending[key] = clock, row['send_at'], at + duration
        pending = any(c is clock for c, _, _ in self._feedback_pending.values())
        return pending or not clock.complete(now)

    def _decide(self, now, st):
        clock = self._current_leg(now)
        if clock is not None:
            pending_takeoff = [a for a in clock.leg.intervals if a['phase'] == 'takeoff'
                               and a['id'] not in self._consumed_gestures]
            if pending_takeoff:
                self._halt()
                self._consume_boundary(clock.leg, phases=('takeoff',))
                self._resume()
                return Command(reason='derived_takeoff_handoff')
            self._vertical_tick(now, st)
            # 净升降进度跟不上水平时短暂停前进，保持当前位置观测和辅助键时钟。
            deficit = clock.deficits(now)
            if (clock.leg.length > 1e-7 and max(deficit.values(), default=0.) > .2
                    and self.brain.phase == CRUISE):
                return Command(hold=False, reason='derived_vertical_progress')
        if self.brain.phase == 'action':
            return Command(request='action', reason='derived_progress_pending')
        return super()._decide(now, st)

    def _action(self):
        index = self.brain.cursor
        if '_feedback_index' not in self.route[index]:
            return super()._action()
        now = self.clock.perf_counter()
        st = self.est.state(now)
        clock = self._current_leg(now)
        self.act.release()
        if clock.leg.boundary and index not in self._feedback_completed:
            self._halt()
            self._consume_boundary(clock.leg)
            self._feedback_completed.add(index)
            self._resume()
            return
        if self._vertical_tick(now, st, endpoint=True):
            return
        self._feedback_completed.add(index)
        self.brain.on_action_done(now)
        self._leg_clock = None
        self._leg_index = None
        self._stage = None

    def _consume_boundary(self, leg, *, phases=('takeoff', 'landing')):
        for clipped in leg.intervals:
            if clipped['phase'] not in phases or clipped['id'] in self._consumed_gestures:
                continue
            action = next(a for a in self.source_route['input_track']['intervals'] if a['id'] == clipped['id'])
            if action['phase'] == 'takeoff':
                self._source_takeoff(action)
            else:
                self._consumed_gestures.add(action['id'])
                duration = action['end'] - action['start']
                if self.task._flight.release_all() is not True:
                    raise NavigationError('录制落地前松键未确认')
                if not self.task._flight.hold(self.task._flight.descend_key, duration,
                                              screen_guard=self.task._patrol_ground_guard):
                    raise NavigationError('原始落地Ctrl未完成；不重发')
                if self.task._patrol_flight_state('derived_source_landing_after'):
                    raise NavigationError('原始落地动作后仍在空中；不开始步行')
                self._feedback_reports.append(dict(source_id=action['id'], phase='landing',
                    seconds=duration, status='completed', raw_mouse_replayed=False))

    def _walk_ground(self, measurement, error):
        saved = self.cursor
        task = self.task
        # 起始地面段同样使用源边界入口，不能走旧隐含起飞。
        while self.cursor < len(self.route) and self.route[self.cursor].get('ground_arrival'):
            self._before_ground_leg(self.cursor)
            measurement, error = task._patrol_walk_leg(self.controller, None, self.route,
                                                       self.cursor, measurement, error)
            self._record_pass(dict(point_id=self.route[self.cursor]['point_id'], kind='ground_walk', cursor=self.cursor))
            self.cursor += 1
        if self.cursor < len(self.route):
            self._takeoff_after_ground(self.route[self.cursor - 1], self.cursor - 1, measurement)
        self.auto_report['ground_legs'] = dict(walked=self.cursor - saved)
        return measurement, error

    def _before_ground_leg(self, index):
        self._consume_boundary(self.feedback_legs[self.route[index]['_feedback_index']], phases=('landing',))

    def _takeoff_after_ground(self, entry, index, measurement):
        source = next((a for a in self.source_route['input_track']['intervals']
            if a['phase'] == 'takeoff' and a['id'] not in self._consumed_gestures
            and a['start'] <= self.feedback_legs[self.route[self.cursor]['_feedback_index']].end_t), None)
        if source is None:
            raise NavigationError('陆行之后缺少原始起飞手势，不补隐含起飞')
        self._source_takeoff(source)

    def _ground_handoff(self):
        if self._feedback_owner is not None:
            self._credit_releases()
            if self._feedback_owner.held or self._feedback_pending:
                raise NavigationError('陆行交接前派生升降尚未松开')
            self._feedback_owner.valid_until = self.task._patrol_deadline
        return super()._ground_handoff()

    def _stationary_reason(self, index):
        return 'point_not_eligible'  # 辅助键由源进度账本调度，不能再叠普通到点升降。

    def _shutdown(self):
        try:
            if self._feedback_owner is not None:
                self._feedback_owner.close()
            if self._feedback_io is not None:
                self._feedback_io.close()
        finally:
            super()._shutdown()


def follow_recorded_feedback(task, controller, learning, route, origin, error, *, start_counter):
    learning.reset()
    return RecordedFeedbackRunner(task, controller, route, origin, error,
                                  start_counter=start_counter).run()
