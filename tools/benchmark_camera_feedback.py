"""反馈控制小场离线基准；仅执行 SimFlight，结果只写系统临时目录。

适配契约：位置、角色和 vx/vy 拟合只使用原 capture 帧，camera 使用已派发
mouse 的积分预测。核心单位为米，物理单位为 3.2768/m。新 capture 才 step，
W 授权截止时间及输入心跳在 processing 内独立生效；新命令要求测量年龄<=.75s。中间段必须先捕获中心，
后 turn_acquired 才换段；最终段要求两新帧实测速上界<=.5、W 已松且中心捕获。
truth 只用于事后评分/捕获诊断，绝不参与控制；最终继续采一秒惯性。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.map.geometry import Point
from tools.camera_navigation_benchmark_sim import HistorySensor, SimClock, SimFlight, SimPhysics

UNITS = 3.2768
SPEED_MPS = 9.07
SEED = 4829
CAPTURE_CADENCE = .15
FRAME_AGE = .08
FIT_WINDOW = 1.2
TRUTH_INTERVAL = .05
BRAKE_SECONDS = .12
LIMITS = dict(duration_seconds=180., waypoint_range_m=12., stop_center_m=3.,
              straight_p95_m=5., straight_peak_m=10., corner_corridor_m=15.,
              recovery_seconds=30., crossings_per_leg=4, path_ratio=2.5,
              path_slack_m=40.)


@dataclass(frozen=True)
class Profile:
    name: str
    turn_rate: float
    role_lag: float
    processing: float
    noise_m: float = 0.
    heading_noise_deg: float = 0.
    drop_probability: float = 0.


PROFILES = {
    'clean': Profile('clean', 32., .15, .1),
    'slow_holdout': Profile('slow_holdout', 25., .35, .5, .35, 1., .03),
}


@dataclass(frozen=True)
class Scenario:
    name: str
    points: tuple[tuple[float, float], ...]
    initial: tuple[float, float] = (0., 0.)
    turn_degrees: float = 0.


def _turn_endpoint(angle):
    return (80. + 80. * math.cos(math.radians(angle)), 80. * math.sin(math.radians(angle)))


SCENARIOS = {
    'straight_offset': Scenario('straight_offset', ((0., 0.), (120., 0.)), (0., 12.)),
    'corner90': Scenario('corner90', ((0., 0.), (80., 0.), (80., 80.)), turn_degrees=90.),
    'hairpin125': Scenario('hairpin125', ((0., 0.), (80., 0.), _turn_endpoint(125.)), turn_degrees=125.),
    'hairpin180': Scenario('hairpin180', ((0., 0.), (80., 0.), (0., 0.)), turn_degrees=180.),
}


def angle_error(a, b):
    return abs((a - b + 180.) % 360. - 180.)


def segment_metrics(position, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    along = ((position[0] - start[0]) * dx + (position[1] - start[1]) * dy) / length
    cross = ((position[0] - start[0]) * -dy + (position[1] - start[1]) * dx) / length
    finite = math.hypot(cross, max(0., -along, along - length))
    return along, cross, finite


def percentile(values, fraction):
    if not values:
        return math.inf
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]


class PositionVelocityFit:
    """只拟合不同采集时刻的位置；残差/时间跨度不足时显式拒绝可信速度。"""
    def __init__(self):
        self.samples = []

    def observe(self, frame):
        if frame.dropped:
            return dict(vx=0., vy=0., quality='invalid', error=math.inf, residual_m=None,
                        samples=len(self.samples), reason='dropped_capture')
        t = frame.stamp
        if not self.samples or t > self.samples[-1][0] + 1e-8:
            self.samples.append((t, frame.position.x / UNITS, frame.position.y / UNITS))
        self.samples = [row for row in self.samples if t - row[0] <= FIT_WINDOW + 1e-8]
        span = self.samples[-1][0] - self.samples[0][0]
        if len(self.samples) < 3 or span < .3 - 1e-8:
            return dict(vx=0., vy=0., quality='invalid', error=math.inf, residual_m=None,
                        samples=len(self.samples), reason='insufficient_capture_span')
        mean_t = statistics.fmean(row[0] for row in self.samples)
        mean_x = statistics.fmean(row[1] for row in self.samples)
        mean_y = statistics.fmean(row[2] for row in self.samples)
        denominator = sum((row[0] - mean_t) ** 2 for row in self.samples)
        vx = sum((row[0] - mean_t) * (row[1] - mean_x) for row in self.samples) / denominator
        vy = sum((row[0] - mean_t) * (row[2] - mean_y) for row in self.samples) / denominator
        residual = math.sqrt(statistics.fmean(
            (x - mean_x - vx * (stamp - mean_t)) ** 2 +
            (y - mean_y - vy * (stamp - mean_t)) ** 2
            for stamp, x, y in self.samples))
        error = 2. * residual / span
        valid = residual <= 1. and error <= 3.
        return dict(vx=vx, vy=vy, quality='measured' if valid else 'invalid', error=error,
                    residual_m=residual, samples=len(self.samples), span_seconds=span,
                    effective_velocity_at=mean_t, velocity_window_started_at=self.samples[0][0],
                    velocity_window_ended_at=self.samples[-1][0],
                    velocity_window_lag_seconds=t - mean_t,
                    reason='position_fit' if valid else 'untrusted_position_fit')


class IntentExecutor:
    """授权截止时间在处理耗时内部生效，下一次按 W 要求新采集的可信拟合。"""
    def __init__(self, flight, clock, *, brake_cooldown=3.):
        self.flight, self.clock = flight, clock
        self.brake_cooldown = brake_cooldown
        self.last_brake_started_at = None
        self.last_brake_completed_at = None
        self.brake_events = []
        self.hold_until = math.inf
        self.authorization_until = math.inf
        self.last_started_capture = -math.inf
        self.rearm_after = -math.inf
        self.camera_heading = 0.
        self.camera_history = [(clock.now, 0.)]
        self.timed_releases = []
        self.brake_until = math.inf
        self.brake_on_release = False
        clock.sample_deadlines.append(lambda: min(self.hold_until, self.brake_until))
        clock.observers.append(self.tick)

    def _begin_brake(self, reason):
        now = self.clock.now
        previous = self.last_brake_completed_at
        if (self.brake_until != math.inf or
                previous is not None and now - previous < self.brake_cooldown - 1e-8):
            self.brake_events.append(dict(event='brake_rejected', at=now, reason='cooldown',
                                          requested_by=reason))
            return False
        self.last_brake_started_at = now
        self.brake_events.append(dict(event='brake_started', at=now, reason=reason))
        return True

    def _complete_brake(self):
        self.last_brake_completed_at = self.clock.now
        self.brake_events.append(dict(event='brake_completed', at=self.clock.now))

    def tick(self, now):
        if now >= self.hold_until - 1e-8:
            self.flight.release_all()
            self.timed_releases.append(now)
            self.rearm_after = max(self.rearm_after, now)
            self.hold_until = math.inf
            if self.brake_on_release:
                # 只执行已批准动作，不读truth；与正式S共用冷却、完成账和.12s成本。
                if self._begin_brake('preauthorized_speed_deadline'):
                    self.flight.events.append(dict(event='S_tap', at=now, seconds=BRAKE_SECONDS,
                                                   reason='preauthorized_speed_deadline'))
                    self.brake_until = now + BRAKE_SECONDS
                self.brake_on_release = False
        if now >= self.brake_until - 1e-8:
            self.flight.physics.brake()
            self.brake_until = math.inf
            self._complete_brake()

    def captured_camera(self, stamp):
        return next(heading for at, heading in reversed(self.camera_history) if at <= stamp + 1e-8)

    def apply(self, intent, captured_at, quality, *, approved_at=None):
        flight = self.flight
        approved_at = self.clock.now if approved_at is None else approved_at
        if self.brake_until != math.inf:
            return False  # 已授权制动脉冲完成前不允许重按W或再派发鼠标。
        if not intent.hold_w or intent.brake_s:
            flight.release_all()
            self.hold_until = math.inf
            self.brake_on_release = False
        braked = False
        if intent.brake_s and self._begin_brake('controller_intent'):
            result = flight.cardinal_pulse('S', BRAKE_SECONDS, screen_guard=lambda: True)
            braked = result is not None and result.interruption_reason is None
            if braked:
                self._complete_brake()
        duration = intent.max_hold_seconds
        if intent.hold_w and not intent.brake_s and flight.direction_held and duration is not None:
            # 新授权缩短已有W时必须先注册时钟截止，yaw耗时内部也不能越界。
            if (not math.isfinite(duration) or duration <= 0. or not math.isfinite(approved_at) or
                    approved_at > self.clock.now or approved_at + duration <= self.clock.now + 1e-8):
                flight.release_all()
                self.hold_until = math.inf
                self.brake_on_release = False
            else:
                self.authorization_until = min(self.authorization_until, approved_at + duration)
                self.hold_until = min(self.hold_until, self.authorization_until)
                self.brake_on_release = (self.brake_on_release or
                                         bool(getattr(intent, 'brake_at_deadline', False)))
        delta = intent.yaw_delta_deg
        if abs(delta) > 1e-8:
            at = self.clock.now
            send = flight.camera_yaw_moving if flight.direction_held else flight.camera_yaw
            send(-delta * flight.physics.true_ppd, screen_guard=lambda: True)
            self.camera_heading = (self.camera_heading + delta) % 360.
            self.camera_history.append((at, self.camera_heading))
        if self.brake_until != math.inf:
            return braked  # yaw耗时内可能正好触发已授权S，禁止随后重新按W。
        if intent.hold_w and not intent.brake_s:
            duration = intent.max_hold_seconds
            if duration is not None and (not math.isfinite(duration) or duration <= 0. or
                                         not math.isfinite(approved_at) or approved_at > self.clock.now or
                                         approved_at + duration <= self.clock.now + 1e-8):
                flight.release_all()
                self.hold_until = math.inf
            elif (quality == 'measured' and captured_at > self.last_started_capture + 1e-8
                  and captured_at > self.rearm_after + 1e-8
                  and 0. <= self.clock.now-captured_at <= .75):
                already_held = flight.direction_held == 'W'
                previous_deadline = self.authorization_until if already_held else math.inf
                if not flight.start_direction('W', screen_guard=lambda: True):
                    return braked
                self.last_started_capture = captured_at
                # .75s是新测量可用于决策的年龄，不是每个已授权运动的强制松键时刻。
                # 已授权低速动作仍受纯核速度上界deadline；连续方向受独立输入心跳，
                # 不能因为慢处理只剩.02s测量寿命就永远熬不过角色起转延迟。
                guard_until = self.clock.now + flight.HEARTBEAT_SECONDS
                self.authorization_until = min(previous_deadline,
                                               approved_at + duration if duration is not None else math.inf)
                self.hold_until = min(guard_until, self.authorization_until)
                self.brake_on_release = (bool(getattr(intent, 'brake_at_deadline', False)) or
                                         already_held and self.brake_on_release)
            elif flight.direction_held:
                flight.refresh_direction(screen_guard=lambda: True)
        return braked


def turn_truth_evidence(truth, scenario, entry_angle_deg):
    """只用原路线和truth角色/位移界定转向；camera和控制标签都不是证据。"""
    epsilon = 1e-8
    result = []
    search_from = 0
    for corner in range(1, len(scenario.points) - 1):
        before, point, after = scenario.points[corner - 1:corner + 2]
        incoming_heading = math.degrees(math.atan2(point[1] - before[1], point[0] - before[0]))
        outgoing_heading = math.degrees(math.atan2(after[1] - point[1], after[0] - point[0]))
        outgoing_length = math.dist(point, after)
        arm = next((i for i in range(search_from, len(truth))
                    if math.dist((truth[i]['x'], truth[i]['y']), point) <= LIMITS['corner_corridor_m']), None)
        capture = next((i for i in range(search_from, len(truth))
                        if math.dist((truth[i]['x'], truth[i]['y']), point) <= LIMITS['stop_center_m']), None)

        def moving_role(i):
            if i <= search_from:
                return False
            a, b = truth[i - 1], truth[i]
            return (angle_error(b['role'], a['role']) > epsilon and
                    (a.get('W_held', False) or b.get('W_held', False)) and
                    math.hypot(b['x'] - a['x'], b['y'] - a['y']) > epsilon)

        start = None
        coverage = 'missing_corner_neighborhood'
        reason = 'no_actual_role_motion'
        if arm is not None:
            coverage = 'unknown_missing_role_motion'
            # 进圈时正在转角色则回溯完整连续运动，不在人为圆边界截断。
            motion = next((i for i in range(max(search_from + 1, arm), len(truth)) if moving_role(i)), None)
            if motion is not None:
                first = motion
                while first > search_from + 1 and moving_role(first - 1):
                    first -= 1
                start = first - 1
                coverage = 'complete' if start >= arm - 1 else 'incomplete_preentry_role_motion'
                reason = 'actual_role_change_with_w_displacement'
            # 进圈前已明显偏离入线/朝向时，baseline不能洗掉已发生的转向。
            preentry = [i for i in range(search_from + 1, arm + 1) if moving_role(i) and
                        (angle_error(truth[i]['role'], incoming_heading) > entry_angle_deg or
                         abs(segment_metrics((truth[i]['x'], truth[i]['y']), before, point)[1]) > LIMITS['stop_center_m'])]
            if preentry:
                first = preentry[0]
                while first > search_from + 1 and moving_role(first - 1):
                    first -= 1
                start = min(start if start is not None else first - 1, first - 1)
                coverage = 'incomplete_preentry_role_motion'
                reason = 'preentry_role_motion_backtracked_not_certified'
            elif (angle_error(truth[arm]['role'], incoming_heading) > entry_angle_deg or
                  abs(segment_metrics((truth[arm]['x'], truth[arm]['y']), before, point)[1]) >
                  LIMITS['straight_p95_m']):
                coverage = 'unknown_preentry_baseline_not_aligned'
                reason = 'entry_baseline_cannot_prove_preentry_coverage'
        acquired = None
        if capture is not None:
            for i in range(max(capture, search_from + 1), len(truth)):
                row = truth[i]
                along, cross, _ = segment_metrics((row['x'], row['y']), point, after)
                previous_along = segment_metrics((truth[i - 1]['x'], truth[i - 1]['y']), point, after)[0]
                if (0. <= along <= outgoing_length and abs(cross) <= LIMITS['stop_center_m'] and
                        angle_error(row['role'], outgoing_heading) <= entry_angle_deg and
                        along > previous_along + epsilon):
                    acquired = i
                    break
        if acquired is None and coverage == 'complete':
            coverage = 'unknown_missing_independent_exit_acquisition'
        terminal = None
        if acquired is not None:
            row = truth[acquired]
            along, cross, _ = segment_metrics((row['x'], row['y']), point, after)
            terminal = dict(t=row['t'], x=row['x'], y=row['y'], role=row['role'],
                            outgoing_along_m=along, outgoing_cross_m=cross,
                            role_error_deg=angle_error(row['role'], outgoing_heading),
                            reason='ordered_original_capture_finite_exit_role_alignment_and_progress')
        result.append(dict(cursor=corner, armed_at=None if arm is None else truth[arm]['t'],
                           original_capture_at=None if capture is None else truth[capture]['t'],
                           started_at=None if start is None else truth[start]['t'],
                           ended_at=truth[-1]['t'] if acquired is None else truth[acquired]['t'],
                           start_reason=reason, coverage=coverage, terminal_evidence=terminal))
        if acquired is not None:
            search_from = acquired
    return result


def evaluate(truth, scenario, arrivals, status, *, entry_angle_deg=10.):
    """独立真值验收；到达事件不能洗掉蛇形、绕圈、跳点及终点惯性。"""
    if not truth or any(not all(math.isfinite(row[key]) for key in ('t', 'x', 'y', 'vx', 'vy')) for row in truth):
        return dict(passed=False, failures=['nonfinite_or_empty_truth'], gates={})
    points = scenario.points
    role_evidence = turn_truth_evidence(truth, scenario, entry_angle_deg)
    acquired = scenario.name != 'straight_offset'
    acquired_at = truth[0]['t'] if acquired else None
    straight, corridor, by_leg = [], [], {}
    path_length = 0.
    bad_cursor = False
    last_cursor = 1
    score_leg = 1
    geometric_captures, geometric_handoffs = {}, []
    for i, row in enumerate(truth):
        cursor = row['cursor']
        if cursor < last_cursor or cursor > last_cursor + 1:
            bad_cursor = True
        last_cursor = cursor
        position = (row['x'], row['y'])
        # 评分几何与业务游标分离：先真实捕获原点，再向唯一相邻出段前进。
        # 不取全路线最近线，也不允许切换后回旧邻线洗掉蛇形/绕圈。
        if math.dist(position, points[score_leg]) <= LIMITS['stop_center_m']:
            geometric_captures.setdefault(score_leg, row['t'])
        if (score_leg < len(points) - 1 and score_leg in geometric_captures and
                row['t'] > geometric_captures[score_leg] and i):
            outgoing = segment_metrics(position, points[score_leg], points[score_leg + 1])
            previous = (truth[i - 1]['x'], truth[i - 1]['y'])
            previous_along = segment_metrics(previous, points[score_leg], points[score_leg + 1])[0]
            if (outgoing[0] > LIMITS['stop_center_m'] and outgoing[0] > previous_along + 1e-8 and
                    outgoing[2] <= LIMITS['corner_corridor_m']):
                geometric_handoffs.append(dict(corner=score_leg, t=row['t'],
                                                outgoing_along_m=outgoing[0], outgoing_cross_m=outgoing[1]))
                score_leg += 1
                if math.dist(position, points[score_leg]) <= LIMITS['stop_center_m']:
                    geometric_captures.setdefault(score_leg, row['t'])
        leg = score_leg
        along, cross, finite = segment_metrics(position, points[leg - 1], points[leg])
        if not acquired and abs(cross) <= LIMITS['straight_p95_m']:
            acquired, acquired_at = True, row['t']
        if acquired:
            corridor.append(finite)
            length = math.dist(points[leg - 1], points[leg])
            if scenario.name == 'straight_offset' or 15. <= along <= length - 15.:
                straight.append(abs(cross))
                by_leg.setdefault(leg, []).append(cross)
        if i:
            path_length += math.dist(position, (truth[i - 1]['x'], truth[i - 1]['y']))
    crossings = {}
    for leg, values in by_leg.items():
        signs = [1 if value > 1. else -1 for value in values if abs(value) > 1.]
        crossings[str(leg)] = sum(a != b for a, b in zip(signs, signs[1:]))
    ordered = [row.get('cursor') for row in arrivals] == list(range(1, len(points)))
    stop_errors = [math.dist((row['x'], row['y']), points[row['cursor']])
                   for row in arrivals if 0 < row.get('cursor', -1) < len(points)]
    stop_ok = ordered and all(error <= LIMITS['stop_center_m'] for error in stop_errors)
    sharp_turn_ok = True
    if scenario.turn_degrees >= 125.:
        turn = next((row for row in arrivals if row['cursor'] == 1), None)
        sharp_turn_ok = turn is not None and turn['speed'] < SPEED_MPS - 1e-6
    final_error = math.dist((truth[-1]['x'], truth[-1]['y']), points[-1])
    elapsed = truth[-1]['t'] - truth[0]['t']
    planned_length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    gates = dict(complete=status == 'complete', duration=elapsed <= LIMITS['duration_seconds'],
                 ordered_arrivals=ordered, zero_skipped=not bad_cursor,
                 ordered_geometric_captures=all(leg in geometric_captures for leg in range(1, len(points))),
                 adjacent_exit_handoffs=len(geometric_handoffs) == len(points) - 2,
                 turn_completion_evidence=all(any(arrival.get('cursor') == leg and
                                                  arrival.get('kind') == 'turn_acquired'
                                                  for arrival in arrivals)
                                              for leg in range(1, len(points) - 1)),
                 independent_role_acquisition=all(evidence['terminal_evidence'] is not None and
                     any(arrival.get('cursor') == evidence['cursor'] and
                         arrival.get('t', -math.inf) >= evidence['ended_at'] and
                         math.isfinite(arrival.get('role', math.nan)) and
                         angle_error(arrival['role'], math.degrees(math.atan2(
                             points[evidence['cursor'] + 1][1] - points[evidence['cursor']][1],
                             points[evidence['cursor'] + 1][0] - points[evidence['cursor']][0]))) <= entry_angle_deg
                         for arrival in arrivals) for evidence in role_evidence),
                 stop_center=stop_ok, final_settled_center=final_error <= LIMITS['stop_center_m'],
                 final_settled_speed=math.hypot(truth[-1]['vx'], truth[-1]['vy']) <= .5,
                 acquisition=acquired_at is not None and acquired_at - truth[0]['t'] <= LIMITS['recovery_seconds'],
                 straight_p95=percentile(straight, .95) <= LIMITS['straight_p95_m'],
                 straight_peak=max(straight, default=math.inf) <= LIMITS['straight_peak_m'],
                 corner_corridor=max(corridor, default=math.inf) <= LIMITS['corner_corridor_m'],
                 crossings=max(crossings.values(), default=0) <= LIMITS['crossings_per_leg'],
                 finite_path=path_length <= planned_length * LIMITS['path_ratio'] + LIMITS['path_slack_m'],
                 sharp_turn_not_fullspeed=sharp_turn_ok)
    return dict(passed=all(gates.values()), gates=gates,
                failures=[key for key, value in gates.items() if not value],
                elapsed_seconds=elapsed, path_length_m=path_length,
                straight_p95_m=percentile(straight, .95), straight_peak_m=max(straight, default=None),
                corner_corridor_peak_m=max(corridor, default=None), crossings_by_leg=crossings,
                stop_center_errors_m=stop_errors, final_error_m=final_error,
                geometric_capture_times=geometric_captures, geometric_handoffs=geometric_handoffs,
                independent_turn_evidence=role_evidence, entry_angle_deg=entry_angle_deg,
                initial_offset_m=abs(scenario.initial[1]),
                acquired_seconds=None if acquired_at is None else acquired_at - truth[0]['t'])


def audit_turn_budgets(truth, observations, budget, *, scenario=None, entry_angle_deg=10.):
    """独立真值只审计运行时60m承诺，绝不把整条直段当转弯或回灌控制。"""
    episodes = []
    active = None
    for record in observations:
        state = record['state']
        began = state.get('turn_started')
        key = (record['cursor'], began) if began is not None else None
        if active is not None and active['key'] != key:
            if not active['acquired']:
                active['ended_at'] = record['now']
            active = None
        if key is not None:
            if active is None:
                active = dict(key=key, cursor=record['cursor'], started_at=began,
                              ended_at=truth[-1]['t'], acquired=False)
                episodes.append(active)
            active['reported_raw_m'] = state.get('raw_turn_distance', state.get('turn_distance'))
            active['reported_lower_m'] = state.get('turn_distance_lower', state.get('turn_distance'))
            active['reported_upper_m'] = state.get('turn_distance_upper')
            if record['intent']['turn_acquired'] and not active['acquired']:
                active['ended_at'] = record['now']
                active['acquired'] = True
    for episode in episodes:
        total = 0.
        for a, b in zip(truth, truth[1:]):
            lo = max(a['t'], episode['started_at'])
            hi = min(b['t'], episode['ended_at'])
            if hi > lo and b['t'] > a['t']:
                total += math.hypot(b['x'] - a['x'], b['y'] - a['y']) * (hi - lo) / (b['t'] - a['t'])
        episode.pop('key')
        episode['truth_path_m'] = total
        episode['within_budget'] = total <= budget + 1e-8
    def path_in_ranges(ranges):
        merged = []
        for began, ended in sorted(ranges):
            if merged and began <= merged[-1][1]:
                merged[-1][1] = max(ended, merged[-1][1])
            else:
                merged.append([began, ended])
        total = 0.
        for a, b in zip(truth, truth[1:]):
            if b['t'] <= a['t']:
                continue
            overlap = sum(max(0., min(b['t'], end) - max(a['t'], start)) for start, end in merged)
            total += math.hypot(b['x'] - a['x'], b['y'] - a['y']) * overlap / (b['t'] - a['t'])
        return total, merged

    if scenario is None:
        # 旧调用只有reported范围，按同游标合并而不是重置后每段重获60m。
        audits = []
        for cursor in sorted({episode['cursor'] for episode in episodes}):
            selected = [episode for episode in episodes if episode['cursor'] == cursor]
            length, ranges = path_in_ranges([(episode['started_at'], episode['ended_at']) for episode in selected])
            audits.append(dict(cursor=cursor, union_ranges=ranges, union_truth_path_m=length,
                               within_budget=length <= budget + 1e-8))
        covered = bool(episodes)
        independent = []
    else:
        independent = turn_truth_evidence(truth, scenario, entry_angle_deg)
        audits = []
        covered = all(episode['coverage'] == 'complete' for episode in independent)
        for episode in independent:
            selected = [reported for reported in episodes if reported['cursor'] == episode['cursor']]
            reported_ranges = [(reported['started_at'], reported['ended_at']) for reported in selected]
            independent_ranges = ([] if episode['started_at'] is None else
                                  [(episode['started_at'], episode['ended_at'])])
            independent_length, _ = path_in_ranges(independent_ranges)
            reported_length, _ = path_in_ranges(reported_ranges)
            length, ranges = path_in_ranges(reported_ranges + independent_ranges)
            audits.append(dict(cursor=episode['cursor'], coverage=episode['coverage'],
                               independent_truth_path_m=independent_length,
                               reported_truth_path_m=reported_length, union_truth_path_m=length,
                               union_ranges=ranges, within_budget=length <= budget + 1e-8))
    return dict(budget_m=budget, episodes=episodes, independent_episodes=independent,
                corner_union_audits=audits, coverage_complete=covered,
                truth_within_budget=covered and all(audit['within_budget'] for audit in audits),
                scope='posthoc_truth_independent_role_motion_union_reported_ranges_not_game_safety_proof')


def make_simulation(scenario, profile):
    clock = SimClock()
    physics = SimPhysics(clock, speed=SPEED_MPS * UNITS, lag=profile.role_lag)
    physics.position = Point(scenario.initial[0] * UNITS, scenario.initial[1] * UNITS)
    physics.response_model = 'continuous_rate'
    physics.turn_rate = profile.turn_rate
    physics.coast_seconds = 4.8
    task = SimpleNamespace(clock=clock, physics=physics, _patrol_units=UNITS, history_sensor=None)
    task._flight = SimFlight(task, physics, clock)
    sensor = HistorySensor(task, cadence=CAPTURE_CADENCE, noise_m=profile.noise_m,
                           heading_noise_deg=profile.heading_noise_deg,
                           drop_probability=profile.drop_probability, seed=SEED,
                           truth_interval=TRUTH_INTERVAL)
    executor = IntentExecutor(task._flight, clock)
    return clock, physics, task, sensor, executor


def observation_uncertainty(profile):
    """二维各轴独立高斯的3σ径向统计界，不是确定性精度保证。"""
    return dict(position_error_m=3. * profile.noise_m,
                position_error_confidence=1. - math.exp(-4.5) if profile.noise_m else 1.,
                model='isotropic_gaussian_radial_3sigma_statistical_not_guaranteed',
                velocity_error_model='2*fit_residual/span; residual diagnostic, not guaranteed bound')


def run_case(scenario, profile, *, allow_s_brake=True):
    # 延迟导入纯核，指标/物理测试不依赖核心导入顺序。
    from src.map.camera_feedback_control import Config, ControlState, Observation, Reference, step

    source_paths = ('src/map/camera_feedback_control.py', 'src/map/camera_turn_geometry.py',
                    'tools/benchmark_camera_feedback.py', 'tools/camera_navigation_benchmark_sim.py')
    source_hashes = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                     for path in source_paths}
    core_sha256 = source_hashes[source_paths[0]]
    clock, physics, task, sensor, executor = make_simulation(scenario, profile)
    config = Config(cruise_speed=SPEED_MPS, acceleration_bound=SPEED_MPS / .9,
                    brake_deceleration=SPEED_MPS / 4.8,
                    delay_seconds=FRAME_AGE + CAPTURE_CADENCE + profile.processing,
                    response_delay_seconds=profile.role_lag, role_rate_deg=profile.turn_rate,
                    max_velocity_error=3., max_observation_age=.75,
                    capture_radius=LIMITS['stop_center_m'], switch_radius=LIMITS['waypoint_range_m'],
                    corridor_radius=LIMITS['corner_corridor_m'], turn_time_budget=180.,
                    turn_distance_budget=60., allow_s_brake=allow_s_brake)
    executor.brake_cooldown = config.brake_cooldown
    uncertainty = observation_uncertainty(profile)
    state = ControlState()
    fit = PositionVelocityFit()
    cursor = 1
    sensor.cursor = lambda: cursor
    # 首个真值样本由 sensor 构造时写入，补标控制起始段（不改物理）。
    sensor.truth[0]['cursor'] = cursor
    records, arrivals, captures = [], [], {}
    settled_captures = 0
    status, failure_reason, braked = 'timeout', None, False
    began = clock.now
    # HistorySensor 首帧兜底不能提前越过交付帧龄。
    clock.sleep(FRAME_AGE)
    last_frame = -math.inf
    while clock.now - began < LIMITS['duration_seconds'] - 1. - profile.processing - BRAKE_SECONDS - .03:
        frame = sensor.frame(clock.now - FRAME_AGE)
        if frame.stamp <= last_frame + 1e-8:
            clock.sleep(.01)
            continue
        last_frame = frame.stamp
        velocity = fit.observe(frame)
        clock.sleep(profile.processing)
        point = Point(frame.position.x / UNITS, frame.position.y / UNITS)
        observation = Observation(now=clock.now, captured_at=frame.stamp, position=point,
                                  role_heading_deg=frame.character, camera_heading_deg=executor.camera_heading,
                                  vx=velocity['vx'], vy=velocity['vy'],
                                  velocity_quality=velocity['quality'], velocity_error=velocity['error'],
                                  w_held=task._flight.direction_held == 'W', brake_applied=braked,
                                  position_measured=not frame.dropped,
                                  velocity_captured_at=velocity.get('effective_velocity_at'),
                                  velocity_window_started_at=velocity.get('velocity_window_started_at'),
                                  position_error=uncertainty['position_error_m'],
                                  brake_completed_at=executor.last_brake_completed_at)
        start, end = scenario.points[cursor - 1:cursor + 1]
        next_heading = None
        if cursor + 1 < len(scenario.points):
            following = scenario.points[cursor + 1]
            next_heading = math.degrees(math.atan2(following[1] - end[1], following[0] - end[0])) % 360.
        reference = Reference(cursor, Point(*start), Point(*end), next_heading)
        try:
            state, intent = step(state, observation, reference, config)
            braked = executor.apply(intent, frame.stamp, velocity['quality'], approved_at=observation.now)
        except (ValueError, RuntimeError) as exc:
            status, failure_reason = 'controller_error', str(exc)
            break
        geometric_captured = not frame.dropped and point.distance_to(Point(*end)) <= LIMITS['stop_center_m']
        records.append(dict(now=observation.now, captured_at=frame.stamp, cursor=cursor,
                            position_m=asdict(point), role_capture=frame.character,
                            observation=asdict(observation), state=asdict(state),
                            fit=velocity, intent=asdict(intent), geometric_captured=geometric_captured,
                            executor_hold_until=None if executor.hold_until == math.inf else executor.hold_until,
                            brake_completed_at=executor.last_brake_completed_at))
        if geometric_captured and cursor not in captures:
            captured_truth = next(row for row in reversed(sensor.truth) if row['t'] <= frame.stamp + 1e-8)
            captures[cursor] = dict(t=frame.stamp, x=captured_truth['x'] / UNITS,
                                    y=captured_truth['y'] / UNITS)
        terminal = cursor == len(scenario.points) - 1
        settled = (terminal and geometric_captured and velocity['quality'] == 'measured'
                   and math.hypot(velocity['vx'], velocity['vy']) + velocity['error'] <= .5
                   and task._flight.direction_held is None)
        settled_captures = settled_captures + 1 if settled else 0
        if (not terminal and cursor in captures and intent.turn_acquired) or settled_captures >= 2:
            capture = captures.get(cursor, dict(t=frame.stamp, x=math.inf, y=math.inf))
            arrivals.append(dict(cursor=cursor, t=clock.now, x=capture['x'], y=capture['y'],
                                 capture_t=capture['t'], acquisition_x=physics.position.x / UNITS,
                                 acquisition_y=physics.position.y / UNITS,
                                 speed=physics.velocity / UNITS, role=physics.character,
                                 kind='settled' if terminal else 'turn_acquired'))
            if terminal:
                status = 'complete'
                break
            cursor += 1
        # 相同 capture 可供状态机等待，但不能重新启动 W。
        clock.sleep(.01)
    if status != 'complete' and failure_reason is None:
        failure_reason = state.fault or (records[-1]['intent']['reason'] if records else 'no_observation')
    task._flight.release_all()
    executor.hold_until = math.inf
    # 最终惯性不能被 complete 截断；模拟一秒并计入固定 180s 上限。
    clock.sleep(1.)
    truth = [dict(row, x=row['x'] / UNITS, y=row['y'] / UNITS,
                  vx=row['vx'] / UNITS, vy=row['vy'] / UNITS) for row in sensor.truth]
    metric = evaluate(truth, scenario, arrivals, status, entry_angle_deg=config.entry_angle_deg)
    runtime_safety_audit = audit_turn_budgets(truth, records, config.turn_distance_budget,
                                           scenario=scenario, entry_angle_deg=config.entry_angle_deg)
    if not runtime_safety_audit['truth_within_budget']:
        metric['passed'] = False
        metric['failures'].append('runtime_turn_path_budget')
    measured = [record for record in records if record['fit']['quality'] == 'measured']
    fit_errors, effective_errors = [], []
    for record in measured:
        # 只作事后可信度诊断；不得将此误差或真值反灌控制器。
        old_truth = next(row for row in reversed(truth) if row['t'] <= record['captured_at'] + 1e-8)
        velocity = record['fit']
        fit_errors.append(math.hypot(velocity['vx'] - old_truth['vx'], velocity['vy'] - old_truth['vy']))
        effective_truth = next(row for row in reversed(truth)
                               if row['t'] <= velocity['effective_velocity_at'] + 1e-8)
        effective_errors.append(math.hypot(velocity['vx'] - effective_truth['vx'],
                                           velocity['vy'] - effective_truth['vy']))
    observer_diagnostic = dict(measured_frames=len(measured), total_frames=len(records),
                               capture_velocity_error_p95_mps=percentile(fit_errors, .95),
                               capture_velocity_error_peak_mps=max(fit_errors, default=None),
                               effective_velocity_error_p95_mps=percentile(effective_errors, .95),
                               effective_velocity_error_peak_mps=max(effective_errors, default=None),
                               velocity_age_p95_seconds=percentile([
                                   record['now'] - record['fit']['effective_velocity_at'] for record in measured], .95),
                               uncertainty=uncertainty, fit_window_seconds=FIT_WINDOW,
                               caveat='位置拟合为窗口均速，时间在effective_velocity_at；非capture瞬时真值')
    source_hashes_after = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                           for path in source_paths}
    core_sha256_after = source_hashes_after[source_paths[0]]
    if source_hashes_after != source_hashes:
        metric['passed'] = False
        metric['failures'].append('source_changed_during_case')
    return dict(core_sha256=core_sha256, core_sha256_after=core_sha256_after,
                source_hashes=source_hashes, source_hashes_after=source_hashes_after,
                physics_evidence='frozen_assumed_conservative_stress_not_game_calibrated; '
                                 'failure_does_not_prove_physical_impossibility',
                scenario=asdict(scenario), profile=asdict(profile), config=asdict(config),
                status=status, failure_reason=failure_reason, metrics=metric,
                observer_diagnostic=observer_diagnostic, runtime_safety_audit=runtime_safety_audit,
                arrivals=arrivals, observations=records, truth=truth,
                events=task._flight.events, timed_releases=executor.timed_releases,
                brake_events=executor.brake_events)


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['clean', 'slow_holdout', 'both'], default='clean')
    parser.add_argument('--scenario', choices=[*SCENARIOS, 'all'], default='all')
    options = parser.parse_args(argv)
    directory = Path(tempfile.mkdtemp(prefix='camera-feedback-'))
    profiles = list(PROFILES.values()) if options.profile == 'both' else [PROFILES[options.profile]]
    scenarios = list(SCENARIOS.values()) if options.scenario == 'all' else [SCENARIOS[options.scenario]]
    summaries = []
    for profile in profiles:
        for scenario in scenarios:
            result = run_case(scenario, profile)
            destination = directory / f'{profile.name}-{scenario.name}.json'
            destination.write_text(json.dumps(_json_safe(result), ensure_ascii=False, indent=2,
                                               allow_nan=False), encoding='utf-8')
            summary = dict(profile=profile.name, scenario=scenario.name,
                           metrics=result['metrics'], observer_diagnostic=result['observer_diagnostic'],
                           runtime_safety_audit=result['runtime_safety_audit'],
                           source_hashes=result['source_hashes'], source_hashes_after=result['source_hashes_after'],
                           physics_evidence=result['physics_evidence'],
                           core_sha256=result['core_sha256'], core_sha256_after=result['core_sha256_after'],
                           json=str(destination))
            summaries.append(summary)
            print(json.dumps(_json_safe(summary), ensure_ascii=False, allow_nan=False))
    (directory / 'summary.json').write_text(json.dumps(_json_safe(dict(
        limits=LIMITS, seed=SEED, units_per_meter=UNITS, speed_mps=SPEED_MPS,
        capture_cadence=CAPTURE_CADENCE, frame_age=FRAME_AGE, truth_interval=TRUTH_INTERVAL,
        results=summaries)), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f'结果目录 {directory}')
    return 0 if all(row['metrics']['passed'] for row in summaries) else 1


if __name__ == '__main__':
    raise SystemExit(main())
