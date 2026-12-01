"""录制宏的多帧监督；测量、偏差确认和显示资格分开，不生成任何输入。"""
from collections import deque
from dataclasses import dataclass
import math
from statistics import median

from src.map.input_timeline import ReplayDenied, require


@dataclass(frozen=True)
class GateResult:
    state: str = 'normal'
    deadline: float = math.inf
    strict_eligible: bool = True
    reason: str = ''


class PoseMonitor:
    def __init__(self, plan, units, policy, report):
        self.plan, self.units, self.policy = plan, units, policy
        self.pending = None
        self.rows = deque(maxlen=64)
        self.last = None
        self.report = report.setdefault('pose_monitor', dict(policy=policy.version, warnings=0,
            recovered=0, first_warning=None, last_warning=None, latest=None))

    def update(self, fix, elapsed, now):
        if self.last is not None:
            require(fix.stamp > self.last.stamp, '重复或倒序的位置源帧')
            if self.last.token is not None:
                require(fix.token == self.last.token, '位置所属运行或接手代改变')
            if self.last.frame_seq is not None and fix.frame_seq is not None:
                require(fix.frame_seq > self.last.frame_seq, '位置源序号倒序')
            if self.last.frame_id is not None and fix.frame_id is not None:
                require(fix.frame_id > self.last.frame_id, '位置仍是同一原生采集帧')
        self.last = fix
        ref = self.plan.comparison(elapsed)
        distance = ref.distance(fix.xy)/self.units
        center = math.dist(fix.xy, ref.reference_xy)/self.units
        raw = math.dist(fix.xy, ref.raw_xy)/self.units
        row = dict(stamp=fix.stamp, elapsed=elapsed, distance_m=distance, center_distance_m=center,
                   raw_distance_m=raw, sigma_world=fix.sigma, reference_source=ref.source,
                   source_indices=list(ref.source_indices), source_t=ref.source_t,
                   frame_seq=fix.frame_seq, state='normal')
        self.report['latest'] = row
        require(center <= self.policy.pose_hard_meters, '实测位置已明显远离录制路线')
        if self.pending is None and distance <= self.policy.pose_soft_meters:
            return GateResult()
        if self.pending is None:
            self.pending = fix.stamp+self.policy.pose_confirm_seconds
            self.rows.clear()
            self.report['warnings'] += 1
            self.report['first_warning'] = self.report['first_warning'] or row.copy()
        require(now < self.pending, '位置偏差在确认期限内未恢复')
        self.rows.append((fix.stamp, distance))
        self.report['last_warning'] = dict(row, deadline=self.pending)
        # 恢复也要独立帧；警告不因单个回圈内点滚动续期。
        recent = list(self.rows)
        tight = []
        stable = []
        for sample in reversed(recent):
            if sample[1] > 6.:
                break
            tight.append(sample)
        for sample in reversed(recent):
            if sample[1] > self.policy.pose_soft_meters:
                break
            stable.append(sample)
        recovered = len(tight) >= 2 and tight[0][0]-tight[-1][0] >= .08
        recovered = recovered or (len(stable) >= 3 and stable[0][0]-stable[-1][0] >= .25)
        if recovered:
            self.pending = None
            self.rows.clear()
            self.report['recovered'] += 1
            row['state'] = 'recovered'
            return GateResult('recovered')
        if (len(recent) >= 3 and recent[-1][0]-recent[0][0] >= self.policy.pose_reject_span
                and median(d for _, d in recent) > self.policy.pose_soft_meters):
            raise ReplayDenied('输入轨回放：连续多帧确认偏离录制路线')
        row.update(state='confirm', deadline=self.pending)
        return GateResult('confirm', self.pending, False, '短时位置波动，正在多帧复核')


class PhaseMonitor:
    def __init__(self, policy, report):
        self.policy, self.pending = policy, None
        self.rows = deque(maxlen=64)
        self.last_stamp = -math.inf
        self.actual = None
        self.expected = None
        self.report = report.setdefault('phase_monitor', dict(warnings=0, recovered=0, latest=None))

    def update(self, fix, expected, now, *, bridge=False):
        require(fix.stamp > self.last_stamp, '空地状态源帧重复或倒序')
        if self.expected is not None and expected != self.expected:
            self.pending = None
            self.rows.clear()  # 源路线真的空地切换，不把上一工况反证混入本工况。
        self.last_stamp, self.actual, self.expected = fix.stamp, fix.phase, expected
        if bridge:
            self.report['latest'] = dict(stamp=fix.stamp, actual=fix.phase, expected=expected, state='recorded_launch')
            return GateResult('recorded_launch', strict_eligible=False)
        matched = fix.phase == expected
        if self.pending is None and matched:
            return GateResult()
        if self.pending is None:
            self.pending = fix.stamp+self.policy.phase_confirm_seconds
            self.rows.clear()
            self.report['warnings'] += 1
        require(now < self.pending, '空地状态在确认期限内未恢复')
        self.rows.append((fix.stamp, matched, fix.phase))
        recent = list(self.rows)
        matches = []
        for sample in reversed(recent):
            if not sample[1]:
                break
            matches.append(sample)
        if len(matches) >= 2 and matches[0][0]-matches[-1][0] >= .08:
            self.pending = None
            self.rows.clear()
            self.report['recovered'] += 1
            return GateResult('recovered')
        conflicts = []
        for sample in reversed(recent):
            if sample[1] or sample[2] not in ('ground','air'):
                break
            conflicts.append(sample)
        if len(conflicts) >= 3 and conflicts[0][0]-conflicts[-1][0] >= .25 and not matched:
            raise ReplayDenied('输入轨回放：连续多帧确认空地状态与录制不符')
        self.report['latest'] = dict(stamp=fix.stamp, actual=fix.phase, expected=expected,
                                     state='confirm', deadline=self.pending)
        return GateResult('confirm', self.pending, False, '短时空地标签波动')

    def permits(self, edge):
        if edge.kind == 'up':
            return True
        if self.pending is None and self.actual == self.expected:
            return True
        # 只有已有动作的短期监督可延续；新高度/起落动作要当前标签支持。
        return edge.kind == 'turn'


def control_expiry(fix, policy, world_stamp=None):
    world = fix.world_stamp if world_stamp is None else world_stamp
    if world is None:
        world = fix.stamp
    return min(fix.stamp+policy.position_age, world+policy.world_age)


def validate_measurement(fix, policy, now):
    require(all(math.isfinite(v) for v in (*fix.xy, fix.sigma, fix.stamp)) and fix.sigma >= 0,
            '实测位置或误差无效')
    require(0 <= now-fix.stamp < policy.position_age, '持续未取得新鲜原生位置')
    if fix.world_stamp is not None:
        require(math.isfinite(fix.world_stamp) and fix.world_stamp <= fix.stamp
                and 0 <= now-fix.world_stamp < policy.world_age, '持续未取得世界画面证据')


def origin_ok(plan, fix, units, policy, now):
    validate_measurement(fix, policy, now)
    require(math.dist(fix.xy, plan.raw_expected(0.)[0]) <= policy.origin_meters*units,
            '起点位置与录制起点不符')
    require(fix.heading is not None and math.isfinite(fix.heading)
            and abs((fix.heading-plan.origin_heading+180)%360-180) <= 20., '起点实测朝向与录制不符')
