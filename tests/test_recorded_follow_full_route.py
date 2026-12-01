"""已保存跟飞路线的离线回归：整段动作脚本与首弯响应替身，均不接触游戏。"""
from bisect import bisect_right
from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.autopilot.geometry import angle_diff
from src.autopilot.guidance import project
from src.map.input_timeline import ReplayDenied
from src.map.map_data import load_map
from src.tasks.input_track_policy import RECORDED_DEFAULT
from src.tasks.input_track_replay import Observation, Owner
from src.tasks.recorded_follow import Progress, _vertical_start_allowed, _YawResponse, follow, prepare_route
from tests.test_input_track_history_v28 import MemoryIO
from tests.test_input_track_jitter_v28 import Clock


FIXTURE = Path(__file__).resolve().parents[1] / 'out/recorded-tolerant-35-local-20261123'
V41_REPORT = (FIXTURE.parent / 'unified-patrol-41-local-20261123/ready/data/checkpoints/short_full_patrol'
              / '6c3cfc868a9d48979725a3a31bca50ff/summary.json')
V42_REPORT = (FIXTURE.parent / 'recorded-follow-yaw-42-local-20261124/ready/data/checkpoints/short_full_patrol'
              / '980a641c8e0042b1b6025e04c32355f5/summary.json')
V43_REPORT = (FIXTURE.parent / 'recorded-follow-recovery-43-local-20261124/ready/data/checkpoints/short_full_patrol'
              / '1d00cc0464c8490797ebdf00291a7d5a/summary.json')
V44_REPORT = (FIXTURE.parent / 'recorded-follow-exit-44-local-20261124/ready/data/checkpoints/short_full_patrol'
              / '51866e31ba9946f7a47ea3135ecfbda3/summary.json')
V45_REPORT = (FIXTURE.parent / 'recorded-follow-tolerance-45-local-20261124/ready/data/checkpoints/short_full_patrol'
              / '2e2255158289434fb62d2df493b15699/summary.json')
V46_REPORT = (FIXTURE.parent / 'real-v46-browser-7_72qu22/data/checkpoints/short_full_patrol'
              / '11188b0616da497189d7cb1fe1761a0a/summary.json')
V46_BRAKE_REPORT = (FIXTURE.parent / 'real-follow-brake-k50vjx9x/data/checkpoints/short_full_patrol'
                    / '1afde2adedde44b7b248726d21ddf804/summary.json')
V47_REPORT = (FIXTURE.parent / 'recorded-follow-brake-47-local-20261124/ready/data/checkpoints/short_full_patrol'
              / '367ac7fa136e4d73b70eeb479654b9b2/summary.json')
V48_REPORT = (FIXTURE.parent / 'recorded-follow-ascent-48-local-20261124/ready/data/checkpoints/short_full_patrol'
              / '7b5813af42d646c49e543e0f33441bf9/summary.json')
V49_REPORT = (FIXTURE.parent / 'recorded-follow-arrow-49-local-20261125-verified/ready/data/checkpoints/short_full_patrol'
              / '57ffc141ff304ca6bf869c7221dbccd1/summary.json')
V51_REPORT = (FIXTURE.parent / 'recorded-follow-map-51-local-20261125/ready/data/checkpoints/short_full_patrol'
              / '3d37b3d5682246288d34ed542810ffe3/summary.json')
V52_REPORT = (FIXTURE.parent / 'recorded-follow-recovery-52-local-20261125-verified/ready/data/checkpoints/short_full_patrol'
              / 'cef63c1f9493487abb99d5d511383823/summary.json')
V53_HEADING_REPORT = (FIXTURE.parent / 'recorded-follow-ocr-53-local-20261125-verified/ready/data/checkpoints/short_full_patrol'
                      / '812baf4ba47e47a7a19fc9985c86be99/summary.json')
V53_PROJECTION_REPORT = V53_HEADING_REPORT.parents[1] / '3ed5cfe9699c4cafba346f497d6a1e91/summary.json'
V54_DATA = FIXTURE.parent / 'recorded-follow-recovery-54-local-20261125-verified/ready/data'
V54_REPORT = V54_DATA / 'checkpoints/short_full_patrol/2d669d16bf344328bbe6f2bf3193fac9/summary.json'
V55_REPORT = (FIXTURE.parent / 'recorded-follow-visual-55-local-20261125-verified/ready/data/checkpoints/short_full_patrol'
              / 'a7c2d227ab024be1adc2bdda7ed57784/summary.json')
V56_REPORT = (FIXTURE.parent / 'recorded-follow-cruise-56-local-20261125-verified/ready/data/checkpoints/short_full_patrol'
              / '51e8130f0f63486ab4aaeb9d7f3a6e4b/summary.json')
V57_REPORT = (FIXTURE.parent / 'recorded-follow-timing-57-local-20261125-verified/ready/data/checkpoints/short_full_patrol'
              / 'd48e52c87e7743a6bcffb4e2c340b79f/summary.json')
V57_EARLY_REPORTS = tuple(V57_REPORT.parents[1]/run/'summary.json' for run in (
    '6cd44d3984724c59bdd34e162a908562','d37e75e36e154b2a9fd17787ab0af943'))
V59_REPORT = (FIXTURE.parent / 'recorded-follow-priority-59-local-20261125-verified/ready/data/checkpoints/short_full_patrol'
              / '67d65c847e93492fb135c53cfadaf5b1/summary.json')
V60_REPORT = (FIXTURE.parent / 'recorded-follow-rejoin-60-local-20261125-verified/ready/data/checkpoints/short_full_patrol'
              / 'ae59b449f82a442e9293ac8d4005de02/summary.json')
V61_REPORT = (FIXTURE.parent / 'recorded-follow-continuity-61-local-20261125-verified/ready/data/checkpoints/short_full_patrol'
              / '9f6d2891d4e046d780407e5d5922ab45/summary.json')
V62_REPORT = (FIXTURE.parent / 'recorded-follow-startup-62-local-20261126-verified/ready/data/checkpoints/short_full_patrol'
              / 'b13daf9f54014e128b8dfa3c93989422/summary.json')
V63_DATA = FIXTURE.parent / 'recorded-follow-stages-63-local-20261126-verified/ready/data'
V63_WORLD_REPORT = V63_DATA / 'checkpoints/short_full_patrol/9ce8dc14d16e4281815453a67cda1068/summary.json'
V64_DATA = FIXTURE.parent / 'recorded-follow-evidence-64-local-20261126-verified/ready/data'
V64_REPORT = V64_DATA / 'checkpoints/short_full_patrol/27545717afc44327aef3a9739c1b8a40/summary.json'
ROUTE_ID = 'r-efed79f5'
UNITS = 3.2768
CADENCES = (.05, .12, .18, .24)


def saved_xy(plan, elapsed):
    times = plan.timeline.times
    i = max(0, min(len(times) - 2, bisect_right(times, elapsed) - 1))
    fraction = min(1., max(0., (elapsed - times[i]) / (times[i+1] - times[i])))
    return tuple(a + fraction * (b - a) for a, b in zip(plan.geometry[i], plan.geometry[i+1]))


class StampedMemoryIO(MemoryIO):
    def __init__(self, clock):
        super().__init__()
        self.clock = clock
        self.stamps = []

    def down(self, key, permission):
        ok = super().down(key, permission)
        if ok:
            self.stamps.append(('down', key, self.clock()))
        return ok

    def up(self, key):
        ok = super().up(key)
        self.stamps.append(('up', key, self.clock()))
        return ok


class ScriptedFlight:
    def __init__(self, plan, cadence, shape, fault=None):
        self.plan, self.cadence, self.shape, self.fault = plan, cadence, shape, fault
        self.clock = Clock()
        self.io = StampedMemoryIO(self.clock)
        self.focused = True
        self.owner = Owner(self.io, lambda: self.focused, plan.timeline.duration + 10.,
                           clock=self.clock, policy=RECORDED_DEFAULT)
        self.frame = 0
        self.observed, self.accepted, self.watchdog_ups = [], [], []
        self.watchdog_errors = []
        self.w_released_at = None
        self.report = {}

    def advance(self, until):
        # 观察尚未返回时，独立检查已持键的截止；不等待下一次定位再松键。
        while self.owner.error is None and self.report.get('startup_evidence',{}).get('state') != 'waiting':
            moments = [*self.owner.held.values(), self.owner.valid_until,
                       self.owner.hold_until, self.owner.deadline]
            focus_at = math.inf
            if self.fault == 'focus' and self.w_released_at is not None:
                focus_at = self.w_released_at + self.cadence / 2
            due = min(*moments, focus_at)
            if due > until:
                break
            self.before_clock(due)
            self.clock.now = due
            self.focused = due < focus_at
            old_count = len(self.io.stamps)
            try:
                self.owner.check()
            except ReplayDenied as exc:
                self.watchdog_errors.append((due, str(exc)))
            self.watchdog_ups.extend(self.io.stamps[old_count:])
        self.before_clock(until)
        self.clock.now = until

    def before_clock(self, until):
        pass

    def measure(self, elapsed):
        source = self.plan.timeline
        xy_at = (lambda t: source.raw_expected(t)[0]) if self.shape == 'raw' else (
            lambda t: saved_xy(self.plan, t))
        sample_at = elapsed
        if self.fault == 'stall' and self.w_released_at is not None:
            sample_at = self.w_released_at
        _, phase = source.raw_expected(sample_at)
        xy = xy_at(sample_at)
        heading = source.origin_heading
        if phase == 'air':
            a = saved_xy(self.plan, sample_at - .15)
            b = saved_xy(self.plan, sample_at + .45)
            if a != b:
                heading = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 360.
        return Observation(elapsed, xy, .10, phase, heading, elapsed,
                           source='input_track_sift', frame_seq=self.frame, frame_id=self.frame,
                           token=(ROUTE_ID,))

    def observe(self):
        if self.w_released_at is None:
            self.w_released_at = next((at for kind, key, at in self.io.stamps
                                       if (kind, key) == ('up', 'W')), None)
        self.frame += 1
        self.advance(self.frame * self.cadence)
        if self.fault == 'short_gap' and self.frame == round(20. / self.cadence):
            return None
        fix = self.measure(self.clock())
        self.observed.append(fix)
        return fix

    def accept(self, fix):
        self.accepted.append(fix)

    def publish(self, fix, elapsed):
        pass

    def run(self):
        return follow(self.plan, self.owner, self, self.measure(0.), units=UNITS,
                      report=self.report, clock=self.clock,
                      wait=lambda delay: self.advance(self.clock() + delay), watch=False)


class DropoutFlight(ScriptedFlight):
    def __init__(self, plan, evidence, fault):
        super().__init__(plan, .06, 'saved')
        self.case = fault
        self.recent, self.last, self.final = evidence
        self.raw_base = self.last['capture_timestamp']
        self.base = 5.027
        self.world = None
        self.frames = iter(self.recent)
        self.next_row = next(self.frames)
        self.events_at_return = {}
        self.post_frames = 0

    def observe_follow(self, world_evidence):
        self.frame += 1
        next_at = self.frame * self.cadence
        if next_at < self.base - .25:
            self.advance(next_at)
            fix = self.measure(next_at)
            self.world = fix.stamp if self.world is None or fix.stamp - self.world >= .20 else self.world
            return replace(fix, world_stamp=self.world)
        raw = self.next_row
        if raw is None:
            if self.case == 'good' and self.post_frames < 5:
                self.post_frames += 1
                t = self.clock() + .045
                self.advance(t)
                # 本段仅验证恢复后可持续接收及原 Space 截止；不是实机的后续轨迹。
                xy = tuple(a + b - c for a, b, c in zip(self.final['fix']['position'],
                            saved_xy(self.plan, 5.55 + .045*self.post_frames), saved_xy(self.plan, 5.55)))
                return replace(self.measure(t), xy=xy, world_stamp=self.world, frame_seq=97+self.post_frames)
            if self.case == 'no_heading':
                self.advance(self.base + .66)  # 没有下一有效帧；看门狗独立到期。
            else:
                self.focused = False  # 事故窗口后仅收尾，不伪造整线结果。
            return None
        self.next_row = next(self.frames, None)
        captured = self.base + raw['stamp'] - self.raw_base
        seq = raw['frame_seq']
        final = self.final
        completed = (captured + final['age_ms'] / 1000 if seq == 97 else captured + .012)
        self.advance(captured)
        if self.case == 'nonworld' and seq == 93:
            raise ReplayDenied('已明确进入非世界界面')
        if seq in (90, 93, 95):
            if seq == 90 or self.case != 'no_world':
                self.world = captured
                if self.case != 'old' and not (self.case == 'late_world' and seq != 90):
                    world_evidence(captured, seq)
        if seq == 97:
            if self.case == 'late':
                completed = self.base + .651
            elif self.case == 'late_world':
                # 世界 OCR 在旧期限过后才完成；即使帧本身较早也不能续期。
                self.advance(completed)
                world_evidence(self.world, 95)
        self.advance(completed)
        self.events_at_return[seq] = len(self.io.events)
        if not raw['accepted']:
            return None
        current = self.measure(captured)
        first_xy = (self.last['x'], self.last['y'])
        final_xy = tuple(final['fix']['position'])
        ratio = (raw['stamp'] - self.raw_base) / (final['stamp'] - self.raw_base)
        xy = tuple(a + ratio * (b-a) for a, b in zip(first_xy, final_xy))
        heading = None if seq in (93, 95) or self.case == 'no_heading' and seq >= 93 else 160. if seq >= 94 else 130.
        if seq == 97 and heading is not None:
            heading = final['heading']
        return replace(current, xy=xy, heading=heading, world_stamp=self.world,
                       frame_seq=seq, frame_id=self.frame, sigma=final['fix']['sigma'])


class RecalibratingFlight(ScriptedFlight):
    def __init__(self, plan, report, *, never_recovers=False):
        super().__init__(plan,.06,'saved')
        run = report['input_track_runs'][0]
        self.last_good = report['trajectory'][-1]
        self.begin = 5.9
        self.capture_base = self.last_good['capture_timestamp']
        self.tape = iter([r for r in run['observer']['geometry_results']['recent'] if r['frame_seq'] >= 117])
        self.worlds = {r['frame_seq'] for r in run['observations']['lease_events'] if r['event']=='world_refreshed'}
        self.delays = {r['frame_seq']: r['evaluated_at']-r['captured_at']
                       for r in run['observations']['lease_events'] if r['event']=='skipped'}
        self.last = run['observer']['last']
        self.world = None
        self.never_recovers = never_recovers
        self.finished_tape = False
        self.follow_position_miss = None

    def observe_follow(self, world_evidence):
        self.follow_position_miss = None
        self.frame += 1
        t = self.frame*self.cadence
        if t < self.begin-.15:
            self.advance(t)
            return self.measure(t)
        row = next(self.tape,None)
        if row is None:
            if self.finished_tape:
                self.focused = False  # 恢复后结束窗口回归，不冒充真实后续轨迹。
                return None
            self.finished_tape = True
            t = self.begin+.782
            self.advance(t)
            if self.never_recovers:
                self.advance(self.begin+.87)
                return None
            final = self.last['fix']['position']
            dx,dy = -1.7,-1.1
            return Observation(t,(final[0]+dx, final[1]+dy),self.last['fix']['sigma'],'air',self.last['heading'],self.world,
                               source='input_track_sift',frame_seq=127,frame_id=self.frame,token=(ROUTE_ID,))
        seq = row['frame_seq']
        stamp = self.begin+row['stamp']-self.capture_base
        self.advance(stamp)
        if seq==117 or seq in self.worlds:
            self.world = stamp
            world_evidence(stamp,seq)
        age = self.last['age_ms']/1000 if seq==126 else self.delays.get(seq,.030)
        self.advance(stamp+age)
        if not row['accepted'] or self.never_recovers and seq==126:
            self.follow_position_miss = (stamp,seq,row['reason'])
            return None
        if seq==117:
            xy, sigma, heading = (self.last_good['x'],self.last_good['y']),self.last_good['uncertainty_world'],213.
        else:
            xy,sigma,heading = tuple(self.last['fix']['position']),self.last['fix']['sigma'],self.last['heading']
        return Observation(stamp,xy,sigma,'air',heading,self.world,source='input_track_sift',
                           frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,))


class SecondSpaceFlight(ScriptedFlight):
    def __init__(self, plan, report):
        super().__init__(plan, .06, 'saved')
        accepted = {f['frame_seq']: f for f in report['trajectory'] if 180 <= f['frame_seq'] <= 188}
        obs = report['input_track_runs'][0]
        received = {f['frame_seq']: f for f in obs['observations']['lease_events']
                    if f['event'] in ('skipped','anchor_only','recovered')}
        stamps = {f['frame_seq']: f['stamp'] for f in obs['observer']['geometry_results']['recent']}
        first, last = stamps[180], stamps[188]
        self.begin = self.source_time(accepted[180])
        self.cases = []
        self.world = None
        for seq in range(180, 189):
            row = accepted.get(seq)
            if row is None:
                # 报告没有保存拒绝帧的坐标，仅插值用于构造测试替身，时间和拒绝顺序来自日志。
                a,b = accepted[185],accepted[188]
                f = (stamps[seq]-stamps[185])/(last-stamps[185])
                row = {k: a[k]+f*(b[k]-a[k]) for k in ('x','y','uncertainty_world')}
            stamp = self.begin + stamps[seq]-first
            minute = received.get(seq)
            age = minute['evaluated_at']-stamps[seq] if minute else .026
            self.cases.append((stamp, age, seq, row))
        self.shift = self.source_time(accepted[188]) - self.cases[-1][0]
        self.final_heading = obs['observer']['last']['heading']
        self.tape_index = 0

    def source_time(self, row):
        xy = (row['x'],row['y'])
        times = self.plan.timeline.times
        _, at = min((math.dist(xy, p), times[i]+fraction*(times[i+1]-times[i]))
                    for i,(a,b) in enumerate(zip(self.plan.geometry,self.plan.geometry[1:]))
                    for fraction,p,length in (project(xy,a,b),) if length)
        return at

    def observe_follow(self, world_evidence):
        if self.clock()+self.cadence < self.begin or self.tape_index == len(self.cases):
            t = self.clock()+self.cadence
            self.advance(t)
            self.frame += 1
            source_at = t if t < self.begin else t+self.shift
            return replace(self.measure(source_at), stamp=t, world_stamp=t)
        stamp, age, seq, row = self.cases[self.tape_index]
        self.tape_index += 1
        self.frame += 1
        self.advance(stamp)
        if self.world is None or stamp-self.world >= .20:
            self.world = stamp
            world_evidence(stamp, seq)
        self.advance(stamp+age)
        heading = None if seq == 186 else self.final_heading if seq == 188 else 213.7
        return Observation(stamp,(row['x'],row['y']),row['uncertainty_world'],'air',heading,self.world,
                           source='input_track_sift',frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,))


class RespondingFlight(ScriptedFlight):
    def __init__(self, plan, cadence, *, lag, gain):
        super().__init__(plan, cadence, 'motion')
        self.xy = list(plan.geometry[0])
        self.heading = plan.timeline.origin_heading
        self.lag, self.gain = lag, gain
        self.motion_at = 0.
        self.yaw = deque()
        self.io.turn = self.turn
        self.past_bend = False
        self.bend = Progress(plan, UNITS).point(plan.distance_at(6.5))

    def turn(self, dx, dy, permission):
        if not StampedMemoryIO.turn(self.io, dx, dy, permission):
            return False
        self.yaw.append((self.clock() + self.lag, -dx / self.plan.ppd * self.gain))
        return True

    def move(self, until):
        held_at = next((t for kind, key, t in self.io.stamps if (kind, key) == ('down', 'W')), None)
        while self.motion_at < until:
            if self.yaw and self.yaw[0][0] <= self.motion_at:
                self.heading = (self.heading + self.yaw.popleft()[1]) % 360.
            step = min(until, self.motion_at + .01, self.yaw[0][0] if self.yaw else math.inf)
            if held_at is not None and 'W' in self.io.held:
                # 只取源轨标量速度：方向、实际位置全由替身收到的 W/转向指令积分。
                start = self.plan.walk.at + max(0., self.motion_at - held_at)
                moved = self.plan.distance_at(start + step - self.motion_at) - self.plan.distance_at(start)
                h = math.radians(self.heading)
                self.xy[0] += moved * math.cos(h)
                self.xy[1] += moved * math.sin(h)
            self.motion_at = step

    def measure(self, elapsed):
        self.move(elapsed)
        return Observation(elapsed, tuple(self.xy), 4.97, 'air', self.heading, elapsed,
                           source='input_track_sift', frame_seq=self.frame, frame_id=self.frame, token=(ROUTE_ID,))

    def accept(self, fix):
        super().accept(fix)
        # 只做首弯动力学；通过首弯后主动失焦，检查不会继续派发动作。
        if math.dist(fix.xy, self.bend) <= 2.5 * UNITS:
            self.past_bend = True
            self.focused = False


class IrregularFlight(RespondingFlight):
    def __init__(self, plan, ticks, *, lag=.14, gain=.85, inertia=.12, speed=8., ramp=.28, fault=None):
        super().__init__(plan, .06, lag=lag, gain=gain)
        self.ticks, self.inertia, self.fault = ticks, inertia, fault
        self.speed, self.ramp = speed, ramp
        self.camera = self.heading
        self.next_capture = 0.
        self.ordered = Progress(plan, UNITS)
        self.bend_fixes = []
        self.yaw_at = []

    def turn(self, dx, dy, permission):
        if not super().turn(dx, dy, permission):
            return False
        self.yaw_at.append((self.clock(), dx))
        return True

    def move(self, until):
        held_at = next((t for kind, key, t in self.io.stamps if (kind, key) == ('down', 'W')), None)
        while self.motion_at < until:
            while self.yaw and self.yaw[0][0] <= self.motion_at:
                self.camera = (self.camera + self.yaw.popleft()[1]) % 360.
            step = min(until, self.motion_at + .01, self.yaw[0][0] if self.yaw else math.inf)
            dt = step - self.motion_at
            self.heading += angle_diff(self.camera, self.heading) * -math.expm1(-dt / self.inertia)
            if held_at is not None and 'W' in self.io.held:
                # 观测由慢起步过渡到约 8 m/s；坐标和转向都由设备替身的输入产生。
                age = (step + self.motion_at) * .5 - held_at
                moved = dt * self.flight_speed() * UNITS * min(1., age / self.ramp)
                angle = math.radians(self.motion_heading(dt))
                self.xy[0] += moved * math.cos(angle)
                self.xy[1] += moved * math.sin(angle)
            self.motion_at = step

    def flight_speed(self):
        return self.speed

    def motion_heading(self, dt):
        return self.heading

    def observe(self):
        gap = self.ticks[self.frame % len(self.ticks)]
        self.frame += 1
        self.next_capture = max(self.clock() + .001, self.next_capture + gap)
        captured = self.next_capture
        self.advance(captured)
        self.move(captured)
        fix = Observation(captured, tuple(self.xy), 5.12, 'air', self.heading, captured,
                          source='input_track_sift', frame_seq=self.frame, frame_id=self.frame,
                          token=(ROUTE_ID,), heading_sigma=1.5)
        delay = (.024, .037, .061, .032)[self.frame % 4]  # 合成分析耗时，非墙钟与单调时钟相减。
        if self.fault == 'blocked' and captured > 4.5:
            delay = .72
        self.advance(captured + delay)
        self.move(self.clock())
        self.observed.append(fix)
        if captured > 11.:
            self.focused = False
        return fix

    def accept(self, fix):
        ScriptedFlight.accept(self, fix)
        offset = self.ordered.observe(fix)
        cursor = self.ordered.distance
        if cursor >= self.plan.distance_at(6.5) and offset < 4. * UNITS:
            self.bend_fixes.append(fix)
            if len(self.bend_fixes) >= 4 and self.bend_fixes[-1].stamp - self.bend_fixes[0].stamp >= .2:
                self.past_bend = True
                self.focused = False
        else:
            self.bend_fixes.clear()


def v43_schedule():
    report = json.loads(V43_REPORT.read_bytes())
    replay = report['input_track_runs'][0]
    stamps = {f['frame_seq']: f['capture_timestamp'] for f in report['trajectory'] if f['kind'] == 'input_track_fix'}
    stamps.update({f['frame_seq']: f['captured_at'] for f in replay['observations']['lease_events'] if f['captured_at'] is not None})
    stamps.update({f['frame_seq']: f['stamp'] for f in replay['observer']['geometry_results']['recent']})
    first = replay['corrections'][0]
    start = first['send_at'] - first['at']
    gaps = {f['frame_seq']: f['issue'].split(':')[0] for f in replay['observations']['lease_events']
            if f['event'] == 'skipped' and f['issue'].split(':')[0] in ('position', 'heading')}
    worlds = {f['frame_seq'] for f in replay['observations']['lease_events'] if f['event'] == 'world_refreshed'}
    # 派发前的原生帧龄含控制计算，只作慢处理上界；不复用原指令或原航向。
    costs = {r['frame_seq']: (r['send_at']-r['captured_at'], r['heading_sigma']) for r in replay['corrections']}
    return {n: s - start for n, s in stamps.items()}, gaps, worlds, costs


class ContinuousFlight(IrregularFlight):
    def __init__(self, plan, schedule, *, speed_after=10.3, timing=1., course_delay=0., checkpoint_m=55., **kwargs):
        super().__init__(plan, (.06,), **kwargs)
        self.stamps, self.gaps, self.worlds, self.costs = schedule
        self.timing, self.speed_after = timing, speed_after
        self.checkpoint_m = checkpoint_m
        self.observer_cutoff = 11. if checkpoint_m <= 55. else 16.
        self.course_delay, self.course = course_delay, self.heading
        self.world = -math.inf
        self.start_frame, self.last_frame = min(self.stamps), max(self.stamps)
        self.after = []
        self.lateral = []
        self.origin = saved_xy(plan, 6.5)
        tail = saved_xy(plan, 9.55)
        distance = math.dist(self.origin, tail)
        self.axis = tuple((b-a) / distance for a,b in zip(self.origin,tail))
        self.origin_m = plan.distance_at(6.5) / UNITS
        self.passed_at = None
        self.observing = False
        self.release_during_capture = False
        self.space_up = False

    def before_clock(self, until):
        self.move(until)

    def flight_speed(self):
        if not self.space_up and any(kind == 'up' and key == 'Space' for kind,key,_ in self.io.stamps):
            self.space_up = True
            self.release_during_capture = self.observing
        return self.speed_after if self.space_up else self.speed

    def motion_heading(self, dt):
        if self.course_delay > 0.:
            self.course += angle_diff(self.heading, self.course) * -math.expm1(-dt / self.course_delay)
            return self.course
        return self.heading

    def observe_follow(self, world_evidence):
        if self.passed_at is not None:
            self.focused = False
            return None
        self.frame += 1
        seq = self.frame
        frame_clock = self.stamps.get(seq)
        if frame_clock is None:
            edge = self.start_frame if seq < self.start_frame else self.last_frame
            frame_clock = self.stamps[edge] + (seq-edge) * .05
        captured = max(self.clock() + .001, frame_clock*self.timing)
        self.observing = True
        self.advance(captured)
        xy = tuple(self.xy)
        h = None if self.gaps.get(seq) == 'heading' else self.heading % 360.
        delay, sigma = self.costs.get(seq, ((.026,.031,.037,.028)[seq % 4], 2.5))
        delay = max(.015, delay-.012)  # 控制计算不伪装成观察耗时。
        if (seq in self.worlds or captured-self.world >= .20) and self.owner.error is None:
            self.world = captured
            world_evidence(captured, seq)
        self.advance(captured + delay)
        self.observing = False
        if captured > self.observer_cutoff:
            self.focused = False
        fix = Observation(captured, xy, 5.12, 'air', h, self.world, source='input_track_sift',
                          frame_seq=seq, frame_id=seq, token=(ROUTE_ID,), heading_sigma=sigma)
        self.observed.append(fix)
        return None if self.gaps.get(seq) == 'position' or self.fault == 'late_blackout' and seq >= 119 else fix

    def accept(self, fix):
        self.accepted.append(fix)
        # 与生产 Progress 独立：从通过首弯后的直线段固定一条截面，测量替身的里程、横偏。
        x,y = ((a-b)/UNITS for a,b in zip(fix.xy,self.origin))
        ex,ey = self.axis
        mileage, offset = self.origin_m+x*ex+y*ey, x*ey-y*ex
        self.lateral.append((fix.stamp,mileage,offset,fix.heading))
        if mileage >= self.checkpoint_m and abs(offset) <= 3.:
            self.after.append(fix)
            if len(self.after) >= 5 and self.after[-1].stamp-self.after[0].stamp >= .25:
                self.passed_at = self.clock()
        else:
            self.after.clear()


class WholeMotionFlight(ContinuousFlight):
    def __init__(self, plan, schedule, *, cadence, brake_decay, **kwargs):
        super().__init__(plan, schedule, **kwargs)
        self.observer_cutoff = 82.
        self.post_cadence, self.brake_decay = cadence, brake_decay

    def observe_follow(self, world_evidence):
        seq = self.frame+1
        if seq > self.last_frame:
            self.stamps[seq] = self.stamps[seq-1]+self.post_cadence
        return super().observe_follow(world_evidence)

    def accept(self, fix):
        self.accepted.append(fix)

    def move(self, until):
        down = next((t for kind,key,t in self.io.stamps if (kind,key)==('down','W')), None)
        up = next((t for kind,key,t in self.io.stamps if (kind,key)==('up','W')), None)
        brake = next((t for kind,key,t in self.io.stamps if (kind,key)==('down','S')), None)
        plan = self.plan
        while self.motion_at < until:
            at = self.motion_at
            while self.yaw and self.yaw[0][0] <= at:
                self.camera = (self.camera+self.yaw.popleft()[1]) % 360.
            step = min(until, at+.015, self.yaw[0][0] if self.yaw else math.inf)
            dt = step-at
            self.heading = (self.heading+angle_diff(self.camera,self.heading)*-math.expm1(-dt/self.inertia)) % 360.
            speed = 0.
            if down is not None and 'W' in self.io.held:
                # 源轨只提供按 W 后的标量速度曲线，绝不喂坐标、绝对角度或摇杆输入。
                src = min(plan.walk.until-.12, plan.walk.at+at-down)
                speed = (plan.distance_at(src+.12)-plan.distance_at(max(plan.walk.at,src-.12)))/(.24*UNITS)
            elif up is not None:
                # 约 4 m/s 是此源轨的尾端速度；衰减为替身假设，S 不会瞬移到终点。
                coast = min(at,brake) if brake is not None else at
                after = max(0.,at-brake) if brake is not None else 0.
                speed = 4.*math.exp(-(coast-up)/4.-after/self.brake_decay)
            if speed:
                moved = speed*dt*UNITS
                h = math.radians(self.motion_heading(dt))
                self.xy[0] += moved*math.cos(h)
                self.xy[1] += moved*math.sin(h)
            self.motion_at = step


class RecordedFollowFullRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        library = FIXTURE / 'selected-routes.json'
        if not library.is_file():
            raise unittest.SkipTest('需要本机 v35 只读路线夹具')
        route = json.loads(library.read_bytes())['maps']['sprout_valley']['routes'][ROUTE_ID]
        world = load_map(FIXTURE / 'ready/data/assets/map/sprout_valley.json')
        cls.plan = prepare_route(route, world, {'飞行速度(单位)': 907., '米↔单位换算': UNITS})
        cls.vertical = [row for row in route['input_track']['intervals'] if row['key'] in ('Space', 'Ctrl')]
        cls.brake = next(row for row in route['input_track']['intervals'] if row['key'] == 'S')

    def assert_released(self, flight):
        self.assertFalse(flight.io.held)
        self.assertFalse(flight.owner.held)
        self.assertFalse(flight.owner.releasing)
        self.assertTrue(flight.owner.done.is_set())
        self.assertNotIn('release_error', flight.report)
        self.assertNotIn('cleanup_error', flight.report)

    def assert_full_route(self, flight):
        result = flight.run()
        report = flight.report
        self.assertEqual((result['status'], report['status']), ('complete', 'complete'))
        self.assertFalse(report['raw_mouse_replayed'])
        self.assertFalse(flight.watchdog_errors)
        keys = [row['key'] for row in self.vertical]
        self.assertEqual([key for edge, key, _ in flight.io.stamps if edge == 'down'], ['W', *keys, 'S'])
        self.assertEqual([key for edge, key, _ in flight.io.stamps if edge == 'up'], [*keys, 'W', 'S'])
        self.assertEqual(len(report['vertical_actions']), 6)
        self.assertEqual([key for _, key, _ in flight.watchdog_ups], [*keys, 'S'])
        for receipt, source in zip(report['vertical_actions'], self.vertical):
            self.assertEqual(receipt['key'], source['key'])
            self.assertTrue(receipt['released'])
            self.assertAlmostEqual(receipt['source_at'] + self.plan.timeline.source_start, source['start'])
            self.assertAlmostEqual(receipt['seconds'], source['end'] - source['start'])
            self.assertAlmostEqual(receipt['held_seconds'], source['end'] - source['start'])
        w_up, s_down, s_up = [at for edge, key, at in flight.io.stamps
                              if (edge, key) in {('up', 'W'), ('down', 'S'), ('up', 'S')}]
        brake_at = self.brake['start'] - self.plan.timeline.source_start
        anchor = saved_xy(self.plan, brake_at)
        brake_fix = next(fix for fix in flight.accepted if fix.stamp == s_down)
        self.assertLess(w_up, s_down)
        self.assertLessEqual(math.dist(brake_fix.xy, anchor) / UNITS, 3.)
        self.assertGreaterEqual(report['tail']['brake_offset_m'], -1.25)
        self.assertLessEqual(report['tail']['brake_offset_m'], 3.)
        self.assertAlmostEqual(s_up - s_down, self.brake['end'] - self.brake['start'])
        self.assertTrue(report['brake_confirmed'])
        self.assertGreaterEqual(sum(fix.stamp > s_up for fix in flight.accepted), 3)
        self.assert_released(flight)
        print('FULL_METRICS', flight.shape, flight.cadence, flight.fault, len(flight.observed),
              w_up, s_down, s_up, flight.clock(), math.dist(brake_fix.xy, anchor) / UNITS,
              report['tail']['brake_offset_m'], report['observations'],
              [r['held_seconds'] for r in report['vertical_actions']])

    def test_raw_and_saved_geometry_finish_at_four_observation_cadences(self):
        for shape in ('raw', 'saved'):
            for cadence in CADENCES:
                with self.subTest(shape=shape, cadence=cadence):
                    self.assert_full_route(ScriptedFlight(self.plan, cadence, shape))

    def test_one_missing_cruise_fix_recovers_without_extra_input(self):
        flight = ScriptedFlight(self.plan, .12, 'raw', fault='short_gap')
        self.assert_full_route(flight)
        self.assertEqual(flight.report['observations']['skipped']['position'], 1)
        self.assertEqual(flight.report['observations']['recovered'], 1)

    def test_v40_measured_rejection_remains_outside_the_control_envelope(self):
        cursor = Progress(self.plan, UNITS)
        cursor.distance = 17.87478455717011 * UNITS
        common = dict(phase='air', source='input_track_sift')
        accepted = Observation(723570.2716339, (1429.996837, 272.807876), 4.9754, **common)
        rejected = Observation(723570.8744623, (1420.81, 285.10), 4.97, heading=132.5103759765625, **common)
        self.assertAlmostEqual(cursor.observe(accepted, reanchor=True) / UNITS, 6.03, places=2)
        for reanchor in (False, True):
            with self.subTest(reanchor=reanchor), self.assertRaisesRegex(ReplayDenied, '超出当前航段纠偏范围'):
                cursor.observe(rejected, reanchor=reanchor)
            self.assertEqual(cursor.distance, 17.87478455717011 * UNITS)
            self.assertIs(cursor.previous, accepted)

    def test_preview_against_steering_delay_and_no_steering_response(self):
        for lag, gain in ((.08, 1.), (.20, 1.), (.20, 0.)):
            with self.subTest(lag=lag, gain=gain):
                flight = RespondingFlight(self.plan, .06, lag=lag, gain=gain)
                with self.assertRaises(ReplayDenied):
                    flight.run()
                self.assert_released(flight)
                self.assertNotIn(('down', 'S'), flight.io.events)
                self.assertEqual(flight.io.events.count(('up', 'W')), 1)
                if gain:
                    self.assertTrue(flight.past_bend)
                    self.assertIn('失焦', flight.report['reason'])
                    self.assertGreater(flight.report['progress_m'], 28.)
                    self.assertEqual([row['key'] for row in flight.report['vertical_actions']], ['Space'])
                    self.assertTrue(flight.report['vertical_actions'][0]['released'])
                else:
                    self.assertFalse(flight.past_bend)
                    self.assertLess(flight.report['progress_m'], 17.87)
                    # 横偏门放宽后，仍不允许一直朝反向追点。
                    self.assertEqual(flight.report['observations']['last_missing'], 'course')
                    self.assertIn('不能确认继续沿当前航段',flight.report['reason'])
                yaw = flight.report['corrections']
                self.assertTrue(yaw)
                self.assertTrue(all(abs(row['pixels']) <= round(6 * self.plan.ppd) for row in yaw))

    def test_v41_last_unpublished_fix_does_not_advance_or_reanchor(self):
        data = json.loads(V41_REPORT.read_bytes())
        report = data['input_track_runs'][0]
        last = next(row for row in reversed(data['trajectory']) if row['kind'] == 'input_track_fix')
        candidate = report['observer']['last']
        self.assertEqual(report['route_id'], ROUTE_ID)
        self.assertEqual(report['observations']['last_missing'], 'projection')
        cursor = Progress(self.plan, UNITS)
        cursor.distance = report['progress_m'] * UNITS
        accepted = Observation(last['capture_timestamp'], (last['x'], last['y']), last['uncertainty_world'], 'air')
        final = Observation(candidate['stamp'], tuple(candidate['fix']['position']), candidate['fix']['sigma'],
                            'air', candidate['heading'])
        cursor.observe(accepted, reanchor=True)
        # 验证几何边界，不推断这帧在现场先命中了哪道门（它也接近租期截止）。
        for reanchor in (False, True):
            with self.subTest(reanchor=reanchor), self.assertRaisesRegex(ReplayDenied, '超出当前航段纠偏范围'):
                cursor.observe(final, reanchor=reanchor)
            self.assertIs(cursor.previous, accepted)
            self.assertEqual(cursor.distance, report['progress_m'] * UNITS)

    def test_v42_world_refresh_only_preserves_the_two_frame_recovery_window(self):
        data = json.loads(V42_REPORT.read_bytes())
        run = data['input_track_runs'][0]
        self.assertEqual(run['route_id'], ROUTE_ID)
        self.assertEqual(run['observations']['last_missing'], 'heading')
        last_accepted = next(row for row in reversed(data['trajectory']) if row['kind'] == 'input_track_fix')
        observer = run['observer']
        recent = [row for row in observer['geometry_results']['recent'] if 90 <= row['frame_seq'] <= 97]
        self.assertEqual([row['frame_seq'] for row in recent], list(range(90, 98)))
        self.assertEqual(last_accepted['frame_seq'], 91)
        self.assertEqual(observer['last']['frame_seq'], 97)
        for fault in ('old', 'good', 'no_world', 'no_heading', 'late', 'late_world', 'nonworld'):
            with self.subTest(fault=fault):
                flight = DropoutFlight(self.plan, (recent, last_accepted, observer['last']), fault)
                reason = {'good':'失焦','nonworld':'非世界界面','old':'世界界面',
                          'no_world':'世界界面','late_world':'世界界面'}.get(fault,'未恢复')
                with self.assertRaisesRegex(ReplayDenied, reason):
                    flight.run()
                events = flight.report['observations']['lease_events']
                actions = [key for kind, key, _ in flight.io.stamps if kind == 'down']
                self.assertEqual(actions, ['W', 'Space'])
                self.assert_released(flight)
                world_frames = [r['frame_seq'] for r in events if r['event'] == 'world_refreshed']
                should_refresh = fault in ('good', 'no_heading', 'late')
                self.assertEqual([n for n in world_frames if n > 91], [93, 95] if should_refresh else [])
                if fault != 'nonworld':
                    # 首个恢复锚点以及中间的世界刷新都不可派发新键或转向。
                    kept = [q for q in flight.events_at_return if 92 <= q <= 96]
                    self.assertEqual(len({flight.events_at_return[q] for q in kept}), 1)
                    for r in events:
                        if r['event'] in ('world_refreshed', 'anchor_only') and r['frame_seq'] > 91:
                            self.assertAlmostEqual(r['position_until'], flight.base + .65)
                if fault == 'good':
                    self.assertFalse(flight.watchdog_errors)
                    self.assertEqual([r['frame_seq'] for r in events if r['event'] == 'recovered'], [97])
                    self.assertEqual([r['frame_seq'] for r in events if r['event'] == 'anchor_only'], [94, 96])
                    self.assertIn(97, [fix.frame_seq for fix in flight.accepted[-7:]])
                    self.assertGreaterEqual(flight.accepted[-1].frame_seq, 100)
                    launch, = flight.report['vertical_actions']
                    self.assertTrue(launch['released'])
                    self.assertAlmostEqual(launch['held_seconds'], launch['seconds'])
                else:
                    self.assertFalse(any(r['event'] == 'recovered' for r in events))
                    if fault != 'nonworld':
                        expiry = flight.base + .65 + (0. if should_refresh else recent[0]['stamp']-last_accepted['capture_timestamp'])
                        [(released_at, why)] = flight.watchdog_errors
                        self.assertAlmostEqual(released_at, expiry)
                        self.assertIn('租期过期', why)
                        self.assertIn(('up', 'W', released_at), flight.watchdog_ups)
                        self.assertIn(('up', 'Space', released_at), flight.watchdog_ups)
                print('V42_DROP', fault, reason, flight.report['progress_m'])

    def irregular_ticks(self):
        data = json.loads(V41_REPORT.read_bytes())
        stamps = [row['capture_timestamp'] for row in data['trajectory'] if row['kind'] == 'input_track_fix']
        return tuple(b - a for a, b in zip(stamps, stamps[1:]))

    def test_v41_irregular_mock_reproduces_old_stop_and_new_control_passes_the_bend(self):
        ticks = self.irregular_ticks()
        for lag, gain, inertia in ((.14, .85, .12), (.11, .8, .09), (.18, .85, .12), (.11, 1., .09)):
            with self.subTest(lag=lag, gain=gain, inertia=inertia):
                def exercise():
                    flight = IrregularFlight(self.plan, ticks, lag=lag, gain=gain, inertia=inertia)
                    with self.assertRaises(ReplayDenied):
                        flight.run()
                    self.assert_released(flight)
                    self.assertNotIn(('down', 'S'), flight.io.events)
                    self.assertEqual(flight.io.events.count(('down', 'W')), 1)
                    self.assertEqual(flight.io.events.count(('up', 'W')), 1)
                    return flight

                with (patch.object(Progress, 'bend', return_value=0.), patch.object(_YawResponse, 'cap', return_value=6.),
                      patch('src.tasks.recorded_follow._FOLLOW_CROSS_TRACK_M', 8.),
                      patch('src.tasks.recorded_follow._FAILURE_BRAKE_SECONDS', 0.)):
                    old = exercise()
                self.assertFalse(old.past_bend)
                self.assertEqual(old.report['observations']['last_missing'], 'projection')
                last = old.report['corrections'][-7:]
                self.assertEqual([row['pixels'] for row in last], [-90] * 7)
                self.assertGreater(last[-1]['cross_track_m'] - last[0]['cross_track_m'], 4.)
                self.assertGreater(last[-1]['at'] - last[0]['at'], .9)
                new = exercise()
                self.assertTrue(new.past_bend, new.report['reason'])
                self.assertIn('失焦', new.report['reason'])  # 通过首弯之后才注入失焦。
                self.assertGreater(new.report['progress_m'], 32.)
                first, = new.report['vertical_actions']
                self.assertTrue(first['released'])
                self.assertAlmostEqual(first['seconds'], first['held_seconds'])
                rows = new.report['corrections']
                self.assertTrue(any(abs(row['pixels']) > 90 for row in rows))
                for a, b in zip(rows, rows[1:]):
                    self.assertGreaterEqual(b['send_at'] - a['send_at'], .12 - 1e-9)
                    if b['cap'] > 6.:
                        self.assertGreater(b['captured_at'], a['receipt_at'])
                        self.assertGreater(angle_diff(b['heading'], a['heading']) * b['error'], 0.)
                    self.assertLessEqual(abs(b['pixels']), min(new.plan.yaw_max_pixels, 225))
                print('V41_AB', lag, gain, old.report['progress_m'], new.report['progress_m'], len(new.bend_fixes))

    def test_v41_irregular_mock_zero_wrong_direction_and_blocked_observer_fail_closed(self):
        ticks = self.irregular_ticks()
        for gain, fault in ((0., None), (-1., None), (.85, 'blocked')):
            with self.subTest(gain=gain, fault=fault):
                flight = IrregularFlight(self.plan, ticks, gain=gain, fault=fault)
                with self.assertRaises(ReplayDenied):
                    flight.run()
                self.assertFalse(flight.past_bend)
                self.assert_released(flight)
                self.assertNotIn(('down', 'S'), flight.io.events)
                self.assertEqual(flight.io.events.count(('down', 'W')), 1)
                if fault:
                    expired, reason = flight.watchdog_errors[-1]
                    self.assertIn('租期过期', reason)
                    self.assertLess(expired, flight.clock())
                    self.assertTrue(all(at < expired for at, _ in flight.yaw_at))
                    self.assertIn(('up', 'W', expired), flight.watchdog_ups)
                else:
                    self.assertTrue(all(row['cap'] == 6. for row in flight.report['corrections']))

    def test_v43_failing_candidate_cannot_be_rescued_by_searching_another_segment(self):
        data = json.loads(V43_REPORT.read_bytes())
        run = data['input_track_runs'][0]
        row = next(f for f in reversed(data['trajectory']) if f['kind'] == 'input_track_fix')
        native = run['observer']['last']
        cursor = Progress(self.plan, UNITS)
        cursor.distance = run['progress_m'] * UNITS
        good = Observation(row['capture_timestamp'], (row['x'],row['y']), row['uncertainty_world'], 'air')
        bad = Observation(native['stamp'], tuple(native['fix']['position']), native['fix']['sigma'], 'air', native['heading'])
        self.assertAlmostEqual(cursor.observe(good, reanchor=True) / UNITS, 6.27, places=2)
        # 单独核对几何，不能据此赋予终帧当时已经失效的输入许可。
        with self.assertRaisesRegex(ReplayDenied, '超出当前航段纠偏范围'):
            cursor.observe(bad, reanchor=True)
        self.assertIs(cursor.previous, good)
        self.assertEqual(cursor.distance, run['progress_m'] * UNITS)

    def test_v43_same_continuous_motion_clears_failed_countersteer(self):
        schedule = v43_schedule()
        self.assertEqual(schedule[1], {107: 'position', 117: 'heading'})
        # 两个方向的贴近扰动沿用相同硬件假设；不是对游戏灵敏度、时滞的现场标定。
        for lag, timing in ((.22,.96), (.22,.97), (.23,.96), (.22,1.)):
            with self.subTest(lag=lag, timing=timing):
                def exercise():
                    flight = ContinuousFlight(self.plan, schedule, lag=lag, inertia=.24, gain=1.24,
                                              speed_after=10.55, course_delay=.13, timing=timing)
                    with self.assertRaises(ReplayDenied):
                        flight.run()
                    self.assert_released(flight)
                    self.assertEqual([key for kind,key,_ in flight.io.stamps if kind == 'down'], ['W','Space'])
                    self.assertEqual(flight.io.events.count(('up','W')), 1)
                    self.assertTrue(flight.release_during_capture)
                    [action] = flight.report['vertical_actions']
                    self.assertTrue(action['released'])
                    self.assertAlmostEqual(action['held_seconds'], self.plan.vertical[0].until-self.plan.vertical[0].at)
                    self.assertEqual(flight.report['observations']['recovered'], 2)
                    return flight

                with (patch.object(Progress, 'straight_course', return_value=None),
                      patch('src.tasks.recorded_follow._FOLLOW_CROSS_TRACK_M', 8.),
                      patch('src.tasks.recorded_follow._FAILURE_BRAKE_SECONDS', 0.)):
                    old = exercise()
                new = exercise()
                late_peak = lambda f: max(abs(offset) for _,s,offset,_ in f.lateral if s >= 34.)
                if timing != 1.:
                    self.assertIsNone(old.passed_at)
                    self.assertTrue(45. <= old.report['progress_m'] <= 51.)
                    self.assertEqual(old.report['observations']['last_missing'], 'projection')
                    tail = old.report['corrections'][-5:]
                    self.assertEqual([r['pixels'] for r in tail], [90]*5)
                    self.assertGreater(tail[-1]['cross_track_m']-tail[0]['cross_track_m'], 3.)
                    self.assertTrue(old.watchdog_errors)
                self.assertIsNotNone(new.passed_at)
                self.assertIn('失焦', new.report['reason'])  # 测试通过截面后主动收尾。
                self.assertFalse(new.watchdog_errors)
                self.assertGreaterEqual(len(new.after), 5)
                self.assertLess(late_peak(new), min(3., late_peak(old)))
                self.assertTrue(any(row['reason'] == 'already_turning' for row in new.report['yaw_holds']))
                rows = new.report['corrections']
                self.assertFalse({row['frame_seq'] for row in rows} & {107,108,117,118})
                self.assertTrue(all(abs(r['pixels']) <= min(new.plan.yaw_max_pixels, 225) for r in rows))
                self.assertTrue(all(b['send_at']-a['send_at'] >= .12-1e-9 for a,b in zip(rows,rows[1:])))
                print('V43_AB', lag, timing, round(old.report['progress_m'],2), round(new.report['progress_m'],2),
                      round(late_peak(old),2), round(late_peak(new),2), len(new.after))

    def test_v43_late_position_blackout_with_fresh_world_must_still_release(self):
        flight = ContinuousFlight(self.plan, v43_schedule(), lag=.22, inertia=.24, gain=1.24,
                                  speed_after=10.55, course_delay=.13, timing=.96, fault='late_blackout')
        with self.assertRaises(ReplayDenied):
            flight.run()
        self.assertIsNone(flight.passed_at)
        self.assert_released(flight)
        last = flight.report['observations']['lease_events'][-1]
        self.assertEqual(last['event'], 'stopped')
        self.assertLess(last['position_until'], last['world_until'])
        [(expired, reason)] = flight.watchdog_errors
        self.assertIn('租期过期', reason)
        self.assertAlmostEqual(expired, last['position_until'])
        self.assertIn(('up','W',expired), flight.watchdog_ups)
        self.assertTrue(all(row['frame_seq'] < 117 for row in flight.report['corrections']))
        self.assertEqual([key for kind,key,_ in flight.io.stamps if kind == 'down'], ['W','Space'])

    def test_v44_second_space_dropout_then_all_actions_and_brake(self):
        data = json.loads(V44_REPORT.read_bytes())
        old = SecondSpaceFlight(self.plan,data)
        with patch('src.tasks.recorded_follow._vertical_start_allowed',
                   side_effect=lambda distance,start,end,units: start <= distance < end and distance-start <= 3.*units):
            with self.assertRaisesRegex(ReplayDenied, '已越过源 Space 升降开始窗口'):
                old.run()
        self.assert_released(old)
        self.assertEqual(old.report['vertical_start']['frame_seq'],188)
        self.assertAlmostEqual(old.report['progress_m'],68.7363,places=3)
        self.assertEqual([key for kind,key,_ in old.io.stamps if kind=='down'],['W','Space','S'])
        self.assertEqual(old.report['failure_brake']['status'],'released')
        self.assertAlmostEqual(old.report['failure_brake']['held_seconds'],.12)
        self.assertLess(next(t for e,k,t in old.io.stamps if (e,k)==('up','W')),
                        next(t for e,k,t in old.io.stamps if (e,k)==('up','S')))

        new = SecondSpaceFlight(self.plan,data)
        self.assert_full_route(new)
        second = new.report['vertical_actions'][1]
        self.assertTrue(second['recovered_frame'])
        self.assertAlmostEqual(second['press_offset_m'],3.537,places=3)
        self.assertTrue(second['released'])
        self.assertFalse(_vertical_start_allowed(21.,14.,23.,1.))
        self.assertFalse(_vertical_start_allowed(18.,14.,18.,1.))
        self.assertFalse(_vertical_start_allowed(13.99,14.,18.,1.))
        print('V44_WINDOW',old.report['progress_m'],second['press_offset_m'],new.report['status'])

    def test_v44_command_driven_mock_passes_both_ascents_and_continues(self):
        for timing in (.96, 1.):
            flight = ContinuousFlight(self.plan,v43_schedule(),lag=.22,inertia=.24,gain=1.24,
                                      speed_after=10.55,course_delay=.13,timing=timing,checkpoint_m=86.)
            with self.subTest(timing=timing), self.assertRaisesRegex(ReplayDenied,'失焦'):
                flight.run()
            self.assertIsNotNone(flight.passed_at)
            self.assert_released(flight)
            self.assertFalse(flight.watchdog_errors)
            self.assertEqual([key for kind,key,_ in flight.io.stamps if kind=='down'],['W','Space','Space'])
            self.assertEqual(flight.report['observations']['recovered'],2)
            for row in flight.report['vertical_actions']:
                self.assertTrue(row['released'])
                self.assertAlmostEqual(row['held_seconds'],row['seconds'])
            self.assertGreater(flight.report['progress_m'],86.)
            print('V44_CONTINUOUS',timing,flight.report['progress_m'])

    def test_command_driven_mock_completes_whole_route_with_brake(self):
        for lag,inertia,gain,course,cadence,decay in (
            (.17,.14,1.08,.08,.06,2.6), (.10,.09,1.05,0.,.08,2.), (.13,.16,1.15,.06,.10,2.),
        ):
            with self.subTest(lag=lag,cadence=cadence):
                flight = WholeMotionFlight(self.plan,v43_schedule(),lag=lag,inertia=inertia,gain=gain,
                    course_delay=course,timing=.96,cadence=cadence,brake_decay=decay)
                self.assertEqual(flight.run()['status'],'complete')
                self.assertEqual([key for kind,key,_ in flight.io.stamps if kind=='down'],['W', *[a.value for a in self.plan.vertical], 'S'])
                self.assertEqual([key for kind,key,_ in flight.io.stamps if kind=='up'],[*[a.value for a in self.plan.vertical], 'W', 'S'])
                self.assertEqual(flight.report['observations']['recovered'],2)
                self.assertTrue(flight.report['brake_confirmed'])
                self.assertLessEqual(math.dist(flight.accepted[-1].xy,self.plan.geometry[-1])/UNITS,6.)
                self.assertFalse(flight.watchdog_errors)
                for action,row in zip(self.plan.vertical,flight.report['vertical_actions'],strict=True):
                    self.assertTrue(row['released'])
                    self.assertAlmostEqual(row['held_seconds'],action.until-action.at)
                self.assert_released(flight)
                print('WHOLE_MOTION',lag,cadence,flight.report['progress_m'])

    def test_follow_control_priority_with_irregular_measured_tail_stalls(self):
        from src.tasks.input_track_replay import TaskObserver

        if not V57_EARLY_REPORTS[1].is_file():
            self.skipTest('需要 V57 两段实测延迟夹具')
        data = json.loads(V57_EARLY_REPORTS[1].read_bytes())
        real, = data['input_track_runs']
        release_end = real['stop_release_receipts']['W']['release_end']
        source_start = math.nextafter(release_end,math.inf)-real['deadline_s']
        timings = {r['frame_seq']:r for r in real['corrections']}
        stalled = timings[145]
        ready = source_start+stalled['at']
        pre = ready-stalled['captured_at']
        post = stalled['send_at']-ready
        long_frame = source_start+timings[93]['at']-timings[93]['captured_at']
        self.assertAlmostEqual(pre+post,.325646,places=5)
        self.assertTrue(.155 < pre < .170 and .155 < post < .170 and .27 < long_frame < .29)
        steps = (.031,.039,.043,.028,.056,.036,.033,.052,.030,.061,.035,.041,.030,.072,.036,.048)
        plan = self.plan

        class TailFlight(WholeMotionFlight):
            def __init__(self, *, priority, extra, focus_loss=False):
                super().__init__(plan,v43_schedule(),lag=.13,inertia=.16,gain=1.15,course_delay=.06,
                                 timing=.96,cadence=.06,brake_decay=2.)
                self.extra, self.stalls = extra,set()
                self.focus_loss = focus_loss
                self.trace = []
                self.discovery = []
                native = self.native = object.__new__(TaskObserver)
                native.display = SimpleNamespace(latest=None,map_id='sprout_valley',route_id=ROUTE_ID)
                native.frame = object()
                native.task = SimpleNamespace(_patrol_trace=self.record_trace,_special_capture=self.delay_discovery)
                if priority:
                    native.follow_publish = dict(discoveries='paused',trace_samples=0)

            def record_trace(self, point, sigma, kind, *, captured_at, checkpoint, input_frame, **_):
                self.trace.append((captured_at,input_frame['frame_seq'],point.as_tuple(),checkpoint))

            def delay_discovery(self, frame, *, pose_verified, frame_stamp, **_):
                assert frame is self.native.frame and not pose_verified
                if self.frame in self.stalls:
                    self.discovery.append((self.frame,frame_stamp))
                    self.advance(self.clock()+post)

            def observe_follow(self, world_evidence):
                seq = self.frame+1
                n = seq-self.last_frame
                if n > 0:
                    self.stamps[seq] = self.stamps[seq-1]+(steps[(n-1)%len(steps)]+self.extra)/self.timing
                    if n%73==11 or n%151==47:
                        self.stalls.add(seq)
                        self.costs[seq] = ((pre if n%73==11 else long_frame)+.012,2.5)
                return ContinuousFlight.observe_follow(self,world_evidence)

            def publish(self, fix, elapsed):
                native = self.native
                native.display_fix, native.stamp, native.frame_seq = fix, fix.stamp, fix.frame_seq
                native.publish(fix,elapsed)
                if self.focus_loss and fix.frame_seq == self.last_frame+11:
                    self.focused = False

        for priority,extra,focus_loss in ((False,.006,False),(True,.006,False),(True,.012,False),(True,.006,True)):
            with self.subTest(priority=priority,cadence_extra=extra,focus_loss=focus_loss):
                flight = TailFlight(priority=priority,extra=extra,focus_loss=focus_loss)
                if focus_loss:
                    with self.assertRaisesRegex(ReplayDenied,'失焦'):
                        flight.run()
                    stop_stamp = flight.stamps[flight.last_frame+11]*flight.timing
                    self.assertTrue(all(r['captured_at'] < stop_stamp for r in flight.report['corrections']))
                    self.assertNotIn(('down','S'),flight.io.events)
                else:
                    self.assertEqual(flight.run()['status'],'complete')
                    keys = [a.value for a in plan.vertical]
                    self.assertEqual([k for e,k,_ in flight.io.stamps if e=='down'],['W',*keys,'S'])
                    self.assertEqual([k for e,k,_ in flight.io.stamps if e=='up'],[*keys,'W','S'])
                    self.assertTrue(flight.report['brake_confirmed'])
                    self.assertFalse(flight.watchdog_errors)
                    for action,row in zip(plan.vertical,flight.report['vertical_actions'],strict=True):
                        self.assertTrue(row['released'])
                        self.assertAlmostEqual(row['held_seconds'],action.until-action.at)
                        if priority:
                            self.assertEqual(row['publish_ms'],0.)
                    s_up = next(at for kind,key,at in flight.io.stamps if (kind,key)==('up','S'))
                    self.assertGreaterEqual(sum(f.stamp>s_up for f in flight.accepted),3)
                    self.assertLessEqual(math.dist(flight.accepted[-1].xy,plan.geometry[-1])/UNITS,6.)
                self.assert_released(flight)
                self.assertEqual(len(flight.trace),len(flight.accepted))
                self.assertTrue(all(not row[3] for row in flight.trace))
                self.assertEqual(bool(flight.discovery),not priority)
                if not focus_loss:
                    turns = flight.report['corrections']
                    self.assertTrue(all(b['send_at']-a['send_at'] >= .12-1e-9 for a,b in zip(turns,turns[1:])))
                    self.assertEqual(all(row['publish_ms']==0. for row in turns),priority)
                    self.assertTrue(all(row['ready_to_send_ms'] >= row['publish_ms'] for row in turns))
                    self.assertTrue(any(row['capture_to_ready_ms']>150. for row in turns))
                    if priority:
                        self.assertEqual(flight.native.follow_publish['trace_samples'],len(flight.trace))
                    else:
                        self.assertTrue(any(row['ready_to_send_ms']>150. for row in turns))
                    print('V59_LATENCY',priority,extra,len(flight.accepted),
                          max(r['capture_to_ready_ms'] for r in turns),max(r['ready_to_send_ms'] for r in turns),
                          round(1000.*max(r['send_at']-r['captured_at'] for r in turns),2))

    def test_v45_recalibration_uses_one_bounded_hold_then_fresh_confirmation(self):
        data = json.loads(V45_REPORT.read_bytes())
        for case in ('old','recovered','never'):
            with self.subTest(case=case):
                flight = RecalibratingFlight(self.plan,data,never_recovers=case=='never')
                with patch('src.tasks.recorded_follow._POSITION_RECALIBRATION_GRACE',0. if case=='old' else .20):
                    with self.assertRaises(ReplayDenied):
                        flight.run()
                obs = flight.report['observations']
                events = obs['lease_events']
                holds = [row for row in events if row['event']=='recalibration_hold']
                self.assertEqual([row['frame_seq'] for row in holds],[118])
                advanced = [fix.frame_seq for fix in flight.accepted[-5:]]
                self.assertNotIn(126,advanced)  # 真实首个新位置只是锚点。
                self.assertEqual(127 in advanced,case=='recovered')
                self.assertEqual(obs['recovered'],int(case=='recovered'))
                self.assertEqual([key for kind,key,_ in flight.io.stamps if kind=='down'],['W','Space'])
                self.assertFalse(set(range(118,127)) & {r['frame_seq'] for r in flight.report['corrections']})
                if case!='recovered':
                    [(stopped, reason)] = flight.watchdog_errors
                    self.assertIn('租期过期',reason)
                    self.assertIn(('up','W',stopped),flight.watchdog_ups)
                    self.assertAlmostEqual(stopped,flight.begin+(.65 if case=='old' else .85))
                self.assert_released(flight)

    def test_v46_measured_straight_motion_can_wait_for_arrow_but_never_steers_blind(self):
        data = json.loads(V46_REPORT.read_bytes())
        run = data['input_track_runs'][0]
        base, final = data['trajectory'][-1], run['observer']['last']
        self.assertEqual((base['frame_seq'],final['frame_seq']), (394,404))
        self.assertEqual(final['heading_reason'],'score')
        self.assertTrue(final['fix']['accepted'])
        stamps = {row['frame_seq']:row['stamp'] for row in run['observer']['geometry_results']['recent']}
        start = base['capture_timestamp']
        last = final['stamp']
        plan = self.plan
        point = (base['x'],base['y'])
        finish = tuple(final['fix']['position'])
        index = bisect_right(plan.distances,run['progress_m']*UNITS)-1
        dist = plan.distances[index:index+2]
        u = (run['progress_m']*UNITS-dist[0])/(dist[1]-dist[0])
        begin = plan.timeline.times[index]+u*(plan.timeline.times[index+1]-plan.timeline.times[index])

        class ArrowGap(ScriptedFlight):
            def __init__(self, fault):
                super().__init__(plan,.06,'saved')
                self.fault = None
                self.case = fault
                self.index = 0

            def observe_follow(self, world_evidence):
                if self.clock()+self.cadence < begin:
                    fix = self.observe()
                    return replace(fix,frame_seq=None) if fix is not None else None
                seq = 394+self.index
                self.index += 1
                self.frame += 1
                if seq > 410 and self.case == 'recovered':
                    self.focused = False
                    return None
                t = stamps[seq]-start if seq <= 404 else last-start+.05*(seq-404)
                capture = begin+t
                self.advance(capture)
                # 中间几何判决和帧时间来自实测；未保存的坐标和恢复帧显式用线性替身。
                f = t/(last-start)
                x,y = (a+f*(b-a) for a,b in zip(point,finish))
                if self.case == 'sideways' and 394 < seq <= 404:
                    x,y = point[0]-f*(finish[1]-point[1]), point[1]+f*(finish[0]-point[0])
                world_evidence(capture,seq)
                self.advance(capture + (final['age_ms']/1000 if seq == 404 else .027))
                heading = 43. if seq == 394 or self.case == 'recovered' and seq >= 405 else None
                return Observation(capture,(x,y),final['fix']['sigma'],'air',heading,capture,
                                   source='input_track_sift',frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,))

        for case in ('old','recovered','sideways','persistent'):
            with self.subTest(case=case):
                flight = ArrowGap(case)
                with (patch('src.tasks.recorded_follow._HEADING_HOLD_SECONDS',0. if case=='old' else 1.15),
                      patch('src.tasks.recorded_follow._FAILURE_BRAKE_SECONDS',0. if case=='old' else .12)):
                    with self.assertRaises(ReplayDenied):
                        flight.run()
                events = flight.report['observations']['lease_events']
                holds = [e for e in events if e['event']=='heading_hold']
                self.assertEqual(bool(holds),case in ('recovered','persistent'))
                self.assertEqual(any(e['event']=='recovered' and e['frame_seq']==406 for e in events),case=='recovered')
                self.assertFalse(set(range(395,406)) & {r['frame_seq'] for r in flight.report['corrections']})
                self.assertEqual([key for kind,key,_ in flight.io.stamps if kind=='down'],
                                 ['W', *['Space']*5, *(['S'] if case=='persistent' else [])])
                self.assert_released(flight)
                if case != 'recovered':
                    self.assertIn('朝向连续缺失',flight.report['reason'])
                    if case=='persistent':
                        self.assertEqual(flight.report['failure_brake']['status'],'released')
                        self.assertAlmostEqual(flight.report['failure_brake']['held_seconds'],.12)
                        w_up = next(i for i,(e,k,_) in enumerate(flight.io.stamps) if (e,k)==('up','W'))
                        self.assertEqual([(e,k) for e,k,_ in flight.io.stamps[w_up:]], [('up','W'),('down','S'),('up','S')])
                    else:
                        self.assertTrue(flight.watchdog_errors)
                        self.assertLessEqual(flight.watchdog_errors[-1][0],begin+.65+1e-7)

    def test_real_217m_failure_brakes_before_the_position_lease_expires(self):
        data = json.loads(V46_BRAKE_REPORT.read_bytes())
        run = data['input_track_runs'][0]
        accepted = data['trajectory'][-24:]
        first, last = accepted[0], accepted[-1]
        final = run['observer']['last']
        self.assertAlmostEqual(run['progress_m'],217.29,places=2)
        self.assertNotIn('failure_brake',run)
        plan = self.plan
        start_xy = (first['x'],first['y'])
        _, begin = min((math.dist(start_xy,p), plan.timeline.times[i]+t*(plan.timeline.times[i+1]-plan.timeline.times[i]))
                       for i,(a,b) in enumerate(zip(plan.geometry,plan.geometry[1:]))
                       for t,p,length in (project(start_xy,a,b),) if length)
        stamps = {row['frame_seq']:row['stamp'] for row in run['observer']['geometry_results']['recent']}
        delays = {row['frame_seq']:row['evaluated_at']-row['captured_at'] for row in run['observations']['lease_events']
                  if row['event'] in ('skipped','anchor_only','stopped')}
        angles = {row['frame_seq']:row['heading'] for row in run['corrections']}
        a,b = (last['x'],last['y']),tuple(final['fix']['position'])
        span = final['stamp']-last['capture_timestamp']
        samples = [(r['frame_seq'],r['capture_timestamp'],(r['x'],r['y']),r['uncertainty_world']) for r in accepted]
        for seq in range(last['frame_seq']+1,final['frame_seq']+1):
            stamp = stamps[seq]
            # 被拒绝的中间坐标未留存：保留真实时序，以末两次有坐标的帧构造运动替身。
            ratio = (stamp-last['capture_timestamp'])/span
            samples.append((seq,stamp,tuple(x+(y-x)*ratio for x,y in zip(a,b)),final['fix']['sigma']))

        class LateDrift(ScriptedFlight):
            def __init__(self, fault):
                super().__init__(plan,.06,'saved')
                self.case, self.index = fault, 0

            def observe_follow(self, world_evidence):
                if self.clock()+self.cadence < begin:
                    return self.observe()
                if self.index == len(samples):
                    self.advance(max(self.clock(),self.owner.valid_until)+.001)
                    return None
                seq,stamp,xy,sigma = samples[self.index]
                self.index += 1
                self.frame += 1
                captured = begin+stamp-first['capture_timestamp']
                self.advance(captured)
                world_evidence(captured,seq)
                self.advance(captured+delays.get(seq,.027))
                if self.case == 'blind' and seq > last['frame_seq']:
                    return None
                heading = angles.get(seq,angles[max(k for k in angles if k <= seq)])
                return Observation(captured,xy,sigma,'air',heading,captured,
                                   source='input_track_sift',frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,))

        for case in ('old','brake','blind'):
            with self.subTest(case=case), patch('src.tasks.recorded_follow._FAILURE_BRAKE_SECONDS',0. if case=='old' else .12):
                flight = LateDrift(case)
                with self.assertRaisesRegex(ReplayDenied,'未恢复|未能重新确认'):
                    flight.run()
                self.assert_released(flight)
                down = [k for e,k,_ in flight.io.stamps if e=='down']
                self.assertEqual(down,['W',*['Space']*5,*(['S'] if case=='brake' else [])],
                                 (flight.report.get('failure_brake'),flight.report['observations']['lease_events'][-12:]))
                if case == 'brake':
                    receipt = flight.report['failure_brake']
                    self.assertEqual(receipt['status'],'released')
                    self.assertLessEqual(receipt['before_brake']['W'],receipt['send_at'])
                    self.assertAlmostEqual(receipt['held_seconds'],.12)
                    self.assertLess(receipt['frame_seq'],final['frame_seq'])
                    self.assertFalse(flight.watchdog_errors)
                else:
                    self.assertTrue(flight.watchdog_errors)

    def test_v47_arrow_recovery_before_the_second_ascent_stays_in_the_original_window(self):
        data = json.loads(V47_REPORT.read_bytes())
        run = data['input_track_runs'][0]
        events = run['observations']['lease_events']
        base = data['trajectory'][-1]
        final = run['observer']['last']
        self.assertEqual((base['frame_seq'],final['frame_seq']),(178,196))
        self.assertEqual(run['observations']['last_missing'],'heading')
        plan = self.plan
        x0,y0 = base['x'],base['y']
        x1,y1 = final['fix']['position']
        span = final['stamp']-base['capture_timestamp']
        by_seq = {r['frame_seq']:r for r in events if r['event'] in ('skipped','anchor_only','stopped')}
        world_frames = {r['frame_seq'] for r in events if r['event']=='world_refreshed'}
        s = run['progress_m']*UNITS
        i = bisect_right(plan.distances,s)-1
        fraction = (s-plan.distances[i])/(plan.distances[i+1]-plan.distances[i])
        begin = plan.timeline.times[i]+fraction*(plan.timeline.times[i+1]-plan.timeline.times[i])
        _, source_end = min((math.dist((x1,y1),p),plan.timeline.times[j]+t*(plan.timeline.times[j+1]-plan.timeline.times[j]))
                            for j,(a,b) in enumerate(zip(plan.geometry,plan.geometry[1:]))
                            for t,p,length in (project((x1,y1),a,b),) if length)

        class AscentGap(ScriptedFlight):
            def __init__(self, case):
                super().__init__(plan,.06,'saved')
                self.case, self.index, self.world = case,0,None
                self.shift = source_end-(begin+span+final['age_ms']/1000)

            def observe_follow(self, world_evidence):
                if self.clock()+self.cadence < begin:
                    fix = self.observe()
                    return replace(fix,frame_seq=None) if fix is not None else None
                seq = 178+self.index
                self.index += 1
                self.frame += 1
                if seq > 196:
                    t = self.clock()+self.cadence
                    self.advance(t)
                    if self.case in ('position_lost','outside'):
                        return None  # 线外反例不使用替身跳回有效航段。
                    src = t+self.shift
                    return replace(self.measure(src),stamp=t,world_stamp=t,frame_seq=seq)
                row = by_seq.get(seq)
                delta = row['captured_at']-base['capture_timestamp'] if row else (seq-178)*.035
                stamp = begin+delta
                age = row['evaluated_at']-row['captured_at'] if row else .025
                self.advance(stamp)
                if seq==178 or seq in world_frames:
                    self.world = stamp
                    world_evidence(stamp,seq)
                self.advance(stamp+age)
                if row and row.get('issue','').startswith('position:') or self.case=='position_lost' and seq>178:
                    return None
                # 日志只保存了两端坐标，中间位置逐帧插值，不冒充已保留的实测点。
                f = delta/span
                x,y = x0+f*(x1-x0),y0+f*(y1-y0)
                heading = 213. if seq==178 or seq in (192,195,196) else None
                if self.case=='outside' and seq >= 195:
                    x,y = x1-12.,y1-8.
                return Observation(stamp,(x,y),final['fix']['sigma'],'air',heading,self.world,
                                   source='input_track_sift',frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,))

        for case in ('old','recover','outside','position_lost'):
            with (self.subTest(case=case),
                  patch('src.tasks.recorded_follow._HEADING_HOLD_SECONDS',0. if case=='old' else 1.15),
                  patch('src.tasks.recorded_follow._FAILURE_BRAKE_SECONDS',0. if case=='old' else .12)):
                flight = AscentGap(case)
                if case=='recover':
                    self.assertEqual(flight.run()['status'],'complete')
                    second = flight.report['vertical_actions'][1]
                    self.assertTrue(second['released'])
                    self.assertTrue(second['recovered_frame'])
                    self.assertAlmostEqual(second['press_offset_m'],4.626,places=2)
                    self.assertAlmostEqual(second['held_seconds'],second['seconds'])
                    self.assertTrue(flight.report['brake_confirmed'])
                else:
                    with self.assertRaises(ReplayDenied):
                        flight.run()
                    self.assertEqual([k for e,k,_ in flight.io.stamps if e=='down' and k=='Space'],['Space'])
                    self.assertNotIn(('down','S'),flight.io.events)
                    self.assertTrue(flight.watchdog_errors)
                self.assertFalse(set(range(179,196)) & {r['frame_seq'] for r in flight.report['corrections']})
                self.assert_released(flight)

    def test_retained_arrow_rejects_use_only_a_fresh_consistent_bright_core(self):
        import hashlib
        import cv2
        import numpy as np
        from src.autopilot.arrow import ArrowReader
        from src.tasks import input_track_replay

        for report,progress,prior,expected,reason,source,sigma in (
            (V48_REPORT,327.75,82.6,66.4,'off_center','altitude_core_sprite',8.),
            (V49_REPORT,323.76,117.6,107.1,'score','follow_core_sprite',10.),
        ):
            data = json.loads(report.read_bytes())
            run = data['input_track_runs'][0]
            native = run['observer']['last']
            self.assertAlmostEqual(run['progress_m'],progress,places=2)
            self.assertEqual(native['fix']['reason'],'recording_geometry_geometry_budget')
            debug, = data['failure_debug']
            meta = debug['frames']['latest_capture']
            frame = cv2.imdecode(np.fromfile(Path(debug['output_dir'])/meta['image'],dtype=np.uint8),cv2.IMREAD_COLOR)
            self.assertEqual(hashlib.sha256(frame.tobytes()).hexdigest(),meta['sha256'])
            observer = object.__new__(input_track_replay.TaskObserver)
            observer.arrow = ArrowReader(asset_dir=FIXTURE.parents[1]/'assets/map')
            stamp = native['stamp']
            for enabled,age,delay,reference,expect in (
                (False,.46,.153,prior,False),(True,.46,.153,prior,True),(True,.46,.299,prior,False),
                (True,.90,.153,prior,False),(True,.46,.153,170.,False),
            ):
                with self.subTest(reason=reason,enabled=enabled,age=age,delay=delay,reference=reference), patch.object(
                    input_track_replay,'CLOCK',return_value=stamp+delay,
                ):
                    observer._last_reliable_arrow = (stamp-age,reference)
                    row = {'ms':{}}
                    heading = observer._heading(frame,stamp,row,required=True,soft=True,follow_core=enabled)
                    if expect:
                        self.assertAlmostEqual(heading,expected,delta=2.)
                        self.assertEqual(row['heading_source'],source)
                        self.assertEqual(row['heading_baseline_reason'],reason)
                        self.assertGreaterEqual(row['heading_sigma'],sigma)
                    else:
                        self.assertIsNone(heading)
                        self.assertEqual(row['heading_reason'],reason)

    def test_v52_actual_heading_rejection_accepts_only_independently_verified_mild_core(self):
        import hashlib
        import cv2
        import numpy as np
        from src.autopilot.arrow import ArrowReader
        from src.tasks import input_track_replay as replay
        if not V52_REPORT.is_file():
            self.skipTest('需要 V52 本机实际低分箭头帧')
        data = json.loads(V52_REPORT.read_bytes())
        report, = data['input_track_runs']
        final = report['observer']['last']
        self.assertEqual((final['frame_seq'],final['fix']['accepted']),(730,True))
        self.assertIsNone(final['heading'])
        debug, = data['failure_debug']
        meta = debug['frames']['latest_heading_rejection']
        self.assertEqual(meta['captured_at'],final['stamp'])
        image = V52_REPORT.parent/'failure_debug'/debug['failure_id']/meta['image']
        frame = cv2.imdecode(np.frombuffer(image.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(hashlib.sha256(frame.tobytes()).hexdigest(),meta['sha256'])
        ob = object.__new__(replay.TaskObserver)
        ob.arrow = reader = ArrowReader(asset_dir=FIXTURE.parents[1]/'assets/map')
        baseline = reader.read_frame(frame)
        self.assertFalse(baseline.accepted)
        self.assertEqual(baseline.reason,'score')
        self.assertAlmostEqual(baseline.area_ratio,1.082,places=2)
        for baseline_rejected in (replace(baseline,score=.64),replace(baseline,margin=.04),
                                  replace(baseline,raw_heading=87.),replace(baseline,area_ratio=.98)):
            self.assertIs(reader.read_follow_core(frame,baseline_rejected),baseline_rejected)
        for age, prior, core, expected in ((.019,109.7,True,True),(.019,109.7,False,False),
                                            (.019,165.,True,False),(.201,109.7,True,False)):
            with self.subTest(age=age,prior=prior,core=core), patch.object(replay,'CLOCK',return_value=meta['captured_at']+age):
                row = {'ms':{}}
                ob._last_reliable_arrow = (meta['captured_at']-.438,prior)
                heading = ob._heading(frame,meta['captured_at'],row,required=True,soft=True,follow_core=core)
                if expected:
                    self.assertAlmostEqual(heading,101.97,places=1)
                    self.assertGreaterEqual(row['heading_sigma'],10.)
                    self.assertEqual(row['heading_source'],'follow_core_sprite')
                else:
                    self.assertIsNone(heading)
        self.assertEqual(reader.read_altitude_frame(frame,captured_at=meta['captured_at'],not_before=meta['captured_at']-1.),baseline)

    def test_v49_heading_gap_recovers_before_expiry_or_brakes_with_live_position(self):
        data = json.loads(V49_REPORT.read_bytes())
        report, = data['input_track_runs']
        base = data['trajectory'][-1]
        final = report['observer']['last']
        self.assertEqual((base['frame_seq'],final['frame_seq']),(506,515))
        self.assertFalse(final['fix']['accepted'])
        raw_start = base['capture_timestamp']
        span = final['stamp']-raw_start
        self.assertGreater(span+final['age_ms']/1000,.65)
        events = report['observations']['lease_events']
        decisions = {r['frame_seq']: r for r in events if r['event'] in ('skipped','anchor_only')}
        world = {r['frame_seq']: r for r in events if r['event']=='world_refreshed'}
        s = report['progress_m']*UNITS
        plan = self.plan
        i = bisect_right(plan.distances,s)-1
        a,b = plan.distances[i:i+2]
        t0,t1 = plan.timeline.times[i:i+2]
        begin = t0+(s-a)/(b-a)*(t1-t0)
        x0,y0 = base['x'],base['y']
        x1,y1 = final['fix']['position']
        reference = report['corrections'][-1]['heading']

        class BendGap(ScriptedFlight):
            def __init__(self, case):
                super().__init__(plan,.06,'saved')
                self.seq, self.world, self.case = 505,begin,case

            def observe_follow(self, set_world):
                if self.clock()+self.cadence < begin:
                    fix = self.observe()
                    return replace(fix,frame_seq=None) if fix is not None else None
                self.seq += 1
                self.frame += 1
                seq = self.seq
                if seq > 515:
                    self.focused = False
                    return None
                row = decisions.get(seq)
                delta = row['captured_at']-raw_start if row is not None else 0.
                stamp = begin+delta
                self.advance(stamp)
                if seq in world:
                    self.advance(begin+world[seq]['evaluated_at']-raw_start)
                    self.world = stamp
                    set_world(stamp,seq)
                age = row['evaluated_at']-row['captured_at'] if row is not None else .075
                self.advance(stamp+age)
                if (self.case=='blackout' and seq>=511) or seq==515 and self.case!='late_core':
                    return None
                # 507–514 的位置未留存；在已保存两端之间插值只用于验证控制时序。
                f = delta/span
                xy = (x0+f*(x1-x0),y0+f*(y1-y0))
                core = self.case=='recovered' and 511<=seq<=514 or self.case=='late_core' and seq==515
                heading = 107.1 if core else reference if seq in (506,510) else None
                return Observation(stamp,xy,base['uncertainty_world'],'air',heading,self.world,
                                   source='input_track_sift',frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),
                                   heading_sigma=10. if core else 3. if heading is not None else None)

        for case in ('recovered','brake','late_core','blackout'):
            with self.subTest(case=case), patch('src.tasks.recorded_follow._FAILURE_BRAKE_SECONDS',
                                                0. if case=='late_core' else .12):
                flight = BendGap(case)
                with self.assertRaises(ReplayDenied):
                    flight.run()
                rows = flight.report['observations']['lease_events']
                self.assertFalse(any(row['event']=='heading_hold' and row['frame_seq'] in range(506,516) for row in rows))
                self.assertFalse(any(row['frame_seq'] in range(507,511) for row in flight.report['corrections']))
                self.assertEqual([k for e,k,_ in flight.io.stamps if e=='down'],
                                 ['W',*['Space']*5,*(['S'] if case=='brake' else [])])
                self.assert_released(flight)
                if case=='recovered':
                    self.assertTrue(any(row['event']=='recovered' and row['frame_seq']==511 for row in rows))
                    self.assertNotIn('failure_brake',flight.report)
                    turns = [row for row in flight.report['corrections'] if row['frame_seq'] in range(511,515)]
                    self.assertTrue(turns)
                    self.assertTrue(all(row['cap']==6. and not row['confident'] for row in turns))
                elif case=='brake':
                    receipt = flight.report['failure_brake']
                    self.assertEqual(receipt['status'],'released')
                    self.assertEqual(receipt['frame_seq'],514)
                    self.assertLess(receipt['release_at'],begin+.65)
                else:
                    self.assertTrue(flight.watchdog_errors)
                    self.assertFalse(any(f.frame_seq==515 for f in flight.accepted))

    def test_v51_second_heading_fix_is_not_queued_behind_optional_world_ocr(self):
        import numpy as np
        from src.tasks import input_track_replay as replay
        if not V51_REPORT.is_file():
            self.skipTest('需要 V51 本机朝向失败报告')
        report, = json.loads(V51_REPORT.read_bytes())['input_track_runs']
        rows = report['observer']['recent_follow_arrows'][-9:]
        self.assertEqual([r['frame_seq'] for r in rows], list(range(699,708)))
        self.assertEqual([r['frame_seq'] for r in rows if r['heading'] is not None], [699,706,707])
        events = report['observations']['lease_events']
        start = rows[0]['stamp']
        old_lease = next(e['valid_until'] for e in events if e['event']=='anchor_only' and e['frame_seq']==706)
        final = report['observer']['last']
        durations = {e['frame_seq']:e['evaluated_at']-e['captured_at'] for e in events
                     if e['frame_seq'] in range(700,708) and e['event'] in ('skipped','anchor_only','stopped')}
        ocr = {e['frame_seq']:e['evaluated_at']-e['captured_at'] for e in events
               if e['event']=='world_refreshed'}
        ocr[707] = final['ms']['forced_ocr']/1000.
        self.assertLess(final['stamp']+durations[707]-ocr[707],old_lease)
        self.assertGreater(final['stamp']+durations[707],old_lease)
        plan = self.plan
        s = report['progress_m']*UNITS
        i = bisect_right(plan.distances,s)-1
        a,b = plan.distances[i:i+2]
        t0,t1 = plan.timeline.times[i:i+2]
        join = t0+(s-a)/(b-a)*(t1-t0)
        frame = np.zeros((1080,1920,3),np.uint8)
        confirmed = SimpleNamespace(accepted=True, reason='', to_dict=lambda:{})

        class RecoveryFlight(ScriptedFlight):
            def __init__(self, extra=0.):
                super().__init__(plan,.06,'saved')
                self.i, self.extra, self.recovery_frames = 0,extra,[]
                self.native = ob = object.__new__(replay.TaskObserver)
                ob.task = SimpleNamespace(_patrol_budget=lambda:None, _first_fresh_frames=self.capture,
                    _classify_screen=self.ocr, ocr_engine=SimpleNamespace(status={'last_call':'ok'}))
                ob.world_stamp = ob._follow_air_world_stamp = join+next(e['captured_at']-start for e in events
                    if e['event']=='world_refreshed' and e['frame_seq']==698)
                ob.stamp, ob.frame_seq, ob.prior = 0.,698,(0.,0.)
                ob.display, ob.hud, ob.bbox = SimpleNamespace(latest=None),None,None
                ob.policy, ob.diagnostics = RECORDED_DEFAULT, dict(samples=0,max_ms={})
                ob.matcher, ob.arrow = SimpleNamespace(locate=self.locate),SimpleNamespace(read_frame=self.arrow)

            def capture(self, *, time_out, previous):
                stamp = join+self.row['stamp']-start
                self.advance(stamp)
                yield frame,stamp

            def ocr(self, _frame, *, force):
                self.advance(self.clock()+ocr[self.row['frame_seq']])
                return SimpleNamespace(kind='world',source='ocr')

            def locate(self, _frame, stamp, **_):
                seq = self.row['frame_seq']
                self.advance(self.clock()+durations.get(seq,.025)-ocr.get(seq,0.)+(self.extra if seq==707 else 0.))
                return SimpleNamespace(accepted=True,captured_at=stamp,backend='sift',position=self.row['xy'],
                    sigma=self.row['sigma'],to_dict=lambda:{})

            def arrow(self, _frame):
                h = self.row['heading']
                return SimpleNamespace(accepted=h is not None,heading=h,raw_heading=h,
                    sigma_deg=3.,reason='' if h is not None else 'score')

            def sample(self, callback, before=None):
                if not self.i and self.clock()+self.cadence < join-.02:
                    return replace(self.observe(),frame_seq=None)
                if self.i == len(rows):
                    # 窗外恢复到脚本路径，只用于回归后续动作和终点；不是新增实测位置。
                    self.frame += 1
                    self.advance(self.clock()+self.cadence)
                    return replace(self.measure(self.clock()),frame_seq=None)
                self.row = rows[self.i]
                self.i += 1
                self.frame += 1
                if before is not None:
                    self.recovery_frames.append(self.row['frame_seq'])
                    fix = self.native.observe_follow_recovery(callback,before=before)
                else:
                    fix = self.native.observe_follow(callback)
                return replace(fix,frame_id=self.frame,token=(ROUTE_ID,))

            def observe_follow(self, callback):
                return self.sample(callback)

            def observe_follow_recovery(self, callback, *, before):
                return self.sample(callback,before=before)

        for case in ('v51_schedule','fixed','still_late'):
            with self.subTest(case=case):
                flight = RecoveryFlight(extra=.10 if case=='still_late' else 0.)
                with (patch.object(replay,'CLOCK',flight.clock),
                      patch.object(replay,'_FOLLOW_RECOVERY_HEADROOM',0. if case=='v51_schedule' else .16),
                      patch('src.image.world_frame_guard.check_world_hud',return_value=confirmed),
                      patch('src.image.flight_pixel_detector.detect_flight_pixels',
                            return_value=SimpleNamespace(status='airborne'))):
                    if case=='fixed':
                        self.assert_full_route(flight)
                    else:
                        with self.assertRaisesRegex(ReplayDenied,'朝向连续缺失'):
                            flight.run()
                        self.assertTrue(flight.watchdog_errors)
                        self.assertEqual([key for kind,key,_ in flight.io.stamps if kind=='down'],['W',*['Space']*5])
                self.assertEqual(flight.recovery_frames,[707])
                self.assertTrue(all(f.frame_seq!=706 for f in flight.accepted))
                recovered = [f for f in flight.accepted if f.frame_seq==707]
                if case=='fixed':
                    self.assertEqual(len(recovered),1)
                    self.assertAlmostEqual(recovered[0].world_stamp,join+rows[6]['stamp']-start)
                else:
                    self.assertFalse(recovered)
                self.assertEqual(flight.native.diagnostics.get('world_recheck_deferrals',0),int(case!='v51_schedule'))
                self.assert_released(flight)

    def test_v53_airborne_action_recovers_with_two_independent_readings_and_no_lease_extension(self):
        import hashlib
        import cv2
        import numpy as np
        from src.autopilot.arrow import ArrowReader
        from src.tasks import input_track_replay as replay
        if not V53_HEADING_REPORT.is_file():
            self.skipTest('需要 V53 本机升降期朝向失败夹具')
        data = json.loads(V53_HEADING_REPORT.read_bytes())
        report, = data['input_track_runs']
        base = data['trajectory'][-1]
        self.assertEqual(base['frame_seq'],505)
        events = report['observations']['lease_events']
        reads = {r['frame_seq']:r for r in report['observer']['recent_follow_arrows']}
        stamps = {r['frame_seq']:r for r in events if r['frame_seq'] in range(506,528)
                  and r['event'] in ('skipped','anchor_only','stopped')}
        worlds = sorted((r for r in events if r['event']=='world_refreshed'),key=lambda r:r['evaluated_at'])
        t0 = base['capture_timestamp']
        expiry = stamps[526]['valid_until']-t0
        self.assertLess(stamps[526]['evaluated_at']-t0,expiry)
        self.assertGreater(stamps[527]['evaluated_at']-t0,expiry)
        debug, = data['failure_debug']
        meta = debug['frames']['latest_heading_rejection']
        img = V53_HEADING_REPORT.parent/'failure_debug'/debug['failure_id']/meta['image']
        frame = cv2.imdecode(np.frombuffer(img.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(hashlib.sha256(frame.tobytes()).hexdigest(),meta['sha256'])
        self.assertEqual(meta['captured_at'],reads[526]['stamp'])
        ob = object.__new__(replay.TaskObserver)
        ob.arrow = ArrowReader(asset_dir=FIXTURE.parents[1]/'assets/map')
        # 503 的箭头响应有实测留存；不用臆造 505 的原始分数和方向。
        last_turn = report['corrections'][-1]
        ref = (last_turn['response']['captured_at'],last_turn['response']['heading'])
        with patch.object(replay,'CLOCK',return_value=stamps[526]['evaluated_at']):
            ob._last_reliable_arrow = ref
            row = {'ms':{}}
            first = ob.arrow.read_frame(frame)
            heading526 = ob._heading(frame,meta['captured_at'],row,required=True,soft=True,follow_core=True)
            self.assertAlmostEqual(heading526,98.35,places=1)
            self.assertTrue(.025 <= first.margin < .08)
            self.assertEqual(row['heading_source'],'follow_tight_core_sprite')
            wrong = replace(first,raw_heading=223.)
            self.assertIs(ob.arrow.read_follow_core(frame,wrong),wrong)

        plan = self.plan
        s = report['progress_m']*UNITS
        i = bisect_right(plan.distances,s)-1
        a,b = plan.distances[i:i+2]
        ta,tb = plan.timeline.times[i:i+2]
        begin = ta+(s-a)/(b-a)*(tb-ta)

        class AirGap(ScriptedFlight):
            def __init__(self, case):
                super().__init__(plan,.06,'saved')
                self.seq, self.case, self.world = 504,case,begin-.10
                self.worlds = deque(worlds)

            def observe_follow(self, set_world):
                if self.seq == 504 and self.clock()+self.cadence < begin-.05:
                    return replace(self.observe(),frame_seq=None)
                self.frame += 1
                self.seq += 1
                seq = self.seq
                if seq > 527:
                    self.advance(self.clock()+self.cadence)
                    return replace(self.measure(self.clock()),frame_seq=None)
                timing = stamps.get(seq)
                stamp = begin+(timing['captured_at']-t0) if timing is not None else begin
                returned = begin+(timing['evaluated_at']-t0) if timing is not None else begin+.018
                self.advance(stamp)
                while self.worlds and begin+self.worlds[0]['evaluated_at']-t0 <= returned:
                    w = self.worlds.popleft()
                    self.advance(max(self.clock(),begin+w['evaluated_at']-t0))
                    self.world = begin+w['captured_at']-t0
                    set_world(self.world,w['frame_seq'])
                self.advance(returned+(.025 if self.case=='late' and seq==526 else 0.))
                self.follow_position_miss = None
                if seq == 511:
                    self.follow_position_miss = (stamp,seq,'recording_geometry_profile_current_geometry_disagreement')
                if seq == 505:
                    xy, sigma, heading = (base['x'],base['y']),base['uncertainty_world'],ref[1]
                elif seq not in reads or self.case=='interrupted' and seq in (524,525):
                    return None
                else:
                    obs = reads[seq]
                    xy,sigma,heading = tuple(obs['xy']),obs['sigma'],obs['heading']
                if seq==526 and self.case!='v53':
                    heading = heading526
                return Observation(stamp,xy,sigma,'air',heading,self.world,source='input_track_sift',
                    frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=10. if seq in (519,526) else 3.)

        for case in ('v53','core_only','fixed','interrupted','late'):
            with self.subTest(case=case), patch('src.tasks.recorded_follow._HEADING_ANCHOR_SECONDS',
                                               0. if case in ('v53','core_only') else .45):
                flight = AirGap(case)
                if case=='fixed':
                    self.assert_full_route(flight)
                else:
                    with self.assertRaises(ReplayDenied):
                        flight.run()
                    self.assertTrue(flight.watchdog_errors)
                    self.assertEqual([key for event,key,_ in flight.io.stamps if event=='down'],['W',*['Space']*5])
                self.assert_released(flight)
                lease = flight.report['observations']['lease_events']
                kept = [r for r in lease if r['event']=='anchor_retained']
                self.assertTrue(all(r['position_until'] <= begin+expiry+1e-6 for r in kept))
                self.assertFalse(any(f.frame_seq in range(506,526) for f in flight.accepted if f.frame_seq is not None))
                self.assertEqual(any(f.frame_seq==526 for f in flight.accepted),case=='fixed')
                if case=='fixed':
                    self.assertEqual([r['frame_seq'] for r in kept], [508,509,510,*range(520,526)])
                    self.assertTrue(flight.report['vertical_actions'][4]['released'])

    def test_v54_two_retained_frames_and_original_expiry_allow_only_verified_recovery(self):
        import hashlib
        import cv2
        import numpy as np
        from skibo.recording_observer import _TileCache
        from src.autopilot.arrow import ArrowReader, ROI_HALF, gold_membership
        from src.autopilot.geometry import crop_minimap, minimap_px_per_unit
        from src.autopilot.localizer import CorridorImage, Fix
        from src.map.recording_localizer import RecordingSiftLocalizer
        from src.tasks import input_track_replay as replay
        from tests.test_recording_localizer_v26 import correspondences

        assets = V54_DATA/'assets/map'
        if not V54_REPORT.is_file() or not (assets/'sprout_valley.png').is_file():
            self.skipTest('需要 V54 本机实测检查点与新芽底图')
        data = json.loads(V54_REPORT.read_bytes())
        report, = data['input_track_runs']
        debug, = data['failure_debug']
        paths = {k: V54_REPORT.parent/'failure_debug'/debug['failure_id']/debug['frames'][k]['image']
                 for k in ('latest_heading_rejection','latest_capture')}
        if not all(p.is_file() for p in paths.values()):
            self.skipTest('需要 V54 两张原始截图')
        frames = {}
        for name, path in paths.items():
            meta = debug['frames'][name]
            raw = path.read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),meta['png_sha256'])
            frame = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            self.assertEqual(hashlib.sha256(frame.tobytes()).hexdigest(),meta['sha256'])
            frames[name] = frame
        first, last = frames.values()
        base = data['trajectory'][-1]
        native = report['observer']['last']
        reads = {r['frame_seq']:r for r in report['observer']['recent_follow_arrows']}
        events = report['observations']['lease_events']
        skips = {r['frame_seq']:r for r in events if r['event']=='skipped' and 474 <= r['frame_seq'] <= 493}
        worlds = [r for r in events if r['event']=='world_refreshed' and r['frame_seq'] >= 477]
        first_stamp, last_stamp = reads[489]['stamp'], native['stamp']
        expiry = skips[493]['position_until']
        self.assertEqual((base['frame_seq'],native['frame_seq']), (473,493))
        self.assertFalse(native['fix']['accepted'])
        self.assertEqual(native['fix']['reason'],'recording_geometry_warming')
        self.assertAlmostEqual(expiry-base['capture_timestamp'],.85)
        self.assertTrue(0. < expiry-skips[493]['evaluated_at'] < .003)
        self.assertGreater(skips[493]['world_until'],expiry)
        self.assertEqual([r['frame_seq'] for r in reads.values() if r['heading'] is None],list(range(480,490)))
        observer = object.__new__(replay.TaskObserver)
        observer.arrow = reader = ArrowReader(asset_dir=assets)
        observer._last_reliable_arrow = (base['capture_timestamp'],reads[473]['heading'])
        primary = reader.read_frame(first)
        self.assertEqual(primary.reason,'score')
        self.assertAlmostEqual(primary.raw_heading,179.52,places=1)
        with patch.object(replay,'CLOCK',return_value=skips[489]['evaluated_at']):
            self.assertIsNone(observer._heading(first,first_stamp,{'ms':{}},required=True,soft=True,follow_core=True))
            observer.follow_visual_recheck = True
            arrow_row = {'ms':{}}
            heading = observer._heading(first,first_stamp,arrow_row,required=True,soft=True,follow_core=True)
        self.assertAlmostEqual(heading,100.32,places=1)
        self.assertEqual(arrow_row['heading_source'],'follow_isolated_core_sprite')
        self.assertGreaterEqual(arrow_row['heading_sigma'],10.)
        # 只去掉非金色的白边，整体与亮芯的极坐标分数不变，仍须被精灵配色拒绝。
        no_rim = first.copy()
        roi = crop_minimap(no_rim,ROI_HALF).image
        yy,xx = np.mgrid[:33,:33]
        roi[((xx-16.5)**2+(yy-16.)**2 <= 64) & (roi[...,0] > 175) & (gold_membership(roi)==0)] = (40,40,40)
        self.assertEqual(reader.read_frame(no_rim),primary)
        self.assertIs(reader.read_follow_core(no_rim,primary,allow_isolated=True),primary)
        for at, ref_at, ref_heading in ((first_stamp+.201,base['capture_timestamp'],reads[473]['heading']),
                                        (first_stamp+.04,first_stamp-.651,reads[473]['heading']),
                                        (first_stamp+.04,base['capture_timestamp'],primary.raw_heading)):
            observer._last_reliable_arrow = (ref_at,ref_heading)
            with patch.object(replay,'CLOCK',return_value=at):
                self.assertIsNone(observer._heading(first,first_stamp,{'ms':{}},required=True,soft=True,follow_core=True))
        final_arrow = reader.read_frame(last)
        self.assertAlmostEqual(final_arrow.heading,98.20,places=1)

        image = cv2.imdecode(np.fromfile(assets/'sprout_valley.png',np.uint8),cv2.IMREAD_COLOR)
        matcher = RecordingSiftLocalizer(CorridorImage.recording_grid(image,minimap_px_per_unit(UNITS,60.)))
        del image
        matcher._tiles = _TileCache()
        prior = base['x'],base['y']
        pose = dict(prior=prior,search_radius=180.)
        # 489 的独立拟合只作离线尺度代理；缺少实际丢弃的矩阵和 490–492 原图。
        with patch('src.map.recording_localizer.time.perf_counter',return_value=0.):
            self.assertFalse(matcher.locate(first,first_stamp,**pose).accepted)
            probe = matcher.geometry['probe']
            self.assertTrue(probe['accepted'],probe)
            profile = dict(matrix=np.asarray(probe['matrix']),first_stamp=first_stamp-.36,last_stamp=first_stamp-.21,
                           samples=3,validations=10,validated_at=first_stamp)
            pu,pv = matcher.corridor.to_pixel(*prior)
            q,t = correspondences(scale=1.082,count=50,offset=(pu-1.082*83.5,pv-1.082*83.))
            missing_roi = SimpleNamespace(center=(83.5,83.))
            def missing_match(_roi, stamp, _started, *, calibration_sink, **_):
                if stamp == skips[490]['captured_at']:
                    calibration_sink.append((q,t))  # 490 只重现已知冲突类别，不假造当时的具体尺度。
                return Fix(prior,6.,stamp)
            for enabled in (False,True):
                matcher.reset_geometry()
                matcher._geometry_stamp = first_stamp
                matcher._active_profile = profile
                matcher.follow_profile_retry = enabled
                with patch.object(matcher,'_locate_legacy_roi',side_effect=missing_match):
                    for seq in (490,491,492):
                        rejected = matcher.locate_roi(missing_roi,skips[seq]['captured_at'],**pose)
                        self.assertFalse(rejected.accepted)
                        if seq == 490:
                            self.assertEqual(rejected.reason,'recording_geometry_profile_current_geometry_disagreement')
                        self.assertIsNone(matcher._active_profile)
                        self.assertEqual(matcher.geometry.get('profile_retry'), 'waiting' if enabled else None)
                final_fix = matcher.locate(last,last_stamp,**pose)
                self.assertEqual(final_fix.accepted,enabled,matcher.geometry)
                if not enabled:
                    self.assertEqual(final_fix.reason,'recording_geometry_warming')
        self.assertEqual((final_fix.inliers,final_fix.second),(42,2))
        self.assertLess(matcher.geometry['fixed']['residual_rms_px'],.70)
        self.assertEqual(matcher.geometry['profile_retry'],'confirmed')
        disputed_at = matcher.geometry['profile_retry_at']
        self.assertEqual(disputed_at,skips[490]['captured_at'])
        np.testing.assert_array_equal(matcher._active_profile['matrix'],profile['matrix'])

        plan = self.plan
        s = report['progress_m']*UNITS
        i = bisect_right(plan.distances,s)-1
        a,b = plan.distances[i:i+2]
        ta,tb = plan.timeline.times[i:i+2]
        begin = ta+(s-a)/(b-a)*(tb-ta)
        def local(at):
            return begin+at-base['capture_timestamp']

        class FifthSpaceGap(ScriptedFlight):
            def __init__(self, case):
                super().__init__(plan,.06,'saved')
                self.seq, self.case, self.world = 472,case,begin-.10
                self.worlds = deque(worlds)
                self.expiries = {}

            def observe_follow(self, set_world):
                self.follow_position_miss = self.follow_profile_gap = None
                if self.seq == 472 and self.clock()+self.cadence < begin-.05:
                    return replace(self.observe(),frame_seq=None)
                self.frame += 1
                self.seq += 1
                seq = self.seq
                if seq > 493:
                    self.advance(self.clock()+self.cadence)
                    return replace(self.measure(self.clock()),frame_seq=None)
                timing = skips.get(seq)
                stamp = local(timing['captured_at']) if timing is not None else begin
                returned = local(timing['evaluated_at']) if timing is not None else begin+.022
                self.advance(stamp)
                while self.worlds and local(self.worlds[0]['evaluated_at']) <= returned:
                    w = self.worlds.popleft()
                    self.advance(max(self.clock(),local(w['evaluated_at'])))
                    self.world = local(w['captured_at'])
                    set_world(self.world,w['frame_seq'])
                self.advance(returned+(.010 if seq==493 and self.case=='late' else 0.))
                self.expiries[seq] = self.owner.valid_until
                if seq in (474,490):
                    self.follow_position_miss = (stamp,seq,'recording_geometry_profile_current_geometry_disagreement')
                if seq in (490,491,492) and self.case not in ('v54','core_only'):
                    self.follow_profile_gap = local(disputed_at)
                if seq == 493:
                    if self.case in ('v54','core_only'):
                        return None
                    return Observation(stamp,final_fix.position,final_fix.sigma,'air',final_arrow.heading,self.world,
                        source='input_track_sift',frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),
                        heading_sigma=final_arrow.sigma_deg,
                        profile_rechecked_after=local(disputed_at) if self.case!='different_profile' else None)
                if seq not in reads:
                    return None
                read = reads[seq]
                h = heading if seq==489 and self.case not in ('v54','geometry_only') else read['heading']
                return Observation(stamp,tuple(read['xy']),read['sigma'],'air',h,self.world,source='input_track_sift',
                                   frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=10. if seq==489 else 3.)

        # 原图窗口之后才回到替身路径；整线断言只验证后续输入时序而非实际续飞位移。
        for case in ('v54','core_only','geometry_only','different_profile','late','fixed'):
            with self.subTest(case=case):
                flight = FifthSpaceGap(case)
                if case == 'fixed':
                    self.assert_full_route(flight)
                    self.assertTrue(flight.report['vertical_actions'][4]['released'])
                else:
                    with self.assertRaisesRegex(ReplayDenied,'定位连续缺失'):
                        flight.run()
                    self.assertTrue(flight.watchdog_errors)
                    self.assertEqual([k for e,k,_ in flight.io.stamps if e=='down'],['W',*['Space']*5])
                    self.assertNotIn('released',flight.report['vertical_actions'][4])
                    receipts = flight.report['stop_release_receipts']
                    self.assertEqual({k:r['state'] for k,r in receipts.items()},{'W':'sent','Space':'sent'})
                self.assert_released(flight)
                self.assertTrue(all(abs(flight.expiries[n]-local(expiry)) < 1e-6 for n in range(490,494)))
                self.assertEqual([f.frame_seq for f in flight.accepted if f.frame_seq in range(474,494)],
                                 [493] if case=='fixed' else [])
                self.assertFalse(any(r['frame_seq'] in range(474,493) for r in flight.report['corrections']
                                     if r['frame_seq'] is not None))

    def test_v55_cruise_recovery_uses_two_recorded_headings_without_reading_the_rejected_frame(self):
        import hashlib
        import cv2
        import numpy as np
        from src.autopilot.arrow import ArrowReader

        if not V55_REPORT.is_file():
            self.skipTest('需要 V55 本机约 322 米实测报告')
        data = json.loads(V55_REPORT.read_bytes())
        report, = data['input_track_runs']
        debug, = data['failure_debug']
        meta = debug['frames']['latest_heading_rejection']
        image = V55_REPORT.parent/'failure_debug'/debug['failure_id']/meta['image']
        if not image.is_file():
            self.skipTest('需要 V55 最后被拒原帧')
        frame = cv2.imdecode(np.fromfile(image,np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(hashlib.sha256(frame.tobytes()).hexdigest(),meta['sha256'])
        self.assertEqual(debug['frames']['latest_capture']['sha256'],meta['sha256'])
        reader = ArrowReader(asset_dir=V55_REPORT.parents[3]/'assets/map')
        primary = reader.read_frame(frame)
        self.assertEqual(primary.reason,'score')
        self.assertAlmostEqual(primary.raw_heading,9.73,places=1)
        self.assertIs(reader.read_follow_core(frame,primary,allow_isolated=True),primary)

        native = report['observer']
        reads = {r['frame_seq']:r for r in native['recent_follow_arrows'] if r['frame_seq'] >= 701}
        events = report['observations']['lease_events']
        rows = {r['frame_seq']:r for r in events if r['event'] in ('skipped','anchor_only','recovered')
                and 701 <= r['frame_seq'] <= 711}
        worlds = [r for r in events if r['event']=='world_refreshed' and r['frame_seq'] >= 701]
        original_world = next(r['captured_at'] for r in events if r['event']=='world_refreshed' and r['frame_seq']==696)
        last = data['trajectory'][-1]
        stamp = last['capture_timestamp']
        expiry = rows[711]['position_until']
        self.assertEqual((last['frame_seq'],meta['details']['frame_seq']), (701,711))
        self.assertAlmostEqual(report['progress_m'],322.328,places=2)
        self.assertTrue(all(r['accepted'] for r in native['geometry_results']['recent'] if r['frame_seq'] >= 701))
        self.assertEqual([n for n,r in reads.items() if r['heading'] is not None],[701,704,709])
        self.assertEqual((rows[704]['event'],rows[709]['event']),('anchor_only','anchor_only'))
        self.assertGreater(expiry-rows[709]['evaluated_at'],.25)
        self.assertEqual(report['failure_brake']['frame_seq'],711)
        self.assertEqual(report['failure_brake']['status'],'released')
        self.assertEqual(len(report['vertical_actions']),5)
        self.assertTrue(all(r['released'] for r in report['vertical_actions']))
        plan = self.plan
        s = report['progress_m']*UNITS
        i = bisect_right(plan.distances,s)-1
        a,b = plan.distances[i:i+2]
        t0,t1 = plan.timeline.times[i:i+2]
        begin = t0+(s-a)/(b-a)*(t1-t0)
        def local(at):
            return begin+at-stamp

        class CruiseGap(ScriptedFlight):
            def __init__(self, case):
                super().__init__(plan,.06,'saved')
                self.seq, self.case, self.world = 700,case,local(original_world)
                self.worlds = deque(worlds)
                self.expiries = {}

            def observe_follow(self, set_world):
                if self.seq == 700 and self.clock()+self.cadence < begin-.02:
                    fix = self.observe()
                    return replace(fix,frame_seq=None,world_stamp=min(fix.stamp,self.world))
                self.frame += 1
                self.seq += 1
                seq = self.seq
                if seq > 711:
                    if self.case!='fixed':
                        self.advance(max(self.clock(),local(expiry)+.01))
                        return None
                    # 实测窗口外的位置只是替身，验证后续原升降和正常尾段刹车。
                    self.advance(self.clock()+self.cadence)
                    return replace(self.measure(self.clock()),frame_seq=None)
                row,read = rows[seq],reads[seq]
                capture, evaluated = local(read['stamp']),local(row['evaluated_at'])
                self.advance(capture)
                while self.worlds and local(self.worlds[0]['evaluated_at']) <= evaluated:
                    w = self.worlds.popleft()
                    self.advance(max(self.clock(),local(w['evaluated_at'])))
                    self.world = local(w['captured_at'])
                    set_world(self.world,w['frame_seq'])
                self.advance(local(expiry)+.01 if seq==709 and self.case=='late' else evaluated)
                self.expiries[seq] = self.owner.valid_until
                if seq==706 and self.case=='position_gap':
                    return None
                xy = reads[704]['xy'] if seq>704 and self.case=='stalled' else read['xy']
                heading = 130. if seq==709 and self.case=='wrong_heading' else read['heading']
                return Observation(capture,tuple(xy),read['sigma'],'air',heading,self.world,
                    source='input_track_sift',frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),
                    heading_sigma=read['primary']['sigma_deg'] if heading is not None else None)

        for case in ('v55','position_gap','wrong_heading','stalled','late','fixed'):
            with self.subTest(case=case), patch('src.tasks.recorded_follow._CRUISE_HEADING_ANCHOR',case!='v55'):
                flight = CruiseGap(case)
                if case=='fixed':
                    self.assert_full_route(flight)
                    self.assertNotIn('failure_brake',flight.report)
                    self.assertGreater(flight.expiries[710],local(expiry))
                    kept = [r for r in flight.report['observations']['lease_events'] if r['event']=='anchor_retained']
                    self.assertEqual([(r['frame_seq'],r['issue']) for r in kept],[(n,'cruise_position_only') for n in range(705,709)])
                else:
                    # 静止反例在保存窗口后不再喂位置；随后走缺定位的看门狗收尾。
                    with self.assertRaisesRegex(ReplayDenied,'定位连续缺失' if case=='stalled' else '朝向连续缺失'):
                        flight.run()
                    self.assertEqual([k for e,k,_ in flight.io.stamps if e=='down' and k in ('Space','Ctrl')],['Space']*5)
                    if case in ('v55','position_gap','wrong_heading'):
                        self.assertEqual(flight.report['failure_brake']['status'],'released')
                        self.assertEqual(flight.report['failure_brake']['frame_seq'],711)
                    else:
                        self.assertNotIn(('down','S'),flight.io.events)
                        self.assertTrue(flight.watchdog_errors)
                self.assert_released(flight)
                self.assertEqual([f.frame_seq for f in flight.accepted if f.frame_seq in range(702,712)],
                                 [709] if case=='fixed' else [])
                self.assertTrue(all(abs(flight.expiries[n]-local(expiry)) < 1e-6 for n in range(704,710)))
                self.assertFalse(any(r['frame_seq'] in range(702,709) for r in flight.report['corrections']
                                     if r['frame_seq'] is not None))

    def test_v56_early_position_deadline_with_real_rejected_arrow_and_ocr_overlap(self):
        import hashlib
        import cv2
        import numpy as np
        from skibo.recording_observer import _TileCache
        from src.autopilot.arrow import ArrowReader
        from src.autopilot.geometry import minimap_px_per_unit
        from src.autopilot.localizer import CorridorImage
        from src.map.recording_localizer import RecordingSiftLocalizer
        from src.tasks import input_track_replay as replay

        if not V56_REPORT.is_file():
            self.skipTest('需要 V56 本机首段失败报告')
        data = json.loads(V56_REPORT.read_bytes())
        report, = data['input_track_runs']
        debug, = data['failure_debug']
        meta = debug['frames']['latest_heading_rejection']
        image = V56_REPORT.parent/'failure_debug'/debug['failure_id']/meta['image']
        assets = V56_REPORT.parents[3]/'assets/map'
        if not image.is_file() or not (assets/'sprout_valley.png').is_file():
            self.skipTest('需要 V56 首段原帧和新芽底图')
        raw = image.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),meta['png_sha256'])
        frame = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(hashlib.sha256(frame.tobytes()).hexdigest(),meta['sha256'])
        self.assertEqual(debug['frames']['latest_capture']['sha256'],meta['sha256'])
        o = report['observer']
        final, base = o['last'],data['trajectory'][-1]
        self.assertEqual((base['frame_seq'],final['frame_seq']),(141,158))
        self.assertAlmostEqual(report['progress_m'],31.82,places=2)
        self.assertFalse(any(e['event'] in ('anchor_only','anchor_retained') for e in report['observations']['lease_events']))
        self.assertTrue(report['vertical_actions'][0]['released'])
        self.assertEqual(report['stop_release_receipts']['W']['state'],'sent')
        reads = {r['frame_seq']:r for r in o['recent_follow_arrows']}
        events = report['observations']['lease_events']
        skips = {r['frame_seq']:r for r in events if r['event']=='skipped'}
        worlds = [r for r in events if r['event']=='world_refreshed' and r['frame_seq']>=140]
        world_before = next(r['captured_at'] for r in events if r['event']=='world_refreshed' and r['frame_seq']==134)
        expiry = events[-1]['position_until']
        self.assertTrue(0.050 < events[-1]['evaluated_at']-expiry < .053)
        self.assertGreater(events[-1]['world_until'],events[-1]['evaluated_at'])
        self.assertEqual(next(r for r in o['geometry_results']['recent'] if r['frame_seq']==157)['reason'],
                         'recording_geometry_geometry_budget')
        last_heading = report['corrections'][-1]['heading']
        original_stamp = base['capture_timestamp']
        last_stamp = final['stamp']
        native = object.__new__(replay.TaskObserver)
        native.arrow = ArrowReader(asset_dir=assets)
        native.follow_visual_recheck = True
        native._last_reliable_arrow = (original_stamp,last_heading)
        with patch.object(replay,'CLOCK',return_value=last_stamp+final['age_ms']/1000):
            arrow_row = {'ms':{}}
            self.assertIsNone(native._heading(frame,last_stamp,arrow_row,required=True,soft=True,follow_core=True))
            self.assertEqual(arrow_row['heading_reason'],'off_center')

        image = cv2.imdecode(np.fromfile(assets/'sprout_valley.png',np.uint8),cv2.IMREAD_COLOR)
        matcher = RecordingSiftLocalizer(CorridorImage.recording_grid(image,minimap_px_per_unit(UNITS,60.)))
        del image
        matcher._tiles = _TileCache()
        g = final['geometry']['fixed']
        theta = math.radians(g['rotation_deg'])
        matrix = g['scale']*np.array(((math.cos(theta),-math.sin(theta)),(math.sin(theta),math.cos(theta))))
        matcher._active_profile = dict(matrix=matrix,validated_at=reads[156]['stamp'],
            first_stamp=final['geometry']['profile']['first_stamp'],last_stamp=final['geometry']['profile']['last_stamp'],
            samples=3,validations=152)
        matcher.fixed_geometry_seconds = .060
        with patch('src.map.recording_localizer.time.perf_counter',return_value=0.):
            actual = matcher.locate(frame,last_stamp,prior=(base['x'],base['y']),search_radius=180.)
        self.assertTrue(actual.accepted,matcher.geometry)
        self.assertEqual((actual.inliers,actual.second),(31,2))
        self.assertLess(math.dist(actual.position,reads[158]['xy']),.1)

        plan = self.plan
        distance = report['progress_m']*UNITS
        i = bisect_right(plan.distances,distance)-1
        a,b = plan.distances[i:i+2]
        t0,t1 = plan.timeline.times[i:i+2]
        begin = t0+(distance-a)/(b-a)*(t1-t0)
        def local(t):
            return begin+t-original_stamp

        class EarlyGap(ScriptedFlight):
            def __init__(self, case):
                super().__init__(plan,.06,'saved')
                self.seq,self.case,self.world = 140,case,local(world_before)
                self.follow_pose_priority = case not in ('v55','v56')
                self.worlds = deque(worlds)
                self.priority_at = []
                self.native = ob = object.__new__(replay.TaskObserver)
                ob.task = SimpleNamespace(_patrol_budget=lambda:None,_first_fresh_frames=self.capture)
                ob.display,ob.diagnostics = SimpleNamespace(latest=None),dict(samples=0,max_ms={})
                ob.prior,ob.stamp,ob.frame_seq = (base['x'],base['y']),0.,157
                ob.hud,ob.bbox,ob.policy = None,None,RECORDED_DEFAULT
                ob.world_stamp = ob._follow_air_world_stamp = local(final['world_stamp'])
                ob._last_reliable_arrow = (begin,last_heading)
                ob.follow_visual_recheck = True
                ob.follow_pose_priority = self.follow_pose_priority
                ob.matcher,ob.arrow = SimpleNamespace(locate=self.locate),native.arrow
                ob._follow_world_probe = SimpleNamespace(take=lambda:None,submit=self.submit,stats={},close=lambda:None)
                self.submitted = False

            def capture(self, *, time_out, previous):
                self.advance(local(last_stamp))
                yield frame,local(last_stamp)

            def submit(self, _frame, source):
                self.submitted = True
                return True

            def locate(self, _frame, stamp, **_):
                # 对照沿用原慢帧；候选只在受控的无同帧 OCR 竞争情形下替换耗时，不替换观测内容。
                slow = self.submitted or self.case=='slow_even_without_ocr'
                duration = final['age_ms']/1000 if slow else .029
                self.advance(stamp+duration)
                return replace(actual,captured_at=stamp)

            def observe_follow(self, set_world):
                return self.sample(set_world, None)

            def observe_follow_recovery(self, set_world, *, before):
                return self.sample(set_world,before)

            def sample(self, set_world, before):
                if self.seq==140 and self.clock()+self.cadence < begin-.02:
                    fix = self.observe()
                    return replace(fix,frame_seq=None)
                self.seq += 1
                self.frame += 1
                seq = self.seq
                if before is not None:
                    self.priority_at.append((seq,before))
                if seq==158:
                    ob = self.native
                    with patch.object(replay,'CLOCK',self.clock):
                        pose = (ob.observe_follow(set_world) if before is None else
                                ob.observe_follow_recovery(set_world,before=before))
                    return replace(pose,frame_id=self.frame,token=(ROUTE_ID,))
                if seq>158:
                    self.advance(max(self.clock()+.033,local(last_stamp)+.033))
                    if self.case=='still_no_heading':
                        return None
                    # 159 以后没有实测样本。替身只用于验证真正恢复需要两票、随后按原时长执行其余动作。
                    pose = self.measure(self.clock())
                    return replace(pose,frame_seq=None,heading=218. if seq in (159,160) else pose.heading)
                capture = begin if seq==141 else local(skips[seq]['captured_at'])
                evaluated = begin+.043 if seq==141 else local(skips[seq]['evaluated_at'])
                self.advance(capture)
                while self.worlds and local(self.worlds[0]['evaluated_at']) <= evaluated:
                    w = self.worlds.popleft()
                    self.advance(max(self.clock(),local(w['evaluated_at'])))
                    self.world = local(w['captured_at'])
                    set_world(self.world,w['frame_seq'])
                self.advance(evaluated)
                if seq==157:
                    return None
                read = dict(xy=(base['x'],base['y']),sigma=base['uncertainty_world'],heading=last_heading) if seq==141 else reads[seq]
                return Observation(capture,tuple(read['xy']),read['sigma'],'air',read['heading'],self.world,
                                   source='input_track_sift',frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=2.)

        for case in ('v55','v56','slow_even_without_ocr','still_no_heading','fixed'):
            with (self.subTest(case=case),patch('src.tasks.recorded_follow._CRUISE_HEADING_ANCHOR',case!='v55'),
                  patch('src.image.world_frame_guard.check_world_hud',return_value=SimpleNamespace(
                      accepted=True,reason='',to_dict=lambda:{})),
                  patch('src.image.flight_pixel_detector.detect_flight_pixels',return_value=SimpleNamespace(status='airborne'))):
                flight = EarlyGap(case)
                if case=='fixed':
                    self.assert_full_route(flight)
                    [before] = [before for seq,before in flight.priority_at if seq==158]
                    self.assertAlmostEqual(before,local(expiry))
                    submission = flight.native._follow_world_probe.stats['last_submission']
                    self.assertEqual((submission['frame_seq'],submission['captured_at']),(158,local(last_stamp)))
                    self.assertTrue(submission['after_pose'])
                else:
                    with self.assertRaises(ReplayDenied):
                        flight.run()
                    self.assertTrue(flight.watchdog_errors)
                    self.assertEqual([k for e,k,_ in flight.io.stamps if e=='down'],['W','Space'])
                    self.assertNotIn('failure_brake',flight.report)
                    if case!='still_no_heading':
                        self.assertAlmostEqual(flight.watchdog_errors[-1][0],local(expiry))
                self.assertEqual(flight.native.diagnostics['last']['heading_reason'],'off_center')
                self.assertFalse(any(f.frame_seq in range(142,159) for f in flight.accepted if f.frame_seq is not None))
                self.assertFalse(any(r['frame_seq'] in range(142,159) for r in flight.report['corrections']
                                     if r['frame_seq'] is not None))
                self.assert_released(flight)

    def test_v59_measured_straight_rejoin_waits_for_two_new_arrows_without_blind_input(self):
        if not V59_REPORT.is_file():
            self.skipTest('需要 V59 本机首弯退出段的实测记录')
        data = json.loads(V59_REPORT.read_bytes())
        report, = data['input_track_runs']
        base = data['trajectory'][-1]
        records = report['observer']['recent_follow_arrows']
        self.assertEqual((base['frame_seq'],records[-1]['frame_seq']),(176,187))
        self.assertAlmostEqual(report['progress_m'],30.307,places=2)
        self.assertFalse(any(e['event']=='heading_hold' for e in report['observations']['lease_events']))
        self.assertEqual([r['frame_seq'] for r in records if r['frame_seq']>176 and r['heading'] is not None],[178])
        self.assertTrue(all(r['accepted'] for r in report['observer']['geometry_results']['recent']))
        self.assertLess(report['corrections'][-1]['publish_ms'],.2)
        events = report['observations']['lease_events']
        stamps = {r['frame_seq']:r for r in events if r['event'] in ('skipped','anchor_only','stopped')}
        worlds = [r for r in events if r['event']=='world_refreshed' and r['frame_seq']>=169]
        plan = self.plan
        distance = report['progress_m']*UNITS
        i = bisect_right(plan.distances,distance)-1
        a,b = plan.distances[i:i+2]
        t0,t1 = plan.timeline.times[i:i+2]
        begin = t0+(distance-a)/(b-a)*(t1-t0)
        original_stamp = base['capture_timestamp']
        def local(t):
            return begin+t-original_stamp
        progress = Progress(plan,UNITS)
        start, end = progress.point(distance),progress.point(distance+12.*UNITS)
        length = math.dist(start,end)
        tx,ty = ((q-p)/length for p,q in zip(start,end))
        expiry = local(events[-1]['position_until'])
        world_177 = local(next(r['stamp'] for r in records if r['frame_seq']==177))

        class RejoinFlight(ScriptedFlight):
            def __init__(self, case):
                super().__init__(plan,.06,'saved')
                self.tape = deque(row for row in records if row['frame_seq']>=176)
                self.worlds = deque(worlds)
                self.world, self.started, self.case = None,False,case
                self.extra = 0

            def observe_follow(self, set_world):
                if not self.started and self.clock()+self.cadence < begin-.02:
                    return replace(self.observe(),frame_seq=None)
                self.started = True
                self.frame += 1
                if not self.tape:
                    self.extra += 1
                    # 后续图像未保存；这里只替换恢复后的坐标和朝向，检查完整动作和尾段。
                    t = max(self.clock()+.035,local(records[-1]['stamp'])+.037)
                    self.advance(t)
                    if self.case!='recover':
                        return None
                    if self.extra > 2:
                        return replace(self.measure(t),frame_seq=None)
                    xy = tuple(p+((t-local(records[-1]['stamp']))*10.5*UNITS)*q
                               for p,q in zip(records[-1]['xy'],(tx,ty)))
                    return Observation(t,xy,5.3,'air',214.,self.world,source='input_track_sift',
                                       frame_seq=187+self.extra,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=2.)
                row = self.tape.popleft()
                seq = row['frame_seq']
                capture = local(row['stamp'])
                timing = stamps.get(seq)
                done = local(timing['evaluated_at']) if timing is not None else capture+.021
                self.advance(capture)
                while self.worlds and local(self.worlds[0]['evaluated_at']) <= done:
                    w = self.worlds.popleft()
                    self.advance(max(self.clock(),local(w['evaluated_at'])))
                    if self.case!='world_expiry' or w['frame_seq']<=176:
                        self.world = local(w['captured_at'])
                        set_world(self.world,w['frame_seq'])
                if self.case=='world_expiry' and seq==179:
                    self.world = world_177  # 人为停止刷新后，世界许可比可用的并回位移先到期。
                    set_world(self.world,177)
                self.advance(done+(.11 if self.case=='late' and seq==185 else 0.))
                if self.case=='focus' and seq==186:
                    self.focused = False
                if self.case=='position_gap' and seq>=182:
                    return None
                x,y = row['xy']
                if self.case=='outward' and seq>=181:
                    delta = ((x-base['x'])*-ty+(y-base['y'])*tx)
                    x,y = x+2.*delta*ty,y-2.*delta*tx
                h = row['heading']
                return Observation(capture,(x,y),row['sigma'],'air',h,self.world,source='input_track_sift',
                    frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),
                    heading_sigma=10. if seq==178 else row['primary']['sigma_deg'] if h is not None else None)

        for case in ('v59','recover','missing','outward','focus','position_gap','late','world_expiry'):
            with self.subTest(case=case),patch('src.tasks.recorded_follow._HEADING_REJOIN_HOLD',case!='v59'):
                flight = RejoinFlight(case)
                if case=='recover':
                    self.assert_full_route(flight)
                    accepted = {r.frame_seq for r in flight.accepted}
                    self.assertNotIn(188,accepted)  # 第一票不是恢复，也不单独发键。
                    self.assertIn(189,accepted)
                else:
                    with self.assertRaises(ReplayDenied):
                        flight.run()
                    self.assertEqual([k for e,k,_ in flight.io.stamps if e=='down' and k in ('W','Space','Ctrl')],['W','Space'])
                    if case in ('v59','late'):
                        self.assertAlmostEqual(flight.watchdog_errors[-1][0],expiry)
                    if case in ('focus','position_gap','late','world_expiry','missing'):
                        self.assertNotIn(('down','S'),flight.io.events)
                holds = [e for e in flight.report['observations']['lease_events']
                         if e['event']=='heading_hold' and e['issue']=='fresh_straight_rejoin_only']
                self.assertEqual(bool(holds),case in ('recover','missing','focus','world_expiry'))
                if case=='recover':
                    self.assertEqual(holds[0]['frame_seq'],185)
                    self.assertLess(holds[0]['evaluated_at'],expiry)
                    for e in holds:
                        fix = next(r for r in records if r['frame_seq']==e['frame_seq'])
                        f,_,_ = project(fix['xy'],start,end)
                        self.assertLessEqual(e['position_until'],e['captured_at']+.28+1e-9)
                        self.assertLessEqual(e['position_until'],e['captured_at']+
                            (length*(1.-f)-2.*UNITS-fix['sigma'])/(18.*UNITS)+1e-9)
                        self.assertTrue(e['position_until'] <= begin+1.15)
                if case=='world_expiry':
                    expired, = flight.watchdog_errors
                    self.assertAlmostEqual(expired[0],world_177+.65)
                    self.assertAlmostEqual(holds[-1]['valid_until'],world_177+.65)
                    self.assertGreater(holds[-1]['position_until'],world_177+.65)
                if case not in ('recover','focus'):
                    self.assertTrue(all(at <= begin+1.15 for kind,key,at in flight.io.stamps if (kind,key)==('up','W')))
                self.assertFalse(any(row['frame_seq'] is not None and 177 <= row['frame_seq'] <= 188
                                     for row in flight.report['corrections']))
                self.assert_released(flight)

    def test_v60_original_sixth_ascent_window_and_real_first_arrow(self):
        import hashlib
        import cv2
        import numpy as np
        from src.autopilot.arrow import ArrowReader, gold_membership
        from src.autopilot.geometry import crop_minimap
        from src.tasks import input_track_replay as replay

        if not V60_REPORT.is_file():
            self.skipTest('需要 V60 本机第六段升降的实测记录')
        data = json.loads(V60_REPORT.read_bytes())
        run, = data['input_track_runs']
        debug, = data['failure_debug']
        meta = debug['frames']['latest_heading_rejection']
        path = V60_REPORT.parent/'failure_debug'/debug['failure_id']/meta['image']
        if not path.is_file():
            self.skipTest('需要 V60 本机末帧原图')
        raw = path.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),meta['png_sha256'])
        image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(),meta['sha256'])
        reader = ArrowReader(asset_dir=V60_REPORT.parents[3]/'assets/map')
        self.assertTrue(reader.prepare_follow_outline())
        self.assertFalse(reader.read_frame(image).accepted)
        optical = reader.read_follow_corroborated_outline(image)
        self.assertEqual((optical.heading,optical.sigma_deg),(342.,10.))
        erased = image.copy()
        roi = crop_minimap(erased,16).image
        y,x = np.mgrid[:33,:33]
        roi[((x-16.5)**2+(y-16.)**2<=64)&(roi[...,0]>175)&(gold_membership(roi)==0)] = (40,40,40)
        self.assertFalse(reader.read_follow_corroborated_outline(erased).accepted)

        base = data['trajectory'][-1]
        last = run['observer']['last']
        arrows = {row['frame_seq']:row for row in run['observer']['recent_follow_arrows']}
        events = run['observations']['lease_events']
        decisions = {r['frame_seq']:r for r in events if r['event'] in ('skipped','stopped')}
        worlds = [row for row in events if row['event']=='world_refreshed']
        self.assertEqual((base['frame_seq'],last['frame_seq'],last['fix']['inliers']),(944,957,72))
        self.assertEqual((len(run['vertical_actions']),run['stop_release_receipts']['Space']['state']),(6,'sent'))
        self.assertNotIn('released',run['vertical_actions'][-1])
        self.assertTrue(all(row['released'] for row in run['vertical_actions'][:-1]))
        self.assertAlmostEqual(run['progress_m'],393.21,places=2)
        self.assertAlmostEqual(decisions[957]['evaluated_at']-decisions[957]['position_until'],.0164,places=4)
        prior = arrows[944]['reference']
        self.assertGreater(meta['captured_at']-prior['captured_at'],.90)
        plan = self.plan
        distance = run['progress_m']*UNITS
        i = bisect_right(plan.distances,distance)-1
        s0,s1 = plan.distances[i:i+2]
        t0,t1 = plan.timeline.times[i:i+2]
        begin = t0+(distance-s0)/(s1-s0)*(t1-t0)
        def local(stamp):
            return begin+stamp-base['capture_timestamp']
        expiry = local(decisions[957]['position_until'])

        class AscentFlight(ScriptedFlight):
            def __init__(self, case):
                super().__init__(plan,.06,'saved')
                self.case, self.seq = case,943
                self.worlds = deque(worlds)
                self.world = None
                ob = self.native = object.__new__(replay.TaskObserver)
                ob.arrow, ob.follow_outline_enabled = reader,True
                ob._last_reliable_arrow = local(prior['captured_at']),prior['heading']
                ob._token, ob.valid_context = (ROUTE_ID,),lambda: self.focused
                ob.task = SimpleNamespace(_patrol_units=UNITS)
                self.raw_row = None

            def note_follow_vertical_motion(self, fix, course, *, before):
                with patch.object(replay,'CLOCK',self.clock):
                    self.native.note_follow_vertical_motion(fix,course,before=before)

            def observe_follow(self, set_world):
                if self.seq==943 and self.clock()+self.cadence < begin-.015:
                    return replace(self.observe(),frame_seq=None)
                self.seq += 1
                self.frame += 1
                seq = self.seq
                ob = self.native
                snapshot = getattr(ob,'_follow_motion',None)
                ob._follow_motion = None
                if seq > 957:
                    t = self.clock()+.035
                    self.advance(t)
                    if self.case!='recover':
                        return None
                    if seq==958:
                        # 第一张实际图之后的帧未保留；第二票和后续动作使用替身。
                        x,y = arrows[957]['xy']
                        return Observation(t,(x+.8,y-.45),4.94,'air',342.,self.world,source='input_track_sift',
                            frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=2.)
                    return replace(self.measure(t),frame_seq=None)
                row = arrows.get(seq)
                stamp = local(row['stamp'] if row is not None else decisions[seq]['captured_at'])
                done = local(decisions[seq]['evaluated_at']) if seq in decisions else stamp+.028
                self.advance(stamp)
                while self.worlds and local(self.worlds[0]['evaluated_at']) <= done:
                    w = self.worlds.popleft()
                    self.advance(max(self.clock(),local(w['evaluated_at'])))
                    self.world = local(w['captured_at'])
                    set_world(self.world,w['frame_seq'])
                self.advance(done)
                if row is None:
                    return None
                xy, heading = tuple(row['xy']),row['heading']
                sigma = 10. if heading is not None else None
                if seq==957:
                    ob.frame_seq, ob.world_stamp = seq,self.world
                    with patch.object(replay,'CLOCK', self.clock):
                        ref = ob._motion_reference(snapshot,stamp,xy,{'frame_id':self.frame})
                        self.raw_row = {'ms':{}}
                        heading = ob._heading(image,stamp,self.raw_row,required=True,soft=True,follow_core=True,motion=ref)
                    sigma = self.raw_row['heading_sigma']
                fix = Observation(stamp,xy,row['sigma'],'air',heading,self.world,source='input_track_sift',
                    frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=sigma)
                ob.candidate, ob.stamp = fix,stamp
                return fix

        for case in ('v60','recover','no_second'):
            with self.subTest(case=case),patch('src.tasks.recorded_follow._VERTICAL_HEADING_CONTINUITY',case!='v60'):
                flight = AscentFlight(case)
                if case=='recover':
                    self.assert_full_route(flight)
                    self.assertIn(958,{p.frame_seq for p in flight.accepted})
                else:
                    with self.assertRaisesRegex(ReplayDenied,'定位|朝向'):
                        flight.run()
                    self.assertFalse(flight.report['vertical_actions'][-1].get('released'))
                    self.assertNotIn(('down','S'),flight.io.events)
                    self.assertTrue(flight.watchdog_errors)
                decisions_new = flight.report['observations']['lease_events']
                held = [e for e in decisions_new if e['issue']=='fresh_vertical_motion_only']
                self.assertNotIn(957,{p.frame_seq for p in flight.accepted})
                self.assertFalse(any(r['frame_seq'] is not None and 945 <= r['frame_seq'] <= 957
                                     for r in flight.report['corrections']))
                if case=='v60':
                    self.assertFalse(held)
                    self.assertIsNone(flight.raw_row['heading'])
                    self.assertAlmostEqual(flight.watchdog_errors[0][0],expiry)
                else:
                    self.assertTrue(held)
                    self.assertEqual(held[0]['frame_seq'],955)
                    self.assertLess(held[0]['evaluated_at'],expiry)
                    self.assertTrue(any(e['event']=='anchor_only' and e['frame_seq']==957 for e in decisions_new))
                    self.assertEqual(flight.raw_row['heading'],342.)
                    self.assertEqual(flight.raw_row['heading_source'],'follow_motion_corroborated_outline')
                    self.assertEqual(flight.raw_row['heading_motion_reference']['frame_seq'],956)
                    self.assertEqual(flight.native._last_reliable_arrow,(local(prior['captured_at']),prior['heading']))
                self.assert_released(flight)

    def test_v61_startup_uses_completed_world_result_before_slow_capture_and_hud(self):
        import hashlib
        import cv2
        import numpy as np
        from src.autopilot.arrow import ArrowReader
        from src.tasks import input_track_replay as replay
        from src.tasks.screen_state import WorldScreenReading, WorldScreenSource

        if not V61_REPORT.is_file():
            self.skipTest('需要 V61 本机起步失读记录')
        data = json.loads(V61_REPORT.read_bytes())
        run, = data['input_track_runs']
        debug, = data['failure_debug']
        meta = debug['frames']['latest_capture']
        pic = V61_REPORT.parent/'failure_debug'/debug['failure_id']/meta['image']
        if not pic.is_file():
            self.skipTest('需要 V61 本机起步末帧原图')
        raw = pic.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),meta['png_sha256'])
        image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(),meta['sha256'])
        reader = ArrowReader(asset_dir=V61_REPORT.parents[3]/'assets/map')
        observer = run['observer']
        final = observer['last']
        base = data['trajectory'][-1]
        arrows = {row['frame_seq']:row for row in observer['recent_follow_arrows']}
        self.assertEqual((base['frame_seq'],final['frame_seq'],final['fix']['inliers']),(59,61,54))
        self.assertAlmostEqual(reader.read_frame(image).heading,final['heading'],places=4)
        self.assertAlmostEqual(run['progress_m'],3.76,places=2)
        self.assertEqual([run['stop_release_receipts'][k]['state'] for k in ('W','Space')],['sent','sent'])
        events = run['observations']['lease_events']
        missing = next(e for e in events if e['frame_seq']==60)
        recovered = next(e for e in events if e['event']=='recovered' and e['frame_seq']==59)
        stopped = events[-1]
        ready = observer['world_ocr_worker']['last']
        late_take = observer['world_ocr_worker']['last_submission']['submitted_at']
        self.assertEqual((ready['frame_seq'],ready['decision'],stopped['frame_seq']),(58,'accepted',61))
        self.assertTrue(ready['completed_at'] < missing['evaluated_at'] < stopped['world_until'] < late_take)
        self.assertLess(stopped['world_until'],stopped['position_until'])
        plan = self.plan
        distance = run['progress_m']*UNITS
        i = bisect_right(plan.distances,distance)-1
        s0,s1 = plan.distances[i:i+2]
        t0,t1 = plan.timeline.times[i:i+2]
        begin = t0+(distance-s0)/(s1-s0)*(t1-t0)
        stamp0 = base['capture_timestamp']
        def local(t):
            return begin+t-stamp0
        old_world = local(stopped['world_until']-.65)
        new_world = local(ready['captured_at'])
        expiry = local(stopped['valid_until'])

        class EarlyAscent(ScriptedFlight):
            def __init__(self, case):
                super().__init__(plan,.06,'saved')
                self.seq,self.case,self.early_take = 58,case,case!='v61'
                self.refreshed_at = []
                native = self.native = object.__new__(replay.TaskObserver)
                native._token = (ROUTE_ID,'sprout_valley','replay')
                native._context = lambda: native._token
                native.task = SimpleNamespace(_patrol_budget=lambda:None,_first_fresh_frames=self.capture)
                native.display = SimpleNamespace(latest=None)
                native.policy,native.hud,native.bbox = RECORDED_DEFAULT,None,None
                native.arrow = reader
                native.matcher = SimpleNamespace(locate=self.locate)
                native.frame_seq,native.stamp,native.prior = 60,local(missing['captured_at']),tuple(arrows[59]['xy'])
                native.world_stamp,native.follow_early_world_take = old_world,self.early_take
                native.diagnostics = dict(samples=0,max_ms={},last=dict(phase='airborne',soft_miss='position_quality_unknown'))
                source = WorldScreenSource(new_world,58,ready['frame_id'],native._token)
                completed = expiry+.02 if case=='late_result' else local(ready['completed_at'])
                self.queued = WorldScreenReading(source,'world','ok',completed,ready['elapsed_ms'])
                native._follow_world_probe = SimpleNamespace(take=self.take,submit=lambda *_:False,stats=dict(accepted=0,dropped=0))

            def take(self):
                if self.queued is not None and self.clock() >= self.queued.completed_at:
                    result,self.queued = self.queued,None
                    return result

            def capture(self, **_):
                self.advance(local(meta['captured_at'])+final['ms']['frame']/1000)
                yield image,local(meta['captured_at'])

            def hud(self, *_):
                self.advance(local(late_take))
                return SimpleNamespace(accepted=True,to_dict=lambda:{},reason='')

            def locate(self, _frame, stamp, **_):
                self.advance(local(stopped['evaluated_at']))
                return SimpleNamespace(accepted=self.case!='position_lost',captured_at=stamp,
                    position=tuple(arrows[61]['xy']),sigma=arrows[61]['sigma'],backend='sift',to_dict=lambda:{})

            def observe_follow(self, set_world):
                if self.seq==58 and self.clock()+self.cadence < begin-.02:
                    fix = self.observe()
                    return replace(fix,frame_seq=None,world_stamp=min(fix.stamp,old_world))
                self.seq += 1
                self.frame += 1
                seq = self.seq
                if seq==59:
                    self.advance(local(recovered['evaluated_at']))
                    return Observation(begin,tuple(arrows[59]['xy']),arrows[59]['sigma'],'air',arrows[59]['heading'],old_world,
                        source='input_track_sift',frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=2.68)
                if seq==60:
                    self.advance(local(missing['evaluated_at']))
                    return None
                if seq==61:
                    def world(stamp, number):
                        self.refreshed_at.append((self.clock(),stamp,number))
                        return set_world(stamp,number)
                    with (patch.object(replay,'CLOCK',self.clock),
                          patch('src.image.world_frame_guard.check_world_hud',side_effect=self.hud),
                          patch('src.image.flight_pixel_detector.detect_flight_pixels',return_value=SimpleNamespace(status='airborne'))):
                        fix = self.native.observe_follow(world)
                    return replace(fix,frame_id=self.frame,token=(ROUTE_ID,)) if fix is not None else None
                self.advance(self.clock()+self.cadence)
                if self.case!='recover':
                    return None
                # 61 之后没有实际图像或真实续飞；第二帧及后续动作使用替身。
                fix = self.measure(self.clock())
                return replace(fix,frame_seq=62 if seq==62 else None)

        for case in ('v61','recover','late_result','position_lost'):
            with self.subTest(case=case):
                flight = EarlyAscent(case)
                if case=='recover':
                    self.assert_full_route(flight)
                    self.assertIn(62,{f.frame_seq for f in flight.accepted})
                else:
                    with self.assertRaises(ReplayDenied):
                        flight.run()
                    self.assertEqual([k for e,k,_ in flight.io.stamps if e=='down'],['W','Space'])
                    self.assertNotIn('released',flight.report['vertical_actions'][0])
                    self.assertAlmostEqual(flight.watchdog_errors[-1][0],new_world+.65 if case=='position_lost' else expiry)
                self.assertNotIn(61,{f.frame_seq for f in flight.accepted})
                self.assert_released(flight)
                details = flight.native._follow_world_probe.stats['last']
                taken,src,seq = flight.refreshed_at[0]
                self.assertEqual((src,seq),(new_world,58))
                if case in ('recover','position_lost'):
                    self.assertTrue(details['lease_refreshed'] and details['before_capture'])
                    self.assertTrue(local(ready['completed_at']) <= taken < expiry)
                else:
                    self.assertFalse(details['lease_refreshed'])
                    self.assertGreater(taken,expiry)

    def test_v62_real_ascent_finishes_on_time_despite_forward_progress(self):
        import hashlib
        import runpy
        import cv2
        import numpy as np
        from src.autopilot.arrow import ArrowReader

        if not V62_REPORT.is_file():
            self.skipTest('需要 V62 本机早停证据')
        bundle = V62_REPORT.parents[5]
        frozen = bundle/'ready/code/src/tasks/recorded_follow.py'
        manifest = (bundle/'ready-manifest.json').read_bytes()
        self.assertEqual(hashlib.sha256(manifest).hexdigest(),
                         'eb52d881407883470ea9281903e67d192aea1386882983522c1cb92f617d645d')
        item = next(r for r in json.loads(manifest)['files'] if r['path']=='code/src/tasks/recorded_follow.py')
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),item['sha256'])
        old_follow = runpy.run_path(str(frozen))['follow']
        data = json.loads(V62_REPORT.read_bytes())
        run, = data['input_track_runs']
        debug, = data['failure_debug']
        meta = debug['frames']['latest_capture']
        image_path = V62_REPORT.parent/'failure_debug'/debug['failure_id']/meta['image']
        if not image_path.is_file():
            self.skipTest('需要 V62 本机末帧原图')
        raw = image_path.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),meta['png_sha256'])
        image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(),meta['sha256'])
        reader = ArrowReader(asset_dir=V62_REPORT.parents[3]/'assets/map')
        final = run['observer']['last']
        self.assertAlmostEqual(reader.read_frame(image).heading,final['heading'],places=4)
        self.assertEqual((final['frame_seq'],final['fix']['inliers']),(152,34))
        self.assertFalse(run['observations']['skipped'])
        stops = run['stop_release_receipts']
        action, = run['vertical_actions']
        start_row = run['vertical_start']
        first_yaw = run['corrections'][0]
        start = first_yaw['pose_ready_at']-first_yaw['at']
        end = stops['Space']['release_end']-start
        last_eval = stops['W']['send_at']-start
        self.assertTrue(0. < end-last_eval < .002)
        self.assertGreater(run['progress_m']-start_row['end_m'],6.)
        measurements = data['trajectory']
        world_rows = [e for e in run['observations']['lease_events'] if e['event']=='world_refreshed']
        angles = {r['frame_seq']:r['heading'] for r in (*run['corrections'],*run['observer']['recent_follow_arrows'])}
        evaluated = {r['frame_seq']:r['pose_ready_at']-start for r in run['corrections']}
        angle_seqs = sorted(angles)
        first_stamp = measurements[0]['capture_timestamp']-start
        plan = self.plan
        position = run['progress_m']*UNITS
        i = bisect_right(plan.distances,position)-1
        s0,s1 = plan.distances[i:i+2]
        t0,t1 = plan.timeline.times[i:i+2]
        tail_at = t0+(position-s0)/(s1-s0)*(t1-t0)

        class MeasuredLead(ScriptedFlight):
            def __init__(self):
                super().__init__(plan,.06,'saved')
                self.rows = deque(measurements)

            def observe_follow(self, set_world):
                self.frame += 1
                if self.clock()+.04 < min(plan.walk.at,first_stamp):
                    self.advance(self.clock()+.04)
                    return self.measure(self.clock())
                if not self.rows:
                    self.advance(self.clock()+self.cadence)
                    # 失去实测之后只验证后续动作可继续，不能推断实际航线结果。
                    return replace(self.measure(tail_at+self.clock()-last_eval),stamp=self.clock(),world_stamp=self.clock())
                r = self.rows.popleft()
                seq, stamp = r['frame_seq'],r['capture_timestamp']-start
                # 保留实测采集时刻；无详细耗时和早段 OCR 的帧用确定性替身。
                ready = (end-action['seconds'] if seq==start_row['frame_seq']
                         else last_eval if seq==152 else evaluated.get(seq,stamp+.023))
                self.advance(max(self.clock(),ready))
                world = max((e['captured_at']-start for e in world_rows if e['captured_at']-start <= stamp
                             and e['evaluated_at']-start <= self.clock()),default=stamp)
                if seq in angles:
                    heading = angles[seq]
                else:
                    # 原报告只保留最近帧和转向帧箭头；中间角度明确为插值，不冒充原读数。
                    i = bisect_right(angle_seqs,seq)
                    a,b = angle_seqs[i-1:i+1]
                    heading = (angles[a]+(seq-a)/(b-a)*angle_diff(angles[b],angles[a]))%360.
                return Observation(stamp,(r['x'],r['y']),r['uncertainty_world'],'air',heading,world,
                                   source='input_track_sift',frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=2.66)

            def run(self, controller=follow):
                return controller(self.plan,self.owner,self,self.measure(0.),units=UNITS,report=self.report,
                                  clock=self.clock,wait=lambda delay:self.advance(self.clock()+delay),watch=False)

        old = MeasuredLead()
        with self.assertRaisesRegex(ReplayDenied,'升降已越出源动作空间范围'):
            old.run(old_follow)
        self.assertAlmostEqual(old.report['progress_m'],run['progress_m'],places=3)
        self.assertEqual(old.report['failure_brake']['frame_seq'],152)
        self.assertAlmostEqual(old.report['vertical_actions'][0]['held_seconds'],last_eval-(end-action['seconds']),places=6)
        self.assert_released(old)
        new = MeasuredLead()
        self.assert_full_route(new)
        self.assertNotIn('failure_brake',new.report)
        first = new.report['vertical_actions'][0]
        self.assertAlmostEqual(first['release_at'],end,places=6)
        self.assertGreater(first['post_release_offset_m'],6.)
        w_up = next(t for e,k,t in new.io.stamps if (e,k)==('up','W'))
        self.assertGreater(w_up,first['release_at'])

    def test_v63_recovery_votes_use_original_world_deadline_not_a_second_age_gate(self):
        import hashlib
        import runpy
        if not V63_WORLD_REPORT.is_file():
            self.skipTest('需要 V63 本机 332 米恢复时序')
        manifest = (V63_DATA.parents[1]/'ready-manifest.json').read_bytes()
        self.assertEqual(hashlib.sha256(manifest).hexdigest(),
                         '29c44af6800d3f9d63d8215ffb8f61d03245d8f08689bbd68cb40321ddc82193')
        rel = 'code/src/tasks/recorded_follow.py'
        original = next(r for r in json.loads(manifest)['files'] if r['path']==rel)
        frozen = V63_DATA.parent/rel
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),original['sha256'])
        old_follow = runpy.run_path(str(frozen))['follow']
        data = json.loads(V63_WORLD_REPORT.read_bytes())
        run, = data['input_track_runs']
        events = run['observations']['lease_events']
        rows = {e['frame_seq']:e for e in events if e['frame_seq'] in range(695,700)}
        refresh = next(e for e in events if e['event']=='world_refreshed' and e['frame_seq']==691)
        readings = {r['frame_seq']:r for r in run['observer']['recent_follow_arrows']}
        base = data['trajectory'][-1]
        self.assertEqual(base['frame_seq'],694)
        self.assertEqual([rows[n]['issue'] for n in (697,698)],['position','position'])
        self.assertTrue(all(.55 < rows[n]['evaluated_at']-refresh['captured_at'] < .65 for n in (697,698)))
        self.assertTrue(all(readings[n]['heading'] is not None for n in range(696,699)))
        plan = self.plan
        s = run['progress_m']*UNITS
        i = bisect_right(plan.distances,s)-1
        a,b = plan.distances[i:i+2]
        ta,tb = plan.timeline.times[i:i+2]
        begin = ta+(s-a)/(b-a)*(tb-ta)
        def local(at):
            return begin+at-base['capture_timestamp']
        old_world = local(next(e['captured_at'] for e in events if e['event']=='world_refreshed' and e['frame_seq']==687))
        new_world = local(refresh['captured_at'])
        deadline = local(rows[699]['world_until'])

        class WorldGap(ScriptedFlight):
            def __init__(self):
                super().__init__(plan,.065,'saved')
                self.seq, self.world = 693,old_world

            def observe_follow(self, world_evidence):
                if self.seq==693 and self.clock()+self.cadence < begin-.02:
                    p = self.observe()
                    return replace(p,frame_seq=None,world_stamp=min(p.stamp,old_world))
                self.frame += 1
                self.seq += 1
                if self.seq > 699:
                    return None  # 不虚构续到结果，原世界证据到期仍该停。
                r = readings[self.seq]
                stamp = local(r['stamp'])
                if self.seq==695:
                    self.advance(local(refresh['evaluated_at']))
                    world_evidence(new_world,691)
                    self.world = new_world
                self.advance(local(rows[self.seq]['evaluated_at']) if self.seq in rows else stamp+.04)
                return Observation(stamp,tuple(r['xy']),r['sigma'],'air',r['heading'],self.world,
                    source='input_track_sift',frame_seq=self.seq,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=3.)

            def run(self, controller):
                return controller(self.plan,self.owner,self,self.measure(0.),units=UNITS,report=self.report,clock=self.clock,
                                  wait=lambda delay:self.advance(self.clock()+delay),watch=False)

        for controller, accepted in ((old_follow,[]),(follow,[697,698])):
            flight = WorldGap()
            with self.assertRaises(ReplayDenied):
                flight.run(controller)
            self.assertEqual([p.frame_seq for p in flight.accepted if p.frame_seq in range(695,700)],accepted)
            self.assertAlmostEqual(flight.watchdog_errors[-1][0],deadline)
            self.assertNotIn(('down','S'),flight.io.events)
            self.assert_released(flight)

    def test_v64_braked_heading_loss_can_reacquire_without_replaying_completed_ascents(self):
        import hashlib
        import runpy
        import cv2
        import numpy as np
        from src.autopilot.arrow import ArrowReader
        if not V64_REPORT.is_file():
            self.skipTest('需要 V64 本机 348 米刹车证据')
        data = json.loads(V64_REPORT.read_bytes())
        real, = data['input_track_runs']
        original_bytes = (V64_DATA.parents[1]/'ready-manifest.json').read_bytes()
        self.assertEqual(hashlib.sha256(original_bytes).hexdigest(),
                         'b3629e29b7b44aa6f5f3d9e5e3ba3dcaf06ba3864c2938cfb41afdacff7a6532')
        rel = 'code/src/tasks/recorded_follow.py'
        row = next(p for p in json.loads(original_bytes)['files'] if p['path']==rel)
        frozen = V64_DATA.parent/rel
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),row['sha256'])
        old_follow = runpy.run_path(str(frozen))['follow']
        debug, = data['failure_debug']
        meta = debug['frames']['latest_capture']
        raw = (V64_REPORT.parent/'failure_debug'/debug['failure_id']/meta['image']).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),meta['png_sha256'])
        image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(),meta['sha256'])
        reader = ArrowReader(asset_dir=V64_DATA/'assets/map')
        self.assertFalse(reader.read_frame(image).accepted)
        base = data['trajectory'][-1]
        readings = {r['frame_seq']:r for r in real['observer']['recent_follow_arrows']}
        self.assertEqual((base['frame_seq'],max(readings)),(1013,1038))
        self.assertTrue(all(r['heading'] is None for r in readings.values()))
        self.assertEqual(real['failure_brake']['status'],'released')
        self.assertEqual(len(real['vertical_actions']),5)
        plan = self.plan
        s = real['progress_m']*UNITS
        i = bisect_right(plan.distances,s)-1
        lo,hi = plan.distances[i:i+2]
        t0,t1 = plan.timeline.times[i:i+2]
        begin = t0+(s-lo)/(hi-lo)*(t1-t0)
        anchor_at = base['capture_timestamp']
        def local(t):
            return begin+t-anchor_at
        last = readings[1038]
        end_source = min((math.dist(last['xy'],p),plan.timeline.times[j]+f*(plan.timeline.times[j+1]-plan.timeline.times[j]))
                         for j,(a,b) in enumerate(zip(plan.geometry,plan.geometry[1:]))
                         for f,p,length in (project(last['xy'],a,b),) if length)[1]
        skipped = {e['frame_seq']:e for e in real['observations']['lease_events'] if e['event']=='skipped'}
        hint = real['corrections'][-1]['heading']  # 1013 未保留方向；只用于相同替身的前置控制。

        class ResumeFlight(ScriptedFlight):
            def __init__(self, fault=None):
                super().__init__(plan,.045,'saved')
                self.seq,self.fault = 1012,fault
                self.searches = []
                self.shift = None
                self.stopped = False

            def advance(self, until):
                if self.owner.done.is_set():
                    self.clock.now = until
                else:
                    super().advance(until)

            def observe_follow(self, world_evidence):
                if self.seq==1012 and self.clock()+self.cadence < begin-.02:
                    return replace(self.observe(),frame_seq=None)
                self.frame += 1
                if self.shift is not None:
                    self.advance(self.clock()+self.cadence)
                    return replace(self.measure(self.clock()+self.shift),stamp=self.clock(),world_stamp=self.clock())
                self.seq += 1
                n = self.seq
                if n>1038:
                    self.advance(self.clock()+self.cadence)
                    return None
                if n in readings:
                    r = readings[n]
                    stamp,xy,sigma = local(r['stamp']),tuple(r['xy']),r['sigma']
                else:
                    # 1014–1022 缺原坐标，按已保存两端插值，不能冒充实测。
                    first = readings[min(readings)]
                    f = (n-1013)/(min(readings)-1013)
                    stamp = begin+f*(first['stamp']-anchor_at)
                    xy = tuple(a+f*(b-a) for a,b in zip((base['x'],base['y']),first['xy']))
                    sigma = base['uncertainty_world']
                self.advance(stamp)
                world_evidence(stamp,n)
                self.advance(local(skipped[n]['evaluated_at']) if n in skipped else stamp+.025)
                return Observation(stamp,xy,sigma,'air',hint if n==1013 else None,stamp,
                    source='input_track_sift',frame_seq=n,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=10.)

            def begin_follow_rejoin(self, prior):
                self.stopped = True

            def set_follow_rejoin_owner(self, owner):
                if owner is not None:
                    self.owner = owner

            def observe_rejoin(self, *, expanded):
                self.searches.append(expanded)
                self.frame += 1
                self.advance(self.clock()+.05)
                xy = tuple(last['xy'])
                # 停车后的画面未留存：仅以替身验证重新取证及后继动作。
                ahead = saved_xy(plan,end_source+.5)
                heading = math.degrees(math.atan2(ahead[1]-xy[1],ahead[0]-xy[0]))%360.
                if self.fault=='no_heading' or len(self.searches)<4:
                    heading = None
                if self.fault=='focus' and len(self.searches)==3:
                    self.focused = False
                return Observation(self.clock(),xy,.1,'air',heading,self.clock(),source='input_track_sift',
                                   frame_seq=2000+self.frame,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=2.)

            def end_follow_rejoin(self):
                if 'W' in self.io.held:
                    self.shift = end_source-self.clock()

            def run(self, controller=follow):
                return controller(plan,self.owner,self,self.measure(0.),units=UNITS,report=self.report,
                                  clock=self.clock,wait=lambda delay:self.advance(self.clock()+delay),watch=False)

        old = ResumeFlight()
        with self.assertRaisesRegex(ReplayDenied,'朝向连续缺失'):
            old.run(old_follow)
        self.assertFalse(old.stopped)
        self.assert_released(old)
        for fault in (None,'no_heading','focus'):
            with self.subTest(fault=fault):
                f = ResumeFlight(fault)
                if fault is None:
                    self.assertEqual(f.run()['status'],'complete')
                    self.assertTrue(f.report['brake_confirmed'])
                    self.assertEqual(len(f.report['vertical_actions']),6)
                    self.assertTrue(all(a['released'] for a in f.report['vertical_actions']))
                    self.assertEqual([k for e,k,_ in f.io.stamps if e=='down'],['W',*['Space']*5,'S','W','Space','S'])
                    row, = f.report['stopped_recovery']['attempts']
                    self.assertEqual(row['state'],'resumed')
                else:
                    with self.assertRaises(ReplayDenied):
                        f.run()
                    self.assertEqual([k for e,k,_ in f.io.stamps if e=='down'],['W',*['Space']*5,'S'])
                    self.assertEqual(len(f.report['vertical_actions']),5)
                self.assert_released(f)
                self.assertTrue(f.stopped)

    def test_fixed_center_outline_recovers_only_fresh_supported_native_arrows(self):
        import hashlib
        import cv2
        import numpy as np
        from src.autopilot.arrow import ArrowReader, gold_membership
        from src.autopilot.geometry import crop_minimap
        from src.tasks import input_track_replay as replay

        reports = (V55_REPORT,V56_REPORT,V57_REPORT,*V57_EARLY_REPORTS)
        if not all(path.is_file() for path in reports):
            self.skipTest('需要 V55–V57 本机留存复核夹具')
        observer = object.__new__(replay.TaskObserver)
        observer.arrow = reader = ArrowReader(asset_dir=FIXTURE.parents[1]/'assets/map')
        observer.follow_visual_recheck = True
        self.assertTrue(reader.prepare_follow_outline())
        for path, expected, can_use in zip(reports,(90.,216.,51.,None,None),(True,False,True,False,False)):
            with self.subTest(run=path.parent.name):
                data = json.loads(path.read_bytes())
                report, = data['input_track_runs']
                debug, = data['failure_debug']
                meta = debug['frames']['latest_heading_rejection']
                png = path.parent/'failure_debug'/debug['failure_id']/meta['image']
                raw = png.read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(),meta['png_sha256'])
                frame = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                self.assertEqual(hashlib.sha256(frame.tobytes()).hexdigest(),meta['sha256'])
                stamp = meta['captured_at']
                seq = meta['details']['frame_seq']
                pos = next(row for row in report['observer']['geometry_results']['recent'] if row['frame_seq']==seq)
                self.assertTrue(pos['accepted'])
                heading = reader.read_follow_outline(frame)
                self.assertEqual(heading.heading,expected)
                self.assertEqual(reader.read_follow_corroborated_outline(frame).accepted,path==V55_REPORT)
                self.assertFalse(reader.read_frame(frame).accepted)
                accepted = next(r for r in reversed(data['trajectory']) if r['frame_seq'] is not None and r['frame_seq']<seq)
                ref = next((r for r in report['observer']['recent_follow_arrows']
                            if r['frame_seq']==accepted['frame_seq']),None)
                val = ref['heading'] if ref else next(r['heading'] for r in reversed(report['corrections'])
                                                       if r['frame_seq']==accepted['frame_seq'])
                observer._last_reliable_arrow = (accepted['capture_timestamp'],val)
                elapsed = next((e['evaluated_at']-stamp for e in report['observations']['lease_events']
                                if e['frame_seq']==seq and e['event']=='skipped'),report['observer']['last']['age_ms']/1000.)
                with patch.object(replay,'CLOCK',return_value=stamp+elapsed):
                    observer.follow_outline_enabled = False
                    self.assertIsNone(observer._heading(frame,stamp,{'ms':{}},required=True,soft=True,follow_core=True))
                    observer.follow_outline_enabled = True
                    row = {'ms':{}}
                    actual = observer._heading(frame,stamp,row,required=True,soft=True,follow_core=True)
                    self.assertEqual(actual,expected if can_use else None)
                    if can_use:
                        self.assertEqual(row['heading_source'],'follow_center_outline')
                        self.assertGreaterEqual(row['heading_sigma'],10.)
                        self.assertFalse(_YawResponse.confident(Observation(stamp,(0.,0.),1.,'air',actual,
                                                                            heading_sigma=row['heading_sigma'])))
                        observer._last_reliable_arrow = (stamp-.1,(expected+60.)%360.)
                        self.assertIsNone(observer._heading(frame,stamp,{'ms':{}},required=True,soft=True,follow_core=True))
                if can_use:
                    # 相同金色轮廓，移去白边后仍不可取该角度。
                    roi = crop_minimap(frame,16).image
                    y,x = np.mgrid[:33,:33]
                    roi[((x-16.5)**2+(y-16.)**2<=64)&(roi[...,0]>175)&(gold_membership(roi)==0)] = (40,40,40)
                    erased = reader.read_follow_outline(frame)
                    self.assertEqual(erased.score,heading.score)
                    self.assertEqual(erased.reason,'outline_pigment')

    def test_v53_near_edge_return_does_not_accept_or_renew_rejected_positions(self):
        if not V53_PROJECTION_REPORT.is_file():
            self.skipTest('需要 V53 本机偏航时序')
        data = json.loads(V53_PROJECTION_REPORT.read_bytes())
        report, = data['input_track_runs']
        native = {r['frame_seq']:r for r in report['observer']['recent_follow_arrows']}
        actual = {r['frame_seq']:r for r in data['trajectory'] if r.get('frame_seq') in range(628,673)}
        turns = {r['frame_seq']:r for r in report['corrections']}
        plan = self.plan
        final = native[678]
        previous = native[672]
        drift = tuple((b-a)/(final['stamp']-previous['stamp']) for a,b in zip(previous['xy'],final['xy']))
        speed, movement = math.hypot(*drift), math.degrees(math.atan2(drift[1],drift[0]))
        s = report['progress_m']*UNITS
        i = bisect_right(plan.distances,s)-1
        a,b = plan.distances[i:i+2]
        ta,tb = plan.timeline.times[i:i+2]
        center = ta+(s-a)/(b-a)*(tb-ta)
        cutoff = center+final['stamp']-previous['stamp']
        series = sorted(set(actual)|set(native))
        start = center+actual[628]['capture_timestamp']-previous['stamp']
        rejected = set(range(673,679))-{676}

        class EdgeFlight(ScriptedFlight):
            def __init__(self, case):
                super().__init__(plan,.06,'saved')
                self.i, self.case, self.extras = 0,case,[]
                self.position = list(final['xy'])
                turn = self.io.turn
                def respond(x,y,ask):
                    if self.case=='lost_focus' and self.clock()>center+.035:
                        self.focused = False
                    ok = turn(x,y,ask)
                    if ok and self.clock()>center+.035:
                        self.extras.append((self.clock(),-x/plan.ppd))
                    return ok
                self.io.turn = respond

            def observe_follow(self, fresh_world):
                if self.i==0 and self.clock()+self.cadence < start-.025:
                    return replace(self.observe(),frame_seq=None)
                self.frame += 1
                if self.i == len(series):
                    # 保存帧之后才用指令驱动的短程位移替身，不把模拟位移称作实测。
                    if self.case=='responds' and self.clock() > cutoff+.45:
                        self.focused = False
                        return None
                    stamp = self.clock()+.045
                    change = sum(deg for at,deg in self.extras if stamp-at>.04) if self.case=='responds' else 0.
                    rad = math.radians(movement+change)
                    if 'W' in self.io.held:
                        self.position[0] += .045*speed*math.cos(rad)
                        self.position[1] += .045*speed*math.sin(rad)
                    self.advance(stamp)
                    fresh_world(stamp,self.frame)
                    return Observation(stamp,tuple(self.position),final['sigma'],'air',final['heading']+change,stamp,
                        source='input_track_sift',frame_seq=None,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=3.)
                seq = series[self.i]
                self.i += 1
                p = actual.get(seq)
                n = native.get(seq)
                original = n['stamp'] if n else p['capture_timestamp']
                stamp = center+original-previous['stamp']
                xy = tuple(n['xy']) if n else (p['x'],p['y'])
                heading = n['heading'] if n else turns[seq]['heading'] if seq in turns else self.measure(stamp).heading
                sigma = n['sigma'] if n else p['uncertainty_world']
                delay = .025 if seq!=671 else .155  # 再现长帧使出弯时只来得及转一包。
                if seq==670:
                    delay = .107
                self.advance(max(self.clock(),stamp))
                fresh_world(stamp,seq)
                self.advance(max(self.clock(),stamp+delay))
                return Observation(stamp,xy,sigma,'air',heading,stamp,source='input_track_sift',
                    frame_seq=seq,frame_id=self.frame,token=(ROUTE_ID,),heading_sigma=3.)

        for case in ('v53','responds','no_response','lost_focus'):
            with self.subTest(case=case), patch('src.tasks.recorded_follow._EDGE_RETURN_SECONDS',0. if case=='v53' else .34):
                flight = EdgeFlight(case)
                with self.assertRaises(ReplayDenied):
                    flight.run()
                edge = flight.report.get('edge_returns',[])
                self.assertEqual(len(edge),int(case in ('responds','no_response')), flight.report['reason'])
                self.assertFalse(any(f.frame_seq in rejected for f in flight.accepted))
                if case=='responds':
                    self.assertGreater(flight.report['progress_m'],report['progress_m']+2.,
                                       (flight.report['reason'], edge, flight.extras, flight.report['observations']))
                    self.assertIn('失焦',flight.report['reason'])
                    self.assertNotIn('failure_brake',flight.report)
                    self.assertTrue(any(f.stamp>cutoff for f in flight.accepted))
                elif case=='lost_focus':
                    self.assertIn('失焦',flight.report['reason'])
                    self.assertNotIn(('down','S'),flight.io.events)
                    self.assertFalse(flight.extras)
                elif case=='no_response':
                    self.assertNotIn('failure_brake',flight.report)
                    [(due, reason)] = flight.watchdog_errors
                    self.assertIn('位置心跳',reason)
                    self.assertAlmostEqual(due,flight.accepted[-1].stamp+.65)
                    self.assertNotIn(('down','S'),flight.io.events)
                else:
                    self.assertEqual(flight.report['failure_brake']['status'],'released')
                    self.assertNotIn(('down','S'),flight.io.events[:-2])
                if edge:
                    leases = flight.report['observations']['lease_events']
                    row = next(r for r in leases if r['event']=='edge_return')
                    self.assertLessEqual(row['position_until'],center+.65+1e-6)
                    self.assertLessEqual(abs(edge[0]['pixels']),round(plan.ppd*6))
                    self.assertEqual(edge[0]['held'],['W'])
                self.assert_released(flight)

    def test_stalled_coast_expires_without_brake(self):
        flight = ScriptedFlight(self.plan, .12, 'saved', fault='stall')
        with self.assertRaisesRegex(ReplayDenied, '滑行期间未确认原刹车位置'):
            flight.run()
        self.assert_no_brake(flight)
        self.assertFalse(flight.watchdog_errors)
        self.assertTrue(any(fix.stamp > flight.w_released_at for fix in flight.accepted))
        print('STALL_METRICS', flight.w_released_at, flight.clock(), flight.report['reason'])

    def test_focus_loss_between_w_release_and_next_fix_prevents_brake(self):
        flight = ScriptedFlight(self.plan, .12, 'saved', fault='focus')
        with self.assertRaisesRegex(ReplayDenied, '失焦'):
            flight.run()
        self.assert_no_brake(flight)
        [(lost_at, reason)] = flight.watchdog_errors
        self.assertIn('失焦', reason)
        self.assertLess(flight.w_released_at, lost_at)
        self.assertLess(lost_at, flight.observed[-1].stamp)
        self.assertEqual(flight.accepted[-1].stamp, flight.w_released_at)
        print('FOCUS_METRICS', flight.w_released_at, lost_at, flight.observed[-1].stamp)

    def assert_no_brake(self, flight):
        self.assertEqual(flight.report['status'], 'rejected')
        self.assertIsNotNone(flight.w_released_at)
        self.assertEqual(flight.io.events.count(('down', 'W')), 1)
        self.assertEqual(flight.io.events.count(('up', 'W')), 1)
        self.assertNotIn(('down', 'S'), flight.io.events)
        self.assertEqual(len(flight.report['vertical_actions']), 6)
        self.assert_released(flight)
