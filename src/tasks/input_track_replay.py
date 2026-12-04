"""独立前台回放。任务线程采集/匹配；独立时钟派发；看门狗只松本实例确认的键。"""
from __future__ import annotations

import math
from bisect import bisect_right
from statistics import median
import threading
import time
from dataclasses import dataclass, replace

from src.map.input_origin import OriginWindow, departure_digest

from src.map.input_timeline import HORIZONTAL, ReplayDenied, compile_timeline, require
from src.tasks.input_track_guard import NativeFixHold, PoseDeviation, ReplayRoom
from src.tasks.input_track_policy import FOLLOW_WORLD_LEASE_SECONDS, STRICT

CLOCK = time.perf_counter
FRESH = .45
ORIGIN_OBSERVE_SECONDS = 3.
WORLD_RECHECK = .20  # 采集时钟；提前刷新，绝不跨 FRESH 延长上次 OCR 的授权。
_FOLLOW_RECOVERY_HEADROOM = .16
_FOLLOW_RECOVERY_WORLD_AGE = .30
LATENESS = .045
POLL = .008
RECENT_EDGES = 16
ARROW_BUDGET = .012  # 固定 ROI 单次读取；慢调用不可抢占，只撤下结果并冷却。
ARROW_COOLDOWN = .10
_FOLLOW_OUTLINE_ENABLED = True
_FOLLOW_CONTROL_PRIORITY = True
_FOLLOW_EARLY_WORLD_TAKE = True


class _DispatchTolerance:
    """有界的原区间排空；只对已确认的纯松键开放一次短尾窗。"""
    def __init__(self, plan, owner, start, diagnostics, *, source_key_times=None, source_key_edges=None,
                 release_phase_allowed=None):
        self.edges, self.owner, self.start = plan.edges, owner, start
        self.policy, self.diagnostics = owner.policy, diagnostics
        self.key_edges = {}
        for edge in self.edges if source_key_edges is None else source_key_edges:
            if edge.kind != 'turn':
                self.key_edges.setdefault(edge.at, []).append(edge)
        self.key_times = tuple(sorted(set(self.key_edges) | set(source_key_times or ())
                                     | {e.at for e in self.edges if e.kind != 'turn'}))
        times, samples = getattr(plan, 'times', ()), getattr(plan, 'samples', ())
        self.phase_times = tuple(times[i] for i in range(1, len(samples))
                                 if samples[i]['phase'] != samples[i-1]['phase'])
        held, expected = set(owner.held), []
        for edge in self.edges:
            expected.append(frozenset(held))
            if edge.kind == 'down':
                held.add(edge.value)
            elif edge.kind == 'up':
                held.discard(edge.value)
        self.expected = tuple(expected)
        self.drain = None
        self.release_drain = None
        self.release_phase_allowed = release_phase_allowed

    def waiting(self, due, now):
        if due > now:
            self.drain = None  # 仅追上原时钟后重置；不能按包滚动延长排空窗。

    def _epoch_end(self, index, now):
        edge, elapsed = self.edges[index], now-self.start
        key_i = bisect_right(self.key_times, edge.at)
        phase_i = bisect_right(self.phase_times, edge.at)
        end = min(self.key_times[key_i] if key_i < len(self.key_times) else math.inf,
                  self.phase_times[phase_i] if phase_i < len(self.phase_times) else math.inf)
        require(elapsed < end, '原按键或相位边界已过，不补发旧输入')
        require(frozenset(self.owner.held) == self.expected[index], '持键区间已改变，不补发旧输入')
        return math.nextafter(self.start+end, -math.inf) if math.isfinite(end) else math.inf

    def _release_tail(self, index, now):
        edge, p = self.edges[index], self.policy
        if not p.release_drain_seconds or edge.kind != 'turn':
            return None
        key_i = bisect_right(self.key_times, edge.at)
        if key_i == len(self.key_times):
            return None
        key_at = self.key_times[key_i]
        boundary = self.start+key_at
        if now < boundary:
            return None
        phase_i = bisect_right(self.phase_times, edge.at)
        phase_at = self.phase_times[phase_i] if phase_i < len(self.phase_times) else math.inf
        if key_at >= phase_at:
            return None
        actions = self.key_edges.get(key_at, ())
        if not actions or any(item.kind != 'up' for item in actions):
            return None
        next_key = self.key_times[key_i+1] if key_i+1 < len(self.key_times) else math.inf
        return boundary, min(boundary+p.release_drain_seconds,
                             math.nextafter(self.start+min(next_key, phase_at), -math.inf)), actions

    def wait_for_tail_release(self, index, clock):
        tail = self._release_tail(index, clock())
        if tail is None or self.release_phase_allowed is None:
            return
        # 松键优先；看门狗已在派发时只等它的回执，绝不再次调用设备。
        self.owner.check(focus=False)
        _, until, actions = tail
        for action in actions:
            with self.owner.lock:
                pending = self.owner.releasing.get(action.value)
            if pending is not None:
                pending.wait(max(0., until-clock()))
        return True

    def _release_drain_limit(self, index, now, row, *, check_backlog=True):
        tail = self._release_tail(index, now)
        if tail is None or self.release_phase_allowed is None:
            return None
        boundary, limit, actions = tail
        p, edge = self.policy, self.edges[index]
        keys = {action.value for action in actions}
        expected = self.expected[index]
        remaining = expected-keys
        require(now <= limit and keys <= expected and len(keys) == len(actions)
                and bool(remaining & HORIZONTAL) and set(self.owner.held) == remaining
                and all(now < t for t in self.owner.held.values()) and self.release_phase_allowed(edge),
                '原纯松键短尾窗已过或持键／相位不符，不补发旧输入')
        receipts = []
        for key in sorted(keys):
            record = self.owner.releases.get(key, {})
            sent, returned = record.get('send_at'), record.get('receipt_at')
            require(record.get('release_end') == boundary and record.get('state') == 'sent'
                    and sent is not None and returned is not None and boundary <= sent <= returned <= now,
                    '短尾窗缺少原松键的有效回执')
            receipts.append(dict(key=key, send_at=sent-self.start, receipt_at=returned-self.start))
        if self.drain is not None:
            limit = min(limit, self.drain['until'])
            require(now <= limit, '调度抖动排空超时，不追发')
        if check_backlog and self.release_drain != boundary:
            # 整个原区间末尾在第一包之前核算；后续包不能重开窗口或另算额度。
            first = edge.source_at
            packets, motion = 0, 0
            for i in range(index, len(self.edges)):
                item = self.edges[i]
                if self.start+item.at >= boundary:
                    break
                require(item.kind == 'turn' and first is not None and item.source_at is not None,
                        '短尾窗缺少同源鼠标积压证据')
                step = sum(map(abs, item.value))
                packets, motion = packets+1, motion+step
                require(packets <= p.release_drain_packets and step <= p.release_drain_max_packet
                        and motion <= p.release_drain_motion
                        and 0 <= item.source_at-first <= p.release_drain_source_span
                        and now <= self.start+item.at+p.mouse_lateness,
                        '原纯松键前鼠标积压超出短尾窗预算，不补发')
            require(packets > 0, '短尾窗没有待发鼠标包')
            self.release_drain = boundary
            self.diagnostics['release_drains'] += 1
        row.update(dispatch_mode='post_release_drain', release_drain=dict(due_at=actions[0].at,
                   until=limit-self.start, releases=receipts))
        return limit

    def receipt_limit(self, index, next_index, now, held_at_submit, row):
        """只核已提交的鼠标；跨界只能凭原计划的纯松键回执清算。"""
        if 'release_drain' in row:
            limit = self._release_drain_limit(index, now, row)
            require(limit is not None and self.owner.held == held_at_submit, '短尾窗回执失去原松键授权')
            return limit
        tail = self._release_tail(index, now)
        if tail is not None:
            boundary, _, actions = tail
            keys = {action.value for action in actions}
            if (row['send_at'] < boundary and all(held_at_submit.get(key) == boundary for key in keys)
                    and bool((set(held_at_submit)-keys) & HORIZONTAL)
                    and self.release_phase_allowed is not None and self.release_phase_allowed(self.edges[index])
                    and self.owner.held == {key: end for key, end in held_at_submit.items() if key not in keys}):
                # 边界前的回执可以交给同一短尾窗；有余包时先审核，但不在此处补发。
                staged = {}
                next_in_tail = next_index < len(self.edges) and self.start+self.edges[next_index].at < boundary
                limit = self._release_drain_limit(next_index if next_in_tail else index, now, staged,
                                                  check_backlog=next_in_tail)
                if limit is not None:
                    row['release_handoff'] = [dict(r, due_at=actions[0].at)
                                              for r in staged['release_drain']['releases']]
                    return limit
        edge = self.edges[index]
        key_i = bisect_right(self.key_times, edge.at)
        phase_i = bisect_right(self.phase_times, edge.at)
        key_at = self.key_times[key_i] if key_i < len(self.key_times) else math.inf
        phase_at = self.phase_times[phase_i] if phase_i < len(self.phase_times) else math.inf
        boundary = self.start + key_at
        grace = self.policy.turn_release_handoff
        if not grace or now < boundary or key_at >= phase_at:
            return self._epoch_end(index, now)
        # 只接收原区间末包；仍有未提交旧包、到第二边界或含新按键时不交接。
        next_key = self.key_times[key_i+1] if key_i+1 < len(self.key_times) else math.inf
        require((next_index == len(self.edges) or self.edges[next_index].at >= key_at)
                and now <= boundary+grace and now < self.start+min(next_key, phase_at),
                '原按键或相位边界已过，不补发旧输入')
        actions = self.key_edges.get(key_at, ())
        keys = {item.value for item in actions if item.kind == 'up'}
        require(bool(keys) and len(keys) == len(actions) and row['send_at'] < boundary
                and self.owner.held == {key: end for key, end in held_at_submit.items() if key not in keys},
                '原按键或相位边界已过，不补发旧输入')
        receipts = []
        for key in sorted(keys):
            record = self.owner.releases.get(key, {})
            sent, returned = record.get('send_at'), record.get('receipt_at')
            require(held_at_submit.get(key) == record.get('release_end') == boundary
                    and record.get('state') == 'sent' and sent is not None and returned is not None
                    and boundary <= sent <= returned <= min(now, boundary+grace),
                    '鼠标回执交接缺少原松键的有效回执')
            receipts.append(dict(key=key, due_at=key_at, send_at=sent-self.start,
                                 receipt_at=returned-self.start))
        row['release_handoff'] = receipts
        return boundary+grace

    def admit(self, index, now, row):
        """在最终提交锁内重复核对；返回本包额外的绝对硬截止。"""
        edge, p = self.edges[index], self.policy
        tail_limit = self._release_drain_limit(index, now, row)
        if tail_limit is not None:
            return tail_limit
        limit = self._epoch_end(index, now)
        if edge.kind != 'turn':
            return limit
        if self.drain is None and now > self.start+edge.at+p.soft_lateness:
            self.drain = dict(start=now, until=now+p.max_drain_seconds, packets=0, motion=0,
                              first_at=edge.at, sign=0, x_motion=0, y_motion=0, coherent=True, max_packet=0)
            self.diagnostics['jitter_drains'] += 1
        if self.drain is None:
            return limit
        drain = self.drain
        require(now <= drain['until'], '调度抖动排空超时，不追发')
        packets, motion = drain['packets'], drain['motion']
        coherent, sign = drain['coherent'], drain['sign']
        x_motion, y_motion = drain['x_motion'], drain['y_motion']
        max_packet, span = drain['max_packet'], 0.
        # 整个当前积压先审核；不能发出几包后才发现总量或下一按键区间已越界。
        for pending_index in range(index, len(self.edges)):
            pending = self.edges[pending_index]
            if self.start+pending.at > now:
                break
            require(pending.kind == 'turn', '积压跨原按键边界，不补发')
            packets += 1
            dx, dy = pending.value
            packet_motion = abs(dx)+abs(dy)
            motion += packet_motion
            max_packet = max(max_packet, packet_motion)
            x_motion += abs(dx)
            y_motion += abs(dy)
            coherent, sign = self._coherence(coherent, sign, dx, dy)
            coherent = coherent and abs(dx)+abs(dy) <= p.max_late_mouse_motion
            span = pending.at-drain['first_at']
            require(packets <= p.max_late_mouse_packets, '调度抖动积压鼠标总量超限，不追发')
        self.diagnostics['peak_backlog_packets'] = max(self.diagnostics['peak_backlog_packets'], packets)
        self.diagnostics['peak_backlog_motion'] = max(self.diagnostics['peak_backlog_motion'], motion)
        self.diagnostics['peak_backlog_source_ms'] = max(self.diagnostics['peak_backlog_source_ms'], span*1000)
        if motion > p.max_late_mouse_motion:
            # 小包只按累计绝对量与源窗限幅，不因轻微反向拒绝；大动作仍要求连贯同向。
            dense = max_packet <= p.dense_turn_max_packet and motion <= p.dense_turn_motion and span <= p.dense_turn_span
            directed = (coherent and bool(sign) and y_motion*4 <= x_motion
                        and 2 <= packets <= p.coherent_turn_packets
                        and motion <= p.coherent_turn_motion and span <= p.coherent_turn_span)
            require(dense or directed, '调度抖动积压鼠标总量超限，不追发')
            tier = 'dense' if dense else 'coherent'
            if tier not in drain.setdefault('extensions', set()):
                drain['extensions'].add(tier)
                self.diagnostics[f'{tier}_drains'] += 1
        return min(limit, drain['until'])

    @staticmethod
    def _coherence(coherent, sign, dx, dy):
        # 仅支持源事件中连续同向的水平转镜头；不能靠相反分量抵消后冒充小积压。
        direction = (dx > 0) - (dx < 0)
        return coherent and bool(direction) and sign in (0, direction) and abs(dy)*2 <= abs(dx), sign or direction

    def finish(self, edge, row, now):
        if self.drain is None or edge.kind != 'turn' or row.get('release_drain'):
            return
        row['dispatch_mode'] = 'bounded_jitter'
        if row['state'] == 'sent':
            self.drain['packets'] += 1
            dx, dy = edge.value
            self.drain['motion'] += abs(dx)+abs(dy)
            self.drain['max_packet'] = max(self.drain['max_packet'], abs(dx)+abs(dy))
            self.drain['x_motion'] += abs(dx)
            self.drain['y_motion'] += abs(dy)
            self.drain['coherent'], self.drain['sign'] = self._coherence(
                self.drain['coherent'], self.drain['sign'], dx, dy)
            self.drain['coherent'] &= abs(dx)+abs(dy) <= self.policy.max_late_mouse_motion
        elapsed = max(0., now-self.drain['start'])*1000
        self.diagnostics['max_drain_ms'] = max(self.diagnostics['max_drain_ms'], elapsed)
        self.diagnostics['max_drain_packets'] = max(self.diagnostics['max_drain_packets'], self.drain['packets'])
        self.diagnostics['max_drain_motion'] = max(self.diagnostics['max_drain_motion'], self.drain['motion'])


def dispatch_edges(plan, owner, start, phase_allowed, wait, diagnostics, clock, *, source_key_times=None,
                   source_key_edges=None, release_phase_allowed=None):
    """唯一的有序派发循环；诊断时刻均为相对回放起点的秒数。只保留有界内存快照。"""
    recent = diagnostics['recent']
    policy = getattr(owner, 'policy', STRICT)
    tolerance = (_DispatchTolerance(plan, owner, start, diagnostics, source_key_times=source_key_times,
                                    source_key_edges=source_key_edges, release_phase_allowed=release_phase_allowed)
                 if policy.tolerant else None)
    last_at, ordinal = None, 0
    consumed = 0
    can_batch = (tolerance is not None and policy.same_time_turn_batch
                 and callable(getattr(getattr(owner, 'adapter', None), 'turn_batch', None)))
    for seq, edge in enumerate(plan.edges, 1):
        if seq <= consumed:
            continue
        ordinal = ordinal+1 if edge.at == last_at else 1
        last_at = edge.at
        due = start + edge.at
        row = dict(seq=seq, same_time_seq=ordinal, kind=edge.kind, value=edge.value,
                   state='not_sent', due_at=edge.at, send_at=None, held=sorted(owner.held))
        batch = ()
        try:
            if can_batch and edge.kind == 'turn' and edge.source_at is not None:
                members = [edge]
                for i in range(seq, len(plan.edges)):
                    item = plan.edges[i]
                    if (item.kind, item.at, item.source_at) != ('turn', edge.at, edge.source_at):
                        break
                    members.append(item)
                    require(len(members) <= min(policy.same_time_turn_batch, policy.max_late_mouse_packets),
                            '同刻鼠标批次超限，不拆分追发')
                if len(members) > 1:
                    batch = tuple(item.value for item in members)
                    row['batch_size'] = len(batch)
                    row['batch_last_seq'] = seq+len(batch)-1
            if tolerance is not None:
                tolerance.waiting(due, clock())
                row['dispatch_mode'] = 'normal'
            while (delay := due-clock()) > 0:
                owner.check(focus=False)  # 看门狗仍独立检查前台；真正提交的每包重新核身份。
                wait(min(delay,.02))
            awake = clock()
            row['wake_at'] = awake-start
            allowance = owner.lateness(edge) if tolerance is not None else LATENESS
            while edge.kind != 'up' and not phase_allowed(edge):
                owner.check(focus=False)
                require(clock() < due+allowance, '本动作截止前没有新相位的同帧证据')
                wait(.002)
            row['phase_wait_ms'] = max(0., clock()-awake)*1000
            if tolerance is None or edge.kind == 'up':
                owner.apply(edge, start, row, lambda: phase_allowed(edge))
            else:
                prepare_tail = None
                if policy.release_drain_seconds and edge.kind == 'turn' and release_phase_allowed is not None:
                    def prepare_tail():
                        return tolerance.wait_for_tail_release(seq-1, clock)
                else:
                    tolerance.admit(seq-1, clock(), row)
                receipt_boundary = None
                if policy.separate_turn_receipt and edge.kind == 'turn':
                    def receipt_boundary(now, held, row):
                        return tolerance.receipt_limit(seq-1, seq-1+max(1, len(batch)), now, held, row)
                owner.apply(edge, start, row, lambda: phase_allowed(edge),
                            admission=lambda now: tolerance.admit(seq-1, now, row),
                            receipt_boundary=receipt_boundary, turn_batch=batch, prepare_tail=prepare_tail)
            consumed = seq+max(0, len(batch)-1)
            diagnostics['processed'] = consumed
            ordinal += max(0, len(batch)-1)
        except Exception as exc:
            row['reason'] = str(exc)
            raise
        finally:
            # 在快照完成之前不将其暴露给报告读取者。
            if diagnostics['processed'] != seq and edge.kind == 'up':
                owner.release_receipt(edge.value, row, due if policy.tolerant else None)
            # 慢系统调用可能已经完成，不能把未确认误报为未发送或重试。
            finished = row.pop('receipt_at', None)
            if finished is None:
                finished = clock()
            row['finished_at'] = finished-start
            row['late_ms'] = max(0., (finished-due)*1000)
            row['late_warning'] = row['late_ms'] > policy.soft_lateness*1000
            diagnostics['max_late_ms'] = max(diagnostics['max_late_ms'], row['late_ms'])
            diagnostics['late_warnings'] += int(row['late_warning'])*max(1, len(batch))
            if row['send_at'] is not None:
                row['send_at'] -= start
            # 每个源包保留原序号和数值；同批共享一个提交/返回回执，不伪造独立时刻。
            for offset in range(max(1, len(batch))):
                member = plan.edges[seq-1+offset]
                detail = dict(row, seq=seq+offset, value=member.value,
                              same_time_seq=row['same_time_seq']+offset)
                if tolerance is not None:
                    tolerance.finish(member, detail, finished)
                if len(recent) == RECENT_EDGES:
                    del recent[0]
                recent.append(detail)
                if consumed < seq and not offset:
                    diagnostics['first_failure'] = detail


def dispatch_diagnostics():
    return dict(clock='seconds_from_replay_start', processed=0, first_failure=None, recent=[],
                late_warnings=0, max_late_ms=0., jitter_drains=0, max_drain_ms=0.,
                max_drain_packets=0, max_drain_motion=0, coherent_drains=0, dense_drains=0,
                peak_backlog_packets=0, peak_backlog_motion=0, peak_backlog_source_ms=0., release_drains=0)


@dataclass(frozen=True)
class Observation:
    stamp: float
    xy: tuple
    sigma: float
    phase: str
    heading: float | None = None
    world_stamp: float | None = None  # 生产 OCR 正判的实际帧时刻；单帧 Mock 默认与 stamp 同时。
    source: str | None = None
    frame_seq: int | None = None
    frame_id: int | None = None
    run_id: str | None = None
    route_id: str | None = None
    map_id: str | None = None
    token: tuple | None = None  # 本次观察者/报告/地图/路线/暂停代，不是可续期的许可。
    heading_sigma: float | None = None  # 箭头角度置信信息，不是定位 sigma。
    profile_rechecked_after: float | None = None  # 本帧重新通过原固定尺度；值是此前被拒帧的时刻。

    @property
    def expires(self):
        return min(self.stamp,self.world_stamp if self.world_stamp is not None else self.stamp)+FRESH


class Owner:
    """锁只保护租期和所有权；外部许可查询、设备提交和松键均不持本锁。"""
    def __init__(self, adapter, allowed, deadline, *, clock=CLOCK, policy=STRICT):
        self.adapter, self.allowed, self.deadline, self.clock = adapter, allowed, deadline, clock
        self.policy = policy
        self.lock = threading.RLock()
        self.held = {}
        self.releasing = {}
        self.releases = {}  # 每键只留最近一次真实松键回执，供原 up 边沿消费。
        self.valid_until = -math.inf
        self.suspended, self.hold_until = False, math.inf
        self.hold_expiry_reason = '短暂定位跳出等待已到绝对截止，不补发'
        self.submitting = False
        self.error = self.release_error = None
        self.done = threading.Event()
        self.watcher = threading.Thread(target=self._watch, name='input-track-release', daemon=True)

    def lateness(self, edge):
        if not self.policy.tolerant:
            return LATENESS
        if edge.kind == 'turn':
            return self.policy.mouse_lateness
        if edge.kind == 'up':
            return self.policy.release_lateness
        fraction = (self.policy.vertical_down_fraction if edge.value in ('Space', 'Ctrl')
                    else self.policy.horizontal_down_fraction)
        return min(self.policy.key_lateness, max(0., edge.until-edge.at)*fraction)

    def _release(self, key, end=None, *, wait=False):
        with self.lock:
            if key not in self.held or end is not None and end != self.held[key]:
                return
            pending = self.releasing.get(key)
            if pending is None:
                self.releasing[key] = event = threading.Event()
                record = self.releases.setdefault(key, dict(state='unconfirmed', send_at=None,
                                                           held=sorted(self.held), release_end=self.held[key]))
            else:
                record = self.releases.get(key)
        if pending is not None:
            if wait:
                grace = self.policy.release_lateness if self.policy.tolerant else LATENESS
                require(pending.wait(grace), '正在松键，未收到回执')
            return record
        sent, ok = self.clock(), False
        with self.lock:
            if record['send_at'] is None:
                record['send_at'] = sent
        try:
            ok = self.adapter.up(key) is True
            require(ok, '输入轨松键未确认：'+key)
        finally:
            receipt = self.clock()
            with self.lock:
                # 原提交的失败不能被 abort/close 的安全松键重试改写。
                if 'receipt_at' not in record:
                    record.update(state='sent' if ok else 'unconfirmed', receipt_at=receipt)
                if ok:
                    del self.held[key]
                del self.releasing[key]
                event.set()
        return record

    def abort(self, reason):
        with self.lock:
            if self.error is None:
                self.error = reason
            keys = tuple(self.held)
        for key in keys:
            try:
                self._release(key)
            except Exception as exc:
                with self.lock:
                    if self.release_error is None:
                        self.release_error = str(exc)

    def check(self, *, focus=True):
        try:
            with self.lock:
                if self.error is not None:
                    raise ReplayDenied(self.error)
                now = self.clock()
                require(now < self.deadline, '巡航绝对截止已到')
                require(now < self.valid_until, '位置心跳或起步证据租期过期')
                require(now < self.hold_until, self.hold_expiry_reason)
                due = [(k,end) for k,end in self.held.items() if now >= end]
            for key,end in due:
                record = self._release(key,end)
                if self.policy.tolerant:
                    # 另一线程仍在松键时交给其回执；消费原 up 不得使本次本地回执消失。
                    released = record.get('receipt_at') if record is not None else None
                    if released is None:
                        continue
                else:
                    released = self.clock()
                grace = self.policy.release_lateness if self.policy.tolerant else LATENESS
                require(released <= end+grace, '按键松开错过绝对截止')
            if focus:
                require(self.allowed(), '失焦、取消、窗口更换或任务停止')
        except Exception as exc:
            self.abort(str(exc))
            raise

    def _watch(self):
        while not self.done.wait(POLL):
            try:
                self.check()
            except Exception:
                return

    def release_receipt(self, key, row, end=None):
        # 看门狗可能在等待原 up 期间已提交，失败诊断也只能引用实际松键记录。
        with self.lock:
            record = self.releases.get(key)
            if record is not None and (end is None or record.get('release_end') == end):
                self.releases.pop(key)
                row.update((k, v) for k, v in record.items() if k != 'release_end')

    def apply(self, edge, start, row=None, phase_ok=None, *, admission=None, receipt_boundary=None, turn_batch=(),
              prepare_tail=None, defer_near_release=None):
        row = {} if row is None else row
        row.update(held=sorted(self.held))
        due = start+edge.at
        limit = due+self.lateness(edge)
        if edge.kind == 'up':
            try:
                self.check()
                self._release(edge.value, wait=True)
            finally:
                # 可能已由看门狗按原截止提交；不把派发线程醒来的时刻冒充实发。
                self.release_receipt(edge.value, row, due if self.policy.tolerant else None)
            require(row.get('state') == 'sent', '原松键缺少回执')
            require(row['receipt_at'] <= limit, '按键松开错过绝对截止')
            if self.policy.tolerant:
                row['dispatch_mode'] = 'confirmed_release'
            return
        self.check(focus=False)
        end = start+edge.until if edge.kind=='down' else math.inf
        if edge.kind == 'down':
            if self.policy.tolerant:
                require(self.clock() < end, '短脉冲区间已错过，不追发')
            require(self.clock() < end and edge.value not in self.held, '区间过期或重复持键')
        require(self.clock() <= limit, '错过输入时刻，不追发')
        submitted_limit = limit
        held_at_submit = {}
        admission_started = self.clock()

        def permission():
            # 身份查询不持所有者锁或键盘 IO 锁。普通适配器直接使用这个完整许可。
            require(self.allowed(), '失焦、取消、窗口更换或任务停止')
            if prepare_tail is not None and prepare_tail():
                require(self.allowed(), '失焦、取消、窗口更换或任务停止')
            return commit()

        def commit():
            nonlocal submitted_limit, held_at_submit
            # 与视觉线程的相位/租期更新取一致快照；获得锁后才读取最终时刻。
            lock_started = self.clock()
            with self.lock:
                if self.error is not None:
                    raise ReplayDenied(self.error)
                row['owner_lock_ms'] = max(0., self.clock()-lock_started)*1000
                require(phase_ok is None or phase_ok(), '提交前实测相位已变化')
                held = sorted(self.held)
                now = self.clock()
                require(now < self.deadline, '巡航绝对截止已到')
                require(now < self.valid_until, '位置心跳或起步证据租期过期')
                require(not self.suspended and now < self.hold_until, '定位跳出等待期间不发新输入或镜头')
                require(now <= limit and now < end, '错过输入时刻，不追发')
                if defer_near_release is not None:
                    defer_near_release(now)
                require(all(now < t for t in self.held.values()), '已持键到期，不跨截止派发')
                if admission is not None:
                    submitted_limit = min(limit, admission(now))
                    now = self.clock()
                    require(now <= submitted_limit and now < end, '错过输入时刻，不追发')
                self.submitting = True
                row['submit_until'] = submitted_limit-start
                if receipt_boundary is not None:
                    held_at_submit = dict(self.held)
                    row['receipt_source_until'] = limit-start
                row.update(send_at=now, state='unconfirmed', held=held,
                           admission_ms=max(0., now-admission_started)*1000)
                return True

        try:
            if edge.kind == 'down':
                permission.commit = commit  # 绑定适配器已完成身份查询，只需最终时刻门。
                ok = self.adapter.down(edge.value, permission)
            elif turn_batch:
                count = self.adapter.turn_batch(turn_batch, permission)
                if type(count) is int:
                    row['batch_inserted'] = count
                require(type(count) is int and count == len(turn_batch),
                        '同刻鼠标批次未全部确认，不重发')
                ok = True
            else:
                ok = self.adapter.turn(*edge.value, permission)
            receipt = self.clock()
            require(ok is True, '按键未确认或已有其他持有者' if edge.kind=='down' else '相对镜头派发未确认')
            if receipt_boundary is not None or turn_batch:
                require(row.get('send_at') is not None, '鼠标返回没有对应的提交记录')
            row.update(state='sent', receipt_at=receipt)
            if row.get('send_at') is not None:
                row['device_ms'] = max(0., receipt-row['send_at'])*1000
            if edge.kind == 'down':
                with self.lock:
                    self.held[edge.value] = end
        finally:
            with self.lock:
                self.submitting = False
        # 慢系统调用无法撤回。记录已发回执，绝不因迟到而再发一次。
        self.check(focus=receipt_boundary is not None)
        if receipt_boundary is not None:
            if prepare_tail is not None and prepare_tail():
                self.check()
            with self.lock:
                # 成功返回的旧包可以与已确认的原松键交接，未提交的包没有此资格。
                if self.error is not None:
                    raise ReplayDenied(self.error)
                now = self.clock()
                boundary = receipt_boundary(now, held_at_submit, row)
                row['receipt_until'] = min(limit, boundary)-start
                require(now < min(self.deadline, self.valid_until, self.hold_until) and not self.suspended,
                        '输入已发但回执时控制许可失效，不追发')
                require(phase_ok is None or phase_ok(), '输入已发但回执时实测相位已变化，不追发')
                require(receipt <= min(limit, boundary), '输入已发但回执过晚，不追发')
        else:
            require(receipt <= submitted_limit and receipt < end, '输入已发但回执过晚，不追发')

    def close(self):
        self.done.set()
        if self.watcher.ident is not None:
            self.watcher.join(.5)
        for _ in range(3):
            for key in tuple(self.held):
                try:
                    self._release(key, wait=True)
                except Exception:
                    pass
            if not self.held:
                break
        require(not self.held and not self.watcher.is_alive(), '回放线程或按键释放未确认')


class ForegroundIO:
    def __init__(self, task):
        import win32api
        import win32con
        import win32event
        from skibo.recording_observer import ForegroundSource, _KEYS
        from src.interaction.mouse import active_and_send_mouse_delta, send_relative_mouse_batch
        self.task = task
        self.source = ForegroundSource()
        self.window = self.source.foreground()
        self.io = task.executor.interaction
        require(self.window and self.window[0] == task.get_game_hwnd() == self.io.hwnd, '未绑定当前游戏前台')
        self.vks = dict(_KEYS)
        self.send_delta = active_and_send_mouse_delta
        self.send_batch = send_relative_mouse_batch
        self.process_handle = win32api.OpenProcess(win32con.SYNCHRONIZE, False, self.window[1])
        self.process_live = lambda: win32event.WaitForSingleObject(self.process_handle, 0) == win32event.WAIT_TIMEOUT
        try:
            # 拿到进程对象后再次完整验证 exe 名字，以后只认原进程，不因 PID 复用重绑。
            self.idle()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.process_handle.Close()

    def _permission_denied(self, reason):
        report = getattr(self, 'permission_diagnostics', None)
        if report is not None and 'first_denial' not in report:
            # 只记录原判定的首个否定项，不再查询窗口，也不持锁等松键。
            report.setdefault('first_denial',dict(reason=reason, at=CLOCK(), thread=threading.current_thread().name))
        return False

    def active(self):
        t = self.task
        if not t.enabled:
            return self._permission_denied('task_disabled')
        if t.executor.paused:
            return self._permission_denied('task_paused')
        if t.executor.exit_event.is_set():
            return self._permission_denied('executor_stopping')
        if t._patrol_interrupted or t._flight.interruption_reason:
            return self._permission_denied('flight_interrupted')
        if (getattr(t, '_background_interaction', None) is not None or t.executor.interaction is not self.io
                or self.io.hwnd_window.hwnd != self.window[0]):
            return self._permission_denied('input_binding_changed')
        if hasattr(self, 'replay_context') and not self.replay_context():
            return self._permission_denied('run_context_changed')
        return True

    def allowed(self):
        (hwnd,pid), src = self.window, self.source
        gui = src.gui
        if gui.GetForegroundWindow() != hwnd:
            return self._permission_denied('foreground_changed')
        if gui.IsIconic(hwnd) or not gui.IsWindowVisible(hwnd):
            return self._permission_denied('window_not_visible')
        if gui.GetClientRect(hwnd) != (0,0,1920,1080) or gui.GetClassName(hwnd) != src.classes:
            return self._permission_denied('window_geometry_or_class_changed')
        if src.process.GetWindowThreadProcessId(hwnd)[1] != pid or not self.process_live():
            return self._permission_denied('process_identity_or_lifetime_changed')
        if gui.GetForegroundWindow() != hwnd:
            return self._permission_denied('foreground_changed_during_check')
        return self.active()

    def idle(self):
        require(self.source.foreground() == self.window, '失焦或绑定窗口变化')
        require(self.allowed(), '任务暂停、取消或输入通道变化')
        keys = self.source.keys(self.window)
        require(keys is not None, '采样时失焦或无法读取按键')
        require(not keys and not self.io._pressed_keys, '已有按键，不接管：' + ','.join(sorted(map(str, keys or self.io._pressed_keys))))
        return True

    def down(self, key, permission):
        name = key.lower()
        identity = self.io._key_identity(name)
        if self.source.key_state(self.vks[key]) & 0x8000 or not self.allowed():
            return False
        # 设备锁有争用时直接拒绝，窗口身份快查也不能阻塞看门狗松键。
        if not self.io._input_lock.acquire(blocking=False):
            return False
        try:
            return (identity not in self.io._pressed_keys and self.active() and permission.commit()
                    and self.io.send_key_down(name, activate=False))
        finally:
            self.io._input_lock.release()

    def up(self, key):
        # 底层的幂等空操作也返回 True；录制回执必须来自本次实际持键的释放。
        name = key.lower()
        identity = self.io._key_identity(name)
        with self.io._input_lock:
            return (identity in self.io._pressed_keys and self.io.send_key_up(name) is True
                    and identity not in self.io._pressed_keys)

    def turn(self, dx, dy, permission):
        # 不经过会重新 find_game_hwnd 的通用包装器；单包原语无 sleep，不合并位移。
        return permission() and self.send_delta(self.window[0], dx, dy, activate=False, steps=1, delay=0)

    def turn_batch(self, values, permission):
        return self.send_batch(values, permission)


class TaskObserver:
    def __init__(self, task, origin, base):
        from src.autopilot.arrow import ArrowReader
        from src.autopilot.localizer import CorridorImage
        from src.map.recording_localizer import RecordingSiftLocalizer
        require(task._minimap_matcher is not None, '小地图匹配器不可用')
        self.task = task
        self.prior = origin.position.as_tuple()
        scale = task._minimap_matcher.minimap_px_per_unit
        self.matcher = RecordingSiftLocalizer(CorridorImage.recording_grid(base, scale),
                                              icon_mask_enabled=task._patrol_mask_snapshot)
        from skibo.recording_observer import _TileCache
        from src.data.main_hud import MAIN_HUD_FEATURE
        self.matcher._tiles = _TileCache()
        self.arrow = ArrowReader(asset_dir=task.storage_root / 'assets/map')
        self.hud, self.bbox = task.template_matcher.get_template(task.get_feature_by_resolution(MAIN_HUD_FEATURE))
        require(self.hud is not None and self.bbox is not None, '缺少世界 HUD 定位模板')
        self.hud = self.hud[:, :, :3]
        self.display = task._input_track_display
        self.display_fix = None
        self.frame_seq = 0
        self.stamp = 0.
        self.world_stamp = self._follow_air_world_stamp = -math.inf
        self.diagnostics = dict(reference='recording_grid_similarity_v26', samples=0, max_ms={}, last={})
        self.candidate = None
        self._token = self._context()
        room_context = getattr(task, '_input_track_room', None)
        self.room = (room_context[1] if isinstance(room_context, tuple)
                     and room_context[0] is self.display.replay else None)
        self.arrow_after = -math.inf

    def _context(self):
        t = self.task
        run = getattr(t, '_first_out', None)
        return (id(self), id(getattr(t, '_first_report', None)),
                run.name if run is not None else None,
                getattr(t, '_patrol_map_id', None), getattr(t, '_patrol_active_route_id', None),
                getattr(t, '_paused_total', None), id(t._input_track_display))

    def accept(self, fix):
        # 原生候选只在控制门通过后提交。拒绝帧不会移动下一次定位的搜索先验。
        require(fix is self.candidate and fix.stamp == self.stamp, '不能提交旧帧或复制的定位候选')
        if getattr(self, '_token', None) is not None:
            require(self._context() == self._token, '提交定位时所属运行或暂停代已改变')
        self.prior = fix.xy
        if (fix.heading is not None and fix.heading_sigma is not None and 0. < fix.heading_sigma <= 5.
                and math.isfinite(fix.heading)):
            self._last_reliable_arrow = (fix.stamp, fix.heading)

    def reject(self, fix):
        if fix is self.candidate:
            self.display.latest = self.display_fix = None

    def valid_context(self):
        return getattr(self, '_token', None) is None or self._context() == self._token

    def note_follow_vertical_motion(self, fix, course, *, before):
        # 只收控制器刚核过的升降中位移；下一张原生帧可以用它排除相反朝向，不拿它当箭头。
        if (not getattr(self,'follow_outline_enabled',False) or fix is not self.candidate
                or fix.stamp != self.stamp or fix.phase != 'air' or fix.heading is not None
                or fix.source != 'input_track_sift' or fix.frame_id is None or fix.token is None
                or fix.token != self._token or not self.valid_context() or not math.isfinite(course)
                or not CLOCK() < before <= fix.stamp+.20):
            return
        self._follow_motion = fix,course,before

    def _motion_reference(self, snapshot, stamp, xy, row):
        if snapshot is None:
            return None
        from src.autopilot.geometry import unit
        fix, course, before = snapshot
        now = CLOCK()
        dt = stamp-fix.stamp
        if (not self.valid_context() or fix.token != self._token or self.frame_seq != fix.frame_seq+1
                or row['frame_id'] is None or row['frame_id'] <= fix.frame_id
                or not 0. < dt <= .20 or not 0. <= now-stamp < .18 or not now < before
                or not 0. <= now-self.world_stamp < .55 or not all(map(math.isfinite,xy))):
            return None
        units = self.task._patrol_units
        dx,dy = (v-p for v,p in zip(xy,fix.xy))
        ux,uy = unit(course)
        if math.hypot(dx,dy) > (.75+18.*dt)*units or dx*ux+dy*uy < -.5*units:
            return None
        return dict(captured_at=fix.stamp, frame_seq=fix.frame_seq, course=course, valid_until=before)

    def _heading(self, frame, stamp, row, *, required, soft=False, follow_core=False, motion=None):
        row.update(heading=None, heading_reason='rate_limited', heading_raw=None)
        if not required and (stamp < getattr(self, 'arrow_after', -math.inf)
                             or CLOCK()-stamp >= FRESH-ARROW_BUDGET):
            return None
        before = CLOCK()
        try:
            arrow = self.arrow.read_frame(frame)
            if follow_core and callable(getattr(arrow, 'to_dict', None)):
                row['arrow_primary'] = arrow.to_dict()
            ref = getattr(self, '_last_reliable_arrow', None)
            if (follow_core and not arrow.accepted and arrow.reason in ('off_center', 'score') and ref is not None
                    and 0. < stamp-ref[0] <= .90 and CLOCK()-stamp < .20):
                core = self.arrow.read_follow_core(frame, arrow,
                    allow_isolated=getattr(self, 'follow_visual_recheck', False))
                if core.accepted and CLOCK()-stamp < .20:
                    isolated = core.source == 'follow_isolated_core_sprite'
                    tight = isolated or core.source == 'follow_tight_core_sprite'
                    if (stamp-ref[0] <= (.65 if isolated else .90 if tight else .85)
                            and abs((core.heading-ref[1]+180.) % 360.-180.) <= (18. if tight else 30.)):
                        row.update(heading_baseline_reason=arrow.reason, heading_source=core.source,
                                   heading_reference={'captured_at': ref[0], 'heading': ref[1]})
                        arrow = core
            if (follow_core and getattr(self, 'follow_outline_enabled', False) and not arrow.accepted
                    and arrow.reason in ('off_center','score') and ref is not None and 0. < stamp-ref[0] <= .65
                    and (now := CLOCK())-before < ARROW_BUDGET and 0. <= now-stamp < .20):
                outline = self.arrow.read_follow_outline(frame)
                row['arrow_outline'] = outline.to_dict()
                now = CLOCK()
                if (outline.accepted and abs((outline.heading-ref[1]+180.) % 360.-180.) <= 18.
                        and now-before < ARROW_BUDGET and 0. <= now-stamp < .20):
                    row.update(heading_baseline_reason=arrow.reason, heading_source=outline.source,
                               heading_reference={'captured_at': ref[0], 'heading': ref[1]})
                    arrow = outline
            if (follow_core and motion is not None and not arrow.accepted and arrow.reason in ('off_center','score')
                    and (ref is None or stamp-ref[0] > .65)
                    and (now := CLOCK())-before < ARROW_BUDGET and now < motion['valid_until']):
                outline = self.arrow.read_follow_corroborated_outline(frame)
                row['arrow_motion_outline'] = outline.to_dict()
                now = CLOCK()
                if (outline.accepted and abs((outline.heading-motion['course']+180.) % 360.-180.) <= 12.
                        and now-before < ARROW_BUDGET and 0. <= now-stamp < .18 and now < motion['valid_until']):
                    row.update(heading_baseline_reason=arrow.reason, heading_source=outline.source,
                               heading_motion_reference=motion)
                    arrow = outline
            h = arrow.heading if arrow.accepted else None
            sigma = getattr(arrow, 'sigma_deg', None)
            row.update(heading=h, heading_reason=arrow.reason, heading_raw=arrow.raw_heading,
                       heading_sigma=float(sigma) if h is not None and type(sigma) in (int, float)
                       and math.isfinite(sigma) and sigma > 0 else None)
        except Exception as exc:
            if required and not soft:
                raise
            h = None
            row.update(heading_reason='reader_error:'+type(exc).__name__)
        finally:
            took = CLOCK()-before
            row['ms']['arrow'] = round(1000*took, 2)
            self.arrow_after = stamp+(ARROW_COOLDOWN if took > ARROW_BUDGET else 0.)
        if not required and took > ARROW_BUDGET:
            row.update(heading=None, heading_reason='display_budget_exceeded')
            return None
        return h

    def warmup(self):
        # 冷 OCR、地形瓦片和箭头先运行一次；无按键所有者，读数绝不带入原点窗口。
        prior = self.prior
        try:
            self._sample(heading=True, warm=True)
        finally:
            self.prior = prior
            self.world_stamp = -math.inf
            self.frame = None

    def observe(self, *, heading=False):
        return self._sample(heading=heading, warm=False)

    def observe_control(self):
        return self._sample(heading=True, warm=False, soft_heading=True)

    def enable_follow_world_probe(self):
        """空中跟飞才启动后台确认；原点、起飞和原始宏保持同步首证。"""
        from src.experiment_registry import (RECORDED_FOLLOW_EARLY_WORLD_TAKE, RECORDED_FOLLOW_POSE_PRIORITY,
                                             RECORDED_FOLLOW_WORLD_HANDOFF)
        from src.tasks.screen_state import FollowWorldProbe
        engine = getattr(self.task, 'ocr_engine', None)
        if not callable(getattr(type(engine), 'try_ocr_with_status', None)):
            self.diagnostics['world_ocr_worker'] = {'mode': 'synchronous', 'reason': 'unavailable'}
            return
        self._follow_world_probe = FollowWorldProbe(engine.try_ocr_with_status, clock=CLOCK,
                                                  interval=WORLD_RECHECK, max_age=FRESH)
        self.follow_pose_priority = True
        stats = self.diagnostics['world_ocr_worker'] = self._follow_world_probe.stats
        stats['pose_priority_version'] = RECORDED_FOLLOW_POSE_PRIORITY['version']
        stats['world_handoff_version'] = RECORDED_FOLLOW_WORLD_HANDOFF['version']
        self.follow_early_world_take = _FOLLOW_EARLY_WORLD_TAKE
        if self.follow_early_world_take:
            stats['early_take_version'] = RECORDED_FOLLOW_EARLY_WORLD_TAKE['version']

    def close_follow_world_probe(self):
        probe = getattr(self, '_follow_world_probe', None)
        self._follow_world_probe = None
        self.follow_pose_priority = False
        if probe is not None:
            probe.close()

    def _take_follow_world_probe(self, probe, stamp, phase, row, world_evidence, *, before_capture=False, after_pose=False):
        take = getattr(probe, 'take_before', None) if after_pose else probe.take
        if take is None:
            return
        result = take(self.frame_seq) if after_pose else take()
        token = getattr(self, '_token', None)
        if result is not None:
            source = result.source
            now = CLOCK()
            details = dict(frame_seq=source.seq, frame_id=source.frame_id, captured_at=source.stamp,
                           completed_at=result.completed_at, elapsed_ms=result.elapsed_ms,
                           kind=result.kind, status=result.status, taken_at=now, before_capture=before_capture,
                           after_pose=after_pose)
            probe.stats['last'] = row['world_ocr_result'] = details
            seq_limit = self.frame_seq if before_capture else self.frame_seq-1
            if (source.token != token or not 0 < source.seq <= seq_limit
                    or not self.world_stamp < source.stamp <= stamp
                    or not source.stamp <= result.completed_at <= now < source.stamp+FOLLOW_WORLD_LEASE_SECONDS):
                details['decision'] = 'stale_or_wrong_source'
                probe.stats['dropped'] += 1
            elif result.kind == 'bigmap':
                details['decision'] = 'blocked'
                raise ReplayDenied('已明确进入非世界界面')
            elif result.kind == 'world' and phase == 'airborne':
                require(self.valid_context(), '确认世界画面期间所属运行或暂停代已改变')
                # OCR 对应的原帧已通过 HUD / 空中状态；后台完成时间不能当作采集时刻。
                self.world_stamp = self._follow_air_world_stamp = source.stamp
                row['world_stamp'] = source.stamp
                details['lease_refreshed'] = world_evidence(source.stamp, source.seq) is True
                probe.stats['accepted'] += 1
                details['decision'] = 'accepted'
                if before_capture:
                    probe.stats['early_accepted'] = probe.stats.get('early_accepted',0)+1
            else:
                details['decision'] = 'not_confirmed'
                probe.stats['dropped'] += 1

    def _submit_follow_world_probe(self, probe, frame, row, *, before=None):
        from src.tasks.screen_state import WorldScreenSource
        now = CLOCK()
        if not self.valid_context() or (before is not None and now >= before):
            return
        source = WorldScreenSource(row['stamp'], self.frame_seq, row['frame_id'], getattr(self, '_token', None))
        if probe.submit(frame, source):
            probe.stats['last_submission'] = dict(frame_seq=source.seq, captured_at=source.stamp,
                                                  submitted_at=now, after_pose=before is not None)

    def _follow_pose_has_priority(self, before):
        return (before is not None and self.world_stamp == getattr(self, '_follow_air_world_stamp', -math.inf)
                and 0. < before-(now := CLOCK()) <= _FOLLOW_RECOVERY_HEADROOM
                and 0. <= now-self.world_stamp < _FOLLOW_RECOVERY_WORLD_AGE)

    def observe_follow(self, world_evidence):
        return self._sample(heading=True, warm=False, soft_heading=True, world_evidence=world_evidence)

    def observe_follow_recovery(self, world_evidence, *, before):
        # 两帧恢复或直段 W 等待中给位姿优先；不是新租期。
        return self._sample(heading=True, warm=False, soft_heading=True,
                            world_evidence=world_evidence, recovery_before=before)

    def begin_follow_rejoin(self, prior):
        self.close_follow_world_probe()
        self.display.latest = self.display_fix = self.candidate = None
        self.world_stamp = self._follow_air_world_stamp = -math.inf
        self._follow_motion = None
        self._rejoin_prior = tuple(prior)  # 只供搜索，不提交给定位先验或显示。

    def observe_rejoin(self, *, expanded=False):
        require(hasattr(self,'_rejoin_prior'), '未进入松键重新取证阶段')
        owner = getattr(self.display,'owner',None)
        require(not expanded or owner is None or not owner.held and not owner.submitting,
                '持键时不运行扩大定位搜索')
        return self._sample(heading=True,warm=False,soft_heading=True,world_evidence=lambda *_:None,
                            search_prior=self._rejoin_prior,search_radius=360. if expanded else 180.)

    def set_follow_rejoin_owner(self, owner):
        self.display.latest = None
        self.display.owner = owner

    def follow_rejoin_stage(self, stage):
        if stage != getattr(self,'_rejoin_stage',None):
            self._rejoin_stage = stage
            update = getattr(self.task,'_first_stage',None)
            if callable(update):
                update(stage)

    def publish_rejoin(self, fix):
        self.publish(fix,0.)  # 显式跟飞不读原宏时轴；这里只发布本次原生实测点。

    def end_follow_rejoin(self):
        self.__dict__.pop('_rejoin_prior',None)
        self.__dict__.pop('_rejoin_stage',None)

    def _sample(self, *, heading, warm, soft_heading=False, world_evidence=None, recovery_before=None,
                search_prior=None, search_radius=180.):
        from src.tasks.input_track_policy import STRICT
        from src.image.flight_pixel_detector import detect_flight_pixels
        from src.image.world_frame_guard import check_world_hud
        from src.map.patrol_motion import fast_bigmap
        from src.map.recording_localizer import RecordingSiftLocalizer
        t = self.task
        start = CLOCK()
        row = dict(stage='warmup' if warm else 'live', ms={})
        policy = getattr(self, 'policy', STRICT)
        previous_phase = self.diagnostics.get('last',{}).get('phase')
        self.diagnostics['last'] = row
        snapshot = getattr(self, '_follow_motion', None)
        self._follow_motion = None  # 只对紧随其后的新帧有效；定位失读和地面帧也消费。
        if world_evidence is not None:
            self.follow_position_miss = self.follow_profile_gap = None

        def soft_miss(reason):
            row['soft_miss'] = reason
            # 纹理短缺只撤本帧候选；地图仍可显示上一已接受点至其原绝对到期。
            # 世界界面证据不足、失焦、异常与上下文变化仍立即撤点。
            if reason != 'position_quality_unknown':
                self.display.latest = None
            self.display_fix = None
            misses = self.diagnostics.setdefault('soft_misses', {})
            misses[reason] = misses.get(reason, 0)+1
            return None
        def measure(name, call):
            before = CLOCK()
            try:
                return call()
            finally:
                row['ms'][name] = round(1000*(CLOCK()-before), 2)
        try:
            measure('budget', t._patrol_budget)
            if getattr(self, '_token', None) is not None:
                require(self._context() == self._token, '输入轨观察者所属运行、路线或暂停代已改变')
            probe = getattr(self, '_follow_world_probe', None) if world_evidence is not None else None
            if probe is not None and getattr(self,'follow_early_world_take',False) and previous_phase=='airborne':
                # 已完成结果的源帧已过 HUD／空中门。别等下一帧截图和 HUD 复核才交付世界证据；
                # 这只维持原按键的旧位置许可，当前帧仍须另过完整视觉门。
                self._take_follow_world_probe(probe,self.stamp,previous_phase,row,world_evidence,before_capture=True)
            try:
                frame, stamp = measure('frame', lambda: next(t._first_fresh_frames(time_out=FRESH, previous=self.stamp)))
            except Exception as exc:
                if policy.tolerant and ('等待截图超时' in str(exc) or isinstance(exc, StopIteration)):
                    return soft_miss('capture_gap')
                raise
            require(math.isfinite(stamp) and self.stamp < stamp <= CLOCK(), '重复、倒序或未来的观测帧')
            self.stamp = row['stamp'] = stamp
            self.frame_seq += 1
            self.display_fix = self.candidate = None
            metadata = t.metadata_for_frame(frame) if callable(getattr(type(t), 'metadata_for_frame', None)) else None
            frame_id = metadata.sequence if metadata is not None and metadata.timestamp == stamp else None
            row.update(frame_seq=self.frame_seq, frame_id=frame_id,
                       source='input_track_sift', run_id=getattr(self, '_token', (None,)*3)[2],
                       map_id=getattr(self.display, 'map_id', None), route_id=getattr(self.display, 'route_id', None))
            require(frame.shape == (1080,1920,3) and not fast_bigmap(frame), '非世界画面或分辨率变化')
            refreshed_world = probe is None and (warm or stamp-self.world_stamp >= WORLD_RECHECK)
            if refreshed_world and world_evidence is not None and self._follow_pose_has_priority(recovery_before):
                # 给第二张恢复帧先做 HUD/位置/箭头，沿用尚新鲜的空中世界证据。
                # 不改 world_stamp、不发刷新回调；后续帧仍按原时钟做 OCR。
                refreshed_world = False
                row['world_recheck_deferred'] = 'heading_recovery'
                self.diagnostics['world_recheck_deferrals'] = self.diagnostics.get('world_recheck_deferrals', 0)+1
            if refreshed_world:
                state = measure('forced_ocr', lambda: t._classify_screen(frame, force=True))
                row.update(screen=state.kind, screen_source=state.source)
                confirmed = state.kind == 'world' and state.source=='ocr' and t.ocr_engine.status['last_call'] in ('ok','empty')
                if policy.tolerant and not confirmed:
                    require(state.kind != 'bigmap', '已明确进入非世界界面')
                    return soft_miss('world_quality_unknown')
                require(confirmed, 'OCR 未在当前帧确认世界界面')
                if world_evidence is None:
                    self.world_stamp = stamp
            row['world_stamp'] = self.world_stamp
            # 正向的同帧固定 HUD 结构 + 白核心；随后还要同帧小地图绝对定位。
            hud = measure('world_roi', lambda: check_world_hud(frame,self.hud,self.bbox))
            row['hud'] = hud.to_dict()
            if policy.tolerant and not hud.accepted:
                return soft_miss('world_hud_quality_unknown')
            require(hud.accepted, '缺少同帧世界操作界面证据：'+hud.reason)
            phase = measure('phase', lambda: detect_flight_pixels(frame)).status
            row['phase'] = phase
            require(policy.tolerant or phase in ('airborne','ground'), '飞行 HUD 观测无效')
            pose_first = False
            if probe is not None:
                self._take_follow_world_probe(probe,stamp,phase,row,world_evidence)
                if phase == 'airborne':
                    pose_first = getattr(self, 'follow_pose_priority', False) and self._follow_pose_has_priority(recovery_before)
                    if pose_first:
                        row['world_ocr_order'] = 'after_pose'
                    else:
                        self._submit_follow_world_probe(probe,frame,row)
            if world_evidence is not None and refreshed_world and phase in ('airborne','ground'):
                require(self.valid_context(), '确认世界画面期间所属运行或暂停代已改变')
                self.world_stamp = row['world_stamp'] = stamp
                if phase == 'airborne':
                    self._follow_air_world_stamp = stamp
                    world_evidence(stamp, self.frame_seq)
            recorded_geometry = isinstance(self.matcher, RecordingSiftLocalizer)
            if recorded_geometry:
                self.matcher.follow_profile_retry = (world_evidence is not None and phase == 'airborne'
                                                     and getattr(self, 'follow_visual_recheck', False))
            prior = self.prior if search_prior is None else search_prior
            fix = measure('sift', lambda: self.matcher.locate(frame,stamp,prior=prior,search_radius=search_radius))
            if search_prior is not None:
                row['rejoin_search'] = dict(prior=list(prior),radius=search_radius)
            row['fix'] = fix.to_dict()
            geometry = {}
            if recorded_geometry:
                geometry = row['geometry'] = self.matcher.geometry
                results = self.diagnostics.setdefault('geometry_results', dict(accepted=0, rejected=0, reasons={}, recent=[]))
                results['accepted' if fix.accepted else 'rejected'] += 1
                reason = fix.reason or 'accepted'
                brief = dict(frame_seq=self.frame_seq, stamp=stamp, accepted=fix.accepted,
                             reason=reason, path=geometry.get('path'), elapsed_ms=row['ms']['sift'])
                if 'profile_retry' in geometry:
                    brief.update(profile_retry=geometry['profile_retry'], profile_retry_at=geometry['profile_retry_at'])
                if reason == 'recording_geometry_profile_current_geometry_disagreement':
                    fixed = geometry['fixed']
                    brief.update((k,fixed[k]) for k in ('scale_delta','rotation_delta','center_delta_px') if k in fixed)
                results['recent'].append(brief)
                del results['recent'][:-16]
            if not fix.accepted or fix.position is None:
                if policy.tolerant:
                    # 几何失读不妨碍同一批次已经完成的界面确认及时交付。
                    if probe is not None and phase == 'airborne':
                        self._take_follow_world_probe(probe,stamp,phase,row,world_evidence,after_pose=True)
                    if pose_first:
                        self._submit_follow_world_probe(probe,frame,row,before=recovery_before)
                    if world_evidence is not None and phase == 'airborne' and self.valid_context():
                        self.follow_position_miss = (stamp, self.frame_seq, getattr(fix, 'reason', ''))
                        if geometry.get('profile_retry') == 'waiting':
                            self.follow_profile_gap = geometry['profile_retry_at']
                    return soft_miss('position_quality_unknown')
                self.display.latest = None
                return None  # prior 不是实测；不续租。
            require(fix.captured_at == stamp, '定位与截图不是同帧')
            xy = tuple(map(float, fix.position))
            air_follow = world_evidence is not None and phase == 'airborne'
            motion = self._motion_reference(snapshot,stamp,xy,row) if air_follow and recorded_geometry else None
            h = self._heading(frame, stamp, row, required=heading, soft=soft_heading,follow_core=air_follow,motion=motion)
            if getattr(self, '_token', None) is not None:
                require(self._context() == self._token, '读取定位期间所属运行或暂停代已改变')
            if probe is not None and air_follow:
                self._take_follow_world_probe(probe,stamp,phase,row,world_evidence,after_pose=True)
            if world_evidence is not None:
                recent = self.diagnostics.setdefault('recent_follow_arrows', [])
                recent.append(dict(frame_seq=self.frame_seq, stamp=stamp, xy=list(xy), sigma=float(fix.sigma),
                                   heading=h, reason=row['heading_reason'], source=row.get('heading_source'),
                                   reference=row.get('heading_reference'), primary=row.get('arrow_primary'),
                                   **({'outline': row['arrow_outline']} if 'arrow_outline' in row else {}),
                                   **({'motion_outline': row['arrow_motion_outline'],
                                       'motion_reference': row.get('heading_motion_reference')}
                                      if 'arrow_motion_outline' in row else {})))
                del recent[:-16]
                if (phase == 'airborne' and h is None and row.get('arrow_primary') is not None
                        and callable(getattr(type(t), '_patrol_remember_heading_failure', None))):
                    # 保留真正被拒的同帧，不能拿最终逾期但已经读出朝向的画面顶替。
                    t._patrol_remember_heading_failure(frame, captured_at=stamp, frame_id=frame_id,
                                                       details=recent[-1])
            self.frame = frame
            observed = Observation(stamp, xy, float(fix.sigma), 'air' if phase=='airborne' else 'ground' if phase=='ground' else 'unknown',
                h, self.world_stamp, source='input_track_sift' if fix.backend == 'sift' else fix.backend,
                frame_seq=self.frame_seq, frame_id=frame_id, run_id=row['run_id'],
                route_id=row['route_id'], map_id=row['map_id'], token=getattr(self, '_token', None),
                heading_sigma=row.get('heading_sigma'),
                profile_rechecked_after=geometry.get('profile_retry_at') if geometry.get('profile_retry') == 'confirmed' else None)
            self.candidate = observed
            if not warm and fix.backend == 'sift':
                self.display_fix = observed
            else:
                self.display.latest = None
            if pose_first:
                self._submit_follow_world_probe(probe,frame,row,before=recovery_before)
            return observed
        except Exception:
            # 同帧门拒绝就撤下显示，不等调度器收尾或租期走完。
            self.display.latest = self.display_fix = None
            raise
        finally:
            row['ms']['total'] = round(1000*(CLOCK()-start),2)
            if 'stamp' in row:
                row['age_ms'] = round(1000*(CLOCK()-row['stamp']),2)
            self.diagnostics['samples'] += 1
            maxima = self.diagnostics['max_ms']
            for name,v in row['ms'].items():
                maxima[name] = max(maxima.get(name,0.),v)

    def publish(self, fix, elapsed):
        from src.map.geometry import Point
        t = self.task
        # publish 只在任务采样线程、控制门通过且 owner.lock 已释放后调用。
        # 不接受等值副本/计划坐标；图像、定位、可选方向属于同一实际采集。
        measured = fix is self.display_fix and fix.stamp == self.stamp
        self.display.latest = fix if measured else None
        if not measured:
            return
        action_edges = getattr(self, 'action_edges', ())
        action_index = bisect_right(tuple(e.at for e in action_edges), elapsed)
        keys = set()
        for edge in action_edges[:action_index]:
            if edge.kind == 'down':
                keys.add(edge.value)
            else:
                keys.discard(edge.value)
        action = dict(action_epoch=action_index, action_keys=sorted(keys)) if action_edges else {}
        t._patrol_trace(Point(*fix.xy), fix.sigma, 'input_track_fix', label='手飞输入轨实测',
                        captured_at=fix.stamp, checkpoint=False,
                        input_frame=dict(source='input_track_sift', frame_seq=self.frame_seq,
                                         map_id=self.display.map_id, route_id=self.display.route_id, **action))
        follow = getattr(self, 'follow_publish', None)
        if follow is not None:
            # 跟飞优先：观察和实测轨迹照常，非控制识别不在持键路径执行，也不补扫旧帧。
            follow['trace_samples'] += 1
        else:
            t._special_capture(self.frame, pose=fix.xy, pose_error=fix.sigma, pose_verified=False, frame_stamp=fix.stamp)


def origin_frame(observer, io, deadline, *, plan, units, diagnostics=None, after=-math.inf, seed_lease=False):
    # 三个分别采集的实测帧；冷启动不消耗这个窗口，亦不能提供其中一票。
    gate = {} if diagnostics is None else diagnostics
    wall = min(deadline, CLOCK()+ORIGIN_OBSERVE_SECONDS)
    candidate_policy = getattr(observer, 'policy', STRICT)
    policy = candidate_policy if isinstance(candidate_policy, type(STRICT)) else STRICT
    window, last_stamp = OriginWindow(), after
    tolerant_window = []
    gate.update(stage='fresh_origin', attempts=0, stable=0, last_rejection=None)
    while CLOCK() < wall:
        require(io.idle(), '原点未处于前台空闲状态')
        started = CLOCK(); gate['attempts'] += 1
        fix = observer.observe(heading=True)
        gate['sample_ms'] = round(1000*(CLOCK()-started),2)
        require(io.idle(), '原点采样后不再处于前台空闲状态')
        if fix is not None:
            gate['last_reading'] = dict(stamp=fix.stamp, xy=list(fix.xy), sigma=fix.sigma, phase=fix.phase,
                heading=fix.heading, age_ms=round(1000*(CLOCK()-fix.stamp),2),
                distance=math.dist(fix.xy,plan.expected(0.)[0]))
        if CLOCK() >= wall:
            break
        if fix is not None:
            require(fix.stamp > last_stamp, '重复、预热前或倒序的原点帧')
            last_stamp = fix.stamp
        try:
            require(fix is not None, '未取得同帧实测位置')
            if policy.tolerant:
                from src.tasks.input_track_monitor import origin_ok
                origin_ok(plan, fix, units, policy, CLOCK())
                require(fix.phase in ('air','ground'), '原点空地状态暂未确认')
            else:
                check_pose(plan,fix,0.,units=units,now=CLOCK(),origin=True,check_phase=False)
        except ReplayDenied as exc:
            gate.update(stable=0,last_rejection=str(exc)); window = OriginWindow(); tolerant_window.clear()
            continue
        if policy.tolerant:
            if tolerant_window and (fix.phase != tolerant_window[-1].phase
                    or math.dist(fix.xy, tolerant_window[-1].xy) > 3.*units):
                tolerant_window.clear()
            tolerant_window.append(fix)
            tolerant_window = tolerant_window[-16:]
            gate['stable'] = len(tolerant_window)
            ready = len(tolerant_window) >= 3 and fix.stamp-tolerant_window[0].stamp >= .08
        else:
            window.observe(0, dict(t=fix.stamp,x=fix.xy[0],y=fix.xy[1],heading=fix.heading,phase=fix.phase,segment=0))
            gate['stable'] = len(window.window)
            ready = window.origin is not None
        if ready:
            if seed_lease and fix.expires-CLOCK() < .10:
                gate['last_rejection'] = '起点观测不足以建立首次跟飞租期，等待下一新帧'
                continue
            gate['stage'] = 'accepted'
            if callable(getattr(type(observer), 'accept', None)):
                observer.accept(fix)
            return fix
    raise ReplayDenied('输入轨回放：原点新鲜证据超时；'+(gate['last_rejection'] or '稳定样本不足'))


def check_pose(plan, fix, elapsed, *, units, now, origin=False, check_phase=True):
    require(all(math.isfinite(v) for v in (*fix.xy,fix.sigma,fix.stamp)) and fix.sigma >= 0
            and 0 <= now-fix.stamp < FRESH, '实测坐标或采样时刻不可用')
    if fix.world_stamp is not None:
        require(math.isfinite(fix.world_stamp) and fix.world_stamp<=fix.stamp and now<fix.expires, '世界 OCR 正判过期或时刻无效')
    raw_xy, phase = plan.raw_expected(elapsed)
    distance = (math.dist(fix.xy, raw_xy) if origin or elapsed >= plan.duration
                else plan.comparison(elapsed).distance(fix.xy))
    if not distance+fix.sigma <= (6. if origin else 8.)*units:
        raise PoseDeviation('输入轨回放：实测位置偏离原始轨道')
    if check_phase:
        require(fix.phase == phase, f'实测空地状态不符，期望 {phase}，实际 {fix.phase}')
    if origin:
        h = plan.origin_heading
        h_tol = 10. if getattr(plan, 'origin_heading_source', 'recorded') == 'official_table' else 12.
        require(fix.heading is not None and math.isfinite(fix.heading) and abs((fix.heading-h+180)%360-180)<=h_tol,
                '原点实测朝向与录制不符')


def launch_envelope(plan, units):
    """只认稳定原点、源长按 Space 和重叠 W，且 W 段有连续可检验的位移。

    既不调换首键顺序，也不靠编辑器声明推测飞行。记录真实地面段仍用独立地速。
    """
    if not plan.stable_origin:
        return None
    downs = [e for e in plan.edges if e.kind == 'down']
    space = next((e for e in downs if e.value == 'Space'), None)
    walk = next((e for e in downs if e.value == 'W'), None)
    if (space is None or walk is None or space.until-space.at < .45
            or min(space.until,walk.until) <= max(space.at,walk.at)
            or abs(space.at-walk.at)>2.
            or any(e.value not in ('Space','W') for e in downs if e.at <= max(space.at,walk.at))):
        return None
    # 同时/先 W 均可；长时间纯陆行不是把空地不符无限延期的理由。
    end = min(plan.duration, walk.until, walk.at+1.6)
    for t in plan.times:
        if walk.at < t < end and source_progress_vector(plan,walk.at,t,units):
            return space,walk,end
    return None


def source_progress_vector(plan, since, elapsed, units):
    """两个不重叠的源采样窗，各取三帧中值；不把单个 SIFT 峰/插值当作方向。

    只有三个末端源点都支持净位移方向才发布。无可靠向量不是反向；
    同一时间内仍须获得足够的世界定位/进展证据，不能因此无限续期。
    """
    i=bisect_right(plan.times,since); j=bisect_right(plan.times,elapsed)
    if i<3 or j-i<3 or elapsed-since<.22:
        return None
    a=plan.samples[i-3:i]; b=plan.samples[j-3:j]
    origin=tuple(median(p[k] for p in a) for k in ('x','y'))
    dx,dy=(median(p[k] for p in b)-v for k,v in zip(('x','y'),origin))
    length=math.hypot(dx,dy)
    if length<3*units:
        return None
    for p in b:
        x,y=p['x']-origin[0],p['y']-origin[1]
        if (x*dx+y*dy)/length < max(2*units,.6*math.hypot(x,y)):
            return None
    return dx,dy,length


def play(plan, owner, observer, first, *, units, report, clock=CLOCK):
    """任务线程负责视觉；调度器只消费已通过的、有时限的视觉证据。"""
    if getattr(getattr(owner, 'policy', None), 'tolerant', False):
        from src.tasks.input_track_tolerant import play_recorded
        return play_recorded(plan, owner, observer, first, units=units, report=report, clock=clock)
    start = clock()
    diagnostics = report['dispatch_diagnostics'] = dispatch_diagnostics()
    report.update(replay_start=start, units_per_meter=units)
    guard = NativeFixHold(plan, first, start=start, units=units,
                          room=getattr(observer, 'room', None), report=report)
    require(start+plan.duration+FRESH < owner.deadline, '剩余巡航预算不足以完成全轨与终点复核')
    ground_launch = first.phase == 'ground' and plan.samples[0]['phase'] == 'air'
    envelope = launch_envelope(plan, units)
    space = plan.edges[0] if ground_launch else None
    progress_count, reverse_count, progress_ok, move_origin = 0, 0, False, first
    progress_deadline = math.inf
    if envelope:
        space, walk, gate_end = envelope
        gesture_start = min(walk.at,space.at)
        progress_at, progress_deadline = walk.at, gate_end
        # 首次有向位移的截止和姿态标签不是同一门。已有 W 可延续到下次独立动作，
        # 每一段必须重新取得位移；它不是空中高度证据，不能给第二个升降键授权。
        phase_end = min([walk.until] + [e.at for e in plan.edges if e.kind=='down' and e not in (space,walk)])
        report.update(launch_policy='recorded_overlap', launch_progress={'confirmed':False,'deadline':gate_end,
                      'phase_bridge_end':phase_end,'windows':0})
    elif ground_launch:
        require(plan.ground_space_confirmed and space.kind == 'down' and space.value == 'Space',
                '现场地面与空中原点不同；未确认用原轨首个 Space 起飞，不补按键')
        # 这个绝对时限由独立 watchdog 执行，视觉阻塞时也只释放原键，不补发。
        gate_end = min(space.until, space.at+2., *(e.at for e in plan.edges[1:] if e.kind=='down'))
    else:
        gate_end = math.inf
    report.setdefault('launch_policy','confirmed_first_space' if ground_launch else 'strict_track')
    check_pose(plan, first, 0., units=units, now=start, origin=True,check_phase=not ground_launch)
    owner.valid_until = min(first.expires,start+gate_end)
    current = [first]
    passed = []
    shape_i = 0
    done = threading.Event()
    transitions = [(plan.times[i],a['phase'],b['phase']) for i,(a,b) in
                   enumerate(zip(plan.samples,plan.samples[1:]),1) if a['phase'] != b['phase']]

    def associate(fix, elapsed):
        nonlocal shape_i
        while shape_i < len(plan.shape):
            idx,pid,xy = plan.shape[shape_i]
            t = plan.times[idx]
            if t > elapsed+1e-7:
                break
            # 只登记能落在当前实测误差盘内的形状点，不把错过的点伪装成到达。
            if abs(t-elapsed) <= FRESH and math.dist(fix.xy,xy)+fix.sigma <= 6*units:
                passed.append(dict(point_id=pid, kind='input_track_fix', x=fix.xy[0], y=fix.xy[1], captured_at=fix.stamp))
            else:
                require(pid not in plan.required_points, '必达点缺少对应实测位置：' + str(pid))
            shape_i += 1

    def phase_allowed(edge):
        if owner.suspended:
            return False
        _, expected_phase = plan.expected(edge.at)
        if current[0].phase == expected_phase:
            return True
        if envelope:
            return (current[0].phase == 'ground' and expected_phase=='air' and edge.at < phase_end
                    and (edge is space or edge is walk or edge.kind=='turn' and edge.at>=gesture_start))
        return ground_launch and current[0].phase == 'ground' and (edge is space or
                (edge.kind=='turn' and 'Space' in owner.held and edge.at < gate_end))

    def dispatch():
        try:
            # Windows Event.wait 的粗粒度唤醒可能吃掉同刻包预算。短睡后重新读取绝对时钟，
            # 不忙等、不顺延；每次休眠至多 20ms，看门狗不依赖调度线程起床。
            dispatch_edges(plan, owner, start, phase_allowed, time.sleep, diagnostics, clock)
        except Exception as exc:
            owner.abort(str(exc))
        finally:
            done.set()

    thread = threading.Thread(target=dispatch, name='input-track-clock', daemon=True)
    try:
        owner.check()
        owner.watcher.start()
        thread.start()
        associate(first, 0.)
        while True:
            owner.check()
            need_origin = (ground_launch or envelope) and clock() < start+(gesture_start if envelope else space.at)
            fix = observer.observe(heading=True) if need_origin else observer.observe()
            if fix is None:
                report['missed_fixes'] = report.get('missed_fixes',0)+1
                continue
            elapsed = max(0., fix.stamp-start)
            owner.check()
            with owner.lock:
                require(owner.error is None and clock() < owner.valid_until, '实测帧到达时租期已结束')
                require(fix.stamp > current[0].stamp, '重复或倒序的定位帧')
                if first.token is not None:
                    require(fix.token == first.token, '定位帧所属运行、地图、路线或暂停代改变')
                guard.comparison(fix, elapsed, now=clock())
                try:
                    check_pose(plan,fix,elapsed,units=units,now=clock(),check_phase=False)
                    guard.verify_recovery(fix, now=clock())
                except ReplayDenied as exc:
                    guard.rejection(fix, elapsed, now=clock(), reason=str(exc))
                    eligible = (not ground_launch and (not envelope or progress_ok and elapsed >= phase_end)
                                and fix.phase == plan.expected(elapsed)[1] == current[0].phase
                                and fix.world_stamp is not None and first.token is not None)
                    if isinstance(exc, PoseDeviation) and guard.begin(fix, elapsed, now=clock(), owner=owner,
                            processed=diagnostics['processed'], eligible=eligible):
                        if callable(getattr(type(observer), 'reject', None)):
                            observer.reject(fix)
                        continue  # 原 prior、租期、动作截止、current 和形状游标均不更新。
                    if callable(getattr(type(observer), 'reject', None)):
                        observer.reject(fix)
                    raise
                bridge_frame = False
                if envelope:
                    expected, phase = plan.expected(elapsed)
                    if elapsed < gesture_start:
                        check_pose(plan,fix,0.,units=units,now=clock(),origin=True,check_phase=False)
                    if elapsed <= walk.at:
                        move_origin = fix
                    elif not progress_ok or elapsed < phase_end and fix.phase=='ground' and phase=='air':
                        vector = source_progress_vector(plan, progress_at, elapsed, units)
                        mx,my = fix.xy[0]-move_origin.xy[0],fix.xy[1]-move_origin.xy[1]
                        length = vector[2] if vector else None
                        along = (mx*vector[0]+my*vector[1])/length if vector else None
                        threshold = max(units,fix.sigma+move_origin.sigma)
                        progress_count = progress_count+1 if vector and along>threshold else 0
                        reverse_count = reverse_count+1 if vector and along < -threshold else 0
                        if progress_count >= 2:
                            progress_ok = True
                            progress_count = reverse_count = 0
                            progress_at, move_origin = elapsed, fix
                            progress_deadline = elapsed + 1.6
                            report['launch_progress']['windows'] += 1
                        report['launch_progress'].update(confirmed=progress_ok, elapsed=elapsed,
                            expected_distance=length, observed_along=along, required_along=threshold,
                            source_consensus=bool(vector), reverse_frames=reverse_count,
                            next_progress_deadline=progress_deadline)
                        require(reverse_count<2, '起步连续实测位移与录制方向相反')
                    elif elapsed < phase_end and progress_ok:
                        # 已进入原相位：连续世界/包络门仍在；不再追逐源采样抖动。
                        # 如标签再次消失，须从最后一帧重新证明这段有向位移。
                        progress_at, move_origin, progress_deadline = elapsed, fix, elapsed+1.6
                        progress_count = reverse_count = 0
                    if fix.phase == 'air' and ground_launch and elapsed >= space.at:
                        ground_launch = False
                        report['confirmed_air_at'] = elapsed
                    if fix.phase != phase and elapsed < phase_end:
                        require(fix.phase=='ground' and phase=='air' and owner.held.keys() <= {'W','Space'},
                                '起步姿态不符，不能授权新的动作')
                        bridge_frame = True
                    if elapsed >= gate_end:
                        require(progress_ok, '起步无实测顺轨进展')
                elif ground_launch:
                    # 尚未实测起飞，不论轨道插值如何均不得远离原点；首包转向后朝向可改变。
                    if elapsed <= space.at:
                        check_pose(plan,fix,0.,units=units,now=clock(),origin=True,check_phase=False)
                    else:
                        require(math.dist(fix.xy,plan.expected(0.)[0])+fix.sigma <= 6*units, '起飞前实测位置偏离原点')
                    if fix.phase == 'ground':
                        require(elapsed < gate_end and owner.held.keys() <= {'Space'}, '首个 Space 未在截止前确认起飞')
                        current[0] = fix
                        owner.valid_until = min(fix.expires,start+gate_end)
                        continue
                    require(fix.phase=='air' and elapsed>=space.at and 'Space' in owner.held
                            and elapsed<gate_end, '未按原轨起飞手势确认地面到空中')
                    ground_launch = False
                    report['confirmed_air_at'] = elapsed
                if not bridge_frame and fix.phase != plan.expected(elapsed)[1]:
                    nearby = next(((at,old,new) for at,old,new in transitions if abs(elapsed-at)<=.35
                                   and fix.phase == (old if elapsed>=at else new)), None)
                    require(nearby is not None, '实测空地状态不符')
                    _,old,new = nearby
                    # 相位边界两边的帧不完全同步。只允许既有起落手势尾部，不能把新移动带过边界。
                    require(owner.held.keys() <= ({'Space'} if new=='air' else {'Ctrl'}), '相位不符且仍持移动键')
                    current[0] = fix
                    continue  # 不续租、不记到点；旧证据的 FRESH 硬墙仍然有效。
                if callable(getattr(type(observer), 'valid_context', None)):
                    require(observer.valid_context(), '提交实测时所属运行、路线或暂停代已改变')
                require(clock() < min(owner.deadline, owner.valid_until, owner.hold_until, fix.expires),
                        '提交实测已超过原租期或等待绝对截止，不续期')
                current[0] = fix
                owner.valid_until = fix.expires
                if envelope and (not progress_ok or elapsed<phase_end and bridge_frame):
                    owner.valid_until = min(owner.valid_until,start+progress_deadline)
                    if bridge_frame:
                        owner.valid_until = min(owner.valid_until,start+phase_end)
                guard.accept(fix, owner)
                if callable(getattr(type(observer), 'accept', None)):
                    observer.accept(fix)
            associate(fix, elapsed)
            observer.publish(fix,elapsed)
            if elapsed >= plan.duration and done.is_set():
                owner.check()
                require(not owner.held, '终点仍有未释放的键')
                require(math.dist(fix.xy,plan.expected(plan.duration)[0])+fix.sigma <= 6*units,
                        '终点缺少误差范围内的实测位置')
                break
        report.update(status='complete', observed_endpoint=list(fix.xy), passed=passed)
        return dict(status='complete', pulses=diagnostics['processed'], waypoints=len(plan.shape), passed=passed)
    finally:
        if not done.is_set():
            owner.abort('回放已中断，不补发或恢复')
            done.set()
        if thread.ident is not None:
            thread.join(.6)
        report.update(dispatched=diagnostics['processed'], observed_shape_points=len(passed))
        owner.close()
        require(not thread.is_alive(), '输入调度线程未退出')


def prepare(task, raw, entries, world, report, *, departure_input=None, departure_input_digest=None):
    from src.experiment_registry import RECORDED_REPLAY
    from src.map.daily_patrol import segment_allowed
    from src.tasks.input_track_display import InputTrackDisplay
    task._input_track_display = InputTrackDisplay(task, report)
    report.update(mode='input_track_v1', implementation=RECORDED_REPLAY['version'], status='preflight',
                  dispatch_diagnostics=dispatch_diagnostics(), route_id=task._patrol_active_route_id,
                  reference_speed=raw.get('reference_speed'), ground_reference_speed=raw.get('ground_reference_speed'))
    try:
        require(not getattr(task,'_patrol_recovery_launch',None), '恢复不重发输入轨')
        require(not task.config.get('后台运行（实验）',False), '仅支持前台回放')
        units, speed = getattr(task, '_patrol_units', None), task.config.get('飞行速度(单位)')
        room = (ReplayRoom.freeze(world, speed, units) if type(units) in (int, float)
                and math.isfinite(units) and units > 0 and type(speed) in (int, float)
                and math.isfinite(speed) and speed > 0 else None)
        plan = compile_timeline(raw, entries, air_speed=speed,
                                ground_speed=task.config.get('地面速度(单位)'), allowed=lambda a,b: segment_allowed(a,b,world),
                                clearance=room.clearance if room is not None else None)
        if departure_input is not None or departure_input_digest is not None:
            digest = departure_digest(dict(id=task._patrol_active_route_id, input_track=raw, waypoints=entries))
            require(departure_input=='ground_space_confirmed' and departure_input_digest==digest, '地面起飞确认已失效')
            plan = replace(plan, ground_space_confirmed=True)
        require(CLOCK()+plan.duration+FRESH < task._patrol_deadline, '传送前剩余巡航预算不足')
        report.update(original_duration=raw['duration'], duration=plan.duration, scaled_source_seconds=plan.scaled_seconds,
                      comparison_reference=plan.comparison_reference.summary(),
                      current_air_speed=task.config.get('飞行速度(单位)'), current_ground_speed=task.config.get('地面速度(单位)'),
                      source_start=plan.source_start, recorded_origin_xy=list(plan.expected(0.)[0]),
                      ground_space_confirmed=plan.ground_space_confirmed, origin_heading=plan.origin_heading)
        task._input_track_room = (report, room)
        return plan
    except Exception as exc:
        report.update(status='rejected', reason=str(exc))
        raise


def run(task, plan, origin, error, base, report, *, follower=None):
    units = task._patrol_units
    io = None
    from src.tasks.input_track_policy import RECORDED_DEFAULT
    try:
        require(CLOCK()+plan.duration+RECORDED_DEFAULT.endpoint_seconds < task._patrol_deadline, '起飞前剩余巡航预算不足')
        tp = task._first_report['teleport']
        heading = task._patrol_arrival_heading
        # 本次实测方向才是交叉校验，写死配置和历史缓存都不是当前方向证据。
        quality = tp.get('heading_quality') or {}
        measured_tp_heading = (quality.get('accepted') is True and tp.get('arrival_visual_verified') is True
                               and (tp.get('heading_source') == 'minimap' or tp.get('arrival_source') == 'bigmap_player_marker')
                               and tp.get('heading_deg') == heading and heading is not None)
        if measured_tp_heading:
            h_tol = 10. if getattr(plan, 'origin_heading_source', 'recorded') == 'official_table' else 12.
            require(math.isfinite(heading) and abs((heading-plan.origin_heading+180)%360-180)<=h_tol,
                    '本次 TP 实测朝向与录制原点不符')
            report['tp_measured_heading'] = heading
        ref, target = plan.departure_ref, tp.get('target', {})
        if ref is not None:
            require((ref['map_id'],ref['kind'],ref['x'],ref['y']) == (target.get('catalog_map_id'),
                    target.get('catalog_kind'),target.get('x'),target.get('y')) and ref['map_id']==task._patrol_map_id,
                    '本次 TP 目录身份或地图不符')
        distance = math.dist(origin.position.as_tuple(),plan.expected(0.)[0])
        # 粗大图的中心/误差各自有界。此门绝不放行起飞，仅授权下一步原地小地图精定位。
        from src.map.tp_arrival import matches as minimap_arrival_matches
        current_minimap = minimap_arrival_matches(task, origin, error, now=CLOCK())
        require((current_minimap or origin.verified and origin.source == 'bigmap_player_marker'
                and origin.context == task._wasd_context and tp.get('landing_frame_id') == origin.frame_id
                and tp.get('arrival_visual_verified') is True) and type(error) in (int,float) and 0 <= error <= 6*units
                and distance <= 6*units and distance+error <= 10*units,
                '本次 TP 落点与录制原点未配准')
        report.update(tp_origin_distance=distance, tp_origin_error=error)
        require(task._flight.release_all() is True, '未确认上一个输入所有者退出')
        io = ForegroundIO(task)
        if follower is not None:
            io.permission_diagnostics = {}
        gate = report['origin_gate'] = dict(stage='warmup')
        before = CLOCK()
        observer = TaskObserver(task,origin,base)
        if follower is not None and _FOLLOW_CONTROL_PRIORITY:
            from src.experiment_registry import RECORDED_FOLLOW_CONTROL_PRIORITY
            report['follow_publish'] = observer.follow_publish = dict(
                version=RECORDED_FOLLOW_CONTROL_PRIORITY['version'], discoveries='paused', trace_samples=0)
        if follower is not None and _FOLLOW_OUTLINE_ENABLED:
            from src.experiment_registry import RECORDED_FOLLOW_OUTLINE
            prepare_outline = getattr(getattr(observer,'arrow',None), 'prepare_follow_outline', None)
            if callable(prepare_outline) and prepare_outline():
                observer.follow_outline_enabled = True
                report['heading_outline_version'] = RECORDED_FOLLOW_OUTLINE['version']
        from src.tasks.input_track_policy import RECORDED_V34
        observer.policy = RECORDED_V34  # 预热／起点沿用原资格；运行开始后才放宽观测复核。
        # 跟飞按空间触发，不能把原宏的时钟按键注释冒充本次实测状态。
        observer.action_edges = (tuple(edge for edge in plan.edges if edge.kind in ('down', 'up'))
                                 if follower is None else ())
        if callable(getattr(type(observer), 'valid_context', None)):
            io.replay_context = observer.valid_context
        reserve = task._patrol_deadline-plan.duration-RECORDED_DEFAULT.endpoint_seconds
        require(io.idle(), '预热前未处于前台空闲状态')
        require(CLOCK() < reserve, '开始预热前已无剩余准备预算')
        after = -math.inf
        if callable(getattr(type(observer),'warmup',None)):
            report['observer'] = observer.diagnostics
            observer.warmup()
            gate['warmup_reading'] = observer.diagnostics['last']
            after = CLOCK()  # 下一帧必须在预热结束后真正采集，不能重用旧图。
        gate['warmup_ms'] = round(1000*(CLOCK()-before),2)
        require(io.idle(), '预热后未处于前台空闲状态')
        require(CLOCK() < min(before+10.,reserve), '无按键预热超时')
        # 跟飞首键接手会再核对新鲜原点；不要求这张无键准备帧预留持键租期。
        first = origin_frame(observer,io,reserve,plan=plan,units=units,diagnostics=gate,after=after)
        observer.policy = RECORDED_DEFAULT
        if follower is not None:
            from src.experiment_registry import RECORDED_FOLLOW_VISUAL
            from src.map.recording_localizer import RecordingSiftLocalizer
            matcher = getattr(observer, 'matcher', None)
            if isinstance(matcher, RecordingSiftLocalizer):
                matcher.fixed_geometry_seconds = .060
                observer.follow_visual_recheck = True
                report['visual_recheck_version'] = RECORDED_FOLLOW_VISUAL['version']
        if plan.samples[0]['phase'] == 'air' and first.phase == 'ground':
            overlap = launch_envelope(plan,units)
            require(plan.ground_space_confirmed or overlap, '现场地面与录制空中原点不同，缺少可核验的原轨起步位移；不会额外起飞。')
            report['takeoff_owner'] = 'recorded_overlap' if overlap else 'confirmed_first_space'
        else:
            report['takeoff_owner'] = 'track'
        report.update(status='running', origin_xy=list(first.xy), observed_origin_heading=first.heading)
        owner = Owner(io,io.allowed,task._patrol_deadline,policy=RECORDED_DEFAULT)
        display = getattr(task, '_input_track_display', None)
        if display is not None:
            display.owner = owner
            if first is observer.display_fix:
                display.latest = first  # 稳定原点通过后才显示；不追加历史点或发现帧。
        try:
            return (play(plan, owner,observer,first,units=units,report=report) if follower is None
                    else follower(owner, observer, first, units=units, report=report, clock=CLOCK))
        finally:
            if display is not None:
                display.latest = display.owner = None
    except Exception as exc:
        report.update(status='rejected', reason=str(exc))
        raise
    finally:
        if io is not None:
            permission = getattr(io, 'permission_diagnostics', None)
            if isinstance(permission,dict) and permission:
                report['input_permission'] = dict(permission)
            io.close()
