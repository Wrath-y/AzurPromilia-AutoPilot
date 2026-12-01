"""AA 报告单写通道：冻结输入、合并 summary、有序覆盖和停键屏障。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import threading
import time

from src.map.daily_patrol import DailyPatrolStore
from src.map.patrol_report import write_interruption, write_summary


class FreezeBudgetExceeded(RuntimeError):
    pass


class ReportFreezer:
    """只在 checkpoint 节拍复制可变部分；轨迹历史按不可变块共享。

    发布后的 AA 轨迹行不再修改；阻塞动作结束后 reset，重新冻结可能被任务
    补充字段的行。复制有时间/节点上限，不以无界 deepcopy 换取异步写盘。
    """
    BUDGET_SECONDS = .008
    NODE_LIMIT = 60000

    def __init__(self):
        self.source, self.seen, self.blocks = None, 0, None

    def freeze(self, report, *, stopped=False):
        started = time.perf_counter()
        count = 0
        memo = {}
        autopilots = {id(row) for row in report.get('autopilot_routes', ())}

        def copy(value):
            nonlocal count
            count += 1
            if not stopped and (count > self.NODE_LIMIT or
                    count % 64 == 0 and time.perf_counter() - started > self.BUDGET_SECONDS):
                raise FreezeBudgetExceeded('推荐导航报告冻结超出 8ms/60000 节点预算，保留上次检查点')
            if isinstance(value, (dict, list, tuple)) and id(value) in memo:
                return memo[id(value)]
            if isinstance(value, dict):
                result = {}
                memo[id(value)] = result
                for k, v in value.items():
                    if not stopped and id(value) in autopilots and k == 'events':
                        result['events_in_checkpoint'] = '停键终态补全；逐帧明细见 recorder trace.jsonl'
                        result['events'] = []
                    else:
                        result[k] = copy(v)
                return result
            if isinstance(value, (list, tuple)):
                result = []
                memo[id(value)] = result
                result.extend(copy(v) for v in value)
                return result
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            raise TypeError(f'推荐导航报告含非纯数据：{type(value).__name__}')

        trajectory = report.get('trajectory', [])
        seen = self.seen if trajectory is self.source and len(trajectory) >= self.seen else 0
        previous = self.blocks if seen else None
        rows = tuple(copy(row) for row in trajectory[seen:])
        body = {k: copy(v) for k, v in report.items() if k not in ('trajectory', 'daily_progress')}
        blocks = (previous, rows) if rows else previous
        self.source, self.seen, self.blocks = trajectory, len(trajectory), blocks
        return body, blocks


def materialize(snapshot):
    body, block = snapshot
    chunks = []
    while block is not None:
        block, rows = block
        chunks.append(rows)
    return dict(body, trajectory=[row for chunk in reversed(chunks) for row in chunk])


@dataclass(frozen=True)
class IOContext:
    run: str
    route: str
    out: Path
    map_id: str
    session: str
    store_path: Path | None
    day: object
    version: str
    radius: float
    catalog: tuple

    @classmethod
    def capture(cls, task, route):
        store = getattr(task, '_patrol_store', None)
        out = Path(task._first_out)
        return cls(str(out), route, out, getattr(task, '_patrol_map_id', ''),
                   getattr(task, '_wasd_session', ''), None if store is None else Path(store.path),
                   None if store is None else store.date_provider(),
                   '' if store is None else store.route_config_version,
                   0. if store is None else store.radius_units,
                   tuple(getattr(getattr(task, '_patrol_catalog', None), 'points', ())))

    def identity(self, epoch):
        return dict(run=self.run, route=self.route, epoch=epoch, map=self.map_id,
                    session=self.session, day=None if self.day is None else self.day.isoformat(),
                    store=None if self.store_path is None else str(self.store_path),
                    version=self.version, radius=self.radius)


class ReportBackend:
    """仅 Recorder 线程使用；不保存 task、report 或当前路线上下文的引用。"""
    def __init__(self, context):
        self.context = context
        self.store = None
        self.confirmed = set()

    def execute(self, epoch, paths, summary, interruption):
        ctx = self.context
        events = []
        for path in paths:
            event = dict(event='aa_path_io', identity=ctx.identity(epoch), **path)
            try:
                store = self._store()
                if store is None:
                    raise RuntimeError('推荐导航覆盖存储未就绪')
                ids = store.record_inferred_path(ctx.map_id, ctx.catalog, path['path'],
                    uncertainty_units=path['uncertainty'], evidence_id=path['evidence_id'])
                self.confirmed.update(ids)
                event.update(ok=True, visited=ids)
            except Exception as exc:
                event.update(ok=False, error=f'{type(exc).__name__}: {exc}')
            events.append(event)
        if summary is not None:
            at, frozen = summary
            event = dict(event='aa_summary_io', identity=ctx.identity(epoch), at=at)
            started = time.perf_counter()
            try:
                report = materialize(frozen)
                report['confirmed_visits'] = sorted(set(report.get('confirmed_visits', ())) | self.confirmed)
                store = self._store()
                if store is not None:
                    report['daily_progress'] = store.snapshot(ctx.map_id)
                if not write_summary(ctx.out, report, log=lambda message: None):
                    raise OSError('summary replace 重试耗尽，未确认写入')
                event['ok'] = True
            except Exception as exc:
                event.update(ok=False, error=f'{type(exc).__name__}: {exc}')
            event['seconds'] = time.perf_counter() - started
            events.append(event)
        if interruption is not None:
            event = dict(event='aa_interruption_io', identity=ctx.identity(epoch),
                         at=interruption.get('at'))
            try:
                payload = dict(interruption)
                store = self._store()
                payload['confirmed_progress'] = None if store is None else store.snapshot(ctx.map_id)
                payload['aa_report_identity'] = ctx.identity(epoch)
                write_interruption(ctx.out, payload)
                event['ok'] = True
            except Exception as exc:
                event.update(ok=False, error=f'{type(exc).__name__}: {exc}')
            events.append(event)
        return events

    def _store(self):
        ctx = self.context
        if self.store is None and ctx.store_path is not None:
            # 日期与版本随本轮冻结，排队越过游戏日边界不把旧覆盖写到新一天。
            self.store = DailyPatrolStore(ctx.store_path, date_provider=lambda: ctx.day,
                route_config_version=ctx.version, radius_units=ctx.radius)
        return self.store


class AAReportWriter:
    """一个在途批次 + 最多八条待写覆盖 + 一个最新 summary；从不丢覆盖。

    gate 只保护内存交换；后台不取 gate/report_lock。等待仅发生在停键生命周期，
    watcher 可收拢结果但不更新 task；结果由主线程 take_events 领取。
    """
    PATH_CAPACITY = 8

    def __init__(self, recorder, context):
        self.recorder, self.context = recorder, context
        self.backend = ReportBackend(context)
        self.gate = threading.RLock()
        self.epoch = 0
        self.sealed = True
        self.paths = deque()
        self.summary = self.interruption = None
        self.inflight = False
        self.active_batch = self.failed_batch = None
        self.events = []
        self.failure = None
        self.coalesced = 0

    def resume(self):
        with self.gate:
            if self.failure:
                raise RuntimeError(self.failure)
            if not self.sealed:
                return
            if not self.idle:
                raise RuntimeError('推荐导航报告写入屏障未确认')
            self.epoch += 1
            self.sealed = False

    @property
    def idle(self):
        with self.gate:
            return self.sealed and not (self.inflight or self.paths or self.summary or self.interruption)

    def path(self, row, *, final=False):
        with self.gate:
            if (self.sealed and not final) or len(self.paths) >= self.PATH_CAPACITY:
                return False
            self.paths.append(row)
            self._pump()
            return True

    def checkpoint(self, at, frozen, *, final=False):
        with self.gate:
            if self.sealed and not final:
                return False
            if self.summary is not None:
                self.coalesced += 1
            self.summary = (at, frozen)
            self._pump()
            return True

    def _pump(self):
        if self.failure or self.inflight or not (self.paths or self.summary or self.interruption):
            return
        epoch, paths, summary, interruption = self.epoch, tuple(self.paths), self.summary, self.interruption
        backend = self.backend
        if self.recorder.submit_reliable(lambda: backend.execute(epoch, paths, summary, interruption)):
            self.active_batch = (epoch, paths, summary, interruption)
            self.paths.clear()
            self.summary = self.interruption = None
            self.inflight = True

    def collect(self):
        with self.gate:
            for _, rows, error in self.recorder.take_reliable():
                self.inflight = False
                if error is not None:
                    rows = [dict(event='aa_writer_error', identity=self.context.identity(self.epoch),
                                 ok=False, error=f'{type(error).__name__}: {error}')]
                for row in rows:
                    if not row['ok']:
                        self.failure = row['error']
                        self.failed_batch = self.active_batch
                self.active_batch = None
                self.events.extend(rows)
            self._pump()

    def take_events(self):
        with self.gate:
            self.collect()
            events, self.events = self.events, []
            return events

    def retry_failed(self):
        """仅停键阶段一次有界重试；保留原批次的源时刻和 epoch。"""
        with self.gate:
            if not self.sealed or self.inflight or self.failed_batch is None:
                return False
            batch = self.failed_batch
            if not self.recorder.submit_reliable(lambda: self.backend.execute(*batch)):
                return False
            self.active_batch, self.failed_batch = batch, None
            self.failure = None
            self.inflight = True
            return True

    def drain(self, timeout=3.):
        deadline = time.monotonic() + timeout
        with self.gate:
            self.sealed = True
        while True:
            self.collect()
            if self.failure:
                return False
            if self.idle:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self.recorder.wait_reliable(min(.05, remaining))
            # 拒绝提交时也有界退让，不能在暂停路径空转抢占主线程。
            if not self.inflight:
                time.sleep(min(.005, remaining))
