"""AA 的发现结果及时领取；旧 A、识别算法与全局策略保持原样。

只有 owner 线程调用 journal 和 provider 的 reset/submit/take。调用方先松键，
再 quiesce -> flush_discoveries -> flush -> resume；等待这些方法时不得持 report_lock。
reset 只撤销来源资格，不等待识别；close 返回 False 表示后台尚未退出，不能关闭 journal。
"""
from __future__ import annotations

from collections.abc import MutableMapping
from copy import copy, deepcopy
from dataclasses import dataclass
import math
import threading
import time

from .egg_trial import _copy_frame, _frame_valid
from .selection import EGG_TRIAL, SHADOW, POLICY
from .trial_session import EggTrialSession


class _ReportDraft(MutableMapping):
    """按访问字段复制；识别过程不持报告锁，也不复制整份运行报告。"""
    def __init__(self, source, lock):
        self.source, self.lock = source, lock
        self.values, self.dirty = {}, set()

    def _read(self, key):
        if key not in self.values:
            with self.lock:
                value = self.source[key]
            # 发现字段只有 owner 写；已提交值与 journal 的活动容器不共享。
            self.values[key] = deepcopy(value)
        return self.values[key]

    def __getitem__(self, key):
        value = self._read(key)
        if isinstance(value, (dict, list, set)):
            self.dirty.add(key)
        return value

    def get(self, key, default=None):
        try:
            return self._read(key)
        except KeyError:
            return default

    def __setitem__(self, key, value):
        self.values[key] = value
        self.dirty.add(key)

    def __delitem__(self, key):
        raise TypeError('发现报告不删除其他模块字段')

    def __iter__(self):
        with self.lock:
            return iter(tuple(dict.fromkeys((*self.source, *self.values))))

    def __len__(self):
        return sum(1 for _ in self)

    def setdefault(self, key, default=None):
        try:
            value = self._read(key)
        except KeyError:
            value = self.values[key] = default
        self.dirty.add(key)
        return value

    def prepared(self):
        # 复制发生在短提交锁之外；报告快照不再引用活动的 sightings/eggs 列表。
        return {key: deepcopy(self.values[key]) for key in self.dirty}


@dataclass(frozen=True)
class _Source:
    journal: object
    frame_id: str
    captured_at: float
    observation_time: float
    route_id: str
    epoch: int
    map_id: str
    force: bool
    pose: tuple | None
    pose_error: float | None
    pose_verified: bool


class _SourceClock:
    """保持原帧 wall/perf 映射；owner 晚执行不冒充一次新采集。"""
    def __init__(self, clock, source):
        self.clock, self.source = clock, source
        self.sample = source.captured_at

    def perf_counter(self):
        self.sample = self.clock.perf_counter()
        return self.sample

    def time(self):
        return self.source.observation_time + max(0., self.sample-self.source.captured_at)


class _OwnedProvider:
    """只加领取回执，不修改 provider 的单槽和 worker-idle 条件。"""
    def __init__(self, session, provider):
        self.session, self.raw = session, provider
        self.inflight = False
        self.cached = {'ready': True, 'disabled': False, 'inflight': False}
        self.last_job = None
        self.last_timings = {}
        self.taken_at = None
        self.receipts = 0

    def refresh(self):
        self.cached = self.raw.snapshot(full=False)
        self.inflight = self.cached.get('inflight', self.inflight)

    def snapshot(self, *, full=True):
        return self.cached

    def submit(self, frame, **context):
        source = self.session._capture_source
        if source is None or not self.session._source_valid(source):
            self.session._counts['offer_revoked'] += 1
            return False
        # 基类 _offer 会读当前 epoch；这里强制使用捕获时冻结的身份，不能给旧帧补新 epoch。
        context.update(route_id=source.route_id, epoch=source.epoch,
                       observation_time=source.observation_time)
        accepted = self.raw.submit(frame, **context)
        if accepted:
            self.inflight = True
        self.refresh()
        return accepted

    def take(self, **context):
        result = self.raw.take(**context)
        self.last_job = None if result is None else result.job
        if result is not None:
            self.inflight = False
            self.last_timings = {key: value for key, value in result.timings.items() if key.startswith('aa_')}
            self.taken_at = self.session.clock.perf_counter()
            self.receipts += 1
            # processor 的 total_ms 不等于 worker 发布时刻，不能据此伪造 ready 时间。
            self.session._counts['ready_to_take_unknown'] += 1
        self.refresh()
        return result


class _PollJournal:
    def __init__(self, session, journal):
        self.session, self.journal = session, journal

    def __getattr__(self, name):
        return getattr(self.journal, name)

    @property
    def _world_marker_seen(self):
        return self.journal._world_marker_seen

    @_world_marker_seen.setter
    def _world_marker_seen(self, value):
        with self.session._cv:
            if self.session._valid_job(self.session.provider.last_job, self.journal):
                self.journal._world_marker_seen = value

    def record_eggs(self, detections, frame, **context):
        return self.session._record(self.journal, detections, frame, context)


class AATrialSession(EggTrialSession):
    """一份待处理原帧 + provider 单槽，20ms 条件等待，不依赖下一次 capture。"""
    POLL_SECONDS = .02

    def __init__(self, snapshot, provider, *, run_id, clock=time,
                 state_active=None, report_lock=None):
        if snapshot['mode'] not in (SHADOW, EGG_TRIAL):
            raise ValueError('AA 及时领取仅用于 shadow / eggtrial')
        super().__init__(snapshot, provider, run_id=run_id, clock=clock)
        self._cv = threading.Condition(threading.RLock())
        self._report_lock = report_lock if report_lock is not None else threading.RLock()
        self._state_active = state_active if state_active is not None else lambda: True
        self.provider = _OwnedProvider(self, provider)
        self._pending = self._capture_source = self._journal = None
        self._copying = self._busy = self._capture_busy = self._paused = self._flushing = False
        self._reset_request = self._flush_request = None
        self._after = self._last_source = -math.inf
        self._provider_close_thread = None
        self._provider_close_result = False
        self._close_lock = threading.Lock()
        self._diag_cache, self._event_cache = {}, ()
        self._publish_diagnostics()
        # 非 daemon；关闭失败必须显式保留会话，不能声称已经终止旧识别。
        self._owner = threading.Thread(target=self._run, name='aa-discovery-owner', daemon=False)
        self._owner.start()

    def bind_report_lock(self, lock):
        with self._cv:
            if self._busy or self._copying or self._flushing or self._pending is not None:
                raise RuntimeError('报告锁须在启动采集前或 quiesce 成功后绑定')
            self._report_lock = lock

    def _active(self):
        try:
            return bool(self._state_active())
        except Exception:
            return False

    def _source_valid(self, source, *, model=True):
        with self._cv:
            return (not self._closed and not self._paused and (not model or not self._disabled)
                    and source.epoch == self.epoch and source.route_id == self.route_id
                    and source.map_id == str(source.journal.map_id)
                    and source.captured_at > self._after and self._active()
                    and 0 <= self.clock.perf_counter()-source.captured_at <= POLICY['max_source_age'])

    def _reset_locked(self, route_id, after, reason):
        self.epoch += 1
        self.route_id = str(route_id) if route_id is not None else '__preflight__'
        self._after = max(self._after, after)
        if self._pending is not None:
            self._counts['pending_dropped'] += 1
        self._pending = None
        self._reset_request = (self.route_id, self.epoch, self._after)
        self._events.append(dict(event='reset', reason=reason, route_id=self.route_id,
                                 epoch=self.epoch, at=self.clock.perf_counter()))
        self._cv.notify_all()

    def reset(self, route_id, *, after=None, reason='context_changed'):
        with self._cv:
            if self._closed:
                return False
            self._reset_locked(route_id, self.clock.perf_counter() if after is None else after, reason)
            return True

    def capture(self, journal, frame, *, frame_id, frame_stamp, route_id,
                force=False, pose=None, pose_error=0., pose_verified=False):
        route = str(route_id) if route_id is not None else '__preflight__'
        with self._cv:
            now = self.clock.perf_counter()
            if self._closed or self._paused or not self._active():
                self._counts['admission_inactive'] += 1
                return False
            if (frame_id is None or isinstance(frame_stamp, bool)
                    or not isinstance(frame_stamp, (int, float)) or not math.isfinite(frame_stamp)
                    or not 0 <= now-frame_stamp <= POLICY['max_source_age']):
                self._counts['admission_stale_or_missing'] += 1
                return False
            if self.route_id != route:
                self._reset_locked(route, frame_stamp-.000001, 'route_changed')
            if frame_stamp <= max(self._after, self._last_source):
                self._counts['admission_old_source'] += 1
                return False
            # 旧识别尚持原帧时不再复制；模型进行中允许保留一份待处理原帧。
            if self._copying or self._capture_busy or self._pending is not None:
                self._counts['pending_dropped'] += 1
                self._counts['admission_busy'] += 1
                return False
            if not _frame_valid(frame):
                self._counts['admission_resolution'] += 1
                return False
            try:
                frozen_pose = None if pose is None else tuple(float(v) for v in pose)
                if frozen_pose is not None and (len(frozen_pose) != 2 or not all(map(math.isfinite, frozen_pose))):
                    raise ValueError('无效位姿')
                if type(pose_verified) is not bool or (pose_verified and frozen_pose is None):
                    raise ValueError('位姿缺少来源')
                if pose_error is not None and (not math.isfinite(pose_error) or pose_error < 0):
                    raise ValueError('无效位姿误差')
            except (TypeError, ValueError):
                self._counts['admission_context'] += 1
                return False
            source = _Source(journal, str(frame_id), frame_stamp, self.clock.time()-(now-frame_stamp),
                             route, self.epoch, str(journal.map_id), force, frozen_pose,
                             pose_error, pose_verified)
            self._copying = True
        try:
            image = _copy_frame(frame)
        except Exception:
            with self._cv:
                self._copying = False
                self._counts['admission_copy_failed'] += 1
                self._cv.notify_all()
            return False
        with self._cv:
            self._copying = False
            self._cv.notify_all()
            if not self._source_valid(source, model=False) or self._pending is not None:
                self._counts['pending_dropped'] += 1
                return False
            self._pending = (source, image)
            self._last_source = frame_stamp
            self._counts['admitted'] += 1
            self._cv.notify_all()
            return True

    def _offer(self, journal, frame, **context):
        source = self._capture_source
        if (source is None or not self._source_valid(source)
                or str(context.get('frame_id')) != source.frame_id
                or context.get('captured_at') != source.captured_at
                or str(context.get('run_id')) != self.run_id):
            self._counts['offer_revoked'] += 1
            return
        self._events.append(dict(event='aa_offer', frame_id=source.frame_id, epoch=source.epoch,
            source_to_offer_ms=(self.clock.perf_counter()-source.captured_at)*1000))
        context['observation_time'] = source.observation_time
        super()._offer(journal, frame, **context)

    def _valid_job(self, job, journal):
        with self._cv:
            return (not self._paused and self._active() and not self._disabled
                    and super()._valid_job(job, journal))

    def poll(self, journal):
        """兼容旧接口；外部调用只唤醒，绝不在控制线程领取或复核。"""
        if threading.current_thread() is not self._owner:
            with self._cv:
                self._cv.notify_all()
            return
        before = self.provider.receipts
        start = self.clock.perf_counter()
        super().poll(_PollJournal(self, journal))
        if self.provider.receipts != before:
            job = self.provider.last_job
            self._events.append(dict(event='aa_consume', frame_id=job.frame_id, epoch=job.epoch,
                source_to_take_ms=(self.provider.taken_at-job.captured_at)*1000,
                ready_to_take_ms=None, ready_to_take_unknown=True,
                consume_total_ms=(self.clock.perf_counter()-start)*1000,
                **self.provider.last_timings))
            self.provider.last_job = None

    def _view(self, journal):
        view = copy(journal)
        view.report = _ReportDraft(journal.report, self._report_lock)
        # 连续跟踪器、binder、pending中的record引用必须在同一deepcopy图内隔离。
        runtime = journal._shared_runtime
        with runtime.lock:
            with runtime.source_lock:
                shared = {key: value for key, value in vars(runtime).items()
                          if key not in ('lock', 'source_lock')}
                names = ('eggs', '_egg_pending_evidence', '_egg_notified_ids', '_pending',
                         '_unnotified_ids', '_track_snapshots', '_boss_suspect_hits', '_tracker')
                payload = dict(shared=shared, journal={name: getattr(journal, name) for name in names},
                               sightings={key: value for key, value in vars(journal.sightings).items() if not callable(value)}
                                   if journal.sightings is not None else None,
                               snapshots=dict(vars(journal.snapshots)))
                cloned = deepcopy(payload)
                view._transaction_base = (runtime.epoch, runtime.context, deepcopy(runtime.fixes),
                                          deepcopy(runtime.rejected_fixes),
                                          deepcopy(getattr(runtime, 'range_results', {})))
        view._shared_runtime = copy(runtime)
        vars(view._shared_runtime).update(cloned['shared'])
        view._shared_runtime.lock = threading.RLock()
        view._shared_runtime.source_lock = threading.Lock()
        vars(view).update(cloned['journal'])
        view.snapshots = copy(journal.snapshots)
        vars(view.snapshots).update(cloned['snapshots'])
        if journal.sightings is not None:
            view.sightings = copy(journal.sightings)
            vars(view.sightings).update(cloned['sightings'])
        return view

    def _commit_capture(self, journal, view, source=None):
        prepared = view.report.prepared()
        state = {key: value for key, value in vars(view).items()
                 if key not in ('report', '_clock', '_shared_runtime', '_transaction_base', '_log')}
        runtime = journal._shared_runtime
        with self._report_lock:
            with self._cv:
                with runtime.lock:
                    epoch, context, fixes, rejected_fixes, ranges = view._transaction_base
                    if (runtime.epoch != epoch or runtime.context != context or runtime.fixes != fixes
                            or runtime.rejected_fixes != rejected_fixes
                            or getattr(runtime, 'range_results', {}) != ranges
                            or (source is not None and not self._source_valid(source, model=False))):
                        self._counts['capture_revoked'] += 1
                        return False
                    with runtime.source_lock:
                        # 来源注册/定位投递可以发生在计算期间；保留后来的来源与原始测量。
                        sources, incoming = runtime.sources, runtime.incoming
                        vars(runtime).update({key: value for key, value in vars(view._shared_runtime).items()
                            if key not in ('lock', 'source_lock', 'sources', 'incoming')})
                        runtime.sources, runtime.incoming = sources, incoming
                    vars(journal).update(state)
                    journal.report.update(prepared)
                    return True

    def _apply_fused(self, journal, result, context):
        # base.poll使用代理；真正事务提交必须面向原journal。
        journal = getattr(journal, 'journal', journal)
        source_context = dict(context['fusion'])
        icon_epoch = source_context.pop('icon_epoch')
        job = result.job
        source = _Source(journal, str(job.frame_id), job.captured_at, job.observation_time,
            str(job.route_id), job.epoch, str(job.map_id), source_context['force'],
            job.pose, job.pose_error, job.pose_verified)
        if not self._valid_job(job, journal) or journal.shared_icon_epoch != icon_epoch:
            self._counts['fusion_revoked'] += 1
            return
        from .egg_trial import fusion_eggs
        view = self._view(journal)
        view._clock = _SourceClock(self.clock, source)
        notifications = []
        view._log = lambda *args, **kwargs: notifications.append((args, kwargs))
        eggs = fusion_eggs(result) if view.shared_icon_tracking_enabled else result.confirmed
        view.capture(job.image, cnn_eggs=eggs if result.status == 'complete' else (),
            trial_sink=lambda _frame, **row: self._fusion_comparison(result, row), **source_context)
        if self._commit_capture(journal, view, source):
            self._counts['fusion_captures'] += 1
            for args, kwargs in notifications:
                journal._log(*args, **kwargs)

    def _capture(self, source, image):
        if not self._source_valid(source, model=False):
            self._counts['pending_dropped'] += 1
            return
        self._journal = source.journal
        view = self._view(source.journal)
        view._clock = _SourceClock(self.clock, source)
        self._capture_source = source
        started = self.clock.perf_counter()
        notifications = []
        view._log = lambda *args, **kwargs: notifications.append((args, kwargs))
        try:
            if self._fusion_enabled(view):
                self._capture_fused(view, image, frame_id=source.frame_id,
                    frame_stamp=source.captured_at, route_id=source.route_id,
                    force=source.force, pose=source.pose, pose_error=source.pose_error,
                    pose_verified=source.pose_verified)
            else:
                def offer(frame, **context):
                    self._offer(view, frame, **context)
                view.capture(image, force=source.force, pose=source.pose, pose_error=source.pose_error,
                    pose_verified=source.pose_verified, frame_stamp=source.captured_at,
                    frame_id=source.frame_id, run_id=self.run_id, route_id=source.route_id,
                    trial_sink=offer, minimap_eggs_enabled=self.mode != EGG_TRIAL or self._disabled)
            if self._commit_capture(source.journal, view, source):
                for args, kwargs in notifications:
                    source.journal._log(*args, **kwargs)
        finally:
            self._capture_source = None
            self._events.append(dict(event='aa_capture', frame_id=source.frame_id, epoch=source.epoch,
                legacy_capture_ms=(self.clock.perf_counter()-started)*1000))

    def _record(self, journal, detections, frame, context):
        job = self.provider.last_job
        if not self._valid_job(job, journal):
            self._counts['record_revoked'] += 1
            return 0
        # 复用原 record_eggs（含 Boss 审查、来源证明及定位）；仅隔离它会修改的内存。
        view = self._view(journal)
        notifications = []
        view._log = lambda *args, **kwargs: notifications.append((args, kwargs))
        applied = view.record_eggs(detections, frame, **context)
        # 在隔离view上序列化不可变快照，避免扩大提交锁；撤销的job不能发布此结果。
        view._publish_live_snapshot()
        source = _Source(journal, str(job.frame_id), job.captured_at, job.observation_time,
            str(job.route_id), job.epoch, str(job.map_id), True, job.pose, job.pose_error, job.pose_verified)
        if not self._valid_job(job, journal) or not self._commit_capture(journal, view, source):
            self._counts['record_revoked'] += 1
            return 0
        self._events.append(dict(event='aa_record', frame_id=job.frame_id, epoch=job.epoch,
            world=bool(context.get('world')), applied=applied,
            source_to_record_ms=(self.clock.perf_counter()-job.captured_at)*1000))
        for args, kwargs in notifications:
            journal._log(*args, **kwargs)
        return applied

    def _publish_diagnostics(self):
        with self._cv:
            status = self.provider.cached
            failed = self._disabled or status.get('disabled', False)
            self._diag_cache = dict(mode=self.mode, model_ref=self.snapshot['model_ref'],
                fingerprint=self.snapshot['fingerprint'], model=self.snapshot['model_identity'],
                policy=self.snapshot['policy'], status='degraded' if failed else 'closed' if self._closed else 'active',
                reason=self._error or status.get('reason'), counts=dict(self._counts), provider=status,
                discovery_degraded=bool(failed and self.mode == EGG_TRIAL), accuracy=None,
                scope='同帧差异，不代表新增候选都正确', scheduler='aa-owner',
                paused=self._paused, pending=self._pending is not None, busy=self._busy,
                epoch=self.epoch, route_id=self.route_id, poll_interval_ms=self.POLL_SECONDS*1000)
            self._event_cache = tuple(self._events)

    def diagnostics(self, *, full=True):
        # 不取基类长锁，不调用 provider，更不等模型 close；full 历史只在明确请求时复制。
        with self._cv:
            cached, events = self._diag_cache, self._event_cache
            live = dict(counts=dict(self._counts), paused=self._paused, pending=self._pending is not None,
                        busy=self._busy, epoch=self.epoch, route_id=self.route_id)
            if self._closed:
                live['status'] = 'closed'
        result = deepcopy(cached)
        result.update(live)
        if full:
            result['events'] = deepcopy(list(events))
        return result

    def _report_summary(self):
        if self._journal is not None:
            compact = self.diagnostics(full=False)
            with self._report_lock:
                self._journal.report['perception_trial'] = compact

    def _run(self):
        while True:
            with self._cv:
                if self._closed:
                    return
                if self._flush_request is not None:
                    kind, work = 'flush', self._flush_request
                    self._flush_request = None
                elif self._paused:
                    # 暂停是稳定边界：除显式刷盘外，不再 reset/take 或更新 journal/report。
                    # 旧槽保留到 resume；恢复后先 reset 排除旧代，再领取旧槽，最后检测新帧。
                    self._cv.wait()
                    continue
                elif self._reset_request is not None:
                    kind, work = 'reset', self._reset_request
                    self._reset_request = None
                elif self.provider.inflight:
                    kind, work = 'poll', self._journal
                elif self._pending is not None:
                    kind, work = 'capture', self._pending
                    self._pending = None
                    self._capture_busy = True
                else:
                    self._cv.wait()
                    continue
                self._busy = True
            before = self.provider.receipts
            was_disabled = self._disabled
            try:
                if kind == 'reset':
                    self._offered_context.clear()
                    if self.provider.raw.reset(work[0], work[1], after=work[2]) is False:
                        self._disable('AA 工作器重置未接受')
                    self.provider.refresh()
                elif kind == 'capture':
                    self._capture(*work)
                elif kind == 'poll':
                    if self._disabled:
                        # base.poll 在 disabled 时直接返回；仍须排空旧槽，否则旧发现永远无法继续。
                        status = self.provider.cached
                        if self.provider.take(route_id=status.get('route_id', self.route_id),
                                              epoch=status.get('epoch', self.epoch)) is not None:
                            self._counts['disabled_result_dropped'] += 1
                        self.provider.last_job = None
                    else:
                        self.poll(work)
                else:
                    self._flush_owned(work)
            except Exception as exc:
                self._disable(f'AA {kind} 失败：{exc}')
            finally:
                if (kind != 'poll' or self.provider.receipts != before
                        or self._disabled != was_disabled or not self.provider.inflight):
                    self._publish_diagnostics()
                    self._report_summary()
                # 释放 owner 局部变量对完整来源帧的引用，再允许 quiesce 返回。
                with self._cv:
                    self._busy = self._capture_busy = False
                    if kind == 'flush':
                        self._flushing = False
                        work['done'].set()
                    work = None
                    self._cv.notify_all()
            with self._cv:
                if kind == 'poll' and self.provider.inflight and not self._closed and self._reset_request is None and self._flush_request is None:
                    self._cv.wait(self.POLL_SECONDS)

    def quiesce(self, timeout=.5):
        """撤销旧代并等待稳定暂停；成功后可换报告锁，模型槽留待 resume 排空。"""
        deadline = time.monotonic()+max(0., float(timeout))
        with self._cv:
            if not self._paused and not self._closed:
                self._paused = True
                self._reset_locked(self.route_id, self.clock.perf_counter(), 'quiesce')
            while self._busy or self._copying or self._flushing:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    return False
                self._cv.wait(remaining)
            return True

    def resume(self):
        with self._cv:
            if self._closed or self._flushing:
                return False
            self._paused = False
            self._cv.notify_all()
            return True

    def _request_flush(self, journal=None, directory=None, timeout=.5):
        deadline = time.monotonic()+max(0., float(timeout))
        if not self.quiesce(max(0., deadline-time.monotonic())):
            return False
        with self._cv:
            if self._closed or self._flushing:
                return False
            request = dict(journal=journal, directory=directory, deadline=deadline,
                           done=threading.Event(), result=False, cancelled=False)
            self._flushing = True
            self._flush_request = request
            self._cv.notify_all()
        request['done'].wait(max(0., deadline-time.monotonic()))
        with self._cv:
            if not request['done'].is_set():
                request['cancelled'] = True
                return False
            return request['result']

    def flush_discoveries(self, journal, timeout=.5):
        """调用即声明已松键；暂停准入，owner 串行刷盘，失败后继续保持暂停。"""
        return self._request_flush(journal=journal, timeout=timeout)

    def flush(self, directory, timeout=.5):
        if self._closed:
            # task 收尾已松键且 owner/provider 均确认停止后，允许原同步证据刷盘。
            # 不复活 owner；关闭未确认时不接触 journal 或模型。
            deadline = time.monotonic()+max(0., float(timeout))
            if self._owner.is_alive() or not self._provider_close_result:
                return False
            if not self._close_lock.acquire(timeout=max(0., deadline-time.monotonic())):
                return False
            try:
                super().flush(directory)
                return True
            finally:
                self._close_lock.release()
        return self._request_flush(directory=directory, timeout=timeout)

    def _flush_owned(self, request):
        if request['cancelled'] or time.monotonic() >= request['deadline']:
            return
        if request['journal'] is not None:
            journal = request['journal']
            view = self._view(journal)
            result = view.flush()
            self._commit_capture(journal, view)
            if (result is False or getattr(journal, '_egg_dirty', False)
                    or getattr(journal.snapshots, 'write_error', None)
                    or getattr(journal.sightings, 'write_error', None)):
                return
        if request['directory'] is not None:
            super().flush(request['directory'])
        request['result'] = True

    def close(self, timeout=.5):
        deadline = time.monotonic()+max(0., min(.5, float(timeout)))
        with self._cv:
            self._closed = self._paused = True
            if self._pending is not None:
                self._counts['pending_dropped'] += 1
            self._pending = None
            if self._flush_request is not None:
                self._flush_request['cancelled'] = True
                self._flush_request['done'].set()
                self._flush_request = None
            self._cv.notify_all()
        self._owner.join(max(0., deadline-time.monotonic()))
        if self._owner.is_alive():
            return False
        if not self._close_lock.acquire(timeout=max(0., deadline-time.monotonic())):
            return False
        try:
            if self._provider_close_result:
                return True
            closer = self._provider_close_thread
            if closer is None or not closer.is_alive():
                remaining = max(0., deadline-time.monotonic())
                if remaining <= 0:
                    return False
                def close_provider():
                    try:
                        self._provider_close_result = bool(self.provider.raw.close(timeout=remaining))
                    except Exception:
                        self._provider_close_result = False
                closer = self._provider_close_thread = threading.Thread(
                    target=close_provider, name='aa-provider-close', daemon=False)
                closer.start()
            closer.join(max(0., deadline-time.monotonic()))
            return not closer.is_alive() and self._provider_close_result
        finally:
            self._close_lock.release()


__all__ = ['AATrialSession']
