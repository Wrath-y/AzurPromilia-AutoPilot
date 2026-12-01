"""每轮发现识别试验协调；模型在独立工作器，记录始终使用原始帧上下文。"""
from __future__ import annotations

from collections import Counter, deque
from copy import deepcopy
import json
from pathlib import Path
import threading
import time

from .selection import EGG_TRIAL, POLICY


class EggTrialSession:
    def __init__(self, snapshot, provider, *, run_id, clock=time):
        self.snapshot = deepcopy(snapshot)
        self.mode = snapshot['mode']
        self.provider = provider
        self.run_id = str(run_id)
        self.clock = clock
        self.epoch = 0
        self.route_id = None
        self._lock = threading.RLock()
        self._events = deque(maxlen=POLICY['max_events'])
        self._counts = Counter()
        self._evidence = []
        self._evidence_written = set()
        self._confirmation_evidence = set()
        self._offered_context = {}
        self._disabled = self._closed = False
        self._error = None

    def reset(self, route_id, *, after=None, reason='context_changed'):
        with self._lock:
            self.epoch += 1
            self.route_id = str(route_id) if route_id is not None else '__preflight__'
            self._offered_context.clear()
            try:
                if self.provider.reset(self.route_id, self.epoch,
                        after=self.clock.perf_counter() if after is None else after) is False:
                    self._disable('试验工作器重置未接受')
            except Exception as exc:
                self._disable(f'试验工作器重置失败：{exc}')
            self._events.append(dict(event='reset', reason=reason, route_id=self.route_id,
                                     epoch=self.epoch, at=self.clock.perf_counter()))

    def _disable(self, reason):
        self._disabled = True
        self._error = str(reason)[:500]
        self._events.append(dict(event='disabled', reason=self._error, at=self.clock.perf_counter()))

    def _offer(self, journal, frame, *, frame_id, captured_at, observation_time, pose,
               pose_error, pose_verified, run_id, route_id, legacy_eggs, world_checked=False):
        if self._closed or self._disabled or frame_id is None or captured_at is None:
            self._counts['missing_source_or_unavailable'] += 1
            return
        centers = tuple(tuple(float(v) for v in (egg[0] if isinstance(egg, (tuple, list))
                         else egg.center)) for egg in legacy_eggs)
        accepted = self.provider.submit(frame, frame_id=str(frame_id), captured_at=captured_at,
            route_id=self.route_id, map_id=str(journal.map_id), epoch=self.epoch,
            pose=pose, pose_error=pose_error, pose_verified=pose_verified,
            observation_time=observation_time, legacy_eggs=centers,
            units_per_meter=journal.units, radius_m=journal.radius_m)
        if accepted:
            self._counts['submitted'] += 1
            self._offered_context = {str(frame_id): dict(world_checked=world_checked)}
        else:
            self._counts['not_submitted'] += 1
        status = self.provider.snapshot(full=False)
        if status.get('disabled'):
            self._disable(status.get('reason') or '模型工作器不可用')

    def _fusion_enabled(self, journal):
        return self.mode == EGG_TRIAL and (journal.shared_icon_tracking_enabled or journal.site_binding_enabled)

    def _capture_fused(self, journal, frame, *, frame_id, frame_stamp, route_id,
                       force=False, pose=None, pose_error=0., pose_verified=False):
        """先收模型再让同一原帧只经过一次规则/共享跟踪；失败显式降级规则。"""
        source = dict(force=force, pose=pose, pose_error=pose_error, pose_verified=pose_verified,
            frame_stamp=frame_stamp, frame_id=str(frame_id), run_id=self.run_id,
            route_id=self.route_id, icon_epoch=journal.shared_icon_epoch)
        try:
            self._offer(journal, frame, frame_id=frame_id, captured_at=frame_stamp,
                observation_time=self.clock.time()-max(0., self.clock.perf_counter()-frame_stamp),
                pose=pose, pose_error=pose_error, pose_verified=pose_verified,
                run_id=self.run_id, route_id=route_id, legacy_eggs=())
        except Exception as exc:
            self._disable(f'CNN 提交失败，降级规则识别：{exc}')
        context = self._offered_context.get(str(frame_id))
        if context is not None:
            from .egg_trial import _copy_frame
            context['fusion'] = source
            context['epoch'] = self.epoch
            context['image'] = frame if not frame.flags.writeable else _copy_frame(frame)
            return
        # 不可用/忙/推理拒绝不变成导航异常，也不把未加载模型标成启用。
        source.pop('icon_epoch')
        journal.capture(frame, **source)
        self._counts['fusion_rules_only'] += 1

    @staticmethod
    def _fusion_comparison(result, context):
        from .egg_trial import _comparison
        centers = tuple(tuple(egg[0] if isinstance(egg, (tuple, list)) else egg.center)
                        for egg in context['legacy_eggs'])
        # 规则运行后才有同帧旧候选；不能把提交时空列表当作“模型新增”。
        result.comparison.update(_comparison(centers, result.candidates,
            POLICY['association_radius_px'], complete=result.status == 'complete'))

    def _apply_fused(self, journal, result, context):
        source = dict(context['fusion'])
        icon_epoch = source.pop('icon_epoch')
        if not self._valid_job(result.job, journal) or journal.shared_icon_epoch != icon_epoch:
            self._counts['fusion_revoked'] += 1
            return
        from .egg_trial import fusion_eggs
        eggs = fusion_eggs(result) if journal.shared_icon_tracking_enabled else result.confirmed
        journal.capture(result.job.image, cnn_eggs=eggs if result.status == 'complete' else (),
                        trial_sink=lambda _frame, **row: self._fusion_comparison(result, row), **source)
        self._counts['fusion_captures'] += 1
        if result.status != 'complete':
            self._counts['fusion_rules_only'] += 1

    def capture(self, journal, frame, *, frame_id, frame_stamp, route_id,
                force=False, pose=None, pose_error=0., pose_verified=False):
        with self._lock:
            route = str(route_id) if route_id is not None else '__preflight__'
            if self.route_id != route:
                self.reset(route, after=frame_stamp-.000001 if frame_stamp is not None else None,
                           reason='route_changed')
            self.poll(journal)
            if self._fusion_enabled(journal):
                self._capture_fused(journal, frame, frame_id=frame_id, frame_stamp=frame_stamp,
                    route_id=route_id, force=force, pose=pose, pose_error=pose_error,
                    pose_verified=pose_verified)
                self.poll(journal)
                journal.report['perception_trial'] = self.diagnostics(full=False)
                return
            def offer(image, **context):
                try:
                    self._offer(journal, image, **context)
                except Exception as exc:
                    self._disable(f'提交试验识别失败：{exc}')
            # 特殊奇波和世界来源仍以当前原帧按旧规则处理；试用只禁旧小地图蛋写入。
            journal.capture(frame, force=force, pose=pose, pose_error=pose_error,
                pose_verified=pose_verified, frame_stamp=frame_stamp, frame_id=frame_id,
                run_id=self.run_id, route_id=route_id, trial_sink=offer,
                minimap_eggs_enabled=self.mode != EGG_TRIAL or self._disabled)
            self.poll(journal)
            journal.report['perception_trial'] = self.diagnostics(full=False)

    def _valid_job(self, job, journal):
        try:
            return (not self._closed and str(job.run_id) == self.run_id and str(job.route_id) == self.route_id
                    and str(job.map_id) == str(journal.map_id) and job.epoch == self.epoch
                    and 0 <= self.clock.perf_counter()-job.captured_at <= POLICY['max_source_age'])
        except (TypeError, ValueError, AttributeError):
            return False

    def _fallback_fused(self, journal):
        from types import SimpleNamespace
        from .egg_trial import TrialResult
        for identity, context in tuple(self._offered_context.items()):
            if 'fusion' not in context:
                continue
            source = context['fusion']
            job = SimpleNamespace(image=context['image'], frame_id=identity,
                captured_at=source['frame_stamp'], observation_time=self.clock.time()-max(0.,
                self.clock.perf_counter()-source['frame_stamp']), run_id=self.run_id,
                route_id=source['route_id'], map_id=str(journal.map_id), epoch=context['epoch'],
                pose=source['pose'], pose_error=source['pose_error'], pose_verified=source['pose_verified'])
            self._offered_context.pop(identity, None)
            self._apply_fused(journal, TrialResult(job, status='error', reason='model_unavailable'), context)
            self._counts['fusion_rules_only'] += 1

    def poll(self, journal):
        if self._closed or self._disabled or self.route_id is None:
            return
        try:
            result = self.provider.take(route_id=self.route_id, epoch=self.epoch)
            if result is None:
                status = self.provider.snapshot(full=False)
                if status.get('disabled'):
                    self._fallback_fused(journal)
                    self._disable(status.get('reason') or '试验模型不可用')
                elif not status.get('inflight', True):
                    self._fallback_fused(journal)
                return
            job = result.job
            if not self._valid_job(job, journal):
                self._offered_context.pop(str(job.frame_id), None)
                self._counts['stale_or_wrong_context'] += 1
                return
            context = self._offered_context.pop(str(job.frame_id), {})
            # 单槽工作器可能丢弃旧结果；只保留当前一个提交上下文。
            self._offered_context = {key: value for key, value in self._offered_context.items()
                                     if key == str(job.frame_id)}
            self._counts['consumed'] += 1
            if 'fusion' in context:
                self._apply_fused(journal, result, context)
            comparison = deepcopy(result.comparison)
            row = dict(event='comparison', frame_id=job.frame_id, captured_at=job.captured_at,
                observation_time=job.observation_time, route_id=job.route_id, map_id=job.map_id, epoch=job.epoch,
                status=result.status, reason=result.reason, comparison=comparison,
                candidates=deepcopy(list(result.candidates)), confirmed=len(result.confirmed),
                timings=deepcopy(result.timings))
            for key in ('both', 'old_only', 'new_only'):
                self._counts[key] += len(comparison.get(key, ()))
            self._counts['model_confirmed_observations'] += len(result.confirmed)
            if result.status != 'complete':
                self._counts['incomplete'] += 1
                if result.status == 'error':
                    self._disable(result.reason or '试验识别失败')
            elif self.mode == EGG_TRIAL and 'fusion' not in context:
                if not self._valid_job(job, journal):
                    self._counts['stale_before_record'] += 1
                    return
                if result.confirmed:
                    applied = journal.record_eggs(result.confirmed, job.image, pose=job.pose,
                        pose_error=job.pose_error, pose_verified=job.pose_verified,
                        timestamp=job.observation_time, capture_timestamp=job.captured_at,
                        run_id=job.run_id, route_id=job.route_id)
                    self._counts['applied_confirmed'] += applied
                # 旧方法未触发世界复核时，可在新候选的同一源帧上补独立世界蛋来源。
                has_new = any(candidate.get('accepted') for candidate in result.candidates)
                now = self.clock.perf_counter()
                if (has_new and not context.get('world_checked')
                        and now-journal._world_marker_seen > 1.
                        and 0 <= now-job.captured_at <= POLICY['max_source_age']):
                    from src.image.minimap_special_icon import detect_egg_world
                    world = detect_egg_world(job.image, world_visible=True)
                    journal._world_marker_seen = now
                    if world and self._valid_job(job, journal):
                        journal.record_eggs(world, job.image, world=True, pose=job.pose,
                            pose_error=job.pose_error, pose_verified=False,
                            timestamp=job.observation_time, capture_timestamp=job.captured_at,
                            run_id=job.run_id, route_id=job.route_id)
            confirmed_tracks = {(str(job.route_id), job.epoch,
                egg.model_evidence.get('temporal', {}).get('track_id')) for egg in result.confirmed}
            first_confirmation = bool(confirmed_tracks-self._confirmation_evidence)
            difference = bool(comparison.get('old_only') or comparison.get('new_only'))
            limit = POLICY['max_evidence_images']
            keep_image = first_confirmation or (difference and len(self._evidence) < max(0, limit-4))
            if result.status == 'complete' and keep_image and len(self._evidence) < limit:
                name = f'difference-{len(self._evidence)+1:03d}.png'
                self._evidence.append((name, job.image[13:233,34:254].copy()))
                self._confirmation_evidence.update(confirmed_tracks)
                row.update(evidence=name, evidence_kind='confirmation' if first_confirmation else 'difference',
                           evidence_crop=[34, 13, 220, 220])
            self._events.append(row)
        except Exception as exc:
            # 增强异常不能变为导航异常；模型状态明确降级后允许规则继续。
            self._fallback_fused(journal)
            self._disable(f'领取试验识别失败：{exc}')

    def diagnostics(self, *, full=True):
        with self._lock:
            try:
                status = self.provider.snapshot(full=full)
            except Exception as exc:
                self._disable(f'读取试验工作器状态失败：{exc}')
                status = {'disabled': True, 'reason': self._error}
            failed = self._disabled or status.get('disabled', False)
            result = dict(mode=self.mode, model_ref=self.snapshot['model_ref'],
                          fingerprint=self.snapshot['fingerprint'], model=self.snapshot['model_identity'],
                          policy=self.snapshot['policy'], status='degraded' if failed else 'closed' if self._closed else 'active',
                          reason=self._error or status.get('reason'), counts=dict(self._counts),
                          provider=status, discovery_degraded=bool(failed and self.mode == EGG_TRIAL),
                          accuracy=None, scope='同帧差异，不代表新增候选都正确')
            if full:
                result['events'] = deepcopy(list(self._events))
            return result

    def flush(self, directory):
        """调用方已松键才调用；有界ROI证据和摘要写本run专属目录。"""
        with self._lock:
            import cv2
            from src.image.detection_assets import write_image
            directory = Path(directory)/'perception_trial'
            directory.mkdir(parents=True, exist_ok=True)
            for name, image in self._evidence:
                if name in self._evidence_written:
                    continue
                path = directory/name
                if path.exists():
                    raise FileExistsError('试验截图已存在，拒绝覆盖')
                if not write_image(path, image):
                    raise OSError('无法写入试验差异截图')
                self._evidence_written.add(name)
            temporary = directory/'summary.tmp'
            temporary.write_text(json.dumps(self.diagnostics(), ensure_ascii=False, indent=2, allow_nan=False),encoding='utf-8')
            temporary.replace(directory/'summary.json')

    def close(self, timeout=.5):
        timeout = max(0., min(.5, float(timeout)))
        deadline = time.monotonic()+timeout
        self._closed = True  # 先撤销提交/落报资格，再等待已占用的协调锁。
        if not self._lock.acquire(timeout=timeout):
            return False
        try:
            self._offered_context.clear()
            try:
                return self.provider.close(timeout=min(timeout, max(0., deadline-time.monotonic())))
            except Exception as exc:
                self._disable(f'关闭试验工作器失败：{exc}')
                return False
        finally:
            self._lock.release()
