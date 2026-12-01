"""AA owner 的来源、及时领取与生命周期合同；只用假工作器/临时目录。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.map.discovery_journal import DiscoveryJournal
from src.perception.aa_session import AATrialSession
from src.perception.egg_trial import EggTrialProvider, TrialResult
from src.perception.selection import EGG_TRIAL, SHADOW, POLICY
from src.perception.trial_session import EggTrialSession
from test_trial_session import Clock, DeferredProvider as BaseProvider, model_observation, snapshot


class DeferredProvider(BaseProvider):
    """真实线程由 session 创建；模型结果由测试显式发布，take 受 idle 约束。"""
    def __init__(self, clock):
        super().__init__(clock)
        self.lock = threading.RLock()
        self.submitted = threading.Event()
        self.taken = threading.Event()
        self.polled = threading.Event()
        self.idle = True
        self.calls = []
        self.taken_real = self.published_real = None
        self.route_id = self.epoch = None

    def reset(self, route_id, epoch, after=None):
        with self.lock:
            self.route_id, self.epoch = route_id, epoch
            self.calls.append(('reset', threading.get_ident()))
            return super().reset(route_id, epoch, after)

    def submit(self, frame, **context):
        with self.lock:
            self.calls.append(('submit', threading.get_ident()))
            accepted = super().submit(frame, **context)
            if accepted:
                self.idle = False
                self.submitted.set()
            return accepted

    def publish(self, result, *, idle=True):
        with self.lock:
            self.result = result
            self.idle = idle
            self.published_real = time.perf_counter()

    def take(self, *, route_id, epoch, now=None):
        with self.lock:
            self.calls.append(('take', threading.get_ident()))
            self.polled.set()
            if not self.idle or (route_id, epoch) != (self.route_id, self.epoch):
                return None
            result = super().take(route_id=route_id, epoch=epoch, now=now)
            if result is not None:
                self.taken_real = time.perf_counter()
                self.taken.set()
            return result

    def snapshot(self, *, full=True):
        with self.lock:
            return dict(super().snapshot(full=full), inflight=self.job is not None)


class ManualWorker:
    """模拟 callback 已返回数据但 LatestWorker 尚未发布 idle 的窄窗口。"""
    def __init__(self, name):
        self.idle = True
        self.result = None
        self.fn = self.args = None
        self.stopped = False

    def submit(self, fn, *args):
        self.idle, self.fn, self.args = False, fn, args
        return True

    def compute(self):
        self.result = self.fn(*self.args)
        self.fn = self.args = None

    def take(self):
        result, self.result = self.result, None
        return result

    def stop(self, timeout=.5):
        self.stopped = True
        return self.idle


class AASessionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.root = Path(temporary.name)
        self.addCleanup(temporary.cleanup)
        self.clock = Clock()
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        self.frame[40:50, 80:90] = [20, 70, 120]
        self.detectors = {}
        for name, value in (('detect_special_minimap', []), ('detect_egg_minimap', []),
                            ('detect_world_marker', []), ('detect_egg_world', []),
                            ('can_exclude_special_minimap', False)):
            item = patch(f'src.image.minimap_special_icon.{name}', return_value=value)
            self.detectors[name] = item.start()
            self.addCleanup(item.stop)
        self.active = True
        self.sessions = []
        self.releases = []
        self.addCleanup(self.cleanup_sessions)
        self.journal = self.journal_for('aa')
        self.provider = DeferredProvider(self.clock)
        self.session = self.new_session(self.provider)

    def cleanup_sessions(self):
        for event in self.releases:
            event.set()
        for session in self.sessions:
            for _ in range(3):
                if session.close(.5):
                    break
            self.assertFalse(session._owner.is_alive())

    def journal_for(self, name):
        store = SimpleNamespace(path=self.root/name/'special_icons/sightings.json',
            records=[], candidates=[], observe=Mock(return_value=[]), flush=Mock(return_value=True))
        return DiscoveryJournal(detector=SimpleNamespace(detect=Mock(return_value=[])),
            sightings=store, egg_path=self.root/name/'eggs.json', map_id='map-a',
            units_per_meter=1., radius_m=60., report={'run_id': 'run-test'},
            log=Mock(), ocr=Mock(return_value=[]), show_count=Mock(), clock=self.clock, boss_sites=[])

    def new_session(self, provider, *, mode=EGG_TRIAL, **options):
        session = AATrialSession(snapshot(mode), provider, run_id='run-test', clock=self.clock,
                                 state_active=lambda: self.active, **options)
        self.sessions.append(session)
        return session

    def capture(self, *, session=None, journal=None, frame_id='source', frame_stamp=None,
                route_id='route-a', pose=(10., 20.), pose_error=1., pose_verified=True):
        return (session or self.session).capture(journal or self.journal, self.frame,
            frame_id=frame_id, frame_stamp=self.clock.now if frame_stamp is None else frame_stamp,
            route_id=route_id, force=True, pose=pose, pose_error=pose_error, pose_verified=pose_verified)

    def result(self, provider=None, *, confirmed=True, accepted=False, job=None, comparison=None):
        job = job if job is not None else (provider or self.provider).job
        return TrialResult(job, candidates=({'accepted': accepted},),
            confirmed=(model_observation(job),) if confirmed else (),
            comparison=comparison or dict(complete=True, both=(), old_only=(), new_only=()),
            timings={'total_ms': 3., 'complete': True, 'aa_compute_to_take_ms': 4.})

    def settled(self, session=None, predicate=lambda: True, timeout=1.):
        session = session or self.session
        deadline = time.monotonic()+timeout
        with session._cv:
            while session._busy or not predicate():
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    self.fail(f'owner 未按期完成：{session.diagnostics()}')
                session._cv.wait(min(.02, remaining))

    def block(self, detector='detect_special_minimap', result=()):
        entered, release = threading.Event(), threading.Event()
        self.releases.append(release)
        def detect(*args, **kwargs):
            entered.set()
            if not release.wait(2.):
                raise AssertionError('阻塞检测未获释放')
            return list(result)
        self.detectors[detector].side_effect = detect
        return entered, release

    def test_capture_is_fast_and_only_owner_runs_detection_offer_take(self):
        entered, release = self.block()
        started = time.perf_counter()
        self.assertTrue(self.capture())
        self.assertLess(time.perf_counter()-started, .1)
        self.assertTrue(entered.wait(.5))
        self.assertEqual(self.provider.submissions, [])
        self.session.poll(self.journal)
        self.assertFalse(any(kind == 'take' for kind, _ in self.provider.calls))
        release.set()
        self.assertTrue(self.provider.submitted.wait(.5))
        self.provider.publish(self.result())
        self.assertTrue(self.provider.taken.wait(.5))
        self.settled(predicate=lambda: len(self.journal.eggs) == 1)
        self.assertEqual({thread for _, thread in self.provider.calls}, {self.session._owner.ident})
        self.assertNotIn(self.session._owner.ident, (threading.get_ident(), None))
        self.assertEqual(list(self.root.rglob('*')), [])

    def test_result_consumed_without_next_capture_and_base_waits_until_polled(self):
        baseline_journal = self.journal_for('baseline')
        old_provider = DeferredProvider(self.clock)
        old = EggTrialSession(snapshot(), old_provider, run_id='run-test', clock=self.clock)
        old.capture(baseline_journal, self.frame, frame_id='old', frame_stamp=100.,
                    route_id='route-a', force=True)
        old_provider.publish(self.result(old_provider))
        self.assertFalse(old_provider.taken.is_set())
        self.clock.now += .8
        old.poll(baseline_journal)
        self.assertEqual(baseline_journal.eggs, [])
        self.assertEqual(old.diagnostics()['counts']['stale_or_wrong_context'], 1)
        self.assertTrue(old.close())

        # 用已完成条件通知测领取路径；20ms 是配置周期，Windows 调度不承诺硬实时。
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        self.settled()
        with self.session._cv:
            self.provider.publish(self.result())
            self.session._cv.notify_all()
        self.assertTrue(self.provider.taken.wait(.5))
        self.settled(predicate=lambda: len(self.journal.eggs) == 1)
        elapsed = (self.provider.taken_real-self.provider.published_real)*1000
        self.assertLess(elapsed, 20., f'受控事件发布→领取 {elapsed:.3f}ms')
        event = next(row for row in self.session.diagnostics()['events'] if row['event'] == 'aa_consume')
        self.assertTrue(event['ready_to_take_unknown'])
        self.assertIsNone(event['ready_to_take_ms'])
        self.assertEqual(event['aa_compute_to_take_ms'], 4.)
        self.assertEqual(self.session.POLL_SECONDS, .02)

    def test_model_record_publishes_detached_snapshot_without_next_capture_or_io(self):
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        self.settled()
        before = self.journal.live_snapshot
        self.assertIsNotNone(before)
        self.assertEqual(before.eggs, ())
        published_on = []
        publish = DiscoveryJournal._publish_live_snapshot
        def observed_publish(journal):
            published_on.append(threading.get_ident())
            return publish(journal)
        with patch.object(DiscoveryJournal, '_publish_live_snapshot', observed_publish), \
                patch.object(DiscoveryJournal, 'flush', side_effect=AssertionError('不能新增刷盘')):
            self.provider.publish(self.result())
            self.assertTrue(self.provider.taken.wait(.5))
            self.settled(predicate=lambda: len(self.journal.eggs) == 1)
        current = self.journal.live_snapshot
        self.assertIsNot(current, before)
        self.assertEqual((current.run_id, current.route_id, current.map_id), ('run-test', 'route-a', 'map-a'))
        self.assertEqual(current.eggs_total, 1)
        self.assertEqual(current.eggs[0][0], 0)
        encoded = current.eggs[0][1]
        decoded = json.loads(encoded)
        self.assertEqual(decoded['id'], self.journal.eggs[0]['id'])
        self.assertEqual(self.journal.report['live_discovery_snapshot']['eggs'], 1)
        self.assertEqual(before.eggs, ())
        self.journal.eggs[0]['snapshot_test_mutation'] = True
        self.assertEqual(current.eggs[0][1], encoded)
        self.assertNotIn('snapshot_test_mutation', json.loads(encoded))
        with self.assertRaises(FrozenInstanceError):
            current.eggs_total = 9
        self.assertTrue(published_on)
        self.assertEqual(set(published_on), {self.session._owner.ident})
        self.assertEqual(self.detectors['detect_special_minimap'].call_count, 1)
        self.assertEqual(list(self.root.rglob('*')), [])

    def test_real_provider_waits_for_worker_idle_and_no_next_legacy_until_consumed(self):
        processor = SimpleNamespace(ready=True, policy=dict(POLICY),
            _diag=SimpleNamespace(note=Mock()),
            snapshot=lambda full=True: {'ready': True, 'disabled': False, 'reason': None},
            process=lambda job: TrialResult(job, comparison={'both': (), 'old_only': (), 'new_only': ()}),
            close=lambda: True)
        workers = []
        def factory(name):
            worker = ManualWorker(name)
            workers.append(worker)
            return worker
        provider = EggTrialProvider(processor, run_id='run-test', clock=self.clock, worker_factory=factory)
        session = self.new_session(provider)
        self.assertTrue(self.capture(session=session))
        self.settled(session, lambda: bool(workers) and provider._inflight is not None)
        workers[0].compute()
        self.clock.now += .4
        self.assertTrue(self.capture(session=session, frame_id='next'))
        session.poll(self.journal)
        self.settled(session)
        self.assertIsNotNone(provider._inflight)
        self.assertEqual(self.detectors['detect_special_minimap'].call_count, 1)
        workers[0].idle = True
        session.poll(self.journal)
        self.settled(session, lambda: self.detectors['detect_special_minimap'].call_count == 2)
        workers[0].compute()
        workers[0].idle = True
        session.poll(self.journal)
        self.settled(session, lambda: provider._inflight is None)

    def test_busy_capacity_stale_and_reset_rejected_before_copy(self):
        entered, release = self.block()
        self.assertTrue(self.capture())
        self.assertTrue(entered.wait(.5))
        with patch('src.perception.aa_session._copy_frame', side_effect=AssertionError('不应复制')):
            self.assertFalse(self.capture(frame_id='busy', frame_stamp=100.1))
            self.assertFalse(self.capture(frame_id='stale', frame_stamp=99.))
        release.set()
        self.assertTrue(self.provider.submitted.wait(.5))
        self.settled()
        self.clock.now += .1
        self.assertTrue(self.capture(frame_id='pending'))
        with patch('src.perception.aa_session._copy_frame', side_effect=AssertionError('满槽不复制')):
            self.clock.now += .1
            self.assertFalse(self.capture(frame_id='overflow'))
        with self.session._cv:
            source, frozen = self.session._pending
            self.assertEqual(source.frame_id, 'pending')
            with self.assertRaises(ValueError):
                frozen.setflags(write=True)
        self.session.reset('route-b', after=100.2)
        self.assertIsNone(self.session._pending)
        with patch('src.perception.aa_session._copy_frame', side_effect=AssertionError('旧源不复制')):
            self.assertFalse(self.capture(frame_id='pending', frame_stamp=100.1, route_id='route-b'))
        self.assertGreaterEqual(self.session.diagnostics()['counts']['pending_dropped'], 2)

    def test_source_bytes_pose_and_wall_mapping_survive_owner_delay(self):
        entered, release = self.block()
        pose = [10., 20.]
        self.assertTrue(self.capture(pose=pose))
        self.assertTrue(entered.wait(.5))
        self.frame.fill(255)
        pose[:] = [900., 901.]
        self.clock.now += .3
        release.set()
        self.assertTrue(self.provider.submitted.wait(.5))
        self.assertEqual(self.provider.job.observation_time, 1700000100.)
        self.assertEqual(self.provider.job.captured_at, 100.)
        self.assertEqual(self.provider.job.pose, (10., 20.))
        np.testing.assert_array_equal(self.provider.job.image[45, 85], [20, 70, 120])
        with self.assertRaises(ValueError):
            self.provider.job.image.setflags(write=True)
        self.provider.publish(self.result())
        self.assertTrue(self.provider.taken.wait(.5))
        self.settled(predicate=lambda: len(self.journal.eggs) == 1)
        record = self.journal.eggs[0]
        self.assertEqual(record['timestamp'], 1700000100.)
        self.assertEqual(record['capture_timestamp'], 100.)
        self.assertEqual(record['player_pose'], (10., 20.))
        events = self.session.diagnostics()['events']
        self.assertTrue(any(row.get('source_to_offer_ms', 0) >= 299 for row in events))
        self.assertTrue(any(row.get('legacy_capture_ms', 0) >= 299 for row in events))
        self.assertTrue(any(row.get('source_to_record_ms', 0) >= 299 for row in events))

    def test_reset_immediately_revokes_old_offer_and_later_source_is_not_relabelled(self):
        entered, release = self.block()
        self.assertTrue(self.capture())
        self.assertTrue(entered.wait(.5))
        epoch = self.session.epoch
        started = time.perf_counter()
        self.session.reset('route-b', after=100., reason='pause')
        self.assertLess(time.perf_counter()-started, .05)
        self.assertEqual(self.session.epoch, epoch+1)
        release.set()
        self.settled(predicate=lambda: self.session._counts['offer_revoked'] == 1)
        self.assertEqual(self.provider.submissions, [])
        self.assertFalse(self.capture(frame_id='source', route_id='route-b', frame_stamp=100.))
        self.clock.now += .1
        self.assertTrue(self.capture(frame_id='new', route_id='route-b'))
        self.assertTrue(self.provider.submitted.wait(.5))
        self.assertEqual(self.provider.job.epoch, epoch+1)
        self.assertEqual(self.provider.job.frame_id, 'new')

    def test_reset_drains_old_result_slot_before_accepting_pending_new_epoch(self):
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        old = self.result()
        self.session.reset('route-b', after=100.)
        self.clock.now += .1
        self.assertTrue(self.capture(frame_id='new', route_id='route-b'))
        self.provider.publish(old)
        self.assertTrue(self.provider.taken.wait(.5))
        self.settled(predicate=lambda: len(self.provider.submissions) == 2)
        self.assertEqual(self.journal.eggs, [])
        self.assertEqual(self.provider.job.frame_id, 'new')
        self.assertEqual(self.provider.job.epoch, self.session.epoch)

    def test_pause_or_cancel_rejects_late_result_and_pause_can_resume(self):
        for pause in (False, True):
            with self.subTest(pause=pause):
                self.active = True
                journal = self.journal_for(str(pause))
                provider = DeferredProvider(self.clock)
                session = self.new_session(provider)
                self.assertTrue(self.capture(session=session, journal=journal))
                self.assertTrue(provider.submitted.wait(.5))
                result = self.result(provider)
                if pause:
                    self.assertTrue(session.quiesce(.5))
                else:
                    self.active = False
                provider.publish(result)
                if pause:
                    # 强暂停保留旧槽，恢复后先 reset，再排空；暂停期间不调用 take。
                    self.assertFalse(provider.taken.is_set())
                    self.assertTrue(session.resume())
                self.assertTrue(provider.taken.wait(.5))
                self.settled(session, lambda: not session.provider.inflight)
                self.assertEqual(journal.eggs, [])
                self.assertTrue(session.resume())
                self.assertTrue(session.close())

    def test_quiesce_parks_reset_take_and_report_until_resume_then_drains_before_capture(self):
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        old_result = self.result()
        parked = threading.Event()
        original_wait = self.session._cv.wait
        def observed_wait(timeout=None):
            if threading.current_thread() is self.session._owner and timeout is None:
                parked.set()
            return original_wait(timeout)
        with patch.object(self.session._cv, 'wait', side_effect=observed_wait), \
                patch.object(self.session, '_report_summary', wraps=self.session._report_summary) as report:
            with self.session._cv:
                self.assertTrue(self.session.quiesce(.5))
                self.session.reset('route-b', after=100., reason='paused-route-change')
                calls = list(self.provider.calls)
                saved_report = deepcopy(self.journal.report)
                report.reset_mock()
                parked.clear()
                self.provider.publish(old_result)
                self.session._cv.notify_all()
            # 等 owner 实际再次进入条件等待，避免只检查尚未获调度的一瞬间。
            self.assertTrue(parked.wait(.5))
            self.assertEqual(self.provider.calls, calls)
            self.assertFalse(self.provider.taken.is_set())
            self.assertEqual(self.journal.report, saved_report)
            report.assert_not_called()
            self.assertFalse(self.session._busy)
            self.session.bind_report_lock(threading.RLock())
            self.assertTrue(self.session.quiesce(.1))
            self.clock.now += .1
            with self.session._cv:
                self.assertTrue(self.session.resume())
                self.assertTrue(self.capture(frame_id='resumed-source', route_id='route-b'))
            self.assertTrue(self.provider.taken.wait(.5))
            self.settled(predicate=lambda: len(self.provider.submissions) == 2)
        resumed_calls = [kind for kind, _ in self.provider.calls[len(calls):]]
        self.assertEqual(resumed_calls[:3], ['reset', 'take', 'submit'])
        self.assertEqual(self.provider.job.frame_id, 'resumed-source')
        self.assertEqual(self.provider.job.epoch, self.session.epoch)
        self.assertEqual(self.journal.eggs, [])
        self.assertEqual(self.detectors['detect_special_minimap'].call_count, 2)

    def test_queued_flush_blocks_quiesce_and_lock_rebind_until_owner_finishes(self):
        self.assertTrue(self.session.quiesce(.5))
        original_notify = self.session._cv.notify_all
        checked = []
        def queued_notify():
            if (threading.current_thread() is not self.session._owner
                    and self.session._flush_request is not None):
                # 请求已入队、owner 尚未拿到 cv 的真实窗口，不借 busy 假装队列已执行。
                self.assertFalse(self.session._busy)
                checked.append(self.session.quiesce(0.))
                with self.assertRaises(RuntimeError):
                    self.session.bind_report_lock(threading.RLock())
            return original_notify()
        with patch.object(self.session._cv, 'notify_all', side_effect=queued_notify):
            self.assertTrue(self.session.flush_discoveries(self.journal, .5))
        self.assertEqual(checked, [False])
        self.assertTrue(self.session.quiesce(.1))
        self.session.bind_report_lock(threading.RLock())
        self.assertEqual(self.provider.resets, [])
        self.assertTrue(self.session.resume())
        self.settled(predicate=lambda: len(self.provider.resets) == 1)

    def test_final_commit_rechecks_cancel_and_source_age_after_record_preparation(self):
        original = DiscoveryJournal._publish_live_snapshot
        entered, release = threading.Event(), threading.Event()
        self.releases.append(release)
        def slow_publish(journal):
            original(journal)
            entered.set()
            self.assertTrue(release.wait(2.))
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        self.settled()
        before = self.journal.live_snapshot
        summary = deepcopy(self.journal.report['live_discovery_snapshot'])
        with patch.object(DiscoveryJournal, '_publish_live_snapshot', slow_publish):
            self.provider.publish(self.result())
            self.assertTrue(entered.wait(.5))
            self.assertTrue(self.session._report_lock.acquire(timeout=.02))
            self.session._report_lock.release()
            self.assertEqual(self.journal.eggs, [])
            self.assertIs(self.journal.live_snapshot, before)
            self.session.reset('route-a', reason='cancel')
            self.clock.now += .8
            release.set()
            self.settled(predicate=lambda: self.session._counts['record_revoked'] == 1)
        self.assertEqual(self.journal.eggs, [])
        self.assertIs(self.journal.live_snapshot, before)
        self.assertEqual(before.eggs, ())
        self.assertEqual(self.journal.report['live_discovery_snapshot'], summary)
        self.journal._log.assert_not_called()

    def test_freshness_rechecked_after_comparison_and_world_detection(self):
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        clock = self.clock
        class SlowComparison(dict):
            def __deepcopy__(self, memo):
                clock.now += .2
                return deepcopy(dict(self), memo)
        self.clock.now = 100.6
        self.provider.publish(self.result(comparison=SlowComparison(complete=True, both=(), old_only=(), new_only=())))
        self.assertTrue(self.provider.taken.wait(.5))
        self.settled(predicate=lambda: not self.session.provider.inflight)
        self.assertEqual(self.journal.eggs, [])
        self.assertEqual(self.session._counts['stale_before_record'], 1)
        self.clock.now += .1
        self.provider.submitted.clear()
        self.provider.taken.clear()
        self.assertTrue(self.capture(frame_id='world'))
        self.assertTrue(self.provider.submitted.wait(.5))
        def world(*args, **kwargs):
            self.clock.now += .8
            return [((800., 500.), 90., 40.)]
        self.detectors['detect_egg_world'].side_effect = world
        self.provider.publish(self.result(confirmed=False, accepted=True))
        self.assertTrue(self.provider.taken.wait(.5))
        self.settled(predicate=lambda: not self.session.provider.inflight)
        self.assertEqual(self.journal.eggs, [])

    def test_world_and_no_pose_do_not_invent_coordinates(self):
        self.assertTrue(self.capture(pose=None, pose_error=None, pose_verified=False))
        self.assertTrue(self.provider.submitted.wait(.5))
        self.detectors['detect_egg_world'].return_value = [((800., 500.), 90., 40.)]
        self.provider.publish(self.result(accepted=True))
        self.assertTrue(self.provider.taken.wait(.5))
        self.settled(predicate=lambda: len(self.journal.eggs) == 2)
        for record in self.journal.eggs:
            self.assertIsNone(record['coordinate_anchor'])
            self.assertIsNone(record['world_estimate'])
            self.assertIsNone(record['player_pose'])
            self.assertFalse(record['player_pose_verified'])
        self.assertEqual({record['source'] for record in self.journal.eggs}, {'minimap', 'world_marker'})

    def test_shadow_legacy_records_equal_base_and_model_does_not_apply(self):
        provider = DeferredProvider(self.clock)
        session = self.new_session(provider, mode=SHADOW)
        self.detectors['detect_egg_minimap'].return_value = [((164.5, 123.), 80., 50.)]
        baseline = self.journal_for('base-shadow')
        baseline.capture(self.frame, force=True, pose=(10., 20.), pose_error=1.,
            pose_verified=True, frame_stamp=100., run_id='run-test', route_id='route-a')
        self.assertTrue(self.capture(session=session))
        self.assertTrue(provider.submitted.wait(.5))
        provider.publish(self.result(provider))
        self.assertTrue(provider.taken.wait(.5))
        self.settled(session, lambda: not session.provider.inflight)
        self.assertEqual(self.journal.eggs, baseline.eggs)
        self.assertEqual(session._counts['applied_confirmed'], 0)

    def test_report_lock_is_free_during_capture_and_world_recheck_and_draft_is_detached(self):
        lock = threading.RLock()
        self.session.bind_report_lock(lock)
        class CannotCopy:
            def __deepcopy__(self, memo):
                raise AssertionError('不能复制整份巨大报告')
        self.journal.report['unrelated'] = CannotCopy()
        entered, release = self.block()
        self.assertTrue(self.capture())
        self.assertTrue(entered.wait(.5))
        self.assertTrue(lock.acquire(timeout=.02))
        try:
            self.assertNotIn('recognition_timing', self.journal.report)
            self.journal.report['control_tick'] = 12
        finally:
            lock.release()
        release.set()
        self.assertTrue(self.provider.submitted.wait(.5))
        self.settled()
        first_timing = self.journal.report['recognition_timing']
        entered, release = self.block('detect_egg_world', [((800., 500.), 90., 40.)])
        self.provider.publish(self.result(confirmed=False, accepted=True))
        self.assertTrue(entered.wait(.5))
        self.assertTrue(lock.acquire(timeout=.02))
        lock.release()
        release.set()
        self.settled(predicate=lambda: not self.session.provider.inflight)
        self.clock.now += .4
        self.provider.submitted.clear()
        self.assertTrue(self.capture(frame_id='second'))
        self.assertTrue(self.provider.submitted.wait(.5))
        self.settled()
        self.assertEqual(first_timing['frames'], 1)
        self.assertEqual(self.journal.report['recognition_timing']['frames'], 2)
        self.assertEqual(self.journal.report['control_tick'], 12)

    def test_quiesce_flush_timeout_no_early_disk_and_resume(self):
        entered, release = self.block()
        self.assertTrue(self.capture())
        self.assertTrue(entered.wait(.5))
        self.assertFalse(self.session.flush_discoveries(self.journal, timeout=.02))
        self.assertEqual(list(self.root.rglob('*')), [])
        self.journal.sightings.flush.assert_not_called()
        self.assertFalse(self.capture(frame_id='paused'))
        release.set()
        self.settled()
        self.assertTrue(self.session.flush_discoveries(self.journal, timeout=.5))
        self.assertTrue(self.session.flush(self.root/'summary', timeout=.5))
        self.assertTrue((self.root/'summary/perception_trial/summary.json').is_file())
        self.assertTrue(self.session.diagnostics()['paused'])
        self.assertTrue(self.session.resume())
        self.clock.now += .1
        self.assertTrue(self.capture(frame_id='resumed'))
        self.assertTrue(self.provider.submitted.wait(.5))

    def test_in_progress_flush_cannot_resume_or_overlap_and_timeout_is_explicit(self):
        entered, release = threading.Event(), threading.Event()
        self.releases.append(release)
        caller_threads = []
        def flush(journal):
            caller_threads.append(threading.get_ident())
            entered.set()
            self.assertTrue(release.wait(2.))
        with patch.object(DiscoveryJournal, 'flush', flush):
            self.assertFalse(self.session.flush_discoveries(self.journal, .02))
            self.assertTrue(entered.is_set())
            self.assertFalse(self.session.resume())
            self.assertFalse(self.capture())
            self.assertFalse(self.session.flush(self.root/'later', .02))
            self.assertFalse((self.root/'later').exists())
            release.set()
            self.settled()
        self.assertEqual(caller_threads, [self.session._owner.ident])
        self.assertTrue(self.session.resume())

    def test_close_budget_busy_owner_and_slow_provider_close_diagnostics_never_block(self):
        entered, release = self.block()
        self.assertTrue(self.capture())
        self.assertTrue(entered.wait(.5))
        started = time.perf_counter()
        self.assertFalse(self.session.close(.02))
        self.assertLess(time.perf_counter()-started, .15)
        self.assertEqual(self.provider.close_calls, [])
        started = time.perf_counter()
        self.assertEqual(self.session.diagnostics(full=False)['status'], 'closed')
        self.assertLess(time.perf_counter()-started, .05)
        release.set()
        self.assertTrue(self.session.close(.5))
        self.assertEqual(self.provider.submissions, [])

        close_entered, close_release = threading.Event(), threading.Event()
        self.releases.append(close_release)
        provider = DeferredProvider(self.clock)
        def slow_close(timeout=.5):
            close_entered.set()
            self.assertTrue(close_release.wait(2.))
            return True
        provider.close = slow_close
        session = self.new_session(provider)
        started = time.perf_counter()
        self.assertFalse(session.close(.03))
        self.assertLess(time.perf_counter()-started, .15)
        self.assertTrue(close_entered.is_set())
        before = len(provider.snapshot_calls)
        session.diagnostics()
        self.assertEqual(len(provider.snapshot_calls), before)
        close_release.set()
        self.assertTrue(session.close(.5))

    def test_diagnostics_compact_and_bounded_without_provider_polling(self):
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        self.settled()
        with self.session._cv:
            for _ in range(300):
                self.session._reset_locked('route-a', self.clock.now, 'test')
            self.session._publish_diagnostics()
            before = len(self.provider.snapshot_calls)
            for _ in range(10):
                compact = self.session.diagnostics(full=False)
                self.assertNotIn('events', compact)
                self.assertNotIn('events', compact['provider'].get('diagnostics', {}))
            self.assertEqual(len(self.provider.snapshot_calls), before)
        self.assertLessEqual(len(self.session.diagnostics()['events']), 256)
        self.assertEqual(POLICY['max_source_age'], .75)
        self.assertEqual(POLICY['max_events'], 256)

    def test_disabled_drains_model_slot_preserves_special_and_keeps_world_detection_paused(self):
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        old = self.result()
        self.settled()
        self.provider.disabled = True
        self.provider.reason = 'fake_inference_failed'
        self.session.poll(self.journal)
        self.settled(predicate=lambda: self.session._disabled)
        self.clock.now += .1
        self.detectors['detect_special_minimap'].return_value = [
            SimpleNamespace(center=(104.5, 123.), mode='clear', edge_clamped=False)]
        self.detectors['detect_egg_minimap'].return_value = [((194.5, 123.), 80., 50.)]
        self.detectors['detect_world_marker'].return_value = [object()]
        self.detectors['detect_egg_world'].return_value = [((800., 500.), 90., 40.)]
        self.assertTrue(self.capture(frame_id='legacy-after-failure'))
        self.assertEqual(self.detectors['detect_special_minimap'].call_count, 1)
        self.provider.publish(old)
        self.assertTrue(self.provider.taken.wait(.5))
        self.settled(predicate=lambda: self.detectors['detect_special_minimap'].call_count == 2)
        self.assertEqual(self.session._counts['disabled_result_dropped'], 1)
        self.assertFalse(self.session.provider.inflight)
        self.assertEqual(len(self.provider.submissions), 1)
        self.assertEqual(len(self.journal.eggs), 1)
        self.assertFalse(self.journal.report.get('world_marker_confirmed', False))
        self.detectors['detect_world_marker'].assert_not_called()
        self.detectors['detect_egg_world'].assert_not_called()
        self.assertEqual(self.journal.sightings.observe.call_count, 1)
        self.assertTrue(self.session.diagnostics()['discovery_degraded'])
        self.assertEqual(list(self.root.rglob('*')), [])

    def test_successful_close_allows_final_evidence_flush_but_busy_close_does_not(self):
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        self.provider.publish(self.result())
        self.assertTrue(self.provider.taken.wait(.5))
        self.settled(predicate=lambda: len(self.session._evidence) == 1)
        self.assertTrue(self.session.close(.5))
        self.assertTrue(self.session.flush(self.root/'closed-summary', .5))
        directory = self.root/'closed-summary/perception_trial'
        self.assertTrue((directory/'summary.json').is_file())
        self.assertEqual(len(list(directory.glob('*.png'))), 1)
        self.assertFalse(self.session._owner.is_alive())
        provider = DeferredProvider(self.clock)
        provider.close_results = [False, True]
        session = self.new_session(provider)
        self.assertFalse(session.close(.5))
        self.assertFalse(session.flush(self.root/'unconfirmed-summary', .5))
        self.assertFalse((self.root/'unconfirmed-summary').exists())
        self.assertTrue(session.close(.5))

    def test_shared_fusion_has_one_owner_capture_per_source_and_independent_votes(self):
        self.journal.configure_shared_icon_tracking(True, variant='multitracked')
        self.detectors['detect_egg_minimap'].return_value = [((164.5, 123.), 80., 50.)]
        for index in range(2):
            self.provider.submitted.clear()
            self.provider.taken.clear()
            self.assertTrue(self.capture(frame_id=f'shared-{index}'))
            self.assertTrue(self.provider.submitted.wait(.5))
            self.settled()
            self.assertEqual(self.detectors['detect_egg_minimap'].call_count, index)
            self.provider.publish(self.result())
            self.assertTrue(self.provider.taken.wait(.5))
            self.settled(predicate=lambda: self.session._counts['fusion_captures'] == index+1)
            self.assertEqual(self.detectors['detect_egg_minimap'].call_count, index+1)
            self.assertEqual(len(self.journal.eggs), int(index > 0))
            self.clock.now += .4

    def test_transaction_clones_tracker_binder_and_rejects_epoch_changed_during_capture(self):
        self.journal.configure_shared_icon_tracking(True, variant='multitracked')
        self.journal._shared_runtime.tracker = SimpleNamespace(reset=Mock())
        self.journal._shared_runtime.binder = SimpleNamespace(rows=[], reset=Mock())
        view = self.session._view(self.journal)
        self.assertIsNot(view._shared_runtime, self.journal._shared_runtime)
        self.assertIsNot(view._shared_runtime.tracker, self.journal._shared_runtime.tracker)
        view._shared_runtime.binder.rows.append('private')
        self.assertEqual(self.journal._shared_runtime.binder.rows, [])
        self.journal.reset_shared_icon_tracking('test')
        view.eggs.append({'id': 'revoked'})
        self.assertFalse(self.session._commit_capture(self.journal, view))
        self.assertEqual(self.journal.eggs, [])

    def test_transaction_preserves_late_world_range_results_without_overwriting(self):
        from collections import OrderedDict
        self.journal._shared_runtime.range_results = OrderedDict()
        view = self.session._view(self.journal)
        self.journal._shared_runtime.range_results[100.] = ('immutable-reading',)
        self.assertFalse(self.session._commit_capture(self.journal, view))
        self.assertEqual(self.journal._shared_runtime.range_results[100.], ('immutable-reading',))

    def test_shared_capture_transaction_revoked_if_route_resets_while_rules_running(self):
        self.journal.configure_shared_icon_tracking(True, variant='multitracked')
        entered, release = self.block('detect_egg_minimap', [((164.5, 123.), 80., 50.)])
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        self.provider.publish(self.result())
        self.assertTrue(entered.wait(.5))
        self.session.reset('route-b', after=self.clock.now, reason='test-reset')
        release.set()
        self.settled(predicate=lambda: not self.session.provider.inflight)
        self.assertIsNone(self.journal._shared_runtime.tracker)
        self.assertEqual(self.journal.eggs, [])
        self.assertNotIn('recognition_timing', self.journal.report)
        self.assertGreaterEqual(self.session._counts['capture_revoked'], 1)

    def test_shared_provider_loses_result_without_leaving_fusion_pending_forever(self):
        self.journal.configure_shared_icon_tracking(True, variant='multitracked')
        self.detectors['detect_egg_minimap'].return_value = [((164.5, 123.), 80., 50.)]
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        with self.provider.lock:
            self.provider.job = None
            self.provider.idle = True
        self.session.poll(self.journal)
        self.settled(predicate=lambda: not self.session.provider.inflight)
        self.assertFalse(self.session._offered_context)
        self.assertEqual(self.detectors['detect_egg_minimap'].call_count, 1)
        self.clock.now += .4
        self.provider.submitted.clear()
        self.assertTrue(self.capture(frame_id='next'))
        self.assertTrue(self.provider.submitted.wait(.5))

    def test_wrong_context_and_existing_mode_are_rejected(self):
        with self.assertRaises(ValueError):
            AATrialSession(snapshot('existing'), self.provider, run_id='run-test')
        self.assertTrue(self.capture())
        self.assertTrue(self.provider.submitted.wait(.5))
        result = self.result(job=replace(self.provider.job, map_id='other-map'))
        self.provider.publish(result)
        self.assertTrue(self.provider.taken.wait(.5))
        self.settled(predicate=lambda: not self.session.provider.inflight)
        self.assertEqual(self.journal.eggs, [])
        self.assertEqual(self.session._counts['stale_or_wrong_context'], 1)


if __name__ == '__main__':
    unittest.main()
