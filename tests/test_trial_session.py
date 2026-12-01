"""试验协调器接线合同：真实 journal 方法、合成帧、临时目录和假工作器。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.map.discovery_journal import DiscoveryJournal
from src.map.special_kibo_sightings import observe_egg_sightings
from src.perception.egg_trial import EggObservation, TrialJob, TrialResult, METHODS
from src.perception.selection import EGG_TRIAL, SHADOW, POLICY
from src.perception.trial_session import EggTrialSession


class Clock:
    def __init__(self):
        self.now = 100.

    def perf_counter(self):
        return self.now

    def time(self):
        return 1700000000. + self.now


def snapshot(mode=EGG_TRIAL):
    return dict(mode=mode, model_ref='fake-egg', fingerprint='fake-fingerprint',
                model_path='unused-manifest.json', model_identity=dict(model_id='fake-egg',
                manifest_sha256='a'*64), policy=dict(POLICY))


class DeferredProvider:
    """只接受调用方帧；不导入模型，不启动线程，也不做截图。"""
    def __init__(self, clock):
        self.clock = clock
        self.job = self.result = None
        self.submissions = []
        self.resets = []
        self.disabled = self.closed = False
        self.reason = None
        self.close_results = [True]
        self.close_calls = []
        self.snapshot_calls = []
        self.reset_error = self.submit_error = self.take_error = None

    def reset(self, route_id, epoch, after=None):
        if self.reset_error:
            raise self.reset_error
        self.resets.append((route_id, epoch, after))
        return True

    def submit(self, frame, **kwargs):
        if self.submit_error:
            raise self.submit_error
        if self.closed or self.disabled or self.job is not None:
            return False
        source = deepcopy(kwargs)
        source['pose'] = None if source['pose'] is None else tuple(source['pose'])
        source['legacy_eggs'] = tuple(tuple(center) for center in source['legacy_eggs'])
        self.submissions.append(source)
        image = np.frombuffer(frame.tobytes(), np.uint8).reshape(frame.shape)
        self.job = TrialJob(image=image, run_id='run-test', original_size=(1920, 1080),
                            submitted_at=self.clock.now, **source)
        return True

    def take(self, *, route_id, epoch, now=None):
        if self.take_error:
            raise self.take_error
        # 刻意不替协调器过滤，验证消费端自己的最后一道来源/鲜度防线。
        result, self.result = self.result, None
        if result is not None:
            self.job = None
        return result

    def snapshot(self, *, full=True):
        self.snapshot_calls.append(full)
        diagnostics = {'counts': {}}
        if full:
            diagnostics['events'] = [{'event': 'fake_provider_event'}]
        return dict(ready=not self.disabled and not self.closed, disabled=self.disabled,
                    reason=self.reason, closed=self.closed, policy=dict(POLICY),
                    manifest_sha256='a'*64, diagnostics=diagnostics)

    def close(self, timeout=.5):
        self.closed = True
        self.close_calls.append(timeout)
        return self.close_results.pop(0) if len(self.close_results) > 1 else self.close_results[0]


def model_observation(job, center=(164.5, 123.)):
    history = [dict(frame_id=f'{job.frame_id}-previous', captured_at=job.captured_at-.4,
                    center=center, pose=job.pose, pose_error=job.pose_error,
                    shell_witness=True, pose_verified=job.pose_verified, edge_clamped=False, score=.96),
               dict(frame_id=job.frame_id, captured_at=job.captured_at, center=center,
                    pose=job.pose, pose_error=job.pose_error, pose_verified=job.pose_verified,
                    shell_witness=True, edge_clamped=False, score=.96)]
    evidence = dict(method_version=METHODS['processor'], methods=dict(METHODS),
                    manifest_sha256='a'*64, model_identity=dict(model_id='fake-egg', manifest_sha256='a'*64),
                    policy=dict(POLICY), score_type='softmax_uncalibrated', score=.96, margin=.94,
                    scores=dict(egg=.96, other_icon=.02, background=.02),
                    source=dict(frame_id=job.frame_id, captured_at=job.captured_at,
                                observation_time=job.observation_time, run_id=job.run_id,
                                route_id=job.route_id, map_id=job.map_id, epoch=job.epoch,
                                clock_domain='perf_counter', pose=job.pose, pose_error=job.pose_error,
                                pose_verified=job.pose_verified),
                    temporal=dict(track_id=1, unique_frames=2, window_seconds=3., history=history,
                                  shell_witness_frame_ids=[hit['frame_id'] for hit in history]))
    return EggObservation(center, False, .96, evidence)


class TrialSessionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.clock = Clock()
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        self.frame[40:50, 80:90] = [20, 70, 120]
        self.patches = {}
        for name, value in (('detect_special_minimap', []), ('detect_egg_minimap', []),
                            ('detect_world_marker', []), ('detect_egg_world', []),
                            ('can_exclude_special_minimap', False)):
            item = patch(f'src.image.minimap_special_icon.{name}', return_value=value)
            self.patches[name] = item.start()
            self.addCleanup(item.stop)
        self.journal = self.new_journal('trial')
        self.provider = DeferredProvider(self.clock)
        self.session = EggTrialSession(snapshot(), self.provider, run_id='run-test', clock=self.clock)

    def new_journal(self, name):
        sightings = SimpleNamespace(path=self.root/name/'special_icons/sightings.json',
                                    records=[], candidates=[], observe=Mock(return_value=[]),
                                    flush=Mock(return_value=True))
        journal = DiscoveryJournal(detector=SimpleNamespace(detect=Mock(return_value=[])),
            sightings=sightings, egg_path=self.root/name/'eggs.json', map_id='map-a',
            units_per_meter=1., radius_m=60., report={'run_id': 'run-test'},
            log=Mock(), ocr=Mock(return_value=[]), show_count=Mock(), clock=self.clock, boss_sites=[])
        return journal

    def capture(self, *, frame_id='frame-source', pose=(10., 20.), pose_error=1.,
                pose_verified=True, frame_stamp=None, force=True):
        self.session.capture(self.journal, self.frame, frame_id=frame_id,
            frame_stamp=self.clock.now if frame_stamp is None else frame_stamp,
            route_id='route-a', force=force, pose=pose, pose_error=pose_error,
            pose_verified=pose_verified)

    def publish(self, *, job=None, confirmed=True, comparison=None, status='complete', reason=None):
        job = self.provider.job if job is None else job
        candidates = (dict(center=(164.5, 123.), accepted=True, model_positive=True,
                           nms_kept=True, temporal_status='confirmed' if confirmed else 'pending'),)
        if comparison is None:
            comparison = dict(new_source='model_raw_nms', complete=status == 'complete',
                              both=(), old_only=(), new_only=((164.5, 123.),))
        self.provider.result = TrialResult(job=job, candidates=candidates,
            confirmed=(model_observation(job),) if confirmed else (), comparison=comparison,
            timings={'complete': status == 'complete', 'total_ms': 3.}, status=status, reason=reason)
        return self.provider.result

    def test_shadow_preserves_legacy_records_specials_and_paused_world_without_formal_new(self):
        baseline = self.new_journal('baseline')
        self.session = EggTrialSession(snapshot(SHADOW), self.provider, run_id='run-test', clock=self.clock)
        special = SimpleNamespace(center=(104.5, 123.), mode='clear', edge_clamped=False)
        self.patches['detect_special_minimap'].return_value = [special]
        self.patches['detect_egg_minimap'].return_value = [((164.5, 123.), 80., 50.)]
        self.patches['detect_world_marker'].return_value = [object()]
        self.patches['detect_egg_world'].return_value = [((800., 500.), 90., 40.)]
        baseline.capture(self.frame, force=True, pose=(10., 20.), pose_error=1.,
                         pose_verified=True, frame_stamp=100., run_id='run-test', route_id='route-a')
        self.capture()
        self.publish()
        self.session.poll(self.journal)
        self.assertEqual(self.journal.eggs, baseline.eggs)
        self.assertEqual(self.journal._log.call_args_list, baseline._log.call_args_list)
        self.assertEqual(len(self.journal.eggs), 1)
        self.assertEqual([record['source'] for record in self.journal.eggs], ['minimap'])
        self.assertTrue(all('recognition' not in egg for egg in self.journal.eggs))
        self.assertEqual(self.journal.report['candidate_tracks'], baseline.report['candidate_tracks'])
        self.assertFalse(self.journal.report.get('world_marker_confirmed', False))
        self.assertFalse(baseline.report.get('world_marker_confirmed', False))
        self.assertEqual(self.journal.sightings.observe.call_count, baseline.sightings.observe.call_count)
        self.patches['detect_world_marker'].assert_not_called()
        self.patches['detect_egg_world'].assert_not_called()
        self.assertEqual(self.session.diagnostics()['counts'].get('applied_confirmed', 0), 0)
        self.assertEqual(list(self.root.rglob('*')), [])

    def test_trial_does_not_record_old_minimap_and_applies_confirmed_original_pose_and_image(self):
        self.patches['detect_egg_minimap'].return_value = [((194.5, 123.), 80., 50.)]
        pose = [10., 20.]
        self.capture(pose=pose)
        self.assertEqual(self.journal.eggs, [])
        self.assertEqual(self.provider.submissions[0]['legacy_eggs'], ((194.5, 123.),))
        source = self.provider.job
        self.publish()
        pose[:] = [900., 901.]
        self.frame.fill(255)
        self.clock.now += .4
        self.session.poll(self.journal)
        self.assertEqual(len(self.journal.eggs), 1)
        record = self.journal.eggs[0]
        self.assertEqual(record['source'], 'minimap')
        self.assertEqual(record['player_pose'], (10., 20.))
        self.assertEqual(record['capture_timestamp'], 100.)
        self.assertEqual(record['timestamp'], source.observation_time)
        self.assertEqual(record['recognition']['source']['frame_id'], 'frame-source')
        self.assertTrue(record['model_temporal_confirmed'])
        self.assertTrue(record['coordinate_anchor']['player_pose_verified'])
        np.testing.assert_array_equal(self.journal._egg_pending_evidence[0][1], source.image)
        self.assertEqual(self.patches['detect_egg_world'].call_count, 1)
        self.clock.now += .4
        self.capture(frame_id='unknown-error', pose=(400., 500.), pose_error=None)
        self.publish()
        self.session.poll(self.journal)
        unknown = self.journal.eggs[-1]
        self.assertIsNone(unknown['player_pose_uncertainty_units'])
        self.assertIsNone(unknown['coordinate_anchor'])
        self.assertTrue(unknown['model_temporal_confirmed'])

    def test_model_only_world_check_uses_source_image_once_and_never_locates_world_marker(self):
        self.capture()
        source = self.provider.job
        self.publish(confirmed=False)
        self.frame.fill(240)
        self.patches['detect_egg_world'].return_value = [((800., 500.), 90., 40.)]
        self.clock.now += .3
        self.session.poll(self.journal)
        self.session.poll(self.journal)
        self.patches['detect_egg_world'].assert_called_once()
        self.assertIs(self.patches['detect_egg_world'].call_args.args[0], source.image)
        self.assertEqual(len(self.journal.eggs), 1)
        record = self.journal.eggs[0]
        self.assertEqual(record['source'], 'world_marker')
        self.assertIsNone(record['coordinate_anchor'])
        self.assertIsNone(record['world_estimate'])
        self.assertEqual(record['capture_timestamp'], source.captured_at)
        self.assertEqual(record['player_pose'], source.pose)
        self.assertFalse(record['player_pose_verified'])
        self.assertNotIn('recognition', record)

    def test_delayed_result_from_reset_route_run_or_map_is_rejected(self):
        for changes in (dict(route_id='old-route'), dict(epoch=0), dict(run_id='old-run'), dict(map_id='old-map')):
            with self.subTest(changes=changes):
                self.journal = self.new_journal('guard')
                self.provider = DeferredProvider(self.clock)
                self.session = EggTrialSession(snapshot(), self.provider, run_id='run-test', clock=self.clock)
                self.capture()
                old = replace(self.provider.job, **changes)
                self.publish(job=old)
                self.session.poll(self.journal)
                self.assertEqual(self.journal.eggs, [])
        self.provider = DeferredProvider(self.clock)
        self.session = EggTrialSession(snapshot(), self.provider, run_id='run-test', clock=self.clock)
        self.capture(frame_id='before-reset')
        old = self.provider.job
        self.session.reset('route-b', after=100., reason='pause')
        self.publish(job=old)
        self.session.poll(self.journal)
        self.assertEqual(self.journal.eggs, [])
        self.assertEqual(self.session.epoch, 2)

    def test_source_age_is_checked_at_formal_apply_after_comparison_work(self):
        self.capture()
        clock = self.clock
        class SlowComparison(dict):
            def __deepcopy__(self, memo):
                clock.now += .2
                return deepcopy(dict(self), memo)
        self.publish(comparison=SlowComparison(new_source='model_raw_nms', complete=True,
                                              both=(), old_only=(), new_only=()))
        self.clock.now = 100.6
        self.session.poll(self.journal)
        self.assertEqual(self.journal.eggs, [])
        self.assertEqual(self.session.diagnostics()['counts'].get('applied_confirmed', 0), 0)

    def test_source_age_is_rechecked_after_sameframe_world_detection(self):
        self.capture()
        self.publish(confirmed=False)
        def slow_world(*args, **kwargs):
            self.clock.now += .2
            return [((800., 500.), 90., 40.)]
        self.patches['detect_egg_world'].side_effect = slow_world
        self.clock.now = 100.6
        self.session.poll(self.journal)
        self.patches['detect_egg_world'].assert_called_once()
        self.assertEqual(self.journal.eggs, [])

    def test_unavailable_trial_explicitly_degrades_to_rules_without_world_detection(self):
        self.provider.disabled, self.provider.reason = True, 'fake_inference_failed'
        self.patches['detect_special_minimap'].return_value = [
            SimpleNamespace(center=(104.5, 123.), mode='clear', edge_clamped=False)]
        self.patches['detect_egg_minimap'].return_value = [((164.5, 123.), 80., 50.)]
        self.patches['detect_egg_world'].return_value = [((800., 500.), 90., 40.)]
        self.capture()
        self.assertEqual(len(self.journal.eggs), 1)
        self.assertEqual(self.journal.sightings.observe.call_count, 1)
        self.patches['detect_world_marker'].assert_not_called()
        self.patches['detect_egg_world'].assert_not_called()
        self.assertEqual(self.provider.submissions, [])
        diagnostic = self.session.diagnostics()
        self.assertEqual(diagnostic['status'], 'degraded')
        self.assertTrue(diagnostic['discovery_degraded'])
        self.assertIn('fake_inference_failed', diagnostic['reason'])

    def test_reset_submit_and_take_exceptions_latch_without_escaping_capture(self):
        for failure in ('reset_error', 'submit_error', 'take_error'):
            with self.subTest(failure=failure):
                journal = self.new_journal('failure-'+failure)
                provider = DeferredProvider(self.clock)
                setattr(provider, failure, RuntimeError('primary-'+failure))
                session = EggTrialSession(snapshot(), provider, run_id='run-test', clock=self.clock)
                session.capture(journal, self.frame, frame_id='source', frame_stamp=100.,
                                route_id='route-a', force=True)
                self.assertEqual(session.diagnostics()['status'], 'degraded')
                self.assertIn('primary-'+failure, session.diagnostics()['reason'])
                self.assertEqual(journal.eggs, [])

    def test_closed_busy_session_rejects_pending_formal_result_and_can_retry_close(self):
        self.capture()
        self.publish()
        self.provider.close_results = [False, True]
        self.assertFalse(self.session.close(timeout=.01))
        self.session.poll(self.journal)
        self.assertEqual(self.journal.eggs, [])
        self.assertTrue(self.session.close(timeout=.5))
        self.assertEqual(len(self.provider.close_calls), 2)
        self.assertTrue(0. <= self.provider.close_calls[0] <= .01)
        self.assertTrue(0. <= self.provider.close_calls[1] <= .5)
        self.assertIn(self.session.diagnostics()['status'], ('closed', 'unavailable'))
        provider = DeferredProvider(self.clock)
        session = EggTrialSession(snapshot(), provider, run_id='run-test', clock=self.clock)
        acquired, release, finished = threading.Event(), threading.Event(), threading.Event()
        observed = []
        def hold_session_lock():
            with session._lock:
                acquired.set()
                release.wait(2.)
        def close_session():
            try:
                observed.append(session.close(timeout=.01))
            finally:
                finished.set()
        holder = threading.Thread(target=hold_session_lock, daemon=True)
        closer = threading.Thread(target=close_session, daemon=True)
        holder.start()
        try:
            self.assertTrue(acquired.wait(.5))
            closer.start()
            self.assertTrue(finished.wait(.5), 'close 的锁准入也必须服从关闭预算')
            self.assertEqual(observed, [False])
        finally:
            release.set()
            holder.join(.5)
            if closer.ident is not None:
                closer.join(.5)
        self.assertTrue(session.close(timeout=.5))

    def test_missing_source_and_journal_cadence_cannot_invent_new_model_frames(self):
        self.session.capture(self.journal, self.frame, frame_id=None, frame_stamp=100., route_id='route-a')
        self.assertEqual(self.provider.submissions, [])
        self.capture(frame_id='suppressed', force=False)
        self.assertEqual(self.provider.submissions, [])
        self.clock.now += .4
        self.capture(frame_id='valid', force=False)
        self.assertEqual(len(self.provider.submissions), 1)
        self.assertEqual(self.provider.job.captured_at, 100.4)

    def test_model_proof_rejects_context_mismatch_duplicate_time_and_expired_votes(self):
        self.capture()
        job = self.provider.job
        good = model_observation(job)
        original = deepcopy(good.model_evidence)
        variants = []
        for key, value in (('captured_at', 99.), ('run_id', 'other'), ('route_id', 'other'),
                           ('map_id', 'other'), ('observation_time', job.observation_time-1.),
                           ('pose', [999., 999.]), ('pose_error', 2.), ('pose_verified', False)):
            proof = deepcopy(original)
            proof['source'][key] = value
            variants.append((key, proof))
        for name, stamp in (('duplicate_time', 100.), ('expired_vote', 96.9)):
            proof = deepcopy(original)
            proof['temporal']['history'][0]['captured_at'] = stamp
            variants.append((name, proof))
        proof = deepcopy(original)
        proof['temporal']['history'][-1]['frame_id'] = 'unrelated-latest'
        variants.append(('last_frame_mismatch', proof))
        for name, change in (
                ('missing_shell', lambda proof: proof['temporal'].update(shell_witness_frame_ids=[])),
                ('unrelated_shell', lambda proof: proof['temporal'].update(shell_witness_frame_ids=['not-in-history'])),
                ('invented_shell', lambda proof: [hit.update(shell_witness=False) for hit in proof['temporal']['history']])):
            proof = deepcopy(original)
            change(proof)
            variants.append((name, proof))
        for name, proof in variants:
            with self.subTest(name=name):
                records = []
                observe_egg_sightings(records, [replace(good, model_evidence=proof)], job.image,
                    units_per_meter=1., radius_m=60., pose=job.pose, pose_error=job.pose_error,
                    pose_verified=job.pose_verified, timestamp=job.observation_time,
                    capture_timestamp=job.captured_at, run_id=job.run_id, route_id=job.route_id, map_id=job.map_id)
                self.assertEqual(records, [])
        self.journal.record_eggs([good], job.image, pose=job.pose, pose_error=job.pose_error,
            pose_verified=job.pose_verified, timestamp=job.observation_time,
            capture_timestamp=job.captured_at, run_id=job.run_id, route_id=job.route_id)
        self.assertEqual(len(self.journal.eggs), 1)
        self.assertTrue(self.journal.eggs[0]['model_temporal_confirmed'])

    def test_compact_summary_omits_both_event_histories_without_mutating_full_diagnostics(self):
        self.capture()
        self.assertTrue(self.provider.snapshot_calls)
        self.assertTrue(all(full is False for full in self.provider.snapshot_calls))
        report = self.journal.report['perception_trial']
        self.assertNotIn('events', report)
        self.assertNotIn('events', report['provider']['diagnostics'])
        before = self.session.diagnostics()
        self.assertTrue(self.provider.snapshot_calls[-1])
        self.assertTrue(before['events'])
        self.assertTrue(before['provider']['diagnostics']['events'])
        compact = self.session.diagnostics(full=False)
        self.assertFalse(self.provider.snapshot_calls[-1])
        self.assertNotIn('events', compact)
        self.assertNotIn('events', compact['provider']['diagnostics'])
        self.assertEqual(compact['counts'], before['counts'])
        self.assertEqual(compact['model'], before['model'])
        self.assertEqual(compact['policy'], before['policy'])
        after = self.session.diagnostics()
        self.assertEqual(after['events'], before['events'])
        self.assertEqual(after['provider']['diagnostics']['events'], before['provider']['diagnostics']['events'])

    def test_confirmation_without_difference_saves_first_track_image_once(self):
        self.session = EggTrialSession(snapshot(SHADOW), self.provider, run_id='run-test', clock=self.clock)
        equal = dict(complete=True, both=((164.5, 123.),), old_only=(), new_only=())
        for index in range(2):
            self.capture(frame_id=f'confirmed-{index}')
            self.publish(comparison=equal)
            self.session.poll(self.journal)
            self.clock.now += .4
        self.assertEqual(len(self.session._evidence), 1)
        rows = [row for row in self.session.diagnostics()['events'] if row['event'] == 'comparison']
        self.assertEqual(rows[0]['map_id'], 'map-a')
        self.assertEqual(rows[0]['evidence_kind'], 'confirmation')
        self.assertNotIn('evidence', rows[1])
        self.assertEqual(self.journal.eggs, [])

    def test_difference_budget_reserves_images_for_new_confirmed_tracks(self):
        self.session = EggTrialSession(snapshot(SHADOW), self.provider, run_id='run-test', clock=self.clock)
        for index in range(8):
            self.capture(frame_id=f'difference-{index}')
            self.publish(confirmed=False)
            self.session.poll(self.journal)
            self.clock.now += .4
        equal = dict(complete=True, both=((164.5, 123.),), old_only=(), new_only=())
        for index in range(6):
            self.capture(frame_id=f'new-track-{index}')
            result = self.publish(comparison=equal)
            result.confirmed[0].model_evidence['temporal']['track_id'] = index+10
            self.session.poll(self.journal)
            self.clock.now += .4
        self.assertEqual(len(self.session._evidence), 12)
        self.assertEqual(len(self.session._confirmation_evidence), 4)
        self.assertEqual(self.session.diagnostics()['counts']['model_confirmed_observations'], 6)
        self.assertEqual(self.session.diagnostics()['status'], 'active')

    def test_model_confirmation_obeys_shared_boss_filter_and_applied_count(self):
        self.journal.boss_sites = [dict(name='合成Boss', x=10.+20.*60./84.8, y=20., kind='minor')]
        for index, shell in enumerate((False, True)):
            self.capture(frame_id=f'boss-{index}')
            result = self.publish()
            proof = result.confirmed[0].model_evidence
            if not shell:
                # 旧版本证明没有白壳票；同样必须进入共用Boss审查。
                proof['method_version'] = 'egg-trial-processor-v1'
                proof['temporal']['shell_witness_frame_ids'] = []
                for hit in proof['temporal']['history']:
                    hit['shell_witness'] = False
            with patch('src.image.minimap_special_icon.classify_minimap_candidate', return_value='unknown'), \
                    patch('src.perception.egg_structure.egg_candidate_evidence', return_value={'shell': False}):
                self.session.poll(self.journal)
            self.assertEqual(len(self.journal.eggs), int(shell))
            self.assertEqual(self.session.diagnostics()['counts'].get('applied_confirmed', 0), int(shell))
            self.clock.now += .4
        self.assertEqual(self.journal.report['egg_boss_checks']['excluded'], 1)
        self.assertEqual(self.journal.report['egg_boss_checks']['suspect'], 1)
        self.assertEqual(self.journal.eggs[0]['boss_coordinate_check']['reason'], 'egg_shell_conflicts_with_boss_site')
        self.journal._log.assert_not_called()

    def test_shared_fusion_consumes_original_frame_once_and_same_source_is_one_vote(self):
        self.journal.configure_shared_icon_tracking(True, variant='multitracked')
        self.patches['detect_egg_minimap'].return_value = [((164.5, 123.), 80., 50.)]
        for index in range(2):
            self.capture(frame_id=f'fused-{index}')
            self.assertEqual(self.journal.report.get('recognition_timing', {}).get('frames', 0), index)
            self.publish()
            self.session.poll(self.journal)
            self.assertEqual(self.journal.report['recognition_timing']['frames'], index+1)
            if index == 0:
                self.assertEqual(self.journal.eggs, [], '规则+CNN同源不能形成两票')
            self.clock.now += .4
        self.assertEqual(len(self.journal.eggs), 1)
        evidence = self.journal.eggs[0]['shared_icon_tracking']
        self.assertEqual(len({hit['frame_id'] for hit in evidence['source_history']}), 2)
        self.assertEqual(self.session.diagnostics()['counts']['fusion_captures'], 2)

    def test_shared_shadow_cnn_never_changes_formal_tracker_or_records(self):
        self.journal.configure_shared_icon_tracking(True, variant='multitracked')
        self.session = EggTrialSession(snapshot(SHADOW), self.provider, run_id='run-test', clock=self.clock)
        baseline = self.new_journal('shadow-shared-baseline')
        baseline.configure_shared_icon_tracking(True, variant='multitracked')
        for index in range(2):
            baseline.capture(self.frame, frame_id=f'shadow-{index}', frame_stamp=self.clock.now,
                run_id='run-test', route_id='route-a', force=True, pose=(10., 20.),
                pose_error=1., pose_verified=True)
            self.capture(frame_id=f'shadow-{index}')
            self.publish()
            self.session.poll(self.journal)
            self.assertEqual(self.journal.eggs, baseline.eggs)
            self.assertEqual(self.journal.report['shared_icon_tracking'], baseline.report['shared_icon_tracking'])
            self.clock.now += .4
        self.assertEqual(self.journal.eggs, [])

    def test_shared_cnn_only_shell_candidates_still_need_two_unique_source_frames(self):
        self.journal.configure_shared_icon_tracking(True, variant='multitracked')
        for index in range(2):
            self.capture(frame_id=f'cnn-only-{index}')
            result = self.publish(confirmed=False)
            self.provider.result = replace(result, candidates=(dict(center=(164.5, 123.),
                accepted=True, nms_kept=True, model_positive=True, label='egg', score=.98,
                structure=dict(shell=True, conflict=None)),))
            self.session.poll(self.journal)
            self.assertEqual(len(self.journal.eggs), int(index > 0))
            self.clock.now += .4
        self.assertNotIn('recognition', self.journal.eggs[0], '共享类别票不伪装模型独立确认')

    def test_shared_model_failure_is_degraded_and_rules_keep_running(self):
        self.journal.configure_shared_icon_tracking(True, variant='multitracked')
        self.patches['detect_egg_minimap'].return_value = [((164.5, 123.), 80., 50.)]
        self.capture(frame_id='failed-first')
        self.publish(status='error', reason='inference_failed')
        self.session.poll(self.journal)
        self.assertEqual(self.session.diagnostics()['status'], 'degraded')
        self.assertEqual(self.journal.report['recognition_timing']['frames'], 1)
        self.clock.now += .4
        self.capture(frame_id='rules-second')
        self.assertEqual(len(self.journal.eggs), 1)
        self.assertTrue(self.session.diagnostics()['discovery_degraded'])

    def test_fusion_converter_rejects_other_icon_and_unknown_without_shell(self):
        from src.perception.egg_trial import fusion_eggs
        self.capture()
        base = self.publish(confirmed=False)
        for label, shell in (('other_icon', True), ('egg', False)):
            result = replace(base, candidates=(dict(center=(164.5, 123.), accepted=True,
                nms_kept=True, model_positive=True, label=label, score=.99,
                structure=dict(shell=shell, conflict=None)),))
            self.assertEqual(fusion_eggs(result), ())

    def test_shadow_diagnostics_have_bounded_events_and_crop_evidence_only(self):
        self.session = EggTrialSession(snapshot(SHADOW), self.provider, run_id='run-test', clock=self.clock)
        for index in range(POLICY['max_events']+2):
            self.clock.now += .4
            self.capture(frame_id=f'frame-{index}')
            self.publish(confirmed=False)
            self.session.poll(self.journal)
            # 像素检测 Mock 的调用记录不应替试验缓存保留 258 份完整帧。
            for detector in self.patches.values():
                detector.reset_mock()
        diagnostic = self.session.diagnostics()
        self.assertLessEqual(len(diagnostic['events']), POLICY['max_events'])
        self.assertEqual(len(self.session._evidence), POLICY['max_evidence_images']-4)
        self.assertTrue(all(image.shape == (220, 220, 3) for _, image in self.session._evidence))
        self.assertEqual(self.journal.eggs, [])
        self.session.flush(self.root/'run-test')
        directory = self.root/'run-test'/'perception_trial'
        self.assertEqual(len(list(directory.glob('*.png'))), 8)
        saved = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['mode'], SHADOW)
        self.assertEqual(saved['counts']['consumed'], POLICY['max_events']+2)
        self.assertEqual(saved['model']['manifest_sha256'], 'a'*64)
        self.assertIsNone(saved['accuracy'])


if __name__ == '__main__':
    unittest.main()
