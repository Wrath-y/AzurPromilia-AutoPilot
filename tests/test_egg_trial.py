"""纯合成帧与 FakeModel 合同；不加载真实推理库、不截图、不发送输入。"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import math
from pathlib import Path
import threading
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np

from src.autopilot.pipeline import InlineWorker
from src.inference.contracts import BackendEvidence, InferenceResult, Timing
from src.perception import egg_trial as trial
from src.perception.selection import EXISTING, POLICY, selection

CLASSES = ['egg', 'unknown', 'boss', 'puzzle', 'background']


class Clock:
    def __init__(self):
        self.now = 100.

    def perf_counter(self):
        return self.now

    def time(self):
        raise AssertionError('后台不可重新映射 wall time')

    def monotonic(self):
        raise AssertionError('不能把源 perf_counter 替换为 monotonic')


class FakeModel:
    def __init__(self, clock, *, ready=True):
        self.clock, self.ready = clock, ready
        self.initialized = self.closed = 0
        self.calls = []
        self.outcomes = {}
        self.delay = 0.
        self.failure = None
        self.payload_hook = None
        self.entered = self.release = None
        self.status_reads = 0

    @property
    def status(self):
        self.status_reads += 1
        return dict(available=self.ready, initialization='ready' if self.ready else 'failed',
                    backend=dict(name='mock', effective_device='CPU'),
                    initialization_error=None if self.ready else dict(code='fake_model_missing'))

    def initialize(self):
        self.initialized += 1
        return self.ready

    def infer(self, tensor, context):
        self.calls.append((tensor.shape, context))
        if self.entered is not None:
            self.entered.set()
            if not self.release.wait(2.):
                raise RuntimeError('测试门限未释放')
        self.clock.now += self.delay
        if isinstance(self.failure, Exception):
            raise self.failure
        if self.failure == 'result_error':
            return InferenceResult('error', None, context, None, BackendEvidence('mock'),
                                   Timing(), dict(code='fake_infer_failed'))
        outcome = self.outcomes.get(context.frame_id, 'egg')
        if isinstance(outcome, (tuple, list)):
            scores = list(outcome)
            index = max(range(len(scores)), key=scores.__getitem__)
        else:
            index = CLASSES.index(outcome)
            scores = [.01]*len(CLASSES)
            scores[index] = .96
        payload = dict(classes=list(CLASSES), scores=scores,
                       classification=dict(class_id=index, label=CLASSES[index], score=scores[index]))
        if self.payload_hook is not None:
            self.payload_hook(payload)
        return InferenceResult('ok', payload, context, dict(model_id='fake-egg'),
                               BackendEvidence('mock', requested_device='CPU', effective_device='CPU'), Timing())

    def close(self):
        self.closed += 1


class ManualWorker:
    """显式完成且保留最后 args，模拟 LatestWorker 的引用寿命。"""
    def __init__(self, name):
        self.name = name
        self.idle = True
        self.arguments = None
        self.result = None
        self.stop_allowed = True
        self.stop_calls = []
        self.reject = False
        self.failure = None

    def submit(self, function, *arguments):
        if self.reject:
            return False
        if not self.idle:
            raise AssertionError('满槽提交')
        self.function, self.arguments = function, arguments
        self.idle = False
        return True

    def finish(self):
        self.result = self.function(*self.arguments)
        self.idle = True

    def take(self):
        if self.failure is not None:
            raise self.failure
        result, self.result = self.result, None
        return result

    def stop(self, timeout=.5):
        self.stop_calls.append(timeout)
        return self.stop_allowed


def proposal(center=(184.5, 123.), size=32):
    cx, cy = center[0]-trial.CROP[0], center[1]-trial.CROP[1]
    return dict(center=[cx, cy], bbox=[round(cx-size/2), round(cy-size/2), size, size],
                source='white_component', area=50, status='proposal')


class EggTrialTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        artifact = b'fake model bytes; FakeModel never loads an inference runtime'
        (self.directory/'model.onnx').write_bytes(artifact)
        self.manifest = dict(
            schema=1, model_id='fake-egg', version='1.0.0', task='classification', adapter='icon_classifier',
            artifacts=[dict(path='model.onnx', role='model', bytes=len(artifact),
                            sha256=hashlib.sha256(artifact).hexdigest())],
            input=dict(name='image', shape=[1, 3, 32, 32], dtype='float32', layout='NCHW',
                       color='RGB', preprocessing='icon-letterbox-v1'),
            outputs=[dict(name='logits', shape=[1, len(CLASSES)], dtype='float32')],
            classes=list(CLASSES), provenance={}, evaluation=dict(status='unvalidated'))
        self.path = self.directory/'manifest.json'
        self.path.write_text(json.dumps(self.manifest), encoding='utf-8')
        self.clock = Clock()
        self.model = FakeModel(self.clock)
        self.factory = Mock(return_value=self.model)
        self.processor = trial.EggTrialProcessor(self.path, model_factory=self.factory, clock=self.clock)
        self.addCleanup(self.processor.close)
        self.frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.proposals = patch.object(trial, 'icon_proposals', return_value=[proposal()]).start()
        self.addCleanup(patch.stopall)
        self.visual = patch.object(trial, 'classify_minimap_candidate', return_value='egg').start()

    def initialize(self):
        self.assertTrue(self.processor.initialize(), self.processor.status)

    def provider(self, worker_factory=InlineWorker, *, initialize=True):
        if initialize:
            self.initialize()
        provider = trial.EggTrialProvider(self.processor, run_id='run-original',
                                         worker_factory=worker_factory, clock=self.clock)
        self.addCleanup(provider.close)
        return provider

    def submit(self, provider, frame_id='frame-1', **overrides):
        arguments = dict(frame_id=frame_id, captured_at=self.clock.now, route_id='route-a', map_id='map-a',
                         epoch=0, pose=(12., 34.), pose_error=2.5, pose_verified=True,
                         observation_time=1700000000.+self.clock.now,
                         legacy_eggs=(), units_per_meter=2., radius_m=42.4)
        arguments.update(overrides)
        return provider.submit(self.frame, **arguments)

    def job(self, frame_id='frame-1', **overrides):
        image = overrides.pop('image', None)
        if image is None:
            image = trial._copy_frame(self.frame)
        arguments = dict(image=image, frame_id=frame_id,
                         captured_at=self.clock.now, observation_time=1700000123.,
                         pose=(12., 34.), pose_error=2.5, pose_verified=True,
                         route_id='route-a', map_id='map-a', epoch=0, run_id='run-original',
                         original_size=(1920, 1080), legacy_eggs=(), units_per_meter=2., radius_m=42.4,
                         submitted_at=self.clock.now)
        arguments.update(overrides)
        return trial.TrialJob(**arguments)

    def process(self, frame_id='frame-1', *, advance=0., **overrides):
        self.clock.now += advance
        return self.processor.process(self.job(frame_id, **overrides))

    def test_initialization_is_explicit_idempotent_and_manifest_verified(self):
        self.assertFalse(self.processor.ready)
        provider = self.provider(initialize=False)
        self.assertFalse(self.submit(provider))
        self.factory.assert_not_called()
        self.initialize()
        self.initialize()
        self.assertEqual(self.model.initialized, 1)
        snapshot = self.processor.snapshot()
        self.assertEqual(snapshot['manifest_sha256'], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(snapshot['policy'], POLICY)
        snapshot['policy']['min_score'] = 0.
        self.assertEqual(self.processor.policy['min_score'], .8)
        self.assertEqual(snapshot['methods']['tracking'], 'egg-multitrack-shell-witness-v2')

    def test_default_existing_selection_never_constructs_model_or_worker(self):
        worker = Mock()
        with patch.object(trial, 'OpenVINOModelCPU') as factory:
            self.assertEqual(selection({}), (EXISTING, ''))
            factory.assert_not_called()
        self.factory.assert_not_called()
        worker.assert_not_called()

    def test_invalid_manifest_latches_disabled_without_real_runtime(self):
        (self.directory/'model.onnx').write_bytes(b'tampered')
        self.assertFalse(self.processor.initialize())
        self.assertTrue(self.processor.status['disabled'])
        self.assertEqual(self.processor.status['reason'], 'initialization_failed')
        self.factory.assert_not_called()
        self.assertFalse(self.processor.initialize())

    def test_invalid_policy_cannot_expand_approved_caps(self):
        for policy in ({'max_candidates': 33}, {'max_source_age': 1.}, {'max_job_seconds': .2},
                       {'min_unique_frames': 1}, {'max_tracks': 33}, {'max_events': 257},
                       {'min_score': .79}, {'device': 'GPU'}):
            processor = trial.EggTrialProcessor(self.path, policy=policy,
                                               model_factory=self.factory, clock=self.clock)
            self.assertFalse(processor.initialize())
            self.assertTrue(processor.status['disabled'])
            processor.close()
        self.factory.assert_not_called()

    def test_initialization_failure_is_final_not_legacy_fallback(self):
        self.model.ready = False
        self.assertFalse(self.processor.initialize())
        provider = self.provider(initialize=False)
        self.assertFalse(self.submit(provider, legacy_eggs=[(184.5, 123.)]))
        self.assertEqual(provider.snapshot()['reason'], 'initialization_failed')
        self.assertEqual(self.processor.process(self.job()).confirmed, ())
        self.assertFalse(self.processor.initialize())
        self.assertEqual(self.model.initialized, 1)

    def test_source_identity_pose_and_full_image_are_frozen_once(self):
        provider = self.provider()
        pose = [12., 34.]
        legacy = [dict(center=[180., 120.])]
        self.frame[500, 600] = [11, 22, 33]
        self.assertTrue(self.submit(provider, frame_id=987, captured_at=99.6, observation_time=1234567.8,
                                    pose=pose, legacy_eggs=legacy, now=100.))
        pose[0] = 999.
        legacy[0]['center'][0] = 999.
        self.frame.fill(255)
        self.clock.now = 100.1
        result = provider.take(route_id='route-a', epoch=0)
        job = result.job
        self.assertEqual((job.frame_id, job.captured_at, job.observation_time), (987, 99.6, 1234567.8))
        self.assertEqual(job.pose, (12., 34.))
        self.assertEqual((job.pose_error, job.pose_verified), (2.5, True))
        self.assertEqual(job.legacy_eggs, ((180., 120.),))
        self.assertEqual(job.original_size, (1920, 1080))
        self.assertEqual(job.image.nbytes, 1920*1080*3)
        self.assertEqual(job.image[500, 600].tolist(), [11, 22, 33])
        self.assertFalse(job.image.flags.writeable)
        with self.assertRaises(ValueError):
            job.image.setflags(write=True)
        with self.assertRaises(FrozenInstanceError):
            job.pose = (0., 0.)
        context = self.model.calls[0][1]
        self.assertEqual(context.frame_id, '987')
        self.assertEqual(context.captured_at, 99.6)
        self.assertEqual(context.clock_domain, 'perf_counter')
        self.assertEqual(result.status, 'complete')

    def test_busy_and_unconsumed_result_reject_before_copy(self):
        worker = ManualWorker('manual')
        provider = self.provider(lambda name: worker)
        with patch.object(trial, '_copy_frame', wraps=trial._copy_frame) as copier:
            self.assertTrue(self.submit(provider))
            self.clock.now += .4
            self.assertFalse(self.submit(provider, 'frame-2'))
            self.assertEqual(copier.call_count, 1)
            self.assertIsNone(provider.take(route_id='route-a', epoch=0))
            worker.finish()
            self.assertFalse(self.submit(provider, 'frame-2'))
            self.assertEqual(copier.call_count, 1)
            self.assertIsNotNone(provider.take(route_id='route-a', epoch=0))
            self.assertTrue(self.submit(provider, 'frame-2'))
            self.assertEqual(copier.call_count, 2)

    def test_completed_slot_releases_frame_even_if_worker_retains_arguments(self):
        worker = ManualWorker('manual')
        provider = self.provider(lambda name: worker)
        self.assertTrue(self.submit(provider))
        pending = worker.arguments[1]
        image_ref = weakref.ref(pending.job.image)
        worker.finish()
        result = provider.take(route_id='route-a', epoch=0)
        self.assertIsNone(pending.job)
        self.assertIsNone(pending.result)
        self.assertTrue(worker.result is None)
        # Mock 会保存调用的帧参数；释放它的观测记录后才检查 worker 的保留引用。
        self.visual.reset_mock()
        self.proposals.reset_mock()
        del result
        self.assertIsNone(image_ref())

    def test_capacity_respects_workers_independent_idle_flag(self):
        worker = ManualWorker('manual')
        worker.idle = False
        provider = self.provider(lambda name: worker)
        with patch.object(trial, '_copy_frame', wraps=trial._copy_frame) as copier:
            self.assertFalse(self.submit(provider))
            copier.assert_not_called()
        self.assertIsNone(provider._inflight)

    def test_duplicate_frame_or_stamp_and_backwards_source_are_rejected(self):
        provider = self.provider()
        self.assertTrue(self.submit(provider, 'id-original'))
        provider.take(route_id='route-a', epoch=0)
        self.clock.now += .4
        with patch.object(trial, '_copy_frame', wraps=trial._copy_frame) as copier:
            self.assertFalse(self.submit(provider, 'id-original'))
            self.assertFalse(self.submit(provider, 'different-id', captured_at=100.))
            self.assertFalse(self.submit(provider, 'older-id', captured_at=99.9))
            copier.assert_not_called()
        self.assertTrue(self.submit(provider, 'next-id'))
        result = provider.take(route_id='route-a', epoch=0)
        self.assertEqual(len(result.confirmed), 1)
        self.assertEqual(result.confirmed[0].model_evidence['temporal']['unique_frames'], 2)

    def test_processor_also_rejects_duplicate_ids_and_source_times(self):
        self.initialize()
        self.process('a')
        same_time = self.process('b')
        self.assertEqual(same_time.reason, 'duplicate_source')
        duplicate = self.process('a', advance=.4)
        self.assertEqual(duplicate.reason, 'duplicate_source')
        result = self.process('c', advance=.4)
        self.assertEqual(len(result.confirmed), 1)
        self.assertEqual(result.confirmed[0].model_evidence['temporal']['unique_frames'], 2)

    def test_reset_rejects_old_route_work_and_clears_temporal_votes_via_epoch(self):
        worker = ManualWorker('manual')
        provider = self.provider(lambda name: worker)
        self.assertTrue(self.submit(provider, 'old'))
        self.clock.now += .1
        self.assertTrue(provider.reset('route-b', 1, after=self.clock.now))
        self.assertFalse(provider.reset('route-a', 0, after=0.))
        self.assertIsNone(provider.take(route_id='route-a', epoch=0))
        worker.finish()
        self.assertIsNone(provider.take(route_id='route-b', epoch=1))
        self.clock.now += .3
        self.assertFalse(self.submit(provider, 'wrong-route'))
        self.assertFalse(self.submit(provider, 'pre-reset', route_id='route-b', epoch=1, captured_at=100.05))
        self.assertTrue(self.submit(provider, 'new', route_id='route-b', epoch=1))
        worker.finish()
        result = provider.take(route_id='route-b', epoch=1)
        self.assertEqual(result.confirmed, ())
        self.assertEqual(result.candidates[0]['unique_frames'], 1)
        self.assertEqual(self.processor.process(self.job('late-old')).reason, 'old_epoch')

    def test_context_map_and_scale_cannot_change_without_new_epoch(self):
        self.initialize()
        self.process('a')
        for changes in (dict(route_id='b'), dict(map_id='b'), dict(run_id='b'), dict(radius_m=100.)):
            result = self.process('b', advance=.1, **changes)
            self.assertEqual(result.reason, 'context_mismatch')
            self.assertEqual(result.confirmed, ())
        result = self.process('new-epoch', advance=.1, epoch=1, map_id='b')
        self.assertEqual(result.confirmed, ())

    def test_old_future_source_and_wrong_resolution_reject_before_copy(self):
        provider = self.provider()
        with patch.object(trial, '_copy_frame', wraps=trial._copy_frame) as copier:
            self.assertFalse(self.submit(provider, captured_at=self.clock.now-.751))
            self.assertFalse(self.submit(provider, captured_at=self.clock.now+.001))
            self.frame = np.zeros((720, 1280, 3), np.uint8)
            self.assertFalse(self.submit(provider))
            copier.assert_not_called()
        self.assertTrue(provider.snapshot()['ready'])
        self.assertEqual(self.model.calls, [])

    def test_expensive_copy_does_not_submit_a_now_stale_source(self):
        worker = ManualWorker('manual')
        provider = self.provider(lambda name: worker)
        original_copy = trial._copy_frame
        def slow_copy(frame):
            image = original_copy(frame)
            self.clock.now += .76
            return image
        with patch.object(trial, '_copy_frame', side_effect=slow_copy):
            self.assertFalse(self.submit(provider))
        self.assertIsNone(worker.arguments)
        self.assertTrue(provider.status['ready'])

    def test_source_freshness_rechecked_when_worker_starts_and_when_consumed(self):
        worker = ManualWorker('manual')
        provider = self.provider(lambda name: worker)
        self.assertTrue(self.submit(provider))
        self.clock.now += .751
        worker.finish()
        self.assertEqual(self.model.calls, [])
        self.assertIsNone(provider.take(route_id='route-a', epoch=0))
        self.assertTrue(self.submit(provider, 'second'))
        worker.finish()
        self.clock.now += .751
        self.assertIsNone(provider.take(route_id='route-a', epoch=0))
        self.assertEqual(provider.snapshot()['diagnostics']['counts']['result_stale'], 2)

    def test_source_expiring_during_inference_never_votes(self):
        self.initialize()
        self.model.delay = .06
        result = self.process('expired', captured_at=99.3)
        self.assertEqual(result.status, 'discarded')
        self.assertEqual(result.reason, 'stale_source')
        self.assertEqual(result.confirmed, ())
        self.assertEqual(self.processor.status['tracks'], 0)
        self.model.delay = 0.
        result = self.process('fresh', advance=.4)
        self.assertEqual(result.confirmed, ())

    def test_whole_batch_budget_cannot_be_reported_complete_or_add_votes(self):
        self.initialize()
        self.proposals.return_value = [proposal((184.5, 123.)), proposal((144.5, 83.))]
        self.model.delay = .08
        result = self.process()
        self.assertEqual(len(self.model.calls), 2)
        self.assertEqual(result.reason, 'budget_exceeded')
        self.assertEqual(result.status, 'discarded')
        self.assertFalse(result.timings['complete'])
        self.assertFalse(result.comparison['complete'])
        self.assertEqual(result.confirmed, ())
        self.assertEqual(self.processor.status['tracks'], 0)
        self.assertTrue(self.processor.ready)
        self.model.delay = 0.
        self.assertEqual(self.process('next', advance=.4).confirmed, ())

    def test_proposal_and_visual_work_are_inside_whole_job_budget(self):
        self.initialize()
        def slow_proposals(*args, **kwargs):
            self.clock.now += .151
            return [proposal()]
        self.proposals.side_effect = slow_proposals
        result = self.process()
        self.assertEqual(result.reason, 'budget_exceeded')
        self.assertEqual(self.model.calls, [])
        self.proposals.side_effect = None
        def slow_visual(*args, **kwargs):
            self.clock.now += .151
            return 'unknown'
        self.visual.side_effect = slow_visual
        result = self.process('visual', advance=.4)
        self.assertEqual(result.reason, 'budget_exceeded')
        self.assertEqual(self.processor.status['tracks'], 0)

    def test_model_exceptions_and_error_results_latch_without_navigation_throw(self):
        for failure in (RuntimeError('fake native inference failed'), 'result_error'):
            with self.subTest(failure=failure):
                model = FakeModel(self.clock)
                model.failure = failure
                processor = trial.EggTrialProcessor(self.path, model_factory=lambda path: model, clock=self.clock)
                self.addCleanup(processor.close)
                self.assertTrue(processor.initialize())
                provider = trial.EggTrialProvider(processor, run_id='run', worker_factory=InlineWorker, clock=self.clock)
                self.addCleanup(provider.close)
                self.assertTrue(self.submit(provider, legacy_eggs=[(184.5, 123.)]))
                result = provider.take(route_id='route-a', epoch=0)
                self.assertEqual(result.status, 'error')
                self.assertEqual(result.confirmed, ())
                self.assertTrue(provider.status['disabled'])
                self.assertEqual(provider.status['reason'], 'processing_failed')
                self.clock.now += .4
                self.assertFalse(self.submit(provider, 'next'))
                self.assertEqual(len(model.calls), 1)

    def test_invalid_model_payload_latches_failure(self):
        self.initialize()
        self.model.payload_hook = lambda payload: payload['scores'].__setitem__(0, float('nan'))
        result = self.process()
        self.assertEqual(result.status, 'error')
        self.assertTrue(self.processor.status['disabled'])

    def test_worker_processing_terminal_exception_is_not_rethrown_into_navigation(self):
        provider = self.provider()
        with patch.object(self.processor, 'process', side_effect=SystemExit('fake worker termination')):
            self.assertTrue(self.submit(provider))
        result = provider.take(route_id='route-a', epoch=0)
        self.assertEqual(result.status, 'error')
        self.assertEqual(result.reason, 'worker_processing_failed')
        self.assertTrue(provider.status['disabled'])

    def test_worker_failures_become_final_diagnostics_and_release_slot(self):
        worker = ManualWorker('manual')
        provider = self.provider(lambda name: worker)
        self.assertTrue(self.submit(provider))
        pending = worker.arguments[1]
        worker.finish()
        worker.failure = RuntimeError('worker event failed')
        self.assertIsNone(provider.take(route_id='route-a', epoch=0))
        self.assertTrue(provider.status['disabled'])
        self.assertEqual(provider.status['reason'], 'worker_failed')
        self.assertIsNone(pending.job)
        self.assertIsNone(pending.result)

    def test_close_busy_never_closes_processor_then_retry_releases_it(self):
        worker = ManualWorker('manual')
        worker.stop_allowed = False
        provider = self.provider(lambda name: worker)
        self.assertTrue(self.submit(provider))
        self.assertFalse(provider.close(timeout=.01))
        self.assertEqual(self.model.closed, 0)
        self.assertFalse(self.submit(provider, 'after-close'))
        worker.finish()
        worker.stop_allowed = True
        self.assertTrue(provider.close(timeout=2.))
        self.assertEqual(worker.stop_calls, [.01, .5])
        self.assertEqual(self.model.closed, 1)
        self.assertTrue(provider.close())
        self.assertEqual(self.model.closed, 1)
        self.assertIsNone(worker.arguments[1].job)

    def test_latest_worker_close_is_bounded_during_blocked_fake_inference(self):
        entered, release = threading.Event(), threading.Event()
        self.model.entered, self.model.release = entered, release
        provider = self.provider(trial.LatestWorker)
        try:
            self.assertTrue(self.submit(provider))
            self.assertTrue(entered.wait(.5))
            self.assertFalse(provider.close(timeout=.001))
            self.assertEqual(self.model.closed, 0)
            self.assertEqual(self.model.status_reads, 1)
            self.assertTrue(provider.status['inflight'])
            self.assertEqual(self.model.status_reads, 1)
        finally:
            release.set()
            self.assertTrue(provider.close(timeout=.5))
        self.assertEqual(self.model.closed, 1)

    def test_cross_scale_nms_keeps_raw_candidates_but_only_one_unique_vote(self):
        self.initialize()
        self.proposals.return_value = [proposal(size=32), proposal(size=38), proposal((185.5, 123.), 32)]
        first = self.process()
        self.assertEqual(len(first.candidates), 3)
        self.assertEqual(sum(row['nms_kept'] for row in first.candidates), 1)
        self.assertEqual(first.confirmed, ())
        self.assertEqual(first.candidates[0]['unique_frames'], 1)
        self.assertEqual(self.visual.call_count, 1)
        second = self.process('second', advance=.4)
        self.assertEqual(len(second.confirmed), 1)
        self.assertEqual(self.visual.call_count, 2)
        self.assertFalse(hasattr(second.confirmed[0], 'white_area'))
        evidence = second.confirmed[0].model_evidence
        self.assertEqual(evidence['temporal']['unique_frames'], 2)
        self.assertEqual(evidence['manifest_sha256'], self.processor.status['manifest_sha256'])
        self.assertEqual(evidence['source']['captured_at'], 100.4)

    def test_multiple_eggs_and_overlapping_large_boxes_remain_distinct(self):
        self.initialize()
        centers = [(184.5, 123.), (144.5, 83.), (184.5, 140.)]
        self.proposals.return_value = [proposal(center, size) for center in centers for size in (32, 38)]
        first = self.process()
        self.assertEqual(sum(row['nms_kept'] for row in first.candidates), 3)
        second = self.process('second', advance=.4)
        self.assertEqual({egg.center for egg in second.confirmed}, set(centers))
        self.assertEqual(len({egg.model_evidence['temporal']['track_id'] for egg in second.confirmed}), 3)

    def test_model_unknown_frame_seventeen_never_counts_as_positive(self):
        self.initialize()
        self.model.outcomes['17'] = 'unknown'
        first = self.process('first')
        unknown = self.process('17', advance=.4)
        self.assertEqual(first.confirmed, ())
        self.assertEqual(unknown.confirmed, ())
        self.assertFalse(unknown.candidates[0]['model_positive'])
        next_result = self.process('later', advance=.4)
        history = next_result.confirmed[0].model_evidence['temporal']['history']
        self.assertEqual([row['frame_id'] for row in history], ['first', 'later'])

    def test_threshold_and_margin_use_competing_model_scores(self):
        self.initialize()
        self.model.outcomes['low'] = [.79, .06, .05, .05, .05]
        self.assertFalse(self.process('low').candidates[0]['model_positive'])
        self.model.outcomes['enough'] = [.8, .05, .05, .05, .05]
        self.assertTrue(self.process('enough', advance=.4).candidates[0]['model_positive'])
        other = trial.EggTrialProcessor(self.path, policy={'min_margin': .9},
                                       model_factory=self.factory, clock=self.clock)
        self.addCleanup(other.close)
        self.assertTrue(other.initialize())
        rejected = other.process(self.job('enough', captured_at=self.clock.now))
        self.assertFalse(rejected.candidates[0]['model_positive'])

    def test_unknown_high_scores_remain_pending_until_same_track_has_shell(self):
        self.initialize()
        self.visual.return_value = 'unknown'
        for index in range(4):
            result = self.process(f'unknown-{index}', advance=.4)
            self.assertEqual(result.confirmed, ())
            self.assertEqual(result.candidates[0]['reason'], 'shell_witness_missing')
        self.visual.return_value = 'egg'
        clear = self.process('clear', advance=.4)
        self.assertEqual(len(clear.confirmed), 1)
        self.assertEqual(clear.confirmed[0].model_evidence['temporal']['shell_witness_frame_ids'], ('clear',))
        self.visual.return_value = 'unknown'
        glow = self.process('glow', advance=.4)
        self.assertEqual(len(glow.confirmed), 1)
        expired = self.process('expired', advance=3.01)
        self.assertEqual(expired.confirmed, ())
        self.assertEqual(expired.candidates[0]['reason'], 'shell_witness_missing')

    def test_shell_cannot_transfer_to_unrelated_track_or_new_epoch(self):
        self.initialize()
        self.process('shell')
        self.visual.return_value = 'unknown'
        self.proposals.return_value = [proposal((110., 83.))]
        self.assertEqual(self.process('other', advance=.4).confirmed, ())
        self.assertEqual(self.process('other-again', advance=.4).confirmed, ())
        self.proposals.return_value = [proposal()]
        self.assertEqual(self.process('reset', advance=.4, epoch=1).confirmed, ())
        self.assertEqual(self.process('reset-again', advance=.4, epoch=1).confirmed, ())

    def test_portrait_and_puzzle_conflicts_still_reject_even_after_shell(self):
        self.initialize()
        self.process('first')
        for index, kind in enumerate(('boss', 'puzzle')):
            self.visual.return_value = kind
            conflict = 'boss_portrait' if kind == 'boss' else 'puzzle'
            with patch.object(trial, 'egg_candidate_evidence', return_value={
                    'shell': False, 'conflict': conflict, 'color_conflict': False}):
                result = self.process(f'conflict-{index}', advance=.4)
            self.assertEqual(result.confirmed, ())
            self.assertTrue(result.candidates[0]['model_positive'])
            self.assertEqual(result.candidates[0]['reason'], f'visual_{conflict}_conflict')
            self.assertEqual(result.comparison['new_source'], 'model_raw_nms')
            self.assertEqual(len(result.comparison['new_only']), 1)
        self.visual.return_value = 'unknown'
        final = self.process('last', advance=.4)
        self.assertEqual(len(final.confirmed), 1)
        self.assertEqual(final.confirmed[0].model_evidence['temporal']['unique_frames'], 2)

    def test_color_only_boss_needs_recent_same_track_shell(self):
        self.initialize()
        self.visual.return_value = 'boss'
        self.assertEqual(self.process('gold-background').confirmed, ())
        self.assertEqual(self.process('gold-background-again', advance=.4).confirmed, ())
        self.visual.return_value = 'egg'
        self.assertEqual(len(self.process('shell', advance=.4).confirmed), 1)
        self.visual.return_value = 'boss'
        result = self.process('glowing-edge', advance=.4)
        self.assertEqual(len(result.confirmed), 1)
        self.assertEqual(result.candidates[0]['reason'], 'color_conflict_with_recent_shell')
        self.assertEqual(result.confirmed[0].model_evidence['temporal']['shell_witness_frame_ids'], ('shell',))

    def test_pose_compensation_uses_frozen_source_units_and_y_direction(self):
        self.initialize()
        self.proposals.return_value = [proposal((184.5, 123.))]
        self.process('first', pose=(0., 0.))
        self.proposals.return_value = [proposal((164.5, 143.))]
        result = self.process('second', advance=.4, pose=(20., 20.))
        self.assertEqual(len(result.confirmed), 1)
        association = result.confirmed[0].model_evidence['temporal']['association']
        self.assertEqual(association['method'], 'pose_compensated')
        self.assertEqual(association['expected_center'], (164.5, 143.))
        self.assertEqual(association['error_px'], 0.)
        self.assertEqual(result.job.pose, (20., 20.))

    def test_missing_pose_does_not_borrow_a_current_pose(self):
        self.initialize()
        self.process('first', pose=(0., 0.))
        self.proposals.return_value = [proposal((164.5, 143.))]
        result = self.process('no-pose', advance=.4, pose=None, pose_error=None, pose_verified=False)
        self.assertEqual(result.confirmed, ())
        self.assertIsNone(result.job.pose)
        self.assertFalse(result.job.pose_verified)
        self.assertEqual(self.processor.status['tracks'], 2)

    def test_edge_matching_uses_bearing_not_radial_distance_or_fake_world_range(self):
        self.initialize()
        self.proposals.return_value = [proposal((224.5, 123.))]
        self.process('edge-first')
        self.proposals.return_value = [proposal((194.5, 123.))]
        result = self.process('edge-second', advance=.4, pose=(500., 500.))
        self.assertEqual(len(result.confirmed), 1)
        association = result.confirmed[0].model_evidence['temporal']['association']
        self.assertEqual(association['method'], 'bearing')
        self.assertEqual(association['error_deg'], 0.)

    def test_edge_bearing_beyond_twelve_degrees_does_not_match(self):
        self.initialize()
        self.proposals.return_value = [proposal((224.5, 123.))]
        self.process('first')
        angle = math.radians(14)
        self.proposals.return_value = [proposal((144.5+80*math.cos(angle), 123.-80*math.sin(angle)))]
        self.assertEqual(self.process('second', advance=.4).confirmed, ())

    def test_ambiguous_nearest_association_does_not_merge_marker_identities(self):
        self.initialize()
        self.proposals.return_value = [proposal((172.5, 123.)), proposal((192.5, 123.))]
        self.process('first')
        self.proposals.return_value = [proposal((182.5, 123.))]
        result = self.process('ambiguous', advance=.4)
        self.assertEqual(result.confirmed, ())
        self.assertEqual(result.candidates[0]['reason'], 'association_conflict')
        self.assertEqual(self.processor.status['tracks'], 2)
        self.proposals.return_value = [proposal((172.5, 123.)), proposal((192.5, 123.))]
        result = self.process('distinct', advance=.4)
        self.assertEqual(len(result.confirmed), 2)
        self.assertTrue(all(egg.model_evidence['temporal']['unique_frames'] == 2 for egg in result.confirmed))

    def test_two_candidates_cannot_vote_for_same_track_in_one_frame(self):
        self.initialize()
        self.process('first')
        self.proposals.return_value = [proposal((178.5, 123.)), proposal((190.5, 123.))]
        result = self.process('ambiguous', advance=.4)
        self.assertEqual(result.confirmed, ())
        self.assertTrue(all(row['reason'] == 'association_conflict' for row in result.candidates))

    def test_confirmation_window_expires_previous_votes(self):
        self.initialize()
        self.process('first')
        result = self.process('late', advance=3.01)
        self.assertEqual(result.confirmed, ())
        self.assertEqual(result.candidates[0]['unique_frames'], 1)

    def test_comparison_names_raw_new_positions_and_matches_one_to_one(self):
        self.initialize()
        self.proposals.return_value = [proposal((184.5, 123.)), proposal((144.5, 83.))]
        result = self.process(legacy_eggs=((184., 123.), (105., 123.)))
        self.assertEqual(result.confirmed, ())
        self.assertEqual(result.comparison['new_source'], 'model_raw_nms')
        self.assertEqual(result.comparison['both'], (dict(old=(184., 123.), new=(184.5, 123.), distance_px=.5),))
        self.assertEqual(result.comparison['old_only'], ((105., 123.),))
        self.assertEqual(result.comparison['new_only'], ((144.5, 83.),))

    def test_proposal_valid_mask_uses_full_frame_center_and_approved_ring(self):
        self.initialize()
        self.process()
        arguments = self.proposals.call_args
        roi = arguments.args[0]
        mask = arguments.kwargs['valid_mask']
        self.assertEqual(roi.shape, (220, 220, 3))
        self.assertEqual(arguments.kwargs['max_candidates'], 32)
        for center, valid in (((144., 123.), False), ((154., 123.), True),
                              ((224., 123.), True), ((230., 123.), False)):
            x, y = int(center[0]-34), int(center[1]-13)
            self.assertEqual(bool(mask[y, x]), valid)

    def test_actual_proposals_accept_arbitrary_ring_locations_without_expected_egg_coordinates(self):
        from src.perception.proposals import icon_proposals
        self.initialize()
        self.proposals.side_effect = icon_proposals
        self.frame[80:87, 131:138] = 255
        self.frame[120:127, 141:148] = 255  # 玩家中心，必须被 valid_mask 排除。
        result = self.process()
        self.assertGreater(len(result.candidates), 0)
        self.assertTrue(all(math.dist(row['center'], (134., 83.)) < 2. for row in result.candidates))
        self.assertTrue(all(math.dist(row['center'], trial.CENTER) >= 9 for row in result.candidates))

    def test_bounded_diagnostics_histories_seen_and_track_capacity(self):
        self.initialize()
        image = trial._copy_frame(self.frame)
        for index in range(270):
            self.clock.now += .005
            result = self.processor.process(self.job(f'bounded-{index}', image=image))
        snapshot = self.processor.snapshot()
        self.assertLessEqual(len(snapshot['diagnostics']['events']), 256)
        self.assertEqual(snapshot['diagnostics']['counts']['processed'], 270)
        self.assertLessEqual(len(self.processor._seen), 256)
        history = result.confirmed[0].model_evidence['temporal']['history']
        self.assertLessEqual(len(history), trial.HISTORY_LIMIT)
        self.assertEqual(snapshot['tracks'], 1)
        json.dumps(snapshot, allow_nan=False)
        json.dumps(result.confirmed[0].model_evidence, allow_nan=False)

    def test_track_cap_evicts_oldest_without_merging_unrelated_markers(self):
        self.processor = trial.EggTrialProcessor(self.path, policy={'max_tracks': 2},
                                                model_factory=self.factory, clock=self.clock)
        self.addCleanup(self.processor.close)
        self.initialize()
        for index, center in enumerate(((184.5, 123.), (104.5, 123.), (144.5, 83.))):
            self.proposals.return_value = [proposal(center)]
            result = self.process(str(index), advance=.4)
            self.assertEqual(result.confirmed, ())
        self.assertEqual(self.processor.status['tracks'], 2)

    def test_input_modes_and_independent_special_tracker_are_not_used(self):
        self.initialize()
        source = Path(trial.__file__).read_text(encoding='utf-8')
        for forbidden in ('pynput', 'win32api', 'capture_frame(', 'record_eggs(', 'MinimapIconTracker',
                          'special_kibo_scan_task', 'discovery_journal', 'input_mode'):
            self.assertNotIn(forbidden, source)
        from src.map.minimap_icon_tracker import MinimapIconTracker
        with patch.object(MinimapIconTracker, 'update', side_effect=AssertionError('不应调用旧特殊跟踪器')):
            self.process('one')
            self.assertEqual(len(self.process('two', advance=.4).confirmed), 1)


if __name__ == '__main__':
    unittest.main()
