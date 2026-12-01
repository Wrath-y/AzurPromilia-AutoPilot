"""AA影子只消费冻结来源；用单槽替身，不启真实runtime或访问用户数据。"""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.autopilot.aa_shadow import AAShadowWorker
from src.autopilot.localizer import CorridorImage, Fix
from src.inference.contracts import FrameContext
from src.map.geometry import Point
from src.map.wasd_navigation import Context, Measurement


class Clock:
    def __init__(self):
        self.t = 100.1

    def perf_counter(self):
        return self.t


class Slot:
    """可手动推进的LatestWorker合同；busy时故意允许排队以检验外层先拒。"""
    def __init__(self, name):
        self.name, self.job, self.result = name, None, None
        self.busy = self.paused = self.stopped = False
        self.stop_ok = True

    @property
    def idle(self):
        return self.job is None and not self.busy

    def submit(self, fn, *args):
        if self.paused or self.stopped:
            return False
        self.job = (fn, args)
        return True

    def run(self):
        fn, args = self.job
        self.job, self.busy = None, True
        try:
            self.result = fn(*args)
        finally:
            self.busy = False

    def take(self):
        result, self.result = self.result, None
        return result

    def quiesce(self, timeout=0.):
        self.paused, self.job = True, None
        return not self.busy

    def resume(self):
        self.paused = False

    def stop(self, timeout=0.):
        self.stopped, self.job = True, None
        return self.stop_ok and not self.busy


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.context = Context('map', 'north_up', '907', 'session')
        self.corridor = CorridorImage(np.zeros((512, 512, 3), np.uint8), 1., -256., 256.)
        self.image = np.zeros((193, 193, 3), np.uint8)
        self.owners = []
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def tearDown(self):
        for owner in reversed(self.owners):
            if owner._worker is not None:
                owner._worker.busy, owner._worker.stop_ok = False, True
            owner.close(0.)

    def owner(self, **selections):
        owner = AAShadowWorker(self.corridor, selections, data_root=self.directory.name,
                               epoch=3, clock=self.clock, worker_factory=Slot)
        self.owners.append(owner)
        return owner

    def frame(self, **changes):
        frame = FrameContext(f'f{self.clock.t}', self.clock.t, run_id='run', route_id='202',
                             original_size=(193, 193))
        return replace(frame, **changes)

    def submit(self, owner, **kwargs):
        frame = kwargs.pop('frame_context', self.frame())
        values = dict(captured_at=frame.captured_at, frame_context=frame,
                      context=self.context, epoch=3, predicted=(0., 0.),
                      predicted_at=frame.captured_at)
        values.update(kwargs)
        return owner.submit(self.image, **values)

    def poll(self, owner, **kwargs):
        values = dict(frame_context=self.frame(), context=self.context, epoch=3)
        values.update(kwargs)
        return owner.poll(**values)

    def run_job(self, owner, **kwargs):
        self.assertTrue(self.submit(owner, **kwargs))
        owner._worker.run()
        return self.poll(owner)

    def test_all_off_creates_no_worker_or_image_copy(self):
        with patch('src.autopilot.aa_shadow.LatestWorker') as worker, \
                patch('src.autopilot.aa_shadow._copy_roi') as copy_roi:
            owner = AAShadowWorker(None, {}, data_root=self.directory.name, epoch=3)
            self.owners.append(owner)
            self.assertFalse(owner.enabled)
            self.assertFalse(owner.submit(object(), captured_at=0., frame_context=None,
                                          context=None, epoch=3))
            self.assertIsNone(self.poll(owner))
            self.assertTrue(owner.close(0.))
            worker.assert_not_called()
            copy_roi.assert_not_called()

    def test_busy_and_global_rate_limit_happen_before_copy(self):
        owner = self.owner(localization_shadow='patch', icon_mask_shadow='structural')
        with patch.object(owner, '_run_module', return_value=('diagnostic', 'sample', {}, 0.)), \
                patch('src.autopilot.aa_shadow._copy_roi', wraps=__import__(
                    'src.autopilot.aa_shadow', fromlist=['_copy_roi'])._copy_roi) as copy_roi:
            self.assertTrue(self.submit(owner))
            self.clock.t += 2.
            self.assertFalse(self.submit(owner))
            self.assertEqual(copy_roi.call_count, 1)
            owner._worker.run()
            self.assertTrue(self.submit(owner))
            owner._worker.run()
            self.clock.t += .99
            self.assertFalse(self.submit(owner))
            self.assertEqual(copy_roi.call_count, 2)
            report = self.poll(owner)
        self.assertEqual(report['counts']['busy'], 1)
        self.assertEqual(report['counts']['rate_limited'], 1)
        self.assertEqual([s['module'] for s in report['samples']],
                         ['localization_shadow', 'icon_mask_shadow'])

    def test_roi_and_identity_are_frozen_before_background_work(self):
        owner = self.owner(localization_shadow='layered')
        frame = self.frame()
        prediction = [0., 0.]
        captured = []
        def work(job, deadline):
            captured.append(job)
            return 'candidate', 'sample', {'source_pixel': int(job.roi.image[0, 0, 0])}, 0.
        self.image[:] = 17
        with patch.object(owner, '_run_module', side_effect=work):
            self.assertTrue(self.submit(owner, frame_context=frame, predicted=prediction))
            self.image[:] = 99
            prediction[0] = 500.
            object.__setattr__(frame, 'route_id', 'changed-after-submit')
            owner._worker.run()
            report = self.poll(owner)
        job = captured[0]
        self.assertEqual(job.frame_context.route_id, '202')
        self.assertEqual(job.predicted, (0., 0.))
        self.assertFalse(job.roi.image.flags.writeable)
        self.assertFalse(np.shares_memory(job.roi.image, self.image))
        sample = report['samples'][-1]
        self.assertEqual(sample['rawresult']['source_pixel'], 17)
        self.assertEqual(sample['time']['captured_at'], 100.1)
        self.assertFalse(sample['comparison']['baseline_available'])
        self.assertFalse(sample['benefit_claimed'])

    def test_false_sources_and_changed_context_never_copy(self):
        owner = self.owner(localization_shadow='layered')
        with patch('src.autopilot.aa_shadow._copy_roi') as copy_roi:
            self.assertFalse(self.submit(owner, frame_context=self.frame(clock_domain='wall')))
            self.assertFalse(self.submit(owner, captured_at=99.))
            self.assertFalse(self.submit(owner, predicted_at=99.))
            self.assertFalse(self.submit(owner, epoch=2))
            self.assertFalse(self.submit(owner, frame_context=self.frame(original_size=(20, 20))))
            copy_roi.assert_not_called()
        with patch.object(owner, '_run_module', return_value=('diagnostic', 'sample', {}, 0.)):
            self.run_job(owner)
            self.clock.t += 1.
            with patch('src.autopilot.aa_shadow._copy_roi') as copy_roi:
                self.assertFalse(self.submit(owner, frame_context=self.frame(run_id='other')))
                self.assertFalse(self.submit(owner, context=replace(self.context, map_id='other')))
                copy_roi.assert_not_called()

    def test_old_a_fix_cannot_be_a_same_frame_baseline_or_prior(self):
        owner = self.owner(icon_mask_shadow='structural')
        old = Fix((900., 900.), 1., 90., accepted=True)
        seen = []
        def work(job, deadline):
            seen.append(job)
            return 'candidate', 'sample', {}, 0.
        with patch.object(owner, '_run_module', side_effect=work):
            report = self.run_job(owner, original_fix=old)
        self.assertIsNone(seen[0].original_fix)
        sample = report['samples'][-1]
        self.assertFalse(sample['comparison']['baseline_available'])
        self.assertEqual(sample['comparison']['reason'], 'same_frame_original_fix_unavailable')
        self.assertIsNone(sample['comparison']['baseline'])

    def test_same_frame_original_result_is_compared_without_truth_claim(self):
        owner = self.owner(localization_shadow='layered')
        original = Fix((0., 0.), 1., self.clock.t, accepted=True, elapsed=.01)
        candidate = Fix((1., 0.), 1., self.clock.t, accepted=True, backend='aa_layered')
        with patch.object(owner, '_run_module', return_value=(
                'candidate', 'accepted', {'fix': candidate.to_dict()}, 0.)):
            sample = self.run_job(owner, original_fix=original)['samples'][-1]
        self.assertTrue(sample['comparison']['baseline_available'])
        self.assertEqual(sample['comparison']['position_delta_units'], 1.)
        self.assertEqual(sample['comparison']['baseline']['captured_at'], original.captured_at)
        self.assertFalse(sample['benefit_claimed'])
        self.assertIn('no_ground_truth', sample['benefit_reason'])

    def test_poll_in_other_epoch_or_route_discards_completion(self):
        owner = self.owner(localization_shadow='patch')
        with patch.object(owner, '_run_module', return_value=('candidate', 'sample', {}, 0.)):
            self.assertTrue(self.submit(owner))
            owner._worker.run()
            self.assertIsNone(self.poll(owner, epoch=4))
            self.assertEqual(self.poll(owner)['samples'], [])
            self.clock.t += 1.
            self.assertTrue(self.submit(owner))
            owner._worker.run()
            self.assertIsNone(self.poll(owner, frame_context=self.frame(route_id='203')))
            self.assertEqual(self.poll(owner)['samples'], [])

    def test_exceptions_are_report_only_and_redact_paths(self):
        owner = self.owner(icon_mask_shadow='structural')
        with patch.object(owner, '_run_module', side_effect=OSError('D:/private/user/token.json')):
            report = self.run_job(owner)
        sample = report['samples'][-1]
        self.assertEqual(sample['status'], 'error')
        self.assertEqual(sample['rawresult']['error_type'], 'OSError')
        self.assertNotIn('private', json.dumps(report))
        self.assertFalse(sample['benefit_claimed'])
        self.assertTrue(owner.close(0.))

    def test_over_budget_and_late_poll_do_not_claim_benefit(self):
        owner = self.owner(localization_shadow='layered')
        def slow(job, deadline):
            self.clock.t += .151
            return 'candidate', 'accepted', {'fix': {}}, 0.
        with patch.object(owner, '_run_module', side_effect=slow):
            sample = self.run_job(owner)['samples'][-1]
        self.assertEqual(sample['status'], 'budget_exceeded')
        self.assertGreater(sample['time']['computation_ms'], 150.)
        self.assertFalse(sample['benefit_claimed'])
        self.clock.t += 1.
        with patch.object(owner, '_run_module', return_value=('candidate', 'sample', {}, 0.)):
            self.assertTrue(self.submit(owner))
            owner._worker.run()
            self.clock.t += .76
            sample = self.poll(owner)['samples'][-1]
        self.assertEqual(sample['status'], 'stale')
        self.assertFalse(sample['benefit_claimed'])

    def test_bounded_samples_keep_totals_after_many_jobs(self):
        owner = self.owner(localization_shadow='layered')
        with patch.object(owner, '_run_module', return_value=('diagnostic', 'sample', {}, 0.)):
            for _ in range(40):
                report = self.run_job(owner)
                self.clock.t += 1.01
        self.assertEqual(len(report['samples']), 32)
        self.assertEqual(report['counts']['completed'], 40)
        self.assertEqual(report['modules']['localization_shadow']['counts']['completed'], 40)
        report['samples'].clear()
        owner._dirty = True
        self.assertEqual(len(self.poll(owner)['samples']), 32)

    def test_close_failure_retains_resources_and_blocks_new_owner(self):
        owner = self.owner(recovery_shadow='quarantine')
        worker = owner._worker
        worker.stop_ok = False
        self.assertFalse(owner.close(0.))
        self.assertIs(owner._worker, worker)
        blocked = self.owner(shell_shadow='local')
        self.assertIsNone(blocked._worker)
        self.assertFalse(self.submit(blocked))
        self.assertEqual(self.poll(blocked)['status'], 'owner_unavailable')
        worker.stop_ok = True
        self.assertTrue(owner.close(0.))
        next_owner = self.owner(recovery_shadow='quarantine')
        self.assertIsNotNone(next_owner._worker)

    def test_pause_cancels_pending_work_and_resume_keeps_rate_limit(self):
        owner = self.owner(recovery_shadow='quarantine')
        self.assertTrue(self.submit(owner))
        self.assertTrue(owner.pause())
        self.assertFalse(self.submit(owner))
        self.assertTrue(owner.resume())
        self.assertFalse(self.submit(owner))
        self.clock.t += 1.
        sample = self.run_job(owner)['samples'][-1]
        self.assertEqual(sample['reason'], 'anchor_required')

    def test_failed_pause_cannot_resume_and_old_completion_is_dropped(self):
        owner = self.owner(recovery_shadow='quarantine')
        self.assertTrue(self.submit(owner))
        worker = owner._worker
        worker.busy = True
        self.assertFalse(owner.pause(0.))
        self.assertFalse(owner.resume())
        self.assertFalse(self.submit(owner))
        worker.busy = False
        self.assertTrue(owner.pause(0.))
        self.assertTrue(owner.resume())
        self.assertTrue(owner.resume())
        self.assertIsNone(owner._pending)
        self.assertIsNone(owner._recovery)
        self.assertFalse(self.submit(owner))  # active重复resume不能绕过总1Hz。
        self.assertEqual(self.poll(owner)['samples'], [])

    def test_normal_mock_instances_do_not_form_a_global_singleton(self):
        first = self.owner(recovery_shadow='quarantine')
        second = self.owner(recovery_shadow='quarantine')
        self.assertIsNotNone(first._worker)
        self.assertIsNotNone(second._worker)
        self.assertIsNot(first._worker, second._worker)

    def test_roi_geometry_is_existing_1080p_only_and_rejections_have_no_copy(self):
        owner = self.owner(localization_shadow='layered')
        with patch('src.autopilot.aa_shadow._copy_roi') as copy_roi:
            self.image = np.zeros((720, 1280, 3), np.uint8)
            self.assertFalse(self.submit(owner, frame_context=self.frame(original_size=(1280, 720))))
            copy_roi.assert_not_called()
        from src.autopilot.aa_shadow import _copy_roi
        image = np.zeros((1080, 1920, 3), np.uint8)
        image[40:207, 61:228] = 47
        roi = _copy_roi(image, 83)
        self.assertEqual(roi.image.shape, (167, 167, 3))
        self.assertEqual(roi.center, (83.5, 83.))
        self.assertTrue((roi.image == 47).all())
        self.assertFalse(np.shares_memory(image, roi.image))
        self.assertFalse(roi.image.flags.writeable)

    def test_rejected_fix_position_is_diagnostic_not_position_comparison(self):
        owner = self.owner(localization_shadow='layered')
        raw = Fix((0., 0.), 1., self.clock.t, accepted=False, reason='ambiguous')
        result = Fix((100., 0.), 1., self.clock.t, accepted=True)
        with patch.object(owner, '_run_module', return_value=(
                'candidate', 'accepted', {'fix': result.to_dict()}, 0.)):
            sample = self.run_job(owner, original_fix=raw)['samples'][-1]
        self.assertTrue(sample['comparison']['baseline_available'])
        self.assertIsNone(sample['comparison']['position_delta_units'])
        self.assertEqual(sample['comparison']['baseline']['position'], [0., 0.])
        self.assertFalse(sample['benefit_claimed'])

    def test_map_units_are_passed_to_recovery_instead_of_assuming_felis(self):
        owner = AAShadowWorker(self.corridor, {'recovery_shadow': 'quarantine'},
            data_root=self.directory.name, epoch=3, units_per_meter=10.,
            clock=self.clock, worker_factory=Slot)
        self.owners.append(owner)
        self.run_job(owner)
        self.assertEqual(owner._recovery.config.units_per_meter, 10.)

    def test_recovery_requires_real_anchor_and_never_copies_images(self):
        owner = self.owner(recovery_shadow='quarantine')
        untrusted = Measurement(Point(0., 0.), 100., 'cached', self.context, False,
                                source='tp_observation_cache')
        with patch('src.autopilot.aa_shadow._copy_roi') as copy_roi:
            sample = self.run_job(owner, original_fix=Fix((0., 0.), 1., self.clock.t, accepted=True),
                              anchor=untrusted, anchor_frame=self.frame(
                                  frame_id='cached', captured_at=100.))['samples'][-1]
            copy_roi.assert_not_called()
        self.assertEqual(sample['reason'], 'anchor_required')
        self.assertFalse(sample['rawresult']['decision']['absolute_verified'])

    def test_recovery_quarantines_repeat_peaks_without_retiming_anchor(self):
        owner = self.owner(recovery_shadow='quarantine')
        anchor = Measurement(Point(0., 0.), 100., 'anchor', self.context, True)
        anchor_frame = self.frame(frame_id='anchor', captured_at=100.)
        for _ in range(3):
            original = Fix((1000., 1000.), 1., self.clock.t, accepted=True)
            sample = self.run_job(owner, original_fix=original, anchor=anchor,
                              anchor_frame=anchor_frame)['samples'][-1]
            self.assertEqual(sample['reason'], 'innovation_quarantined')
            self.assertEqual(sample['rawresult']['search']['reference_captured_at'], 100.)
            self.assertFalse(sample['rawresult']['decision']['absolute_verified'])
            self.assertFalse(sample['benefit_claimed'])
            self.clock.t += 1.

    def test_shell_missing_is_unavailable_and_visibility_is_explicit(self):
        owner = self.owner(shell_shadow='local')
        with patch('src.autopilot.aa_shadow._copy_roi') as copy_roi:
            sample = self.run_job(owner, visible_world=False)['samples'][-1]
            copy_roi.assert_not_called()
        self.assertEqual(sample['reason'], 'visibility_unknown')
        self.clock.t += 1.
        sample = self.run_job(owner, visible_world=True)['samples'][-1]
        self.assertEqual(sample['status'], 'unavailable')
        self.assertEqual(sample['reason'], 'template_missing')
        self.assertNotIn(self.directory.name, json.dumps(sample))

    def test_shell_loads_only_declared_manifest_and_keeps_local_candidates(self):
        owner = self.owner(shell_shadow='local')
        manifest = Path(self.directory.name) / 'models/icon-baselines/egg-shell-v1/manifest.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({'assets': {}}), encoding='utf-8')
        template = SimpleNamespace(mask=np.ones((17, 17), np.uint8), template_id='test')
        proposal = [((70., 80.), 100, 40, (60, 65, 20, 30))]
        verification = {'status': 'candidate', 'reason': 'local_verification',
                        'candidates': [{'center': [70., 80.], 'status': 'candidate'}]}
        with patch('src.autopilot.aa_shadow.load_template', return_value=template) as load, \
                patch('src.autopilot.aa_shadow._egg_shells', return_value=proposal) as propose, \
                patch('src.autopilot.aa_shadow.verify_candidates', return_value=verification) as verify:
            cold = self.run_job(owner, visible_world=True)['samples'][-1]
            self.assertEqual(cold['status'], 'warming')
            self.clock.t += 1.
            sample = self.run_job(owner, visible_world=True)['samples'][-1]
        load.assert_called_once_with(manifest)
        self.assertEqual(propose.call_args.args[0].shape, (193, 193, 3))
        self.assertEqual(propose.call_args.kwargs, {'world': False})
        self.assertEqual(verify.call_args.kwargs['visibility'], 'visible')
        self.assertEqual(verify.call_args.args[2], [(70., 80.)])
        self.assertEqual(sample['rawresult']['verification']['candidates'][0]['status'], 'candidate')
        self.assertFalse(sample['benefit_claimed'])

    def test_shell_same_frame_cold_load_preserves_source_and_budget(self):
        owner = self.owner(shell_shadow='local_same_frame')
        template = SimpleNamespace(template_id='same-frame')
        def load():
            self.clock.t += .02
            owner._template = template
        verification = {'status': 'candidate', 'reason': 'local_verification',
                        'candidates': [{'status': 'candidate'}]}
        with patch.object(owner, '_load_shell', side_effect=load), \
                patch('src.autopilot.aa_shadow._egg_shells', return_value=[((70., 80.), 100, 40, (60, 65, 20, 30))]), \
                patch('src.autopilot.aa_shadow.verify_candidates', return_value=verification):
            original_stamp = self.clock.t
            sample = self.run_job(owner, visible_world=True)['samples'][-1]
        self.assertEqual(sample['status'], 'candidate')
        self.assertEqual(sample['time']['captured_at'], original_stamp)
        self.assertAlmostEqual(sample['time']['cold_ms'], 20.)
        self.assertFalse(sample['benefit_claimed'])

    def test_shell_same_frame_cold_load_stops_before_proposals_when_invalid(self):
        for failure in ('budget', 'stale', 'cancelled'):
            with self.subTest(failure=failure):
                owner = self.owner(shell_shadow='local_same_frame')
                source = self.frame()
                if failure == 'stale':
                    self.clock.t += .74
                def load():
                    owner._template = SimpleNamespace(template_id='bounded')
                    self.clock.t += .151 if failure == 'budget' else .02
                    if failure == 'cancelled':
                        owner._generation += 1
                with patch.object(owner, '_load_shell', side_effect=load), \
                        patch('src.autopilot.aa_shadow._egg_shells') as propose, \
                        patch('src.autopilot.aa_shadow.verify_candidates') as verify:
                    self.assertTrue(self.submit(owner, visible_world=True, frame_context=source))
                    owner._worker.run()
                    sample = owner._worker.result
                    propose.assert_not_called()
                    verify.assert_not_called()
                self.assertEqual(sample['status'], {'budget': 'budget_exceeded',
                    'stale': 'stale', 'cancelled': 'cancelled'}[failure])
                self.assertEqual(sample['time']['captured_at'], source.captured_at)
                self.clock.t += 1.

    def test_feature_cache_factory_and_report_do_not_claim_same_window_cost(self):
        owner = self.owner(localization_shadow='feature_cache')
        model = SimpleNamespace(_tiles={(tx, ty): SimpleNamespace(
            descriptors=np.zeros((1, 128), np.float32)) for tx in range(2) for ty in range(2)},
            last_diagnostics={'cache_hit': True, 'gather_ms': .1})
        with patch('src.autopilot.aa_shadow.FeatureCachedSiftLocalizer', return_value=model) as factory:
            cold = self.run_job(owner)['samples'][-1]
            self.assertEqual(cold['reason'], 'cold_initialization')
            self.clock.t += 1.
            original = Fix((0., 0.), 1., self.clock.t, accepted=True, elapsed=.01)
            model.locate_roi = Mock(return_value=original)
            sample = self.run_job(owner, original_fix=original)['samples'][-1]
        factory.assert_called_once()
        self.assertEqual(sample['status'], 'candidate')
        self.assertEqual(model.locate_roi.call_args.args[0].image.shape, (167, 167, 3))
        self.assertEqual(model.locate_roi.call_args.args[0].center, (83.5, 83.))
        self.assertTrue(sample['rawresult']['diagnostics']['cache_hit'])
        self.assertIsNone(sample['comparison']['computation_delta_ms'])
        self.assertFalse(sample['comparison']['same_candidate_set_verified'])
        self.assertEqual(sample['comparison']['reason'], 'independent_search_window_not_cache_ab')
        self.assertFalse(sample['benefit_claimed'])

    def test_feature_cache_tile_eviction_releases_old_merged_arrays(self):
        from src.autopilot.aa_feature_cache import FeatureCachedSiftLocalizer
        from src.autopilot.localizer import _Tile
        owner = self.owner(localization_shadow='feature_cache')
        model = FeatureCachedSiftLocalizer(self.corridor)
        model._tiles[0, 0] = _Tile(np.array([[10., 10.]], np.float32),
                                   np.ones((1, 128), np.float32))
        model._gather(0., 0., 100., 100.)
        owner._models['localization_shadow'] = model
        self.assertGreater(model.cache_stats()['bytes'], 0)
        with patch('src.autopilot.aa_shadow.MAX_CACHED_TILES', 1), \
                patch.object(owner, '_tile_plan', return_value=(((1, 1),), None)):
            sample = self.run_job(owner)['samples'][-1]
        self.assertEqual(sample['reason'], 'cold_tile')
        self.assertNotIn((0, 0), model._tiles)
        self.assertEqual(model.cache_stats()['bytes'], 0)

    def test_feature_cache_pause_releases_merged_arrays(self):
        from src.autopilot.aa_feature_cache import FeatureCachedSiftLocalizer
        from src.autopilot.localizer import _Tile
        owner = self.owner(localization_shadow='feature_cache')
        model = FeatureCachedSiftLocalizer(self.corridor)
        model._tiles[0, 0] = _Tile(np.array([[10., 10.]], np.float32),
                                   np.ones((1, 128), np.float32))
        model._gather(0., 0., 100., 100.)
        self.assertGreater(model.cache_stats()['bytes'], 0)
        owner._models['localization_shadow'] = model
        self.assertTrue(owner.pause())
        self.assertEqual(model.cache_stats()['bytes'], 0)
        self.assertTrue(owner.resume())

    def test_localizers_construct_separate_sift_instances_with_bounded_cold_steps(self):
        owner = self.owner(localization_shadow='patch', icon_mask_shadow='structural')
        models = []
        class FakeModel:
            def __init__(self, corridor, **options):
                self.corridor = corridor
                self._tiles = {}
                self.sift = self
                self.last_diagnostics = {}
                self.prepared = []
                models.append(self)

            def _tile(self, x, y):
                self.prepared.append((x, y))
                self._tiles[x, y] = SimpleNamespace(descriptors=np.zeros((1, 128), np.float32))

            def locate_roi(self, roi, stamp, **options):
                return Fix((0., 0.), 1., stamp, accepted=True)
        with patch('src.autopilot.aa_shadow.AAPatchLocalizer', FakeModel), \
                patch('src.autopilot.aa_shadow.StructuralSiftLocalizer', FakeModel):
            for _ in range(8):
                sample = self.run_job(owner)['samples'][-1]
                self.assertLessEqual(sample['rawresult'].get('prepared_tiles', 0), 1)
                self.clock.t += 1.
        self.assertEqual(len(models), 2)
        self.assertIsNot(models[0]._tiles, models[1]._tiles)
        self.assertTrue(all(not model.corridor.image.flags.writeable for model in models))
        self.assertTrue(self.corridor.image.flags.writeable)


if __name__ == '__main__':
    unittest.main()
