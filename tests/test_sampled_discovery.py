"""只读采样后处理合同：临时合成 PNG、FakeModel；不截图、不启动服务。"""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.inference.contracts import BackendEvidence, InferenceResult, Timing
from src.perception import egg_trial
from src.perception import sampled_discovery as replay
from src.perception.selection import POLICY
from tools import sample_egg_frames as sampler


class FakeModel:
    def __init__(self, *, failure=False):
        self.failure = failure
        self.closed = False

    @property
    def status(self):
        return dict(available=True, initialization='ready')

    def initialize(self):
        return True

    def infer(self, tensor, context):
        if self.failure:
            raise RuntimeError('fixture inference error')
        return InferenceResult('ok', dict(classes=['egg', 'other_icon', 'background'],
            scores=[.96, .02, .02], classification=dict(class_id=0, label='egg', score=.96)),
            context, dict(model_id='fixture'), BackendEvidence('mock'), Timing())

    def close(self):
        self.closed = True


class SampledDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.data = self.root / 'source', self.root / 'data'
        self.source.mkdir()
        (self.data / 'assets' / 'map').mkdir(parents=True)
        self.map = dict(name='只读测试图', boundary=[[0, 0], [100, 0], [100, 100], [0, 100]],
                        world_size=[100, 100], minimap={'radius_m': 60}, bosses=[],
                        base_image='missing.png', ignored_private_metadata='do not copy')
        (self.data / 'assets' / 'map' / 'fixture.json').write_text(json.dumps(self.map), encoding='utf-8')
        (self.data / 'configs').mkdir()
        (self.data / 'configs' / 'token.json').write_text('must remain unread', encoding='utf-8')
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        self.frame[90:110, 160:175] = (230, 230, 230)
        ok, image = cv2.imencode('.png', self.frame)
        self.assertTrue(ok)
        raw = image.tobytes()
        self.doc = dict(mode='mock', frame_size=[1920, 1080], planned_frames=3, saved_frames=3,
                        complete=True, capture_clock='perf_counter', window_identity={'kind': 'mock'}, frames=[])
        for i in range(3):
            name = f'frame-{i}.png'
            (self.source / name).write_bytes(raw)
            self.doc['frames'].append(dict(status='saved', full_frame=name, full_frame_sha256=replay.digest(raw),
                capture_timestamp=100. + i * .25, capture_time_unix=1700000100. + i * .25,
                sequence=i + 1, capture_status={'frame_age_ms': 0.}))
        self.save_source()
        self.stack = self.enterContext(ExitStack())
        self.stack.enter_context(patch('src.image.actual_special_kibo.ActualSpecialKiboDetector',
                                       return_value=Mock(detect=Mock(return_value=[]))))
        for name in ('detect_special_minimap', 'detect_egg_minimap', 'detect_egg_world', 'detect_world_marker'):
            self.stack.enter_context(patch(f'src.image.minimap_special_icon.{name}', return_value=[]))
        self.stack.enter_context(patch('src.inference.local_models.metadata.version', return_value='1.0'))

    def save_source(self):
        (self.source / 'summary.json').write_text(json.dumps(self.doc), encoding='utf-8')

    def run_mode(self, mode='existing', **options):
        return replay.recognize_samples(self.source, self.root / ('result-' + mode), mode=mode,
                                       data_root=self.data, map_id='fixture', **options)

    def model(self, *, failure=False, close=False):
        directory = self.data / 'models' / 'perception' / 'fixture-model'
        directory.mkdir(parents=True)
        _, mask = cv2.imencode('.png', np.full((2, 2), 255, np.uint8))
        artifacts = []
        for name, role, raw in (('model.xml', 'model', b'fake-model'), ('weights.bin', 'weights', b'fake-weights'),
                                ('mask.png', 'foreground_mask', mask.tobytes())):
            (directory / name).write_bytes(raw)
            artifacts.append(dict(path=name, role=role, bytes=len(raw), sha256=replay.digest(raw)))
        manifest = dict(schema=1, model_id='fixture', version='1.0.0', task='classification', adapter='icon_classifier',
            artifacts=artifacts, input=dict(name='image', shape=[1, 3, 32, 32], dtype='float32', layout='NCHW',
            color='RGB', preprocessing='icon-letterbox-v1'), outputs=[dict(name='logits', shape=[1, 3], dtype='float32')],
            classes=['egg', 'other_icon', 'background'], provenance=dict(foreground_mask=dict(
                mode='candidate_foreground_v1', sha256=artifacts[-1]['sha256'], size=[2, 2])),
            evaluation=dict(status='development', production_approved=False))
        (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        model = FakeModel(failure=failure)
        original = self.processor_class = egg_trial.EggTrialProcessor
        self.stack.enter_context(patch.object(egg_trial, 'EggTrialProcessor',
            side_effect=lambda path, **kw: original(path, model_factory=lambda _: model, **kw)))
        self.stack.enter_context(patch.object(egg_trial, 'icon_proposals', return_value=[dict(
            center=[130.5, 110.], bbox=[115, 94, 32, 32], source='white_component')]))
        self.stack.enter_context(patch.object(egg_trial, 'classify_minimap_candidate', return_value='egg'))
        self.stack.enter_context(patch.object(egg_trial, 'egg_candidate_evidence',
                                             return_value=dict(shell=True, conflict=None)))
        if close:
            self.stack.enter_context(patch('src.perception.trial_session.EggTrialSession.close', return_value=False))
        return model

    def test_original_capture_times_hashes_and_policy_are_preserved(self):
        model = self.model()
        before = {p.name: p.read_bytes() for p in self.source.iterdir()}
        result = self.run_mode('eggtrial', model_ref='fixture-model')
        self.assertEqual(result['processing_status'], 'complete', result['error'])
        self.assertTrue(model.closed)
        self.assertTrue(result['source_unchanged'])
        self.assertEqual(result['counts']['collected_frames'], 3)
        self.assertEqual(result['counts']['submitted_frames'], 2)
        self.assertEqual(result['counts']['processor_complete_frames'], 2)
        self.assertEqual(result['counts']['consumed_frames'], 2)
        self.assertEqual(result['counts']['confirmed_observations'], 1)
        self.assertEqual(result['counts']['applied_model_observations'], 1)
        self.assertEqual(result['counts']['recorded_egg_observations'], 1)
        self.assertEqual(result['clock_mapping']['policy'], POLICY)
        self.assertEqual(POLICY['max_source_age'], .75)
        self.assertEqual(POLICY['cadence_seconds'], .35)
        run = Path(result['run_directory'])
        egg = json.loads((run / 'eggs.json').read_text(encoding='utf-8'))['eggs'][0]
        proof = egg['recognition']
        self.assertEqual(proof['source']['captured_at'], 100.5)
        self.assertEqual(proof['source']['observation_time'], 1700000100.5)
        self.assertIsNone(proof['source']['pose'])
        self.assertIsNone(proof['source']['pose_error'])
        self.assertIs(proof['source']['pose_verified'], False)
        self.assertIsNone(egg['world_estimate'])
        self.assertTrue(proof['temporal']['shell_witness_frame_ids'])
        self.assertTrue(all(hit['shell_witness'] for hit in proof['temporal']['history']))
        self.assertEqual({p.name: p.read_bytes() for p in self.source.iterdir()}, before)
        from viewer.data import ViewerData
        viewer = ViewerData(result['result_root'], create_baseline=False)
        eggs = viewer.all_eggs('fixture')
        self.assertEqual(eggs['count'], 1)
        self.assertEqual(eggs['located_count'], 0)
        self.assertEqual(eggs['eggs'][0]['evidence_image']['status'], 'available')
        self.assertEqual(len(viewer.trial_discoveries('fixture')['runs'][0]['tracks']), 1)
        self.assertIsNone(viewer.last_result('fixture')['result'])
        self.assertEqual(viewer.report_index('fixture')['runs'][0]['status'], 'readonly_sampling_complete')
        patrol = Path(result['run_directory']).parent / 'older-patrol'
        patrol.mkdir()
        (patrol / 'summary.json').write_text(json.dumps(dict(run_id='older-patrol', map_id='fixture',
            finalized=True, finished_at='2026-01-01T00:00:00Z', status='complete')), encoding='utf-8')
        self.assertEqual(ViewerData(result['result_root'], create_baseline=False).last_result('fixture')['result']['run_id'],
                         'older-patrol')

    def test_existing_loads_no_model_and_copies_only_minimal_map(self):
        with patch.object(egg_trial, 'EggTrialProcessor', side_effect=AssertionError('不能加载模型')):
            result = self.run_mode()
        self.assertEqual(result['processing_status'], 'complete', result['error'])
        copied = json.loads((Path(result['result_root']) / 'assets' / 'map' / 'fixture.json').read_text(encoding='utf-8'))
        self.assertEqual(set(copied), {'name', 'boundary', 'world_size', 'minimap', 'bosses'})
        self.assertFalse(result['map_metadata']['basemap_source_present'])
        self.assertFalse((Path(result['result_root']) / 'configs').exists())
        self.assertTrue((Path(result['run_directory']) / 'egg_evidence').is_dir())
        self.assertEqual(result['counts']['submitted_frames'], 0)
        self.assertEqual(result['processed_source_frames'], 3)

    def test_shadow_keeps_legacy_records_and_trial_evidence_separate(self):
        self.model()
        with patch('src.image.minimap_special_icon.detect_egg_minimap', return_value=[((170., 123.), 1.)]):
            existing = self.run_mode()
            shadow = self.run_mode('shadow', model_ref='fixture-model')
        self.assertEqual(shadow['processing_status'], 'complete', shadow['error'])
        self.assertEqual(existing['counts']['recorded_egg_observations'], shadow['counts']['recorded_egg_observations'])
        self.assertEqual(shadow['counts']['applied_model_observations'], 0)
        self.assertEqual(shadow['counts']['confirmed_observations'], 1)
        eggs = json.loads((Path(shadow['run_directory']) / 'eggs.json').read_text(encoding='utf-8'))['eggs']
        self.assertTrue(eggs)
        self.assertTrue(all('recognition' not in egg for egg in eggs))

    def test_model_error_is_failure_with_no_legacy_fallback(self):
        self.model(failure=True)
        with patch('src.image.minimap_special_icon.detect_egg_minimap', return_value=[((170., 123.), 1.)]):
            result = self.run_mode('eggtrial', model_ref='fixture-model')
        self.assertEqual(result['processing_status'], 'incomplete')
        self.assertIn('模型识别失败', result['error'])
        self.assertEqual(result['counts']['formal_egg_records'], 0)
        self.assertTrue(result['closed_cleanly'])
        trial = json.loads((Path(result['run_directory']) / 'perception_trial' / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(trial['status'], 'unavailable')

    def test_missing_model_writes_failure_report_and_empty_standard_store(self):
        result = self.run_mode('eggtrial', model_ref='missing')
        self.assertEqual(result['processing_status'], 'incomplete')
        self.assertIn('模型', result['error'])
        run = Path(result['run_directory'])
        self.assertEqual(json.loads((run / 'eggs.json').read_text())['eggs'], [])
        self.assertTrue((run / 'summary.json').is_file())
        self.assertTrue((run / 'perception_trial' / 'summary.json').is_file())

    def test_close_failure_is_reported_without_flush_or_blocking_diagnostics(self):
        self.model(close=True)
        with patch('src.perception.trial_session.EggTrialSession.flush', side_effect=AssertionError('关闭未确认不能flush')):
            result = self.run_mode('eggtrial', model_ref='fixture-model')
        self.assertFalse(result['closed_cleanly'])
        self.assertEqual(result['processing_status'], 'incomplete')
        self.assertIn('关闭未确认', result['error'])

    def test_partial_sampling_processes_saved_only_and_remains_incomplete(self):
        self.doc['frames'][1] = dict(status='missing_frame')
        self.doc.update(saved_frames=2, complete=False)
        self.save_source()
        result = self.run_mode()
        self.assertEqual(result['processing_status'], 'incomplete')
        self.assertEqual(result['processed_source_frames'], 2)
        self.assertEqual(result['counts']['collected_frames'], 2)

    def test_source_hash_mismatch_is_rejected_before_decoding(self):
        self.doc['frames'][0]['full_frame_sha256'] = '0' * 64
        self.save_source()
        with patch.object(replay, 'read_frame', side_effect=AssertionError('不得解码')):
            result = self.run_mode()
        self.assertEqual(result['processing_status'], 'incomplete')
        self.assertIn('SHA-256', result['error'])

    def test_source_change_during_replay_is_reported(self):
        original = replay.flush_journal
        def changed(journal, directory):
            original(journal, directory)
            (self.source / 'frame-0.png').write_bytes(b'changed')
        with patch.object(replay, 'flush_journal', side_effect=changed):
            result = self.run_mode()
        self.assertFalse(result['source_unchanged'])
        self.assertEqual(result['processing_status'], 'incomplete')
        self.assertIn('处理期间改变', result['error'])

    def test_old_sources_without_declared_hash_are_hashed_from_actual_bytes(self):
        for row in self.doc['frames']:
            row.pop('full_frame_sha256')
        self.save_source()
        _, _, _, hashes = replay.read_sources(self.source)
        self.assertEqual(hashes['frame-0.png'], hashlib.sha256((self.source / 'frame-0.png').read_bytes()).hexdigest())

    def test_invalid_times_frame_count_and_traversal_fail(self):
        cases = [lambda: self.doc['frames'][0].update(capture_time_unix=None),
                 lambda: self.doc['frames'][1].update(capture_timestamp=100.),
                 lambda: self.doc['frames'][1].update(sequence=1),
                 lambda: self.doc['frames'][0].update(full_frame='../outside.png'),
                 lambda: self.doc.update(frames=self.doc['frames'] * 9, planned_frames=27),
                 lambda: self.doc['frames'][0].update(capture_status={'frame_age_ms': -1})]
        original = json.dumps(self.doc)
        for change in cases:
            with self.subTest(change=change):
                self.doc = json.loads(original)
                change()
                self.save_source()
                with self.assertRaises(ValueError):
                    replay.read_sources(self.source)

    def test_output_is_exclusive_and_never_inside_source_or_protected_data(self):
        for output in (self.source, self.source / 'new', self.data / 'configs' / 'new', self.root):
            with self.subTest(output=output), self.assertRaises((ValueError, FileExistsError)):
                replay.validate_request(self.source, output, mode='existing', data_root=self.data, map_id='fixture')
        result = self.run_mode()
        with self.assertRaises(FileExistsError):
            self.run_mode()
        self.assertTrue(Path(result['run_directory']).is_dir())

    def test_replay_clock_counts_actual_elapsed_and_original_age_without_restamping(self):
        host = Mock()
        host.perf_counter.return_value = 20.
        computing = replay.ReplayClock(computing=True, host=host)
        recorded = replay.ReplayClock(host=host)
        row = dict(capture_timestamp=123.25, capture_time_unix=1700000123.25,
                   capture_status={'frame_age_ms': 80})
        computing.set_frame(row)
        recorded.set_frame(row)
        host.perf_counter.return_value = 20.5
        self.assertAlmostEqual(computing.perf_counter(), 123.83)
        self.assertAlmostEqual(computing.time(), 1700000123.83)
        self.assertEqual(recorded.perf_counter(), row['capture_timestamp'])
        self.assertEqual(recorded.time(), row['capture_time_unix'])
        host.perf_counter.return_value = 20.8
        self.assertGreater(computing.perf_counter() - row['capture_timestamp'], POLICY['max_source_age'])

    def test_original_age_can_make_submission_stale(self):
        self.model()
        for row in self.doc['frames']:
            row['capture_status']['frame_age_ms'] = 900.
        self.save_source()
        result = self.run_mode('eggtrial', model_ref='fixture-model')
        self.assertEqual(result['processing_status'], 'complete', result['error'])
        self.assertEqual(result['counts']['submitted_frames'], 0)
        self.assertEqual(result['counts']['confirmed_observations'], 0)

    def test_processor_discard_is_not_counted_as_complete(self):
        self.model()
        def discard(processor, job, started):
            raise egg_trial._Discard('fixture_budget_exceeded')
        with patch.object(self.processor_class, '_guard', discard):
            result = self.run_mode('eggtrial', model_ref='fixture-model')
        self.assertEqual(result['processing_status'], 'complete', result['error'])
        self.assertEqual(result['counts']['submitted_frames'], 2)
        self.assertEqual(result['counts']['processor_complete_frames'], 0)
        self.assertEqual(result['counts']['consumed_frames'], 2)
        self.assertEqual(result['counts']['confirmed_observations'], 0)

    def test_source_disappears_after_validation_and_leaves_explicit_failure(self):
        original = replay.read_frame
        def disappeared(source, row, expected):
            (source / row['full_frame']).unlink()
            return original(source, row, expected)
        with patch.object(replay, 'read_frame', side_effect=disappeared):
            result = self.run_mode()
        self.assertEqual(result['processing_status'], 'incomplete')
        self.assertIn('FileNotFoundError', result['error'])
        self.assertFalse(result['source_unchanged'])

    def test_worker_wait_is_bounded_without_changing_production_policy(self):
        self.model()
        with patch('src.perception.trial_session.EggTrialSession.poll'), patch.object(replay, 'WAIT_SECONDS', 0.):
            result = self.run_mode('eggtrial', model_ref='fixture-model')
        self.assertEqual(result['processing_status'], 'incomplete')
        self.assertIn('TimeoutError', result['error'])
        self.assertEqual(POLICY['max_source_age'], .75)
        self.assertEqual(POLICY['max_job_seconds'], .15)

    def test_resource_context_restores_priority_affinity_environment_on_failure(self):
        process = Mock()
        process.cpu_affinity.return_value = [2, 3]
        process.nice.return_value = 32
        with patch('psutil.Process', return_value=process), patch.dict(os.environ, {'OMP_NUM_THREADS': '7'}):
            with self.assertRaisesRegex(RuntimeError, 'fixture'):
                with replay.computation_limits():
                    self.assertEqual(os.environ['OMP_NUM_THREADS'], '1')
                    raise RuntimeError('fixture')
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '7')
        self.assertEqual(process.cpu_affinity.call_args.args, ([2, 3],))
        self.assertEqual(process.nice.call_args.args, (32,))

    def test_sampler_defaults_and_bad_selection_never_capture(self):
        args = sampler.parser().parse_args([])
        self.assertIsNone(args.recognize)
        self.assertFalse(args.real)
        for arguments in (['--recognize', 'eggtrial'], ['--model-ref', 'fixture'],
                          ['--recognize', 'existing', '--data-root', str(self.data), '--map-id', 'fixture', '--model-ref', 'x']):
            with self.subTest(arguments=arguments), patch.object(sampler, 'sample_frames') as capture:
                with self.assertRaises(SystemExit):
                    sampler.main(arguments)
                capture.assert_not_called()

    def test_replay_only_uses_original_source_without_sampler(self):
        with patch.object(sampler, 'sample_frames', side_effect=AssertionError('不得采样')):
            code = sampler.main(['--offline', str(self.source), '--replay-only', '--recognize', 'existing',
                '--data-root', str(self.data), '--map-id', 'fixture', '--result-root', str(self.root / 'cli')])
        self.assertEqual(code, 0)

    def test_sampler_refuses_postprocessing_before_confirmed_capture_close(self):
        result = dict(mode='mock', saved_frames=1, planned_frames=1, complete=False,
                      stop_reason='earlier_error', capture_closed=False)
        with patch.object(sampler, 'sample_frames', return_value=result), \
             patch.object(replay, 'recognize_samples') as recognize:
            code = sampler.main(['--recognize', 'existing', '--data-root', str(self.data), '--map-id', 'fixture',
                '--output', str(self.root / 'sample'), '--result-root', str(self.root / 'cli')])
        self.assertEqual(code, 2)
        recognize.assert_not_called()


if __name__ == '__main__':
    unittest.main()
