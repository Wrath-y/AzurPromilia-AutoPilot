"""camera_up 仅采样声明合同；合成临时帧和替身，不采集游戏或加载识别模型。"""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from tools import sample_egg_frames as sampler


class FakeClock:
    def __init__(self):
        self.now = 100.

    def perf_counter(self):
        return self.now

    def time(self):
        return 1800000000. + self.now

    def sleep(self, seconds):
        self.now += max(0., seconds)


class CameraUpSamplingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.clock = FakeClock()

    def sample(self, name='sample', **metadata):
        source = sampler.MockSource(self.clock)
        with patch.object(source, 'close', wraps=source.close) as close:
            result = sampler.sample_frames(source, self.root / name, seconds=.25,
                                           clock=self.clock, **metadata)
        close.assert_called_once_with()
        self.assertTrue(result['complete'], result['stop_reason'])
        self.assertEqual(result, json.loads((self.root / name / 'summary.json').read_text(encoding='utf-8')))
        return result

    def manifest(self, name='source', **metadata):
        directory = self.root / name
        directory.mkdir()
        doc = {'planned_frames': 1, 'capture_clock': 'perf_counter',
               'frames': [{'file': 'not-read.png', 'capture_timestamp': 10.}], **metadata}
        (directory / 'summary.json').write_text(json.dumps(doc), encoding='utf-8')
        return directory

    def old_chain(self):
        # CLI 守门测试只观察是否调用旧链，禁止进入真实识别。
        module = ModuleType('src.perception.sampled_discovery')
        module.validate_request = Mock()
        module.recognize_samples = Mock(return_value={
            'result_root': str(self.root / 'result'), 'run_directory': str(self.root / 'result/run'),
            'kind': 'fixture', 'status': 'readonly_sampling_complete', 'error': None,
            'counts': {}, 'processing_status': 'complete'})
        return module

    def cli(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = sampler.main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_default_mode_remains_unknown_and_schema_is_compatible(self):
        args = sampler.parser().parse_args([])
        self.assertIsNone(args.minimap_mode)
        self.assertIsNone(args.map_id)
        self.assertIsNone(args.sample_scenario)
        self.assertIsNone(args.recognize)
        self.assertFalse(args.real)
        result = self.sample()
        self.assertEqual(result['schema'], 1)
        for key in ('minimap_mode', 'map_id', 'sample_scenario', 'mode_basis'):
            self.assertIsNone(result[key])
            self.assertNotIn(key, result['frames'][0])
        self.assertFalse(result['input_control'])
        self.assertFalse(result['navigation_started'])
        self.assertFalse(result['temporal_detection']['enabled'])

    def test_declared_modes_and_scenarios_are_shared_without_changing_frame_evidence(self):
        for mode in ('north_up', 'camera_up'):
            for scenario in ('stationary_turn', 'icon_dense_turn', 'moving_turn'):
                with self.subTest(mode=mode, scenario=scenario):
                    name = mode + '-' + scenario
                    result = self.sample(name, minimap_mode=mode, map_id='felis', sample_scenario=scenario)
                    self.assertEqual(result['minimap_mode'], mode)
                    self.assertEqual(result['map_id'], 'felis')
                    self.assertEqual(result['sample_scenario'], scenario)
                    self.assertEqual(result['mode_basis'], 'user_declared_unverified')
                    row = result['frames'][0]
                    for key in ('minimap_mode', 'map_id', 'sample_scenario', 'mode_basis'):
                        self.assertNotIn(key, row)
                    self.assertEqual(row['capture_timestamp'], 100.)
                    self.assertEqual(row['capture_time_unix'], 1800000100.)
                    self.assertEqual(row['capture_time_basis'], 'mock_generation')
                    raw = (self.root / name / row['full_frame']).read_bytes()
                    self.assertEqual(row['full_frame_sha256'], hashlib.sha256(raw).hexdigest())
                    self.assertTrue(result['capture_closed'])

    def test_sampling_map_and_scenario_do_not_imply_known_orientation(self):
        result = self.sample(map_id='felis', sample_scenario='moving_turn')
        self.assertEqual(result['map_id'], 'felis')
        self.assertEqual(result['sample_scenario'], 'moving_turn')
        self.assertIsNone(result['minimap_mode'])
        self.assertIsNone(result['mode_basis'])

    def test_invalid_declarations_fail_before_source_read_or_output(self):
        cases = ({'minimap_mode': 'northup'}, {'minimap_mode': 'unknown'},
                 {'minimap_mode': []}, {'sample_scenario': 'automatic'},
                 {'map_id': ''}, {'map_id': '   '}, {'map_id': 12},
                 {'map_id': 'x' * 129}, {'map_id': 'map\nname'})
        for options in cases:
            with self.subTest(options=options):
                source = Mock(mode='mock')
                output = self.root / 'rejected'
                with self.assertRaises(ValueError):
                    sampler.sample_frames(source, output, **options)
                source.read.assert_not_called()
                self.assertFalse(output.exists())

    def test_cli_choices_reject_unknown_values_before_source_creation(self):
        for arguments in (['--minimap-mode', 'unknown'], ['--sample-scenario', 'automatic']):
            with self.subTest(arguments=arguments), patch.object(sampler, 'MockSource') as source, \
                    patch.object(sampler, 'RealSource') as real:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    sampler.main(arguments)
                source.assert_not_called()
                real.assert_not_called()

    def test_default_cli_and_map_only_sampling_keep_capture_defaults(self):
        result = dict(mode='mock', saved_frames=24, planned_frames=24, complete=True, stop_reason=None)
        for arguments, map_id in (([], None), (['--map-id', 'felis'], 'felis')):
            with self.subTest(arguments=arguments), patch.object(sampler, 'RealSource') as real, \
                    patch.object(sampler, 'sample_frames', return_value=result) as capture:
                code, _, stderr = self.cli(['--output', str(self.root / 'unused'), *arguments])
                self.assertEqual(code, 0, stderr)
                self.assertIsInstance(capture.call_args.args[0], sampler.MockSource)
                self.assertEqual(capture.call_args.kwargs, dict(seconds=6., fps=4., disk_mb=192,
                    memory_mb=96, minimap_mode=None, map_id=map_id, sample_scenario=None))
                real.assert_not_called()
                self.assertEqual(stderr, '')

    def test_camera_up_cli_records_declarations_and_prints_manual_setting_notice(self):
        chain = self.old_chain()
        result = dict(mode='real', saved_frames=24, planned_frames=24, complete=True, stop_reason=None)
        with patch.dict(sys.modules, {'src.perception.sampled_discovery': chain}), \
                patch.object(sampler, 'RealSource') as real, \
                patch.object(sampler, 'sample_frames', return_value=result) as capture:
            code, _, stderr = self.cli(['--real', '--hwnd', '42', '--backend', 'gdi',
                '--output', str(self.root / 'unused'), '--minimap-mode', 'camera_up',
                '--map-id', 'felis', '--sample-scenario', 'stationary_turn'])
        self.assertEqual(code, 0, stderr)
        real.assert_called_once_with(42, backend='gdi')
        self.assertEqual(capture.call_args.kwargs['minimap_mode'], 'camera_up')
        self.assertEqual(capture.call_args.kwargs['map_id'], 'felis')
        self.assertEqual(capture.call_args.kwargs['sample_scenario'], 'stationary_turn')
        for notice in ('未经验证', '镜头朝向', 'A 方案', '锁定方向', '4Hz', '控制延迟'):
            self.assertIn(notice, stderr)
        chain.validate_request.assert_not_called()
        chain.recognize_samples.assert_not_called()

    def test_offline_inherits_declarations_and_preserves_source_bytes_times_and_hashes(self):
        original = self.sample('source', minimap_mode='camera_up', map_id='felis', sample_scenario='icon_dense_turn')
        directory = self.root / 'source'
        before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob('*') if p.is_file()}
        source = sampler.OfflineSource(directory)
        result = sampler.sample_frames(source, self.root / 'copy', clock=self.clock)
        self.assertTrue(result['complete'])
        for key in ('minimap_mode', 'map_id', 'sample_scenario', 'mode_basis'):
            self.assertEqual(result[key], original[key])
        for key in ('capture_timestamp', 'capture_time_unix', 'capture_time_basis',
                    'capture_clock', 'sequence', 'full_frame_sha256', 'minimap_sha256'):
            self.assertEqual(result['frames'][0][key], original['frames'][0][key])
        self.assertEqual(before, {p.relative_to(directory): p.read_bytes()
                                  for p in directory.rglob('*') if p.is_file()})

    def test_old_offline_missing_null_and_unknown_modes_stay_unknown(self):
        for index, metadata in enumerate(({}, {'minimap_mode': None}, {'minimap_mode': 'unknown'})):
            with self.subTest(metadata=metadata):
                source = sampler.OfflineSource(self.manifest(str(index), **metadata))
                result = sampler.sample_frames(source, self.root / ('copy-' + str(index)), clock=self.clock)
                self.assertIsNone(result['minimap_mode'])
                self.assertIsNone(result['mode_basis'])
                self.assertFalse(result['complete'])
                self.assertEqual(result['frames'][0]['status'], 'missing_frame')

    def test_offline_declared_conflicts_and_unknown_relabeling_fail_before_read_or_output(self):
        cases = [({'minimap_mode': 'north_up'}, {'minimap_mode': 'camera_up'}),
                 ({'minimap_mode': 'camera_up'}, {'minimap_mode': 'north_up'}),
                 ({}, {'minimap_mode': 'camera_up'}), ({}, {'minimap_mode': 'north_up'}),
                 ({'map_id': 'felis'}, {'map_id': 'other'}),
                 ({'sample_scenario': 'moving_turn'}, {'sample_scenario': 'stationary_turn'})]
        for index, (original, requested) in enumerate(cases):
            with self.subTest(original=original, requested=requested):
                directory = self.manifest(str(index), **original)
                before = (directory / 'summary.json').read_bytes()
                source = sampler.OfflineSource(directory)
                with patch.object(source, 'read') as read, self.assertRaisesRegex(ValueError, '不能改写源'):
                    sampler.sample_frames(source, self.root / 'rejected', **requested)
                read.assert_not_called()
                self.assertFalse((self.root / 'rejected').exists())
                self.assertEqual((directory / 'summary.json').read_bytes(), before)

    def test_offline_accepts_matching_declarations_and_missing_map_scenario(self):
        source = sampler.OfflineSource(self.manifest(minimap_mode='north_up'))
        result = sampler.sample_frames(source, self.root / 'copy', clock=self.clock,
            minimap_mode='north_up', map_id='felis', sample_scenario='stationary_turn')
        self.assertEqual(result['minimap_mode'], 'north_up')
        self.assertEqual(result['map_id'], 'felis')
        self.assertEqual(result['sample_scenario'], 'stationary_turn')
        self.assertEqual(result['mode_basis'], 'user_declared_unverified')

    def test_offline_cli_conflicts_fail_before_sampler_or_output(self):
        for index, mode in enumerate(('north_up', None)):
            with self.subTest(mode=mode):
                directory = self.manifest(str(index), minimap_mode=mode)
                output = self.root / ('rejected-' + str(index))
                with patch.object(sampler, 'sample_frames') as capture, \
                        patch.object(sampler.OfflineSource, 'read') as read:
                    code, _, stderr = self.cli(['--offline', str(directory), '--output', str(output),
                                                '--minimap-mode', 'camera_up'])
                self.assertEqual(code, 2)
                self.assertIn('不能改写源', stderr)
                capture.assert_not_called()
                read.assert_not_called()
                self.assertFalse(output.exists())

    def test_camera_up_all_old_recognize_modes_fail_before_capture_or_output(self):
        for mode in ('existing', 'shadow', 'eggtrial'):
            with self.subTest(mode=mode):
                chain = self.old_chain()
                output, result_root = self.root / 'sample', self.root / 'result'
                arguments = ['--real', '--hwnd', '42', '--minimap-mode', 'camera_up', '--recognize', mode,
                             '--data-root', str(self.root), '--map-id', 'felis',
                             '--output', str(output), '--result-root', str(result_root)]
                if mode != 'existing':
                    arguments += ['--model-ref', 'unused']
                with patch.dict(sys.modules, {'src.perception.sampled_discovery': chain}), \
                        patch.object(sampler, 'RealSource') as real, \
                        patch.object(sampler, 'sample_frames') as capture:
                    code, _, stderr = self.cli(arguments)
                self.assertEqual(code, 2)
                self.assertIn('仅支持 north_up/unknown', stderr)
                real.assert_not_called()
                capture.assert_not_called()
                chain.validate_request.assert_not_called()
                chain.recognize_samples.assert_not_called()
                self.assertFalse(output.exists())
                self.assertFalse(result_root.exists())

    def test_camera_up_offline_recognize_rejected_from_source_with_or_without_replay_only(self):
        directory = self.manifest(minimap_mode='camera_up', map_id='felis', sample_scenario='moving_turn')
        for replay_only in (False, True):
            with self.subTest(replay_only=replay_only):
                chain = self.old_chain()
                arguments = ['--offline', str(directory), '--recognize', 'existing',
                    '--data-root', str(self.root), '--map-id', 'felis', '--result-root', str(self.root / 'result')]
                arguments += ['--replay-only'] if replay_only else ['--output', str(self.root / 'sample')]
                with patch.dict(sys.modules, {'src.perception.sampled_discovery': chain}), \
                        patch.object(sampler, 'sample_frames') as capture, \
                        patch.object(sampler.OfflineSource, 'read') as read:
                    code, _, stderr = self.cli(arguments)
                self.assertEqual(code, 2)
                self.assertIn('camera_up', stderr)
                capture.assert_not_called()
                read.assert_not_called()
                chain.validate_request.assert_not_called()
                chain.recognize_samples.assert_not_called()
                self.assertFalse((self.root / 'result').exists())
                self.assertFalse((self.root / 'sample').exists())

    def test_north_up_and_unknown_replay_only_keep_existing_chain_and_original_source(self):
        for index, mode in enumerate(('north_up', None, 'unknown')):
            with self.subTest(mode=mode):
                directory = self.manifest(str(index), minimap_mode=mode)
                before = (directory / 'summary.json').read_bytes()
                chain = self.old_chain()
                with patch.dict(sys.modules, {'src.perception.sampled_discovery': chain}), \
                        patch.object(sampler, 'sample_frames') as capture, \
                        patch.object(sampler.OfflineSource, 'read') as read:
                    code, _, stderr = self.cli(['--offline', str(directory), '--replay-only',
                        '--recognize', 'existing', '--data-root', str(self.root), '--map-id', 'felis',
                        '--result-root', str(self.root / 'result')])
                self.assertEqual(code, 0, stderr)
                capture.assert_not_called()
                read.assert_not_called()
                chain.recognize_samples.assert_called_once_with(directory, self.root / 'result',
                    mode='existing', data_root=self.root, map_id='felis', model_ref='')
                self.assertEqual((directory / 'summary.json').read_bytes(), before)

    def test_direct_old_recognition_rejects_camera_up_without_images_models_or_verified_pose(self):
        from src.perception import sampled_discovery as replay
        self.sample('source', minimap_mode='camera_up', map_id='felis')
        directory = self.root / 'source'
        before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob('*') if p.is_file()}
        with patch.object(replay, 'read_frame', side_effect=AssertionError('不得解码帧')) as read, \
                patch.object(replay, 'map_metadata', side_effect=AssertionError('不得读取地图')) as map_read, \
                patch('src.image.actual_special_kibo.ActualSpecialKiboDetector',
                      side_effect=AssertionError('不得构造检测器')) as detector, \
                patch('src.perception.egg_trial.EggTrialProcessor',
                      side_effect=AssertionError('不得加载模型')) as model:
            result = replay.recognize_samples(directory, self.root / 'result', mode='existing',
                                               data_root=self.root / 'data', map_id='felis')
        self.assertEqual(result['processing_status'], 'incomplete')
        self.assertIn('camera_up', result['error'])
        self.assertEqual(result['processed_source_frames'], 0)
        self.assertIsNone(result['pose'])
        self.assertIsNone(result['pose_error'])
        self.assertIs(result['pose_verified'], False)
        self.assertFalse(result['input_control'])
        self.assertFalse(result['navigation_started'])
        read.assert_not_called()
        map_read.assert_not_called()
        detector.assert_not_called()
        model.assert_not_called()
        self.assertEqual(before, {p.relative_to(directory): p.read_bytes()
                                  for p in directory.rglob('*') if p.is_file()})

    def test_offline_hash_mismatch_is_still_rejected_before_decoding(self):
        self.sample('source', minimap_mode='camera_up')
        directory = self.root / 'source'
        path = directory / 'summary.json'
        doc = json.loads(path.read_text(encoding='utf-8'))
        doc['frames'][0]['full_frame_sha256'] = '0' * 64
        path.write_text(json.dumps(doc), encoding='utf-8')
        with patch.object(sampler.cv2, 'imdecode') as decode:
            with self.assertRaisesRegex(sampler.SamplingError, 'SHA-256'):
                sampler.OfflineSource(directory).read()
        decode.assert_not_called()


if __name__ == '__main__':
    unittest.main()
