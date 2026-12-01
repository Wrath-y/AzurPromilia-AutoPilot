"""帧采样边界测试：仅 Mock、注入源和临时 PNG；从不构造真实截图源。"""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tools.sample_egg_frames import (
    CaptureSample, HEIGHT, MAX_FRAMES, MINIMAP_BOUNDS, MockSource, OfflineSource,
    SamplingError, WIDTH, bounded_plan, main, sample_frames,
)


class FakeClock:
    def __init__(self):
        self.now = 100.

    def perf_counter(self):
        return self.now

    def time(self):
        return 1800000000. + self.now

    def sleep(self, seconds):
        self.now += max(0., seconds)


class SequenceSource:
    mode = 'mock'

    def __init__(self, samples):
        self.samples = iter(samples)
        self.closed = False

    def read(self):
        return next(self.samples)

    def close(self):
        self.closed = True
        return True


class EggFrameSamplerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.clock = FakeClock()
        self.frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        self.frame[13:233, 34:254] = (25, 50, 100)

    def sample(self, stamp, *, image=True, identity=None, sequence=None):
        return CaptureSample(self.frame.copy() if image else None, stamp,
            identity or {'hwnd': 1, 'pid': 2}, sequence,
            1800000000. + stamp if stamp is not None else None, 'fixture', 'perf_counter')

    def run_samples(self, samples, *, seconds=1., fps=4., **kwargs):
        source = SequenceSource(samples)
        result = sample_frames(source, self.root / 'out', seconds=seconds, fps=fps,
                               clock=self.clock, **kwargs)
        self.assertTrue(source.closed)
        self.assertTrue((self.root / 'out/contact-sheet.png').is_file())
        saved = json.loads((self.root / 'out/summary.json').read_text(encoding='utf-8'))
        self.assertEqual(result, saved)
        return result

    def test_default_plan_is_bounded_and_cli_default_never_constructs_real_source(self):
        self.assertEqual(bounded_plan(), MAX_FRAMES)
        with patch('tools.sample_egg_frames.RealSource') as real, \
                patch('tools.sample_egg_frames.sample_frames', return_value={
                    'mode': 'mock', 'saved_frames': 24, 'planned_frames': 24,
                    'complete': True, 'stop_reason': None}) as runner:
            self.assertEqual(main(['--output', str(self.root / 'cli')]), 0)
        real.assert_not_called()
        self.assertIsInstance(runner.call_args.args[0], MockSource)
        with patch('tools.sample_egg_frames.RealSource') as real:
            with self.assertRaises(SystemExit):
                main(['--real'])
        real.assert_not_called()
        for seconds, fps in ((7., 4.), (6., 6.), (0., 1.), (float('nan'), 1.)):
            with self.subTest(seconds=seconds, fps=fps), self.assertRaises(ValueError):
                bounded_plan(seconds, fps)

    def test_explicit_gdi_selection_is_passed_only_to_real_source(self):
        with patch('tools.sample_egg_frames.RealSource') as source, \
                patch('tools.sample_egg_frames.sample_frames', return_value={
                    'mode': 'real', 'saved_frames': 24, 'planned_frames': 24,
                    'complete': True, 'stop_reason': None}):
            self.assertEqual(main(['--real', '--hwnd', '42', '--backend', 'gdi',
                                   '--output', str(self.root/'gdi')]), 0)
        source.assert_called_once_with(42, backend='gdi')

    def test_empty_frame_retains_backend_failure_diagnostic(self):
        sample = self.sample(None, image=False)
        sample.capture_status = {'requested': 'wgc', 'active': 'WGC不可用',
                                 'last_error': '回调已结束', 'read_ms': 250.}
        result = self.run_samples([sample], seconds=.25)
        self.assertEqual(result['frames'][0]['status'], 'missing_frame')
        self.assertEqual(result['frames'][0]['capture_status'], sample.capture_status)
        self.assertFalse(result['complete'])

    def test_full_frames_crops_contact_sheet_and_exact_source_times(self):
        samples = [self.sample(100. + i / 4, sequence=i + 1) for i in range(4)]
        result = self.run_samples(samples)
        self.assertTrue(result['complete'])
        self.assertEqual(result['saved_frames'], 4)
        self.assertEqual(result['missing_frames'], 0)
        self.assertFalse(result['temporal_detection']['enabled'])
        self.assertTrue(result['temporal_detection']['requires_user_review'])
        self.assertFalse(result['navigation_started'])
        self.assertFalse(result['input_control'])
        left, top, right, bottom = MINIMAP_BOUNDS
        for i, row in enumerate(result['frames']):
            self.assertEqual(row['capture_timestamp'], 100. + i / 4)
            self.assertEqual(row['capture_time_unix'], 1800000100. + i / 4)
            full = cv2.imread(str(self.root / 'out' / row['full_frame']))
            crop = cv2.imread(str(self.root / 'out' / row['minimap']))
            self.assertEqual(full.shape, (HEIGHT, WIDTH, 3))
            self.assertEqual(crop.shape, (220, 220, 3))
            self.assertTrue(np.array_equal(crop, full[top:bottom, left:right]))

    def test_duplicate_and_missing_frames_are_not_counted_or_restamped(self):
        result = self.run_samples([
            self.sample(100., sequence=1), self.sample(100., sequence=1),
            self.sample(None, image=False), self.sample(100.75, sequence=3)])
        self.assertEqual([r['status'] for r in result['frames']],
                         ['saved', 'duplicate_timestamp', 'missing_frame', 'saved'])
        self.assertEqual(result['frames'][1]['capture_timestamp'], 100.)
        self.assertIsNone(result['frames'][2]['capture_timestamp'])
        self.assertEqual(result['saved_frames'], 2)
        self.assertEqual(result['missing_frames'], 2)
        self.assertFalse(result['complete'])

    def test_out_of_order_and_missing_capture_timestamps_are_not_saved(self):
        result = self.run_samples([self.sample(100.), self.sample(99.9),
                                   self.sample(None), self.sample(100.75)])
        self.assertEqual([r['status'] for r in result['frames']],
            ['saved', 'out_of_order_timestamp', 'missing_capture_timestamp', 'saved'])

    def test_repeated_sequence_is_not_a_new_frame_even_if_stamp_changes(self):
        result = self.run_samples([self.sample(100., sequence=1), self.sample(100.25, sequence=1),
                                   self.sample(100.5, sequence=2), self.sample(100.75, sequence=3)])
        self.assertEqual(result['frames'][1]['status'], 'duplicate_sequence')
        self.assertEqual(result['saved_frames'], 3)
        self.assertFalse(result['complete'])

    def test_delayed_read_leaves_missed_slots_instead_of_catching_up(self):
        source = SequenceSource([])
        calls = []

        def slow_read():
            calls.append(self.clock.now)
            stamp = self.clock.now
            if len(calls) == 1:
                self.clock.now += .6
            return self.sample(stamp)

        source.read = slow_read
        result = sample_frames(source, self.root / 'out', seconds=1., clock=self.clock)
        self.assertEqual(result['frames'][1]['status'], 'missed_slot')
        self.assertEqual(len(calls), 3)
        self.assertEqual(result['missing_frames'], 1)
        self.assertFalse(result['complete'])

    def test_resolution_change_stops_and_keeps_unattempted_slots(self):
        wrong = self.sample(100.25)
        wrong.image = np.zeros((720, 1280, 3), np.uint8)
        result = self.run_samples([self.sample(100.), wrong])
        self.assertFalse(result['complete'])
        self.assertEqual(result['saved_frames'], 1)
        self.assertIn('分辨率', result['stop_reason'])
        self.assertEqual([r['status'] for r in result['frames']],
                         ['saved', 'rejected', 'not_attempted', 'not_attempted'])

    def test_window_identity_change_is_rejected_before_saving(self):
        result = self.run_samples([self.sample(100.),
                                   self.sample(100.25, identity={'hwnd': 1, 'pid': 3})])
        self.assertEqual(result['saved_frames'], 1)
        self.assertIn('窗口身份', result['stop_reason'])
        self.assertIsNone(result['frames'][1]['full_frame'])

    def test_source_is_closed_on_interruption_and_miss_is_visible(self):
        source = SequenceSource([])
        source.read = lambda: (_ for _ in ()).throw(KeyboardInterrupt())
        result = sample_frames(source, self.root / 'out', seconds=.5, clock=self.clock)
        self.assertTrue(source.closed)
        self.assertEqual(result['stop_reason'], 'user_interrupted')
        self.assertEqual(result['missing_frames'], 2)
        self.assertFalse(result['complete'])

    def test_output_must_be_new_and_resources_are_checked_before_capture(self):
        output = self.root / 'existing'
        output.mkdir()
        marker = output / 'keep.txt'
        marker.write_text('untouched', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            sample_frames(MockSource(self.clock), output, clock=self.clock)
        self.assertEqual(marker.read_text(encoding='utf-8'), 'untouched')
        for kwargs in ({'memory_mb': 1}, {'memory_mb': 129}, {'disk_mb': 1}, {'disk_mb': 257}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                sample_frames(MockSource(self.clock), self.root / 'budget', clock=self.clock, **kwargs)
        self.assertFalse((self.root / 'budget').exists())

    def test_disk_limit_preserves_partial_summary_and_never_exceeds_budget(self):
        original = __import__('tools.sample_egg_frames', fromlist=['encode_png']).encode_png

        def large_frame(image):
            return b'x' * (12 * 1024 * 1024) if image.shape == (HEIGHT, WIDTH, 3) else original(image)

        with patch('tools.sample_egg_frames.encode_png', side_effect=large_frame):
            result = self.run_samples([self.sample(100.)], disk_mb=10)
        self.assertEqual(result['saved_frames'], 0)
        self.assertIn('磁盘', result['stop_reason'])
        total = sum(path.stat().st_size for path in (self.root / 'out').rglob('*') if path.is_file())
        self.assertLessEqual(total, 10 * 1024 * 1024)

    def test_offline_preserves_metadata_and_missing_file_without_modifying_source(self):
        source_dir = self.root / 'source'
        source_dir.mkdir()
        ok, encoded = cv2.imencode('.png', self.frame)
        self.assertTrue(ok)
        (source_dir / 'one.png').write_bytes(encoded.tobytes())
        manifest = {'window_identity': {'hwnd': 123}, 'capture_clock': 'perf_counter', 'frames': [
            {'file': 'one.png', 'capture_timestamp': 10.125, 'capture_time_unix': 1700000010.125},
            {'file': 'missing.png', 'capture_timestamp': 10.375, 'capture_time_unix': 1700000010.375}]}
        (source_dir / 'frames.json').write_text(json.dumps(manifest), encoding='utf-8')
        before = {p.name: p.read_bytes() for p in source_dir.iterdir()}
        result = sample_frames(OfflineSource(source_dir), self.root / 'offline-out', clock=self.clock)
        self.assertEqual(result['saved_frames'], 1)
        self.assertEqual(result['missing_frames'], 1)
        self.assertEqual(result['frames'][0]['capture_timestamp'], 10.125)
        self.assertEqual(result['frames'][1]['capture_timestamp'], 10.375)
        self.assertFalse(result['complete'])
        self.assertEqual({p.name: p.read_bytes() for p in source_dir.iterdir()}, before)

    def test_offline_rejects_path_escape_and_oversize_png_before_decode(self):
        source_dir = self.root / 'source'
        source_dir.mkdir()
        manifest = source_dir / 'frames.json'
        manifest.write_text(json.dumps({'frames': [{'file': '../escape.png', 'capture_timestamp': 1.}]}))
        with self.assertRaisesRegex(SamplingError, '路径'):
            OfflineSource(source_dir).read()
        header = b'\x89PNG\r\n\x1a\n' + (13).to_bytes(4, 'big') + b'IHDR' + struct.pack('>II', 999999, 999999)
        (source_dir / 'huge.png').write_bytes(header)
        manifest.write_text(json.dumps({'frames': [{'file': 'huge.png', 'capture_timestamp': 1.}]}))
        with patch('tools.sample_egg_frames.cv2.imdecode') as decode:
            with self.assertRaisesRegex(SamplingError, '分辨率'):
                OfflineSource(source_dir).read()
        decode.assert_not_called()

    def test_offline_missing_source_time_is_not_synthesized_from_file_mtime(self):
        source_dir = self.root / 'source'
        source_dir.mkdir()
        cv2.imwrite(str(source_dir / 'one.png'), self.frame)
        (source_dir / 'frames.json').write_text(json.dumps({'frames': [{'file': 'one.png'}]}))
        result = sample_frames(OfflineSource(source_dir), self.root / 'out', clock=self.clock)
        self.assertEqual(result['saved_frames'], 0)
        self.assertEqual(result['frames'][0]['status'], 'missing_capture_timestamp')
        self.assertIsNone(result['frames'][0]['capture_time_unix'])
        self.assertFalse(result['complete'])


if __name__ == '__main__':
    unittest.main()
