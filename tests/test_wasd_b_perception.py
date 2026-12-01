"""WASD 方案 B：只用合成帧、可控 worker 和假输入，不读取用户运行数据。"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass, replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.autopilot import (SCHEME_A, SCHEME_B, SCHEME_C, SCHEME_CONFIG_KEY,
                           SCHEME_LABEL_VERSION, scheme_id, scheme_label)
from src.autopilot.arrow import ArrowReader, ArrowReading
from src.autopilot.localizer import Fix, SiftCorridorLocalizer, CorridorImage
from src.autopilot.wasd_perception import WasdBPerception, WasdFix
from src.map.geometry import Point
from src.map.localization_quality import sift_localization_quality
from src.map.patrol_motion import MotionLearning
from src.map.wasd_navigation import Context, CruiseTestController, Measurement, NavigationError
from src.tasks.onetime import special_kibo_scan_task as module


class Clock:
    def __init__(self):
        self.now = 100.

    def perf_counter(self):
        return self.now

    monotonic = perf_counter
    time = perf_counter

    def sleep(self, seconds):
        self.now += seconds


class DeferredWorker:
    """显式推进的单槽 worker：构造与 submit 均不运行 SIFT。"""
    def __init__(self, name):
        self.name = name
        self.job = self.result = self.error = None
        self.dropped = 0
        self.stop_result = True
        self.stop_timeouts = []

    @property
    def idle(self):
        return self.job is None

    def submit(self, fn, *args):
        if self.job is not None:
            raise AssertionError('不能在忙碌时排入第二份任务')
        self.job = (fn, args)
        return True

    def finish(self):
        fn, args = self.job
        self.job = None
        try:
            self.result = fn(*args)
        except BaseException as exc:
            self.error = exc
        return self.result

    def take(self):
        if self.error is not None:
            error, self.error = self.error, None
            raise error
        result, self.result = self.result, None
        return result

    def stop(self, timeout):
        self.stop_timeouts.append(timeout)
        return self.stop_result


def numpy_fix(stamp=100., **changes):
    """保留 NumPy 标量，覆盖采纳、质量和报告的完整消费链。"""
    return replace(Fix((np.float32(4.125), np.float32(6.375)), np.float32(2.),
        np.float32(stamp), inliers=np.int64(9), second=np.int64(1),
        matches=np.int64(12), keypoints=np.int64(24), accepted=np.bool_(True),
        elapsed=np.float32(.0125)), **changes)


class NativeReportTests(unittest.TestCase):
    def test_fix_report_normalizes_nested_coordinates_and_integer_counts(self):
        fix = numpy_fix(keypoints=np.int64(2 ** 53 + 3))
        record = fix.to_dict()
        json.dumps(record, allow_nan=False)
        self.assertEqual(record['position'], [4.12, 6.38])
        self.assertTrue(all(type(v) is float for v in record['position']))
        for name in ('inliers', 'second', 'matches', 'keypoints'):
            self.assertIs(type(record[name]), int)
        self.assertEqual(record['keypoints'], 2 ** 53 + 3, '计数不能先转 float 丢精度')
        self.assertIs(type(record['captured_at']), float)
        self.assertIs(type(record['accepted']), bool)
        self.assertEqual(record['elapsed_ms'], 12.5)
        self.assertIs(type(fix.position[0]), np.float32, '报告转换不改原始定位对象')

    def test_fix_report_nonfinite_values_are_null_without_mutating_evidence(self):
        for invalid in (np.float32('nan'), np.float32('inf'), np.float32('-inf')):
            with self.subTest(invalid=invalid):
                fix = numpy_fix(position=(invalid, np.float32(6.375)), sigma=invalid,
                                captured_at=invalid, elapsed=invalid, accepted=False)
                record = fix.to_dict()
                json.dumps(record, allow_nan=False)
                self.assertEqual(record['position'], [None, 6.38])
                for name in ('sigma', 'captured_at', 'elapsed_ms'):
                    self.assertIsNone(record[name])
                self.assertFalse(record['accepted'])
                self.assertFalse(math.isfinite(fix.sigma))
        self.assertIsNone(Fix(None, math.inf, 100.).to_dict()['position'])

    def test_arrow_reports_keep_numeric_semantics_and_reject_nonfinite_heading(self):
        reading = ArrowReading(np.float32(37.125), score=np.float32(.91),
            margin=np.float32(.2), area=np.float32(78.), area_ratio=np.float32(.9),
            centroid=(np.float32(16.5), np.float32(16.)), raw_heading=np.float32(37.125),
            rival_heading=np.float32(180.), scale=np.float32(.46), sigma_deg=np.float32(2.))
        record = reading.to_dict()
        json.dumps(record, allow_nan=False)
        self.assertTrue(reading.accepted)
        self.assertTrue(all(type(v) is float for k, v in record.items() if k != 'reason'))
        for invalid in (np.float32('nan'), np.float32('inf'), np.float32('-inf')):
            with self.subTest(invalid=invalid):
                rejected = replace(reading, heading=invalid, raw_heading=invalid,
                    rival_heading=invalid, score=invalid, margin=invalid, area=invalid,
                    area_ratio=invalid, scale=invalid, sigma_deg=invalid)
                record = rejected.to_dict()
                json.dumps(record, allow_nan=False)
                self.assertFalse(rejected.accepted)
                self.assertTrue(all(v is None for k, v in record.items() if k != 'reason'))

    def test_quality_report_converts_numpy_scalars_and_keeps_unknown_values_null(self):
        quality = sift_localization_quality(numpy_fix())
        self.assertIs(type(quality.uncertainty_units), float)
        self.assertIs(type(quality.captured_at), float)
        self.assertIsNone(quality.match_score)
        self.assertFalse(quality.absolute_verified)
        json.dumps(quality.to_dict(), allow_nan=False)
        record = replace(quality, uncertainty_units=np.float32(6.),
                         match_score=np.float32(.9), captured_at=np.float32(100.),
                         uncertainty_is_conservative=np.bool_(True),
                         absolute_verified=np.bool_(False)).to_dict()
        json.dumps(record, allow_nan=False)
        for name in ('uncertainty_units', 'match_score', 'captured_at'):
            self.assertIs(type(record[name]), float)
        self.assertIs(type(record['absolute_verified']), bool)
        for invalid in (np.float32('nan'), np.float32('inf'), np.float32('-inf')):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    sift_localization_quality(numpy_fix(sigma=invalid))
                record = replace(quality, uncertainty_units=invalid, match_score=invalid,
                                 captured_at=invalid).to_dict()
                json.dumps(record, allow_nan=False)
                for name in ('uncertainty_units', 'match_score', 'captured_at'):
                    self.assertIsNone(record[name])


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.localizer = Mock()
        self.localizer.locate.side_effect = lambda _frame, stamp, **kw: Fix(
            (4., 6.), 2., stamp, inliers=8, second=2, matches=12, accepted=True)
        self.provider = WasdBPerception(self.localizer, session_id='run', route_id='route',
                                       worker_factory=DeferredWorker, clock=self.clock)
        self.frame = np.zeros((16, 16, 3), np.uint8)

    def submit(self, *, stamp=100., frame=None, frame_id=1):
        return self.provider.submit(self.frame if frame is None else frame, stamp,
                                    frame_id=frame_id, prior=(0., 0.), search_radius=20.)

    def test_native_fix_and_source_identity_are_preserved_once(self):
        self.assertTrue(self.submit())
        self.localizer.locate.assert_not_called()
        result = self.provider.worker.finish()
        copied = self.localizer.locate.call_args.args[0]
        self.assertIsNot(copied, self.frame)
        self.assertTrue(np.array_equal(copied, self.frame))
        self.clock.now += .4
        actual = self.provider.take()
        self.assertIs(actual, result)
        self.assertIs(actual.frame, self.frame)
        self.assertEqual(actual.fix.captured_at, 100.)
        self.assertEqual(actual.frame_id, 1)
        self.assertIsNone(self.provider.take())
        quality = sift_localization_quality(actual.fix)
        self.assertEqual(quality.source, 'minimap_sift')
        self.assertIsNone(quality.match_score)
        self.assertEqual(quality.uncertainty_units, 6.)
        self.assertFalse(quality.absolute_verified)
        self.assertFalse(quality.coordinate_anchor_eligible(frame_stamp=100., now=100.4, units_per_meter=1.))

    def test_numpy_fix_is_native_for_task_consumption_and_diagnostics(self):
        original = numpy_fix()
        self.localizer.locate.side_effect = lambda *_a, **_kw: original
        self.assertTrue(self.submit())
        completed = self.provider.worker.finish()
        result = self.provider.take()
        self.assertIs(result, completed)
        self.assertIs(result.frame, self.frame)
        self.assertEqual(result.fix.position, (4.125, 6.375), '采纳位置不能使用报告舍入值')
        self.assertTrue(all(type(v) is float for v in result.fix.position))
        self.assertIs(type(result.fix.sigma), float)
        self.assertIs(type(result.fix.captured_at), float)
        self.assertIs(type(result.fix.inliers), int)
        self.assertIs(type(original.position[0]), np.float32)
        self.assertIs(type(result.fix.accepted), bool)
        diagnostics = self.provider.diagnostics()
        json.dumps(diagnostics, allow_nan=False)
        self.assertEqual(diagnostics['last_fix']['position'], [4.12, 6.38])
        self.assertEqual(diagnostics['accepted'], 1)
        self.assertEqual(diagnostics['scheme'], 'A')
        self.assertEqual(diagnostics['scheme_raw'], SCHEME_B)
        self.assertEqual(diagnostics['scheme_id'], scheme_id(SCHEME_B))
        self.assertEqual(diagnostics['scheme_label'], scheme_label(SCHEME_B))
        self.assertEqual(diagnostics['label_version'], SCHEME_LABEL_VERSION)
        self.assertNotIn('source_frame', diagnostics)
        self.assertNotIn('job', diagnostics)

    def test_rejected_numpy_fix_unknown_sigma_is_strict_json(self):
        for invalid in (np.float32('nan'), np.float32('inf'), np.float32('-inf')):
            with self.subTest(invalid=invalid):
                self.setUp()
                self.localizer.locate.side_effect = lambda *_a, **_kw: numpy_fix(
                    sigma=invalid, accepted=np.bool_(False), reason='few_inliers')
                self.submit()
                self.provider.worker.finish()
                result = self.provider.take()
                self.assertFalse(result.fix.accepted)
                self.assertFalse(math.isfinite(result.fix.sigma), '未知 sigma 仍不能用于导航')
                self.assertIsNone(self.provider.last_fix['sigma'])
                self.assertIs(type(self.provider.last_fix['inliers']), int)
                json.dumps(self.provider.diagnostics(), allow_nan=False)
                with self.assertRaises(ValueError):
                    sift_localization_quality(result.fix)

    def test_busy_does_not_copy_or_run_sift(self):
        self.submit()
        second = Mock(ndim=3, size=1)
        self.assertFalse(self.submit(frame=second, stamp=100.1, frame_id=2))
        second.copy.assert_not_called()
        self.localizer.locate.assert_not_called()
        self.assertEqual(self.provider.drops['busy'], 1)

    def test_reset_rejects_old_epoch_and_keeps_worker_single(self):
        self.submit()
        old_job = self.provider.worker.job
        self.clock.now = 100.2
        self.provider.reset()
        self.assertFalse(self.submit(stamp=100.2))
        self.assertIs(self.provider.worker.job, old_job)
        self.provider.worker.finish()
        self.assertIsNone(self.provider.take())
        self.assertEqual(self.provider.drops['old_epoch'], 1)
        self.clock.now = 100.3
        self.assertTrue(self.submit(stamp=100.3, frame_id=2))
        self.provider.worker.finish()
        self.assertEqual(self.provider.take().fix.captured_at, 100.3)

    def test_duplicate_out_of_order_and_old_submit_rejected(self):
        self.submit()
        result = self.provider.worker.finish()
        self.provider.take()
        for stamp in (100., 99.9):
            self.provider.worker.result = replace(result, job=replace(result.job, captured_at=stamp))
            self.assertIsNone(self.provider.take())
        self.assertEqual(self.provider.drops['duplicate_or_out_of_order'], 2)
        self.assertFalse(self.submit())

    def test_stale_result_cannot_get_processing_timestamp(self):
        self.submit()
        self.provider.worker.finish()
        self.clock.now = 101.8
        self.assertIsNone(self.provider.take())
        self.assertEqual(self.provider.drops['stale_result'], 1)
        self.assertIsNone(self.provider.last_fix)

    def test_wrong_fix_timestamp_and_nonmatching_frame_rejected(self):
        for mismatch in ('stamp', 'frame'):
            with self.subTest(mismatch=mismatch):
                self.setUp()
                self.submit()
                result = self.provider.worker.finish()
                if mismatch == 'stamp':
                    result = replace(result, fix=replace(result.fix, captured_at=100.1))
                else:
                    result = replace(result, job=replace(result.job, frame_id=9))
                self.provider.worker.result = result
                self.assertIsNone(self.provider.take())
                reason = 'fix_timestamp_mismatch' if mismatch == 'stamp' else 'frame_identity'
                self.assertEqual(self.provider.drops[reason], 1)

    def test_native_rejection_is_a_single_result_not_a_pose(self):
        self.localizer.locate.side_effect = lambda _frame, stamp, **kw: Fix(
            (4., 6.), 2., stamp, inliers=3, accepted=False, reason='few_inliers')
        self.submit()
        self.provider.worker.finish()
        fix = self.provider.take().fix
        self.assertFalse(fix.accepted)
        with self.assertRaises(ValueError):
            sift_localization_quality(fix)
        self.assertIsNone(self.provider.take())

    def test_invalid_native_position_sigma_or_window_rejected(self):
        for fields, reason in (({'sigma': np.float32('inf')}, 'invalid_native_fix'),
                               ({'sigma': np.float32('-inf')}, 'invalid_native_fix'),
                               ({'sigma': np.float32('nan')}, 'invalid_native_fix'),
                               ({'sigma': np.float32(0.)}, 'invalid_native_fix'),
                               ({'sigma': np.float32(-1.)}, 'invalid_native_fix'),
                               ({'position': (np.float32('nan'), np.float32(0.))}, 'invalid_native_fix'),
                               ({'position': (99., 0.)}, 'outside_prediction_window')):
            with self.subTest(fields=fields):
                self.setUp()
                self.submit()
                result = self.provider.worker.finish()
                self.provider.worker.result = replace(result, fix=replace(result.fix, **fields))
                self.assertIsNone(self.provider.take())
                self.assertEqual(self.provider.drops[reason], 1)

    def test_worker_failure_and_cancellation_propagate(self):
        for error in (NavigationError('guard cancelled'), KeyboardInterrupt('cancelled')):
            with self.subTest(error=type(error).__name__):
                self.setUp()
                self.localizer.locate.side_effect = error
                self.submit()
                self.provider.worker.finish()
                with self.assertRaises(type(error)):
                    self.provider.take()

    def test_close_bounded_and_failure_is_visible(self):
        self.provider.worker.stop_result = False
        self.assertFalse(self.provider.close(timeout=10))
        self.assertEqual(self.provider.worker.stop_timeouts, [.5])
        self.assertEqual(self.provider.diagnostics()['reason'], 'close_timeout')
        self.assertFalse(self.submit())

    def test_real_latest_worker_does_not_block_main_on_cold_sift(self):
        entered, release = threading.Event(), threading.Event()
        def cold(*_args, **_kwargs):
            entered.set()
            release.wait(2.)
            return Fix(None, math.inf, 100., reason='few_matches')
        provider = WasdBPerception(SimpleNamespace(locate=cold), session_id='r', route_id='p', clock=self.clock)
        try:
            self.assertTrue(provider.submit(self.frame, 100., frame_id=1, prior=(0., 0.), search_radius=20.))
            self.assertTrue(entered.wait(.5))
            self.assertIsNone(provider.take())
            self.assertFalse(provider.close(timeout=0.))
        finally:
            release.set()
            self.assertTrue(provider.close())


@dataclass
class MotionSample:
    key: str
    previous_key: str | None
    pressed_at: float
    sampled_at: float
    elapsed_before: float
    elapsed_after: float
    held_seconds: float
    ended_at: float | None = None


class FakeFlight:
    """仅内存物理；所有按键方法都是替身，不创建输入后端。"""
    def __init__(self, clock, controller):
        self.clock, self.controller = clock, controller
        self.position = Point(0., 0.)
        self.direction_held = None
        self.interruption_reason = None
        self._lock = threading.Lock()
        self._held_keys = set()
        self.events, self.pending = [], []
        self.pressed_at = self.elapsed = 0.
        self.previous = None

    def start_direction(self, key, *, screen_guard):
        if not screen_guard():
            return False
        if key != self.direction_held:
            self.previous = self.direction_held
            self.release_all()
            self.direction_held = key
            self._held_keys = {key}
            self.pressed_at = self.clock.now
            self.elapsed = 0.
            self.events.append(key)
        return True

    def refresh_direction(self, *, screen_guard):
        return screen_guard()

    def hold_segment(self, key, seconds, **_kwargs):
        before = self.elapsed
        self.elapsed += seconds
        self.clock.sleep(seconds)
        delta = self.controller.continuous_delta(key, before, self.elapsed, previous_key=self.previous)
        self.position = Point(self.position.x + delta.x, self.position.y + delta.y)
        self.pending.append(MotionSample(key, self.previous, self.pressed_at, self.clock.now,
                                         before, self.elapsed, seconds))
        return True

    def drain_direction_motion(self):
        samples, self.pending = self.pending, []
        return samples

    def release_all(self):
        self._held_keys.clear()
        self.direction_held = None

    def close(self):
        self.release_all()


class TaskIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.clock = Clock()
        self.patcher = patch.object(module, 'time', self.clock)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.task = task = module.SpecialKiboScanTask(metadata_only=True)
        task.data_root = Path(self.temp.name)
        task.config = {SCHEME_CONFIG_KEY: SCHEME_B, '校准策略': module.CALIBRATION_STRATEGY_HYBRID,
                       '小地图可信分数': '不应读取 NCC', '小地图警戒分数': '不应读取 NCC'}
        task._patrol_control_settings = {'mode': module.PATROL_CONTROL_FIXED}
        task._wasd_session, task._patrol_active_route_id = 'run', 'route'
        task._first_report = {}
        task._patrol_units = 1.
        task._flight = Mock()
        task.log_info = Mock()
        task.info_set = Mock()
        task._diagnostic_screen = Mock(return_value='world')
        task._patrol_strategy_cfg = task._patrol_strategy_config()
        task._patrol_minimap_reset()
        task._minimap_prior = ((0., 0.), 99.)
        task._minimap_prediction = (0., 0.)
        task._minimap_matcher = Mock()
        self.localizer = Mock()
        self.localizer.locate.side_effect = lambda _frame, stamp, **kw: Fix(
            (4., 6.), 2., stamp, inliers=9, second=1, matches=12, accepted=True)
        self.provider = WasdBPerception(self.localizer, session_id='run', route_id='route',
                                       worker_factory=DeferredWorker, clock=self.clock)
        task._wasd_b_perception = self.provider
        task._wasd_b_arrow_reader = Mock()
        task._wasd_b_arrow_reader.read_frame.return_value = ArrowReading(210., sigma_deg=3.)
        self.frame = self.capture(100.)
        self.addCleanup(self.provider.close)

    def capture(self, stamp):
        frame = np.zeros((16, 16, 3), np.uint8)
        self.task._frames.record(frame, stamp)
        self.task._patrol_last_world_frame = frame
        self.task._patrol_last_world_stamp = stamp
        return frame

    def sense(self, frame=None):
        frame = self.frame if frame is None else frame
        return self.task._patrol_minimap_frame_hook(frame, Point(0., 0.))

    def test_actual_b_adapter_uses_sift_without_ncc_or_landmark(self):
        self.sense()
        self.localizer.locate.assert_not_called()
        self.assertEqual(self.task._minimap_low_streak, 0)
        self.provider.worker.finish()
        self.clock.now = 100.2
        result = self.sense()
        self.assertEqual(result, Point(0., 0.), '旧帧 pose 由主循环按采集时刻融合')
        self.localizer.locate.assert_called_once()
        self.task._minimap_matcher.locate.assert_not_called()
        self.task._minimap_matcher.locate_landmark.assert_not_called()
        self.assertEqual(self.task._minimap_pose_stamp, 100.)
        self.assertIs(self.task._minimap_pose_frame, self.frame)
        self.assertEqual(self.task._minimap_pose_tier(), 'trusted')
        self.assertIsNone(self.task._minimap_pose_quality.match_score)
        self.assertFalse(self.task._minimap_coordinate_anchor_eligible(100.))
        self.assertIsNone(self.task._patrol_strategy_cfg['trusted'])
        self.assertEqual(self.task._patrol_loc_stability_samples[-1][2], 100.)
        self.assertTrue(self.task._minimap_new_pose, '0.35 秒节流前已领取结果')
        self.sense()
        self.assertFalse(self.task._minimap_new_pose)
        self.assertEqual(self.task._minimap_localizations, 1)

    def test_native_arrow_and_numpy_fix_write_real_task_trace_and_summary(self):
        reader = ArrowReader()
        roi = reader.render(37., .46)
        reading = reader.read_roi(roi)
        self.assertTrue(reading.accepted)
        self.assertIs(type(reading.heading), float)
        self.assertIs(type(reading.raw_heading), float)
        frame = np.full((1080, 1920, 3), 40, np.uint8)
        half = roi.shape[0] // 2
        frame[123 - half:124 + half, 144 - half:145 + half] = roi
        self.clock.now = 100.125
        self.assertIsNotNone(self.task._frames.record(frame, self.clock.now))
        self.task._patrol_last_world_frame = frame
        self.task._patrol_last_world_stamp = self.clock.now
        self.task._wasd_b_arrow_reader = reader
        stamp, frame_id = self.task._patrol_wasd_b_frame_identity(frame)
        heading = self.task._patrol_wasd_b_arrow(frame, stamp, frame_id, tp=True)
        self.assertIs(type(heading), float)
        self.assertEqual(heading, reading.heading)
        self.localizer.locate.side_effect = lambda _f, stamp, **_kw: numpy_fix(stamp)
        self.sense(frame)
        self.provider.worker.finish()
        self.clock.now = 100.2
        self.sense(frame)
        self.assertTrue(self.task._minimap_new_pose)
        self.assertEqual(self.task._minimap_pose, (4.125, 6.375))
        self.assertTrue(all(type(v) is float for v in self.task._minimap_pose))
        quality = self.task._minimap_pose_quality
        self.assertEqual(quality.uncertainty_units, 6.)
        self.task._first_report['localization_quality'] = quality.to_dict()
        json.dumps(self.provider.diagnostics(), allow_nan=False)
        json.dumps(self.task._first_report, allow_nan=False)
        self.task._first_out = Path(self.temp.name)
        self.task._patrol_started = 99.
        self.task._flight._held_keys = set()
        self.task._patrol_trace(Point(*self.task._minimap_pose), self.task._minimap_pose_error,
            'estimated', label='native_sift', captured_at=self.task._minimap_pose_stamp)
        summary = self.task._first_out / 'summary.json'
        data = json.loads(summary.read_text(encoding='utf-8'))
        self.assertEqual(data['trajectory'][-1]['x'], 4.125)
        self.assertEqual(data['trajectory'][-1]['capture_timestamp'], 100.125)
        self.assertEqual(data['wasd_perception']['last_fix']['inliers'], 9)
        self.assertIs(type(data['wasd_character_heading']['heading']), float)
        self.assertEqual(data['tp_character_heading_evidence']['heading'], heading)
        self.assertFalse(data['localization_quality']['absolute_verified'])
        self.task._first_report.update(finalized=True, finished_at='2026-11-06T00:00:00+00:00')
        self.task._patrol_checkpoint('offline complete', force=True)
        data = json.loads(summary.read_text(encoding='utf-8'))
        self.assertTrue(data['finalized'])
        self.assertEqual(data['status'], 'offline complete')
        self.assertFalse((self.task._first_out / 'summary.tmp').exists())
        self.assertNotIn('trace checkpoint skipped', str(self.task.log_info.call_args_list))

    def test_rejected_numpy_sigma_writes_real_task_summary(self):
        self.localizer.locate.side_effect = lambda _f, stamp, **_kw: numpy_fix(
            stamp, sigma=np.float32('inf'), accepted=np.bool_(False), reason='few_inliers')
        self.sense()
        self.provider.worker.finish()
        self.clock.now = 100.2
        self.sense()
        self.assertIsNone(self.task._minimap_pose)
        self.assertIsNone(self.task._minimap_pose_quality)
        self.task._first_out = Path(self.temp.name)
        self.task._patrol_started = 99.
        self.task._flight._held_keys = set()
        json.dumps(self.task._first_report, allow_nan=False)
        self.task._patrol_checkpoint('offline rejected', force=True)
        data = json.loads((self.task._first_out / 'summary.json').read_text(encoding='utf-8'))
        self.assertIsNone(data['wasd_perception']['last_fix']['sigma'])
        self.assertFalse(data['wasd_perception']['last_fix']['accepted'])
        self.assertEqual(data['wasd_perception']['last_fix']['inliers'], 9)

    def test_a_path_does_not_touch_b_reader_or_worker(self):
        self.task.config = {SCHEME_CONFIG_KEY: SCHEME_A}
        self.task._patrol_strategy_cfg = self.task._patrol_strategy_config()
        self.task._minimap_matcher.locate.return_value = ((4., 6.), .9, 'route_ncc')
        self.assertEqual(self.sense(), Point(4., 6.))
        self.task._minimap_matcher.locate.assert_called_once()
        self.localizer.locate.assert_not_called()
        self.assertIsNone(self.provider.worker.job)
        self.task._wasd_b_arrow_reader.read_frame.assert_not_called()

    def test_character_arrow_does_not_change_fixed_camera_or_motion_heading(self):
        self.task._patrol_controller = SimpleNamespace(heading=15.)
        self.task._patrol_motion_heading = 105.
        self.sense()
        self.assertEqual(self.task._wasd_b_character['heading'], 210.)
        self.assertEqual(self.task._wasd_b_character['sigma_deg'], 3.)
        self.assertEqual(self.task._patrol_controller.heading, 15.)
        self.assertEqual(self.task._patrol_motion_heading, 105.)

    def test_tp_lazy_arrow_uses_b_without_constructing_sift(self):
        self.task._wasd_b_perception = None
        self.task._wasd_b_arrow_reader = None
        reader = Mock()
        reader.read_frame.return_value = ArrowReading(37., sigma_deg=2.5)
        with patch('src.autopilot.arrow.ArrowReader', return_value=reader) as factory, \
                patch('src.autopilot.localizer.SiftCorridorLocalizer') as sift:
            self.assertEqual(self.task._minimap_heading_from_frame(self.frame), 37.)
            self.assertEqual(self.task._minimap_heading_from_frame(self.frame), 37.)
        factory.assert_called_once()
        sift.assert_not_called()
        evidence = self.task._first_report['tp_character_heading_evidence']
        self.assertEqual((evidence['source'], evidence['captured_at'], evidence['sigma_deg']),
                         ('autopilot_arrow', 100., 2.5))

    def test_source_frame_rebound_is_rejected(self):
        self.sense()
        self.provider.worker.finish()
        self.task._frames.record(self.frame, 100.1)
        self.clock.now = 100.2
        self.sense(self.capture(100.2))
        self.assertFalse(self.task._minimap_new_pose)
        self.assertIsNone(self.task._minimap_pose)
        self.assertEqual(self.provider.drops['source_frame_mismatch'], 1)

    def test_pending_and_duplicate_rejections_vote_only_once(self):
        self.localizer.locate.side_effect = lambda _frame, stamp, **kw: Fix(
            None, math.inf, stamp, reason='few_matches')
        self.sense()
        for _ in range(5):
            self.sense()
        self.assertEqual(self.task._minimap_low_streak, 0)
        self.provider.worker.finish()
        self.clock.now = 100.2
        self.sense()
        self.sense()
        self.assertEqual(self.task._minimap_low_streak, 1)
        self.assertIsNone(self.task._minimap_pose)
        self.assertEqual(self.task._first_report['wasd_perception']['last_fix']['reason'], 'few_matches')
        self.assertIsNone(self.task._first_report['wasd_perception']['last_fix']['sigma'])
        json.dumps(self.task._first_report, allow_nan=False)

    def test_anchor_reset_rejects_late_old_epoch_result(self):
        self.sense()
        self.clock.now = 100.1
        self.task._patrol_minimap_reset_localization_state(
            SimpleNamespace(position=Point(0., 0.), captured_at=100.05), 1.)
        self.provider.worker.finish()
        self.clock.now = 100.2
        self.sense(self.capture(100.2))
        self.assertFalse(self.task._minimap_new_pose)
        self.assertEqual(self.provider.drops['old_epoch'], 1)
        self.assertIsNone(self.task._minimap_pose)

    def test_run_route_mismatch_and_guard_error_propagate(self):
        self.task._patrol_active_route_id = 'another-route'
        with self.assertRaisesRegex(NavigationError, '运行/航线'):
            self.sense()
        self.task._patrol_active_route_id = 'route'
        self.task._diagnostic_screen.side_effect = NavigationError('guard cancelled')
        with self.assertRaisesRegex(NavigationError, 'guard cancelled'):
            self.sense()
        self.assertIsNone(self.provider.worker.job)

    def test_close_failure_keeps_provider_and_original_control_error(self):
        self.provider.worker.stop_result = False
        self.task._flight.close.side_effect = NavigationError('original guard failure')
        with self.assertRaisesRegex(NavigationError, 'original guard failure'):
            self.task._cleanup()
        self.assertIs(self.task._wasd_b_perception, self.provider)
        self.assertEqual(self.provider.worker.stop_timeouts, [.5])
        self.assertIn('wasd_perception_close_error', self.task._first_report)
        self.task._flight.close.side_effect = None
        with self.assertRaisesRegex(NavigationError, '上次定位线程尚未退出'):
            self.task._reset_run()
        with patch('src.autopilot.localizer.SiftCorridorLocalizer') as factory:
            with self.assertRaisesRegex(NavigationError, '停止重建'):
                self.task._patrol_build_minimap_matcher(None, [])
        factory.assert_not_called()

    def test_reset_run_closes_worker_and_drops_run_scoped_arrow(self):
        old_reader = self.task._wasd_b_arrow_reader
        new_flight = Mock()
        with patch.object(module, 'FlightController', return_value=new_flight):
            self.task._reset_run()
        self.assertTrue(self.provider.stopped)
        self.assertEqual(self.provider.worker.stop_timeouts, [.5])
        self.assertIsNone(self.task._wasd_b_perception)
        self.assertIsNone(self.task._wasd_b_arrow_reader)
        self.assertIsNone(self.task._wasd_b_character)
        self.assertIsNone(self.task._patrol_scheme_snapshot)
        self.assertIsNot(self.task._wasd_b_arrow_reader, old_reader)
        self.assertIs(self.task._flight, new_flight)

    def test_tp_b_rejects_unregistered_or_stale_frame_without_arrow_read(self):
        self.assertIsNone(self.task._minimap_heading_from_frame(self.frame.copy()))
        self.clock.now = 100.8
        self.assertIsNone(self.task._minimap_heading_from_frame(self.frame))
        self.task._wasd_b_arrow_reader.read_frame.assert_not_called()

    def test_c_and_unknown_refused_during_setup_before_any_io(self):
        for mode in (module.PATROL_CONTROL_FIXED, module.PATROL_CONTROL_CAMERA):
            for scheme in (SCHEME_C, 'unknown'):
                with self.subTest(mode=mode, scheme=scheme):
                    self.task.config = {SCHEME_CONFIG_KEY: scheme, '巡航控制方式': mode}
                    with patch.object(self.task, '_patrol_ensure_world_screen') as screen, \
                            patch.object(self.task, '_patrol_teleport') as tp, \
                            patch.object(self.task, '_patrol_takeoff') as takeoff:
                        with self.assertRaisesRegex(NavigationError, '未发送任何移动'):
                            self.task._run_short_patrol()
                    screen.assert_not_called()
                    tp.assert_not_called()
                    takeoff.assert_not_called()
                    self.assertEqual(list(Path(self.temp.name).iterdir()), [])

    def test_b_bigmap_only_refused_and_live_scheme_change_releases(self):
        self.task.config['校准策略'] = module.CALIBRATION_STRATEGY_BIGMAP_ONLY
        with self.assertRaisesRegex(NavigationError, '方案 A 需要小地图'):
            self.task._patrol_validate_scheme()
        self.task.config['校准策略'] = module.CALIBRATION_STRATEGY_HYBRID
        self.task._patrol_validate_scheme()
        self.assertEqual(self.task._patrol_control_settings, {'mode': module.PATROL_CONTROL_FIXED})
        self.task.config[SCHEME_CONFIG_KEY] = SCHEME_A
        with self.assertRaisesRegex(NavigationError, '方案已变更'):
            self.task._patrol_budget()
        self.task._flight.release_all.assert_called_once()

    def test_builder_uses_real_b_classes_and_only_matcher_corridor(self):
        self.task._patrol_catalog = SimpleNamespace(excluded=[])
        self.task._patrol_load_base_image = Mock(return_value=np.zeros((256, 256, 3), np.uint8))
        world = SimpleNamespace(bosses=[], minimap=SimpleNamespace(radius_m=60.), world_size=(256, 256))
        route = [{'x': 0., 'y': 0.}, {'x': 30., 'y': 0.}]
        matcher = Mock()
        matcher.corridor_crop_affine.return_value = (1., -100., 100.)
        matcher.corridor_crop_bgr = np.zeros((200, 200, 3), np.uint8)
        matcher.corridor_crop_rect_base_px = (0, 0, 200, 200)
        with patch('src.image.minimap_local.MinimapLocalMatcher', return_value=matcher):
            self.task._patrol_build_minimap_matcher(world, route)
        provider = self.task._wasd_b_perception
        self.addCleanup(provider.close)
        self.assertIsInstance(provider.localizer, SiftCorridorLocalizer)
        self.assertEqual(provider.localizer._tiles, {}, 'build 不提前同步提取冷瓦片')
        self.assertEqual(provider.route_id, 'route')
        matcher.locate.assert_not_called()
        matcher.locate_landmark.assert_not_called()
        self.assertEqual(self.task._first_report['wasd_perception']['source'], 'minimap_sift')
        self.assertEqual(self.task._first_report['wasd_perception']['scheme'], 'A')
        self.assertEqual(self.task._first_report['wasd_perception']['scheme_raw'], SCHEME_B)
        self.assertEqual(self.task._first_report['wasd_perception']['label_version'], 2)

    def test_native_reader_and_sift_contract_on_synthetic_image(self):
        reader = ArrowReader()
        frame = np.zeros((1080, 1920, 3), np.uint8)
        # 空白帧也必须走真实 native 拒绝契约；不伪造有效 heading 或 score。
        self.assertFalse(reader.read_frame(frame).accepted)
        sift = SiftCorridorLocalizer(CorridorImage(np.zeros((200, 200, 3), np.uint8), 1., 0., 0.))
        fix = sift.locate(frame, 100., prior=(0., 0.), search_radius=20.)
        self.assertFalse(fix.accepted)
        self.assertEqual(fix.captured_at, 100.)
        self.assertEqual(fix.reason, 'few_query_keypoints')

    def route_fixture(self):
        task = self.task
        task.config.update({'校准策略': module.CALIBRATION_STRATEGY_MINIMAP_ONLY,
                            '停键点按S刹车': False})
        context = Context('synthetic', 'fixed-camera', 'speed', 'run')
        task._wasd_context = context
        task._patrol_run_pulses = 0
        task._patrol_route_pulse_cap = task._patrol_run_pulse_cap = 80
        task._patrol_segment_id = 1
        task._patrol_map_id = 'synthetic'
        task._patrol_store = Mock()
        task._first_report.update(pulses=[], trajectory=[], teleport={'target': {'x': 0., 'y': 0.}})
        controller = CruiseTestController(units=1., speed_input=894.,
            boundary=[(-1000., -1000.), (1000., -1000.), (1000., 1000.), (-1000., 1000.)])
        controller.heading = 0.
        task._patrol_controller = controller
        learning = MotionLearning(speed=controller.speed, context=context, session_id='run')
        flight = FakeFlight(self.clock, controller)
        task._flight = flight
        # 每个采集帧编码当时真实位置，异步 locate 只读复制帧，不能偷看处理时刻位置。
        self.localizer.locate.side_effect = lambda image, stamp, **kw: Fix(
            (float(image[0, 0, 0]), float(image[0, 0, 1])), 1., stamp,
            inliers=8, matches=12, accepted=True)
        def guard():
            self.clock.sleep(.01)
            frame = np.zeros((16, 16, 3), np.float32)
            frame[0, 0, :2] = flight.position.as_tuple()
            task._frames.record(frame, self.clock.now)
            task._patrol_last_world_frame, task._patrol_last_world_stamp = frame, self.clock.now
            return True
        task._patrol_cruise_guard = guard
        def hold(key, seconds, **kwargs):
            result = flight.hold_segment(key, seconds, **kwargs)
            if self.provider.worker.job is not None:
                self.provider.worker.finish()
            return result
        task._patrol_direction_hold_segment = hold
        for name in ('_patrol_budget', '_first_stage', '_special_flush', '_patrol_checkpoint',
                     '_record_segment_visits', '_publish_hud', '_special_capture', '_patrol_try_sprint'):
            setattr(task, name, Mock())
        task._patrol_flight_state = Mock(return_value=True)
        task._patrol_recover_direction_heartbeat = Mock(return_value=False)
        origin = Measurement(Point(0., 0.), 99.9, 'origin', context, True)
        route = [{'point_id': 'tp', 'x': 0., 'y': 0., 'kind': 'waypoint'},
                 {'point_id': 'goal', 'x': 70., 'y': 0., 'kind': 'waypoint'}]
        return task, controller, learning, flight, origin, route

    def test_complete_wasd_mock_route_keeps_heading_and_motion_learning(self):
        task, controller, learning, flight, origin, route = self.route_fixture()
        with patch('src.autopilot.runner.follow_autopilot_route', side_effect=AssertionError('禁止 B 控制')):
            result = task._patrol_follow_route(controller, learning, route, origin, 1., start_counter=0)
        self.assertEqual(result['status'], 'complete')
        self.assertGreater(result['pulses'], 3)
        self.assertEqual(set(flight.events), {'W'})
        self.assertFalse(flight._held_keys)
        self.assertEqual(controller.heading, 0.)
        self.assertGreater(learning.held_seconds, 0.)
        self.assertGreater(learning.vector.x, 0.)
        self.assertTrue(self.localizer.locate.called)
        self.assertEqual(task._first_report['calibration_strategy']['native_source'], 'minimap_sift')
        self.assertIsNone(task._first_report['calibration_strategy']['trusted_score'])
        task._minimap_matcher.locate.assert_not_called()
        self.assertGreater(flight.position.x, 45.)

    def test_ground_leg_waits_released_for_async_fix_then_keeps_fixed_heading(self):
        task, controller, _learning, flight, origin, route = self.route_fixture()
        task._patrol_strategy_cfg = task._patrol_strategy_config()
        task._patrol_ensure_grounded = Mock()
        task._special_flush = Mock()
        task._patrol_ground_guard = task._patrol_cruise_guard
        route[1]['ground_arrival'] = True
        waits = []
        def stopped_wait(seconds):
            self.assertFalse(flight._held_keys)
            waits.append(seconds)
            self.clock.sleep(seconds)
            if self.provider.worker.job is not None:
                self.provider.worker.finish()
        task.sleep = stopped_wait
        measurement, _error = task._patrol_walk_leg(controller, None, route, 1, origin, 1.)
        self.assertTrue(waits)
        self.assertTrue(all(seconds == task.GROUND_WALK_WINDOW_SECONDS for seconds in waits))
        self.assertGreater(flight.position.x, 45.)
        self.assertLess(measurement.captured_at, self.clock.now)
        self.assertFalse(flight._held_keys)
        self.assertEqual(controller.heading, 0.)
        self.assertEqual(task._first_report['ground_walks'][-1]['status'], 'arrived')

    def test_new_batch_discards_prebatch_pending_fix(self):
        task, controller, learning, _flight, origin, route = self.route_fixture()
        self.sense()
        old_epoch = self.provider.epoch
        self.clock.now += .05
        result = task._patrol_follow_route(controller, learning, route, origin, 1., start_counter=0)
        self.assertEqual(result['status'], 'complete')
        self.assertGreater(self.provider.epoch, old_epoch)
        self.assertEqual(self.provider.drops['old_epoch'], 1)

    def test_wasd_route_guard_or_worker_cancellation_releases_and_propagates(self):
        for failure in ('guard', 'worker'):
            with self.subTest(failure=failure):
                if failure == 'worker':
                    self.tearDown_fixture_for_subtest()
                task, controller, learning, flight, origin, route = self.route_fixture()
                if failure == 'guard':
                    task._patrol_cruise_guard = Mock(side_effect=NavigationError('guard cancelled'))
                else:
                    self.localizer.locate.side_effect = NavigationError('worker cancelled')
                with self.assertRaisesRegex(NavigationError, failure + ' cancelled'):
                    task._patrol_follow_route(controller, learning, route, origin, 1., start_counter=0)
                self.assertFalse(flight._held_keys)

    def tearDown_fixture_for_subtest(self):
        self.provider.worker.error = self.provider.worker.result = self.provider.worker.job = None
        self.provider.reset(after=99.)
        self.task._patrol_minimap_reset()
        self.task._minimap_prior = ((0., 0.), 99.)
        self.clock.now += .01

    def test_production_fusion_uses_fix_time_and_its_matching_source_frame(self):
        self.sense()
        self.provider.worker.finish()
        self.clock.now = 100.3
        current_frame = self.capture(100.3)
        self.sense(current_frame)
        self.task._special_capture = Mock()
        self.task._special_pose_error = 4.
        self.task._verify_tp_cache_with_trusted_fix = Mock()
        tree = ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
        function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                        and node.name == '_patrol_follow_route')
        gate = next(node for node in ast.walk(function) if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name) and node.test.id == 'new_trusted'
                    and any(isinstance(child, ast.Assign) and any(isinstance(target, ast.Name)
                            and target.id == 'frame_pose' for target in child.targets) for child in node.body))
        parent = next(node for node in ast.walk(function) if isinstance(getattr(node, 'body', None), list)
                      and gate in node.body)
        nodes = []
        for node in parent.body[parent.body.index(gate):]:
            nodes.append(node)
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
                    and getattr(node.value.func, 'attr', None) == '_special_capture':
                break
        motion = Mock(return_value=(Point(3., 0.), .3))
        env = dict(self=self.task, new_trusted=True, fused_tier='trusted', guard_stamp=100.3,
                   guard_frame=current_frame, frame_pose=None, estimate=Point(1., 2.),
                   last_trusted_at=90., blind_distance=42., cursor=0, route=[{}],
                   controller=SimpleNamespace(speed=10., heading=15.), learning=SimpleNamespace(speed=12.),
                   Point=Point, motion_after=motion)
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), module.__file__, 'exec'), env)
        self.assertEqual(env['latest_trusted_stamp'], 100.)
        self.assertEqual(env['last_trusted_at'], 100.)
        motion.assert_called_once_with(100.)
        self.assertEqual(env['estimate'], Point(7., 6.))
        self.assertIs(self.task._special_capture.call_args.args[0], self.frame)
        self.assertEqual(self.task._special_capture.call_args.kwargs['frame_stamp'], 100.)
        self.assertFalse(self.task._special_capture.call_args.kwargs['pose_verified'])


if __name__ == '__main__':
    unittest.main()
