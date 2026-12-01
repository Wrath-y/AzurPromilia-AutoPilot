"""v30缓存TP的本次小地图接手；只用合成帧/定位/箭头，不创建真实捕获或输入。"""
from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from src.map.geometry import Point
from src.map.patrol_motion import TPObservationStore
from src.map import tp_baseline
from src.map.tp_arrival import MinimapArrival, matches
from src.map.wasd_navigation import Context, Measurement, NavigationError
from src.tasks.onetime import special_kibo_scan_task as module
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask as Task


MID = 'sprout_valley'
TP = dict(x=1407.2, y=239.1, name='合成TP')
CAMERA = 'manual-fixed-camera'
HISTORICAL = 1795266504.96103


class CachedArrivalTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.map_file = self.root / 'synthetic-map.bin'
        self.map_bytes = b'only-mock-map-content-v30'
        self.map_file.write_bytes(self.map_bytes)
        self.world = NS(base_image_path=self.map_file)
        self.clock = 100.
        self.frames = []
        self.context = Context(MID, CAMERA, 'mock-speed', 'mock-calibration')
        self.cached = tp_baseline.sample(MID, '1407.2,239.1')
        self.cached['baseline']['map_sha256'] = hashlib.sha256(self.map_bytes).hexdigest()
        self.cache_before = deepcopy(self.cached)
        self.task = NS(storage_root=self.root, config={'地图': '合成地图'},
            _registry=NS(get=Mock(return_value=self.world)), _patrol_map_id=MID,
            _patrol_units=3.2768, _patrol_minimap_radius_m=70., _patrol_mask_snapshot=False,
            _wasd_context=self.context, _first_report={'teleport': {'target': dict(TP)}},
            _patrol_load_base_image=Mock(return_value=object()), _patrol_budget=Mock(),
            _diagnostic_screen=Mock(side_effect=lambda frame: frame.screen),
            _patrol_arrival_heading=None, _special_pose=None, _special_pose_verified=False,
            sleep=self.sleep)
        self.task._first_fresh_frames = Mock(side_effect=self.fresh_frames)
        self.enterContext(patch.object(module.time, 'perf_counter', side_effect=lambda: self.clock))
        self.allowed = self.enterContext(patch.object(module, 'game_input_allowed', return_value=True))
        self.grid = self.enterContext(patch('src.autopilot.localizer.CorridorImage.recording_grid', return_value=object()))
        self.localizer = NS(locate=Mock(side_effect=lambda frame, stamp, **kwargs: frame.fix))
        self.matcher_factory = self.enterContext(patch('src.map.recording_localizer.RecordingSiftLocalizer',
                                                       return_value=self.localizer))
        self.reader = NS(read_frame=Mock(side_effect=lambda frame: frame.arrow))
        self.reader_factory = self.enterContext(patch('src.autopilot.arrow.ArrowReader', return_value=self.reader))
        self.flight = self.enterContext(patch('src.image.flight_pixel_detector.detect_flight_pixels',
                                              side_effect=lambda frame: NS(status=frame.phase)))

    def sleep(self, seconds):
        self.clock += seconds

    def frame(self, stamp, *, xy=None, heading=71., accepted=True, arrow_ok=True,
              phase='ground', sigma=3., screen='world', age=.01):
        return NS(stamp=stamp, age=age, screen=screen, phase=phase,
                  fix=NS(accepted=accepted, position=xy or (1423.55, 208.9),
                         captured_at=stamp, sigma=sigma),
                  arrow=NS(accepted=arrow_ok, heading=heading))

    def good(self, start=101., *, phase='ground', sigma=3.):
        return [self.frame(start + offset, phase=phase, sigma=sigma) for offset in (0., .05, .10)]

    def fresh_frames(self, *, time_out, previous):
        frame = self.frames.pop(0) if self.frames else self.frame(self.clock, accepted=False)
        self.clock = max(self.clock, frame.stamp + frame.age)
        yield frame, frame.stamp

    def arrive(self):
        return Task._patrol_cached_arrival(self.task, TP, self.cached, 100.)

    def assert_no_current(self):
        self.assertNotIn('minimap_registration', self.task._first_report['teleport'])
        self.assertIsNone(self.task._special_pose)
        self.assertIsNone(self.task._patrol_arrival_heading)
        self.assertEqual(self.cached, self.cache_before)

    def test_three_fresh_frames_register_original_stamp_and_keep_cache_historical(self):
        self.frames = self.good()
        result = self.arrive()
        self.assertIsNotNone(result)
        origin, error = result
        self.assertEqual(origin.source, 'minimap_tp_arrival')
        self.assertFalse(origin.verified)
        self.assertEqual(origin.context, self.context)
        self.assertEqual(origin.captured_at, 101.10)
        self.assertEqual(origin.position.as_tuple(), (1423.55, 208.9))
        self.assertEqual(error, 3.)
        self.assertEqual(self.task._first_fresh_frames.call_count, 3)
        self.assertEqual(self.localizer.locate.call_count, 3)
        self.assertTrue(all(call.kwargs['prior'] == tuple(self.cached['actual_player_xy'])
                            and call.kwargs['search_radius'] == 180. for call in self.localizer.locate.call_args_list))
        report = self.task._first_report['teleport']
        current = report['minimap_registration']
        self.assertEqual(current['captured_at'], origin.captured_at)
        self.assertEqual(current['world_captured_at'], origin.captured_at)
        self.assertEqual(current['frame_id'], origin.frame_id)
        self.assertEqual(current['phase'], 'ground')
        self.assertEqual(current['cache_timestamp'], HISTORICAL)
        self.assertFalse(current['historical_cache_verified'])
        self.assertFalse(report['arrival_visual_verified'])
        self.assertEqual(report['cache_recorded_at'], HISTORICAL)
        self.assertNotEqual(report['cache_recorded_at'], origin.captured_at)
        self.assertEqual(self.task._first_world_ready_at, origin.captured_at)
        self.assertFalse(self.task._special_pose_verified)
        self.assertTrue(matches(self.task, origin, error, now=101.2))
        self.assertEqual(self.cached, self.cache_before)
        self.assertEqual(self.map_file.read_bytes(), self.map_bytes)
        self.assertEqual(list(self.root.iterdir()), [self.map_file])

    def test_airborne_phase_is_current_observation_not_historical_context(self):
        self.frames = self.good(phase='airborne')
        origin, error = self.arrive()
        self.assertEqual(self.task._first_report['teleport']['minimap_registration']['phase'], 'air')
        self.assertTrue(matches(self.task, origin, error, now=origin.captured_at + .1))

    def test_three_frames_need_at_least_eighty_ms_and_no_bad_frame_between(self):
        self.frames = [self.frame(stamp) for stamp in (101., 101.02, 101.04, 101.10)]
        origin, _ = self.arrive()
        self.assertEqual(origin.captured_at, 101.10)
        self.assertEqual(self.task._first_fresh_frames.call_count, 4)

    def test_rejected_position_or_unknown_phase_resets_three_frame_window(self):
        for invalid in ({'accepted': False}, {'arrow_ok': False}, {'phase': 'unavailable'}, {'screen': 'menu'}):
            with self.subTest(invalid=invalid):
                self.clock = 100.
                self.task._first_report = {'teleport': {'target': dict(TP)}}
                self.task._first_fresh_frames.reset_mock()
                recovered = self.good(101.3)
                self.frames = self.good()[:2] + [self.frame(101.10, **invalid)] + recovered
                origin, _ = self.arrive()
                self.assertEqual(origin.captured_at, recovered[-1].stamp)
                self.assertEqual(self.task._first_fresh_frames.call_count, 6)

    def test_capture_timeout_falls_back_without_publishing_prior(self):
        self.task._first_fresh_frames.side_effect = None
        self.task._first_fresh_frames.return_value = iter(())
        self.assertIsNone(self.arrive())
        self.assert_no_current()
        self.task._first_fresh_frames.side_effect = NavigationError('等待截图超时（4 秒）：无帧')
        self.assertIsNone(self.arrive())
        self.assert_no_current()

    def test_fresh_position_or_heading_conflicts_fall_back_without_publishing_prior(self):
        for invalid in ({'xy': (1600., 210.)}, {'heading': 120.}):
            with self.subTest(invalid=invalid):
                self.clock = 100.
                self.task._first_report = {'teleport': {'target': dict(TP)}}
                self.frames = [self.frame(101., **invalid)]
                self.assertIsNone(self.arrive())
                self.assertEqual(self.task._first_report['teleport']['cache_fallback'], 'current_minimap_conflicts')
                self.assert_no_current()

    def test_no_accepted_observation_or_stale_frames_return_none(self):
        self.frames = []
        self.assertIsNone(self.arrive())
        self.assert_no_current()
        self.clock = 100.
        self.frames = [self.frame(stamp, age=.9) for stamp in (101., 102., 103.)]
        self.assertIsNone(self.arrive())
        self.assert_no_current()

    def test_uncertainty_over_current_arrival_gate_falls_back(self):
        self.frames = self.good(sigma=6 * self.task._patrol_units + .01)
        self.assertIsNone(self.arrive())
        self.assert_no_current()

    def test_focus_cancel_and_budget_errors_propagate_without_fallback(self):
        self.frames = self.good()
        self.allowed.return_value = False
        with self.assertRaisesRegex(NavigationError, '失焦或任务停止'):
            self.arrive()
        self.task._first_fresh_frames.assert_not_called()
        self.assert_no_current()
        self.allowed.return_value = True
        for error in (NavigationError('预算用尽'), NavigationError('巡航已暂停/停止'), OSError('模拟预算异常')):
            with self.subTest(error=str(error)):
                self.task._patrol_budget.side_effect = error
                with self.assertRaises(type(error)) as caught:
                    self.arrive()
                self.assertIs(caught.exception, error)
                self.task._first_fresh_frames.assert_not_called()
                self.assert_no_current()

    def test_cancellation_after_first_frame_never_completes_three_frame_registration(self):
        self.frames = self.good()
        self.allowed.side_effect = [True, False]
        with self.assertRaisesRegex(NavigationError, '失焦或任务停止'):
            self.arrive()
        self.assertEqual(self.task._first_fresh_frames.call_count, 1)
        self.assert_no_current()

    def test_map_baseline_hash_mismatch_returns_none_before_localizer_or_frames(self):
        self.cached['baseline']['map_sha256'] = '0' * 64
        self.cache_before = deepcopy(self.cached)
        self.assertIsNone(self.arrive())
        self.assertEqual(self.task._first_report['teleport']['cache_fallback'], 'map_content_changed')
        self.task._patrol_load_base_image.assert_not_called()
        self.grid.assert_not_called()
        self.matcher_factory.assert_not_called()
        self.reader_factory.assert_not_called()
        self.task._first_fresh_frames.assert_not_called()
        self.assert_no_current()
        self.assertEqual(self.map_file.read_bytes(), self.map_bytes)

    def test_matches_rejects_cache_source_identity_changes_and_expiry_without_restamping(self):
        self.frames = self.good()
        origin, error = self.arrive()
        original_stamp = origin.captured_at
        row = deepcopy(self.task._first_report['teleport']['minimap_registration'])
        self.assertTrue(matches(self.task, origin, error, now=original_stamp + .1))
        for candidate in (replace(origin, source='tp_observation_cache'),
                          replace(origin, source='dead_reckoning'),
                          replace(origin, frame_id='other-frame'),
                          replace(origin, captured_at=original_stamp + .01),
                          replace(origin, context=Context(MID, CAMERA, 'other-speed', 'other-calibration'))):
            with self.subTest(candidate=candidate):
                self.assertFalse(matches(self.task, candidate, error, now=original_stamp + .1))
        for key, value in (('map_id', 'felis'), ('tp_xy', [0., 0.]), ('phase', 'unknown'),
                           ('historical_cache_verified', True), ('source', 'tp_observation_cache'),
                           ('captured_at', HISTORICAL), ('heading', float('nan'))):
            with self.subTest(field=key):
                self.task._first_report['teleport']['minimap_registration'] = {**row, key: value}
                self.assertFalse(matches(self.task, origin, error, now=original_stamp + .1))
        self.task._first_report['teleport']['minimap_registration'] = row
        self.assertFalse(matches(self.task, origin, error, now=original_stamp - .01))
        self.assertFalse(matches(self.task, origin, error, now=original_stamp + 2.01))
        self.assertFalse(matches(self.task, origin, -1., now=original_stamp))
        self.assertFalse(matches(self.task, origin, 6 * self.task._patrol_units + .01, now=original_stamp))
        self.assertEqual(origin.captured_at, original_stamp)
        self.assertEqual(self.task._first_report['teleport']['minimap_registration'], row)
        self.assertEqual(self.cached, self.cache_before)

    def test_minimap_arrival_projection_keeps_separate_cache_and_source_stamps(self):
        current = MinimapArrival(MID, (TP['x'], TP['y']), 'source-frame', 10., 10., 71., 'ground', HISTORICAL)
        projected = current.to_dict()
        self.assertEqual(projected['captured_at'], 10.)
        self.assertEqual(projected['world_captured_at'], 10.)
        self.assertEqual(projected['cache_timestamp'], HISTORICAL)
        self.assertFalse(projected['historical_cache_verified'])
        projected['tp_xy'][0] = 0
        self.assertEqual(current.tp_xy, (TP['x'], TP['y']))


class CacheBaselineStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / 'tp-observations.json'
        self.store = TPObservationStore(self.path)

    def lookup(self, store=None):
        return (store or self.store).lookup(MID, TP, camera_id=CAMERA, max_landing_distance=300.)

    def test_readonly_baseline_fallback_is_historical_and_does_not_seed_file(self):
        baseline = self.lookup()
        self.assertFalse(self.path.exists())
        self.assertEqual(baseline['timestamp'], HISTORICAL)
        self.assertFalse(baseline['baseline']['consistent'])
        self.assertFalse(baseline['baseline']['same_frame_heading'])
        self.assertEqual(baseline['baseline']['map_sha256'], tp_baseline.MAP_HASHES[MID])
        self.assertEqual(len(baseline['baseline']['source_sha256']), 64)
        baseline['actual_player_xy'][0] = 0
        self.assertNotEqual(self.lookup()['actual_player_xy'][0], 0)

    def test_persisted_user_measurement_takes_priority_over_builtin_baseline(self):
        self.store.record(MID, TP, session_id='mock-current-run', timestamp=HISTORICAL + 1,
            actual_player_xy=(1410., 230.), heading_deg=72., heading_quality={'accepted': True},
            context={'actual_teleport': True, 'camera_id': CAMERA, 'uncertainty_world': 3.,
                     'capture_timestamp': 101.10})
        before = self.path.read_bytes()
        with patch.object(tp_baseline, 'sample', side_effect=AssertionError('已有用户实测不能退回baseline')):
            current = self.lookup(TPObservationStore(self.path))
        self.assertEqual(current['session_id'], 'mock-current-run')
        self.assertEqual(current['context']['capture_timestamp'], 101.10)
        self.assertNotIn('baseline', current)
        self.assertEqual(self.path.read_bytes(), before)

    def test_tuple_invalidation_persists_baseline_tombstone_and_clears_samples(self):
        self.assertIsNotNone(self.lookup())
        self.store.record(MID, TP, session_id='old-user-run', timestamp=HISTORICAL + 1,
            actual_player_xy=(1410., 230.), heading_deg=72., heading_quality={'accepted': True},
            context={'actual_teleport': True, 'camera_id': CAMERA, 'uncertainty_world': 3.})
        self.store.invalidate(MID, (TP['x'], TP['y']))
        reloaded = TPObservationStore(self.path)
        self.assertIsNone(self.lookup(reloaded))
        self.assertEqual(reloaded.data['baseline_invalidations'][MID]['1407.2,239.1'], tp_baseline.VERSION)
        item = reloaded.data['maps'][MID]['teleporters']['1407.2,239.1']
        self.assertEqual(item['samples'], [])
        self.assertEqual(item['session_count'], 0)
        self.assertFalse(item['consistent'])
        self.assertTrue(item['verification_required'])
        before = self.path.read_bytes()
        self.assertIsNone(self.lookup(TPObservationStore(self.path)))
        self.assertEqual(self.path.read_bytes(), before)

    def test_wrong_map_camera_or_landing_budget_cannot_use_baseline(self):
        for mid, camera, maximum in (('felis', CAMERA, 300.), (MID, 'other-camera', 300.),
                                      (MID, CAMERA, 1.), (MID, CAMERA, 0.)):
            with self.subTest(map_id=mid, camera=camera, maximum=maximum):
                self.assertIsNone(self.store.lookup(mid, TP, camera_id=camera, max_landing_distance=maximum))
        self.assertFalse(self.path.exists())
