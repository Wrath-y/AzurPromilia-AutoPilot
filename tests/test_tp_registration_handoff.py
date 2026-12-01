"""跨图 TP 配准新鲜帧交接；纯替身，不建立游戏截图或输入通道。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.map.wasd_navigation import NavigationError
from src.tasks.onetime import special_kibo_scan_task as module
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask as Task
from src.tasks.screen_state import ADVENTURE_MAP, WORLD_MAP, ScreenState


class ArrivalReached(Exception):
    pass


class TeleportRegistrationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.clock = 100.
        self.old = np.full((2, 2, 3), 1, dtype=np.uint8)
        self.fresh = np.full((2, 2, 3), 2, dtype=np.uint8)
        self.retry = np.full((2, 2, 3), 3, dtype=np.uint8)
        self.matrix = np.eye(2, 3)
        self.frames = iter([(self.fresh, 101.), (self.retry, 102.)])
        registrar = SimpleNamespace(solve_affine=Mock(return_value=self.matrix),
            world_to_px=Mock(return_value=(500., 400.)), last_inliers=31,
            last_residual_world=2.)
        self.task = task = SimpleNamespace(
            storage_root=Path(temp.name), _first_report={}, _patrol_map_id='felis',
            _patrol_units=3.2768, _wasd_context=SimpleNamespace(camera_id='synthetic'),
            _patrol_control_settings={'mode': module.PATROL_CONTROL_FIXED},
            _patrol_budget=Mock(), _perception_reset=Mock(), _flight=SimpleNamespace(hold=Mock()),
            _first_fresh_frame=Mock(return_value=(self.old, 99.)),
            _diagnostic_screen=Mock(return_value='bigmap'),
            _classify_screen=Mock(return_value=ScreenState('bigmap', ADVENTURE_MAP, '弗利斯城邦', (), 'ocr')),
            _ocr_boxes=Mock(return_value=[]),
            _patrol_load_adventure_landmarks=Mock(return_value={
                '弗利斯城邦': frozenset({'融冬飞瀑'}), '新芽山谷': frozenset({'风障山坞'})}),
            _patrol_current_map_name=Mock(return_value='弗利斯城邦'),
            _patrol_target_map_name=lambda: '弗利斯城邦',
            _patrol_ensure_target_adventure_map=Mock(return_value=True),
            _patrol_tp_needs_city_select=Mock(return_value=False),
            _bigmap_registrar=registrar, log_info=Mock(), sleep=self.sleep,
            ocr=Mock(return_value=[]), lang=SimpleNamespace(patrol=SimpleNamespace(custom_marker_panel='标点')),
            _patrol_map_input=Mock(), _patrol_teleport_button=Mock(return_value=(1700, 900)),
            _patrol_wait_tp_arrival=Mock(side_effect=ArrivalReached), _open_bigmap=Mock(return_value=True))
        task._first_fresh_frames = Mock(side_effect=self.fresh_frames)
        task._patrol_read_map_identity = lambda frame, state: Task._patrol_read_map_identity(task, frame, state)
        task._patrol_tp_registration_frame = lambda **kw: Task._patrol_tp_registration_frame(task, **kw)
        task._patrol_tp_affine = lambda frame, stamp: Task._patrol_tp_affine(task, frame, stamp)
        self.addCleanup(patch.stopall)
        patch.object(module, 'game_input_allowed', return_value=True).start()
        patch.object(module.time, 'perf_counter', side_effect=lambda: self.clock).start()
        self.cache = patch.object(module, 'TPObservationStore').start()
        self.cache.return_value.lookup.return_value = None

    def sleep(self, seconds):
        self.clock += seconds

    def fresh_frames(self, *, time_out, previous):
        frame, stamp = next(self.frames)
        self.assertGreater(stamp, previous)
        yield frame, stamp

    def teleport(self):
        return Task._patrol_teleport(self.task, {'name': '简易星脉', 'x': 160.3, 'y': -83.2}, None, None)

    def test_cross_map_discards_old_frame_before_projection_and_single_transfer(self):
        with self.assertRaises(ArrivalReached):
            self.teleport()
        solve = self.task._bigmap_registrar.solve_affine
        self.assertEqual(solve.call_count, 1)
        self.assertIs(solve.call_args.args[0], self.fresh)
        self.assertEqual(self.task._patrol_map_input.call_count, 2)
        self.task._patrol_map_input.assert_any_call(1700, 900, allow_panel=True)
        self.assertEqual(self.task._first_report['teleport']['registration_frames'][0]['reason'], 'target_map_confirmed')

    def test_catalog_departure_uses_cache_only_as_prior(self):
        self.cache.return_value.lookup.return_value = {'old': True}
        with self.assertRaises(ArrivalReached):
            Task._patrol_teleport(self.task, dict(x=160.3, y=-83.2, name='简易星脉',
                catalog_kind='teleport', catalog_map_id='felis'), None, None)
        self.cache.return_value.lookup.assert_called_once()
        self.task._patrol_wait_tp_arrival.assert_called_once_with({'old': True})

    def test_none_then_valid_retries_new_frame_without_extra_transfer(self):
        self.task._bigmap_registrar.solve_affine.side_effect = [None, self.matrix]
        with self.assertRaises(ArrivalReached):
            self.teleport()
        calls = self.task._bigmap_registrar.solve_affine.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0].args[0], self.fresh)
        self.assertIs(calls[1].args[0], self.retry)
        self.assertEqual(self.task._patrol_map_input.call_count, 2)
        attempts = self.task._first_report['teleport']['registration_attempts']
        self.assertEqual([row['matched'] for row in attempts], [False, True])

    def test_two_failures_stop_without_click_or_third_attempt(self):
        self.task._bigmap_registrar.solve_affine.return_value = None
        with self.assertRaisesRegex(NavigationError, '2 次失败'):
            self.teleport()
        self.assertEqual(self.task._bigmap_registrar.solve_affine.call_count, 2)
        self.task._patrol_map_input.assert_not_called()
        self.task._patrol_wait_tp_arrival.assert_not_called()

    def test_programming_error_propagates_without_retry(self):
        self.task._bigmap_registrar.solve_affine.side_effect = TypeError('synthetic bug')
        with self.assertRaisesRegex(TypeError, 'synthetic bug'):
            self.teleport()
        self.assertEqual(self.task._bigmap_registrar.solve_affine.call_count, 1)
        self.assertEqual(self.task._first_fresh_frames.call_count, 1)
        self.task._patrol_map_input.assert_not_called()

    def test_focus_denial_before_retry_is_not_refocused_or_retried(self):
        self.task._bigmap_registrar.solve_affine.return_value = None
        with patch.object(module, 'game_input_allowed', side_effect=[True, True, False]):
            with self.assertRaisesRegex(NavigationError, '输入门控拒绝'):
                self.teleport()
        self.assertEqual(self.task._bigmap_registrar.solve_affine.call_count, 1)
        self.task._patrol_map_input.assert_not_called()
        self.assertEqual(self.task._first_fresh_frames.call_count, 1)

    def test_budget_or_cancellation_propagates_before_second_frame(self):
        for error in (NavigationError('巡航已暂停/停止'), NavigationError('预算用尽'), OSError('synthetic')):
            with self.subTest(error=str(error)):
                self.task._first_report = {'teleport': {}}
                self.task._bigmap_registrar.solve_affine.reset_mock(return_value=True, side_effect=True)
                self.task._bigmap_registrar.solve_affine.return_value = None
                self.task._patrol_budget.side_effect = [None, error]
                with self.assertRaises(type(error)):
                    self.task._patrol_tp_affine(self.fresh, 99.)
                self.assertEqual(self.task._bigmap_registrar.solve_affine.call_count, 1)
                self.task._patrol_map_input.assert_not_called()

    def test_target_context_change_stops_before_second_affine(self):
        self.task._first_report = {'teleport': {}}
        def change_map(seconds):
            self.sleep(seconds)
            self.task._patrol_map_id = 'sprout_valley'
        self.task.sleep = change_map
        self.task._bigmap_registrar.solve_affine.return_value = None
        with self.assertRaisesRegex(NavigationError, '上下文已变更'):
            self.task._patrol_tp_affine(self.fresh, 99.)
        self.assertEqual(self.task._bigmap_registrar.solve_affine.call_count, 1)
        self.task._patrol_map_input.assert_not_called()

    def test_retry_wrong_map_rejected_before_second_affine(self):
        self.task._bigmap_registrar.solve_affine.return_value = None
        self.task._classify_screen.side_effect = [ScreenState('bigmap', ADVENTURE_MAP, name, (), 'ocr')
                                                  for name in ('弗利斯城邦', '新芽山谷')]
        with self.assertRaisesRegex(NavigationError, '地图身份未确认'):
            self.teleport()
        self.assertEqual(self.task._bigmap_registrar.solve_affine.call_count, 1)
        self.task._patrol_map_input.assert_not_called()

    def test_landmark_on_fresh_frame_allows_affine_then_verified_transfer(self):
        self.task._classify_screen.return_value = ScreenState('bigmap', ADVENTURE_MAP, '', (), 'ocr')
        self.task._ocr_boxes.return_value = [SimpleNamespace(name='融冬飞瀑', confidence=.99)]
        with self.assertRaises(ArrivalReached):
            self.teleport()
        self.task._bigmap_registrar.solve_affine.assert_called_once_with(self.fresh)
        self.assertEqual(self.task._patrol_map_input.call_count, 2)
        rows = self.task._first_report['teleport']['registration_frames']
        self.assertEqual(rows[0]['identity'], dict(name='弗利斯城邦', source='ground_landmark',
                                                  landmarks=('融冬飞瀑',)))

    def test_retry_cannot_carry_landmark_identity_over_from_an_older_frame(self):
        self.task._classify_screen.return_value = ScreenState('bigmap', ADVENTURE_MAP, '', (), 'ocr')
        self.task._ocr_boxes.side_effect = [[SimpleNamespace(name='融冬飞瀑', confidence=.99)], []]
        self.task._bigmap_registrar.solve_affine.return_value = None
        with self.assertRaisesRegex(NavigationError, '地图身份未确认'):
            self.teleport()
        self.task._bigmap_registrar.solve_affine.assert_called_once_with(self.fresh)
        self.task._patrol_map_input.assert_not_called()
        rows = self.task._first_report['teleport']['registration_frames']
        self.assertEqual([row['identity']['source'] for row in rows], ['ground_landmark', 'unreadable'])

    def test_world_level_and_conflicting_titles_reject_without_reading_ground(self):
        for state in (ScreenState('bigmap', WORLD_MAP, '', (), 'ocr'),
                      ScreenState('bigmap', ADVENTURE_MAP, '', (), 'ocr', title_conflict=True)):
            with self.subTest(state=state):
                self.frames = iter([(self.fresh, 101.)])
                self.task._classify_screen.return_value = state
                with self.assertRaisesRegex(NavigationError, '地图身份未确认'):
                    self.teleport()
                self.task._ocr_boxes.assert_not_called()
                self.task._bigmap_registrar.solve_affine.assert_not_called()
                self.task._patrol_map_input.assert_not_called()

    def test_landmark_identity_cannot_replace_affine_registration(self):
        self.task._classify_screen.return_value = ScreenState('bigmap', ADVENTURE_MAP, '', (), 'ocr')
        self.task._ocr_boxes.return_value = [SimpleNamespace(name='融冬飞瀑', confidence=.99)]
        self.task._bigmap_registrar.solve_affine.return_value = None
        with self.assertRaisesRegex(NavigationError, '仿射配准不可用'):
            self.teleport()
        self.assertEqual(self.task._bigmap_registrar.solve_affine.call_count, 2)
        self.task._patrol_map_input.assert_not_called()
        self.task._patrol_wait_tp_arrival.assert_not_called()

    def test_reopened_map_rechecks_identity_and_fresh_frame(self):
        self.task._patrol_teleport_button.side_effect = [None, (1700, 900)]
        with self.assertRaises(ArrivalReached):
            self.teleport()
        self.assertEqual(self.task._patrol_ensure_target_adventure_map.call_count, 2)
        self.assertTrue(all(call.kwargs == {'trust_current_view': False}
                            for call in self.task._patrol_ensure_target_adventure_map.call_args_list))
        calls = self.task._bigmap_registrar.solve_affine.call_args_list
        self.assertIs(calls[1].args[0], self.retry)
        transfers = [call for call in self.task._patrol_map_input.call_args_list if call.kwargs.get('allow_panel')]
        self.assertEqual(len(transfers), 1)

    def test_zoom_retains_identity_without_repeating_banner_check(self):
        self.task._bigmap_registrar.world_to_px.side_effect = [(0., 0.), (500., 400.)]
        self.task._first_fresh_frame.side_effect = [(self.old, 99.), (self.retry, 102.)]
        with self.assertRaises(ArrivalReached):
            self.teleport()
        self.assertEqual(self.task._patrol_ensure_target_adventure_map.call_count, 1)
        self.assertEqual(self.task._classify_screen.call_count, 1)
        self.task._patrol_current_map_name.assert_not_called()
        self.assertEqual(sum(bool(call.kwargs.get('wheel')) for call in self.task._patrol_map_input.call_args_list), 3)


if __name__ == '__main__':
    unittest.main()
