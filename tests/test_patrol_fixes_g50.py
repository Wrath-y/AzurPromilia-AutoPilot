"""G50 实机反馈：开图定位慢 10 秒、TP 加载画面误判落地、别的地图开局定位被拒。

离线替身，不连游戏、不发真实输入。
"""
from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.tasks.onetime import special_kibo_scan_task as task_module
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
from src.tasks.screen_state import ADVENTURE_MAP
from src.map.wasd_navigation import NavigationError

ROOT = Path(__file__).resolve().parents[1]


class FakeClock:
    def __init__(self, now=100.):
        self.now = now

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class RecognitionBudgetTests(unittest.TestCase):
    def test_full_budget_runs_at_most_every_interval(self):
        clock = FakeClock()
        task = SimpleNamespace(_patrol_budget=Mock(), _patrol_interrupted=False)
        with patch.object(task_module.time, 'perf_counter', clock.perf_counter):
            check = SpecialKiboScanTask._patrol_recognition_budget(task, .15)
            for _ in range(4000):
                check()
                clock.now += .0005   # 一帧 4000 次回调约 2 秒
        self.assertLessEqual(task._patrol_budget.call_count, 15)
        self.assertGreaterEqual(task._patrol_budget.call_count, 13)

    def test_stop_flag_is_checked_on_every_call(self):
        task = SimpleNamespace(_patrol_budget=Mock(), _patrol_interrupted=False)
        check = SpecialKiboScanTask._patrol_recognition_budget(task, .15)
        check()
        task._patrol_interrupted = True
        with self.assertRaises(NavigationError):
            check()

    def test_budget_failure_propagates(self):
        task = SimpleNamespace(_patrol_budget=Mock(side_effect=NavigationError('预算用尽')),
                               _patrol_interrupted=False)
        with self.assertRaises(NavigationError):
            SpecialKiboScanTask._patrol_recognition_budget(task, .15)()

    def test_bigmap_observe_uses_throttled_check(self):
        source = (ROOT / 'src/tasks/onetime/special_kibo_scan_task.py').read_text(encoding='utf-8')
        self.assertIn('check_cancelled=self._patrol_recognition_budget()', source)
        self.assertNotIn('check_cancelled=self._patrol_budget)', source)


def arrival_task(frames, clock, *, cached):
    """``frames``：依次返回 (screen, hud_score)，每帧推进 0.5 秒。"""
    queue = list(frames)
    current = {}

    def fresh_frames(time_out=45):
        while queue:
            current['frame'] = queue.pop(0)
            clock.now += .5
            yield current['frame'], clock.now
        raise NavigationError('等待截图超时')

    return SimpleNamespace(
        _first_fresh_frames=fresh_frames, _patrol_budget=lambda: None,
        _diagnostic_screen=lambda frame: frame[0], _flight=SimpleNamespace(release_all=lambda: True),
        _world_hud_score=lambda frame: frame[1], log_info=Mock(), _first_report={'teleport': {}},
        TP_ARRIVAL_HUD_MIN_SCORE=SpecialKiboScanTask.TP_ARRIVAL_HUD_MIN_SCORE,
        TP_ARRIVAL_MIN_WAIT_SECONDS=SpecialKiboScanTask.TP_ARRIVAL_MIN_WAIT_SECONDS)


class TeleportArrivalWaitTests(unittest.TestCase):
    def wait(self, frames, *, cached=None):
        clock = FakeClock()
        task = arrival_task(frames, clock, cached=cached)
        with patch.object(task_module.time, 'perf_counter', clock.perf_counter):
            result = SpecialKiboScanTask._patrol_wait_tp_arrival(task, cached)
        return result, task, clock

    def test_loading_screen_is_not_arrival(self):
        # 实机 2026-10-31 run 2：加载画面被判 world，旧 HUD 检查 threshold=0 照样命中。
        loading = [('world', 0.)] * 8
        landed = [('world', .97)] * 6
        (cache_ready, cached, stamp), task, _ = self.wait(
            [('bigmap', None)] * 2 + loading + landed, cached={'heading_deg': 1.})
        self.assertTrue(cache_ready)
        self.assertGreaterEqual(stamp, 100. + .5 * (2 + 8 + 4))
        self.assertTrue(task._first_report['teleport']['arrival_wait']['loading_seen'])

    def test_old_view_with_hud_needs_minimum_wait(self):
        frames = [('world', .97)] * 30
        (cache_ready, _, stamp), _, _ = self.wait(frames, cached={'heading_deg': 1.})
        self.assertTrue(cache_ready)
        self.assertGreaterEqual(stamp - 100., SpecialKiboScanTask.TP_ARRIVAL_MIN_WAIT_SECONDS)

    def test_cached_arrival_without_hud_falls_back_to_map_observation(self):
        (cache_ready, cached, _), task, _ = self.wait([('world', .1)] * 70, cached={'heading_deg': 1.})
        self.assertFalse(cache_ready)
        self.assertIsNotNone(cached, '缓存还在，调用方改走大地图实测')
        self.assertIn('falling back', task.log_info.call_args.args[0])

    def test_uncached_arrival_without_hud_accepts_stable_world_after_30s(self):
        (cache_ready, cached, stamp), task, _ = self.wait([('world', .1)] * 70)
        self.assertFalse(cache_ready)
        self.assertGreaterEqual(stamp - 100., 30.)
        self.assertFalse(task._first_report['teleport']['arrival_wait']['hud_confirmed'])

    def test_hud_feature_unavailable_drops_cache(self):
        (cache_ready, cached, _), _, _ = self.wait([('world', None)] * 20, cached={'heading_deg': 1.})
        self.assertFalse(cache_ready)
        self.assertIsNone(cached)

    def test_never_world_times_out(self):
        with self.assertRaises(NavigationError):
            self.wait([('bigmap', None)] * 5)


class WorldHudScoreTests(unittest.TestCase):
    def test_score_comes_from_match_confidence_with_explicit_threshold(self):
        task = SimpleNamespace(find_one=Mock(return_value=SimpleNamespace(confidence=.93)), log_info=Mock())
        self.assertAlmostEqual(SpecialKiboScanTask._world_hud_score(task, object()), .93)
        self.assertEqual(task.find_one.call_args.kwargs['threshold'], 0)
        task.find_one.return_value = None
        self.assertEqual(SpecialKiboScanTask._world_hud_score(task, object()), 0.)
        task.find_one.side_effect = KeyError('char_button')
        self.assertIsNone(SpecialKiboScanTask._world_hud_score(task, object()))


def origin_task(banner, *, observe):
    return SimpleNamespace(
        _first_transition=Mock(), _first_fresh_frame=lambda: (None, 1.),
        _classify_screen=lambda frame, force=False: SimpleNamespace(
            is_bigmap=True, map_level=ADVENTURE_MAP, map_name=banner),
        _patrol_current_map_name=lambda frame: banner, _patrol_target_map_name=lambda: '弗利斯城邦',
        _patrol_observe_with_retry=observe, _first_report={}, log_info=Mock(),
        START_ORIGIN_SKIPPABLE=SpecialKiboScanTask.START_ORIGIN_SKIPPABLE)


class StartOriginTests(unittest.TestCase):
    def test_other_map_skips_localization_for_route_mode(self):
        observe = Mock()
        task = origin_task('新芽山谷', observe=observe)
        task._patrol_budget = Mock()
        self.assertEqual(SpecialKiboScanTask._patrol_start_origin(task, required=False), (None, None))
        observe.assert_not_called()
        self.assertEqual(task._first_report['start_origin']['skipped'], 'authored_route_uses_tp_origin')

    def test_other_map_is_an_error_when_position_is_required(self):
        task = origin_task('新芽山谷', observe=Mock())
        with self.assertRaises(NavigationError) as caught:
            SpecialKiboScanTask._patrol_start_origin(task, required=True)
        self.assertIn('新芽山谷', str(caught.exception))

    def test_unreadable_title_does_not_authorize_position_on_an_unknown_map(self):
        task = origin_task('', observe=Mock())
        task.sleep = Mock()
        task._patrol_budget = Mock()
        self.assertEqual(SpecialKiboScanTask._patrol_start_origin(task, required=False), (None, None))
        self.assertEqual(task.sleep.call_count, 0)
        self.assertEqual(task._first_report['start_origin']['skipped'], 'authored_route_uses_tp_origin')
        task._patrol_observe_with_retry.assert_not_called()
        with self.assertRaisesRegex(NavigationError, '顶部冒险地图标题'):
            SpecialKiboScanTask._patrol_start_origin(task, required=True)

    def test_target_map_localizes_normally(self):
        observe = Mock(return_value=('origin', 3.))
        task = origin_task('弗利斯城邦', observe=observe)
        self.assertEqual(SpecialKiboScanTask._patrol_start_origin(task, required=True), ('origin', 3.))
        observe.assert_called_once_with('ground_origin', leave_map_open=True)

    def test_route_mode_checks_budget_without_unused_origin_measurement(self):
        task = origin_task('弗利斯城邦', observe=Mock(side_effect=NavigationError('配准被拒绝')))
        task._patrol_budget = Mock()
        self.assertEqual(SpecialKiboScanTask._patrol_start_origin(task, required=False), (None, None))
        task._patrol_observe_with_retry.assert_not_called()
        task._patrol_budget.side_effect = NavigationError('巡航已暂停/停止')
        with self.assertRaises(NavigationError):
            SpecialKiboScanTask._patrol_start_origin(task, required=False)
        task = origin_task('弗利斯城邦', observe=Mock(side_effect=NavigationError('单帧角色标记或同帧仿射配准被拒绝')))
        with self.assertRaises(NavigationError):
            SpecialKiboScanTask._patrol_start_origin(task, required=True)

    def test_run_passes_requirement_by_mode(self):
        source = (ROOT / 'src/tasks/onetime/special_kibo_scan_task.py').read_text(encoding='utf-8')
        self.assertIn('origin_required = station_mode or (edited_route is None and not multi_routes)', source)
        self.assertIn('self._patrol_start_origin(required=origin_required)', source)


class MapBoundaryTooltipTests(unittest.TestCase):
    def test_boundary_polygon_is_not_hoverable(self):
        source = (ROOT / 'frontend/src/features/map/MapView.tsx').read_text(encoding='utf-8')
        self.assertNotIn("bindTooltip('地图边界')", source)
        self.assertIn("dashArray: '6 4', interactive: false", source)


if __name__ == '__main__':
    unittest.main()
