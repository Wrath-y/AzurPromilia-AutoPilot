"""G46 弧线过点、箭头连续盲推档、TP 大地图新鲜帧等待；纯模型/FakeFlight，不发游戏输入。"""
from collections import Counter
from itertools import repeat
import time
import unittest
from types import SimpleNamespace

import numpy as np

from src.map.camera_navigation import CameraNavConfig
from src.map.wasd_navigation import NavigationError
from tools.camera_navigation_sim import fixture, short_route

ARC = {'镜头弧线过点': True}
SQUARE = ((0., 90.), (90., 90.), (90., 180.))


def run(route, config, *, turn_rate=90., **kwargs):
    runner, task, physics, clock = fixture(route, config=config, **kwargs)
    physics.turn_rate = turn_rate
    return runner, task, physics, clock


def events(runner, name):
    return [e for e in runner.camera_report['events'] if e['event'] == name]


def w_ups(task):
    return [e for e in task._flight.events if e['event'] == 'W_up']


class ArcPassTests(unittest.TestCase):
    def test_ninety_degree_corners_fly_through_without_releasing_W(self):
        runner, task, physics, clock = run(short_route(*SQUARE), ARC)
        result = runner.run()
        self.assertEqual(result['status'], 'complete')
        self.assertEqual([p['kind'] for p in runner.passed],
                         ['tp_departure', 'arc_minimap_pass', 'arc_minimap_pass', 'bigmap_confirmed'])
        # 生产默认持续 W；中间点没有 duty、S、停稳等待或原地转。
        self.assertEqual(len(w_ups(task)), 1)
        self.assertFalse(events(runner, 'turn_throttle_off'))
        self.assertFalse([e for e in task._flight.events if e['event'] == 'S_tap'])
        self.assertFalse(events(runner, 'corner_brake'))
        self.assertFalse(events(runner, 'turn_stop_settled'))
        self.assertEqual(len(events(runner, 'arc_pass')), 2)
        first_w = events(runner, 'forward_start')[0]['at']
        self.assertTrue(all(e['moving'] for e in events(runner, 'yaw_committed') if e['at'] > first_w))
        arc_seconds = clock.now

        legacy, legacy_task, _, legacy_clock = run(short_route(*SQUARE), {})
        self.assertEqual(legacy.run()['status'], 'complete')
        self.assertGreater(len(w_ups(legacy_task)), 5)
        self.assertLess(arc_seconds-100., (legacy_clock.now-100.)*.7)

    def test_pass_cuts_at_most_twenty_meters_before_the_waypoint(self):
        runner, task, physics, clock = run(short_route(*SQUARE), ARC)
        runner.run()
        for event in events(runner, 'arc_pass'):
            self.assertLessEqual(event['cut_world'], 20.*runner.nav.config.units+1e-6)
            self.assertLessEqual(event['distance_world'], 12.+event['cut_world']+1e-6)

    def test_arc_disabled_by_default_keeps_stop_and_turn(self):
        runner, task, physics, clock = run(short_route(*SQUARE), {})
        runner.run()
        self.assertFalse(events(runner, 'arc_pass'))
        self.assertFalse(events(runner, 'arc_yaw'))
        self.assertIn('minimap_navigation_arrival', [p['kind'] for p in runner.passed])

    def test_hairpin_still_stops_at_the_waypoint(self):
        runner, task, physics, clock = run(short_route((0., 90.), (10., 0.)), ARC)
        runner.run()
        self.assertFalse(events(runner, 'arc_pass'))
        self.assertEqual(runner.passed[1]['kind'], 'minimap_navigation_arrival')
        self.assertTrue(events(runner, 'turn_stop_settled'))

    def test_must_reach_and_altitude_points_are_not_arc_passed(self):
        for change in ({'must_reach': True}, {'altitude_seconds': 1.}):
            route = short_route(*SQUARE)
            route[1].update(change)
            runner, task, physics, clock = run(route, ARC)
            runner.cursor = 1
            self.assertFalse(runner._arc_point(), change)
            route[2].update(change)
            runner.cursor = 3
            self.assertFalse(runner._arc_point(), 'final waypoint')

    def test_inverted_mouse_sign_still_stops_safely(self):
        runner, task, physics, clock = run(short_route(*SQUARE), ARC, true_ppd=-15.)
        # 有界本地恢复可能先于两次独立符号证据耗尽；两条路径都必须松键，且不自动反转。
        with self.assertRaisesRegex(NavigationError, '鼠标方向约定冲突|本地恢复次数/总时长耗尽'):
            runner.run()
        self.assertTrue(events(runner, 'arc_no_progress'))
        self.assertFalse(runner.nav.config.invert)
        self.assertFalse(task._flight._held_keys)

    def test_non_bool_setting_is_rejected(self):
        with self.assertRaisesRegex(NavigationError, '弧线'):
            fixture(short_route(*SQUARE), config={'镜头弧线过点': 'yes'})


class WaterDeadReckoningTests(unittest.TestCase):
    ROUTE = ((0., 60.), (80., 140.), (80., 230.))

    def test_water_leg_passes_waypoint_by_arrow_dead_reckoning(self):
        runner, task, physics, clock = run(short_route(*self.ROUTE), ARC, origin_verified=True)
        task._minimap_matcher.visible = lambda f: f.position.y < 40.
        self.assertEqual(runner.run()['status'], 'complete')
        kinds = [p['kind'] for p in runner.passed]
        self.assertIn('arc_estimated_pass', kinds)
        estimated = next(e for e in events(runner, 'arc_pass') if e['kind'] == 'arc_estimated_pass')
        # 推算过点只是导航进度：盲推里程仍在箭头连续档预算内，终点仍走大地图确认。
        self.assertLess(estimated['blind_distance_m'], 150.)
        self.assertEqual(kinds[-1], 'bigmap_confirmed')
        self.assertEqual(len(w_ups(task)), 2)
        self.assertFalse([e for e in task._flight.events if e['event'] == 'S_tap'])

    def budget_requests(self, *, verified):
        runner, task, physics, clock = run(short_route(*self.ROUTE), ARC, origin_verified=verified)
        task._minimap_matcher.visible = lambda f: f.position.y < 40.
        runner.run()
        return [e for e in runner.camera_report['events']
                if e['event'] == 'reanchor_requested' and e['reason'] == 'position_blind_budget']

    def test_arrow_tracked_tier_extends_blind_budget_after_a_bigmap_anchor(self):
        budget = self.budget_requests(verified=True)
        self.assertTrue(budget)
        self.assertEqual(budget[0]['blind_policy'], 'arrow_tracked_16s_150m')
        self.assertGreater(budget[0]['blind_distance_m'], 60.)

    def test_unverified_tp_origin_keeps_normal_first_water_budget(self):
        budget = self.budget_requests(verified=False)
        self.assertEqual(budget[0]['blind_policy'], 'normal_8s_60m')
        self.assertLess(budget[0]['blind_distance_m'], 70.)

    def test_lost_arrow_over_water_does_not_blind_pass(self):
        runner, task, physics, clock = run(short_route(*self.ROUTE), ARC)
        task._minimap_matcher.visible = lambda f: f.position.y < 40.
        runner.reader.visible = lambda f: f.position.y < 40.
        with self.assertRaises(NavigationError):
            runner.run()
        # 无箭头时不能凭推算过点；只有大地图刚给出位置+箭头后的新鲜窗口内才允许。
        for event in events(runner, 'arc_pass'):
            if event['kind'] == 'arc_estimated_pass':
                anchors = [e['at'] for e in events(runner, 'bigmap_anchor_accepted') if e['at'] <= event['at']]
                self.assertTrue(anchors)
                self.assertLessEqual(event['at']-anchors[-1], runner.nav.config.frame_max_age)
        self.assertTrue(events(runner, 'reanchor_requested'))
        self.assertFalse(task._flight._held_keys)

    def test_tracked_budget_bounds_are_validated(self):
        CameraNavConfig(tracked_blind_seconds=20., tracked_blind_meters=180.)
        for bad in (dict(tracked_blind_seconds=21.), dict(tracked_blind_meters=200.),
                    dict(tracked_blind_seconds=5.)):
            with self.assertRaises(NavigationError, msg=bad):
                CameraNavConfig(**bad)


class ReportSizeTests(unittest.TestCase):
    def test_heartbeat_pulses_skip_full_speed_model_snapshot(self):
        runner, task, physics, clock = run(short_route(*SQUARE), ARC)
        runner.run()
        pulses = task._first_report['pulses']
        kinds = Counter(p['event_type'] for p in pulses)
        self.assertGreater(kinds['hold_window'], 5)
        self.assertTrue(all(p['speed_model'] is None for p in pulses if p['event_type'] == 'hold_window'))
        self.assertTrue(all(p['speed_model'] for p in pulses if p['event_type'] == 'direction_end'))


class MapFrameWaitTests(unittest.TestCase):
    """209/212 实测：缩放后首帧 0.75~1.5s 旧，拖动前直接报错。"""

    def task(self, ages, screens):
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frames = iter(ages)
        verdicts = iter(screens)
        fake = SimpleNamespace(sleeps=[])
        fake._first_fresh_frame = lambda: (frame, time.perf_counter()-next(frames))
        fake._diagnostic_screen = lambda f, force=False: next(verdicts)
        fake.sleep = fake.sleeps.append
        fake._patrol_map_frame = SpecialKiboScanTask._patrol_map_frame.__get__(fake)
        return fake

    def test_waits_past_a_stale_first_frame(self):
        fake = self.task([1.2, 1.0, .05], ['bigmap']*3)
        frame, stamp = fake._patrol_map_frame(what='拖动')
        self.assertEqual(frame.shape[:2], (1080, 1920))
        self.assertEqual(len(fake.sleeps), 2)

    def test_still_fails_with_diagnostic_when_never_fresh(self):
        fake = self.task(repeat(1.2), repeat('bigmap'))
        with self.assertRaisesRegex(NavigationError, r'拖动需要新鲜的 1920×1080 大地图画面（.*age=1\.2'):
            fake._patrol_map_frame(what='拖动')

    def test_panel_click_skips_bigmap_signature(self):
        fake = self.task([.05], [])
        fake._patrol_map_frame(allow_panel=True)


class WallStallTests(unittest.TestCase):
    """212 实测：顶住未建模墙体时小地图定位跟着推算前移；地形画面是独立证据。"""

    def stall_fixture(self, *, wall_y=None, sample=lambda f: (f.position.x, f.position.y)):
        from unittest import mock
        from src.map import camera_patrol
        from src.map.geometry import Point
        from tools.camera_navigation_sim import SimMatcher
        runner, task, physics, clock = run(short_route((0., 90.)), ARC)
        if wall_y is not None:
            physics.speed_schedule = lambda now: 0. if physics.position.y >= wall_y else physics.speed

            def drift(frame):
                if frame.position.y < wall_y:
                    return Point(0., 0.)
                p = runner.nav.prediction_at(frame.stamp)
                return Point(p.x-frame.position.x, p.y-frame.position.y)
            task._minimap_matcher = SimMatcher(offset=drift)
        guard = task._patrol_cruise_guard

        def array_guard():
            ok = guard()
            task._frame.ndim = 3  # 让离线帧走地形采样分支
            return ok
        task._patrol_cruise_guard = array_guard
        patches = [mock.patch.object(camera_patrol, 'minimap_motion_sample', sample),
                   mock.patch.object(camera_patrol, 'minimap_terrain_unchanged',
                                     lambda a, b: abs(a[0]-b[0])+abs(a[1]-b[1]) < .5)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return runner, task, physics

    def test_wall_with_drifting_minimap_is_caught_and_stops_after_repeat(self):
        runner, task, physics = self.stall_fixture(wall_y=40.)
        with self.assertRaisesRegex(NavigationError, '反复顶墙'):
            runner.run()
        stalls = events(runner, 'wall_stall')
        self.assertEqual([e['count'] for e in stalls], [1, 2])
        self.assertTrue(all(e['still_seconds'] >= 1.5 for e in stalls))
        self.assertIn('wall_stall', [e['reason'] for e in events(runner, 'reanchor_requested')])
        # 重锚用大地图真实卡点，而不是漂移后的推算位置。
        self.assertLess(abs(runner.nav.last_absolute.position.y-40.), 2.)
        self.assertFalse(task._flight._held_keys)

    def test_normal_flight_never_reports_a_stall(self):
        runner, task, physics = self.stall_fixture()
        self.assertEqual(runner.run()['status'], 'complete')
        self.assertFalse(events(runner, 'wall_stall'))

    def test_textureless_water_is_unknown_not_stalled(self):
        runner, task, physics = self.stall_fixture(wall_y=40., sample=lambda f: None)
        try:
            runner.run()
        except NavigationError:
            pass
        self.assertFalse(events(runner, 'wall_stall'))

    def test_turn_rate_used_for_cut_matches_measured_follow(self):
        from src.map.camera_patrol import CameraPatrolRunner
        self.assertLessEqual(CameraPatrolRunner.ARC_TURN_RATE_DEG, 30.)


class ExitBrakeTests(unittest.TestCase):
    def test_envelope_stop_while_flying_taps_S_instead_of_coasting(self):
        runner, task, physics, clock = run(short_route((0., 90.)),
                                           {**ARC, '停键点按S刹车': True, '刹车点按时长(秒)': .12})
        physics.coast_seconds = 5.  # 长持 W 松键满速滑行
        runner.controller.clearance = lambda p: 0. if p.y > 40. else 10000.
        with self.assertRaisesRegex(NavigationError, '安全包络'):
            runner.run()
        self.assertFalse(task._flight._held_keys)
        self.assertTrue([e for e in task._flight.events if e['event'] == 'S_tap'])
        stopped_y = physics.position.y
        clock.sleep(3.)
        self.assertLess(physics.position.y-stopped_y, 1.)


class MinimapErrorTests(unittest.TestCase):
    def flown_errors(self, config):
        runner, task, physics, clock = run(short_route(*SQUARE), {**ARC, **config})
        self.assertEqual(runner.run()['status'], 'complete')
        return runner, [t['error'] for t in task.traces if t['kind'] == 'estimated']

    def test_trusted_fixes_do_not_inflate_uncertainty_to_forty_five_meters(self):
        runner, errors = self.flown_errors({})
        self.assertTrue(errors)
        self.assertLess(max(errors), 25.*runner.nav.config.units)

    def test_consistent_watch_fixes_blend_instead_of_resetting(self):
        # 精确起点后的 watch 帧按 0.3 权重逐步放大误差，不是第一帧就跳到 20m；
        # 只有 watch 帧时最终收敛到 20m（不会低估）。
        runner, errors = self.flown_errors({'小地图可信分数': .99})
        units = runner.nav.config.units
        self.assertLess(errors[1], 12.*units)
        self.assertLess(errors[2], 18.*units)
        self.assertGreater(max(errors), 18.*units)


class WallEnvelopeTests(unittest.TestCase):
    """包络按本窗终点离墙距离：正对墙仍停，贴墙平行飞不误停。"""

    def forward_with_wall(self, parallel):
        import math
        from src.map.geometry import Point
        runner, task, physics, clock = run(short_route((0., 90.)), ARC)
        h = math.radians(runner.nav.motion_heading_at(clock.now))
        ux, uy = math.cos(h), math.sin(h)
        if parallel:  # 墙在航向左侧 10 单位、与航向平行
            runner.controller.clearance = lambda p: max(0., 10.-(-p.x*uy+p.y*ux))
        else:         # 墙在正前方 10 单位
            runner.controller.clearance = lambda p: max(0., 10.-(p.x*ux+p.y*uy))
        aim = Point(ux*40., uy*40.)
        runner._forward(aim)
        return runner, task

    def test_head_on_wall_still_stops(self):
        with self.assertRaisesRegex(NavigationError, '安全包络'):
            self.forward_with_wall(parallel=False)

    def test_parallel_wall_inside_old_reserve_keeps_flying(self):
        runner, task = self.forward_with_wall(parallel=True)
        self.assertEqual(task._flight.direction_held, 'W')


class EnvelopeUncertaintyTests(unittest.TestCase):
    """几何够宽、仅定位误差撑大时重锚而不是终止；几何不够仍停。"""

    def forward_with_wall(self, wall_m, uncertainty_m):
        import math
        from src.map.geometry import Point
        runner, task, physics, clock = run(short_route((0., 90.)), ARC)
        units = runner.nav.config.units
        h = math.radians(runner.nav.motion_heading_at(clock.now))
        ux, uy = math.cos(h), math.sin(h)
        runner.controller.clearance = lambda p: max(0., wall_m*units-(p.x*ux+p.y*uy))
        runner.nav.uncertainty = uncertainty_m*units
        return runner._forward(Point(ux*40., uy*40.))

    def test_uncertainty_only_failure_requests_anchor(self):
        self.assertEqual(self.forward_with_wall(30., 45.), 'envelope_uncertainty')

    def test_geometric_failure_still_stops(self):
        with self.assertRaisesRegex(NavigationError, '安全包络'):
            self.forward_with_wall(8., 45.)

    def test_repeated_in_place_anchor_gives_up_with_route_advice(self):
        import math
        from src.map.geometry import Point
        runner, task, physics, clock = run(short_route((0., 90.)), ARC)
        units = runner.nav.config.units
        runner.controller.clearance = lambda p: 30.*units
        aim = Point(0., 40.)
        for _ in range(runner.MAX_ENVELOPE_ANCHORS_IN_PLACE):
            runner.nav.uncertainty = 45.*units
            self.assertEqual(runner._forward(aim), 'envelope_uncertainty')
        runner.nav.uncertainty = 45.*units
        with self.assertRaisesRegex(NavigationError, '移离边界'):
            runner._forward(aim)

    def test_watch_only_flight_near_wall_reanchors_and_completes(self):
        runner, task, physics, clock = run(short_route(*SQUARE), {**ARC, '小地图可信分数': .99})
        runner.controller.clearance = lambda p: 18.*runner.nav.config.units
        self.assertEqual(runner.run()['status'], 'complete')
        reasons = [e['reason'] for e in events(runner, 'reanchor_requested')]
        self.assertIn('envelope_uncertainty', reasons)
        self.assertLessEqual(len(reasons), runner.MAX_REANCHORS)


class ArcToleranceTests(unittest.TestCase):
    def test_short_middle_leg_is_not_cut_past(self):
        runner, task, physics, clock = run(short_route((0., 90.), (30., 90.), (30., 180.)), ARC)
        self.assertEqual(runner.run()['status'], 'complete')
        for event in events(runner, 'arc_pass'):
            self.assertLessEqual(event['cut_world'], .4*30.+1e-6)

    def test_steady_lag_within_arrow_quantization_is_not_divergence(self):
        from src.map.geometry import Point
        runner, task, physics, clock = run(short_route((0., 90.)), ARC)
        nav = runner.nav
        aim = Point(0., 1000.)
        results = []
        for _ in range(12):  # 4.8s 稳定 10° 跟随滞后
            nav.character_at = clock.now
            nav.character_heading, nav.camera_heading = 80., 90.
            results.append(runner._arc_steer(aim))
            clock.sleep(.4)
        self.assertNotIn('diverged', results)

    def test_divergence_timer_restarts_with_W(self):
        from src.map.geometry import Point
        runner, task, physics, clock = run(short_route((0., 90.)), ARC)
        runner._arc_best, runner._arc_best_at = 30., clock.now-10.  # 停键开图前留下的计时
        runner._stop()
        runner._forward(Point(0., 40.))
        self.assertIsNone(runner._arc_best_at)


class StopFrameTests(unittest.TestCase):
    def test_abnormal_stop_saves_last_world_frame(self):
        import tempfile
        from pathlib import Path
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
        with tempfile.TemporaryDirectory() as tmp:
            fake = SimpleNamespace(_first_out=Path(tmp), _first_report={},
                                   _patrol_last_world_frame=np.zeros((8, 8, 3), np.uint8),
                                   _patrol_last_world_stamp=time.perf_counter(), log_info=lambda *a, **k: None)
            SpecialKiboScanTask._patrol_save_stop_frame(fake, 'NavigationError: x')
            self.assertTrue((Path(tmp)/'stop_last_world.png').is_file())
            self.assertEqual(fake._first_report['stop_frame']['file'], 'stop_last_world.png')
            fake._first_report.clear()
            (Path(tmp)/'stop_last_world.png').unlink()
            SpecialKiboScanTask._patrol_save_stop_frame(fake, 'full map configured routes complete')
            self.assertFalse((Path(tmp)/'stop_last_world.png').exists())


if __name__ == '__main__':
    unittest.main()
