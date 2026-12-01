"""G55 实机反馈：盲推额度倍率、停键收束超时先盲推兜底、普通点大地图到点、白色图标掩膜、转角更贴航点。只测本次改动。"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.map.camera_navigation import (BLIND_SCALE_MAX, CameraNavConfig, CameraNavigation, PositionFix,
                                       _budget_label)
from src.map.camera_patrol import CameraPatrolRunner
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from camera_navigation_sim import fixture, short_route  # noqa: E402


class BlindScaleTests(unittest.TestCase):
    def test_scale_multiplies_all_three_tiers(self):
        cfg = CameraNavConfig(units=1.).scaled_blind(1.5)
        self.assertEqual((cfg.blind_seconds, cfg.blind_meters), (12., 90.))
        self.assertEqual((cfg.anchored_blind_seconds, cfg.anchored_blind_meters), (18., 180.))
        self.assertEqual((cfg.tracked_blind_seconds, cfg.tracked_blind_meters), (24., 225.))
        self.assertEqual(cfg.blind_scale, 1.5)

    def test_scale_one_keeps_the_original_budget_and_labels(self):
        cfg = CameraNavConfig(units=1.).scaled_blind(1.)
        self.assertEqual(cfg, CameraNavConfig(units=1.))
        self.assertEqual(_budget_label('normal', 8., 60.), 'normal_8s_60m')
        self.assertEqual(_budget_label('arrow_tracked', 24., 225.), 'arrow_tracked_24s_225m')

    def test_scale_is_bounded(self):
        self.assertEqual(BLIND_SCALE_MAX, 2.)
        CameraNavConfig(units=1.).scaled_blind(2.)
        for bad in (.9, 2.01, float('nan'), True):
            with self.assertRaises(NavigationError):
                CameraNavConfig(units=1.).scaled_blind(bad)

    def test_caps_still_reject_an_unscaled_overrun(self):
        with self.assertRaises(NavigationError):
            CameraNavConfig(units=1., anchored_blind_seconds=13.)
        CameraNavConfig(units=1., anchored_blind_seconds=13., blind_scale=1.5)

    def test_runner_reads_the_task_setting(self):
        runner, *_ = fixture(config={'盲推额度倍率': 1.5})
        self.assertEqual((runner.nav.config.blind_seconds, runner.nav.config.blind_meters), (12., 90.))
        runner, *_ = fixture()
        self.assertEqual(runner.nav.config.blind_scale, 1.)  # 缺键离线替身保持原预算
        with self.assertRaises(NavigationError):
            fixture(config={'盲推额度倍率': 3.})

    def test_task_default_and_ui_metadata(self):
        source = (ROOT / 'src/tasks/onetime/special_kibo_scan_task.py').read_text(encoding='utf-8')
        self.assertIn('"盲推额度倍率": 1.5,', source)
        self.assertIn('"盲推额度倍率": {"min": 1.0, "max": 2.0, "step": 0.1},', source)
        from skibo.server.api import CATEGORIES
        minimap = dict((key, items) for key, _, items in CATEGORIES)['minimap']
        self.assertIn('盲推额度倍率', minimap)


class CoastUnmeasuredTests(unittest.TestCase):
    def test_coast_bound_counts_against_the_distance_budget(self):
        n = CameraNavigation(PositionFix(Point(0., 0.), 100., 'bigmap', 2., verified=True), 0., speed=10.,
                             config=CameraNavConfig(units=1.))
        before = n.uncertainty
        self.assertTrue(n.coast_unmeasured(40., now=100.5))
        self.assertEqual((n.blind_distance, n.uncertainty), (40., before + 40.))
        self.assertEqual(n.estimate, Point(0., 0.))
        self.assertFalse(n.coast_unmeasured(25., now=100.6))  # 65m >= 60m
        self.assertEqual(n.events[-1]['event'], 'coast_unmeasured')


class BigmapArrivalTests(unittest.TestCase):
    def nav(self, x, uncertainty):
        n = CameraNavigation(PositionFix(Point(x, 0.), 100., 'bigmap', uncertainty, verified=True), 0.,
                             speed=10., config=CameraNavConfig(units=1.))
        return n

    def test_ordinary_point_accepts_a_measured_position_inside_the_radius(self):
        # 202 w17：6.5m + 误差 6.2m = 12.7m > 12m，旧逻辑拒绝后角色绕点。
        n = self.nav(6.5, 6.2)
        self.assertTrue(n.reached(Point(0., 0.), now=100.2))
        self.assertEqual(n.arrival_kind, 'bigmap_confirmed')
        self.assertFalse(self.nav(12.5, 1.).reached(Point(0., 0.), now=100.2))

    def test_must_reach_and_final_points_still_add_the_uncertainty(self):
        self.assertFalse(self.nav(6.5, 6.2).reached(Point(0., 0.), now=100.2, must_reach=True))
        self.assertFalse(self.nav(6.5, 6.2).reached(Point(0., 0.), now=100.2, final=True))
        self.assertTrue(self.nav(6.5, 5.).reached(Point(0., 0.), now=100.2, must_reach=True))


class SettleBlindFallbackTests(unittest.TestCase):
    def runner(self, route=None, **config):
        runner, task, physics, clock = fixture(route or short_route((0., 90.), (90., 90.)), config=config)
        runner.cursor = 1
        runner._coast_pending = True
        anchors = []
        runner._anchor = lambda reason: anchors.append(reason)
        return runner, task, anchors

    def test_short_hold_continues_blind_without_the_bigmap(self):
        runner, task, anchors = self.runner()
        self.assertTrue(runner._settle_blind_fallback())
        self.assertFalse(runner._coast_pending)
        self.assertAlmostEqual(runner.nav.blind_distance, runner.nav.speed_upper*.35)
        event = runner.camera_report['events'][-1]
        self.assertEqual((event['event'], event['fallback_index']), ('turn_settle_blind_fallback', 1))
        self.assertFalse(anchors)

    def test_coast_bound_follows_brake_state(self):
        runner, *_ = self.runner()
        runner._brakes = 1
        runner._settle_blind_fallback()
        self.assertEqual(runner.camera_report['events'][-1]['coast_seconds'], 1.5)
        runner, *_ = self.runner(**{'盲推额度倍率': 1.5})
        runner._stop_held = runner.BRAKE_MIN_HOLD
        self.assertTrue(runner._settle_blind_fallback())
        self.assertEqual(runner.camera_report['events'][-1]['coast_seconds'], runner.SETTLE_COAST_UNBRAKED_SECONDS)
        # 1 倍额度下长按未刹车的滑行上界（4.8s×13.8=66m）已超 60m：直接开大地图。
        runner, *_ = self.runner()
        runner._stop_held = runner.BRAKE_MIN_HOLD
        self.assertFalse(runner._settle_blind_fallback())

    def test_repeated_fallbacks_after_the_same_fix_are_capped(self):
        runner, *_ = self.runner()
        for _ in range(runner.MAX_SETTLE_BLIND):
            self.assertTrue(runner._settle_blind_fallback())
        self.assertFalse(runner._settle_blind_fallback())

    def test_exhausted_budget_must_reach_and_final_points_use_the_bigmap(self):
        runner, *_ = self.runner()
        runner.nav._distance_since_fix = runner.nav.config.blind_meters - 1.
        self.assertFalse(runner._settle_blind_fallback())
        route = short_route((0., 90.), (90., 90.))
        route[1]['must_reach'] = True
        runner, *_ = self.runner(route)
        self.assertFalse(runner._settle_blind_fallback())
        runner, *_ = self.runner()
        runner.cursor = 2
        self.assertFalse(runner._settle_blind_fallback())

    def test_settle_timeout_dispatches_to_the_fallback_before_anchoring(self):
        runner, task, anchors = self.runner()
        runner._stopped_at = runner.clock.perf_counter()
        runner._measure = lambda name, operation: (None, None) if name == 'turn_settle_guard' else None
        runner._consume = lambda: None
        runner._settle_stop()
        self.assertEqual(anchors, [])
        self.assertEqual(runner.camera_report['events'][-1]['event'], 'turn_settle_blind_fallback')
        runner, task, anchors = self.runner()
        runner._stopped_at = runner.clock.perf_counter()
        runner._measure = lambda name, operation: (None, None) if name == 'turn_settle_guard' else None
        runner._consume = lambda: None
        runner._settle_blind = (runner.nav.last_fix.captured_at, runner.MAX_SETTLE_BLIND)
        runner._settle_stop()
        self.assertEqual(anchors, ['turn_settle_evidence_timeout'])


class CornerTuningTests(unittest.TestCase):
    def test_arc_turns_later_with_smaller_camera_steps(self):
        self.assertEqual(CameraPatrolRunner.ARC_STEP_DEG, 20.)
        self.assertEqual(CameraPatrolRunner.ARC_TRIGGER_RADIUS_FRACTION, .5)
        self.assertEqual(CameraPatrolRunner.LEG_LOOKAHEAD_M, 25.)


class WhiteIconMaskTests(unittest.TestCase):
    def test_white_icons_are_masked_out(self):
        sys.path.insert(0, str(ROOT / 'tests'))
        from test_minimap_structure import base, render
        from src.image.minimap_local import MINIMAP_CENTER_RATIO, MINIMAP_RADIUS_PX, MinimapLocalMatcher
        image = base().astype(np.float32)
        image[:, :, 0] *= .55  # 有色地形：饱和度远高于白色门槛，不会被误挖
        image = image.astype(np.uint8)
        m = MinimapLocalMatcher(image, [(-80., -80.), (80., 80.)], units_per_meter=1., radius_m=60.,
                                base_world_size=512.)
        cx, cy = round(MINIMAP_CENTER_RATIO[0]*1920), round(MINIMAP_CENTER_RATIO[1]*1080)
        rng = np.random.default_rng(3)
        position = (20., -15.)
        frame = render(m, position)
        for _ in range(14):
            a = rng.uniform(0, 2*np.pi)
            r = rng.uniform(.35, .85)*MINIMAP_RADIUS_PX
            x, y = int(cx + r*np.cos(a)), int(cy + r*np.sin(a))
            cv2.circle(frame, (x, y), int(rng.integers(7, 13)), (250, 250, 250), -1)
            cv2.circle(frame, (x, y), int(rng.integers(3, 6)), (40, 40, 40), -1)
        kwargs = dict(prior_world=position, max_distance_units=30., threshold=.25)
        self.assertIsNone(m.locate(frame, occlusion_mask=False, **kwargs))
        found = m.locate(frame, occlusion_mask=True, **kwargs)
        self.assertIsNotNone(found)
        self.assertLess(Point(*found[0]).distance_to(Point(*position)), 1.)


if __name__ == '__main__':
    unittest.main()
