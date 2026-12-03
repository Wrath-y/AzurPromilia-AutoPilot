"""方案 B 估计/制导/决策层与闭环仿真（纯离线，不发任何输入）。"""
import json
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.autopilot.brain import ANCHOR, Brain, BrainConfig, Waypoint  # noqa: E402
from src.autopilot.estimator import EstimatorConfig, NavEstimator  # noqa: E402
from src.autopilot.guidance import GuidanceConfig, lookahead, plan_corner, pursuit_course, yaw_pixels  # noqa: E402
from src.autopilot.sim import PROFILES, acceptance, run_sim  # noqa: E402

U = 3.2768


class _Fix:
    def __init__(self, position, sigma, t):
        self.position, self.sigma, self.captured_at, self.accepted, self.inliers = position, sigma, t, True, 10


class _Arrow:
    def __init__(self, heading, sigma=2.0):
        self.heading, self.sigma_deg, self.accepted = heading, sigma, True


def moving_estimator(delay):
    """东向匀速持 W 2 秒；采集于 0.25s 整数倍的定位在 ``delay`` 秒后才送达（真实 SIFT 线程延迟）。"""
    cfg = EstimatorConfig(units=U, speed=30.0)
    est = NavEstimator(cfg, (0.0, 0.0), 2.0 * U, 0.0, camera_yaw=0.0, camera_sigma=2.0)
    est.on_hold(True, 0.0)
    pending = [(k * 0.25 + delay, k * 0.25) for k in range(1, 7)]
    t = 0.0
    for step in range(1, 21):
        t = step * 0.1
        est.advance(t)
        while pending and pending[0][0] <= t + 1e-9:
            _, when = pending.pop(0)
            truth_x = 30.0 * max(0.0, when - 0.45)  # 起步后近似匀速；精确值不重要，两组相同
            est.observe_fix(_Fix((truth_x, 0.0), 1.0 * U, when))
    return est.state(t)


class EstimatorTests(unittest.TestCase):
    def test_late_fixes_are_replayed_at_capture_time(self):
        on_time = moving_estimator(0.0)
        late = moving_estimator(0.3)
        self.assertLess(math.dist(on_time.position, late.position), 0.3 * U)
        self.assertLess(abs(on_time.velocity[0] - late.velocity[0]), 1.5)

    def test_outlier_is_gated_and_consistent_jump_resets(self):
        cfg = EstimatorConfig(units=U)
        est = NavEstimator(cfg, (0.0, 0.0), 1.0 * U, 0.0, camera_yaw=0.0)
        for k in range(1, 6):
            est.advance(k * 0.25)
            self.assertTrue(est.observe_fix(_Fix((0.0, 0.0), 1.0 * U, k * 0.25)))
        est.advance(1.5)
        self.assertFalse(est.observe_fix(_Fix((200.0, 0.0), 1.0 * U, 1.5)))
        self.assertLess(abs(est.state().position[0]), 2.0)
        # 三次彼此一致的"离群"：判定估计发散，重置到新位置
        for k, t in enumerate((1.75, 2.0, 2.25)):
            est.advance(t)
            est.observe_fix(_Fix((200.0 + k, 0.0), 1.0 * U, t))
        self.assertGreater(est.state().position[0], 190.0)
        self.assertTrue(any(e.get('event') == 'position_reset' for e in est.drain_events()))

    def test_mouse_right_turns_camera_clockwise(self):
        est = NavEstimator(EstimatorConfig(units=U, pixels_per_degree=15.0), (0, 0), 1.0, 0.0, camera_yaw=90.0)
        est.on_mouse(150, 0.1)
        self.assertAlmostEqual(est.state(0.1).camera_yaw, 80.0, places=6)

    def test_sensitivity_is_learned_from_steady_arrow(self):
        true_ppd = 13.0
        est = NavEstimator(EstimatorConfig(units=U, pixels_per_degree=15.0), (0, 0), 1.0, 0.0,
                           camera_yaw=0.0, camera_sigma=1.0)
        truth_cam = 0.0
        t = 0.0
        for k in range(12):
            px = 300 if k % 2 == 0 else -150
            est.on_mouse(px, t)
            truth_cam = (truth_cam - px / true_ppd) % 360.0
            est.on_hold(True, t)
            for _ in range(30):
                t += 0.1
                est.advance(t)
                est.observe_arrow(_Arrow(truth_cam, 1.5), t)
            est.on_hold(False, t)
        self.assertAlmostEqual(est.state(t).pixels_per_degree, true_ppd, delta=0.6)
        self.assertLess(abs((est.state(t).camera_yaw - truth_cam + 180) % 360 - 180), 2.0)


class GuidanceTests(unittest.TestCase):
    g = GuidanceConfig(units=U)

    def test_corner_modes(self):
        a, v = (0.0, 0.0), (300.0, 0.0)
        bend = (400.0, 300.0)
        right_angle = (300.0, 300.0)
        self.assertEqual(plan_corner(self.g, a, v, bend, speed=30.0, turn_rate=100.0,
                                     arrival_radius=12 * U).mode, 'arc')
        self.assertEqual(plan_corner(self.g, a, v, bend, speed=30.0, turn_rate=25.0,
                                     arrival_radius=12 * U).mode, 'stop')
        self.assertEqual(plan_corner(self.g, a, v, right_angle, speed=30.0, turn_rate=100.0,
                                     arrival_radius=12 * U).reason, 'sharp_turn')
        hairpin = (0.0, 20.0)
        self.assertEqual(plan_corner(self.g, a, v, hairpin, speed=30.0, turn_rate=200.0,
                                     arrival_radius=12 * U).reason, 'sharp_turn')
        self.assertEqual(plan_corner(self.g, a, v, None, speed=30.0, turn_rate=90.0,
                                     arrival_radius=12 * U).reason, 'final')
        self.assertEqual(plan_corner(self.g, a, v, (600.0, 10.0), speed=30.0, turn_rate=90.0,
                                     arrival_radius=12 * U, force_stop='arc_disabled').mode, 'straight')

    def test_pursuit_returns_to_line_and_yaw_sign(self):
        course = pursuit_course(self.g, (0.0, -30.0), (0.0, 0.0), (500.0, 0.0), 30.0)
        self.assertTrue(0.0 < course < 90.0)   # 在航线南侧：向东偏北回航
        self.assertLess(yaw_pixels(100.0, 90.0, 15.0, max_pixels=300, deadband_deg=0.8), 0)  # 向左 = 负像素
        self.assertEqual(yaw_pixels(90.4, 90.0, 15.0, max_pixels=300, deadband_deg=0.8), 0)
        self.assertEqual(yaw_pixels(300.0, 90.0, 15.0, max_pixels=300, deadband_deg=0.8), 300)

    def test_low_speed_lookahead_is_stable_at_two_meters(self):
        # 同一条长直线、同一侧的定位，只扰动低于观测精度的尾数。
        short = replace(self.g, lookahead_min_m=2.)
        for speed in (0., U):
            courses = [pursuit_course(short, (10., 2. + dy), (0., 0.), (350., 0.), speed)
                       for dy in (-1e-9, 0., 1e-9)]
            self.assertLess(max(courses) - min(courses), 1e-5)
            self.assertTrue(all(270. < course < 360. for course in courses))

    def test_airborne_alignment_uses_flight_lookahead_from_rest(self):
        self.assertEqual(lookahead(self.g, 0.), self.g.lookahead_min_m * U)
        self.assertEqual(lookahead(self.g, 0., precision_mode=True), self.g.ground_lookahead_min_m * U)

    def test_position_behind_departure_has_no_false_cross_track_error(self):
        for offset in (-1e-10, 0., 1e-10):
            course = pursuit_course(self.g, (-15., offset), (0., 0.), (350., 0.), 0.)
            self.assertAlmostEqual(math.remainder(course, 360.), 0., places=6)


class BrainTests(unittest.TestCase):
    def state(self, est, t):
        return est.state(t)

    def test_must_reach_needs_bigmap_and_final_minimap_endpoint_can_be_disabled(self):
        route = [Waypoint(0, 0, 12 * U, point_id='tp'), Waypoint(60, 0, 8 * U, must_reach=True, point_id='m'),
                 Waypoint(120, 0, 12 * U, final=True, point_id='end')]
        cfg = BrainConfig(units=U, minimap_endpoint=False)
        brain = Brain(route, cfg, GuidanceConfig(units=U), start_cursor=1, departure=(0, 0))
        est = NavEstimator(EstimatorConfig(units=U), (60.0, 0.0), 1.0 * U, 0.0, camera_yaw=0.0)
        fixes = [dict(position=(60.0, 0.0), captured_at=0.0, sigma=U, source='sift'),
                 dict(position=(60.5, 0.0), captured_at=0.3, sigma=U, source='sift')]
        requests = []
        for k in range(1, 40):
            t = k * 0.1
            est.advance(t)
            est.observe_arrow(_Arrow(0.),t)
            cmd = brain.tick(t, est.state(t), fixes)
            if cmd.hold and not est.state(t).holding:
                est.on_hold(True, t)
            if not cmd.hold and est.state(t).holding:
                est.on_hold(False, t)
            if cmd.request:
                requests.append((cmd.request, cmd.reason))
                break
        self.assertEqual(requests, [('anchor', 'must_reach_confirmation')])
        self.assertEqual(brain.phase, ANCHOR)
        brain.on_anchor(4.0, (61.0, 0.0), 1.0 * U)
        self.assertEqual(brain.passed[-1]['kind'], 'bigmap_confirmed')
        self.assertEqual(brain.cursor, 2)


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads((ROOT / 'tests/fixtures/camera_navigation/route_206.json').read_text(encoding='utf-8'))

    def run_profile(self, name, seed):
        result = run_sim(self.fixture['waypoints'], replace(PROFILES[name], seed=seed),
                         units=self.fixture['units_per_meter'])
        return result, acceptance(result.metrics, self.fixture['acceptance'], len(self.fixture['waypoints']))

    def test_route_206_nominal_and_fast_pass_frozen_gates(self):
        for name in ('nominal', 'fast'):
            result, problems = self.run_profile(name, 3)
            self.assertEqual(problems, [], (name, result.metrics))
            kinds = [p['kind'] for p in result.passed]
            self.assertNotIn('skipped', kinds)

    def test_slow_turn_rate_completes_in_order(self):
        result, problems = self.run_profile('slow', 4)
        self.assertEqual(result.metrics['status'], 'complete')
        self.assertTrue(result.metrics['ordered'])
        self.assertEqual(problems, [], result.metrics)


if __name__ == '__main__':
    unittest.main()
