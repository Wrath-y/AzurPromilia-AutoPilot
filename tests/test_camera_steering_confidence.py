"""生产置信度死区与捕获时间趋势回归；只用纯导航及 SimFlight，不发真实输入。"""
from dataclasses import replace
import math
import unittest

from src.map.camera_navigation import CameraNavConfig, CameraNavigation, PositionFix
from src.map.camera_patrol import compute_vector_field_guidance
from src.map.geometry import Point
from tools.camera_navigation_sim import fixture, short_route


# c2d84 / t667387..392 的目标、原始确认角与不确定度；不读取或改写用户报告。
NOISY_CORRECTIONS = ((92.62, 100., 14.5), (95.58, 85., 17.), (91.65, 100., 14.5))


def aim_at(position, heading):
    angle = math.radians(heading)
    return Point(position.x+500.*math.cos(angle), position.y+500.*math.sin(angle))


class SteeringConfidenceTests(unittest.TestCase):
    def confirmed_nav(self, heading, uncertainty, *, fresh=True):
        nav = CameraNavigation(PositionFix(Point(0., 0.), 100., 'tp_cache', 2.), 0.,
                               speed=12., config=CameraNavConfig(units=1.))
        nav.start_forward(100.)
        for stamp in (100.5, 100.75):
            nav.observe_character(heading, stamp, now=stamp, uncertainty_deg=uncertainty)
            if fresh:
                nav.observe_minimap(PositionFix(Point(0., 0.), stamp, 'minimap', 8., .6), now=stamp)
        self.assertTrue(nav.heading_confirmed)
        self.assertAlmostEqual(nav.camera_heading, heading)
        self.assertEqual(nav.camera_source, 'minimap_arrow+W_follow')
        return nav

    def moving_runner(self, heading=0., uncertainty=14.5):
        runner, task, physics, clock = fixture(short_route((500., 0.)),
                                               config={'镜头弧线过点': True})
        self.addCleanup(task._flight.release_all)
        runner.cursor = 1
        physics.camera = physics.character = heading
        runner._forward(Point(500., 0.))
        for delay in (.5, .25):
            clock.sleep(delay)
            runner._guard()
            runner.nav.observe_character(heading, clock.now, now=clock.now,
                                         uncertainty_deg=uncertainty)
        self.assertTrue(runner.nav.heading_confirmed)
        self.assertAlmostEqual(runner.nav.camera_heading, heading)
        runner.nav.last_fix = PositionFix(runner.nav.estimate, clock.now, 'minimap', 8., .6)
        return runner, task, physics, clock

    def test_recorded_noise_is_suppressed_in_fresh_and_blind_nav(self):
        for fresh in (True, False):
            for desired, raw, uncertainty in NOISY_CORRECTIONS:
                with self.subTest(fresh=fresh, desired=desired, raw=raw):
                    nav = self.confirmed_nav(raw, uncertainty, fresh=fresh)
                    aim = aim_at(nav.control_position(100.75), desired)
                    if not fresh:
                        nav._replan_required = False
                        nav._course_heading = desired
                    action = nav.decide(aim, now=100.75)
                    self.assertEqual(action.kind, 'forward')
                    self.assertEqual(action.reason, 'minimap_tracking' if fresh else 'bounded_dead_reckoning')
                    self.assertGreater(abs(desired-raw), nav.config.deadzone_deg)
                    self.assertLess(abs(desired-raw), nav.steering_deadzone_deg)
                    self.assertAlmostEqual(nav.camera_heading, raw)
                    self.assertEqual(nav.turn_epoch, 0)

    def test_low_uncertainty_allows_small_correction_in_both_nav_paths(self):
        for fresh in (True, False):
            for desired in (8., 352.):
                with self.subTest(fresh=fresh, desired=desired):
                    nav = self.confirmed_nav(0., 4., fresh=fresh)
                    aim = aim_at(nav.control_position(100.75), desired)
                    if not fresh:
                        nav._replan_required = False
                        nav._course_heading = desired
                    action = nav.decide(aim, now=100.75)
                    self.assertEqual(action.kind, 'yaw')
                    self.assertEqual(action.reason, 'route_heading' if fresh else 'blind_course_hold')
                    self.assertEqual(abs(action.mouse_dx), 120)

    def test_confidence_cap_and_configured_floor_keep_large_errors_actionable(self):
        for configured, uncertainty, desired, expected in (
                (6., 17., 14.9, 'forward'), (6., 17., 16., 'yaw'),
                (20., 17., 19., 'forward'), (20., 17., 21., 'yaw')):
            with self.subTest(configured=configured, desired=desired):
                nav = self.confirmed_nav(0., uncertainty)
                nav.config = replace(nav.config, deadzone_deg=configured)
                self.assertEqual(nav.steering_deadzone_deg, 15. if configured == 6. else 20.)
                self.assertEqual(nav.decide(aim_at(Point(0., 0.), desired), now=100.75).kind, expected)

    def test_arc_suppresses_recorded_alternating_small_yaws_without_event_growth(self):
        for desired, raw, uncertainty in NOISY_CORRECTIONS:
            with self.subTest(desired=desired, raw=raw):
                runner, task, _, clock = self.moving_runner(raw, uncertainty)
                nav = runner.nav
                aim = aim_at(nav.control_position(clock.now), desired)
                before_events = len(runner.camera_report['events']), len(nav.events)
                for _ in range(12):
                    self.assertEqual(runner._arc_steer(aim), 'hold')
                self.assertEqual((len(runner.camera_report['events']), len(nav.events)), before_events)
                self.assertFalse([e for e in task._flight.events if e['event'] == 'yaw'])
                self.assertEqual(task._flight.direction_held, 'W')
                self.assertAlmostEqual(nav.camera_heading, raw)
                self.assertEqual(nav.heading_uncertainty_deg, uncertainty)
                self.assertIsNone(runner._last_snap_at)
                self.assertEqual(nav.turn_epoch, 0)

    def test_arc_low_uncertainty_dispatches_small_fine_yaw(self):
        for desired in (9., 351.):
            with self.subTest(desired=desired):
                runner, task, _, clock = self.moving_runner(0., 4.)
                aim = aim_at(runner.nav.control_position(clock.now), desired)
                self.assertEqual(runner._arc_steer(aim), 'stepped')
                yaw = next(e for e in runner.camera_report['events'] if e['event'] == 'arc_yaw')
                self.assertEqual(yaw['mode'], 'fine')
                self.assertAlmostEqual(abs(yaw['actual_delta_deg']), 9.)
                self.assertEqual(len([e for e in task._flight.events if e['event'] == 'yaw']), 1)

    def test_large_arc_error_keeps_snap_and_pixel_cap(self):
        runner, task, _, clock = self.moving_runner(0., 17.)
        aim = aim_at(runner.nav.control_position(clock.now), 90.)
        self.assertEqual(runner._arc_steer(aim), 'stepped')
        yaw = next(e for e in runner.camera_report['events'] if e['event'] == 'arc_yaw')
        self.assertEqual(yaw['mode'], 'snap')
        self.assertAlmostEqual(yaw['requested_delta_deg'], 90.*runner.ARC_SNAP_DAMPING)
        self.assertEqual(abs(yaw['mouse_dx']), runner.nav.config.max_pixels)
        self.assertAlmostEqual(yaw['actual_delta_deg'], runner.nav.config.max_pixels/15.)
        self.assertTrue(yaw['limited'])
        self.assertEqual(runner._arc_steer(aim), 'hold')
        self.assertEqual(len([e for e in task._flight.events if e['event'] == 'yaw']), 1)

    def test_sustained_measured_cross_track_grows_goal_past_confidence_deadzone(self):
        runner, task, physics, clock = self.moving_runner()
        start, target = Point(0., 0.), Point(500., 0.)
        goals, outcomes, stamps = [], [], []
        # 独立合成位置逐步离开航段；不把导航自己的盲推坐标当横偏观测。
        for cross in (4., 5., 6., 9.):
            physics.position = Point(25., cross)
            runner._guard()
            nav = runner.nav
            nav.last_fix = PositionFix(physics.position, clock.now, 'minimap', 8., .6)
            nav.estimate = physics.position
            nav.observe_character(0., clock.now, now=clock.now, uncertainty_deg=14.5)
            desired, measured_cross, _ = compute_vector_field_guidance(
                nav.control_position(clock.now), start, target, nav.character_heading, nav.speed, nav.config.units)
            self.assertAlmostEqual(measured_cross, cross)
            goals.append(abs((desired+180.) % 360.-180.))
            stamps.append(nav.last_fix.captured_at)
            outcomes.append(runner._arc_steer(target, start=start, target=target))
            clock.sleep(.3)
        self.assertEqual(outcomes, ['hold', 'hold', 'hold', 'stepped'])
        self.assertEqual(len(set(stamps)), 4)
        self.assertEqual(goals, sorted(goals))
        self.assertLess(goals[-2], 14.5)
        self.assertGreater(goals[-1], 14.5)
        yaw = next(e for e in runner.camera_report['events'] if e['event'] == 'arc_yaw')
        self.assertLess(yaw['actual_delta_deg'], 0.)
        self.assertEqual(task._flight.direction_held, 'W')

    def test_deadzone_hold_does_not_hide_character_divergence(self):
        runner, task, _, clock = self.moving_runner(80., 17.)
        outcomes = []
        for gap in (70., 90., 100.):
            nav = runner.nav
            nav.character_heading, nav.character_at = (90.-gap) % 360., clock.now
            aim = aim_at(nav.control_position(clock.now), 90.)
            self.assertLess(10., nav.steering_deadzone_deg)
            outcomes.append(runner._arc_steer(aim))
            clock.sleep(.45)
        self.assertEqual(outcomes, ['hold', 'hold', 'diverged'])
        self.assertEqual(runner._arc_recovery_reason, 'arc_error_growth')
        self.assertFalse([e for e in task._flight.events if e['event'] == 'yaw'])

    def test_report_identifies_confidence_revision_and_actual_clock_mapping(self):
        runner, task, _, _ = self.moving_runner()
        report = runner.camera_report
        self.assertEqual(report['implementation'], 'camera-navigation-v7-heading-retry')
        self.assertTrue(task._first_report['calibration_strategy']['steering'].startswith(report['implementation']))
        clocks = report['clock_domains']
        self.assertEqual(clocks['events'], 'perf_counter')
        self.assertEqual(clocks['pulses'], 'monotonic')
        self.assertEqual(clocks['monotonic_minus_perf_counter'], runner.offset)
        started = next(e['at'] for e in runner.nav.events if e['event'] == 'forward_start')
        pulse = next(p for p in task._first_report['pulses'] if p['key'] == 'W')
        self.assertAlmostEqual(pulse['pressed_at']-clocks['monotonic_minus_perf_counter'], started)

    def test_raw_confirmation_remains_the_ppd_start_and_source(self):
        nav = self.confirmed_nav(100., 14.5)
        nav.commit_yaw(-120, at=100.8, moving=True)
        self.assertEqual(nav._calib_start_heading, 100.)
        self.assertEqual(nav._calib_source, 'minimap_arrow+W_follow')
        self.assertEqual(nav._calib_uncertainty, 14.5)
        self.assertEqual(nav._calib_pixels, -120)
        self.assertFalse(nav._calib_samples)
        self.assertEqual(nav.config.pixels_per_degree, 15.)


class CaptureTrendTests(unittest.TestCase):
    def nav(self):
        return CameraNavigation(PositionFix(Point(0., 0.), 100., 'tp_cache', 2.), 0.,
                                speed=12., config=CameraNavConfig(units=1.))

    def following_nav(self):
        nav = self.nav()
        nav.start_forward(100.)
        nav.commit_yaw(-360, at=100.1, moving=True)
        nav.commit_yaw(-90, at=100.15, moving=True)
        return nav

    def test_decide_uses_capture_window_despite_processing_delay(self):
        for earlier, captured, now, expected in (
                (101.75, 102.25, 102.6, ('forward', 'character_follow_converging')),
                (102.1, 102.3, 102.7, ('recover', 'W_follow_evidence_timeout'))):
            with self.subTest(earlier=earlier, captured=captured):
                nav = self.following_nav()
                nav.observe_character(0., earlier, now=earlier)
                nav.observe_character(15., captured, now=now)
                self.assertFalse(nav.heading_confirmed)
                nav.last_fix = PositionFix(Point(0., 0.), captured, 'minimap', 8., .6)
                budget = nav.blind_held, nav.blind_distance
                self.assertEqual(nav._still_closing(15., captured), expected[0] == 'forward')
                self.assertNotEqual(nav._still_closing(15., now), expected[0] == 'forward')
                action = nav.decide(Point(500., 0.), now=now)
                self.assertEqual((action.kind, action.reason), expected)
                self.assertEqual((nav.blind_held, nav.blind_distance), budget)
                self.assertEqual(nav.character_at, captured)

    def test_same_W_progress_across_yaws_delays_confirmation(self):
        nav = self.following_nav()
        nav.observe_character(0., 100.3, now=100.3)
        old_epoch = nav.turn_epoch
        nav.commit_yaw(-150, at=100.4, moving=True)
        nav.observe_character(20., 100.86, now=100.86)
        self.assertNotEqual(nav._character_history[0]['turn_epoch'], nav.turn_epoch)
        self.assertEqual(nav.turn_epoch, old_epoch+1)
        self.assertTrue(nav._still_closing(20., 100.86))
        self.assertFalse(nav.observe_character(20., 101.06, now=101.06))
        self.assertEqual(nav.follow_rejection, 'character_still_closing')
        self.assertFalse(nav.heading_confirmed)
        self.assertAlmostEqual(nav.camera_heading, 40.)

    def test_stopped_history_cannot_prove_current_W_follow(self):
        nav = self.nav()
        nav.camera_heading = 30.
        nav.observe_character(0., 100.2, now=100.2)
        nav.start_forward(100.3)
        nav.observe_character(15., 100.7, now=100.7)
        self.assertFalse(nav._character_history[0]['w_active'])
        self.assertFalse(nav._still_closing(15., 100.7))

    def test_previous_W_interval_cannot_prove_closing_in_same_turn_epoch(self):
        nav = self.following_nav()
        nav.observe_character(0., 100.3, now=100.3)
        nav.stop_forward(100.4)
        nav.start_forward(100.5)
        nav.observe_character(15., 100.85, now=100.85)
        old = nav._character_history[0]
        self.assertTrue(old['w_active'])
        self.assertEqual(old['turn_epoch'], nav.turn_epoch)
        self.assertFalse(nav._still_closing(15., 100.85))

    def test_late_same_W_preyaw_capture_can_delay_but_never_confirm(self):
        nav = self.nav()
        nav.start_forward(100.)
        nav.commit_yaw(-360, at=100.5, moving=True)
        self.assertFalse(nav.observe_character(0., 100.45, now=100.55))
        late = nav._character_history[-1]
        self.assertEqual(late['turn_epoch'], nav.turn_epoch)
        self.assertTrue(late['w_active'])
        self.assertLess(late['captured_at'], nav._last_yaw_at)
        self.assertFalse(nav._headings)
        self.assertFalse(nav.observe_character(15., 101., now=101.))
        self.assertFalse(nav.observe_character(15., 101.2, now=101.2))
        self.assertEqual(nav.follow_rejection, 'character_still_closing')
        self.assertAlmostEqual(nav.camera_heading, 24.)
        self.assertTrue(nav.observe_character(15., 101.3, now=101.3))
        self.assertAlmostEqual(nav.camera_heading, 15.)
        self.assertEqual(nav.camera_source, 'minimap_arrow+W_follow')

    def test_late_preW_capture_cannot_prove_closing(self):
        nav = self.nav()
        nav.camera_heading = 30.
        nav.start_forward(100.4)
        nav.observe_character(0., 100.2, now=100.5)
        nav.observe_character(15., 100.7, now=100.7)
        late = nav._character_history[0]
        self.assertTrue(late['w_active'])
        self.assertEqual(late['turn_epoch'], nav.turn_epoch)
        self.assertLess(late['captured_at'], nav._w_started)
        self.assertFalse(nav._still_closing(15., 100.7))

    def test_current_epoch_active_W_trend_works_only_while_W_active(self):
        nav = self.following_nav()
        nav.observe_character(0., 100.5, now=100.5)
        nav.observe_character(15., 101., now=101.)
        self.assertTrue(nav._still_closing(15., 101.))
        self.assertFalse(nav._still_closing(24., 101.))
        nav.stop_forward(101.1)
        self.assertFalse(nav._still_closing(15., 101.))


if __name__ == '__main__':
    unittest.main()
