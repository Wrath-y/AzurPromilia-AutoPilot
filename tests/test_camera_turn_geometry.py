"""折返参考纯几何门；不会把几何可行声称为角色动力学通过。"""
import math
import unittest

from src.map.geometry import Point
from src.map.camera_turn_geometry import (build_hairpin_reference, build_turn_reference,
                                         build_stop_pose_seed, integrate_stop_macro)


class HairpinGeometryTests(unittest.TestCase):
    def test_conditional_two_arc_reference_keeps_frozen_gates(self):
        ref = build_hairpin_reference(Point(80., 0.), 0., 9.2)
        self.assertTrue(ref.feasible_geometry, ref)
        self.assertFalse(ref.dynamics_verified)
        self.assertAlmostEqual(ref.entry.x, 76.)
        self.assertAlmostEqual(ref.entry.y, -4.2)
        self.assertAlmostEqual(ref.exit.x, 57.6)
        self.assertAlmostEqual(ref.exit.y, -4.2)
        self.assertAlmostEqual(ref.length, 2.*math.pi*9.2)
        self.assertLess(ref.capture_distance, 3.)
        self.assertLess(ref.corridor_distance, 15.)
        self.assertLessEqual(ref.straight_peak, 5.)
        self.assertAlmostEqual(ref.samples[-1].heading_deg, 180.)

    def test_radius_not_shrunk_to_cheat_budget(self):
        ref = build_hairpin_reference(Point(80., 0.), 0., 10.)
        self.assertEqual(ref.radius, 10.)
        self.assertFalse(ref.feasible_geometry)
        self.assertIn('length', ref.reason)

    def test_rotation_translation_and_mirror_preserve_metrics(self):
        reference = build_hairpin_reference(Point(80., 0.), 0., 9.2)
        for mirror in (-1, 1):
            ref = build_hairpin_reference(Point(12., -30.), 73., 9.2, mirror=mirror)
            self.assertEqual(ref.feasible_geometry, reference.feasible_geometry)
            self.assertAlmostEqual(ref.length, reference.length)
            self.assertAlmostEqual(ref.capture_distance, reference.capture_distance)
            self.assertAlmostEqual(ref.samples[-1].heading_deg, 253.)
            self.assertAlmostEqual(ref.samples[0].curvature, mirror/9.2)

    def test_arc_join_is_tangent_and_positions_contiguous(self):
        ref = build_hairpin_reference(Point(80., 0.), 0., 9.2)
        before = ref.samples[540]
        after = ref.samples[541]
        self.assertEqual(before.arc, 0)
        self.assertEqual(after.arc, 1)
        self.assertLess(before.position.distance_to(after.position), .1)
        self.assertLess(abs((before.heading_deg-after.heading_deg+180)%360-180), 1.)

    def test_short_turn_has_ordered_tangent_exit_and_capture_clearance(self):
        for angle in (90., 125.):
            ref = build_turn_reference(Point(80., 0.), 0., angle, 9.3)
            self.assertTrue(ref.feasible_geometry)
            self.assertFalse(ref.dynamics_verified)
            self.assertLess(ref.capture_distance, 1.)
            self.assertLess(ref.length, 60.)
            self.assertLess(ref.corridor_distance, 15.)
            a = math.radians(angle)
            x, y = ref.exit.x-80., ref.exit.y
            self.assertAlmostEqual(-x*math.sin(a)+y*math.cos(a), 0.)
            self.assertGreater(x*math.cos(a)+y*math.sin(a), 0.)
            self.assertAlmostEqual(ref.samples[-1].heading_deg, angle)
            join = next(i for i, sample in enumerate(ref.samples) if sample.arc == 1)
            self.assertLess(ref.samples[join].position.distance_to(ref.samples[join-1].position), .01)

    def test_stop_macro_includes_role_lag_and_brake_tail(self):
        stop, trace = integrate_stop_macro(Point(0., 0.), 0., 90., .803266,
            acceleration=9.07/.9, speed_cap=9.07, role_lag=.35, role_rate=25.)
        self.assertAlmostEqual(stop.position.x, 4.17134505, places=5)
        self.assertAlmostEqual(stop.position.y, .48202743, places=5)
        self.assertAlmostEqual(stop.heading_deg, 11.33165, places=5)
        self.assertEqual(trace[-1].position, stop.position)
        self.assertGreater(stop.length, .5*(9.07/.9)*.803266**2)
        no_turn, _ = integrate_stop_macro(Point(0., 0.), 0., 90., .3,
            acceleration=9.07/.9, speed_cap=9.07, role_lag=.35, role_rate=25.)
        self.assertEqual(no_turn.heading_deg, 0.)

    def test_stop_pose_seed_counts_entry_and_rejects_whole_budget(self):
        plan = build_stop_pose_seed(Point(0., 0.), 0., 90., acceleration=9.07/.9,
                    speed_cap=9.07, role_lag=.35, role_rate=25.)
        self.assertLess(plan.length, 60.)
        self.assertGreater(plan.length+plan.preparation_lower_bound, 60.)
        self.assertLess(plan.capture_distance, 3.)
        self.assertLess(plan.corridor_distance, 15.)
        self.assertLess(abs(plan.exit_cross), 3.)
        self.assertEqual(plan.exit_heading_error, 0.)
        self.assertIn('whole_motion_length_lower_bound', plan.failures)
        self.assertIn('preparation_unverified', plan.failures)
        self.assertFalse(plan.feasible)
        self.assertFalse(plan.preparation_verified)

    def test_stop_pose_seed_rotation_mirror_do_not_change_gates(self):
        kw = dict(acceleration=9.07/.9, speed_cap=9.07, role_lag=.35, role_rate=25.)
        base = build_stop_pose_seed(Point(0., 0.), 0., 90., **kw)
        for sign in (-1, 1):
            plan = build_stop_pose_seed(Point(12., -7.), 73., 73.+sign*90., **kw)
            self.assertAlmostEqual(plan.length, base.length)
            self.assertAlmostEqual(plan.capture_distance, base.capture_distance)
            self.assertAlmostEqual(plan.corridor_distance, base.corridor_distance)
            self.assertAlmostEqual(abs(plan.exit_cross), abs(base.exit_cross))
            self.assertEqual(plan.failures, base.failures)

    def test_stop_macro_resolution_and_invalid_parameters(self):
        kw = dict(acceleration=9.07/.9, speed_cap=9.07, role_lag=.35, role_rate=25.)
        coarse, _ = integrate_stop_macro(Point(0., 0.), 0., 90., .803266, **kw)
        fine, _ = integrate_stop_macro(Point(0., 0.), 0., 90., .803266, dt=.0025, **kw)
        self.assertLess(coarse.position.distance_to(fine.position), 1e-4)
        with self.assertRaises(ValueError):
            integrate_stop_macro(Point(0., 0.), 0., 90., .8, dt=0., **kw)
        with self.assertRaises(ValueError):
            build_stop_pose_seed(Point(0., 0.), 0., 90., preparation_lower_bound=0., **kw)

    def test_invalid_geometry_rejected(self):
        for radius in (0., -1., math.nan):
            with self.assertRaises(ValueError):
                build_hairpin_reference(Point(0., 0.), 0., radius)


if __name__ == '__main__':
    unittest.main()
