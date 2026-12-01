"""分段速度的条件可行性；不运行应用或设备。"""
from dataclasses import replace
import json
import math
import unittest

from src.autopilot.geometry import unit
from src.map.flight_chain import compile_chain
from src.map.flight_corner import add
from src.map.flight_nodes import FlightNode, FlightPlan, VerticalAction, compile_nodes
from src.map.flight_speed_profile import SpeedLimits, anchor_at, assess_speed, solve_interval, travel_time
from tests.test_flight_corner import FIXTURE


class SpeedIntervalTests(unittest.TestCase):
    def test_exact_time_and_envelope_constraints_with_internal_crossings(self):
        limits = SpeedLimits(floor=1., ceiling=10., accel=2., brake=3.)
        lengths, caps = (8., 3., 11.), (8., 4., 8.)
        target = 5.25
        result = solve_interval(lengths, caps, 2., 3., limits, target=target)
        self.assertEqual(result['status'], 'feasible')
        profile = result['profile']
        self.assertAlmostEqual(travel_time(profile), target, places=9)
        self.assertEqual(profile[0], (0., 4.))
        self.assertAlmostEqual(profile[-1][1], 9.)
        self.assertIn(8., [x for x,_ in profile])
        self.assertIn(11., [x for x,_ in profile])
        for (a,u),(b,v) in zip(profile, profile[1:]):
            self.assertGreater(b, a)
            self.assertLessEqual(v-u, 4*(b-a)+1e-8)
            self.assertLessEqual(u-v, 6*(b-a)+1e-8)
            cap = caps[0] if b <= 8. else caps[1] if b <= 11. else caps[2]
            self.assertLessEqual(max(u,v), cap**2+1e-8)
            self.assertGreaterEqual(min(u,v), limits.floor**2-1e-8)

    def test_closed_form_flat_speed_and_infeasible_targets(self):
        limits = SpeedLimits(floor=4., ceiling=4.)
        for t, status in ((2.5, 'feasible'), (2.49, 'too_short'), (2.51, 'too_long')):
            with self.subTest(t=t):
                solved = solve_interval([10.], [4.], 4., 4., limits, target=t)
                self.assertEqual(solved['status'], status)
                self.assertEqual((solved['min_seconds'], solved['max_seconds']), (2.5, 2.5))
                self.assertEqual(solved['profile'] is not None, status == 'feasible')

    def test_incompatible_adjacent_boundary_or_internal_cap(self):
        limits = SpeedLimits()
        with self.assertRaisesRegex(ValueError, '衔接'):
            solve_interval([.1], [12.], 6., 2., limits)
        with self.assertRaisesRegex(ValueError, '衔接'):
            solve_interval([.1, 5., .1], [12., 2., 12.], 6., 6., limits)

    def test_constant_accel_exact_bounds(self):
        limits = SpeedLimits(floor=1., ceiling=20., accel=2., brake=2.)
        curve = solve_interval([6.], [20.], 2., 2., limits)
        self.assertAlmostEqual(curve['min_seconds'], 12/(2+4))
        self.assertAlmostEqual(curve['max_seconds'], 2*(2-1)/2+4.5)


class ChainSpeedTests(unittest.TestCase):
    def test_arc_anchors_share_speed_with_gaps_but_keep_original_xy_error(self):
        nodes = (FlightNode(0., (0., 0.), 'air', 0), FlightNode(2., (16., 0.), 'air', 0),
                 FlightNode(5., add((16., 0.), unit(60.), 20.), 'air', 0))
        action = VerticalAction('rise', 'Space', 0., 2., 2., 'ready', 'air')
        plan = FlightPlan(nodes, (action,), 5., (), (), 0., 7.)
        chain = compile_chain(plan, speed=4., delay=.15, rate=65., units=1.)
        mapped = anchor_at(chain, 2.)
        self.assertLess(mapped['m'], 16.)
        self.assertGreater(mapped['error_m'], .5)
        report = assess_speed(chain, SpeedLimits(), boundary_speed=4.)
        row = report['actions'][0]
        self.assertEqual(row['speed_out'], report['gaps'][1]['speed_in'])
        self.assertFalse(row['anchors_ok'])
        self.assertFalse(report['continuous_certificate'])
        self.assertEqual(row['cap_source'], 'yaw_rate')
        with self.assertRaisesRegex(ValueError, '源节点'):
            anchor_at(chain, 1.)

    def test_adjoining_vertical_actions_and_zero_gap_share_boundary(self):
        nodes = tuple(FlightNode(t, (6*t, 0.), 'air', 0) for t in (0., 1., 2., 3.))
        actions = (VerticalAction('rise', 'Space', 0., 1., 1., 'ready', 'air'),
                   VerticalAction('fall', 'Ctrl', 1., 2., 1., 'ready', 'air'))
        plan = FlightPlan(nodes, actions, 3., (), (), 0., 3.)
        report = assess_speed(compile_chain(plan, speed=6., delay=.15, rate=65., units=1.), SpeedLimits())
        self.assertTrue(report['continuous_certificate'])
        self.assertEqual(report['gaps'][1]['status'], 'shared_boundary')
        self.assertTrue(all(math.isclose(a['seconds'], 1.) for a in report['actions']))
        self.assertEqual(report['actions'][0]['speed_out'], report['actions'][1]['speed_in'])
        chain = compile_chain(plan, speed=6., delay=.15, rate=65., units=1.)
        trial = assess_speed(chain, SpeedLimits(), anchor_speeds={1.: 5.5})
        self.assertEqual(trial['actions'][0]['speed_out'], 5.5)
        self.assertEqual(trial['actions'][1]['speed_in'], 5.5)
        self.assertEqual(trial['gaps'][1]['speed_in'], 5.5)
        rejected = assess_speed(chain, SpeedLimits(), anchor_speeds={1.: 13.})
        self.assertEqual(rejected['actions'][0]['speed_out'], 13.)
        self.assertEqual(rejected['actions'][0]['status'], 'boundary_infeasible')
        self.assertFalse(rejected['continuous_certificate'])
        with self.assertRaises(ValueError):
            assess_speed(chain, SpeedLimits(), anchor_speeds={3.: 5.})

    def test_kink_rejects_continuous_certificate_even_if_speed_is_feasible(self):
        nodes = (FlightNode(0., (0., 0.), 'air', 0), FlightNode(1., (.1, 0.), 'air', 0),
                 FlightNode(2., add((.1, 0.), unit(2.), 12.), 'air', 0))
        plan = FlightPlan(nodes, (), 2., (), (), 0., 2.)
        report = assess_speed(compile_chain(plan, speed=6., delay=.15, rate=65., units=1.), SpeedLimits())
        self.assertTrue(report['speed_profile_ok'])
        self.assertFalse(report['continuous_certificate'])
        self.assertAlmostEqual(report['kinks'][0]['degrees'], 2.)

    def test_historical_actions_keep_geometry_and_show_fixed_speed_model_limits(self):
        if not FIXTURE.is_file():
            self.skipTest('需要本机只读路线夹具')
        before = FIXTURE.read_bytes()
        route = json.loads(before)['maps']['sprout_valley']['routes']['r-efed79f5']
        plan = compile_nodes(route['input_track'], route['waypoints'])
        chain = compile_chain(plan, speed=6., delay=.15, rate=65.)
        report = assess_speed(chain, SpeedLimits())
        self.assertEqual([a['source_id'] for a in report['actions']], ['k2','k3','k4','k5'])
        self.assertTrue(all(a['anchors_ok'] and a['status']=='too_short' and a['profile'] is None
                            for a in report['actions']))
        self.assertTrue(all(g['status']=='feasible' for g in report['gaps']))
        self.assertEqual([a['blocker'] for a in report['actions']],
                         ['fixed_boundary_and_acceleration']*3+['segment_caps'])
        self.assertEqual(len(report['kinks']), 1)
        self.assertFalse(report['continuous_certificate'])
        self.assertEqual(FIXTURE.read_bytes(), before)
        self.assertEqual(chain.source, plan)
        self.assertEqual(assess_speed(replace(chain, source=replace(plan, actions=())), SpeedLimits())['actions'], [])
