"""离线节点、升降意图和回执；没有设备或应用依赖。"""
from copy import deepcopy
import math
import unittest

from src.autopilot.flight_nodes import FlightPilot, Observation
from src.map.flight_nodes import compile_nodes


def action(key, start, end, *, phase='air'):
    return dict(id=f'{key}-{start}', key=key, start=start, end=end, phase=phase, segment=0)


def recording(*actions, positions=None):
    coords = positions if positions is not None else [(t*10., 0.) for t in range(21)]
    return dict(version=1, reference_speed=907, duration=len(coords)-1, issues=[], turns=[],
                turn_source='unavailable', samples=[dict(t=t, x=x, y=y, phase='air', segment=0)
                                                     for t, (x, y) in enumerate(coords)],
                intervals=[action('W', 0, len(coords)-1), *actions])


def obs(t, x, y=0., *, heading=0., course=0., phase='air', frame=None):
    return Observation(t, round(t*1000) if frame is None else frame, (x, y), phase, .1, heading, course)


class FlightNodesTests(unittest.TestCase):
    def test_compiler_retains_action_order_waypoints_and_window_without_writing_source(self):
        track = recording(action('Space', 2, 3), action('Ctrl', 3, 4), action('Space', 7, 10))
        original = deepcopy(track)
        pins = [dict(track_t=5., must_reach=True)]
        plan = compile_nodes(track, pins, until=9.)
        edited = compile_nodes(track, pins, until=9., edits={2.: (20., 5.)})
        self.assertEqual(track, original)
        self.assertEqual(plan.actions, edited.actions)
        self.assertEqual([(a.key, a.seconds, a.status) for a in plan.actions],
                         [('Space', 1, 'ready'), ('Ctrl', 1, 'ready'), ('Space', 3, 'window_cut')])
        self.assertEqual([n.t for n in plan.nodes if n.required], [5.])
        self.assertEqual(next(n.xy for n in edited.nodes if n.t == 2.), (20., 5.))
        self.assertEqual(plan.until, 9.)
        with self.assertRaises(ValueError):
            compile_nodes(track, until=9., edits={12.: (10., 0.)})

    def test_straight_dense_points_do_not_interrupt_forward_and_do_not_turn_back(self):
        pins = [dict(track_t=t, must_reach=True) for t in range(1, 5)]
        pilot = FlightPilot(compile_nodes(recording(), pins), units=1.)
        for i in range(41):
            t = i/10
            intent = pilot.step(obs(t, t*10+.2), t)
            self.assertTrue(intent.forward, intent.reason)
            self.assertEqual(intent.yaw, 0.)
        self.assertEqual(pilot.index, 4)
        self.assertGreater(pilot.progress, 40.)

    def test_correction_reduces_cross_track_in_mock_without_moving_backwards(self):
        def simulate(correct):
            pilot = FlightPilot(compile_nodes(recording()), units=1.)
            x, y, heading = 0., 2.8, 0.
            headings = []
            for i in range(90):
                t = i/10
                intent = pilot.step(obs(t, x, y, course=heading, heading=heading), t)
                self.assertTrue(intent.forward, intent.reason)
                self.assertLessEqual(abs(intent.yaw), 5.)
                heading += intent.yaw if correct else 0.
                headings.append(heading)
                nx = x+math.cos(math.radians(heading))
                self.assertGreater(nx, x)
                x = nx
                y += math.sin(math.radians(heading))
            return y, headings

        baseline, _ = simulate(False)
        corrected, headings = simulate(True)
        self.assertTrue(any(value < 0. for value in headings))
        self.assertLess(abs(corrected), abs(baseline)*.5)

    def test_rejects_stale_wrong_phase_and_bad_progress_without_steering(self):
        for fix, now, reason in (
                (obs(.1, 1., frame=0), .1, 'nonfresh_observation'),
                (obs(.1, 1., phase='ground'), .1, 'invalid_observation'),
                (obs(.1, 1.), .6, 'invalid_observation'),
                (obs(.1, 26.), .1, 'unconfirmed_progress')):
            with self.subTest(reason=reason):
                pilot = FlightPilot(compile_nodes(recording()), units=1.)
                pilot.step(obs(0., 0.), 0.)
                self.assertEqual(pilot.step(fix, now).reason, reason)
                self.assertFalse(pilot.step(obs(1., 0.), 1.).forward)
        pilot = FlightPilot(compile_nodes(recording()), units=1.)
        pilot.step(obs(0., 0., 2.), 0.)
        self.assertEqual(pilot.step(obs(.1, 1., 2., course=90.), .1).yaw, 0.)

    def test_foldback_crossing_does_not_jump_to_later_nearest_branch(self):
        track = recording(positions=[(0., 0.), (10., 0.), (0., 0.), (10., 0.)])
        pilot = FlightPilot(compile_nodes(track, tolerance=0.), units=1.)
        for i in range(6):
            t = i/10
            self.assertTrue(pilot.step(obs(t, i), t).forward)
            self.assertEqual(pilot.index, 0)
        result = pilot.step(obs(.6, 6), .6)
        self.assertEqual(result.reason, 'unverified_turn')
        self.assertEqual(result.yaw, 0.)

    def test_missing_source_geometry_blocks_the_pilot(self):
        track = recording()
        track['samples'][4]['phase'] = 'unknown'
        plan = compile_nodes(track)
        self.assertTrue(plan.gaps)
        result = FlightPilot(plan, units=1.).step(obs(0., 0.), 0.)
        self.assertEqual(result.reason, 'source_barrier')
        self.assertFalse(result.forward)

    def test_vertical_overlap_order_and_confirmation(self):
        pilot = FlightPilot(compile_nodes(recording(action('Space', 1, 2), action('Ctrl', 3, 4))), units=1.)
        held = []
        for i in range(41):
            t = i/10
            intent = pilot.step(obs(t, t*10), t)
            self.assertTrue(intent.forward, intent.reason)
            if intent.vertical:
                held.append((t, intent.vertical))
            if t in (2., 4.):
                self.assertEqual(intent.reason, 'await_release')
                self.assertTrue(pilot.release_receipt('Space-1' if t == 2. else 'Ctrl-3', 1., confirmed=True))
        self.assertEqual(held, [(i/10, 'Space') for i in range(10, 20)]+[(i/10, 'Ctrl') for i in range(30, 40)])
        self.assertEqual(pilot.credited, ['Space-1', 'Ctrl-3'])

    def test_cutoff_and_unknown_receipts_do_not_credit_vertical_actions(self):
        plan = compile_nodes(recording(action('Space', 1, 2)))
        pilot = FlightPilot(plan, units=1.)
        for i in range(21):
            t = i/10
            pilot.step(obs(t, 10*t), t)
        self.assertFalse(pilot.release_receipt('Space-1', 1., confirmed=False))
        self.assertEqual(pilot.credited, [])
        self.assertEqual(pilot.step(obs(2.1, 21.), 2.1).reason, 'unknown_receipt')
        short = FlightPilot(compile_nodes(recording(action('Space', 1, 2)), until=1.5), units=1.)
        for i in range(11):
            t = i/10
            result = short.step(obs(t, 10*t), t)
        self.assertEqual(result.reason, 'unsupported_action')
        self.assertIsNone(result.vertical)
        normal = FlightPilot(plan, units=1.)
        self.assertEqual(normal.step(obs(20., 0.), 20.).reason, 'window_end')

    def test_missing_release_receipt_does_not_allow_forward_indefinitely(self):
        pilot = FlightPilot(compile_nodes(recording(action('Space', 1, 2))), units=1.)
        for i in range(22):
            t = i/10
            self.assertTrue(pilot.step(obs(t, t*10), t).forward)
        result = pilot.step(obs(2.2, 22.), 2.2)
        self.assertEqual(result.reason, 'release_timeout')
        self.assertFalse(result.forward)
        self.assertEqual(pilot.credited, [])

    def test_skipped_action_is_not_caught_up_at_a_later_point(self):
        pilot = FlightPilot(compile_nodes(recording(action('Space', 1, 1.1))), units=1.)
        for i in range(10):
            t = i/10
            pilot.step(obs(t, t*10), t)
        result = pilot.step(obs(1.15, 11.5), 1.15)
        self.assertEqual(result.reason, 'missed_action')
        self.assertIsNone(result.vertical)
        self.assertFalse(result.forward)
