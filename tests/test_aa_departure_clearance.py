"""沐风小径 v1 起点的分段爬升，通过内存 FlightController 核实按键与动作账本。"""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock, patch

from src import experiment_registry
from src.autopilot import SCHEME_AA, SCHEME_CONFIG_KEY
from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.arrow import ArrowReading
from src.autopilot.brain import CRUISE, Command
from src.autopilot.geometry import bearing, unit
from src.autopilot.runner import AutopilotPatrolRunner
from src.autopilot.terrain_altitude import TAKEOFF_BASE_AGL, vertical_delta_m, vertical_seconds_for_delta
from src.map.geometry import Point
from src.map.wasd_navigation import SmoothAltitudeInterrupted
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
from tests import test_autopilot_runtime as fixtures
from tests.test_ordinary_rejoin import OrdinaryRig


DEPARTURE = (307.79574, -1113.64985)
TARGET = (838., -1228.9)
TAKEOFF_ID = 'legacy-0-takeoff'
CLIMB_ID = 'legacy-0-ascend'
GROUND = 142.4
FIELD = dict(bounds=(-3000., -3000., 3000., 3000.), rows=2, cols=2,
             grid=[[GROUND, GROUND], [GROUND, GROUND]], ceiling_z=331.7)


class DepartureClearanceTests(TestCase):
    def runner(self, mode='split', *, seconds=3.6, field=FIELD, airborne=False):
        device = OrdinaryRig(self)
        device.halt()
        device.edges.clear()
        actions = [dict(id=TAKEOFF_ID, kind='takeoff'),
                   dict(id=CLIMB_ID, kind='ascend' if seconds > 0 else 'descend',
                        seconds=abs(seconds), mode='smooth')]
        route = [dict(point_id='qs-sv-008-w0', x=359.6, y=-1134., _actions_version=1,
                      altitude_seconds=0., actions=actions),
                 dict(point_id='wp-a42fad35-d750-4883-8905-1e9219441e34', x=TARGET[0], y=TARGET[1]),
                 dict(point_id='qs-sv-008-w1', x=1311.2, y=-1422.6)]
        config = {SCHEME_CONFIG_KEY: SCHEME_AA, experiment_registry.DEPARTURE_CLEARANCE_KEY: mode}
        with patch.object(fixtures, 'AutopilotPatrolRunner', AAPatrolRunner):
            r, task, _, _ = fixtures.make_runner(route, config=config)
        r.origin.position = Point(*DEPARTURE)
        r.flight = task._flight = device.r.flight
        r.clock = device.r.clock
        task._patrol_map_id = 'sprout_valley'
        task._super_diag_capture = Mock()
        task._patrol_world_guard = lambda: True
        task._patrol_flight_state = lambda label: airborne or label != 'before_takeoff'
        task._special_flush = Mock()
        task._patrol_waypoint_altitude = SpecialKiboScanTask._patrol_waypoint_altitude.__get__(task)
        task._patrol_takeoff = SpecialKiboScanTask._patrol_takeoff.__get__(task)
        loader = patch('src.autopilot.terrain_altitude.load_elevation_field', return_value=field)
        loader.start()
        self.addCleanup(loader.stop)
        return r, device

    def test_takeoff_and_stationary_prefix_precede_w_and_credit_only_the_paired_hold(self):
        r, device = self.runner()
        authored = deepcopy(r.route[0]['actions'])
        pos, sigma, departure = r._depart()
        self.assertEqual(r.route[0]['actions'], authored)
        self.assertEqual((pos, departure, r.cursor), (DEPARTURE, DEPARTURE, 1))
        self.assertFalse(device.held)
        self.assertTrue(r.report['takeoff_input'][0]['accepted'])
        self.assertTrue(r.report['takeoff_attempts'][0]['after_airborne'])
        prefix, = r.report['altitude_actions']
        diag = r.auto_report['departure_clearance']
        self.assertEqual((diag['effective'], prefix['status'], prefix['action_id']),
                         ('split', 'completed', CLIMB_ID))
        self.assertEqual(prefix['hold_receipt'], diag['receipt'])
        self.assertTrue(prefix['release_confirmed'])
        held = prefix['actual_hold_seconds']
        self.assertAlmostEqual(held, 1.5, delta=.04)
        downs = [e for e in device.edges if e[0] == 'down']
        self.assertTrue(all(e[1] == 'space' for e in downs))
        self.assertEqual(len(downs), 4)  # 起飞两次短按、一次长按，然后是原地前段。
        self.assertEqual(r.task._patrol_action_done, {TAKEOFF_ID})
        self.assertEqual(r.task._patrol_action_unknown, {CLIMB_ID})
        self.assertNotIn(0, r.task._patrol_altitude_done)
        delta = vertical_delta_m(held, 'stop')
        remain = vertical_seconds_for_delta(vertical_delta_m(3.6, 'smooth')-delta, 'smooth')
        self.assertAlmostEqual(r._deferred_takeoff_climb['seconds'], remain)
        self.assertAlmostEqual(r._terrain_alt.est_z, GROUND+TAKEOFF_BASE_AGL+delta)
        # 后续模拟一段已对准巡航的世界帧，让生产协调器及内存设备实际开、关前飞余量。
        with patch.object(r, '_make_recorder', return_value=None):
            r._start(pos, sigma, departure)
        r.brain.phase = CRUISE
        start = device.now
        r.guard.update(start, 'world', 'airborne')
        self.assertTrue(r.act.hold(start))
        r.est.on_hold(True, start)
        template = r.est.state(start)
        heading = bearing(TARGET[0]-pos[0], TARGET[1]-pos[1])
        ux, uy = unit(heading)
        for _ in range(49):
            device.advance(.1)
            now = device.now
            stamp = now-.01
            r._control_frame_stamp = stamp
            r._tick_arrow = ArrowReading(heading, sigma_deg=2.)
            r.guard.update(stamp, 'world', 'airborne')
            distance = (now-start)*r.speed
            xy = (pos[0]+ux*distance, pos[1]+uy*distance)
            r.est.recent_fixes.append(dict(source='sift', position=xy, captured_at=stamp, sigma=r.units))
            st = replace(template, t=now, position=xy, position_sigma=r.units,
                         velocity=(ux*r.speed, uy*r.speed), speed=r.speed, steady=True,
                         camera_yaw=heading, character_heading=heading, holding=True,
                         hold_seconds=now-start, last_fix_at=stamp, arrow_heading=heading,
                         arrow_sigma=2., arrow_captured_at=stamp)
            self.assertTrue(r.act.hold(now))
            if r._deferred_takeoff_climb:
                r._vertical_coord().try_dispatch_deferred(now, st, Command(hold=True), cruise_aligned=True)
            elif r._vertical:
                self.assertNotIn(CLIMB_ID, r.task._patrol_action_done)
                r._poll_vertical(now, st)
            if CLIMB_ID in r.task._patrol_action_done:
                break
        self.assertEqual(len(r.report['altitude_actions']), 2)
        smooth = r.report['altitude_actions'][1]
        self.assertEqual(smooth['status'], 'completed')
        self.assertEqual([(e[0], e[1]) for e in device.edges[-3:]],
                         [('down', 'w'), ('down', 'space'), ('up', 'space')])
        self.assertEqual(device.held, {'w'})
        receipt = smooth['hold_receipt']
        self.assertEqual(receipt['requested_seconds'], remain)
        self.assertTrue(receipt['release_confirmed'])
        self.assertFalse(r.task._patrol_action_unknown)
        self.assertEqual(r.task._patrol_altitude_done, {0})
        self.assertEqual(r.task._patrol_action_done, {TAKEOFF_ID, CLIMB_ID})
        self.assertEqual([(a['action_id'], a['status']) for a in r.report['route_actions']],
                         [(TAKEOFF_ID, 'completed'), (CLIMB_ID, 'completed')])
        self.assertAlmostEqual(r._terrain_alt.est_z,
                               GROUND+TAKEOFF_BASE_AGL+delta+vertical_delta_m(receipt['held_seconds'], 'smooth'))
        r.act.release()
        previous = list(device.edges)
        r._depart()
        self.assertEqual(device.edges, previous)
        self.assertIsNone(r._deferred_takeoff_climb)

    def test_remainder_not_dispatched_cannot_restart_the_confirmed_prefix_from_tp(self):
        r, device = self.runner(airborne=True)
        r._depart()
        failure = SmoothAltitudeInterrupted('前飞余量尚未按键', reason='frame_stale',
                                            dispatched=False, release_confirmed=True)
        with patch.object(AutopilotPatrolRunner, 'run', side_effect=failure), self.assertRaises(
                SmoothAltitudeInterrupted) as caught:
            r.run()
        self.assertTrue(caught.exception.dispatched)
        self.assertTrue(caught.exception.release_confirmed)
        self.assertEqual(caught.exception.reason, 'frame_stale')
        r.task._first_failure_close_map = Mock()
        r.task._confirm_positive_world_screen = Mock(return_value=True)
        classify = SpecialKiboScanTask._classify_smooth_altitude_batch_action
        with patch('src.tasks.onetime.special_kibo_scan_task.game_input_allowed', return_value=True):
            self.assertEqual(classify(r.task, failure), 'retry')
            self.assertEqual(classify(r.task, caught.exception), 'skip')
        self.assertEqual([(e[0], e[1]) for e in device.edges], [('down', 'space'), ('up', 'space')])

    def test_already_airborne_uses_the_confirmed_takeoff_and_does_not_send_takeoff_again(self):
        r, device = self.runner(airborne=True)
        r._depart()
        self.assertTrue(r.report['takeoff_attempts'][0]['input_skipped'])
        self.assertEqual([(e[0], e[1]) for e in device.edges], [('down', 'space'), ('up', 'space')])
        self.assertEqual(r.auto_report['departure_clearance']['effective'], 'split')
        with self.assertRaises(SmoothAltitudeInterrupted):
            r._depart()
        self.assertEqual([(e[0], e[1]) for e in device.edges], [('down', 'space'), ('up', 'space')])

    def test_unknown_prefix_stops_without_another_dispatch_or_cruise_remainder(self):
        for missing in (False, True):
            with self.subTest(missing=missing):
                r, device = self.runner(airborne=True)
                if missing:
                    patcher = patch.object(r.flight, 'hold_snapshot', return_value=None)
                else:
                    patcher = patch.object(r.task, '_patrol_flight_state',
                                           side_effect=lambda label: label != 'altitude_0_after')
                with patcher, self.assertRaises(SmoothAltitudeInterrupted):
                    r._depart()
                before = list(device.edges)
                self.assertEqual([(e[0], e[1]) for e in before], [('down', 'space'), ('up', 'space')])
                self.assertFalse(device.held)
                self.assertIsNone(r._deferred_takeoff_climb)
                self.assertIsNone(r._terrain_alt.est_z)
                self.assertEqual(r.task._patrol_action_done, {TAKEOFF_ID})
                self.assertEqual(r.task._patrol_action_unknown, {CLIMB_ID})
                self.assertNotIn(0, r.task._patrol_altitude_done)
                self.assertEqual(r.report['route_actions'][-1]['status'], 'dispatched_or_unknown')
                with self.assertRaises(SmoothAltitudeInterrupted):
                    r._depart()
                self.assertEqual(device.edges, before)

    def test_old_mode_missing_terrain_descents_and_short_climbs_keep_entire_smooth_segment(self):
        for label, mode, seconds, field in (
            ('rollback', 'deferred', 3.6, FIELD), ('missing', 'split', 3.6, None),
            ('ceiling', 'split', 3.6, dict(FIELD, ceiling_z=152.)),
            ('bounds', 'split', 3.6, dict(FIELD, bounds=(0., 0., 5., 5.))),
            ('descent', 'split', -3.6, FIELD), ('short', 'split', 2.5, FIELD),
        ):
            with self.subTest(label=label):
                r, device = self.runner(mode, seconds=seconds, field=field, airborne=True)
                r._depart()
                self.assertFalse(device.edges)
                self.assertEqual(r._deferred_takeoff_climb['seconds'], seconds)
                self.assertEqual(r.auto_report['departure_clearance']['effective'], 'deferred')
                self.assertNotIn(CLIMB_ID, r.task._patrol_action_done | r.task._patrol_action_unknown)
