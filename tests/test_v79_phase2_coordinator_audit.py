"""Phase 2 regressions: unified MobileVerticalCoordinator (2B), offline smooth geometry audit (2A), and w9 pivot transition."""
from __future__ import annotations

import copy
import pathlib
import unittest
from types import SimpleNamespace as State
from unittest.mock import Mock

from src.autopilot.brain import ALIGN, CRUISE, PIVOT, Command
from src.map.smooth_geometry_audit import audit_patrol_routes_file, audit_route_smooth_geometry
from tests import test_v78_deferred_smooth as _v78

U = _v78.U
W1 = _v78.W1
W2 = _v78.W2
AT_START = _v78.AT_START


class Phase2CoordinatorAndAuditTests(unittest.TestCase):
    def _rig(self):
        helper = _v78.DeferredSmoothTests('test_expired_deferred_action_is_reported_without_pressing_auxiliary')
        f, r, edges = helper.rig()
        self.addCleanup(helper.doCleanups)
        return helper, f, r, edges

    def test_terrain_boost_uses_unified_coordinator_and_blocks_past_brake_boundary(self):
        helper, f, r, edges = self._rig()
        r._deferred_takeoff_climb = None
        r._terrain_alt = State(
            enabled=True,
            check_cruise_clearance=Mock(return_value=(1.5, 8.0, 120.0)),
            summary=Mock(return_value={'boosts': 1}),
            begin_vertical=Mock(),
        )
        r.task._patrol_recorded_path = False
        r.task.log_info = Mock()
        r._sdiag = Mock()
        # Past braking boundary: terrain boost must be blocked by unified coordinator
        st_past = helper.tick(f, 1.2, (W2[0] + 15.0 * U, W2[1]))
        r.clock.t = 1.2
        fired = r._vertical_coord().try_dispatch_terrain_boost(
            1.2, st_past, Command(hold=True), cruise_aligned=True)
        self.assertFalse(fired)
        r._terrain_alt.check_cruise_clearance.assert_not_called()
        self.assertNotIn(('down', 'space'), [(e[0], e[1]) for e in edges])

    def test_terrain_boost_cannot_steal_when_deferred_climb_pending(self):
        helper, f, r, _ = self._rig()
        r._terrain_alt = State(
            enabled=True,
            check_cruise_clearance=Mock(return_value=(1.5, 8.0, 120.0)),
            summary=Mock(return_value={}),
        )
        st = helper.tick(f, 1.2, AT_START)
        fired = r._vertical_coord().try_dispatch_terrain_boost(
            1.2, st, Command(hold=True), cruise_aligned=True)
        self.assertFalse(fired)
        r._terrain_alt.check_cruise_clearance.assert_not_called()

    def test_stationary_align_within_35deg_after_180_burst_enters_pivot_without_6s_freeze(self):
        _, _, r, _ = self._rig()
        brain = r.brain
        brain.cursor = 3
        brain._set(ALIGN, 0.0)
        brain._alignment_cursor = 3
        brain._yaw_burst = brain.STATIONARY_ALIGN_BURST_DEGREES
        desired = brain._pursuit(State(position=W1), 3, 0.0)
        # Camera already within 16.6deg of desired (like 007 w9), arrow still 140deg behind
        st = State(
            t=1.0, position=W1, position_sigma=1.0 * U, velocity=(0.0, 0.0), speed=0.0,
            camera_yaw=(desired + 16.6) % 360.0, arrow_heading=(desired + 156.6) % 360.0,
            arrow_captured_at=1.0, arrow_sigma=2.0, pixels_per_degree=4.0,
            holding=False, hold_seconds=0.0, last_fix_at=1.0,
        )
        cmd = Command()
        brain._align(1.0, st, [], brain.target, 200.0 * U, 0.1, cmd)
        self.assertEqual(brain.phase, PIVOT)
        self.assertTrue(cmd.hold)

        # Without a fresh arrow, the <=35deg shortcut must NOT enter PIVOT or dispatch W
        brain2 = self._rig()[2].brain
        brain2.cursor = 3
        brain2._set(ALIGN, 0.0)
        brain2._alignment_cursor = 3
        brain2._yaw_burst = brain2.STATIONARY_ALIGN_BURST_DEGREES
        st_no_arrow = State(
            t=1.0, position=W1, position_sigma=1.0 * U, velocity=(0.0, 0.0), speed=0.0,
            camera_yaw=(desired + 16.6) % 360.0, arrow_heading=None,
            arrow_captured_at=None, arrow_sigma=2.0, pixels_per_degree=4.0,
            holding=False, hold_seconds=0.0, last_fix_at=1.0,
        )
        cmd2 = Command()
        brain2._align(1.0, st_no_arrow, [], brain2.target, 200.0 * U, 0.1, cmd2)
        self.assertEqual(brain2.phase, ALIGN)
        self.assertFalse(cmd2.hold)

        # Real Brain -> Runner -> Fake Actuator: current frame arrow rejected while 0.9s-old cached arrow remains
        helper3, f3, r3, edges3 = self._rig()
        r3.flight.release_all()
        edges3.clear()
        r3.brain.cursor = 3
        r3.brain._set(ALIGN, 0.0)
        r3.brain._alignment_cursor = 3
        r3.brain._yaw_burst = r3.brain.STATIONARY_ALIGN_BURST_DEGREES
        r3.clock.t = 2.0
        f3.t = 2.0
        r3._control_frame_stamp = 2.0
        r3._tick_arrow = State(accepted=False, reason='score', heading=None)
        st_cached = State(
            t=2.0, position=W1, position_sigma=1.0 * U, velocity=(0.0, 0.0), speed=0.0, speed_gain=1.0,
            camera_yaw=(desired + 16.6) % 360.0, arrow_heading=(desired + 156.6) % 360.0,
            arrow_captured_at=1.1, arrow_sigma=2.0, pixels_per_degree=4.0,
            holding=False, hold_seconds=0.0, last_fix_at=2.0,
        )
        cmd3 = r3._decide(2.0, st_cached)
        r3._actuate(2.0, st_cached, r3._safety(2.0, st_cached, cmd3))
        self.assertEqual(r3.brain.phase, ALIGN)
        self.assertFalse(cmd3.hold)
        self.assertNotIn(('down', 'w'), [(e[0], e[1]) for e in edges3])

    def test_terrain_boost_never_pollutes_explicit_route_action_ledger(self):
        helper, f, r, edges = self._rig()
        r._deferred_takeoff_climb = None
        r._terrain_alt = State(
            enabled=True,
            check_cruise_clearance=Mock(return_value=(1.0, 8.0, 120.0)),
            summary=Mock(return_value={'boosts': 1}),
            begin_vertical=Mock(),
            end_vertical=Mock(),
            on_smooth_vertical=Mock(),
        )
        r.task._patrol_recorded_path = False
        r.task.log_info = Mock()
        r._sdiag = Mock()
        r.route[r.brain.cursor]['_single_vertical_action'] = 'explicit_descend_4s'
        r.task._patrol_action_done = set()
        r.task._patrol_action_unknown = set()
        r.task._patrol_altitude_done = set()
        st = helper.tick(f, 1.2, AT_START)
        r.clock.t = 1.2
        fired = r._vertical_coord().try_dispatch_terrain_boost(
            1.2, st, Command(hold=True), cruise_aligned=True)
        self.assertTrue(fired)
        self.assertIn(('down', 'space'), [(e[0], e[1]) for e in edges])
        self.assertNotIn('explicit_descend_4s', r.task._patrol_action_unknown)
        self.assertNotIn('explicit_descend_4s', r.task._patrol_action_done)
        self.assertIsNotNone(r._vertical)
        self.assertIsNone(r._vertical['record'].get('action_id'))

        # Advance fake clock in 0.2s live-frame ticks until watchdog releases Space naturally
        import time
        token = r._vertical['token']
        deadline = r.flight.vertical_hold_snapshot(token).deadline
        while r._vertical is not None and r.clock.t < deadline + 0.05:
            r.clock.t = min(deadline + 0.05, r.clock.t + 0.2)
            st_step = helper.tick(f, r.clock.t, AT_START)
            r.act.hold(st_step.t)
            r._poll_vertical(st_step.t, st_step)
            time.sleep(0.01)
        if r._vertical is not None:
            for _ in range(50):
                snap = r.flight.vertical_hold_snapshot(token)
                if snap is not None and snap.status == 'ended':
                    break
                time.sleep(0.01)
            st_done = helper.tick(f, r.clock.t + 0.05, AT_START)
            r.clock.t = st_done.t
            r.act.hold(st_done.t)
            r._poll_vertical(st_done.t, st_done)
        self.assertIsNone(r._vertical)
        self.assertNotIn('explicit_descend_4s', r.task._patrol_action_done)
        self.assertNotIn('explicit_descend_4s', r.task._patrol_action_unknown)
        self.assertNotIn(r.brain.cursor, r.task._patrol_altitude_done)
        self.assertFalse(any(a.get('action_id') == 'explicit_descend_4s' for a in r.report.get('route_actions', ())))

    def test_offline_smooth_geometry_audit_detects_multi_smooth_and_ground_leg(self):
        # Order-independent multi-smooth detection on 40m leg
        for acts in (
            [{'kind': 'ascend', 'seconds': 5.0, 'mode': 'smooth'}, {'kind': 'descend', 'seconds': 1.0, 'mode': 'smooth'}],
            [{'kind': 'descend', 'seconds': 1.0, 'mode': 'smooth'}, {'kind': 'ascend', 'seconds': 5.0, 'mode': 'smooth'}],
        ):
            route = {
                'route_id': 'multi-smooth',
                'name': 'Multi Smooth',
                'waypoints': [
                    {'id': 'w0', 'x': 0.0, 'y': 0.0, 'actions': acts},
                    {'id': 'w1', 'x': 40.0 * U, 'y': 0.0},
                    {'id': 'w2', 'x': 120.0 * U, 'y': 0.0},
                ],
            }
            codes = {f.code for f in audit_route_smooth_geometry(route, map_id='test', units=U)}
            self.assertIn('multi_smooth_actions', codes)
            self.assertIn('short_leg_before_arc', codes)

        # Ground-arrival next leg must be flagged even when leg is 200m long
        ground_route = {
            'route_id': 'ground-leg',
            'name': 'Ground Leg',
            'waypoints': [
                {'id': 'w0', 'x': 0.0, 'y': 0.0, 'altitude_seconds': 2.0, 'altitude_mode': 'smooth'},
                {'id': 'w1', 'x': 200.0 * U, 'y': 0.0, 'ground_arrival': True},
            ],
        }
        codes = {f.code for f in audit_route_smooth_geometry(ground_route, map_id='test', units=U)}
        self.assertIn('smooth_before_ground_leg', codes)

    def test_offline_smooth_geometry_audit_detects_infeasible_legs_without_mutating_route(self):
        route = {
            'route_id': 'test-geom',
            'name': 'Geometry Audit Test',
            'waypoints': [
                {'id': 'w0', 'x': 0.0, 'y': 0.0, 'altitude_seconds': 5.0, 'altitude_mode': 'smooth'},
                {'id': 'w1', 'x': 30.0 * U, 'y': 0.0},  # 30m leg < 5*8 + 18 = 58m before 120deg sharp corner
                {'id': 'w2', 'x': 0.0, 'y': 50.0 * U, 'altitude_seconds': -2.0, 'altitude_mode': 'smooth'},
            ],
        }
        snapshot = copy.deepcopy(route)
        findings = audit_route_smooth_geometry(route, map_id='test', units=U)
        self.assertEqual(route, snapshot)  # Strictly read-only
        codes = {f.code for f in findings}
        self.assertIn('short_leg_before_stop', codes)
        self.assertIn('final_wp_smooth', codes)

    def test_offline_audit_runs_cleanly_on_v79_41_route_baseline(self):
        routes_path = (
            pathlib.Path(__file__).resolve().parents[2]
            / 'data' / 'special_kibo_outputs' / 'patrol_routes.json'
        )
        if not routes_path.exists():
            self.skipTest('patrol_routes.json not present in test workspace')
        summary = audit_patrol_routes_file(routes_path)
        self.assertGreaterEqual(summary['total_routes'], 41)
        self.assertGreater(summary['finding_count'], 0)
        self.assertTrue(all('recommendation' in f for f in summary['findings']))


if __name__ == '__main__':
    unittest.main()
