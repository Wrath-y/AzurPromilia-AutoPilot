"""巡航自动补升的候选、真实派发和配对回执只记各自的事实。"""
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

from src.autopilot.brain import Command
from src.autopilot.terrain_altitude import TerrainAltitudeLoop, vertical_delta_m
from src.map.wasd_navigation import SmoothAltitudeInterrupted
from tests import test_v78_deferred_smooth as samples


class TerrainBoostReceiptTests(unittest.TestCase):
    def setUp(self):
        self.fixture = samples.DeferredSmoothTests()
        self.f, self.r, self.edges = self.fixture.rig()
        self.addCleanup(self.fixture.doCleanups)
        self.terrain = TerrainAltitudeLoop(None, None)
        self.terrain.enabled = True
        self.terrain.est_z = 157.6
        self.terrain.ground_z = Mock(return_value=155.9)
        self.r._terrain_alt = self.terrain
        self.r._deferred_takeoff_climb = None
        self.r.task.log_info = Mock()

    def run_gate(self):
        st = self.fixture.tick(self.f, 1.2, samples.AT_START)
        return self.r._vertical_coord().try_dispatch_terrain_boost(
            st.t, st, Command(hold=True), cruise_aligned=True)

    def test_denied_candidate_records_no_dispatch_and_keeps_original_cooldown(self):
        with patch.object(self.r, '_room', return_value=False):
            self.assertFalse(self.run_gate())
        summary = self.r.auto_report['terrain_altitude_loop']
        self.assertEqual((summary['boost_candidates'], summary['boosts_dispatched']), (1, 0))
        self.assertEqual(summary['events'][-1]['status'], 'candidate')
        self.assertIsNone(self.terrain.check_cruise_clearance(4., samples.AT_START, 0.))
        self.assertFalse(self.r.report.get('altitude_actions'))
        self.assertFalse(any(e[:2] == ('down', 'space') for e in self.edges))

    def test_confirmed_interruption_updates_partial_model_height_once_without_completing_waypoint(self):
        self.assertTrue(self.run_gate())
        record = self.r.report['altitude_actions'][0]
        self.assertEqual(record['source'], 'terrain_boost')
        self.assertNotIn('到点', record['mode_reason'])
        self.assertAlmostEqual(record['clearance_m'], 1.7)
        self.assertEqual(record['ahead_ground_z'], 155.9)
        self.assertEqual(self.r.auto_report['terrain_altitude_loop']['boosts_dispatched'], 1)
        self.r.clock.t += 2.484
        for _ in range(2):
            self.r._abort_vertical('arrow_conflict')
        self.assertAlmostEqual(record['actual_hold_seconds'], 2.484)
        self.assertEqual((record['status'], record['height_update']), ('interrupted', 'paired_hold'))
        expected = 157.6 + vertical_delta_m(2.484, 'smooth')
        self.assertAlmostEqual(self.terrain.est_z, expected)
        self.assertEqual(self.r.auto_report['terrain_altitude_loop']['est_z'], round(expected, 1))
        self.assertEqual(self.r.task._patrol_altitude_done, set())
        self.assertEqual(self.r.task._patrol_action_done, set())
        self.assertEqual([e[:2] for e in self.edges if e[0] == 'down'], [('down', 'w'), ('down', 'space')])

    def assert_unknown_after(self, change):
        self.assertTrue(self.run_gate())
        self.r.clock.t += 1.3
        snapshot = self.r.flight.vertical_hold_snapshot
        def altered(token=None):
            receipt = snapshot(token)
            return change(receipt) if receipt and receipt.status == 'ended' else receipt
        with patch.object(self.r.flight, 'vertical_hold_snapshot', side_effect=altered):
            self.r._abort_vertical('arrow_conflict')
        record = self.r.report['altitude_actions'][0]
        self.assertEqual(record['height_update'], 'unconfirmed')
        self.assertIsNone(record['actual_hold_seconds'])
        self.assertFalse(record['release_confirmed'])
        self.assertIsNone(self.r.auto_report['terrain_altitude_loop']['est_z'])
        self.assertIsNone(self.terrain.live_est_z(self.r.clock.t))
        self.assertEqual(self.r.task._patrol_altitude_done, set())

    def test_unconfirmed_release_carries_unknown_height(self):
        self.assert_unknown_after(lambda receipt: replace(receipt, release_confirmed=False))

    def test_obstructed_motion_keeps_key_receipt_but_invalidates_height(self):
        self.assertTrue(self.run_gate())
        self.r.clock.t += .578
        with self.assertRaises(SmoothAltitudeInterrupted) as stopped:
            self.r._vertical_failure('vertical_stuck')
        self.assertEqual(stopped.exception.reason, 'vertical_stuck')
        record = self.r.report['altitude_actions'][0]
        self.assertTrue(record['release_confirmed'])
        self.assertAlmostEqual(record['actual_hold_seconds'], .578)
        self.assertEqual(record['height_update'], 'unconfirmed')
        self.assertIsNone(self.r.auto_report['terrain_altitude_loop']['est_z'])
        self.assertEqual(self.r.auto_report['stats']['stuck'], 1)
        self.assertFalse(self.r.task._patrol_altitude_done)

    def test_different_epoch_cannot_credit_another_hold(self):
        self.assert_unknown_after(lambda receipt: replace(receipt, direction_epoch=receipt.direction_epoch + 1))


if __name__ == '__main__':
    unittest.main()
