"""延迟升降在原航段缺帧、刹停和重新取证时的输入回执。"""
from dataclasses import replace
import unittest
from unittest.mock import Mock

from src.autopilot.brain import Command
from src.map.patrol_recovery import FailureCode
from src.map.wasd_navigation import SmoothAltitudeInterrupted
from tests import test_v78_deferred_smooth as samples


class DeferredAltitudeRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.fixture = samples.DeferredSmoothTests()
        self.f, self.r, self.edges = self.fixture.rig()
        self.addCleanup(self.fixture.doCleanups)
        self.r.experiment_selection = {'deferred_altitude_recovery': 'same_leg_once'}
        self.r._continuous_turn = True
        self.r.auto_report['stats']['guard_releases'] = 0
        self.r.brain.phase = 'pivot'
        self.r.brain._leg_start[self.r.brain.cursor] = samples.W1
        self.position = tuple(a + .15*(b-a) for a, b in zip(samples.W1, samples.W2))
        self.r.clock.sleep = lambda dt: setattr(self.r.clock, 't', self.r.clock.t + dt)
        def loop(time_out=0., **kwargs):
            self.r.clock.sleep(time_out + .01)
            yield None
        self.r.task.loop = loop
        self.r.est.on_brake = Mock()
        self.r.brake_seconds = .12

    def state(self, t, *, stopped=True):
        st = self.fixture.tick(self.f, t, self.position)
        if stopped:
            st = replace(st, velocity=(0., 0.), speed=0., hold_seconds=0.)
        self.r.est.state.return_value = st
        return st

    def miss_frame(self):
        r = self.r
        st = self.state(1.)
        # 释放后的状态跟随假执行器回执，不沿用释放前的 W。
        r.est.state.side_effect = lambda now: replace(st, t=now, holding=r.act.holding)
        r._release(1., 'frame_miss')
        r.est.state.side_effect = None

    def confirm_stopped(self, offset=0.):
        r = self.r
        r.brain._yaw_burst = r.brain.STATIONARY_ALIGN_BURST_DEGREES
        r.brain._align_turn_dir = -1.
        self.miss_frame()
        original_leg = r.brain.leg()
        for t in (1.10, 1.22, 1.34, 1.46):
            st = self.state(t)
            direction = (st.arrow_heading + offset) % 360.
            st = replace(st, camera_yaw=direction, arrow_heading=direction)
            r._tick_arrow = replace(r._tick_arrow, heading=direction)
            self.f.fix(t-.01, xy=self.position)
            cmd = r._safety(t, st, r._decide(t, st))
            self.assertFalse(cmd.hold or cmd.yaw_pixels or cmd.request)
        self.assertEqual(r.brain.phase, 'align')
        self.assertEqual(r.brain._yaw_burst, 0.)
        self.assertIsNone(r.brain._align_turn_dir)
        self.assertTrue(r.brain._retry_used)
        self.assertEqual(r.brain.leg(), original_leg)
        self.assertEqual([edge[:2] for edge in self.edges], [('down', 'w'), ('up', 'w')])

    def test_after_full_yaw_budget_and_large_measured_error_recomputes_stationary_turn(self):
        r = self.r
        self.confirm_stopped(offset=60.)
        st = self.state(1.55)
        direction = (st.camera_yaw + 60.) % 360.
        st = replace(st, camera_yaw=direction, arrow_heading=direction)
        r._tick_arrow = replace(r._tick_arrow, heading=direction)
        cmd = r._safety(st.t, st, r._decide(st.t, st))
        self.assertEqual(cmd.yaw_pixels, r.bcfg.align_max_pixels)
        self.assertFalse(cmd.hold or cmd.request)
        r._actuate(st.t, st, cmd)
        self.assertEqual(r.brain.phase, 'align')
        self.assertEqual([edge[:2] for edge in self.edges], [('down', 'w'), ('up', 'w')])

    def test_frame_miss_reconfirms_in_place_then_dispatches_once_in_cruise(self):
        r = self.r
        self.confirm_stopped()
        # 从 ALIGN 走原导航起步和派发门，无重新传送或重复起飞。
        for t in (1.55, 1.8, 1.95, 2.1, 2.4, 2.6, 2.8):
            st = self.state(t, stopped=not r.act.holding)
            if r.act.holding:
                st = replace(st, hold_seconds=t-self.edges[-1][2])
            self.f.fix(t-.01, xy=self.position)
            cmd = r._safety(t, st, r._decide(t, st))
            r._actuate(t, st, cmd)
            if r._vertical:
                break
        self.assertEqual(r.brain.phase, 'cruise')
        self.assertEqual([edge[:2] for edge in self.edges],
                         [('down', 'w'), ('up', 'w'), ('down', 'w'), ('down', 'space')])
        with self.assertRaises(SmoothAltitudeInterrupted):
            r._release(t, 'frame_miss')
        self.assertEqual(r.report['altitude_actions'][0]['status'], 'interrupted')
        self.assertEqual(self.edges.count(('down', 'space', t)), 1)

    def test_stuck_keeps_brake_then_uses_stationary_evidence_without_anchor(self):
        r = self.r
        st = self.state(1., stopped=False)
        r.brain.interrupt(1., 'stuck')
        cmd = r.brain.tick(1., st, [])
        self.assertTrue(cmd.brake)
        r._actuate(1., st, r._safety(1., st, cmd))
        for t in (1.25, 1.35):
            st = self.state(t)
            cmd = r._safety(t, st, r.brain.tick(t, st, []))
            self.assertIsNone(cmd.request)
        self.assertTrue(r.brain._reconfirm['deferred_altitude'])
        self.assertEqual(r.act.stats['brakes'], 1)
        self.assertFalse(r.act.holding or r._vertical or r._vertical_queue)

    def assert_stopped_without_dispatch(self, action):
        with self.assertRaises(SmoothAltitudeInterrupted) as failure:
            action()
        self.assertFalse(failure.exception.dispatched)
        self.assertFalse(self.r._deferred_takeoff_climb or self.r._vertical or self.r.act.holding)
        self.assertFalse(any(edge[:2] == ('down', 'space') for edge in self.edges))

    def test_repeated_recovery_cannot_buy_another_window(self):
        self.miss_frame()
        self.assert_stopped_without_dispatch(
            lambda: self.r._vertical_coord().begin_stopped_recovery(1.1, self.state(1.1), 'stuck'))

    def test_missing_proof_expires_while_stationary(self):
        self.miss_frame()
        st = self.state(3.51)
        self.assert_stopped_without_dispatch(lambda: self.r._safety(st.t, st, self.r.brain.tick(st.t, st, [])))

    def test_turn_timeout_records_missing_position_for_the_undispatched_descent(self):
        self.r.experiment_selection = {'deferred_altitude_recovery': 'off'}
        self.r.brain._reconfirm = {'diagnostics': {'fix_count': 0, 'arrow_count': 7}}
        self.r.brain.phase = 'failed'
        st = self.state(3.51)
        cmd = Command(request='fail', route_failure=FailureCode.RECONFIRM_TIMEOUT)
        with self.assertRaises(SmoothAltitudeInterrupted) as failure:
            self.r._safety(st.t, st, cmd)
        self.assertFalse(failure.exception.dispatched)
        self.assertEqual(failure.exception.reason, 'deferred_pivot_position_missing')
        action, = self.r.report['altitude_actions']
        self.assertEqual((action['status'], action['interruption_reason']),
                         ('not_dispatched', 'deferred_pivot_position_missing'))

    def test_hard_cutoff_cannot_start_another_hold(self):
        self.miss_frame()
        st = self.state(10.01)
        self.assert_stopped_without_dispatch(lambda: self.r._safety(st.t, st, Command(hold=True)))

    def test_same_cursor_with_changed_leg_is_rejected(self):
        self.miss_frame()
        st = self.state(1.1)
        self.r.brain._leg_start[self.r.brain.cursor] = (1., 1.)
        self.assert_stopped_without_dispatch(lambda: self.r._safety(st.t, st, Command()))

    def test_off_keeps_stuck_stop_policy(self):
        r = self.r
        r.experiment_selection = {'deferred_altitude_recovery': 'off'}
        r.brain.interrupt(1., 'stuck')
        st = self.state(1., stopped=False)
        self.assert_stopped_without_dispatch(lambda: r._safety(st.t, st, r.brain.tick(st.t, st, [])))


if __name__ == '__main__':
    unittest.main()
