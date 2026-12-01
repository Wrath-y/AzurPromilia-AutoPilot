"""d547 的箭头拒识回归：只用 SimFlight，补采保持松键且不把静止角色当镜头确认。"""
from unittest.mock import patch
import unittest

from src.map.camera_navigation import NavAction, PositionFix
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError
from tools.camera_navigation_sim import fixture, short_route


TIMEOUT = 'W_follow_evidence_timeout'


class HeadingRecoveryResampleTests(unittest.TestCase):
    def stopped(self):
        runner, task, physics, clock = fixture(short_route((500., 0.)),
                                               config={'镜头弧线过点': True})
        self.addCleanup(task._flight.release_all)
        runner.cursor = 1
        runner.nav.last_fix = PositionFix(Point(0., 0.), clock.now, 'minimap', 8., .6)
        runner.nav.character_heading = 0.
        runner.nav.character_at = clock.now-2.
        runner.nav.camera_heading = 0.
        runner.nav.heading_phase = 'align'
        runner._recovery_reason = TIMEOUT
        runner._recovery_align = True
        return runner, task, physics, clock

    @staticmethod
    def window():
        return dict(started=None, deadline=None, attempts=0, captures=[])

    def test_only_follow_timeout_with_fresh_position_and_budget_can_retry(self):
        runner, _, _, clock = self.stopped()
        action = NavAction('reanchor', TIMEOUT)
        self.assertTrue(runner._can_retry_heading_locally(action))
        for other in (NavAction('recover', TIMEOUT), NavAction('reanchor', 'position_blind_budget')):
            self.assertFalse(runner._can_retry_heading_locally(other))
        runner._heading_recovery = {'pending': True}
        self.assertFalse(runner._can_retry_heading_locally(action))
        runner._heading_recovery = None
        runner._recoveries[1] = (runner.MAX_RECOVERIES_PER_LEG, 0.)
        self.assertFalse(runner._can_retry_heading_locally(action))
        runner._recoveries[1] = (0, runner.MAX_RECOVERY_SECONDS_PER_LEG)
        self.assertFalse(runner._can_retry_heading_locally(action))
        runner._recoveries.clear()
        runner.nav._distance_since_fix = 1e6
        self.assertFalse(runner._can_retry_heading_locally(action))
        runner.nav._distance_since_fix = 0.
        clock.sleep(.8)
        self.assertFalse(runner._can_retry_heading_locally(action))

    def test_recovered_stationary_arrow_is_not_follow_confirmation(self):
        runner, task, _, clock = self.stopped()
        window = self.window()
        self.assertTrue(runner._resample_recovery_heading(window, clock.now+8.))
        self.assertEqual(window['attempts'], 1)
        self.assertFalse(runner.nav.heading_confirmed)
        self.assertEqual(runner.nav.heading_phase, 'align')
        self.assertIsNone(task._flight.direction_held)
        self.assertFalse(task.map_events)
        self.assertFalse([e for e in task._flight.events if e['event'] in ('W_down', 'yaw', 'S_tap')])
        event = runner.camera_report['events'][-1]
        self.assertEqual(event['outcome'], 'fresh_character_restored')
        self.assertFalse(event['heading_confirmed'])

    def test_repeat_frames_consume_attempts_without_renewing_evidence(self):
        runner, task, _, clock = self.stopped()
        runner.reader.visible = lambda f: False
        task.repeat_frame = True
        window = self.window()
        character_at = runner.nav.character_at
        self.assertFalse(runner._resample_recovery_heading(window, clock.now+8.))
        self.assertEqual(window['attempts'], runner.HEADING_RESAMPLE_ATTEMPTS)
        self.assertEqual(len(window['captures']), 1)
        self.assertEqual(runner.nav.character_at, character_at)
        elapsed = clock.now
        self.assertFalse(runner._resample_recovery_heading(window, clock.now+8.))
        self.assertEqual(clock.now, elapsed, '同一次恢复不能另获三次补采')
        self.assertIsNone(task._flight.direction_held)

    def test_slow_observation_crosses_deadline_without_yaw_or_more_sampling(self):
        runner, task, _, clock = self.stopped()
        runner.reader.latency, runner.reader.clock = 1.6, clock
        window = self.window()
        self.assertFalse(runner._resample_recovery_heading(window, clock.now+8.))
        self.assertEqual(window['attempts'], 1)
        self.assertEqual(runner.camera_report['events'][-1]['outcome'], 'resample_deadline')
        self.assertFalse(task._flight._held_keys)
        self.assertFalse([e for e in task._flight.events if e['event'] in ('W_down', 'yaw')])

    def test_position_loss_stops_waiting_for_arrow(self):
        runner, task, _, clock = self.stopped()
        window = self.window()
        def sense(frame, stamp):
            runner.nav.last_fix = PositionFix(Point(0., 0.), clock.now-2., 'minimap', 8., .6)
        with patch.object(runner, '_sense', side_effect=sense):
            self.assertFalse(runner._resample_recovery_heading(window, clock.now+8.))
        self.assertEqual(window['attempts'], 1)
        self.assertEqual(runner.camera_report['events'][-1]['outcome'], 'position_lost')
        self.assertFalse(task.map_events)

    def test_guard_denial_propagates_without_new_input(self):
        runner, task, _, clock = self.stopped()
        task.guard_denied = True
        with self.assertRaisesRegex(NavigationError, '输入门拒绝'):
            runner._resample_recovery_heading(self.window(), clock.now+8.)
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task.map_events)

    def test_resample_requires_released_keys(self):
        runner, task, _, clock = self.stopped()
        runner._forward(Point(500., 0.))
        with self.assertRaisesRegex(NavigationError, '按键未释放'):
            runner._resample_recovery_heading(self.window(), clock.now+8.)

    def test_unavailable_samples_do_not_reset_blind_motion_budget(self):
        runner, _, _, clock = self.stopped()
        runner.nav._held_since_fix, runner.nav._distance_since_fix = 2., 20.
        before = runner.nav.blind_held, runner.nav.blind_distance
        with patch.object(runner, '_sense'):
            self.assertFalse(runner._resample_recovery_heading(self.window(), clock.now+8.))
        self.assertEqual((runner.nav.blind_held, runner.nav.blind_distance), before)

    def test_initial_rejection_recovers_locally_and_requires_future_W_follow(self):
        runner, task, _, clock = self.stopped()
        available_at = clock.now+.15
        runner.reader.visible = lambda frame: frame.stamp >= available_at
        with patch.object(runner, '_anchor', side_effect=AssertionError('不应开地图')):
            runner._recover_alignment(TIMEOUT)
        self.assertEqual(runner.nav.heading_phase, 'align')
        self.assertFalse(runner.nav.heading_confirmed)
        self.assertEqual(runner._recoveries[1][0], 1)
        self.assertTrue(any(e['event'] == 'local_recovery_aligned' for e in runner.camera_report['events']))
        self.assertFalse(task._flight._held_keys)
        self.assertFalse([e for e in task._flight.events if e['event'] == 'W_down'])

    def test_persistent_rejection_escalates_once_after_bounded_resample(self):
        runner, task, _, _ = self.stopped()
        runner.reader.visible = lambda frame: False
        with patch.object(runner, '_anchor') as anchor:
            runner._recover_alignment(TIMEOUT)
        anchor.assert_called_once_with(TIMEOUT)
        events = [e for e in runner.camera_report['events'] if e['event'] == 'heading_recovery_resample']
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['attempts'], runner.HEADING_RESAMPLE_ATTEMPTS)
        self.assertFalse(task._flight._held_keys)

    def test_run_recovers_transient_moving_arrow_loss_without_midroute_map(self):
        runner, task, _, _ = fixture(short_route((200., 0.)),
                                      config={'镜头弧线过点': True})
        self.addCleanup(task._flight.release_all)
        def visible(frame):
            recovered = any(e['event'] == 'local_recovery_start' for e in runner.camera_report['events'])
            return recovered or task._flight.direction_held != 'W'
        runner.reader.visible = visible
        # 单独模拟实机箭头拒识且位移方向不能独立确认的情况。
        with patch.object(runner.nav, '_observe_motion_bearing'):
            result = runner.run()
        self.assertEqual(result['status'], 'complete')
        recoveries = [e for e in runner.camera_report['events'] if e['event'] == 'local_recovery_start']
        anchors = [e for e in runner.camera_report['events'] if e['event'] == 'reanchor_requested']
        self.assertEqual(len(recoveries), 1)
        self.assertEqual(recoveries[0]['reason'], TIMEOUT)
        self.assertEqual([e['reason'] for e in anchors], ['route_end_confirmation'])
        self.assertEqual(len(task.map_events), 1)
        self.assertFalse(task._flight._held_keys)

    def test_intermediate_arrival_cannot_bypass_heading_retry(self):
        runner, task, physics, clock = fixture(short_route((50., 0.), (100., 0.)),
                                               config={'镜头弧线过点': True})
        self.addCleanup(task._flight.release_all)
        runner.cursor = 1
        physics.position = Point(45., 0.)
        runner.nav.estimate = physics.position
        runner.nav.last_fix = PositionFix(physics.position, clock.now, 'minimap', 8., .6)
        runner.nav.character_at = clock.now-2.
        runner.reader.visible = lambda frame: False
        with patch.object(runner, '_anchor') as anchor, patch.object(runner, '_finish_current_arrival') as finish:
            runner._recover_alignment(TIMEOUT)
        anchor.assert_called_once_with(TIMEOUT)
        finish.assert_not_called()
        self.assertTrue(runner._local_heading_pending)
        self.assertFalse(task._flight._held_keys)

    def test_restored_arrow_must_still_be_fresh_when_W_restarts(self):
        runner, task, _, clock = self.stopped()
        self.assertTrue(runner._resample_recovery_heading(self.window(), clock.now+8.))
        self.assertTrue(runner._local_heading_pending)
        clock.sleep(.8)  # 模拟重采后的detect/publish耗时。
        result = runner._forward(Point(500., 0.))
        self.assertEqual(result, TIMEOUT)
        self.assertFalse([e for e in task._flight.events if e['event'] == 'W_down'])
        self.assertTrue(runner._local_heading_pending)

    def test_resume_guard_cannot_expire_role_and_then_press_W(self):
        runner, task, _, clock = self.stopped()
        self.assertTrue(runner._resample_recovery_heading(self.window(), clock.now+8.))
        task.guard_latency = .8
        with self.assertRaisesRegex(NavigationError, '恢复证据已失鲜'):
            runner._forward(Point(500., 0.))
        self.assertFalse([e for e in task._flight.events if e['event'] == 'W_down'])
        self.assertTrue(runner._local_heading_pending)

    def test_fresh_resume_consumes_pending_but_still_requires_W_follow(self):
        runner, task, _, clock = self.stopped()
        self.assertTrue(runner._resample_recovery_heading(self.window(), clock.now+8.))
        runner._forward(Point(500., 0.))
        self.assertFalse(runner._local_heading_pending)
        self.assertEqual(runner.nav.heading_phase, 'following')
        self.assertFalse(runner.nav.heading_confirmed)
        self.assertEqual(task._flight.direction_held, 'W')

    def test_pending_heading_fault_survives_other_map_reason(self):
        runner, task, _, clock = self.stopped()
        self.assertTrue(runner._resample_recovery_heading(self.window(), clock.now+8.))
        task.map_heading_available = lambda label: '_verify' not in label
        with self.assertRaisesRegex(NavigationError, '箭头均不可用'):
            runner._anchor('route_end_confirmation')
        self.assertTrue(runner._local_heading_pending)
        self.assertFalse(task._flight._held_keys)

    def test_settle_anchor_retains_heading_fault_and_is_not_repeated(self):
        runner, _, _, _ = self.stopped()
        runner._coast_pending = True
        runner._stopped_at = runner.clock.now
        def anchor(reason):
            self.assertEqual(reason, TIMEOUT)
            runner.nav.reanchors += 1
        with patch.object(runner, '_sense'), patch.object(runner, '_anchor', side_effect=anchor) as called:
            runner._recover_alignment(TIMEOUT)
        called.assert_called_once_with(TIMEOUT)
        self.assertIsNone(runner._recovery_reason)
        self.assertFalse(runner._recovery_align)

    def test_settle_heading_anchor_still_requires_verified_bigmap_arrow(self):
        runner, task, _, _ = self.stopped()
        runner._coast_pending = True
        runner._stopped_at = runner.clock.now
        task.map_heading_available = lambda label: '_verify' not in label
        with patch.object(runner, '_sense'):
            with self.assertRaisesRegex(NavigationError, '箭头均不可用'):
                runner._recover_alignment(TIMEOUT)
        self.assertEqual(len(task.map_events), 1)
        self.assertFalse(task._flight._held_keys)


if __name__ == '__main__':
    unittest.main()
