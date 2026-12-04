import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from src.autopilot.aa_runner import AAPatrolRunner, SmoothAltitudeInterrupted
from src.autopilot.brain import CRUISE, Command


class _FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def perf_counter(self):
        return self.now

    def monotonic(self):
        return self.now


class TestV81SmoothFrameMiss(unittest.TestCase):
    def _make_runner(self, *, active=True, last_frame_age=0.07, path_block=None):
        r = object.__new__(AAPatrolRunner)
        r.clock = _FakeClock(100.0)
        r.units = 1.0
        r.brain = SimpleNamespace(phase=CRUISE, cursor=5)
        r.act = SimpleNamespace(
            holding=True,
            cancelled=lambda: False,
            stats={'holds': 15},
            release=Mock(),
        )
        r.guard = SimpleNamespace(verdict=lambda: SimpleNamespace(stamp=99.95))
        r._vertical_screen_guard = lambda: True
        r._vertical_path_block = Mock(return_value=path_block)
        r._straight_tick = lambda now, st: Command(hold=True, yaw_pixels=0, reason='straight')
        r._control_frame_stamp = None
        r._frame_stamp = 100.0 - last_frame_age
        r._tick_arrow = None
        r._blind = None
        r._vertical_queue = []
        r._deferred_passes = []
        r._vertical_interrupted = None
        r._vertical = {
            'token': 3,
            'epoch': 15,
            'cursor': 4,
            'seconds': -14.0,
            'pause': None,
            'last_arrow': (99.85, 46.5),
            'evidence_until': 101.10,
            'release_seen_at': None,
            'record': {'status': 'started', 'hold_receipt': {'direction_epoch': 15}},
        }
        receipt = SimpleNamespace(
            action_token=3,
            direction_epoch=15,
            status='active' if active else 'ended',
            down_confirmed=True,
            vertical_owned=active,
            release_confirmed=not active,
            reason='active' if active else 'deadline_expired',
            safety_reason=None,
            deadline=102.0 if active else 99.95,
            released_at=None if active else 99.95,
            held_seconds=2.0 if active else 14.0,
            late_seconds=0.0,
            post_guarded=True,
        )
        r.flight = SimpleNamespace(
            vertical_hold_snapshot=lambda token: receipt,
            VERTICAL_POST_SECONDS=1.5,
            _held_keys=set(),
            interruption_reason=None,
        )

        def fail(reason):
            raise SmoothAltitudeInterrupted(f'平滑升降：{reason}', reason=reason, dispatched=True, release_confirmed=True)

        r._vertical_failure = fail
        st = SimpleNamespace(
            holding=True,
            last_fix_at=99.9,
            position_sigma=1.8,
            arrow_sigma=2.0,
            arrow_captured_at=99.85,
            arrow_heading=46.5,
        )
        return r, st

    def test_single_transient_frame_miss_coasts_without_false_abort(self):
        r, st = self._make_runner(active=True, last_frame_age=0.07)
        old_until = r._vertical['evidence_until']
        cmd = r._poll_vertical(100.0, st)
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.reason, 'vertical_frame_miss_wait')
        self.assertTrue(cmd.continue_only)
        self.assertEqual(cmd.yaw_pixels, 0)
        self.assertEqual(r._vertical['evidence_until'], old_until)
        r._vertical_path_block.assert_called_once()
        # _actuate accepts vertical_frame_miss_wait cleanly without dispatching yaw/renew
        r._actuate(100.0, st, cmd)

    def test_sustained_frame_miss_past_fresh_window_still_aborts_frame_stale(self):
        r, st = self._make_runner(active=True, last_frame_age=0.90)
        with self.assertRaises(SmoothAltitudeInterrupted) as ctx:
            r._poll_vertical(100.0, st)
        self.assertEqual(ctx.exception.reason, 'frame_stale')

    def test_transient_frame_miss_still_enforces_path_block_safety(self):
        r, st = self._make_runner(active=True, last_frame_age=0.07, path_block='vertical_envelope')
        with self.assertRaises(SmoothAltitudeInterrupted) as ctx:
            r._poll_vertical(100.0, st)
        self.assertEqual(ctx.exception.reason, 'vertical_envelope')

    def test_post_release_transient_frame_miss_waits_for_fresh_frame(self):
        r, st = self._make_runner(active=False, last_frame_age=0.07)
        cmd = r._poll_vertical(100.0, st)
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.reason, 'vertical_frame_miss_wait')
        self.assertTrue(cmd.continue_only)

    def _make_fallback_runner(self, *, verdicts, held_seconds=1.0, keys_stuck=False):
        r = object.__new__(AAPatrolRunner)
        clock = _FakeClock(100.0)
        clock.sleep = lambda dt: setattr(clock, 'now', clock.now + dt)
        r.clock = clock
        r.units = 1.0
        r.brain = SimpleNamespace(phase=CRUISE, cursor=5)
        r.act = SimpleNamespace(
            holding=False,
            cancelled=lambda: False,
            stats={'holds': 15},
            release=Mock(),
        )
        verdict_iter = iter(verdicts)
        last_v = [verdicts[-1]]
        def _verdict():
            try:
                last_v[0] = next(verdict_iter)
            except StopIteration:
                pass
            return last_v[0]
        r.guard = SimpleNamespace(verdict=_verdict, lenient=lambda slack=0.6: False)
        r._check_context = Mock()
        r._collect = Mock()
        r._exit_brake = Mock()
        r._event = Mock()
        r._publish_deferred_passes = Mock()
        r._terrain_alt = None
        r._vertical_queue = []
        r._deferred_takeoff_climb = None
        r._vertical_interrupted = False
        r.pipeline = None
        r.route = [{'point_id': f'p{i}'} for i in range(6)]
        r.auto_report = {'route_id': 'r1', 'stats': {'actions': 0}}
        r.report = {'altitude_actions': []}
        r.task = SimpleNamespace(
            _patrol_altitude_done=set(),
            _patrol_action_done=set(),
            _patrol_action_unknown=set(),
            _patrol_world_guard=None,
            log_info=Mock(),
        )
        r.est = SimpleNamespace(state=lambda t: SimpleNamespace(position=(0.0, 0.0)))
        r.flight = SimpleNamespace(
            ascend_key='space',
            descend_key='ctrl',
            _held_keys={'space'} if keys_stuck else set(),
            interruption_reason=None,
            release_all=Mock(),
            reset_cancel=Mock(),
            hold=Mock(return_value=True),
        )
        return r

    def test_flight_guard_transient_jitter_recovers_within_half_second_and_finishes_in_place(self):
        v_stale = SimpleNamespace(fresh=False, screen='unknown', flight='airborne')
        v_ok = SimpleNamespace(fresh=True, screen='world', flight='airborne')
        r = self._make_fallback_runner(verdicts=[v_stale, v_stale, v_ok], held_seconds=1.0)
        rec = {'status': 'started'}
        r._fallback_vertical_to_stationary(
            index=4, seconds=2.5, reason='flight_guard', held_seconds=1.0,
            record=rec, allow_reset_cancel=True,
        )
        self.assertEqual(rec['status'], 'completed')
        self.assertEqual(rec['actual_mode'], 'stopped_fallback')
        self.assertEqual(rec['fallback_reason'], 'flight_guard')
        self.assertGreater(rec['stationary_compensation_seconds'], 0.0)
        r.flight.hold.assert_called_once()
        self.assertIn(4, r.task._patrol_altitude_done)
        self.assertFalse(r._vertical_interrupted)

    def test_flight_guard_real_menu_screen_still_hard_stops(self):
        v_menu = SimpleNamespace(fresh=True, screen='menu', flight='unknown')
        r = self._make_fallback_runner(verdicts=[v_menu], held_seconds=1.0)
        rec = {'status': 'started'}
        with self.assertRaises(SmoothAltitudeInterrupted) as ctx:
            r._fallback_vertical_to_stationary(
                index=4, seconds=2.5, reason='flight_guard', held_seconds=1.0,
                record=rec, allow_reset_cancel=True,
            )
        self.assertEqual(ctx.exception.reason, 'flight_guard')
        r.flight.hold.assert_not_called()
        self.assertTrue(r._vertical_interrupted)

    def test_flight_guard_timeout_without_recovery_still_hard_stops(self):
        v_stale = SimpleNamespace(fresh=False, screen='unknown', flight='unknown')
        r = self._make_fallback_runner(verdicts=[v_stale], held_seconds=1.0)
        rec = {'status': 'started'}
        with self.assertRaises(SmoothAltitudeInterrupted) as ctx:
            r._fallback_vertical_to_stationary(
                index=4, seconds=2.5, reason='flight_guard', held_seconds=1.0,
                record=rec, allow_reset_cancel=True,
            )
        self.assertEqual(ctx.exception.reason, 'flight_guard')
        r.flight.hold.assert_not_called()
        self.assertTrue(r._vertical_interrupted)

    def test_unreleased_key_red_line_never_falls_back_to_stationary(self):
        v_ok = SimpleNamespace(fresh=True, screen='world', flight='airborne')
        r = self._make_fallback_runner(verdicts=[v_ok], held_seconds=1.0, keys_stuck=True)
        with self.assertRaises(SmoothAltitudeInterrupted) as ctx:
            r._fallback_vertical_to_stationary(
                index=4, seconds=2.5, reason='vertical_stopping_room', held_seconds=1.0,
            )
        self.assertFalse(ctx.exception.release_confirmed)
        r.flight.hold.assert_not_called()
        self.assertTrue(r._vertical_interrupted)

    def test_rejoin_denied_no_progress_skips_skippable_waypoint_instead_of_aborting(self):
        from unittest.mock import patch
        from src.autopilot.brain import Brain, BrainConfig, GuidanceConfig, Waypoint
        from src.map.input_timeline import ReplayDenied

        r = self._make_fallback_runner(verdicts=[SimpleNamespace(fresh=True, screen='world', flight='airborne')])
        wps = [
            Waypoint(0.0, 0.0, 10.0, point_id='w0'),
            Waypoint(50.0, 0.0, 10.0, point_id='w1', must_reach=False, final=False),
            Waypoint(100.0, 0.0, 10.0, point_id='w2', must_reach=True, final=True),
        ]
        r.brain = Brain(wps, BrainConfig(allow_skip=True, max_stalls_per_point=2), GuidanceConfig(units=1.0), start_cursor=1, now=100.0)
        r.route = [{'point_id': w.point_id, 'name': w.point_id} for w in wps]
        r.auto_report = {'route_id': 'r1', 'stats': {'actions': 0, 'skips': 0}}
        r._rejoin_pending = (SimpleNamespace(), 'stuck', 100.0)
        with patch('src.autopilot.aa_rejoin.perform', side_effect=ReplayDenied('输入轨回放：原航段尚未取得足够实测进展，不反复停车接回')):
            r._request(Command(request='stopped_rejoin', reason='stuck'))
        self.assertEqual(r.brain.cursor, 2)
        self.assertEqual(r.auto_report['stats']['skips'], 1)
        self.assertTrue(any(p.get('kind') == 'skipped' and p.get('point_id') == 'w1' for p in r.brain.passed))

    def test_rejoin_denied_no_progress_still_raises_on_final_waypoint(self):
        from unittest.mock import patch
        from src.autopilot.brain import Brain, BrainConfig, GuidanceConfig, Waypoint
        from src.map.input_timeline import ReplayDenied

        r = self._make_fallback_runner(verdicts=[SimpleNamespace(fresh=True, screen='world', flight='airborne')])
        wps = [
            Waypoint(0.0, 0.0, 10.0, point_id='w0'),
            Waypoint(100.0, 0.0, 10.0, point_id='w1', must_reach=True, final=True),
        ]
        r.brain = Brain(wps, BrainConfig(allow_skip=True, max_stalls_per_point=2), GuidanceConfig(units=1.0), start_cursor=1, now=100.0)
        r.route = [{'point_id': w.point_id, 'name': w.point_id} for w in wps]
        r.auto_report = {'route_id': 'r1', 'stats': {'actions': 0, 'skips': 0}}
        r._rejoin_pending = (SimpleNamespace(), 'stuck', 100.0)
        with patch('src.autopilot.aa_rejoin.perform', side_effect=ReplayDenied('输入轨回放：原航段尚未取得足够实测进展，不反复停车接回')):
            with self.assertRaises(ReplayDenied):
                r._request(Command(request='stopped_rejoin', reason='stuck'))
        self.assertEqual(r.brain.cursor, 1)


if __name__ == '__main__':
    unittest.main()
