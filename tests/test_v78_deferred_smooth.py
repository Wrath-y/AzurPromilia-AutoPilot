"""新芽003弯后升降：原日志的两拍状态与其后明确标记的飞行替身。"""
from dataclasses import replace
from types import SimpleNamespace
import math
import unittest
from unittest.mock import Mock, patch

from src.autopilot.aa_brain import AABrain
from src.autopilot.brain import BrainConfig, Command, Waypoint
from src.autopilot.geometry import bearing, unit
from src.autopilot.guidance import GuidanceConfig
from src.map.wasd_navigation import NavigationError
from tests import test_aa_continuity as nav

# 用户实飞 ad8b9067.../route_qs-sv-003_1/trace.jsonl：第1行、453/463行。
U = 3.2768
NOMINAL = 32.666025984
CLIMB = 8.98
W1 = (-1231.7, 1151.9)
W2 = (-866.4, 1017.5)
AT_START = (-1185.599381444942, 1160.2663255506584)
NEXT_TICK = (-1182.6230583320319, 1159.4262187219604)
NEXT_T = 1. + (251730.4486453 - 251730.3528528)


class DeferredSmoothTests(unittest.TestCase):
    def rig(self, *, signed_seconds=CLIMB):
        f = nav.AAContinuityTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        r = f.runner
        r.units, r.speed = U, NOMINAL
        r.bcfg, r.gcfg = BrainConfig(units=U, cruise_speed=NOMINAL), GuidanceConfig(units=U)
        points = ((-1219.1, 824.4), (-1306.9769925798782, 982.4397647203941), W1, W2,
                  (-1092.9525443639864, 844.6490610785959), (-1209.2, 562.7))
        waypoints = [Waypoint(x, y, 12.*U, point_id=f'wp{i}', has_action=i in (2, 3), final=i == 5)
                     for i, (x, y) in enumerate(points)]
        r.brain = AABrain(waypoints, r.bcfg, r.gcfg, start_cursor=3, now=0.)
        r.brain.phase = 'cruise'
        r.route = [dict(point_id=p.point_id, x=p.x, y=p.y, altitude_seconds=s,
                        altitude_mode='smooth' if s else None)
                   for p, s in zip(waypoints, (0., 0., signed_seconds, -4., 0., 0.))]
        r._deferred_takeoff_climb = dict(index=2, seconds=signed_seconds, corner=True)
        r._vertical_interrupted = False
        r.task._patrol_action_done = set()
        r.task._patrol_action_unknown = set()
        def _fake_loop(time_out=0.0, **kw):
            end = r.clock.t + float(time_out or 0.0)
            while r.clock.t < end:
                r.clock.t = min(end, r.clock.t + 0.1)
                yield None
        r.task.loop = _fake_loop
        r.route[2]['_single_vertical_action'] = '003-w1-vertical'
        edges = f.adapter_ticks(lambda *_: None)
        # 原生控制器的看门狗同样执行，只把线程节奏替换为可重现的单步。
        r.flight._watcher = Mock()
        r._event = Mock()
        r.est.state = Mock()
        r.guard.update(0., 'world', 'airborne')
        self.assertTrue(r.act.hold(0.))
        r.est.on_hold(True, 0.)
        return f, r, edges

    def tick(self, f, t, position, *, original=False, first=False):
        r = f.runner
        heading = bearing(W2[0] - position[0], W2[1] - position[1])
        speed = 7.64 * U  # 起始两帧之后用实测中位数作替身，不冒充本次后续实测。
        ux, uy = unit(heading)
        if original:
            vx, vy = ((31.524151258553626, -7.024167965457621) if first
                      else (31.026748239542346, -8.882553501051198))
            speed = math.hypot(vx, vy)
            stamp_age = .0558945 if first else .0716910
            arrow = 343.8946228027344 if first else 342.82098388671875
            camera = 323.8085567750878 if first else 316.35038727693563
            character = 338.6108005123386 if first else 333.281087932741
            sigma = 1.853849286314658 if first else 1.8659280108165779
            fix_at = 1. + (251730.1369641 - 251730.3528528)
        else:
            vx, vy = ux*speed, uy*speed
            stamp_age, arrow, camera, character, sigma = .01, heading, heading, heading, 2.
            fix_at = t - .02
        st = f.sample(t, position=position, speed=speed, velocity=(vx,vy), position_sigma=sigma,
            last_fix_at=fix_at, steady=True, hold_seconds=t, holding=r.act.holding, arrow_heading=arrow,
            camera_yaw=camera, character_heading=character, turn_rate=90., pixels_per_degree=13.67627807671458,
            speed_gain=.9978886256515359)
        r._control_frame_stamp = t - stamp_age
        st = replace(st, arrow_captured_at=r._control_frame_stamp)
        r.est.state.return_value = st
        return st

    @staticmethod
    def watch(r):
        with patch.object(r.flight, '_done', SimpleNamespace(wait=Mock(side_effect=(False, True)))):
            r.flight._watch_input()

    def start(self, *, signed_seconds=CLIMB):
        f, r, edges = self.rig(signed_seconds=signed_seconds)
        st = self.tick(f, 1., AT_START, original=True, first=True)
        cmd = Command(hold=True, yaw_pixels=102)
        self.assertTrue(r._corner_smooth_room(2, signed_seconds, from_pos=AT_START))
        self.assertFalse(r._room(st, 3, abs(signed_seconds)+.35), '旧全工期余量在入段已否决')
        r._actuate(st.t, st, r._safety(st.t, st, cmd))
        key = 'space' if signed_seconds > 0 else 'ctrl'
        self.assertEqual([row[:2] for row in edges], [('down', 'w'), ('down', key)])
        self.assertEqual(r.report['altitude_actions'][0]['status'], 'started')
        self.assertFalse(r.task._patrol_altitude_done)
        return f, r, edges, key

    def test_original_start_and_next_tick_then_bounded_paired_completion(self):
        for seconds in (CLIMB, -CLIMB):
            with self.subTest(seconds=seconds):
                f, r, edges, key = self.start(signed_seconds=seconds)
                st = self.tick(f, NEXT_T, NEXT_TICK, original=True)
                self.assertFalse(r._room(st, 3, abs(seconds)-.12+.35), '旧续行下一帧会否决')
                r._poll_vertical(st.t, st)
                cmd = Command(hold=True, continue_only=True)
                r._actuate(st.t, st, r._safety(st.t, st, cmd))
                self.assertEqual(r.flight._held_keys, {'w', key})
                deadline = r.flight.vertical_hold_snapshot().deadline
                theta = bearing(W2[0]-NEXT_TICK[0], W2[1]-NEXT_TICK[1])
                ux, uy = unit(theta)
                for t in [*map(lambda i: 1.+i*.1, range(2, 90)), 1.+CLIMB+.001, 1.+CLIMB+.05, 1.+CLIMB+.1]:
                    horiz = (t-NEXT_T) * U * (7.64 if seconds > 0 else 6.70)
                    st = self.tick(f, t, (NEXT_TICK[0]+ux*horiz, NEXT_TICK[1]+uy*horiz))
                    r._renew_vertical_evidence(t, st)
                    self.watch(r)
                    r._poll_vertical(t, st)
                    if not r._vertical:
                        break
                    with patch.object(r, '_room', wraps=r._room) as room:
                        r._actuate(t, st, r._safety(t, st, Command(hold=True, continue_only=True)))
                        if r._vertical['release_seen_at'] is not None:
                            room.assert_not_called()  # 已确认 up 的尾段不再申请升降移动余量。
                record = r.report['altitude_actions'][0]
                self.assertEqual(record['status'], 'completed')
                self.assertEqual(record['hold_receipt']['deadline'], deadline)
                self.assertEqual([row[:2] for row in edges], [('down','w'), ('down',key), ('up',key)])
                self.assertAlmostEqual(edges[-1][2]-edges[1][2], abs(seconds), delta=.01)
                self.assertTrue(r.act.holding)
                self.assertEqual(r.task._patrol_altitude_done, {2})

    def test_real_stopping_boundary_releases_both_and_finishes_in_place(self):
        f, r, edges, key = self.start()
        st = self.tick(f, 1.12, (W2[0]-14.*U, W2[1]))
        old = r._vertical['evidence_until']
        self.assertFalse(r._renew_vertical_evidence(st.t, st))
        self.assertEqual(r._vertical['evidence_until'], old)
        safe_cmd = r._safety(st.t, st, Command(hold=True, continue_only=True))
        self.assertFalse(safe_cmd.hold)
        self.assertEqual(set(r.flight._held_keys), set())
        record = r.report['altitude_actions'][0]
        self.assertEqual(record['status'], 'completed')
        self.assertEqual(record['actual_mode'], 'stopped_fallback')
        self.assertEqual(record['fallback_reason'], 'vertical_stopping_room')
        self.assertTrue(record['release_confirmed'])
        self.assertLess(record['smooth_held_seconds'], CLIMB)
        self.assertGreater(abs(record['stationary_compensation_seconds']), 0.0)
        self.assertIn(2, r.task._patrol_altitude_done)
        self.assertEqual(r.task._patrol_action_unknown, set())
        self.assertIn('003-w1-vertical', r.task._patrol_action_done)

    def test_same_source_or_expired_lease_cannot_renew_even_with_fresh_world(self):
        f, r, edges, key = self.start()
        action = r._vertical
        old = action['evidence_until']
        old_state = r.est.state.return_value
        self.assertFalse(r._renew_vertical_evidence(1.05, old_state))
        self.assertEqual(action['evidence_until'], old)
        st = self.tick(f, old+.01, NEXT_TICK)
        self.assertFalse(r._renew_vertical_evidence(st.t, st))
        self.watch(r)
        self.assertFalse(r.act.holding)
        self.assertTrue(r.act.cancelled())
        self.assertEqual(r.flight.vertical_hold_snapshot(action['token']).safety_reason, 'active_guard_denied')
        with self.assertRaisesRegex(NavigationError, '时限已到'):
            r._poll_vertical(st.t, st)
        self.assertEqual(r.report['altitude_actions'][0]['interruption_reason'], 'evidence_deadline')
        self.assertEqual([row[:2] for row in edges if row[0]=='down'], [('down','w'), ('down',key)])

    def test_corner_arrival_is_pending_not_passed_or_stopped_climb(self):
        f, r, edges = self.rig()
        r.flight.release_all()
        r.est.on_hold(False, .6)
        r._deferred_takeoff_climb = None
        r.brain.cursor = 2
        r.brain._set('stopped', .6)
        r.brain._stopped_at = .6
        r._vertical_fallback = (2, 'not_straight')
        r.route[2].update(_actions_version=1, actions=[
            dict(id='003-w1-vertical', kind='ascend', seconds=CLIMB, mode='smooth')])
        f.fix(.73, xy=W1)
        f.fix(.97, xy=W1)
        st = f.sample(1., position=W1, holding=False, speed=0., velocity=(0.,0.))
        r.est.state.return_value = st
        cmd = r._decide(st.t, st)
        self.assertEqual(cmd.request, 'action')
        self.assertEqual([p['cursor'] for p in r._deferred_passes], [2])
        self.assertFalse(r.brain.passed)
        self.assertIn('waypoint_position_verified', [e['event'] for e in r.brain.events])
        r._halt = r._resume = Mock()
        r._begin_altitude_resume_diagnostics = r._note_altitude_resume = Mock()
        r.task.log_info = Mock()
        r.task._patrol_waypoint_altitude = Mock(side_effect=AssertionError('不得改成原地补升'))
        with patch.object(r, '_corner_smooth_room', return_value=False):
            r._action()
        self.assertEqual((r.brain.cursor, r._deferred_takeoff_climb['index']), (3, 2))
        self.assertFalse(r.task._patrol_altitude_done or r.task._patrol_action_done)
        self.assertEqual([row[:2] for row in edges], [('down','w'), ('up','w')])

    def test_expired_deferred_action_is_reported_without_pressing_auxiliary(self):
        f, r, edges = self.rig()
        st = self.tick(f, 1., (W2[0]-14.*U,W2[1]))
        cmd = Command(hold=True)
        r._actuate(st.t, st, r._safety(st.t, st, cmd))
        self.assertIsNotNone(r._deferred_takeoff_climb)
        self.assertFalse(r.report.get('altitude_actions'))
        r.brain.phase = 'stopping'
        safe_cmd = r._safety(st.t, st, Command())
        self.assertFalse(safe_cmd.hold)
        self.assertIsNone(r._deferred_takeoff_climb)
        self.assertEqual(r.report['altitude_actions'][0]['status'], 'completed')
        self.assertEqual(r.report['altitude_actions'][0]['actual_mode'], 'stopped_fallback')
        self.assertEqual(r.report['altitude_actions'][0]['fallback_reason'], 'deferred_smooth_window_ended')
        self.assertIn(2, r.task._patrol_altitude_done)
        self.assertIn('003-w1-vertical', r.task._patrol_action_done)


if __name__ == '__main__':
    unittest.main()
