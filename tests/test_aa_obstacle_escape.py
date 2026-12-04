"""普通 AA 重复卡住的离线脱困：真实接回、键盘回执和假世界，共用一个时钟。"""
from dataclasses import replace
import unittest
from unittest.mock import patch

from src.autopilot.aa_rejoin import perform, source_token
from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.arrow import ArrowReading
from src.autopilot.localizer import Fix
from src.autopilot.runner import AutopilotPatrolRunner
from src.autopilot.terrain_altitude import TerrainAltitudeLoop, vertical_delta_m
from src.map.input_timeline import ReplayDenied
from src.map.wasd_navigation import NavigationError
from tests.test_ordinary_rejoin import OrdinaryRig


class ObstacleEscapeTests(unittest.TestCase):
    def stopped_again(self):
        rig = OrdinaryRig(self)
        r = rig.r
        r.backend = 'sift'
        r._shadow = None
        r._terrain_alt = TerrainAltitudeLoop(None, None)
        terrain = r._terrain_alt
        terrain.enabled = True
        terrain.ceiling_z = 200.
        terrain.est_z = 100.
        terrain.field = dict(bounds=(0., -10., 170., 10.), rows=2, cols=2,
                             grid=[[60., 60.], [60., 60.]], ceiling_z=200.)
        rig.searches = []
        # 首次 stuck 正常停车接回，不能提前碰升降键。
        perform(r, rig.base, 'stuck', started_at=rig.now)
        first = r.auto_report['stopped_recovery']['attempts'][-1]
        self.assertEqual((first['state'], first['reason']), ('ready', 'stuck'))
        self.assertFalse(self.vertical_edges(rig))
        rig.advance(.1)
        r.guard.update(rig.now, 'world', 'airborne')
        self.assertTrue(r.act.hold(rig.now))
        r.est.on_hold(True, rig.now)
        r._rejoin_ready = None
        r._rejoin_sources = {}
        r.auto_report.update(timing={}, event_counts={}, events=[])
        r.auto_report['stats'].update(fixes=0, fixes_accepted=0, fixes_fused=0, fix_reasons={})
        r.report['calibration_strategy'] = dict(minimap_attempts=0, minimap_accepted=0)
        # 对应 d501e499 的第二段前飞：W 确实按住超过两秒，多张原生定位却仍聚在原处。
        # 假飞行世界原本会移动；每次时间推进后恢复碰撞位置，显式模拟受阻。
        stuck_xy = tuple(rig.xy)
        for _ in range(10):
            rig.advance(.21)
            rig.xy[:] = stuck_xy
            r.guard.update(rig.now, 'world', 'airborne')
            self.assertTrue(r.act.hold(rig.now))
            rig.seq += 1
            # 用假世界的静止真值推进滤波器；同帧元数据、原生 SIFT 与普通融合走生产入口。
            r.est.pos.advance(rig.now, (0., 0.), .25, 4.)
            r._rejoin_sources[rig.now] = (rig.seq, ArrowReading(rig.heading, sigma_deg=2.),
                                          rig.now, source_token(r))
            self.assertTrue(r._on_fix(Fix(stuck_xy, 1.5, rig.now, 22, accepted=True)))
        r.act.release()
        r.est.on_hold(False, rig.now)
        # 从真实 FlightController 的内存设备领取配对回执，再经过 runner 的事件入口。
        ended = [s for s in r.flight.drain_direction_motion() if s.key == 'W' and s.ended_at is not None]
        motion = ended[-1]
        self.assertGreaterEqual(motion.elapsed_after, 2.)
        row = dict(event='W_motion_receipt', at=rig.now, cursor=r.brain.cursor, clock='monotonic',
                   epoch=motion.epoch, pressed_at=motion.pressed_at, ended_at=motion.ended_at,
                   released_at=motion.released_at, release_confirmed=motion.release_confirmed,
                   elapsed_after=motion.elapsed_after, interruption_reason=motion.interruption_reason)
        with patch.object(AutopilotPatrolRunner, '_event'):
            AAPatrolRunner._event(r, row)
        r.est.observe_anchor(stuck_xy, .1, rig.now, source='sift')
        r.brain.phase = 'anchor'
        r.brain._stalls = 2
        return rig

    @staticmethod
    def vertical_edges(rig):
        return [(kind, key, t) for kind, key, t, _ in rig.edges if key in ('ctrl', 'space')]

    def attempt(self, rig, direction):
        with patch('src.autopilot.canopy_clearance.escape_direction',
                   side_effect=direction if callable(direction) else lambda _: direction) as classify:
            perform(rig.r, rig.r._rejoin_base, 'stuck', started_at=rig.now)
        return classify

    def test_each_opening_permits_one_paired_hold_then_reconfirms_the_same_leg(self):
        for direction, key in (('down', 'ctrl'), ('up', 'space')):
            with self.subTest(direction=direction):
                rig = self.stopped_again()
                r = rig.r
                report = r.auto_report['stopped_recovery']
                cursor, progress = r.brain.cursor, report['last_resume']
                self.assertGreaterEqual(self.attempt(rig, direction).call_count, 2)
                edges = self.vertical_edges(rig)
                self.assertEqual([(k, physical) for k, physical, _ in edges],
                                 [('down', key), ('up', key)])
                held = edges[1][2]-edges[0][2]
                self.assertAlmostEqual(held, .8, delta=.035)
                signed = held if direction == 'up' else -held
                self.assertAlmostEqual(r._terrain_alt.est_z, 100.+vertical_delta_m(signed, 'stop'))
                self.assertEqual(report['attempts'][-1]['state'], 'ready')
                escape = report['obstacle_escape']
                self.assertEqual((escape['state'], escape['direction']), ('reconfirmed', direction))
                self.assertGreater(escape['reconfirmed_frame'], escape['observations'][-1]['frame_seq'])
                self.assertTrue(escape['receipt']['release_confirmed'])
                self.assertFalse(rig.held or r.brain.passed or r.task._patrol_altitude_done)
                self.assertEqual(r.brain.cursor, cursor)
                self.assertEqual(report['last_resume'], progress)
                # 停车后的新实测位置仍在同一处。再次执行不能补同一竖直按键。
                base = replace(rig.base, stamp=rig.now, world_stamp=rig.now, xy=tuple(rig.xy),
                               token=source_token(r), frame_id=rig.seq, frame_seq=rig.seq)
                r._rejoin_base = base
                with self.assertRaises((ReplayDenied, NavigationError)):
                    self.attempt(rig, direction)
                self.assertEqual(self.vertical_edges(rig), edges)

    def test_insufficient_evidence_and_original_protection_do_not_send_an_escape_key(self):
        for case in ('off', 'recorded_route', 'moving', 'old_receipt', 'low_ceiling', 'missing_ceiling',
                     'low_ground_clearance', 'unclear', 'conflicting', 'menu', 'landed',
                     'stale_frame', 'global_deadline', 'cancelled'):
            with self.subTest(case=case):
                rig = self.stopped_again()
                r, terrain = rig.r, rig.r._terrain_alt
                direction = 'up' if case in ('low_ceiling', 'missing_ceiling') else 'down'
                if case == 'off':
                    r.experiment_selection['stopped_obstacle_clearance'] = 'off'
                elif case == 'recorded_route':
                    r.task._patrol_recorded_path = True
                elif case == 'moving':
                    observed = r._rejoin_observations
                    for i, point in enumerate(observed):
                        observed[i] = replace(point, xy=(point.xy[0]-2.*(len(observed)-1-i), point.xy[1]))
                elif case == 'old_receipt':
                    r._rejoin_forward_receipt = None
                elif case == 'low_ceiling':
                    terrain.est_z = terrain.ceiling_z-.1
                elif case == 'missing_ceiling':
                    # 无独立地图上限时 TerrainAltitudeLoop 的 9999 是占位值。
                    del terrain.field['ceiling_z']
                    terrain.ceiling_z = 9999.
                elif case == 'low_ground_clearance':
                    terrain.est_z = 60.1
                elif case == 'unclear':
                    direction = None
                elif case == 'conflicting':
                    votes = iter(('up', 'down'))
                    direction = lambda frame: next(votes, None)
                elif case == 'menu':
                    r.task._diagnostic_screen = lambda frame: 'map'
                elif case == 'landed':
                    r._flight_status = lambda frame: 'grounded'
                elif case == 'stale_frame':
                    captured = r._capture
                    def stale(now):
                        frame, stamp = captured(now)
                        rig.metadata[id(frame)].timestamp = stamp-1.
                        return frame, stamp-1.
                    r._capture = stale
                elif case == 'global_deadline':
                    r.task._patrol_deadline = rig.now+.7
                else:
                    r.flight._cancel.set()
                z_before = terrain.est_z
                with self.assertRaises((ReplayDenied, NavigationError)):
                    self.attempt(rig, direction)
                self.assertFalse(self.vertical_edges(rig))
                self.assertFalse(rig.held or r.brain.passed or r.task._patrol_altitude_done)
                self.assertEqual(terrain.est_z, z_before)

    def test_unknown_frame_requires_a_new_confirmed_pair_within_original_deadline(self):
        rig = self.stopped_again()
        start = rig.now
        rig.r.task._patrol_deadline = start+3.
        # fe5a 只保存了实际判向帧 3782（未知）。后续帧为模拟，定位、按键与截止走生产入口。
        votes = iter((None, 'down', None, 'down', 'down', 'down'))
        self.attempt(rig, lambda _: next(votes, None))
        escape = rig.r.auto_report['stopped_recovery']['obstacle_escape']
        seen = escape['observations']
        self.assertEqual([o['direction'] for o in seen],
                         [None, 'down', None, 'down', 'down', 'down'])
        self.assertGreaterEqual(seen[-1]['captured_at']-seen[3]['captured_at'], .20)
        down, up = self.vertical_edges(rig)
        self.assertEqual((down[0], down[1], up[0], up[1]), ('down', 'ctrl', 'up', 'ctrl'))
        self.assertGreaterEqual(down[2], seen[-1]['captured_at'])
        self.assertEqual(escape['state'], 'reconfirmed')
        self.assertEqual(escape['until'], start+3.)
        self.assertLess(rig.now, escape['until'])

    def test_unknown_never_cancels_conflict_or_purchases_more_frames_or_time(self):
        for name, votes, limit, expected in (
                ('conflict', ('down', None, 'up'), 3., 3),
                ('six_unknown', (None,)*6, 3., 6),
                ('late_confirmation', (None, 'down', 'down', 'down'), 1.8, 3)):
            with self.subTest(case=name):
                rig = self.stopped_again()
                start = rig.now
                rig.r.task._patrol_deadline = start+limit
                sequence = iter(votes)
                with self.assertRaises((ReplayDenied, NavigationError)):
                    self.attempt(rig, lambda _: next(sequence, None))
                escape = rig.r.auto_report['stopped_recovery']['obstacle_escape']
                self.assertEqual(escape['until'], start+limit)
                self.assertEqual(len(escape['observations']), expected)
                self.assertEqual(escape['state'], 'failed')
                self.assertIsNone(escape['receipt'])
                self.assertFalse(self.vertical_edges(rig))
                self.assertLess(rig.now, escape['until'])

    def test_release_without_a_new_source_frame_fails_at_original_deadline(self):
        rig = self.stopped_again()
        r = rig.r
        report = r.auto_report['stopped_recovery']
        previous = report['last_resume']
        r.task._patrol_deadline = rig.now+2.2
        capture = r._capture

        def frozen_after_key_up(now):
            frame, stamp = capture(now)
            ups = [t for kind, key, t in self.vertical_edges(rig) if kind == 'up']
            if ups:
                stamp = ups[-1]-.05
                rig.metadata[id(frame)].timestamp = stamp
            return frame, stamp

        r._capture = frozen_after_key_up
        with self.assertRaises((ReplayDenied, NavigationError)):
            self.attempt(rig, 'down')
        escape = report['obstacle_escape']
        self.assertEqual(escape['state'], 'failed')
        self.assertTrue(escape['receipt']['release_confirmed'])
        self.assertEqual(escape['until'], r.task._patrol_deadline)
        self.assertNotIn('reconfirmed_frame', escape)
        self.assertIsNone(r._rejoin_ready)
        self.assertEqual(report['last_resume'], previous)
        vertical = self.vertical_edges(rig)
        self.assertEqual([kind for kind, key, t in vertical], ['down', 'up'])
        self.assertFalse(any(kind == 'down' and t > vertical[-1][2] for kind, _, t, _ in rig.edges))

    def test_focus_loss_during_hold_releases_and_never_attempts_alternate_direction(self):
        rig = self.stopped_again()
        advance = rig.advance
        def lose_focus(seconds):
            advance(seconds)
            if 'ctrl' in rig.held:
                rig.focused = False
        rig.advance = lose_focus
        with self.assertRaises((ReplayDenied, NavigationError)):
            self.attempt(rig, 'down')
        edges = self.vertical_edges(rig)
        self.assertEqual([(kind, key) for kind, key, _ in edges],
                         [('down', 'ctrl'), ('up', 'ctrl')])
        self.assertLess(edges[-1][2]-edges[0][2], .8)
        self.assertIsNone(rig.r._terrain_alt.est_z)
        self.assertFalse(rig.held or rig.r.brain.passed or rig.r.task._patrol_altitude_done)

    def test_missing_device_receipt_cannot_credit_height_or_open_a_second_attempt(self):
        rig = self.stopped_again()
        r = rig.r
        with patch.object(r.flight, 'hold_snapshot', return_value=None):
            with self.assertRaises((ReplayDenied, NavigationError)):
                self.attempt(rig, 'up')
        self.assertIsNone(r._terrain_alt.est_z)
        escape = r.auto_report['stopped_recovery']['obstacle_escape']
        self.assertEqual(escape['state'], 'failed')
        self.assertIsNone(escape['receipt'])
        edges = self.vertical_edges(rig)
        self.assertEqual([(kind, key) for kind, key, _ in edges],
                         [('down', 'space'), ('up', 'space')])
        with self.assertRaises((ReplayDenied, NavigationError)):
            self.attempt(rig, 'up')
        self.assertEqual(self.vertical_edges(rig), edges)


if __name__ == '__main__':
    unittest.main()
