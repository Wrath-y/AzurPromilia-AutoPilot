"""两阶段转身候选的控制契约；全部使用离线状态，不发送输入。"""
import math
import unittest
from dataclasses import replace

from src.autopilot.brain import ANCHOR, CRUISE, DONE, PIVOT, STOPPED, STOPPING, Brain, Command, Waypoint
from src.autopilot.estimator import EstimatorConfig, NavEstimator
from src.autopilot.guidance import GuidanceConfig
from src.autopilot.pivot import fresh_arrow
from src.autopilot.two_stage_candidate import TwoStageBrain, TwoStageConfig


class TwoStageTests(unittest.TestCase):
    def prepared(self, **options):
        options.setdefault('two_stage_enabled', True)
        cfg = TwoStageConfig(units=1., cruise_speed=10., **options)
        route = [Waypoint(300., 0., 12.), Waypoint(0., 0., 12.),
                 Waypoint(500., 0., 12., final=True)]
        brain = TwoStageBrain(route, cfg, GuidanceConfig(units=1.), start_cursor=2, departure=(0., 0.))
        brain.passed.append(dict(cursor=1, kind='minimap_navigation_arrival'))
        est = NavEstimator(EstimatorConfig(units=1.), (0., 0.), 1., 0., camera_yaw=0.)
        base = replace(est.state(), character_heading=140., turn_rate=90.,
                       arrow_heading=140., arrow_captured_at=0., arrow_sigma=2.)
        brain.tick(0., base, [])
        brain.tick(.2, replace(base, t=.2, arrow_captured_at=.2), [])
        self.assertEqual(brain.phase, PIVOT)
        return brain, base

    def tick(self, brain, base, t, arrow=140., *, holding=True, **changes):
        st = replace(base, t=t, arrow_heading=arrow, arrow_captured_at=t, holding=holding,
                     hold_seconds=t-.3 if holding else 0., speed=3. if holding else 0., last_fix_at=t)
        return brain.tick(t, replace(st, **changes), [])

    def started(self, **options):
        brain, base = self.prepared(**options)
        self.assertTrue(self.tick(brain, base, .3, holding=False).hold)
        return brain, base

    def finish_turn(self, brain, base):
        for t, heading in ((.4, 120.), (.5, 90.), (.6, 60.), (.7, 30.),
                           (.8, 15.), (.9, 12.), (1., 10.), (1.1, 7.)):
            cmd = self.tick(brain, base, t, heading)
            self.assertTrue(cmd.hold)
            self.assertFalse(cmd.brake)
            self.assertEqual(cmd.yaw_pixels, 0)
        self.assertEqual(brain.phase, CRUISE)

    def test_first_hold_is_continuous_without_probe_taps(self):
        brain, base = self.started()
        self.finish_turn(brain, base)
        events = [e for e in brain.events if e['event'] == 'two_stage_end']
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]['reached'])
        self.assertEqual(events[0]['reason'], 'arrow_aligned')
        self.assertFalse(any(e['event'] == 'pivot_end' for e in brain.events))

    def test_fine_stage_limits_yaw_and_keeps_hold_then_expires(self):
        brain, base = self.started()
        self.finish_turn(brain, base)
        st = replace(base, position=(3., 5.), holding=True, speed=10., camera_yaw=30.)
        cmd = Command()
        brain._steer(1.2, st, cmd, .1, reset=False)
        self.assertTrue(cmd.hold)
        self.assertLessEqual(abs(cmd.yaw_pixels), 75)
        self.assertNotEqual(cmd.yaw_pixels, 0)
        old = Brain(brain.route, brain.cfg, brain.g, start_cursor=2, departure=(0., 0.))
        normal, later = Command(), Command()
        old._steer(3., st, normal, .1, reset=True)
        brain._steer(3., st, later, .1, reset=True)
        self.assertEqual(later, normal)

    def test_disabled_candidate_is_command_identical(self):
        brain, base = self.prepared(two_stage_enabled=False)
        old = Brain(brain.route, brain.cfg, brain.g, start_cursor=2, departure=(0., 0.))
        old.passed = list(brain.passed)
        for t in (0., .2, .3, .5, .61, .8, 1.11, 1.3):
            st = replace(base, t=t, arrow_captured_at=t)
            expected = old.tick(t, st, [])
            if t > .2:
                self.assertEqual(brain.tick(t, st, []), expected)
        self.assertIsNone(brain._turn)

    def test_only_confirmed_large_corner_is_eligible(self):
        brain, base = self.prepared()
        brain._turn_attempted = False
        self.assertTrue(brain._eligible(base))
        for first in (Waypoint(-300., 0., 12.), Waypoint(0., 300., 12.), Waypoint(0., 0., 12.)):
            brain.route[0] = first
            self.assertFalse(brain._eligible(base))
        brain.route[0] = Waypoint(300., 0., 12.)
        self.assertFalse(brain._eligible(replace(base, position=(30., 0.))))
        self.assertFalse(brain._eligible(replace(base, holding=True)))
        brain.passed[-1]['kind'] = 'skipped'
        self.assertFalse(brain._eligible(base))

    def test_invalid_arrow_waits_without_starting_then_stops(self):
        brain, base = self.prepared()
        for t in (.3, .4, .5):
            self.assertFalse(self.tick(brain, base, t, None, holding=False).hold)
        cmd = self.tick(brain, base, .61, None, holding=False)
        self.assertFalse(cmd.hold)
        self.assertEqual(brain.phase, STOPPING)
        end = next(e for e in brain.events if e['event'] == 'two_stage_end')
        self.assertFalse(end['reached'])
        self.assertEqual(end['reason'], 'arrow_unavailable')
        self.assertEqual(brain._after_stop, ANCHOR)

    def test_actual_small_gap_declines_continuous_turn(self):
        brain, base = self.prepared()
        self.tick(brain, base, .3, 30., holding=False)
        self.assertIsNone(brain._turn)
        self.assertTrue(self.tick(brain, base, .61, 25.).brake)

    def test_model_or_stable_wrong_arrow_cannot_confirm_turn(self):
        brain, base = self.started()
        for t in (.6, .7, .8, .9, 1., 1.1):
            self.tick(brain, base, t, 35., character_heading=0.)
            self.assertEqual(brain.phase, PIVOT)

    def test_reused_or_pre_hold_arrow_cannot_fill_confirmation(self):
        for stamp in (.1, .8):
            brain, base = self.started()
            for t in (.8, .9, 1., 1.1):
                self.tick(brain, base, t, 0., arrow_captured_at=stamp)
            self.assertFalse(any(e.get('reached') for e in brain.events))

    def test_limits_do_not_become_success(self):
        cases = [(2.11, {}, 'hold_timeout'), (6.3, {}, 'pivot_timeout'),
                 (.6, {'position': (13., 0.)}, 'hold_distance_limit'),
                 (.6, {'position': (0., 13.)}, 'corridor_limit'),
                 (.6, {'camera_yaw': 30.}, 'camera_changed'),
                 (.8, {'arrow_captured_at': .3}, 'hold_arrow_stale'),
                 (.6, {'position_sigma': 30.}, 'lost')]
        for t, values, reason in cases:
            with self.subTest(reason=reason):
                brain, base = self.started()
                cmd = self.tick(brain, base, t, 70., **values)
                self.assertFalse(cmd.hold)
                self.assertTrue(cmd.brake)
                end = next(e for e in brain.events if e['event'] == 'two_stage_end')
                self.assertEqual(end['reason'], reason)
                self.assertFalse(end['reached'])
                self.assertIsNone(brain._turn)

    def test_external_release_and_safety_interrupt_abort(self):
        for mode in ('resume', 'interrupt', 'state'):
            brain, base = self.started()
            self.tick(brain, base, .4, 100.)
            if mode == 'resume':
                brain.resume(.5, 'guard_stale')
            elif mode == 'interrupt':
                brain.interrupt(.5, 'envelope_uncertainty')
            cmd = self.tick(brain, base, .5, 90., holding=False)
            self.assertFalse(cmd.hold)
            self.assertIsNone(brain._turn)
            self.assertEqual(brain._stalls[2], 1)

    def test_failed_attempt_cannot_restart_after_anchor_same_point(self):
        brain, base = self.started()
        self.tick(brain, base, 2.11)
        brain._anchor_reason = 'hold_timeout'
        brain.on_anchor(3., (0., 0.), 1., confirm=False)
        self.assertTrue(brain._turn_attempted)
        brain.tick(3., replace(base, t=3.), [])
        brain.tick(3.2, replace(base, t=3.2), [])
        self.assertEqual(brain.phase, PIVOT)
        self.assertIsNone(brain._turn)
        brain._advance(4.)
        self.assertFalse(brain._turn_attempted)
        self.assertIsNone(brain._fine_until)

    def test_default_off_and_production_entry_is_unchanged(self):
        from src.autopilot.runner import Brain as RuntimeBrain
        self.assertFalse(TwoStageConfig().two_stage_enabled)
        self.assertIs(RuntimeBrain, Brain)
        self.assertIsNot(RuntimeBrain, TwoStageBrain)

    def test_zero_speed_limit_does_not_enable_turn_while_moving(self):
        brain, base = self.prepared()
        brain._turn_attempted = False
        self.assertFalse(brain._eligible(replace(base, speed=1.)))
        brain.passed.clear()
        self.assertFalse(brain._eligible(base))
        brain.cursor = 1
        self.assertFalse(brain._eligible(base))

    def assert_enabled_matches_original(self, route, *, start_cursor=2, passed=()):
        cfg = TwoStageConfig(units=1., cruise_speed=10., two_stage_enabled=True)
        guidance = GuidanceConfig(units=1.)
        original = Brain(route, cfg, guidance, start_cursor=start_cursor, departure=(0., 0.))
        candidate = TwoStageBrain(route, cfg, guidance, start_cursor=start_cursor, departure=(0., 0.))
        for brain in (original, candidate):
            brain.passed = [dict(record) for record in passed]
        base = NavEstimator(EstimatorConfig(units=1.), (0., 0.), 1., 0., camera_yaw=0.).state()
        # 同一组外部观测覆盖对准、两次短按/刹车、巡航与终点证据；预期由原 Brain 计算。
        samples = (
            (0., dict(camera_yaw=20.)),
            (.1, {}),
            (.3, {}),
            (.4, {}),
            (.5, dict(character_heading=110., holding=True, speed=3., hold_seconds=.1)),
            (.71, dict(character_heading=90., holding=True, speed=3., hold_seconds=.31)),
            (.8, dict(character_heading=90.)),
            (.9, dict(character_heading=85.)),
            (1., dict(character_heading=60., holding=True, speed=3., hold_seconds=.1)),
            (1.21, dict(character_heading=10., holding=True, speed=3., hold_seconds=.31)),
            (1.4, dict(character_heading=10.)),
            (1.5, dict(character_heading=10.)),
            (1.6, dict(character_heading=0., position=(10., 2.), camera_yaw=15.)),
            (1.8, dict(character_heading=0., position=(12., 2.), holding=True,
                       speed=10., hold_seconds=.2)),
            (50., dict(character_heading=0., position=(495., 0.), holding=True,
                       speed=10., hold_seconds=48.4)),
            (50.1, dict(character_heading=0., position=(498., 0.))),
            (50.2, dict(character_heading=0., position=(498., 0.))),
            (50.4, dict(character_heading=0., position=(498., 0.))),
            (50.6, dict(character_heading=0., position=(498., 0.))),
            (50.7, dict(character_heading=0., position=(498., 0.))),
        )
        commands, phases, fixes = [], set(), []
        for t, changes in samples:
            st = replace(base, t=t, character_heading=140., turn_rate=90.,
                         arrow_captured_at=t, arrow_sigma=2., last_fix_at=t)
            st = replace(st, **changes)
            st = replace(st, arrow_heading=st.character_heading)
            self.assertIsNotNone(fresh_arrow(t, st, cfg))
            if t in (50.2, 50.4, 50.6):
                fixes.append(dict(source='sift', captured_at=t, position=st.position))
            expected = original.tick(t, st, fixes)
            actual = candidate.tick(t, st, fixes)
            self.assertEqual(actual, expected, f'完整 Command 不一致：t={t}')
            self.assertEqual(candidate.phase, original.phase, f'phase 不一致：t={t}')
            self.assertEqual(candidate.cursor, original.cursor, f'cursor 不一致：t={t}')
            self.assertEqual(candidate.events, original.events, f'events 不一致：t={t}')
            self.assertEqual(candidate.passed, original.passed, f'passed 不一致：t={t}')
            commands.append(actual)
            phases.add(candidate.phase)
        self.assertTrue({PIVOT, CRUISE, STOPPING, STOPPED, DONE}.issubset(phases))
        self.assertTrue(any(command.hold for command in commands))
        self.assertTrue(any(command.brake for command in commands))
        self.assertTrue(any(command.yaw_pixels for command in commands))
        self.assertEqual(commands[-1].request, 'done')
        self.assertEqual(candidate.cursor, len(route))
        self.assertTrue(any(event['event'] == 'pivot_end' for event in candidate.events))
        self.assertFalse(any(event['event'] == 'two_stage_enter' for event in candidate.events))

    def test_enabled_ordinary_corners_match_original_commands_and_events(self):
        for angle in (0., 90., -90., 134., -134.):
            with self.subTest(corner=angle):
                # 正常确认前点、原地停稳、足够长的出段及大朝向差，仅转角不满足大折返条件。
                radians = math.radians(angle)
                route = [Waypoint(-300. * math.cos(radians), -300. * math.sin(radians), 12.),
                         Waypoint(0., 0., 12.), Waypoint(500., 0., 12., final=True)]
                self.assert_enabled_matches_original(
                    route, passed=[dict(cursor=1, kind='minimap_navigation_arrival')])

    def test_enabled_startup_matches_original_commands_and_events(self):
        route = [Waypoint(300., 0., 12.), Waypoint(0., 0., 12.),
                 Waypoint(500., 0., 12., final=True)]
        for start_cursor, active_route in ((1, route[1:]), (2, route)):
            with self.subTest(start_cursor=start_cursor):
                self.assert_enabled_matches_original(active_route, start_cursor=start_cursor)

    def test_enabled_skipped_previous_point_matches_original_commands_and_events(self):
        route = [Waypoint(300., 0., 12.), Waypoint(0., 0., 12.),
                 Waypoint(500., 0., 12., final=True)]
        self.assert_enabled_matches_original(route, passed=[dict(cursor=1, kind='skipped')])


if __name__ == '__main__':
    unittest.main()
