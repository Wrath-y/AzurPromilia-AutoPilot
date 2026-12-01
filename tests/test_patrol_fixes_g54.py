"""G54 实机反馈：盲推偏航先重规划不开大地图、今日已访问用实际覆盖带、飞行中传送到陆行起步航线。只测本次改动。"""
import unittest
from types import SimpleNamespace

from src.map.camera_navigation import CameraNavConfig, CameraNavigation, PositionFix
from src.map.geometry import Point

TARGET = Point(300., 0.)


def w(n, seconds, epoch=1, pressed=100.1):
    n.consume_motion(SimpleNamespace(key='W', epoch=epoch, pressed_at=pressed, sampled_at=pressed + seconds,
                                     elapsed_before=0., elapsed_after=seconds, held_seconds=seconds,
                                     ended_at=None, interruption_reason=None))


def see(n, heading, *stamps):
    for at in stamps:
        n.observe_character(heading, at, now=at)


class BlindHeadingReplanTests(unittest.TestCase):
    def flying(self):
        """大地图刚给新预算，按 0° 直航进入盲推。"""
        n = CameraNavigation(PositionFix(Point(0., 0.), 100., 'bigmap', 1., verified=True), 0., speed=10.,
                             config=CameraNavConfig(units=1.))
        n.start_forward(100.1)
        see(n, 0., 100.6, 100.85, 101.1)
        self.assertEqual(n.decide(TARGET, now=101.1).kind, 'forward')
        return n

    def test_first_disagreement_replans_instead_of_opening_the_bigmap(self):
        n = self.flying()
        w(n, 2.)
        see(n, 60., 101.6, 101.85, 102.1)
        action = n.decide(TARGET, now=102.1)
        self.assertEqual((action.kind, action.desired_heading), ('yaw', 0.))
        self.assertEqual(n.position_phase, 'blind')
        replans = [e for e in n.events if e['event'] == 'blind_heading_replan']
        self.assertEqual(len(replans), 1)
        self.assertAlmostEqual(replans[0]['drift_deg'], -60., places=3)

    def test_second_disagreement_after_the_same_fix_still_reanchors(self):
        n = self.flying()
        w(n, 2.)
        see(n, 60., 101.6, 101.85, 102.1)
        n.decide(TARGET, now=102.1)
        n.commit_yaw(n.decide(TARGET, now=102.1).mouse_dx, at=102.15, moving=True)
        see(n, 0., 102.6, 102.85, 103.1)
        self.assertEqual(n.decide(TARGET, now=103.1).kind, 'forward')
        see(n, 300., 103.6, 103.85, 104.1)
        action = n.decide(TARGET, now=104.1)
        self.assertEqual((action.kind, action.reason), ('reanchor', 'blind_heading_disagreement'))

    def test_a_new_fix_grants_a_fresh_replan(self):
        n = self.flying()
        w(n, 2.)
        see(n, 60., 101.6, 101.85, 102.1)
        n.decide(TARGET, now=102.1)
        self.assertEqual(n._blind_heading_replans, 1)
        n.stop_forward(102.2)
        n.accept_bigmap(PositionFix(Point(20., 0.), 102.3, 'bigmap', 1., verified=True), now=102.3,
                        stationary_verified=True)
        self.assertEqual(n._blind_heading_replans, 0)

    def test_position_budget_still_forces_the_bigmap(self):
        n = self.flying()
        w(n, 8.5)
        see(n, 0., 108.1, 108.35, 108.6)
        self.assertEqual(n.decide(TARGET, now=108.6).reason, 'position_blind_budget')


class DailyVisitTests(unittest.TestCase):
    def test_game_day_turns_over_at_0400_beijing_regardless_of_host_timezone(self):
        from datetime import date, datetime, timezone
        from src.map.daily_patrol import kibo_day

        def at(*beijing):
            return datetime(*beijing, tzinfo=timezone.utc).timestamp() - 8 * 3600

        self.assertEqual(kibo_day(at(2026, 11, 1, 3, 59, 59)), date(2026, 10, 31))
        self.assertEqual(kibo_day(at(2026, 11, 1, 4, 0, 0)), date(2026, 11, 1))
        self.assertEqual(kibo_day(at(2026, 11, 1, 23, 30)), date(2026, 11, 1))
        self.assertEqual(kibo_day(at(2026, 11, 2, 0, 30)), date(2026, 11, 1))

    def test_store_and_viewer_default_to_the_game_day(self):
        import inspect
        from src.map.daily_patrol import DailyPatrolStore, kibo_day
        self.assertIs(inspect.signature(DailyPatrolStore).parameters['date_provider'].default, kibo_day)
        import viewer.data
        self.assertIn('today = kibo_day().isoformat()', inspect.getsource(viewer.data))

    def test_whole_45m_band_counts_even_with_large_pose_error(self):
        import tempfile
        from datetime import date
        from pathlib import Path
        from src.map.daily_patrol import DailyPatrolStore, PatrolPoint
        units = 3.2768
        radius = 45. * units
        points = [PatrolPoint('inside', (100., 44. * units)), PatrolPoint('outside', (100., 46. * units))]
        with tempfile.TemporaryDirectory() as root:
            store = DailyPatrolStore(Path(root) / 'daily.json', radius_units=radius,
                                     date_provider=lambda: date(2026, 11, 1))
            # 误差 60m 以前会把有效宽度压到 0，一个都不绿。
            ids = store.record_inferred_path('felis', points, [(0., 0.), (200., 0.)],
                                             uncertainty_units=60. * units, evidence_id='s:1')
            self.assertEqual(ids, ['inside'])
            self.assertEqual(store.record_verified_position('felis', [PatrolPoint('v', (0., 44. * units))],
                                                            (0., 0.), verified=True, evidence_id='s:2',
                                                            uncertainty_units=50. * units), ['v'])
            store.snapshot('felis')  # 重读校验通过

    def test_visited_layer_is_green(self):
        from skibo.server.api import LAYERS
        visited = next(layer for layer in LAYERS if layer[0] == 'visited')
        self.assertEqual(visited[2], '#22c55e')


def route_doc(**extra):
    point = {'id': 'b', 'x': 10., 'y': 0., 'ground_arrival': True, **extra}
    return {'id': '203', 'name': '203', 'waypoints': [{'id': 'a', 'x': 0., 'y': 0.}, point]}


class LandingSecondsRouteTests(unittest.TestCase):
    def test_default_round_trip_and_legacy_null(self):
        from src.map.patrol_routes import parse_route_document, validate_route
        self.assertEqual(validate_route(route_doc()).to_dict()['waypoints'][1]['landing_seconds'], 0.)
        saved = validate_route(route_doc(landing_seconds=1)).to_dict()
        self.assertEqual(saved['waypoints'][1]['landing_seconds'], 1.)
        self.assertEqual(validate_route(saved).to_dict(), saved)
        legacy = parse_route_document(route_doc(landing_seconds=None), 'felis')
        self.assertEqual(legacy['waypoints'][1]['landing_seconds'], 0.)

    def test_out_of_range_is_a_located_issue(self):
        from src.map.patrol_routes import LANDING_SECONDS_MAX, RouteError, validate_route
        validate_route(route_doc(landing_seconds=LANDING_SECONDS_MAX))
        for bad in (-.1, LANDING_SECONDS_MAX + .1, True, float('nan'), '1'):
            with self.subTest(bad=bad), self.assertRaises(RouteError) as caught:
                validate_route(route_doc(landing_seconds=bad))
            issue = caught.exception.issues[0]
            self.assertEqual((issue['code'], issue['field'], issue['waypoint_index']),
                             ('landing_range', 'landing_seconds', 1))


class FakeDismountFlight:
    dismount_key = 't'

    def __init__(self, log, *, ok=True):
        self.log, self.ok = log, ok

    def release_all(self):
        self.log.append('release')

    def dismount(self, *, screen_guard=None):
        self.log.append('T')
        return self.ok

    def descend(self, seconds, *, screen_guard=None):
        self.log.append(f'descend {seconds:g}')
        return True


def grounding_task(airborne, *, ok=True):
    """airborne: 依次返回的飞行 HUD 结果。"""
    from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask as Task
    log, states = [], list(airborne)

    def flight_state(label):
        log.append(f'hud {label}')
        return states.pop(0)
    return SimpleNamespace(
        DISMOUNT_CHECKS=Task.DISMOUNT_CHECKS, DISMOUNT_CHECK_INTERVAL_SECONDS=Task.DISMOUNT_CHECK_INTERVAL_SECONDS,
        _flight=FakeDismountFlight(log, ok=ok), _first_report={}, _patrol_flight_state=flight_state,
        _patrol_ground_guard=lambda: True, _patrol_world_guard=lambda: True, _patrol_budget=lambda: None,
        sleep=lambda seconds: log.append(f'sleep {seconds:g}'), log_info=lambda *a, **k: None), log


class FlightExitTests(unittest.TestCase):
    def ensure(self, task, seconds):
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask as Task
        Task._patrol_ensure_grounded(task, 'ground_walk_1', landing_seconds=seconds)

    def test_already_on_ground_never_presses_t(self):
        task, log = grounding_task([False])
        self.ensure(task, 1.)
        self.assertEqual(log, ['hud ground_walk_1_before'])
        self.assertNotIn('flight_exits', task._first_report)

    def test_flying_presses_t_once_then_waits_the_waypoint_landing_time(self):
        task, log = grounding_task([True, False])
        self.ensure(task, 1.)
        self.assertEqual(log, ['hud ground_walk_1_before', 'release', 'T', 'sleep 1',
                               'hud ground_walk_1_dismount_0'])
        self.assertEqual(task._first_report['flight_exits'][0]['status'], 'grounded')

    def test_hud_still_green_after_t_falls_back_to_descend_without_second_t(self):
        task, log = grounding_task([True] + [True] * 6 + [False])
        self.ensure(task, 0.)
        self.assertEqual(log.count('T'), 1)
        self.assertIn('descend 0.5', log)
        self.assertEqual(task._first_report['flight_exits'][0]['status'], 'still_airborne_descending')

    def test_interrupted_t_stops_before_walking(self):
        from src.map.wasd_navigation import NavigationError
        task, _ = grounding_task([True], ok=False)
        with self.assertRaisesRegex(NavigationError, '按 T'):
            self.ensure(task, 1.)

    def test_landing_seconds_reader_rejects_invalid_values(self):
        from src.map.wasd_navigation import NavigationError
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask as Task
        self.assertEqual(Task._patrol_landing_seconds({}), 0.)
        self.assertEqual(Task._patrol_landing_seconds({'landing_seconds': 1}), 1.)
        for bad in (-1, 11, True, float('inf')):
            with self.subTest(bad=bad), self.assertRaises(NavigationError):
                Task._patrol_landing_seconds({'landing_seconds': bad})

    def test_dismount_taps_t_and_ground_mount_release_stays_disabled(self):
        from unittest.mock import patch
        from src.interaction.flight import DISMOUNT_PRESS_TIME, FlightController
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask as Task
        flight = FlightController(SimpleNamespace())
        guard = lambda: True  # noqa: E731
        with patch.object(flight, 'hold', return_value=True) as hold:
            self.assertTrue(flight.dismount(screen_guard=guard))
        hold.assert_called_once_with('t', DISMOUNT_PRESS_TIME, screen_guard=guard)
        with self.assertRaises(NotImplementedError):
            Task._patrol_release_ground_mount(SimpleNamespace(), 'x')


class CameraLeadingGroundTests(unittest.TestCase):
    def route(self):
        from tools.camera_navigation_sim import short_route
        route = short_route((40., 0.), (40., 90.))
        route[1]['ground_arrival'] = True
        return route

    def test_only_leading_ground_legs_are_accepted(self):
        from src.map.wasd_navigation import NavigationError
        from tools.camera_navigation_sim import fixture, short_route
        self.assertEqual(fixture(self.route())[0].leading_ground, 1)
        middle = short_route((0., 30.), (0., 60.))
        middle[2]['ground_arrival'] = True
        with self.assertRaisesRegex(NavigationError, '中途陆行'):
            fixture(middle)

    def test_walks_from_this_tp_then_takes_off_and_flies_on(self):
        from src.map.wasd_navigation import Measurement
        from tools.camera_navigation_sim import fixture
        runner, task, physics, clock = fixture(self.route())
        calls = []
        stale = Measurement(Point(999., 999.), 1., 'old-route-end', task._wasd_context, True)
        task._patrol_last_fix = (stale, 1.)

        def walk(controller, camera, route, cursor, measurement, error):
            calls.append(('walk', cursor, camera, measurement.position))
            target = Point(route[cursor]['x'], route[cursor]['y'])
            physics.position = target
            clock.sleep(2.)
            return Measurement(target, clock.perf_counter(), 'walk-end', task._wasd_context, False,
                               source='dead_reckoning'), 3.
        task._patrol_walk_leg = walk
        task._patrol_takeoff = lambda: calls.append(('takeoff',))
        result = runner.run()
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(calls[0], ('walk', 1, None, Point(0., 0.)), '从本次 TP 落点起步，不用上一条航线的旧定位')
        self.assertEqual(calls[1], ('takeoff',))
        self.assertEqual([p['kind'] for p in result['passed']][:2], ['tp_departure', 'ground_walk'])
        self.assertEqual(result['passed'][-1]['kind'], 'bigmap_confirmed')
        self.assertLessEqual(physics.position.distance_to(Point(40., 90.)), 12.)
        self.assertEqual(runner.camera_report['ground_legs'][0]['walked'], 1)
        self.assertFalse(task._flight._held_keys)

    def test_camera_dispatch_reads_the_strategy_before_ground_walks(self):
        """镜头模式曾在分派前不读校准策略，陆行段沿用构造期“仅大地图”默认而误报需要小地图。"""
        from unittest.mock import patch
        from src.tasks.onetime import special_kibo_scan_task as module
        from src.autopilot import SCHEME_CONFIG_KEY, SCHEME_LEGACY
        seen = {}
        task = SimpleNamespace(config={SCHEME_CONFIG_KEY: SCHEME_LEGACY},
                               _patrol_control_settings={'mode': module.PATROL_CONTROL_CAMERA},
                               _patrol_strategy_cfg={'strategy': module.CALIBRATION_STRATEGY_BIGMAP_ONLY},
                               _patrol_strategy_config=lambda: {'strategy': module.CALIBRATION_STRATEGY_HYBRID})

        def follow(t, *args, **kwargs):
            seen['strategy'] = t._patrol_strategy_cfg['strategy']
            return {'status': 'complete'}
        with patch('src.map.camera_patrol.follow_camera_route', follow):
            module.SpecialKiboScanTask._patrol_follow_route(task, None, None, [], None, 0., start_counter=0)
        self.assertEqual(seen['strategy'], module.CALIBRATION_STRATEGY_HYBRID)


if __name__ == '__main__':
    unittest.main()
