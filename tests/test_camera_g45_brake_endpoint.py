"""G45 停键点按 S 刹车、终点小地图静止确认与镜头速度先验；纯模型/FakeFlight，不发游戏输入。"""
import ast
from pathlib import Path
import unittest

from src.map.camera_navigation import CameraNavConfig, CameraNavigation, PositionFix
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError
from tools.camera_navigation_sim import fixture, short_route

TASK_PATH = Path(__file__).resolve().parents[1] / 'src/tasks/onetime/special_kibo_scan_task.py'
BRAKE = {'停键点按S刹车': True, '刹车点按时长(秒)': .12}
ENDPOINT = {'终点允许小地图确认': True}


def taps(task):
    return [e for e in task._flight.events if e['event'] == 'S_tap']


class StopBrakeTests(unittest.TestCase):
    def long_hold(self, *, config=BRAKE, coast=4.2, brake_effective=True):
        runner, task, physics, clock = fixture(short_route((90., 0.), (90., 60.)), config=config)
        physics.coast_seconds = coast
        physics.brake_effective = brake_effective
        runner.cursor = 1
        runner._forward(Point(90., 0.))
        clock.sleep(1.5)
        runner._stop()
        return runner, task, physics, clock

    def test_long_W_hold_taps_S_once_and_settles_fast(self):
        runner, task, physics, clock = self.long_hold()
        stopped = clock.now
        runner._settle_stop()
        self.assertEqual(len(taps(task)), 1)
        self.assertLess(clock.now-stopped, 2.)
        settled = next(e for e in runner.camera_report['events'] if e['event'] == 'turn_stop_settled')
        self.assertLess(settled['settle_seconds'], 2.)
        brake = next(e for e in runner.camera_report['events'] if e['event'] == 'stop_brake_tap')
        self.assertGreaterEqual(brake['w_held_seconds'], 1.)
        self.assertEqual(brake['reason'], 'W_release')
        self.assertFalse(task.map_events)
        self.assertFalse(task._flight._held_keys)
        # S 点按不是 W 位移，不能进入 W 区间消费或伪造前进距离。
        self.assertTrue(all(p['key'] == 'W' for p in task._first_report['pulses']))

    def test_brake_is_off_without_explicit_setting(self):
        runner, task, physics, clock = self.long_hold(config={})
        stopped = clock.now
        runner._settle_stop()
        self.assertFalse(taps(task))
        self.assertGreater(clock.now-stopped, 3.)

    def test_short_hold_does_not_tap_S_backwards(self):
        runner, task, physics, clock = fixture(short_route((90., 0.), (90., 60.)), config=BRAKE)
        runner.cursor = 1
        runner._forward(Point(90., 0.))
        clock.sleep(.4)
        runner._stop()
        self.assertFalse(taps(task))

    def test_ignored_brake_is_retried_once_then_stays_bounded(self):
        runner, task, physics, clock = self.long_hold(coast=100., brake_effective=False)
        with self.assertRaisesRegex(NavigationError, '位置仍在变化'):
            runner._settle_stop()
        reasons = [e['reason'] for e in runner.camera_report['events'] if e['event'] == 'stop_brake_tap']
        self.assertEqual(reasons, ['W_release', 'coast_persists'])
        self.assertEqual(physics.brakes, 2)
        self.assertFalse(task._flight._held_keys)

    def test_brake_denied_by_screen_guard_stops_safely(self):
        runner, task, physics, clock = fixture(short_route((90., 0.), (90., 60.)), config=BRAKE)
        runner.cursor = 1
        runner._forward(Point(90., 0.))
        clock.sleep(1.5)
        task.guard_denied = True
        with self.assertRaisesRegex(NavigationError, '刹车被中断'):
            runner._stop()
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task.map_events)

    def test_corner_route_with_brake_completes(self):
        runner, task, physics, clock = fixture(short_route((0., 65.), (-55., 65.)), config=BRAKE)
        physics.coast_seconds = 4.
        result = runner.run()
        self.assertEqual(result['status'], 'complete')
        self.assertLessEqual(physics.position.distance_to(Point(-55., 65.))+1., 12.)
        self.assertTrue(taps(task))
        self.assertFalse(any(e['event'] == 'turn_stop_wait_exhausted' for e in runner.camera_report['events']))
        self.assertEqual(result['passed'][-1]['kind'], 'bigmap_confirmed')
        self.assertEqual(len(task.map_events), 1)


class RealFlightControllerBrakeTests(unittest.TestCase):
    """真实 FlightController + 假交互：只记录按键名，不调用 OS 输入。"""

    def test_S_pulse_after_W_direction_is_owned_released_and_not_W_motion(self):
        import threading
        import time
        from types import SimpleNamespace
        from unittest.mock import patch
        from src.interaction.flight import FlightController
        sent = []
        interaction = SimpleNamespace(send_key_down=lambda key, activate=False: sent.append(('down', key)) or True,
                                      send_key_up=lambda key: sent.append(('up', key)) or True)

        def loop(time_out, yield_frame=False, raise_if_time_out=False):
            end = time.monotonic()+time_out
            while time.monotonic() < end:
                yield None
        task = SimpleNamespace(get_game_hwnd=lambda: 7, enabled=True, loop=loop,
                               executor=SimpleNamespace(paused=False, exit_event=threading.Event(),
                                                        interaction=interaction))
        with patch('src.interaction.flight.win32gui.GetForegroundWindow', return_value=7):
            flight = FlightController(task)
            try:
                self.assertTrue(flight.start_direction('W', screen_guard=lambda: True))
                time.sleep(.05)
                flight.release_all()
                w_motion = flight.drain_direction_motion()
                pulse = flight.cardinal_pulse('S', .12, max_wall_seconds=.5, screen_guard=lambda: True)
                after = flight.drain_direction_motion()
            finally:
                flight.close()
        self.assertEqual(sent, [('down', 'w'), ('up', 'w'), ('down', 's'), ('up', 's')])
        self.assertIsNotNone(pulse)
        self.assertIsNone(pulse.interruption_reason)
        self.assertLess(abs(pulse.held_seconds-.12), .08)
        self.assertTrue(w_motion and all(m.key == 'W' for m in w_motion))
        self.assertFalse(after, 'S 点按不进入 W 方向位移')
        self.assertFalse(flight._held_keys)


class MinimapEndpointRunnerTests(unittest.TestCase):
    def test_route_end_confirmed_by_stationary_minimap_without_bigmap(self):
        runner, task, physics, clock = fixture(config={**BRAKE, **ENDPOINT})
        physics.coast_seconds = 2.
        result = runner.run()
        self.assertEqual(result['status'], 'complete')
        passed = result['passed'][-1]
        self.assertEqual(passed['kind'], 'minimap_endpoint_confirmed')
        self.assertEqual(passed['position_source'], 'minimap')
        self.assertFalse(task.map_events)
        self.assertLessEqual(physics.position.distance_to(Point(0., 90.)), 12.)
        self.assertFalse(task._flight._held_keys)
        endpoint = [t for t in task.traces if str(t.get('label', '')).startswith('camera_endpoint_minimap')]
        self.assertEqual(len(endpoint), 1)
        self.assertEqual(endpoint[0]['kind'], 'estimated', '小地图终点不能写成大地图认证')
        self.assertTrue(task._first_report['continuous_motion']['minimap_endpoint'])

    def test_minimap_only_strategy_can_now_finish_without_opening_map(self):
        runner, task, physics, clock = fixture(strategy='仅小地图', config={**BRAKE, **ENDPOINT})
        result = runner.run()
        self.assertEqual(result['passed'][-1]['kind'], 'minimap_endpoint_confirmed')
        self.assertFalse(task.map_events)

    def test_coarse_endpoint_frames_fall_back_to_bigmap(self):
        runner, task, physics, clock = fixture(config={**BRAKE, **ENDPOINT, '小地图可信分数': .5})
        matcher = task._minimap_matcher
        base = matcher.locate

        def weak_near_end(frame, **kwargs):
            result = base(frame, **kwargs)
            if result is not None and frame.position.y > 70.:
                return result[0], .3, result[2]
            return result
        matcher.locate = weak_near_end
        result = runner.run()
        self.assertEqual(result['passed'][-1]['kind'], 'bigmap_confirmed')
        self.assertEqual(len(task.map_events), 1)

    def test_jittering_endpoint_waits_bounded_then_uses_bigmap(self):
        runner, task, physics, clock = fixture(config={**BRAKE, **ENDPOINT})
        task._minimap_matcher.offset = (lambda f: Point(0., 0.) if f.position.y < 80.
                                        else Point(3. if int(f.stamp*4) % 2 else -3., 0.))
        result = runner.run()
        self.assertEqual(result['passed'][-1]['kind'], 'bigmap_confirmed')
        self.assertEqual(len(task.map_events), 1)
        reasons = [e['reason'] for e in runner.camera_report['events'] if e['event'] == 'reanchor_requested']
        # 抖动既可能让停键收束超时，也可能让终点等待到期；两者都只开一次大地图。
        self.assertEqual(len(reasons), 1)
        self.assertIn(reasons[0], ('route_end_confirmation', 'turn_settle_evidence_timeout'))

    def test_must_reach_endpoint_still_requires_bigmap(self):
        route = short_route((0., 90.))
        route[-1]['must_reach'] = True
        runner, task, physics, clock = fixture(route, config={**BRAKE, **ENDPOINT})
        result = runner.run()
        self.assertEqual(result['passed'][-1]['kind'], 'bigmap_confirmed')
        self.assertEqual(len(task.map_events), 1)


def nav(**config):
    return CameraNavigation(PositionFix(Point(0., 0.), 100., 'tp_cache', 1.), 0., speed=10.,
                            config=CameraNavConfig(units=1., minimap_endpoint=True, **config))


def feed(n, points, start):
    for i, p in enumerate(points):
        t = start+.2*i
        n.observe_minimap(PositionFix(p, t, 'minimap', 45., .6), now=t)
    return start+.2*(len(points)-1)


class StationaryEndpointModelTests(unittest.TestCase):
    target = Point(0., 0.)

    def test_three_fine_frames_after_release_confirm_endpoint(self):
        n = nav()
        n.stop_forward(100.)
        t = feed(n, [Point(1., 0.)]*5, 100.2)
        self.assertTrue(n.reached(self.target, now=t, final=True, radius=12.))
        self.assertEqual(n.arrival_kind, 'minimap_endpoint_confirmed')
        self.assertFalse(n.arrival_evidence.verified)
        self.assertFalse(n.reached(self.target, now=t, final=True, must_reach=True, radius=12.))

    def test_disabled_flag_keeps_bigmap_only_endpoint(self):
        n = CameraNavigation(PositionFix(Point(0., 0.), 100., 'tp_cache', 1.), 0., speed=10.,
                             config=CameraNavConfig(units=1.))
        n.stop_forward(100.)
        t = feed(n, [Point(1., 0.)]*5, 100.2)
        self.assertFalse(n.reached(self.target, now=t, final=True, radius=12.))

    def test_frames_while_W_held_never_count(self):
        n = nav()
        n.start_forward(100.)
        t = feed(n, [Point(1., 0.)]*5, 100.2)
        self.assertFalse(n.reached(self.target, now=t, final=True, radius=12.))
        n.stop_forward(t+.05)
        self.assertFalse(n.reached(self.target, now=t+.05, final=True, radius=12.))

    def test_jitter_outside_radius_or_stale_frames_rejected(self):
        n = nav()
        n.stop_forward(100.)
        t = feed(n, [Point(1., 0.), Point(3., 0.), Point(1., 0.), Point(3., 0.)], 100.2)
        self.assertFalse(n.reached(self.target, now=t, final=True, radius=12.))
        n = nav()
        n.stop_forward(100.)
        t = feed(n, [Point(9., 0.)]*5, 100.2)
        self.assertFalse(n.reached(self.target, now=t, final=True, radius=12.), '超出0.65半径')
        n = nav()
        n.stop_forward(100.)
        t = feed(n, [Point(1., 0.)]*5, 100.2)
        self.assertFalse(n.reached(self.target, now=t+1., final=True, radius=12.), '过期帧')

    def test_endpoint_wait_is_bounded(self):
        n = nav()
        n.stop_forward(100.)
        t = 99.8
        for _ in range(3):  # watch档需要三张一致帧才被采纳
            t += .2
            n.observe_minimap(PositionFix(Point(5., 0.), t, 'minimap', 45., .3), now=t)
        self.assertTrue(n._position_fresh(t))
        kinds = []
        while t < 100.2+n.ENDPOINT_WAIT_SECONDS+1.:
            t += .2
            n.observe_minimap(PositionFix(Point(5., 0.), t, 'minimap', 45., .3), now=t)
            kinds.append(n.decide(self.target, now=t, final=True, radius=12.).kind)
        self.assertEqual(kinds[0], 'wait')
        self.assertEqual(kinds[-1], 'reanchor')
        self.assertNotIn('reached', kinds, 'watch档粗帧不能确认终点')


class CameraSpeedPriorTests(unittest.TestCase):
    def test_runner_uses_task_camera_prior_not_fixed_camera_baseline(self):
        runner, task, physics, clock = fixture(panel_prior=907., speed_prior=lambda panel: panel*.01*3.275)
        self.assertAlmostEqual(runner.nav.speed, 907*.01*3.275)
        self.assertAlmostEqual(runner.nav.speed_model.prior_speed, 907*.01*3.275)
        motion = task._first_report['continuous_motion']
        self.assertEqual(motion['speed_prior_basis'], 'panel/100 m/s')
        self.assertEqual(runner.controller.speed, 12., '固定镜头控制器速度不被改写')

    def test_production_camera_constant_and_defaults(self):
        tree = ast.parse(TASK_PATH.read_text(encoding='utf-8'))
        task = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SpecialKiboScanTask')
        constant = next(n for n in task.body if isinstance(n, ast.Assign)
                        and any(getattr(t, 'id', None) == 'CAMERA_SPEED_MPS_PER_PANEL' for t in n.targets))
        self.assertEqual(ast.literal_eval(constant.value), .01)
        source = TASK_PATH.read_text(encoding='utf-8')
        for key in ('"停键点按S刹车": True', '"刹车点按时长(秒)": 0.12', '"终点允许小地图确认": True'):
            self.assertIn(key, source)


def synthetic_summary():
    events = [dict(event='forward_start', at=0.)]
    events += [dict(event='position_accepted', at=1.2+.3*i, x=29.7*(1.2+.3*i), y=0., tier='trusted')
               for i in range(12)]
    events += [dict(event='position_accepted', at=4.8+.3*i, x=29.7*4.8+20.*i, y=0., tier='trusted') for i in range(5)]
    events += [dict(event='turn_stop_wait_exhausted', at=6.4)]
    events += [dict(event='yaw_committed', at=7., mouse_dx=-720),
               dict(event='heading_confirmed', at=8., source='minimap_arrow+W_follow', measured_heading=48.)]
    return dict(hud_samples=[dict(speed=907)], control_settings=dict(pixels_per_degree=15.),
                pulses_time_domain='perf_counter',
                pulses=[dict(event_type='direction_end', key='W', pressed_at=0., released_at=4.8)],
                camera_steering=dict(initial_heading=0., events=events))


class LiveCalibrationToolTests(unittest.TestCase):
    def test_regression_reads_speed_coast_and_same_channel_turns(self):
        from tools.camera_live_calibration import coast_after_release, steady_speed_windows, yaw_turn_samples
        summary = synthetic_summary()
        speed = steady_speed_windows(summary)
        self.assertEqual(len(speed), 1)
        self.assertAlmostEqual(speed[0]['speed_world']/3.275/907, .01, places=4)
        coast = coast_after_release(summary)
        self.assertAlmostEqual(coast[0]['hold_seconds'], 4.8)
        self.assertAlmostEqual(coast[0]['coast_seconds'], 1.2, places=5)
        self.assertEqual(coast[0]['ended_by'], 'turn_stop_wait_exhausted')
        turn = yaw_turn_samples(summary)
        self.assertEqual(len(turn), 1)
        self.assertAlmostEqual(turn[0]['pixels_per_degree'], 15.)

    def test_report_refuses_to_write_inside_read_directory(self):
        import json
        import tempfile
        from tools.camera_live_calibration import main
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/'checkpoints'/'short_full_patrol'/'x'
            run.mkdir(parents=True)
            (run/'summary.json').write_text(json.dumps(synthetic_summary()), encoding='utf-8')
            with self.assertRaises(SystemExit):
                main([tmp, '--json', str(Path(tmp)/'report.json')])
            self.assertFalse((Path(tmp)/'report.json').exists())


if __name__ == '__main__':
    unittest.main()
