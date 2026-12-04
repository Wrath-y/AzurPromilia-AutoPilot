import unittest
from types import SimpleNamespace

from src.map.patrol_routes import validate_route
from src.tasks.combat_farm import DEFAULT_FARM_ACTIONS, execute_farm_action, normalize_farm_actions


class _FakeClock:
    def __init__(self):
        self.t = 100.0

    def perf_counter(self):
        return self.t

    def sleep(self, dt):
        self.t += max(0.0, float(dt))


class _FakeFlight:
    def __init__(self, clock):
        self.clock = clock
        self.events = []
        self.released = 0

    def release_all(self):
        self.released += 1

    def camera_yaw(self, pixels, *, screen_guard=None):
        if callable(screen_guard):
            screen_guard()
        self.events.append(('yaw', int(pixels)))

    def start_direction(self, key, *, screen_guard=None):
        if callable(screen_guard):
            screen_guard()
        self.events.append(('move_start', key))
        return True

    def stop_direction(self):
        self.events.append(('move_stop', None))

    def hold(self, key, duration, *, screen_guard=None):
        if callable(screen_guard):
            screen_guard()
        self.events.append(('key', key))
        self.clock.sleep(duration)


class TestV81CombatFarm(unittest.TestCase):
    def test_route_schema_roundtrip_combat_fields(self):
        raw = {
            'id': 'farm-test',
            'name': '蝴蝶刷怪测试',
            'actions_version': 1,
            'waypoints': [
                {'id': 'w0', 'x': -1219.1, 'y': 824.4, 'name': '起点', 'ground_arrival': True, 'actions': []},
                {
                    'id': 'w1', 'x': -1140.0, 'y': 545.0, 'name': '聚集区', 'ground_arrival': True,
                    'must_reach': True, 'actions': [],
                    'farm_seconds': 18.0, 'farm_mode': 'orbit',
                    'farm_actions': ['e', 'r', 'lmb', 'lmb'], 'farm_target': '浮蝶 / 幻蝶',
                },
            ],
        }
        parsed = validate_route(raw)
        out = parsed.to_dict()
        w1 = out['waypoints'][1]
        self.assertEqual(w1['farm_seconds'], 18.0)
        self.assertEqual(w1['farm_mode'], 'orbit')
        self.assertEqual(w1['farm_actions'], ['e', 'r', 'lmb', 'lmb'])
        self.assertEqual(w1['farm_target'], '浮蝶 / 幻蝶')

    def test_orbit_mode_loops_default_e_r_lmb_and_moves(self):
        clk = _FakeClock()
        flight = _FakeFlight(clk)
        clicks = []
        pixel_clicks = []
        task = SimpleNamespace(
            _flight=flight,
            _patrol_budget=lambda: None,
            click=lambda x, y: pixel_clicks.append((x, y)),
            click_relative=lambda rx, ry: clicks.append((rx, ry)),
        )
        res = execute_farm_action(
            task, seconds=2.5, mode='orbit', actions=list(DEFAULT_FARM_ACTIONS),
            target='浮蝶', clock=clk.perf_counter, sleeper=clk.sleep,
        )
        self.assertTrue(res.ok)
        self.assertGreaterEqual(res.cycles, 1)
        self.assertGreater(len(clicks), 0)
        self.assertEqual(clicks[0], (0.5, 0.5))
        self.assertEqual(pixel_clicks, [])
        keys = [v for k, v in flight.events if k == 'key']
        self.assertIn('e', keys)
        self.assertIn('r', keys)
        self.assertTrue(any(k == 'move_start' for k, _ in flight.events))
        self.assertTrue(any(k == 'yaw' for k, _ in flight.events))
        self.assertGreaterEqual(flight.released, 2)

    def test_spot_mode_custom_action_loop_without_orbit_walk(self):
        clk = _FakeClock()
        flight = _FakeFlight(clk)
        clicks = []
        task = SimpleNamespace(
            _flight=flight,
            _patrol_budget=lambda: None,
            click_relative=lambda rx, ry: clicks.append((rx, ry)),
        )
        res = execute_farm_action(
            task, seconds=1.5, mode='spot', actions=['lmb', 'e', 'r'],
            target='幻蝶', clock=clk.perf_counter, sleeper=clk.sleep,
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.action_sequence, ['lmb', 'e', 'r'])
        self.assertFalse(any(k == 'move_start' for k, _ in flight.events))
        self.assertGreater(len(clicks), 0)

    def test_guard_interrupt_releases_all_keys(self):
        clk = _FakeClock()
        flight = _FakeFlight(clk)
        calls = {'n': 0}

        def guard():
            calls['n'] += 1
            if calls['n'] >= 4:
                raise RuntimeError('guard_stop')

        task = SimpleNamespace(_flight=flight, _patrol_budget=lambda: None, click_relative=lambda rx, ry: None)
        with self.assertRaises(RuntimeError):
            execute_farm_action(
                task, seconds=10.0, mode='orbit', screen_guard=guard,
                clock=clk.perf_counter, sleeper=clk.sleep,
            )
        self.assertGreaterEqual(flight.released, 2)

    def test_screen_guard_false_aborts_and_returns_not_ok(self):
        clk = _FakeClock()
        flight = _FakeFlight(clk)
        clicks = []
        task = SimpleNamespace(
            _flight=flight,
            _patrol_budget=lambda: None,
            click_relative=lambda rx, ry: clicks.append((rx, ry)),
        )
        res = execute_farm_action(
            task, seconds=5.0, mode='orbit', screen_guard=lambda: False,
            clock=clk.perf_counter, sleeper=clk.sleep,
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.reason, 'screen_guard_rejected')
        self.assertEqual(res.actions_executed, 0)
        self.assertEqual(clicks, [])
        self.assertGreaterEqual(flight.released, 2)

    def test_input_rejection_returns_not_ok_without_counting_action(self):
        clk = _FakeClock()
        flight = _FakeFlight(clk)
        flight.hold = lambda key, duration, screen_guard=None: False
        task = SimpleNamespace(
            _flight=flight,
            _patrol_budget=lambda: None,
            click_relative=lambda rx, ry: True,
        )
        res = execute_farm_action(
            task, seconds=5.0, mode='spot', actions=['e', 'lmb'],
            clock=clk.perf_counter, sleeper=clk.sleep,
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.reason, 'input_rejected')
        self.assertEqual(res.actions_executed, 0)
        self.assertGreaterEqual(flight.released, 2)

    def test_outer_patrol_waypoint_farm_does_not_mark_done_on_guard_reject(self):
        import tempfile
        from pathlib import Path
        from src.map.wasd_navigation import NavigationError
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask

        clk = _FakeClock()
        flight = _FakeFlight(clk)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            task = SpecialKiboScanTask.__new__(SpecialKiboScanTask)
            task._flight = flight
            task._first_report = {}
            task._patrol_ground_guard = lambda: False
            task._patrol_budget = lambda: None
            task._first_stage = lambda msg: None
            task.logs = []
            task.log_info = lambda msg, **kw: task.logs.append(msg)
            task.click_relative = lambda rx, ry: True
            # Override storage_root property via subclass for test isolation
            class _StubTask(SpecialKiboScanTask):
                @property
                def storage_root(self):
                    return root
            task.__class__ = _StubTask

            entry = {'name': '蝴蝶聚集区', 'farm_seconds': 5.0, 'farm_mode': 'orbit'}
            with self.assertRaises(NavigationError):
                task._patrol_waypoint_farm(entry, 1)
            self.assertNotIn(1, getattr(task, '_patrol_farm_done', set()))
            recs = task._first_report.get('farm_actions', [])
            self.assertEqual(len(recs), 1)
            self.assertFalse(recs[0]['ok'])
            self.assertEqual(recs[0]['reason'], 'screen_guard_rejected')
            self.assertEqual(recs[0]['actions_executed'], 0)
            self.assertTrue(any('未完成转圈刷怪' in m for m in task.logs))
            self.assertFalse(any(' 完成转圈刷怪' in m for m in task.logs))

    def test_normalize_farm_actions_aliases(self):
        self.assertEqual(normalize_farm_actions(['左键', 'E', 'R', 'invalid']), ('lmb', 'e', 'r'))


if __name__ == '__main__':
    unittest.main()
