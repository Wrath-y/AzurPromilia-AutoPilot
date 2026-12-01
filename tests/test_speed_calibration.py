"""P0速度先验：显式配置生效，HUD仅记本轮；历史文件只读保留。"""
import ast
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.map.wasd_navigation import NavigationError
from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask as Task


class _Harness:
    SPEED_REFERENCE_FILE = Task.SPEED_REFERENCE_FILE

    def __init__(self, root, *, configured=894, mount='mount-A'):
        self.storage_root = root
        self.config = {'飞行速度(单位)': configured}
        self._first_report = {}
        self._patrol_units = 3.2768
        self._wasd_context = SimpleNamespace(speed_id=mount)
        self.logs = []
        self.infos = {}

    def log_info(self, message, *args, **kwargs):
        self.logs.append(str(message))

    def info_set(self, key, value):
        self.infos[key] = value


for _name in ('_speed_reference_path', '_patrol_reference_speed', '_patrol_start_speed', '_note_measured_speed'):
    setattr(_Harness, _name, getattr(Task, _name))


class SpeedReferenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / 'flight_speed_reference.json'

    def history(self, **changes):
        value = dict(schema=1, observed_peak=1628, last_observed=257, mount='mount-A')
        value.update(changes)
        self.path.write_text(json.dumps(value), encoding='utf-8')
        return self.path.read_bytes()

    def test_legacy_peak_does_not_override_either_explicit_speed(self):
        original = self.history()
        for configured in (894, 907):
            task = _Harness(self.root, configured=configured)
            self.assertEqual(task._patrol_start_speed(task._first_report), configured)
            self.assertEqual(task._first_report['speed_source'],
                             dict(source='config', value=float(configured), policy='configured-speed-v1'))
            self.assertEqual(task._first_report['speed_reference']['observed_peak'], 1628)
            self.assertFalse(task._first_report['speed_reference']['adopted'])
            self.assertIn('HUD不自动覆盖', task.infos['速度来源'])
        self.assertEqual(self.path.read_bytes(), original)

    def test_hud_observations_never_write_or_mutate_controller(self):
        task = _Harness(self.root)
        task._patrol_controller = SimpleNamespace(speed=42.44)
        for value in (894, 1628, 257):
            task._note_measured_speed(value)
        self.assertEqual(task._first_report['measured_speed_samples'], [894, 1628, 257])
        self.assertEqual(task._patrol_controller.speed, 42.44)
        self.assertEqual(task.config, {'飞行速度(单位)': 894})
        self.assertFalse(self.path.exists())
        self.assertFalse(hasattr(Task, '_persist_speed_reference'))

    def test_current_and_later_routes_and_runs_do_not_inherit_hud_peak(self):
        original = self.history()
        task = _Harness(self.root)
        for value in (1628, 1628, 257):
            task._note_measured_speed(value)
        for report in (task._first_report, {}):
            self.assertEqual(task._patrol_start_speed(report), 894)
            self.assertEqual(report['speed_source']['value'], 894)
        later = _Harness(self.root)
        self.assertEqual(later._patrol_start_speed(later._first_report), 894)
        self.assertEqual(self.path.read_bytes(), original)

    def test_other_mount_history_is_still_not_adopted(self):
        original = self.history(mount='another-mount')
        task = _Harness(self.root)
        self.assertIsNone(task._patrol_reference_speed())
        self.assertFalse(task._first_report['speed_reference']['adopted'])
        self.assertEqual(self.path.read_bytes(), original)

    def test_invalid_or_large_history_is_kept_without_blocking_configured_speed(self):
        for raw in ('broken', '[]', '{"observed_peak": null}', '{"observed_peak": true}', 'x'*8193):
            with self.subTest(raw=raw[:30]):
                self.path.write_text(raw, encoding='utf-8')
                task = _Harness(self.root)
                self.assertEqual(task._patrol_start_speed(task._first_report), 894)
                self.assertEqual(task._first_report['speed_reference']['status'], 'ignored_invalid')
                self.assertEqual(self.path.read_text(encoding='utf-8'), raw)

    def test_absent_history_is_not_created(self):
        task = _Harness(self.root)
        self.assertEqual(task._patrol_start_speed(task._first_report), 894)
        self.assertEqual(task._first_report['speed_reference']['status'], 'not_found')
        self.assertEqual(list(self.root.iterdir()), [])

    def test_invalid_samples_never_enter_report(self):
        task = _Harness(self.root)
        for value in (None, True, False, 0, -5, math.nan, math.inf, '894', 10**400):
            task._note_measured_speed(value)
        self.assertEqual(task._first_report, {})
        self.assertFalse(self.path.exists())

    def test_invalid_configured_speed_fails_instead_of_adopting_history(self):
        original = self.history()
        for value in (None, True, 0, .5, -1, math.nan, math.inf, '894', 10000, 10**400):
            task = _Harness(self.root, configured=value)
            with self.assertRaisesRegex(NavigationError, '飞行速度'):
                task._patrol_start_speed(task._first_report)
        self.assertEqual(self.path.read_bytes(), original)

    def test_actual_route_controller_uses_selected_speed(self):
        # 抽取生产启动片段，避免运行TP、截图或输入；不复制速度选择实现。
        source = Path(__file__).resolve().parents[1]/'src/tasks/onetime/special_kibo_scan_task.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'SpecialKiboScanTask')
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_run_short_patrol')
        calls = [node for node in ast.walk(method) if isinstance(node, ast.Assign)
                 and isinstance(node.value, ast.Call)
                 and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == '_patrol_start_speed']
        self.assertEqual(len(calls), 1)
        controller = next(node for node in ast.walk(method) if isinstance(node, ast.Assign)
                          and isinstance(node.value, ast.Call)
                          and isinstance(node.value.func, ast.Name) and node.value.func.id == 'CruiseTestController')
        block = ast.fix_missing_locations(ast.Module(body=[calls[0], controller], type_ignores=[]))
        original = self.history()
        for configured in (894, 907):
            task = _Harness(self.root, configured=configured)
            task._speed_gain = lambda report: 1.
            captured = []
            namespace = dict(self=task, report=task._first_report, pulse_used=.35,
                world_map=SimpleNamespace(boundary=[], holes=[]),
                CruiseTestController=lambda **kwargs: captured.append(kwargs))
            exec(compile(block, str(source), 'exec'), namespace)
            self.assertEqual(captured[0]['speed_input'], configured)
            self.assertEqual(task._first_report['speed_source']['value'], configured)
        self.assertEqual(self.path.read_bytes(), original)


class MismatchWarningTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_warns_after_three_samples_without_saving_reference(self):
        task = _Harness(self.root, configured=500)
        for value in (894, 894, 894):
            task._note_measured_speed(value)
        self.assertIn('speed_mismatch', task._first_report)
        self.assertTrue(any('HUD观测未写入下次启动先验' in message for message in task.logs))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_no_warning_when_close(self):
        task = _Harness(self.root)
        for value in (894, 900, 880):
            task._note_measured_speed(value)
        self.assertNotIn('speed_mismatch', task._first_report)

    def test_warning_fires_once(self):
        task = _Harness(self.root, configured=500)
        for _ in range(6):
            task._note_measured_speed(894)
        self.assertEqual(len([message for message in task.logs if '偏离' in message]), 1)


if __name__ == '__main__':
    unittest.main()
