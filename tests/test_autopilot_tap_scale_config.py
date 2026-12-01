"""稳定转身倍率的设置合同；只用元数据和替身，不发送游戏输入。"""
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from skibo.server.api import Api
from skibo.server.mock_runtime import MockRuntime
from src.autopilot import (
    CAMERA_COURSE_CONFIG_KEY, PIVOT_TAP_SCALE_CONFIG_KEY, RECOVERY_CONFIG_KEY,
    SCHEME_A, SCHEME_B, SCHEME_CONFIG_KEY, TWO_STAGE_CONFIG_KEY, LEGACY_SCHEME_CONFIG_KEY,
)
from src.map.wasd_navigation import NavigationError
from src.tasks.onetime.special_kibo_scan_task import (
    CALIBRATION_STRATEGY_HYBRID, PATROL_CONTROL_CAMERA, PATROL_CONTROL_FIXED, SpecialKiboScanTask,
)


INVALID_SCALES = (True, False, None, '1.0', '', [], {}, float('nan'), float('inf'),
                  -float('inf'), 0.59, 1.61, 10**400)


class TapScaleConfigTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def task(self, *, scheme=SCHEME_B, mode=PATROL_CONTROL_CAMERA, course=True,
             two_stage=False, recovery=False, brake=True):
        task = SpecialKiboScanTask(metadata_only=True, data_root=self.root)
        task.config = {
            SCHEME_CONFIG_KEY: scheme, '巡航控制方式': mode,
            '校准策略': CALIBRATION_STRATEGY_HYBRID, '运行模式': '全地图巡航',
            CAMERA_COURSE_CONFIG_KEY: course, TWO_STAGE_CONFIG_KEY: two_stage,
            RECOVERY_CONFIG_KEY: recovery, '停键点按S刹车': brake,
        }
        task._patrol_control_settings = task._patrol_control_config()
        task._flight = Mock()
        task._patrol_deadline = float('inf')
        task._wasd_context = ()
        task._wasd_context_now = Mock(return_value=())
        task._first_check_input = Mock()
        return task

    def api(self, task, *, readonly=True):
        runtime = MockRuntime(self.root)
        self.addCleanup(runtime.shutdown)
        api = Api(runtime, self.root, readonly=readonly)
        api._meta_task = task
        api._meta_ready.set()
        return api, runtime

    def values(self, api):
        return {item['key']: item for category in api.config_schema()['categories']
                for item in category['items']}

    def disk_snapshot(self):
        return {str(path.relative_to(self.root)): path.read_bytes() if path.is_file() else None
                for path in self.root.rglob('*')}

    def test_metadata_schema_and_description(self):
        before = self.disk_snapshot()
        task = self.task()
        api, _ = self.api(task)
        self.assertEqual(PIVOT_TAP_SCALE_CONFIG_KEY, 'B转身点按时长倍率')
        self.assertNotIn(PIVOT_TAP_SCALE_CONFIG_KEY, task.config)
        self.assertEqual(task.default_config[PIVOT_TAP_SCALE_CONFIG_KEY], 1.0)
        self.assertEqual(len(self.values(api)), 79)  # 原69项＋10个独立模块选择。
        matches = [(category['key'], item) for category in api.config_schema()['categories']
                   for item in category['items'] if item['key'] == PIVOT_TAP_SCALE_CONFIG_KEY]
        self.assertEqual(len(matches), 1)
        category, item = matches[0]
        self.assertEqual(category, 'camera')
        self.assertEqual((item['type'], item['default'], item['value']), ('float', 1.0, 1.0))
        self.assertEqual((item['min'], item['max'], item['step']), (0.6, 1.6, 0.05))
        for phrase in ('历史短按转身试验参数', '保存兼容', '当前巡航不消费', '设置页已隐藏'):
            self.assertIn(phrase, item['desc'])
        self.assertEqual(self.disk_snapshot(), before)

    def test_all_production_combinations_ignore_saved_scale(self):
        for scheme, mode, course, two_stage, recovery in product(
                (SCHEME_A, SCHEME_B), (PATROL_CONTROL_CAMERA, PATROL_CONTROL_FIXED),
                (False, True), (False, True), (False, True)):
            with self.subTest(scheme=scheme, mode=mode, course=course,
                              two_stage=two_stage, recovery=recovery):
                task = self.task(scheme=scheme, mode=mode, course=course,
                                 two_stage=two_stage, recovery=recovery)
                if scheme == SCHEME_A:
                    task.config[LEGACY_SCHEME_CONFIG_KEY] = True
                task._patrol_tap_scale_snapshot = 1.2
                task.config[PIVOT_TAP_SCALE_CONFIG_KEY] = 'unused'
                task._patrol_validate_scheme()
                self.assertIsNone(task._patrol_tap_scale_snapshot)
                task._patrol_budget()
                self.assertEqual(task._flight.mock_calls, [])
                task._first_check_input.assert_called_once_with('short patrol')

    def test_missing_and_invalid_unused_values_do_not_block_navigation(self):
        for brake in (False, True):
            for scale in (0.6, 0.86, 1, 1.6, *INVALID_SCALES):
                with self.subTest(brake=brake, scale=scale):
                    task = self.task(brake=brake)
                    task.config[PIVOT_TAP_SCALE_CONFIG_KEY] = scale
                    task._patrol_validate_scheme()
                    self.assertIsNone(task._patrol_tap_scale_snapshot)
                    self.assertIs(task.config[PIVOT_TAP_SCALE_CONFIG_KEY], scale)
                    self.assertIs(task.config['停键点按S刹车'], brake)
                    self.assertEqual(task._flight.mock_calls, [])

    def test_unused_scale_changes_and_removal_do_not_stop_navigation(self):
        task = self.task()
        task._patrol_validate_scheme()
        for value in (.86, 1., 1.6, *INVALID_SCALES):
            task.config[PIVOT_TAP_SCALE_CONFIG_KEY] = value
            task._patrol_budget()
        del task.config[PIVOT_TAP_SCALE_CONFIG_KEY]
        task._patrol_budget()
        self.assertIsNone(task._patrol_tap_scale_snapshot)
        self.assertEqual(task._flight.mock_calls, [])

    def test_api_strict_values_reset_and_readonly_preserve_other_settings(self):
        for readonly in (False, True):
            with self.subTest(readonly=readonly):
                task = self.task(brake=False)
                original = dict(task.config)
                api, _ = self.api(task, readonly=readonly)
                before = self.disk_snapshot()
                for value in (0.6, 0.86, 1, 1.6):
                    result = api.config_set(PIVOT_TAP_SCALE_CONFIG_KEY, value)
                    self.assertTrue(result['ok'])
                    self.assertIs(result['readonly'], readonly)
                    self.assertEqual(result['value'], value)
                    self.assertIs(type(result['value']), float)
                    self.assertEqual(self.values(api)[PIVOT_TAP_SCALE_CONFIG_KEY]['value'], value)
                config_before_invalid, override_before_invalid = dict(task.config), dict(api._override)
                for value in INVALID_SCALES:
                    result = api.config_set(PIVOT_TAP_SCALE_CONFIG_KEY, value)
                    self.assertFalse(result['ok'])
                    self.assertIn('有限数值', result['error'])
                    self.assertEqual(task.config, config_before_invalid)
                    self.assertEqual(api._override, override_before_invalid)
                self.assertTrue(api.config_reset(PIVOT_TAP_SCALE_CONFIG_KEY)['ok'])
                self.assertEqual(self.values(api)[PIVOT_TAP_SCALE_CONFIG_KEY]['value'], 1.0)
                self.assertEqual({key: value for key, value in task.config.items()
                                  if key != PIVOT_TAP_SCALE_CONFIG_KEY}, original)
                if readonly:
                    self.assertEqual(task.config, original)
                self.assertEqual(self.disk_snapshot(), before)

    def test_active_or_unknown_runtime_locks_api_set_and_reset(self):
        for readonly in (False, True):
            task = self.task()
            api, runtime = self.api(task, readonly=readonly)
            self.assertTrue(api.config_set(PIVOT_TAP_SCALE_CONFIG_KEY, 0.86)['ok'])
            original_config, original_override = dict(task.config), dict(api._override)
            for state in ('enabled', 'running', 'paused', 'unknown'):
                with self.subTest(readonly=readonly, state=state):
                    snapshot = ({'side_effect': RuntimeError('状态不可用')} if state == 'unknown'
                                else {'return_value': {state: True}})
                    with patch.object(runtime, 'snapshot', **snapshot):
                        results = (api.config_set(PIVOT_TAP_SCALE_CONFIG_KEY, 1.2),
                                   api.config_reset(PIVOT_TAP_SCALE_CONFIG_KEY), api.config_reset())
                    for result in results:
                        self.assertFalse(result['ok'])
                        self.assertIn('无法确认任务状态' if state == 'unknown' else '停止后', result['error'])
                    self.assertEqual(task.config, original_config)
                    self.assertEqual(api._override, original_override)


if __name__ == '__main__':
    unittest.main()
