"""预测偏航恢复的配置契约；仅元数据、MockRuntime 与临时目录，不创建游戏输入。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from skibo.server.api import Api
from skibo.server.mock_runtime import MockRuntime
from src.autopilot import (
    RECOVERY_CONFIG_KEY, SCHEME_A, SCHEME_B, SCHEME_CONFIG_KEY, TWO_STAGE_CONFIG_KEY,
    LEGACY_SCHEME_CONFIG_KEY, config_label,
)
from src.map.wasd_navigation import NavigationError
from src.tasks.onetime.special_kibo_scan_task import (
    CALIBRATION_STRATEGY_HYBRID, PATROL_CONTROL_CAMERA, PATROL_CONTROL_FIXED, SpecialKiboScanTask,
)


class RecoveryConfigTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def task(self, *, scheme=SCHEME_B, mode=PATROL_CONTROL_CAMERA):
        task = SpecialKiboScanTask(metadata_only=True, data_root=self.root)
        task.config = {
            SCHEME_CONFIG_KEY: scheme, '巡航控制方式': mode,
            '校准策略': CALIBRATION_STRATEGY_HYBRID, '运行模式': '全地图巡航',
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

    def test_default_schema_and_combination_description_are_readonly(self):
        before = self.disk_snapshot()
        task = self.task()
        self.assertEqual(RECOVERY_CONFIG_KEY, 'B预测偏航恢复')
        self.assertIs(task.default_config[RECOVERY_CONFIG_KEY], False)
        self.assertEqual(task.config_type[RECOVERY_CONFIG_KEY], {'type': 'bool'})
        self.assertNotIn(RECOVERY_CONFIG_KEY, task.config)
        api, _ = self.api(task)
        matches = [(category['key'], item) for category in api.config_schema()['categories']
                   for item in category['items'] if item['key'] == RECOVERY_CONFIG_KEY]
        self.assertEqual(len(matches), 1)
        category, item = matches[0]
        self.assertEqual(category, 'camera')
        self.assertEqual(item['type'], 'bool')
        self.assertIs(item['default'], False)
        self.assertIs(item['value'], False)
        for phrase in ('仅A转镜头+W', 'S刹车', '原转弯', '直段', '响应证据',
                       '连续大折返', '可能增加耗时', '不保证改善', 'C/WASD'):
            self.assertIn(phrase, item['desc'])
        self.assertIn('单独开启时沿用原两阶段试用', task.config_description[TWO_STAGE_CONFIG_KEY])
        self.assertIn('1.8秒/12米', task.config_description[TWO_STAGE_CONFIG_KEY])
        self.assertEqual(self.disk_snapshot(), before)

    def test_api_enable_reset_preserves_two_stage_and_readonly_boundaries(self):
        for readonly in (True, False):
            for two_stage in (False, True):
                with self.subTest(readonly=readonly, two_stage=two_stage):
                    task = self.task()
                    task.config[TWO_STAGE_CONFIG_KEY] = two_stage
                    original = dict(task.config)
                    api, _ = self.api(task, readonly=readonly)
                    before = self.disk_snapshot()
                    result = api.config_set(RECOVERY_CONFIG_KEY, True)
                    self.assertTrue(result['ok'])
                    self.assertIs(result['readonly'], readonly)
                    self.assertIs(self.values(api)[RECOVERY_CONFIG_KEY]['value'], True)
                    self.assertIs(self.values(api)[TWO_STAGE_CONFIG_KEY]['value'], two_stage)
                    if readonly:
                        self.assertEqual(task.config, original)
                    else:
                        self.assertIs(task.config[RECOVERY_CONFIG_KEY], True)
                    self.assertTrue(api.config_reset(RECOVERY_CONFIG_KEY)['ok'])
                    self.assertIs(self.values(api)[RECOVERY_CONFIG_KEY]['value'], False)
                    self.assertIs(self.values(api)[TWO_STAGE_CONFIG_KEY]['value'], two_stage)
                    self.assertEqual(self.disk_snapshot(), before)
                    if readonly:
                        self.assertEqual(task.config, original)
                    else:
                        self.assertIs(task.config[RECOVERY_CONFIG_KEY], False)

    def test_active_or_unknown_runtime_rejects_set_and_reset(self):
        for readonly in (True, False):
            task = self.task()
            api, runtime = self.api(task, readonly=readonly)
            self.assertTrue(api.config_set(RECOVERY_CONFIG_KEY, True)['ok'])
            original_config = dict(task.config)
            original_override = dict(api._override)
            before = self.disk_snapshot()
            for state in ('enabled', 'running', 'paused', 'unknown'):
                with self.subTest(readonly=readonly, state=state):
                    snapshot = ({'side_effect': RuntimeError('状态不可用')} if state == 'unknown'
                                else {'return_value': {state: True}})
                    with patch.object(runtime, 'snapshot', **snapshot):
                        results = (api.config_set(RECOVERY_CONFIG_KEY, False),
                                   api.config_reset(RECOVERY_CONFIG_KEY), api.config_reset())
                    for result in results:
                        self.assertFalse(result['ok'])
                        self.assertIn('无法确认任务状态' if state == 'unknown' else '停止后', result['error'])
                    self.assertEqual(task.config, original_config)
                    self.assertEqual(api._override, original_override)
                    self.assertEqual(self.disk_snapshot(), before)

    def test_missing_key_and_all_bool_combinations_have_independent_snapshots(self):
        for two_stage in (False, True):
            for recovery in (None, False, True):
                with self.subTest(two_stage=two_stage, recovery=recovery):
                    task = self.task()
                    task.config[TWO_STAGE_CONFIG_KEY] = two_stage
                    if recovery is not None:
                        task.config[RECOVERY_CONFIG_KEY] = recovery
                    task._patrol_validate_scheme()
                    self.assertIs(task._patrol_two_stage_snapshot, two_stage)
                    self.assertIs(task._patrol_recovery_snapshot, recovery is True)
                    self.assertEqual(task._flight.mock_calls, [])

    def test_camera_b_rejects_non_bool_recovery_before_inputs(self):
        for two_stage in (False, True):
            for value in ('true', 1, 0, 1.0, None, {}, []):
                with self.subTest(two_stage=two_stage, value=value):
                    task = self.task()
                    task.config.update({TWO_STAGE_CONFIG_KEY: two_stage, RECOVERY_CONFIG_KEY: value})
                    with self.assertRaisesRegex(NavigationError, 'A预测偏航恢复必须是布尔值'):
                        task._patrol_validate_scheme()
                    self.assertIsNone(task._patrol_recovery_snapshot)
                    self.assertEqual(task._flight.mock_calls, [])

    def test_recovery_requires_brake_and_preserves_two_stage_brake_validation(self):
        for two_stage, recovery in ((False, True), (True, False), (True, True)):
            for brake in (False, 1, 'true', None):
                with self.subTest(two_stage=two_stage, recovery=recovery, brake=brake):
                    task = self.task()
                    task.config.update({TWO_STAGE_CONFIG_KEY: two_stage, RECOVERY_CONFIG_KEY: recovery,
                                        '停键点按S刹车': brake})
                    key = TWO_STAGE_CONFIG_KEY if two_stage else RECOVERY_CONFIG_KEY
                    with self.assertRaisesRegex(NavigationError, f'{config_label(key)}需要开启停键点按S刹车'):
                        task._patrol_validate_scheme()
                    self.assertEqual(task._flight.mock_calls, [])
        task = self.task()
        task.config['停键点按S刹车'] = False
        task._patrol_validate_scheme()
        self.assertIs(task._patrol_recovery_snapshot, False)
        self.assertIs(task._patrol_two_stage_snapshot, False)

    def test_a_and_wasd_ignore_b_flags_and_clear_their_snapshots(self):
        for scheme, mode in ((SCHEME_A, PATROL_CONTROL_CAMERA),
                             (SCHEME_A, PATROL_CONTROL_FIXED), (SCHEME_B, PATROL_CONTROL_FIXED)):
            with self.subTest(scheme=scheme, mode=mode):
                task = self.task(scheme=scheme, mode=mode)
                if scheme == SCHEME_A:
                    task.config[LEGACY_SCHEME_CONFIG_KEY] = True
                task.config.update({TWO_STAGE_CONFIG_KEY: 'unused', RECOVERY_CONFIG_KEY: 'unused',
                                    '停键点按S刹车': False})
                task._patrol_two_stage_snapshot = True
                task._patrol_recovery_snapshot = True
                task._patrol_validate_scheme()
                self.assertIsNone(task._patrol_two_stage_snapshot)
                self.assertIsNone(task._patrol_recovery_snapshot)
                task.config[RECOVERY_CONFIG_KEY] = None
                task._patrol_budget()
                self.assertEqual(task._flight.mock_calls, [])
                task._first_check_input.assert_called_once_with('short patrol')

    def test_recovery_changes_release_and_abort_during_preparation_or_budget_checks(self):
        for checked_budget in (False, True):
            for two_stage in (False, True):
                for enabled, changed in ((False, True), (True, False), (False, 0), (True, 1), (True, None)):
                    with self.subTest(checked_budget=checked_budget, two_stage=two_stage,
                                      enabled=enabled, changed=changed):
                        task = self.task()
                        task.config.update({TWO_STAGE_CONFIG_KEY: two_stage, RECOVERY_CONFIG_KEY: enabled})
                        task._patrol_validate_scheme()
                        if checked_budget:
                            task._patrol_budget()
                            task._first_check_input.reset_mock()
                        task.config[RECOVERY_CONFIG_KEY] = changed
                        with self.assertRaisesRegex(NavigationError, 'A预测偏航恢复已变更'):
                            task._patrol_budget()
                        task._flight.release_all.assert_called_once_with()
                        task._first_check_input.assert_not_called()
                        self.assertIs(task._patrol_recovery_snapshot, enabled)

    def test_removing_enabled_recovery_or_changing_two_stage_also_aborts(self):
        task = self.task()
        task.config[RECOVERY_CONFIG_KEY] = True
        task._patrol_validate_scheme()
        del task.config[RECOVERY_CONFIG_KEY]
        with self.assertRaisesRegex(NavigationError, 'A预测偏航恢复已变更'):
            task._patrol_budget()
        task._flight.release_all.assert_called_once_with()
        for recovery in (False, True):
            task = self.task()
            task.config[RECOVERY_CONFIG_KEY] = recovery
            task._patrol_validate_scheme()
            task.config[TWO_STAGE_CONFIG_KEY] = True
            with self.assertRaisesRegex(NavigationError, 'A大角两阶段转向已变更'):
                task._patrol_budget()
            task._flight.release_all.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
