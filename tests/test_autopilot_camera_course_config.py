"""实测航迹镜头纠正的设置契约；仅元数据、MockRuntime 和临时目录，不发送游戏输入。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from skibo.server.api import Api
from skibo.server.mock_runtime import MockRuntime
from src.autopilot import (
    CAMERA_COURSE_CONFIG_KEY, RECOVERY_CONFIG_KEY, SCHEME_A, SCHEME_B,
    SCHEME_CONFIG_KEY, TWO_STAGE_CONFIG_KEY, LEGACY_SCHEME_CONFIG_KEY, config_label,
)
from src.map.wasd_navigation import NavigationError
from src.tasks.onetime.special_kibo_scan_task import (
    CALIBRATION_STRATEGY_HYBRID, PATROL_CONTROL_CAMERA, PATROL_CONTROL_FIXED, SpecialKiboScanTask,
)


class CameraCourseConfigTests(unittest.TestCase):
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

    def test_metadata_defaults_and_schema_are_readonly(self):
        before = self.disk_snapshot()
        task = self.task()
        api, _ = self.api(task)
        self.assertEqual(CAMERA_COURSE_CONFIG_KEY, 'B实测航迹镜头纠正')
        self.assertIs(task.default_config[CAMERA_COURSE_CONFIG_KEY], False)
        self.assertEqual(task.config_type[CAMERA_COURSE_CONFIG_KEY], {'type': 'bool'})
        self.assertNotIn(CAMERA_COURSE_CONFIG_KEY, task.config)
        matches = [(category['key'], item) for category in api.config_schema()['categories']
                   for item in category['items'] if item['key'] == CAMERA_COURSE_CONFIG_KEY]
        self.assertEqual(len(matches), 1)
        category, item = matches[0]
        self.assertEqual(category, 'camera')
        self.assertEqual(item['type'], 'bool')
        self.assertIs(item['default'], False)
        self.assertIs(item['value'], False)
        for phrase in ('仅A转镜头+W', '持续W', '箭头和SIFT航迹稳定一致', '镜头近期少动',
                       '不改PPD', '不要求S刹车', '建议关闭A大角两阶段转向和A预测偏航恢复',
                       '不保证实机收益', 'C/WASD'):
            self.assertIn(phrase, item['desc'])
        self.assertEqual(self.disk_snapshot(), before)

    def test_api_enable_reset_preserves_old_flags_and_readonly_boundaries(self):
        for readonly in (True, False):
            with self.subTest(readonly=readonly):
                task = self.task()
                task.config.update({TWO_STAGE_CONFIG_KEY: True, RECOVERY_CONFIG_KEY: True})
                original = dict(task.config)
                api, _ = self.api(task, readonly=readonly)
                before = self.disk_snapshot()
                result = api.config_set(CAMERA_COURSE_CONFIG_KEY, True)
                self.assertTrue(result['ok'])
                self.assertIs(result['readonly'], readonly)
                self.assertIs(self.values(api)[CAMERA_COURSE_CONFIG_KEY]['value'], True)
                if readonly:
                    self.assertEqual(task.config, original)
                else:
                    self.assertIs(task.config[CAMERA_COURSE_CONFIG_KEY], True)
                self.assertTrue(api.config_reset(CAMERA_COURSE_CONFIG_KEY)['ok'])
                values = self.values(api)
                self.assertIs(values[CAMERA_COURSE_CONFIG_KEY]['value'], False)
                for key in (TWO_STAGE_CONFIG_KEY, RECOVERY_CONFIG_KEY):
                    self.assertIs(values[key]['value'], True)
                if readonly:
                    self.assertEqual(task.config, original)
                else:
                    self.assertIs(task.config[CAMERA_COURSE_CONFIG_KEY], False)
                self.assertEqual(self.disk_snapshot(), before)

    def test_active_or_unknown_runtime_rejects_set_and_reset(self):
        for readonly in (True, False):
            task = self.task()
            api, runtime = self.api(task, readonly=readonly)
            self.assertTrue(api.config_set(CAMERA_COURSE_CONFIG_KEY, True)['ok'])
            original_config = dict(task.config)
            original_override = dict(api._override)
            before = self.disk_snapshot()
            for state in ('enabled', 'running', 'paused', 'unknown'):
                with self.subTest(readonly=readonly, state=state):
                    snapshot = ({'side_effect': RuntimeError('状态不可用')} if state == 'unknown'
                                else {'return_value': {state: True}})
                    with patch.object(runtime, 'snapshot', **snapshot):
                        results = (api.config_set(CAMERA_COURSE_CONFIG_KEY, False),
                                   api.config_reset(CAMERA_COURSE_CONFIG_KEY), api.config_reset())
                    for result in results:
                        self.assertFalse(result['ok'])
                        self.assertIn('无法确认任务状态' if state == 'unknown' else '停止后', result['error'])
                    self.assertEqual(task.config, original_config)
                    self.assertEqual(api._override, original_override)
                    self.assertEqual(self.disk_snapshot(), before)

    def test_missing_key_defaults_off_and_bool_snapshots_are_independent(self):
        for two_stage in (False, True):
            for recovery in (False, True):
                for course in (None, False, True):
                    with self.subTest(two_stage=two_stage, recovery=recovery, course=course):
                        task = self.task()
                        task.config.update({TWO_STAGE_CONFIG_KEY: two_stage, RECOVERY_CONFIG_KEY: recovery})
                        if course is not None:
                            task.config[CAMERA_COURSE_CONFIG_KEY] = course
                        task._patrol_validate_scheme()
                        self.assertIs(task._patrol_camera_course_snapshot, course is True)
                        self.assertIs(task._patrol_two_stage_snapshot, two_stage)
                        self.assertIs(task._patrol_recovery_snapshot, recovery)
                        self.assertEqual(task._flight.mock_calls, [])

    def test_camera_b_rejects_non_bool_before_inputs(self):
        for value in ('true', '', 0, 1, 0.0, None, {}, []):
            with self.subTest(value=value):
                task = self.task()
                task.config[CAMERA_COURSE_CONFIG_KEY] = value
                with self.assertRaisesRegex(NavigationError, 'A实测航迹镜头纠正必须是布尔值'):
                    task._patrol_validate_scheme()
                self.assertIsNone(task._patrol_camera_course_snapshot)
                self.assertEqual(task._flight.mock_calls, [])

    def test_course_does_not_require_brake_but_old_trials_still_do(self):
        for brake in (False, True):
            with self.subTest(brake=brake):
                task = self.task()
                task.config.update({CAMERA_COURSE_CONFIG_KEY: True, '停键点按S刹车': brake})
                task._patrol_validate_scheme()
                self.assertIs(task._patrol_camera_course_snapshot, True)
                self.assertEqual(task._flight.mock_calls, [])
        for key in (TWO_STAGE_CONFIG_KEY, RECOVERY_CONFIG_KEY):
            with self.subTest(old_trial=key):
                task = self.task()
                task.config.update({CAMERA_COURSE_CONFIG_KEY: True, key: True, '停键点按S刹车': False})
                with self.assertRaisesRegex(NavigationError, f'{config_label(key)}需要开启停键点按S刹车'):
                    task._patrol_validate_scheme()
                self.assertEqual(task._flight.mock_calls, [])

    def test_a_and_wasd_ignore_course_and_clear_snapshot(self):
        for scheme, mode in ((SCHEME_A, PATROL_CONTROL_CAMERA),
                             (SCHEME_A, PATROL_CONTROL_FIXED), (SCHEME_B, PATROL_CONTROL_FIXED)):
            with self.subTest(scheme=scheme, mode=mode):
                task = self.task(scheme=scheme, mode=mode)
                if scheme == SCHEME_A:
                    task.config[LEGACY_SCHEME_CONFIG_KEY] = True
                task._patrol_camera_course_snapshot = True
                task.config.update({CAMERA_COURSE_CONFIG_KEY: 'unused', '停键点按S刹车': False})
                task._patrol_validate_scheme()
                self.assertIsNone(task._patrol_camera_course_snapshot)
                task.config[CAMERA_COURSE_CONFIG_KEY] = None
                task._patrol_budget()
                self.assertEqual(task._flight.mock_calls, [])
                task._first_check_input.assert_called_once_with('short patrol')

    def test_changes_release_and_abort_during_preparation_or_budget_checks(self):
        for checked_budget in (False, True):
            for enabled, changed in ((False, True), (True, False), (False, 0), (True, 1), (True, None)):
                with self.subTest(checked_budget=checked_budget, enabled=enabled, changed=changed):
                    task = self.task()
                    task.config[CAMERA_COURSE_CONFIG_KEY] = enabled
                    task._patrol_validate_scheme()
                    if checked_budget:
                        task._patrol_budget()
                        task._first_check_input.reset_mock()
                    task.config[CAMERA_COURSE_CONFIG_KEY] = changed
                    with self.assertRaisesRegex(NavigationError, 'A实测航迹镜头纠正已变更'):
                        task._patrol_budget()
                    task._flight.release_all.assert_called_once_with()
                    task._first_check_input.assert_not_called()
                    self.assertIs(task._patrol_camera_course_snapshot, enabled)

    def test_removing_enabled_key_aborts_but_missing_and_false_are_equivalent(self):
        task = self.task()
        task.config[CAMERA_COURSE_CONFIG_KEY] = True
        task._patrol_validate_scheme()
        del task.config[CAMERA_COURSE_CONFIG_KEY]
        with self.assertRaisesRegex(NavigationError, 'A实测航迹镜头纠正已变更'):
            task._patrol_budget()
        task._flight.release_all.assert_called_once_with()
        task = self.task()
        task._patrol_validate_scheme()
        task.config[CAMERA_COURSE_CONFIG_KEY] = False
        task._patrol_budget()
        del task.config[CAMERA_COURSE_CONFIG_KEY]
        task._patrol_budget()
        self.assertEqual(task._flight.mock_calls, [])


if __name__ == '__main__':
    unittest.main()
