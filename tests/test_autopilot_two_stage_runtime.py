"""两阶段试验开关的实机接线契约；仅假世界和临时配置，不发送真实输入。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from skibo.server.api import Api
from skibo.server.mock_runtime import MockRuntime
from src.autopilot import SCHEME_A, SCHEME_B, SCHEME_CONFIG_KEY, TWO_STAGE_CONFIG_KEY, LEGACY_SCHEME_CONFIG_KEY
from src.autopilot.brain import Brain, BrainConfig
from src.autopilot.runner import IMPLEMENTATION, TWO_STAGE_IMPLEMENTATION
from src.autopilot.two_stage_candidate import TwoStageBrain, TwoStageConfig
from src.map.wasd_navigation import NavigationError
from src.tasks.onetime.special_kibo_scan_task import (
    CALIBRATION_STRATEGY_HYBRID, PATROL_CONTROL_CAMERA, PATROL_CONTROL_FIXED, SpecialKiboScanTask,
)
from tests.test_autopilot_runtime import U, make_runner, wp


class TwoStageRuntimeTests(unittest.TestCase):
    ROUTE = [wp('tp', 0, 0), wp('end', 40, 0)]

    def test_missing_or_false_selects_exact_original_brain(self):
        results = []
        for config in ({}, {TWO_STAGE_CONFIG_KEY: False}):
            runner, task, world, _ = make_runner(self.ROUTE, config=config)
            result = runner.run()
            self.assertIs(type(runner.brain), Brain)
            self.assertIs(type(runner.bcfg), BrainConfig)
            self.assertEqual(runner.auto_report['implementation'], IMPLEMENTATION)
            self.assertFalse(runner.auto_report['settings']['two_stage_turn'])
            results.append((result, task._flight.calls, world.position))
        self.assertEqual(results[0], results[1])

    def test_opt_in_selects_trial_and_records_identity(self):
        recorder = Mock()
        runner, _, _, _ = make_runner(self.ROUTE, config={TWO_STAGE_CONFIG_KEY: True},
                                      recorder_factory=lambda: recorder)
        runner.cursor = 1
        try:
            runner._start((0., 0.), U, (0., 0.))
            self.assertIs(type(runner.brain), TwoStageBrain)
            self.assertIs(type(runner.bcfg), TwoStageConfig)
            self.assertTrue(runner.bcfg.two_stage_enabled)
            self.assertEqual(runner.auto_report['implementation'], TWO_STAGE_IMPLEMENTATION)
            self.assertTrue(runner.auto_report['settings']['two_stage_turn'])
            self.assertTrue(recorder.meta.call_args.kwargs['two_stage_turn'])
            self.assertEqual(recorder.meta.call_args.kwargs['implementation'], TWO_STAGE_IMPLEMENTATION)
        finally:
            runner._shutdown()

    def test_invalid_or_unbraked_trial_is_refused(self):
        for value in ('true', 1, None):
            with self.subTest(value=value), self.assertRaisesRegex(NavigationError, '布尔值'):
                make_runner(self.ROUTE, config={TWO_STAGE_CONFIG_KEY: value})
        with self.assertRaisesRegex(NavigationError, '需要开启停键点按S刹车'):
            make_runner(self.ROUTE, config={TWO_STAGE_CONFIG_KEY: True, '停键点按S刹车': False})

    def test_changing_trial_during_hold_stops_and_releases(self):
        for enabled in (False, True):
            runner, task, _, clock = make_runner([wp('tp', 0, 0), wp('far', 400, 0)],
                heading_offset=0., config={TWO_STAGE_CONFIG_KEY: enabled})
            def budget(t):
                if clock.perf_counter() - runner._started_at > 3.:
                    t.config[TWO_STAGE_CONFIG_KEY] = not enabled
            task.on_budget = budget
            with self.assertRaisesRegex(NavigationError, 'A大角两阶段转向已变更'):
                runner.run()
            self.assertFalse(task._flight._held_keys)
            self.assertIn('A大角两阶段转向已变更', runner.auto_report['status'])

    def test_opt_in_hairpin_runs_continuous_turn_through_actuator(self):
        route = [wp('tp', 0, 0), wp('fold', 60, 0), wp('end', 0, 0)]
        runner, task, world, _ = make_runner(route, heading_offset=0., config={TWO_STAGE_CONFIG_KEY: True})
        world.turn_rate = 180.
        result = runner.run()
        self.assertEqual(result['status'], 'complete')
        self.assertFalse(any(p['kind'] == 'skipped' for p in result['passed']))
        events = runner.auto_report['events']
        start = next(e for e in events if e['event'] == 'two_stage_hold_start')
        end = next(e for e in events if e['event'] == 'two_stage_end')
        self.assertEqual(start['cursor'], 2)
        self.assertTrue(end['reached'])
        interval = [e for e in events if start['at'] <= e['at'] <= end['at']]
        self.assertEqual(sum(e['event'] == 'W_started' for e in interval), 1)
        self.assertFalse(any(e['event'] in ('brake', 'W_released', 'yaw_dispatched') for e in interval))
        self.assertFalse(task._flight._held_keys)

    def test_report_version_and_events_are_written_to_trace(self):
        with TemporaryDirectory() as folder:
            runner, task, _, _ = make_runner(self.ROUTE, config={TWO_STAGE_CONFIG_KEY: True}, out=Path(folder))
            runner.run()
            rows = [json.loads(line) for line in
                    (Path(folder)/'autopilot/route_T1_1/trace.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(rows[0]['implementation'], TWO_STAGE_IMPLEMENTATION)
            self.assertTrue(rows[0]['two_stage_turn'])
            self.assertFalse(task._flight._held_keys)


class TwoStageConfigTests(unittest.TestCase):
    def task(self, root, *, scheme=SCHEME_B, mode=PATROL_CONTROL_CAMERA):
        task = SpecialKiboScanTask(metadata_only=True, data_root=root)
        task.config = {SCHEME_CONFIG_KEY: scheme, '巡航控制方式': mode,
                       '校准策略': CALIBRATION_STRATEGY_HYBRID}
        task._patrol_control_settings = {'mode': mode}
        task._flight = Mock()
        return task

    def test_default_and_schema_enable_reset_round_trip(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            task = self.task(root)
            self.assertIs(task.default_config[TWO_STAGE_CONFIG_KEY], False)
            runtime = MockRuntime(root)
            self.addCleanup(runtime.shutdown)
            api = Api(runtime, root, readonly=False)
            api._meta_task = task
            api._meta_ready.set()
            cats = api.config_schema()['categories']
            matches = [(c['key'], i) for c in cats for i in c['items'] if i['key'] == TWO_STAGE_CONFIG_KEY]
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0][0], 'camera')
            item = matches[0][1]
            self.assertEqual(item['type'], 'bool')
            self.assertIs(item['default'], False)
            self.assertIn('不保证改善', item['desc'])
            self.assertTrue(api.config_set(TWO_STAGE_CONFIG_KEY, True)['ok'])
            self.assertIs(task.config[TWO_STAGE_CONFIG_KEY], True)
            with patch.object(runtime, 'snapshot', return_value={'running': True}):
                self.assertFalse(api.config_set(TWO_STAGE_CONFIG_KEY, False)['ok'])
                self.assertFalse(api.config_reset(TWO_STAGE_CONFIG_KEY)['ok'])
            self.assertTrue(api.config_reset(TWO_STAGE_CONFIG_KEY)['ok'])
            self.assertIs(task.config[TWO_STAGE_CONFIG_KEY], False)

    def test_validation_precedes_inputs_and_a_wasd_ignore_flag(self):
        with TemporaryDirectory() as folder:
            task = self.task(Path(folder))
            for value in ('true', 1, None):
                task.config[TWO_STAGE_CONFIG_KEY] = value
                with self.assertRaisesRegex(NavigationError, '布尔值'):
                    task._patrol_validate_scheme()
            task.config.update({TWO_STAGE_CONFIG_KEY: True, '停键点按S刹车': False})
            with self.assertRaisesRegex(NavigationError, '需要开启停键点按S刹车'):
                task._patrol_validate_scheme()
            self.assertEqual(task._flight.mock_calls, [])
            for scheme, mode in ((SCHEME_A, PATROL_CONTROL_CAMERA), (SCHEME_B, PATROL_CONTROL_FIXED)):
                ignored = self.task(Path(folder), scheme=scheme, mode=mode)
                if scheme == SCHEME_A:
                    ignored.config[LEGACY_SCHEME_CONFIG_KEY] = True
                ignored.config[TWO_STAGE_CONFIG_KEY] = 'unused'
                ignored._patrol_validate_scheme()
                self.assertIsNone(ignored._patrol_two_stage_snapshot)

    def test_change_during_preparation_releases_and_aborts(self):
        with TemporaryDirectory() as folder:
            for enabled in (False, True):
                task = self.task(Path(folder))
                task.config[TWO_STAGE_CONFIG_KEY] = enabled
                task._patrol_validate_scheme()
                self.assertIs(task._patrol_two_stage_snapshot, enabled)
                task.config[TWO_STAGE_CONFIG_KEY] = not enabled
                with self.assertRaisesRegex(NavigationError, 'A大角两阶段转向已变更'):
                    task._patrol_budget()
                task._flight.release_all.assert_called_once()


if __name__ == '__main__':
    unittest.main()
