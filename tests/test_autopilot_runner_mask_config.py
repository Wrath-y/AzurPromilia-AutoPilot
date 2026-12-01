"""runner 掩膜配置冻结与方案显示合同；只用构造/方法替身，不发送真实输入。"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.autopilot import (
    MINIMAP_MASK_CONFIG_KEY, SCHEME_B, SCHEME_CONFIG_KEY, SCHEME_DEFAULT,
    SCHEME_LABEL_VERSION, scheme_id, scheme_label,
)
from src.autopilot.localizer import CorridorImage, Fix
from src.map.wasd_navigation import NavigationError
from tests.test_autopilot_runtime import FakeTask, make_runner, wp, U


ROUTE = [wp("tp", 0, 0), wp("end", 50, 0)]


class RunnerMaskConfigTests(unittest.TestCase):
    def test_factory_receives_frozen_mask_and_missing_value_defaults_off(self):
        for config, enabled in (({}, False), ({MINIMAP_MASK_CONFIG_KEY: False}, False),
                                ({MINIMAP_MASK_CONFIG_KEY: True}, True)):
            with self.subTest(enabled=enabled, config=config):
                corridor = CorridorImage(np.zeros((16, 16, 3), np.uint8), 0.472, 0.0, 0.0)
                matcher = SimpleNamespace(corridor_crop_affine=lambda: (0.472, 0.0, 0.0))
                localizer = SimpleNamespace()
                with patch("src.autopilot.runner.CorridorImage.from_matcher", return_value=corridor), \
                        patch("src.autopilot.runner.create_localizer", return_value=localizer) as create:
                    runner, task, _, _ = make_runner(ROUTE, matcher=matcher, config=config)
                create.assert_called_once_with("sift", corridor, icon_mask_enabled=enabled)
                self.assertIs(runner.localizer, localizer)
                self.assertIs(runner.icon_mask_enabled, enabled)
                self.assertIs(runner.auto_report["settings"]["icon_mask_enabled"], enabled)
                self.assertIs(task._first_report["calibration_strategy"]["icon_mask_enabled"], enabled)
                self.assertEqual(task._flight.calls, [])

    def test_non_boolean_mask_is_rejected_before_localizer_construction(self):
        for value in (None, 0, 1, "true", [], {}):
            with self.subTest(value=value), patch("src.autopilot.runner.create_localizer") as create:
                with self.assertRaisesRegex(NavigationError, "小地图图标遮挡掩膜.*布尔值"):
                    make_runner(ROUTE, config={MINIMAP_MASK_CONFIG_KEY: value})
                create.assert_not_called()

    def test_mask_changes_abort_preparation_and_keep_frozen_value(self):
        for enabled, changed in ((True, False), (False, True), (False, 0), (True, 1), (True, None)):
            with self.subTest(enabled=enabled, changed=changed):
                runner, task, _, _ = make_runner(ROUTE, config={MINIMAP_MASK_CONFIG_KEY: enabled})
                task.config[MINIMAP_MASK_CONFIG_KEY] = changed
                runner._depart = Mock(side_effect=AssertionError("变更后不应开始起飞"))
                with self.assertRaisesRegex(NavigationError, "小地图图标遮挡掩膜已变更"):
                    runner.run()
                runner._depart.assert_not_called()
                self.assertIs(runner.icon_mask_enabled, enabled)
                self.assertFalse(task._flight._held_keys)
                self.assertEqual(len(task.frozen), 1)
                self.assertIn("小地图图标遮挡掩膜已变更", task.frozen[0][0])

    def test_mask_change_in_budget_is_rejected_before_next_capture(self):
        runner, task, _, clock = make_runner(ROUTE)
        task.on_budget = lambda t: t.config.update({MINIMAP_MASK_CONFIG_KEY: True})
        with self.assertRaisesRegex(NavigationError, "小地图图标遮挡掩膜已变更"):
            runner._check(clock.t)
        self.assertEqual(task.frames, 0)
        self.assertEqual(task._flight.calls, [])
        self.assertFalse(runner.icon_mask_enabled)

    def test_default_and_explicit_false_are_equivalent_but_removing_true_is_not(self):
        runner, task, _, clock = make_runner(ROUTE)
        runner._check(clock.t)
        task.config[MINIMAP_MASK_CONFIG_KEY] = False
        runner._check(clock.t)
        del task.config[MINIMAP_MASK_CONFIG_KEY]
        runner._check(clock.t)
        runner, task, _, clock = make_runner(ROUTE, config={MINIMAP_MASK_CONFIG_KEY: True})
        del task.config[MINIMAP_MASK_CONFIG_KEY]
        with self.assertRaisesRegex(NavigationError, "小地图图标遮挡掩膜已变更"):
            runner._check(clock.t)

    def test_report_uses_display_version_without_changing_raw_or_implementation(self):
        original = FakeTask.__init__

        def without_scheme(task, *args, **kwargs):
            original(task, *args, **kwargs)
            task.config.pop(SCHEME_CONFIG_KEY, None)

        with patch.object(FakeTask, "__init__", without_scheme):
            runner, task, _, clock = make_runner(ROUTE)
        self.assertEqual(runner.scheme, SCHEME_DEFAULT)
        self.assertEqual(runner.scheme, SCHEME_B)
        self.assertEqual(runner.auto_report["scheme"], SCHEME_B)
        self.assertEqual(task._first_report["navigation_scheme"], SCHEME_B)
        for report in (runner.auto_report, task._first_report):
            self.assertEqual(report["scheme_id"], scheme_id(SCHEME_B))
            self.assertEqual(report["label_version"], SCHEME_LABEL_VERSION)
            self.assertEqual(report["label_version"], 2)
            self.assertEqual(report["scheme_label"], scheme_label(SCHEME_B))
        self.assertEqual(runner.scheme_letter, "A")
        self.assertTrue(runner.auto_report["implementation"].startswith("autopilot-b"))
        runner._check(clock.t)
        task.config[SCHEME_CONFIG_KEY] = SCHEME_DEFAULT
        runner._check(clock.t)
        json.dumps(task._first_report, allow_nan=False)

    def test_trace_meta_and_ui_use_display_identity_and_keep_raw(self):
        recorder = SimpleNamespace(meta=Mock(), event=Mock(), close=Mock(), summary=lambda: {})
        runner, task, _, clock = make_runner(ROUTE, config={MINIMAP_MASK_CONFIG_KEY: True},
                                           recorder_factory=lambda: recorder)
        runner.cursor = 1
        try:
            runner._start((0.0, 0.0), U, (0.0, 0.0))
            metadata = recorder.meta.call_args.kwargs
            self.assertEqual(metadata["scheme"], SCHEME_B)
            self.assertEqual(metadata["scheme_id"], "autopilot_sift")
            self.assertEqual(metadata["label_version"], 2)
            self.assertIs(metadata["icon_mask_enabled"], True)
            self.assertIn(scheme_label(SCHEME_B), task.stage)
            task.info_set = Mock()
            runner._publish(clock.t, runner.est.state(clock.t), force=True)
            task.info_set.assert_any_call("镜头先验", "40.0°（方案 A 估计）")
        finally:
            runner._shutdown()

    def test_mask_diagnostic_snapshot_preserves_fix_and_contains_no_image(self):
        runner, _, _, clock = make_runner(ROUTE, config={MINIMAP_MASK_CONFIG_KEY: True})
        fix = Fix(None, float("inf"), clock.t, reason="query_mask_too_small")
        source = dict(enabled=True, ring_pixels=100, valid_pixels=40, excluded_pixels=60)
        runner.localizer = SimpleNamespace(locate=Mock(return_value=fix), last_query_mask=source)
        result = runner._fix_job(object(), clock.t, (0.0, 0.0), 10.0)
        self.assertIs(result, fix)
        self.assertNotIn("last_query_mask", fix.to_dict())
        self.assertEqual(runner._query_mask_diagnostics,
                         dict(source, captured_at=clock.t))
        source["valid_pixels"] = 1
        self.assertEqual(runner._query_mask_diagnostics["valid_pixels"], 40)
        json.dumps(runner._query_mask_diagnostics, allow_nan=False)
        runner.localizer.locate.side_effect = RuntimeError("合成定位错误")
        rejected = runner._fix_job(object(), clock.t, None, None)
        self.assertEqual(rejected.reason, "error:RuntimeError")
        self.assertIsNone(runner._query_mask_diagnostics)


if __name__ == "__main__":
    unittest.main()
