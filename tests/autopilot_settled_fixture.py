"""仅离线使用的停稳转身候选接线；生产配置不启用该流程。"""
from dataclasses import asdict

from src.autopilot import PIVOT_TAP_SCALE_CONFIG_KEY
from src.autopilot.runner import SETTLED_COURSE_IMPLEMENTATION
from src.autopilot.settled_course import SettledCourseConfig
from tests.test_autopilot_predictive_recovery_runtime import receipt_runner


def settled_runner(*args, **kwargs):
    runner, task, world, clock = receipt_runner(*args, **kwargs)
    runner.settled_course_enabled = True
    runner.pivot_tap_scale = float(task.config.get(PIVOT_TAP_SCALE_CONFIG_KEY, 1.))
    runner.bcfg = SettledCourseConfig(**asdict(runner.bcfg), pivot_tap_scale=runner.pivot_tap_scale)
    runner._motion_clock_offset = clock.perf_counter()-clock.monotonic()
    runner.auto_report.update(implementation=SETTLED_COURSE_IMPLEMENTATION,
                              brain_config=asdict(runner.bcfg))
    runner.auto_report['settings'].update(settled_course=True,
        pivot_tap_scale=runner.pivot_tap_scale, pivot_tap_seconds=.35*runner.pivot_tap_scale)
    return runner, task, world, clock
