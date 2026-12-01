"""尺度备用运行时来源隔离；仅Mock方法，不采屏/输入/启动worker。"""
from collections import deque
from dataclasses import replace
import threading

import numpy as np
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.autopilot.localizer import Fix
from src.autopilot.runner import AutopilotPatrolRunner, _DiscoveryFixResult, _EndpointToken
from src.autopilot.estimator import EstimatorConfig, NavEstimator
from src.experiment_registry import (
    BY_ID, DEFAULTS, SCALE_RETRY_KEY, config_metadata, selection, validate_value,
)


class ScaleRetryRuntimeTests(unittest.TestCase):
    def runner(self, fused=True):
        # 不构造runner，避免触及真实依赖；只测试实际_on_fix分支。
        runner = object.__new__(AutopilotPatrolRunner)
        journal = SimpleNamespace(site_binding_enabled=True, accept_binding_fix=mock.Mock())
        runner.task = SimpleNamespace(_discoveries=journal, _minimap_localizations=7)
        runner.est = SimpleNamespace(observe_fix=mock.Mock(return_value=fused))
        runner.pipeline = SimpleNamespace(report_lock=object())
        runner.auto_report = {'stats': dict(fixes=0, fixes_accepted=0, fixes_fused=0,
                                          fix_reasons={})}
        runner.report = {'calibration_strategy': dict(minimap_attempts=0, minimap_accepted=0)}
        runner._raw_fixes = deque([(9., (1., 2.))])
        runner._tick_fix = None
        runner._timing = mock.Mock()
        runner.backend = 'sift'
        return runner, journal

    def fix(self, accepted=True):
        return Fix((12., 13.), 2., 10., inliers=9, second=0, matches=14, keypoints=30,
                   accepted=accepted, backend='sift_scale_guarded', reason='scale_profile_retry',
                   elapsed=.02)

    def test_guarded_normal_on_fix_only_fuses_with_explicit_no_reset(self):
        for fused in (False, True):
            runner, journal = self.runner(fused)
            fix = self.fix()
            with mock.patch('skibo.hud_evidence.remember_source_fix') as hud:
                result = runner._on_fix(fix)
            self.assertIs(result, fused)
            runner.est.observe_fix.assert_called_once_with(
                fix, source='sift_scale_guarded', allow_reset=False)
            journal.accept_binding_fix.assert_not_called()
            hud.assert_not_called()
            self.assertEqual(list(runner._raw_fixes), [(9., (1., 2.))])
            self.assertEqual(runner.task._minimap_localizations, 7)
            self.assertEqual(runner.auto_report['stats']['fixes_accepted'], 0)
            self.assertEqual(runner.auto_report['stats']['fixes_fused'], 0)
            self.assertEqual(runner.report['calibration_strategy']['minimap_accepted'], 0)
            self.assertEqual(runner.auto_report['stats']['scale_retry_candidates'], 1)
            self.assertEqual(runner.auto_report['stats'].get('scale_retry_fused', 0), int(fused))
            self.assertIs(runner._tick_fix, fix)  # 仅保留带真实backend的诊断，非独立GT。

    def test_rejected_guarded_never_fuses_or_enters_raw_consumers(self):
        runner, journal = self.runner()
        with mock.patch('skibo.hud_evidence.remember_source_fix') as hud:
            self.assertFalse(runner._on_fix(self.fix(False)))
        runner.est.observe_fix.assert_not_called()
        journal.accept_binding_fix.assert_not_called()
        hud.assert_not_called()
        self.assertEqual(list(runner._raw_fixes), [(9., (1., 2.))])

    def test_estimator_guarded_corrects_position_without_refreshing_absolute_evidence(self):
        est = NavEstimator(EstimatorConfig(units=1.), (0., 0.), 2., 0.)
        est.advance(1.)
        before = est.pos.state_at(1.)[0].copy()
        last = est.pos.last_fix_at
        bridge = est._bridge.snapshot(1.).copy()
        raw = list(est.recent_fixes)
        fix = replace(self.fix(), position=(1., 0.), captured_at=1., sigma=1.)
        with mock.patch.object(est.pos, 'observe_position', wraps=est.pos.observe_position) as observe, \
                mock.patch.object(est._bridge, 'absolute_fix') as absolute, \
                mock.patch.object(est._camera_course, 'fix') as camera_fix, \
                mock.patch.object(est._camera_course, 'reset') as camera_reset:
            self.assertTrue(est.observe_fix(fix, source='sift_scale_guarded', allow_reset=True))
        self.assertIs(observe.call_args.kwargs['allow_reset'], False)
        after = est.pos.state_at(1.)[0]
        self.assertGreater(after[0], before[0])
        self.assertLess(after[0], fix.position[0])
        self.assertEqual(est.pos.last_fix_at, last)
        # last_fix_fusion诊断可更新；bridge绝对锚/连续性本体不刷新。
        self.assertEqual(est._bridge.snapshot(1.), bridge)
        self.assertEqual(list(est.recent_fixes), raw)
        absolute.assert_not_called()
        camera_fix.assert_not_called()
        camera_reset.assert_not_called()
        self.assertFalse(est._last_fix_fusion['allow_reset'])

    def test_three_far_guarded_rejections_cannot_trigger_position_reset(self):
        est = NavEstimator(EstimatorConfig(units=1.), (0., 0.), 1., 0.)
        with mock.patch.object(est.pos, 'reset', wraps=est.pos.reset) as reset:
            for stamp in (1., 1.5, 2.):
                est.advance(stamp)
                fix = replace(self.fix(), position=(1000., 1000.), captured_at=stamp, sigma=1.)
                self.assertFalse(est.observe_fix(fix, source='sift_scale_guarded', allow_reset=True))
                self.assertFalse(est._last_fix_fusion['allow_reset'])
                self.assertEqual(list(est.pos._rejected), [])
        reset.assert_not_called()
        self.assertEqual(est.pos.last_fix_at, 0.)
        self.assertEqual(list(est.recent_fixes), [])
        np.testing.assert_allclose(est.pos.state_at(2.)[0][:2], (0., 0.))
        self.assertFalse(any(e.get('event') == 'position_reset' for e in est.pos.events))

    def test_discovery_wrapper_guarded_returns_false_before_journal_access(self):
        runner, journal = self.runner()
        # journal故意不提供report/epoch；必须在读取下游证据前截断。
        wrapper = _DiscoveryFixResult(self.fix(), {'captured_at': 10.})
        self.assertFalse(runner._on_fix(wrapper))
        journal.accept_binding_fix.assert_not_called()
        runner.est.observe_fix.assert_not_called()
        self.assertEqual(list(runner._raw_fixes), [(9., (1., 2.))])

    def test_endpoint_guarded_local_is_rejected_and_never_local_accepted(self):
        runner, _ = self.runner()
        runner.clock = SimpleNamespace(perf_counter=lambda: 10.)
        token = _EndpointToken(1, 9., 11., 0, 0)
        runner._fix_job = mock.Mock(return_value=self.fix())
        result = runner._endpoint_fix_job(object(), 10., (12., 13.), 20., token,
                                          False, threading.Event())
        self.assertFalse(result.fix.accepted)
        self.assertEqual(result.local_reason, 'scale_retry_not_endpoint_evidence')
        self.assertNotEqual(result.reason, 'local_accepted')
        self.assertFalse(result.global_attempted)
        self.assertEqual(runner._fix_job.call_count, 1)

    def test_endpoint_global_retry_uses_no_prior_and_only_native_result(self):
        runner, _ = self.runner()
        runner.clock = SimpleNamespace(perf_counter=lambda: 10.)
        token = _EndpointToken(1, 9., 11., 0, 0)
        native = replace(self.fix(), backend='sift', reason='')
        runner._fix_job = mock.Mock(side_effect=[self.fix(), native])
        frame = object()
        result = runner._endpoint_fix_job(frame, 10., (12., 13.), 20., token,
                                          True, threading.Event())
        self.assertTrue(result.global_attempted)
        self.assertEqual(result.local_reason, 'scale_retry_not_endpoint_evidence')
        self.assertEqual(result.reason, 'global_accepted')
        self.assertEqual(result.fix.backend, 'sift')
        self.assertEqual(runner._fix_job.call_args_list[-1], mock.call(frame, 10., None, None))

    def test_real_scale_retry_with_no_prior_cannot_publish_guarded(self):
        # 直接测试实际_scale_retry，模拟已有档案但全局无先验入口。
        from src.autopilot.localizer import SiftCorridorLocalizer
        loc = object.__new__(SiftCorridorLocalizer)
        loc._scale_profile = SimpleNamespace(bounds=mock.Mock(return_value={
            'scale_range': (1.07, 1.078), 'rotation_limit_deg': .3}))
        loc._scale_identity = 'runtime-test'
        loc.corridor = SimpleNamespace(scale=1.)
        with mock.patch('src.autopilot.localizer.build_local_terrain_retry_mask') as mask:
            result = loc._scale_retry(SimpleNamespace(), 10., None, None, None, [])
        self.assertFalse(result['accepted'])
        self.assertFalse(result['published'])
        self.assertEqual(result['reason'], 'bounded_prior_required')
        mask.assert_not_called()

    def test_aa_constructor_applies_default_off_and_only_explicit_guarded(self):
        from src.autopilot import SCHEME_AA, SCHEME_CONFIG_KEY
        from src.autopilot.aa_runner import AAPatrolRunner
        from src.autopilot.localizer import CorridorImage
        from tests import test_autopilot_runtime as fixtures
        for chosen in (None, 'guarded'):
            config = {SCHEME_CONFIG_KEY: SCHEME_AA}
            if chosen is not None:
                config[SCALE_RETRY_KEY] = chosen
            corridor = CorridorImage(np.zeros((16, 16, 3), np.uint8), 1., 0., 0.)
            matcher = SimpleNamespace(corridor_crop_affine=lambda: (1., 0., 0.))
            with mock.patch.object(fixtures, 'AutopilotPatrolRunner', AAPatrolRunner), \
                    mock.patch('src.autopilot.runner.CorridorImage.from_matcher', return_value=corridor), \
                    mock.patch('src.autopilot.runner.create_localizer', return_value=SimpleNamespace()) as create:
                runner, _, _, _ = fixtures.make_runner(
                    [fixtures.wp('tp', 0, 0), fixtures.wp('end', 40, 0)], matcher=matcher, config=config)
            expected = {} if chosen is None else {'scale_retry_mode': 'guarded'}
            self.assertEqual(create.call_args.kwargs, {'icon_mask_enabled': False, **expected})
            self.assertEqual(runner.experiment_selection['scale_retry'], chosen or 'off')

    def test_registry_scale_retry_is_explicit_two_choice_default_off(self):
        item = BY_ID['scale_retry']
        self.assertEqual(DEFAULTS[SCALE_RETRY_KEY], 'off')
        self.assertEqual(selection({})['scale_retry'], 'off')
        self.assertEqual([v['value'] for v in item['variants']], ['off', 'guarded'])
        self.assertEqual(selection({SCALE_RETRY_KEY: 'guarded'})['scale_retry'], 'guarded')
        _, metadata = config_metadata()
        self.assertEqual(metadata[SCALE_RETRY_KEY]['options'], ['off', 'guarded'])
        for invalid in ('shadow', 'on', True, None):
            with self.assertRaises(ValueError):
                validate_value(SCALE_RETRY_KEY, invalid)


if __name__ == '__main__':
    unittest.main()
