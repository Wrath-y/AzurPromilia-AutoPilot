"""93ff202e 停键复核：首张低速帧比首次低速决策早 42 毫秒。"""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from src import experiment_registry
from src.autopilot import SCHEME_AA, SCHEME_CONFIG_KEY
from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.arrow import ArrowReading
from src.autopilot.brain import FAILED, PIVOT
from src.autopilot.localizer import Fix
from tests import test_autopilot_runtime as fixtures


START = 30106.8058606
RELEASED = 30106.9389132
FIRST_FRAME = 30106.9817477
FIRST_DECISION = 30107.0235674
RETRY = 30107.6084146
ORIGIN = (400.32436916, -1044.21395338)
# 取自 93ff202e 的 trace。列依次为决策时刻、当前图时刻、决策速度和箭头读数。
TICKS = (
    (RELEASED, 30106.9156244, 3.43308588, 276.12597656, 1.72),
    (FIRST_DECISION, FIRST_FRAME, .83740806, 275.97613525, 1.83),
    (30107.1069663, 30107.0642076, .83565312, 275.95587158, 1.84),
    (30107.1909287, 30107.1650055, .81829508, 275.93988037, 1.82),
    (30107.2755306, 30107.2634177, .80116949, 276.01934814, 1.84),
    (30107.3571204, 30107.3467970, .78499322, 276.02877808, 1.84),
    (30107.4409333, 30107.4294398, .76871620, 276.02642822, 1.84),
    (30107.5276582, 30107.4969177, .75222887, 276.01605225, 1.84),
    (RETRY, 30107.5967790, 1.36400070, 276.02642822, 1.84),
)
# 原守卫线程在各决策时已完成的世界/飞行判定源帧。
GUARD_STAMPS = dict(zip((row[0] for row in TICKS), (
    30106.7815197, 30106.9156244, FIRST_FRAME, 30107.0642076, 30107.1650055,
    30107.2634177, 30107.3467970, 30107.4969177, 30107.4969177,
)))
# 工作线程的采集/领取时序也沿用原记录。中间一张虽然视觉定位成功，原 KF 拒绝了它。
FIXES = {
    TICKS[2][0]: Fix((392.03, -1055.92), 5.60, FIRST_FRAME, 16, 0, 39, 186, True),
    TICKS[5][0]: Fix((384.40, -1072.89), 5.77, TICKS[4][1], 19, 0, 56, 192, True),
    RETRY: Fix((392.43, -1061.80), 5.39, TICKS[7][1], 20, 0, 49, 185, True),
}


class PivotQuietOriginTests(unittest.TestCase):
    def runner(self, mode='capture_verified'):
        route = [dict(point_id='tp', x=400., y=-1044.),
                 dict(point_id='w1', x=500., y=-1400.)]
        config = {SCHEME_CONFIG_KEY: SCHEME_AA, experiment_registry.PIVOT_QUIET_ORIGIN_KEY: mode}
        with patch.object(fixtures, 'AutopilotPatrolRunner', AAPatrolRunner):
            runner, _, _, clock = fixtures.make_runner(route, config=config)
        clock.t = START
        runner.cursor = 1
        with patch.object(runner, '_make_recorder', return_value=None):
            runner._start(ORIGIN, 2., ORIGIN)
        runner.brain.phase = PIVOT
        runner.brain.begin_stationary_reconfirm(START, runner.est.state(START))
        self.addCleanup(runner.pipeline.stop)
        return runner

    def tick(self, runner, row, *, src_speed=None, after_capture=None, fix=None):
        now, stamp, decision_speed, heading, sigma = row
        runner.clock.t = now
        runner._control_frame_stamp = stamp
        runner.guard.update(GUARD_STAMPS.get(now, stamp), 'world', 'airborne')
        if src_speed is not None:
            # 反例显式设置采集时刻的状态，独立于稍后的决策速度。
            runner.est.pos.advance(stamp, (0., 0.), runner.ecfg.coast_tau, 4.)
            runner.est.pos.latest.x[2:] = (src_speed, 0.)
        if fix is not None:
            runner._on_fix(fix)
        reading = ArrowReading(heading, sigma_deg=sigma)
        # 生产感知和决策之间保留原始采集时刻。视觉输出由记录提供，不运行后台识别。
        with (patch.object(runner.reader, 'read_frame', return_value=reading),
              patch.object(runner.odometry, 'update', return_value=None),
              patch.object(runner.pipeline.slow, 'submit', return_value=False),
              patch.object(runner, '_submit_fix', return_value=False)):
            runner._perceive(np.zeros((1, 1, 3), np.uint8), stamp)
        if after_capture is not None:
            after_capture(runner)
        runner.est.advance(now)
        # 回放仅重建停车决策，保留原轨迹的速度样本，未存档的完整 KF 协方差不在包中。
        st = replace(runner.est.state(now), speed=decision_speed, camera_yaw=300.20532615)
        cmd = runner._decide(now, st)
        self.assertFalse(cmd.hold)
        self.assertFalse(cmd.brake)
        self.assertEqual(cmd.yaw_pixels, 0)
        return cmd

    def released(self, mode='capture_verified'):
        runner = self.runner(mode)
        self.tick(runner, TICKS[0])
        recovery = runner.brain._reconfirm
        self.assertEqual(recovery['released_since'], RELEASED)
        self.assertIsNone(recovery['quiet_since'])
        # 原记录上一决策的速度向量，源时刻的速度用同一 KF 的制动分段计算。
        runner.est.pos.latest.x[2:] = (1.18171021, -3.22329639)
        runner.est.pos.advance(RELEASED, (0., 0.), runner.ecfg.brake_tau, 25.)
        return runner

    def test_first_frame_and_two_fused_fixes_admit_exactly_one_stationary_retry(self):
        for mode in ('capture_verified', 'decision'):
            with self.subTest(mode=mode):
                runner = self.released(mode)
                brain, recovery = runner.brain, runner.brain._reconfirm
                deadline, hard = recovery['deadline'], brain._recovery_deadline
                self.assertAlmostEqual(FIRST_DECISION-FIRST_FRAME, .0418197)
                self.assertTrue(brain._retry_used)
                for row in TICKS[1:]:
                    cmd = self.tick(runner, row, fix=FIXES.get(row[0]))
                    self.assertIsNone(cmd.request)
                    if row[0] == FIRST_DECISION:
                        expected = FIRST_FRAME if mode == 'capture_verified' else FIRST_DECISION
                        self.assertEqual(recovery['quiet_since'], expected)
                    if row[0] < RETRY:
                        self.assertIs(brain._reconfirm, recovery)
                self.assertEqual((recovery['deadline'], brain._recovery_deadline),
                                 (deadline, hard))
                self.assertEqual([f['captured_at'] for f in runner.est.recent_fixes],
                                 [FIRST_FRAME, TICKS[7][1]])
                events = [e for e in brain.events if e['event'] == 'aa_pivot_reconfirmed']
                if mode == 'capture_verified':
                    self.assertIsNone(brain._reconfirm)
                    self.assertEqual([e['at'] for e in events], [RETRY])
                    evidence = events[0]['evidence']
                    self.assertEqual((evidence['fix_from'], evidence['fix_to']),
                                     (FIRST_FRAME, TICKS[7][1]))
                    self.assertEqual(evidence['fix_count'], 2)
                    self.assertAlmostEqual(evidence['fix_to']-evidence['fix_from'], .5151700)
                    self.assertEqual(brain.phase, PIVOT)
                    self.assertFalse(brain.passed)
                else:
                    self.assertFalse(events)
                    self.assertEqual(recovery['diagnostics']['fix_count'], 1)
                    self.assertEqual(set(recovery['diagnostics']['failed_gates']),
                                     {'fix_count', 'fix_span'})

    def test_first_source_must_be_slow_fresh_released_and_still_in_same_tick(self):
        for case in ('moving_at_capture', 'stale_frame', 'before_release', 'future_frame',
                     'different_frame', 'guard_changed', 'new_hold', 'fixes_fused', 'vo_fused',
                     'scale_retry_fused'):
            with self.subTest(case=case):
                runner = self.released()
                now, stamp, speed, heading, sigma = TICKS[1]
                src_speed = 4. if case == 'moving_at_capture' else 1.
                if case == 'stale_frame':
                    now = stamp+.9
                elif case == 'before_release':
                    stamp = RELEASED-.001
                elif case == 'future_frame':
                    stamp = now+.001

                def invalidate(r):
                    if case == 'different_frame':
                        r._control_frame_stamp = None
                    elif case == 'guard_changed':
                        r.guard.update(stamp, 'world', 'grounded')
                    elif case == 'new_hold':
                        r.act.stats['holds'] += 1
                    elif case.endswith('_fused'):
                        stats = r.auto_report['stats']
                        stats[case] = stats.get(case, 0)+1

                self.tick(runner, (now, stamp, speed, heading, sigma), src_speed=src_speed,
                          after_capture=invalidate)
                self.assertEqual(runner.brain._reconfirm['quiet_since'], now)
                self.assertFalse(runner.brain._recovery_arrows)

    def test_fast_capture_inside_a_quiet_window_discards_pre_rebound_evidence(self):
        runner = self.released()
        brain, recovery = runner.brain, runner.brain._reconfirm
        self.tick(runner, TICKS[1])
        self.tick(runner, TICKS[2], fix=FIXES[TICKS[2][0]])
        self.assertEqual(recovery['quiet_since'], FIRST_FRAME)
        self.assertEqual(recovery['diagnostics']['fix_count'], 1)
        self.assertTrue(brain._recovery_arrows)
        # 模拟新增反例：只有采集时速度高，决策样本仍然低速，之前的定位与箭头应作废。
        self.tick(runner, TICKS[3], src_speed=4.)
        self.assertEqual(recovery['quiet_since'], TICKS[3][0])
        self.assertEqual(recovery['diagnostics']['fix_count'], 0)
        self.assertFalse(brain._recovery_arrows)
        self.assertIs(brain._reconfirm, recovery)

    def test_rebound_invalidates_previous_quiet_votes_and_preserves_deadlines(self):
        for deadline_kind in ('soft', 'hard'):
            with self.subTest(deadline_kind=deadline_kind):
                runner = self.released()
                brain, recovery = runner.brain, runner.brain._reconfirm
                self.tick(runner, TICKS[1])
                self.tick(runner, TICKS[2], fix=FIXES[TICKS[2][0]])
                self.assertEqual(recovery['quiet_since'], FIRST_FRAME)
                rebound = TICKS[3][0]
                self.tick(runner, (rebound, TICKS[3][1], 4., 276., 1.8))
                self.assertIsNone(recovery['quiet_since'])
                self.assertFalse(brain._recovery_arrows)
                # 迟到的图早于本次反弹，下一决策恢复低速，旧图不能重开上个窗口。
                after = TICKS[4][0]
                self.tick(runner, (after, rebound-.001, 1., 276., 1.8), src_speed=1.)
                self.assertEqual(recovery['quiet_since'], after)
                self.assertEqual(recovery['diagnostics']['fix_count'], 0)
                deadline = recovery['deadline'] if deadline_kind == 'soft' else brain._recovery_deadline
                self.assertAlmostEqual(deadline-START, 2.5 if deadline_kind == 'soft' else 9.)
                cmd = self.tick(runner, (deadline, deadline-.02, 1., 276., 1.8))
                self.assertEqual((cmd.request, brain.phase), ('fail', FAILED))
                failure = next(e for e in brain.events if e['event'] == 'aa_pivot_recovery_failed')
                self.assertEqual(failure['code'], 'reconfirm_timeout' if deadline_kind == 'soft'
                                 else 'recovery_timeout')


if __name__ == '__main__':
    unittest.main()
