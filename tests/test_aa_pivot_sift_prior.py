"""QS-SV-008 转弯丢定位回归。使用内存图像、记录坐标和假时钟。"""
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src import experiment_registry
from src.autopilot import SCHEME_AA, SCHEME_CONFIG_KEY
from src.autopilot.aa_brain import AABrain
from src.autopilot.aa_runner import AAPatrolRunner
from src.autopilot.brain import CRUISE, PIVOT
from src.autopilot.estimator import NavEstimator
from src.autopilot.geometry import minimap_px_per_unit
from src.autopilot.localizer import CorridorImage, Fix, SiftCorridorLocalizer
from tests import test_autopilot_runtime as fixtures


UNITS = 3.2768
SPEED = 31.88293632
# 91239 原 trace 的末次融合和两次过影像门、被 NIS 拒绝的 SIFT。
LAST_GOOD = Fix((897.39, -2339.08), 5.57, 28516.7300789, 19, 0, 46, 127, True)
FIRST = Fix((902.4969410021554, -2328.9907219827587), 6.00, 28516.9803405,
            16, 1, 44, 133, True)
SECOND = Fix((915.6035183189658, -2329.3937742456897), 6.05, 28517.2445053,
             11, 0, 41, 136, True)
# roi_000176 是双拒后下一张留存图，其源时刻不同于线上首次窗外拒绝的 28517.4808631。
# 以第二票为中心重算此 JPEG 所得原生 SIFT 坐标；作为合成纹理的已知坐标。
NEXT_STAMP = 28517.6546547
NEXT_XY = (914.9869019396554, -2311.8636314655173)


def textured_query():
    scalar = np.random.default_rng(91239).integers(0, 256, (340, 340), dtype=np.uint8)
    image = cv2.cvtColor(scalar, cv2.COLOR_GRAY2BGR)
    scale = minimap_px_per_unit(UNITS)
    corridor = CorridorImage(image, scale, NEXT_XY[0] - 170.5/scale, NEXT_XY[1] + 170./scale)
    # 原生 1080p 查询大小与半像素圆心，不触碰用户运行目录。
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[40:207, 61:228] = image[87:254, 87:254]
    return SiftCorridorLocalizer(corridor), frame


class PivotSiftPriorTests(unittest.TestCase):
    def runner(self, mode='bounded'):
        route = [dict(x=908., y=-2345.2, point_id=f'w{i}') for i in range(5)]
        route.append(dict(x=1544.9, y=-1987.4, point_id='qs-sv-008-w4'))
        config = {SCHEME_CONFIG_KEY: SCHEME_AA, experiment_registry.PIVOT_FIX_WINDOW_KEY: mode,
                  '飞行速度(单位)': SPEED/(.01*UNITS)}
        with patch.object(fixtures, 'AutopilotPatrolRunner', AAPatrolRunner):
            r, _, _, _ = fixtures.make_runner(route, config=config)
        r.pipeline = r._pipeline_factory()
        r._resumed_at = 28515.200
        r.act = SimpleNamespace(holding=True, stats={'holds': 1}, cancelled=lambda: False)
        r.brain = AABrain(r.waypoints, r.bcfg, r.gcfg, start_cursor=5)
        r.brain.phase = PIVOT
        r.brain._phase_at = 28515.912
        r.brain._pivot = dict(started=28515.912)
        r.brain._alignment_deadline = 28521.912
        r.est = NavEstimator(r.ecfg, (900.61, -2350.26), 2.33, LAST_GOOD.captured_at)
        r.est.on_hold(True, LAST_GOOD.captured_at)
        r.est.heading.hold_since = r.brain._phase_at
        self.assertTrue(self.deliver(r, LAST_GOOD))
        # 在该时刻的 KF 速度来自同一 trace。此后保持该段运动模型；
        # 只重放定位门和重置，不假造未留存的逐帧光流或箭头。
        r.est.pos.latest.x[2:] = (-2.51, -26.65)
        return r

    def deliver(self, r, fix):
        r.clock.t = fix.captured_at + .08
        r._control_frame_stamp = fix.captured_at
        return r._on_fix(fix)

    def submit(self, r, stamp=NEXT_STAMP, *, delay=.01, frame=None):
        now = r.clock.t = stamp + delay
        r._control_frame_stamp = stamp
        prior = r._fix_prior(stamp)
        with patch.object(r, '_fix_job', wraps=r._fix_job) as job:
            self.assertTrue(r._submit_fix(frame, stamp, *prior, now))
        self.assertEqual(job.call_count, 1)
        return job.call_args.args[-2:], r.pipeline.fix.take()

    def pair(self, r):
        for fix in (FIRST, SECOND):
            self.assertFalse(self.deliver(r, fix))
            self.assertEqual(r.est._last_fix_fusion['reason'], 'gate')
            self.assertGreater(r.est._last_fix_fusion['nis'], r.ecfg.fix_gate)
        self.assertEqual(r.est.pos.last_fix_at, LAST_GOOD.captured_at)
        self.assertFalse(r.est.pos.events)
        self.assertEqual([f['captured_at'] for f in r.est.recent_fixes], [LAST_GOOD.captured_at])

    def test_two_rejections_change_only_search_until_third_independent_native_fix(self):
        r = self.runner()
        self.pair(r)
        normal_center, normal_radius = r._fix_prior(NEXT_STAMP)
        model, frame = textured_query()
        r.localizer = model
        old = model.locate(frame, NEXT_STAMP, prior=normal_center, search_radius=normal_radius)
        self.assertEqual(old.reason, 'votes_outside_window')
        # 同图再核录制帧当时的 KF 中心。上面的离线 KF 只重放定位和起始速度。
        recorded = model.locate(frame, NEXT_STAMP, prior=(908.51, -2361.96), search_radius=10.*UNITS)
        self.assertEqual(recorded.reason, 'votes_outside_window')
        (center, radius), third = self.submit(r, frame=frame)
        self.assertEqual(center, SECOND.position)
        self.assertAlmostEqual(radius/UNITS, 10.)
        self.assertEqual(r.est.pos.last_fix_at, LAST_GOOD.captured_at)
        self.assertFalse(r.est.pos.events)
        self.assertTrue(r._on_fix(third))
        self.assertEqual(r.est.pos.last_fix_at, NEXT_STAMP)
        self.assertEqual(r.est._last_fix_fusion['reason'], 'reset')
        self.assertEqual([event['reason'] for event in r.est.pos.events],
                         ['consistent_rejected_fixes'])
        self.assertEqual(r.est.recent_fixes[-1]['captured_at'], NEXT_STAMP)
        self.assertLess(math.dist(r.est.recent_fixes[-1]['position'], NEXT_XY), 1.)
        self.assertFalse(r.brain.passed)

    def test_ready_second_rejection_is_drained_before_the_next_submission(self):
        r = self.runner()
        self.assertFalse(self.deliver(r, FIRST))
        r.pipeline.fix.submit(lambda: SECOND)
        # 线上真实的首次窗外源帧没有留图，本例仅核实调度时刻和实送窗口。
        stamp = 28517.4808631
        (center, _), _ = self.submit(r, stamp)
        self.assertEqual(center, SECOND.position)
        self.assertEqual(r.est.pos.last_fix_at, LAST_GOOD.captured_at)
        later = stamp+.08
        window, _ = self.submit(r, later)
        self.assertEqual(window, r._fix_prior(later))

    def test_unconfirmed_stale_or_incompatible_votes_cannot_create_a_search_center(self):
        for fixes in ((FIRST,), (FIRST, FIRST),
                      (replace(FIRST, accepted=False, reason='votes_outside_window'),
                       replace(SECOND, accepted=False, reason='votes_outside_window')),
                      (FIRST, replace(SECOND, position=(1050., -2400.))),
                      (replace(FIRST, position=(1050., -2400.)),
                       replace(SECOND, position=(1052., -2400.))),
                      (FIRST, replace(SECOND, backend='sift_scale_guarded'))):
            with self.subTest(fixes=fixes):
                r = self.runner()
                for fix in fixes:
                    self.assertFalse(self.deliver(r, fix))
                window, _ = self.submit(r)
                self.assertEqual(window, r._fix_prior(NEXT_STAMP))
                self.assertEqual(r.est.pos.last_fix_at, LAST_GOOD.captured_at)

    def test_changed_movement_context_and_rollback_keep_kf_window(self):
        changes = dict(recorded=lambda r: setattr(r.task, '_patrol_recorded_path', True),
                       new_cursor=lambda r: setattr(r.brain, 'cursor', 4),
                       new_pivot=lambda r: setattr(r.brain, '_pivot', dict(started=SECOND.captured_at+.1)),
                       new_hold=lambda r: r.act.stats.update(holds=2),
                       new_resume=lambda r: setattr(r, '_resumed_at', SECOND.captured_at+.1),
                       released=lambda r: setattr(r.act, 'holding', False),
                       retry_after_map=lambda r: setattr(r.brain, '_recovery_deadline', NEXT_STAMP+3.),
                       cruise=lambda r: setattr(r.brain, 'phase', CRUISE))
        for cause, change in changes.items():
            with self.subTest(cause=cause):
                r = self.runner()
                self.pair(r)
                change(r)
                window, _ = self.submit(r)
                self.assertEqual(window, r._fix_prior(NEXT_STAMP))
                self.assertEqual(r.est.pos.last_fix_at, LAST_GOOD.captured_at)

        r = self.runner('legacy')
        self.pair(r)
        window, _ = self.submit(r)
        self.assertEqual(window, r._fix_prior(NEXT_STAMP))

    def test_stale_pair_and_late_or_future_frame_keep_kf_window(self):
        for stamp, delay in ((SECOND.captured_at+1., .01), (NEXT_STAMP, .31), (NEXT_STAMP, -.01)):
            with self.subTest(stamp=stamp, delay=delay):
                r = self.runner()
                self.pair(r)
                window, _ = self.submit(r, stamp, delay=delay)
                self.assertEqual(window, r._fix_prior(stamp))
                self.assertEqual(r.est.pos.last_fix_at, LAST_GOOD.captured_at)

    def test_stopped_reconfirmation_uses_only_the_frozen_stop_origin(self):
        r = self.runner()
        self.pair(r)
        r.act.holding = False
        r.est.on_hold(False, SECOND.captured_at+.1)
        origin = (1001., -2250.)
        r.brain._recovery_deadline = NEXT_STAMP+4.
        r.brain._reconfirm = dict(origin=origin, origin_sigma=1., released_since=SECOND.captured_at+.1,
                                  started=SECOND.captured_at, deadline=NEXT_STAMP+1.)
        (center, radius), _ = self.submit(r)
        self.assertEqual(center, origin)
        self.assertAlmostEqual(radius/UNITS, 10.)
        self.assertEqual(r.est.pos.last_fix_at, LAST_GOOD.captured_at)

    def test_redirected_result_requires_current_context_and_native_sift(self):
        for cause in ('released', 'new_cursor', 'late', 'non_native'):
            with self.subTest(cause=cause):
                r = self.runner()
                self.pair(r)
                # 假图像后端只替换延迟返回的工作结果，保留真实提交、消费与估计器。
                result = Fix(NEXT_XY, 5.620097831768792, NEXT_STAMP, 22, 0, 52, 142, True)
                with patch.object(r.localizer, 'locate', return_value=result):
                    (center, _), ready = self.submit(r)
                self.assertEqual(center, SECOND.position)
                if cause == 'released':
                    r.act.holding = False
                elif cause == 'new_cursor':
                    r.brain.cursor -= 1
                elif cause == 'non_native':
                    ready = replace(ready, backend='sift_scale_guarded')
                else:
                    r.clock.t = NEXT_STAMP+.7
                self.assertFalse(r._on_fix(ready))
                self.assertEqual(r.est.pos.last_fix_at, LAST_GOOD.captured_at)
                self.assertFalse(r.est.pos.events)
                self.assertEqual(r.auto_report['last_pivot_fix_window']['result'], 'stale_context_or_non_native')

    def test_failed_image_match_uses_one_window_without_refreshing_last_fix(self):
        r = self.runner()
        self.pair(r)
        model, frame = textured_query()
        r.localizer = model
        frame.fill(0)
        (center, _), no_fix = self.submit(r, frame=frame)
        self.assertEqual(center, SECOND.position)
        self.assertFalse(r._on_fix(no_fix))
        self.assertEqual(r.est.pos.last_fix_at, LAST_GOOD.captured_at)
        self.assertFalse(r.est.pos.events)
        later = NEXT_STAMP+.1
        window, _ = self.submit(r, later, frame=frame)
        self.assertEqual(window, r._fix_prior(later))

    def test_busy_slot_leaves_one_redirect_for_the_next_fresh_source(self):
        r = self.runner()
        self.pair(r)
        stamp = 28517.4808631
        r.clock.t = stamp+.01
        r._control_frame_stamp = stamp
        with patch.object(r.pipeline.fix, 'submit', return_value=False):
            self.assertFalse(r._submit_fix(None, stamp, *r._fix_prior(stamp), r.clock.t))
        (center, _), _ = self.submit(r)
        self.assertEqual(center, SECOND.position)


if __name__ == '__main__':
    unittest.main()
