"""稳定箭头与SIFT航迹交叉确认镜头偏置；只用合成状态和假世界。"""
import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

from src.autopilot.camera_course import CameraCourseObserver
from src.autopilot.estimator import EstimatorConfig, NavEstimator
from src.autopilot.geometry import angle_diff


class CameraCourseTests(unittest.TestCase):
    def observer(self, *, heading=45., course=None, sigma=1., speed=9., now=3., mouse=(),
                 angular_rate=0., start=0.):
        obs = CameraCourseObserver(1.,9.)
        obs.reset(start, holding=True)
        course = heading if course is None else course
        ux,uy = math.cos(math.radians(course)),math.sin(math.radians(course))
        for k in range(31):
            t=k*.1
            obs.arrow(t,(heading+angular_rate*t)%360,2.)
        for k in range(13):
            t=k*.25
            obs.fix(t,(speed*t*ux,speed*t*uy),sigma)
        for t,pixels in mouse:
            obs.on_mouse(pixels,15.,t)
        return obs

    def test_agreeing_stable_arrow_and_course_recover_large_model_gap(self):
        obs=self.observer()
        evidence=obs.candidate(3.,0.)
        self.assertIsNotNone(evidence)
        self.assertAlmostEqual(evidence['heading'],45.)
        self.assertAlmostEqual(evidence['course'],45.)
        self.assertGreaterEqual(evidence['fix_count'],4)
        self.assertGreaterEqual(evidence['displacement_m'],6.)

    def test_cross_zero_uses_circular_angles(self):
        obs=self.observer(heading=359.)
        evidence=obs.candidate(3.,40.)
        self.assertAlmostEqual(evidence['heading'],359.)
        self.assertAlmostEqual(evidence['innovation'],-41.)

    def test_mouse_back_and_forth_is_not_quiet(self):
        obs=self.observer(mouse=((1.7,150),(2.,-150)))
        self.assertIsNone(obs.candidate(3.,0.))
        obs=self.observer(mouse=((2.9,15),))
        self.assertIsNone(obs.candidate(3.,0.))

    def test_turning_bad_arrow_disagreeing_course_and_low_displacement_are_rejected(self):
        cases=(dict(angular_rate=15.),dict(course=90.),dict(speed=.5),dict(sigma=4.))
        for case in cases:
            with self.subTest(case=case):
                self.assertIsNone(self.observer(**case).candidate(3.,0.))
        obs=self.observer()
        obs.arrow(3.01,45.,10.)
        self.assertIsNone(obs.candidate(3.02,0.))

    def test_small_error_is_unchanged(self):
        self.assertIsNone(self.observer().candidate(3.,40.))

    def test_old_future_duplicate_and_gapped_samples_cannot_fill_window(self):
        obs=self.observer()
        self.assertIsNone(obs.candidate(3.7,0.))
        obs=CameraCourseObserver(1.,9.);obs.reset(0.,holding=True)
        for _ in range(20):
            obs.arrow(3.,45.,2.)
            obs.fix(3.,(20.,20.),1.)
        self.assertIsNone(obs.candidate(3.,0.))
        obs=self.observer()
        self.assertIsNone(obs.candidate(1.5,0.))
        obs.arrows.clear()
        for t in (1.5,1.6,1.7,1.8,2.6,2.7,2.8,2.9,3.):obs.arrow(t,45.,2.)
        self.assertIsNone(obs.candidate(3.,0.))

    def test_release_and_reset_block_old_captured_evidence(self):
        obs=self.observer()
        obs.reset(2.7)
        self.assertIsNone(obs.candidate(3.,0.))
        obs.reset(2.8,holding=True)
        for k in range(20):
            t=1.+k*.09
            obs.arrow(t,45.,2.);obs.fix(t,(9*t,0.),1.)
        self.assertIsNone(obs.candidate(3.,0.))
        self.assertTrue(all(row[0]>=2.8 for row in obs.arrows))

    def test_discontinuous_or_reversing_position_votes_are_rejected(self):
        obs=self.observer(); obs.fixes.clear()
        for t,x in ((1.5,0.),(1.75,40.),(2.,4.5),(2.25,6.75),(2.5,9.),(2.75,11.25),(3.,13.5)):
            obs.fix(t,(x/math.sqrt(2),x/math.sqrt(2)),1.)
        self.assertIsNone(obs.candidate(3.,0.))
        obs=self.observer();obs.fixes.clear()
        for t,x in ((1.5,0.),(1.75,3.),(2.,1.),(2.25,3.),(2.5,1.),(2.75,3.),(3.,1.)):
            obs.fix(t,(x,0.),1.)
        self.assertIsNone(obs.candidate(3.,0.))

    def test_applied_window_is_not_reused_after_cooldown(self):
        obs=self.observer()
        evidence=obs.candidate(3.,0.)
        obs.applied(3.,evidence)
        self.assertIsNone(obs.candidate(3.1,0.))
        self.assertIsNone(obs.candidate(8.,0.))

    def estimator(self, enabled=True):
        return NavEstimator(EstimatorConfig(units=1.,speed=9.,camera_course_sync=enabled),
                            (0.,0.),1.,0.,camera_yaw=0.)

    def test_offset_correction_preserves_learned_ppd_and_rebases_mouse_origin(self):
        est=self.estimator()
        est.on_mouse(1700.,0.)
        est.heading.theta[1]=1./13.
        est.on_hold(True,0.)
        est._camera_course=self.observer()
        before_ppd=1./est.heading.theta[1]
        self.assertTrue(est.sync_camera_course(3.))
        self.assertAlmostEqual(est.state().camera_yaw,45.)
        self.assertAlmostEqual(est.state().pixels_per_degree,before_ppd)
        est.on_mouse(130.,3.1)
        self.assertAlmostEqual(est.state().camera_yaw,35.)
        events=[e for e in est.drain_events() if e['event']=='camera_course_sync']
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['evidence']['arrow_count'],17)

    def test_disabled_or_future_clock_cannot_apply_correction(self):
        est=self.estimator(False);est.on_hold(True,0.);est._camera_course=self.observer()
        self.assertFalse(est.sync_camera_course(3.))
        est=self.estimator();est.on_hold(True,0.);est._camera_course=self.observer()
        est.advance(4.)
        self.assertFalse(est.sync_camera_course(3.))

    def test_hold_epoch_brake_anchor_and_altitude_reset_evidence(self):
        for action in ('release','brake','anchor','altitude'):
            with self.subTest(action=action):
                est=self.estimator();est.on_hold(True,0.);est._camera_course=self.observer()
                if action=='release':est.on_hold(False,3.)
                elif action=='brake':est.on_brake(3.)
                elif action=='anchor':est.observe_anchor((0.,0.),1.,3.)
                else:est.hold_in_place(3.,4.)
                self.assertFalse(est.sync_camera_course(4.))
        est=self.estimator();est.on_hold(True,0.)
        est.on_hold(True,1.)
        self.assertEqual(est._camera_course.hold_at,0.)

    def test_only_fused_sift_positions_contribute_and_reset_has_cutoff(self):
        from unittest.mock import patch
        est=self.estimator();est.on_hold(True,0.);est.advance(2.)
        fix=SimpleNamespace(accepted=True,position=(12.,0.),sigma=1.,captured_at=1.5,inliers=10)
        with patch.object(est.pos,'observe_position',return_value=(False,20.,'gate')):
            self.assertFalse(est.observe_fix(fix))
        self.assertEqual(len(est._camera_course.fixes),0)
        with patch.object(est.pos,'observe_position',return_value=(True,0.,'')):
            est.observe_fix(replace_fix(fix,1.6),source='bigmap')
            est.observe_fix(replace_fix(fix,1.7),gate=False)
            est.observe_fix(replace_fix(fix,1.8))
        self.assertEqual(len(est._camera_course.fixes),1)
        with patch.object(est.pos,'observe_position',return_value=(True,0.,'reset')):
            est.observe_fix(replace_fix(fix,1.9))
        self.assertEqual(len(est._camera_course.fixes),0)
        self.assertEqual(est._camera_course.cutoff,2.)

    def test_raw_arrow_still_contributes_when_model_rejects_it(self):
        from unittest.mock import patch
        est=self.estimator();est.on_hold(True,0.)
        reading=SimpleNamespace(accepted=True,heading=45.,sigma_deg=2.)
        with patch.object(est.heading,'observe_character',return_value=(False,45.)):
            self.assertFalse(est.observe_arrow(reading,1.))
        self.assertEqual(est._camera_course.arrows[-1],(1.,45.,2.))


def replace_fix(fix,t):
    return SimpleNamespace(**{**vars(fix),'captured_at':t})


if __name__=='__main__':
    unittest.main()
