"""无输入的镜头证据/状态机回归，覆盖真实角色 W 跟随语义。"""
import math
from types import SimpleNamespace
import unittest

from src.map.camera_navigation import CameraNavConfig, CameraNavigation, PositionFix, active_leg_aim
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError


def make(*,heading=0.,units=1.,speed=10.):
    return CameraNavigation(PositionFix(Point(0.,0.),100.,'tp_cache',2.),heading,
                            speed=speed,config=CameraNavConfig(units=units))


def sample(before,after,*,pressed=100.,epoch=1,ended=False):
    return SimpleNamespace(key='W',epoch=epoch,pressed_at=pressed,sampled_at=pressed+after,
        elapsed_before=before,elapsed_after=after,held_seconds=after-before,
        ended_at=pressed+after if ended else None,interruption_reason=None)


class HeadingProtocolTests(unittest.TestCase):
    def test_stopped_arrow_never_overwrites_rotated_camera_prior(self):
        nav=make()
        nav.observe_character(0.,100.,now=100.)
        nav.commit_yaw(-360,at=100.1,moving=False)
        expected=nav.camera_heading
        for t in (100.2,100.5,101.):
            nav.observe_character(0.,t,now=t)
        self.assertEqual(nav.camera_heading,expected)
        self.assertEqual(nav.character_heading,0.)
        self.assertFalse(nav.heading_confirmed)

    def test_initial_stable_old_arrow_is_not_W_follow_completion(self):
        nav=make()
        nav.observe_character(0.,100.,now=100.)
        nav.commit_yaw(-360,at=100.1,moving=False)
        nav.start_forward(100.2)
        for t in (100.7,100.95,101.2):
            self.assertFalse(nav.observe_character(0.,t,now=t))
        self.assertFalse(nav.heading_confirmed)
        self.assertAlmostEqual(nav.camera_heading,24.)

    def test_rotating_arrow_requires_stability_after_W_follow(self):
        nav=make()
        nav.observe_character(0.,100.,now=100.)
        nav.commit_yaw(-360,at=100.1,moving=False)
        nav.start_forward(100.2)
        self.assertFalse(nav.observe_character(8.,100.7,now=100.7))
        self.assertFalse(nav.observe_character(18.,100.85,now=100.85))
        self.assertFalse(nav.observe_character(24.,101.,now=101.))
        nav.observe_character(24.,101.6,now=101.6)
        self.assertTrue(nav.observe_character(24.,101.85,now=101.85))
        self.assertTrue(nav.heading_confirmed)
        self.assertAlmostEqual(nav.camera_heading,24.)
        self.assertIn('W_follow',nav.camera_source)

    def test_arrow_still_closing_on_camera_prior_is_not_follow_confirmation(self):
        # 持 W 弧线转：镜头已到 30°，角色约 27°/s 跟随；5° 量化箭头在 0.2s 内不变不算跟上。
        nav=make()
        nav.observe_character(0.,100.,now=100.)
        nav.start_forward(100.)
        nav.commit_yaw(-360,at=100.1,moving=True)
        nav.commit_yaw(-90,at=100.15,moving=True)
        self.assertAlmostEqual(nav.camera_heading,30.)
        for t,h in ((100.3,5.),(100.4,5.),(100.5,10.),(100.6,10.),(100.7,15.),(100.8,15.),(100.9,15.)):
            self.assertFalse(nav.observe_character(h,t,now=t),t)
        self.assertAlmostEqual(nav.camera_heading,30.)
        for t in (101.,101.1,101.2,101.3,101.4,101.5,101.6):
            nav.observe_character(30.,t,now=t)
        self.assertTrue(nav.heading_confirmed)
        self.assertAlmostEqual(nav.camera_heading,30.)

    def test_following_never_issues_more_yaw_on_lagging_arrow(self):
        nav=make()
        nav.commit_yaw(-360,at=100.1,moving=False)
        nav.start_forward(100.2)
        action=nav.decide(Point(0.,80.),now=100.9)
        self.assertEqual(action.kind,'forward')
        self.assertEqual(action.reason,'waiting_for_character_W_follow')
        self.assertEqual(nav.turn_epoch,1)

    def test_follow_timeout_has_its_own_anchor_reason(self):
        nav=make()
        nav.start_forward(100.)
        action=nav.decide(Point(0.,80.),now=102.6)
        self.assertEqual((action.kind,action.reason),('reanchor','W_follow_evidence_timeout'))
        self.assertEqual(nav.blind_held,0.)

    def test_repeated_and_future_arrows_cannot_vote(self):
        nav=make()
        nav.start_forward(100.)
        self.assertFalse(nav.observe_character(0.,100.5,now=100.5))
        self.assertFalse(nav.observe_character(0.,100.5,now=100.8))
        self.assertFalse(nav.observe_character(90.,100.9,now=100.8))
        self.assertFalse(nav.heading_confirmed)
        self.assertEqual(nav.character_heading,0.)

    def test_zero_timestamp_is_a_valid_forward_origin(self):
        nav=make()
        nav.start_forward(0.)
        nav.observe_character(0.,.5,now=.5)
        self.assertTrue(nav.observe_character(0.,.75,now=.75))

    def test_bigmap_idle_arrow_is_not_camera_measurement(self):
        nav=make()
        nav.commit_yaw(-360,at=100.1,moving=False)
        nav.accept_bigmap(PositionFix(Point(0.,0.),101.,'bigmap',2.,verified=True),
                          now=101.,character_heading=0.)
        self.assertEqual(nav.camera_heading,24.)
        self.assertEqual(nav.character_heading,0.)
        self.assertFalse(nav.heading_confirmed)

    def test_bigmap_after_W_follow_can_confirm_camera(self):
        nav=make()
        nav.commit_yaw(-360,at=100.1,moving=False)
        nav.start_forward(100.2)
        nav.consume_motion(sample(0.,1.3,pressed=100.2,ended=True))
        nav.accept_bigmap(PositionFix(nav.estimate,102.,'bigmap',2.,verified=True),
                          now=102.,character_heading=24.)
        self.assertTrue(nav.heading_confirmed)
        self.assertEqual(nav.camera_heading,24.)

    def test_pending_opposite_pixels_do_not_train_absolute_pixel_sum(self):
        nav=make()
        nav.start_forward(100.)
        nav.observe_character(0.,100.5,now=100.5)
        nav.observe_character(0.,100.75,now=100.75)
        nav.commit_yaw(-90,at=100.9,moving=True)
        nav.commit_yaw(90,at=101.,moving=True)
        nav.observe_character(0.,101.5,now=101.5)
        nav.observe_character(0.,101.75,now=101.75)
        self.assertEqual(len(nav._calib_samples),0)
        self.assertEqual(nav.config.pixels_per_degree,15.)

    def test_small_arrow_delta_is_not_sign_or_sensitivity_evidence(self):
        nav=make()
        nav.start_forward(100.)
        nav.observe_character(0.,100.5,now=100.5)
        nav.observe_character(0.,100.75,now=100.75)
        nav.commit_yaw(-300,at=101.,moving=True)
        nav.observe_character(340.,101.5,now=101.5)
        nav.observe_character(340.,101.75,now=101.75)
        self.assertIsNone(nav.stop_reason)
        self.assertEqual(len(nav._calib_samples),0)


class PositionAndBudgetTests(unittest.TestCase):
    def fix(self,x,y,t,score=.6):
        return PositionFix(Point(x,y),t,'minimap',45.,score)

    def test_motion_intervals_are_consumed_once(self):
        nav=make()
        nav.start_forward(100.)
        s=sample(0.,1.)
        nav.consume_motion(s)
        distance=nav.estimate.x
        nav.consume_motion(s)
        self.assertEqual(nav.estimate.x,distance)
        self.assertAlmostEqual(nav.total_held,1.)
        self.assertAlmostEqual(distance,5.5)

    def test_motion_gap_or_overlap_is_rejected(self):
        for before in (.2,.8):
            with self.subTest(before=before):
                nav=make()
                nav.consume_motion(sample(0.,.5))
                with self.assertRaises(NavigationError):nav.consume_motion(sample(before,1.))

    def test_capture_tail_uses_capture_time_not_processing_time(self):
        nav=make()
        nav.consume_motion(sample(0.,1.))
        tail,held=nav.motion_after(100.5)
        self.assertAlmostEqual(tail.x,5.5-.5*.5/(2*.9)*10.)
        self.assertAlmostEqual(held,.5)
        self.assertAlmostEqual(nav.prediction_at(100.5).x,.5*.5/(2*.9)*10.)

    def test_stopped_UI_time_does_not_consume_or_renew_blind_budget(self):
        nav=make()
        nav.consume_motion(sample(0.,1.,ended=True))
        before=nav.blind_held
        nav.decide(Point(100.,0.),now=200.)
        self.assertEqual(nav.blind_held,before)
        self.assertEqual(nav.total_held,1.)

    def test_blind_budget_is_exact_actual_motion(self):
        nav=make()
        nav.consume_motion(sample(0.,6.))
        action=nav.decide(Point(100.,0.),now=106.)
        self.assertEqual(action.reason,'position_blind_budget') # 60m 上限先耗尽
        self.assertEqual(nav.blind_held,6.)

    def test_recovery_requires_new_consistent_frames_and_renews_at_capture(self):
        nav=make()
        nav.consume_motion(sample(0.,2.))
        self.assertFalse(nav.observe_minimap(self.fix(13.,0.,101.5),now=101.5))
        self.assertTrue(nav.observe_minimap(self.fix(15.5,0.,102.),now=102.))
        self.assertEqual(nav.position_phase,'minimap')
        self.assertEqual(nav.blind_held,0.)
        nav.consume_motion(sample(2.,2.5))
        self.assertAlmostEqual(nav.blind_held,.5)
        self.assertFalse(nav.observe_minimap(self.fix(15.5,0.,102.),now=102.5))
        self.assertAlmostEqual(nav.blind_held,.5)

    def test_watch_needs_three_frames_not_a_zero_trusted_threshold(self):
        nav=make()
        for t in (100.,100.25):
            self.assertFalse(nav.observe_minimap(self.fix(0.,0.,t,.3),now=t))
        self.assertTrue(nav.observe_minimap(self.fix(0.,0.,100.5,.3),now=100.5))
        self.assertFalse(nav.last_fix.verified)
        self.assertEqual(nav.last_fix.score,.3)

    def test_coherent_false_peak_cannot_bypass_jump_gate_by_restarting_window(self):
        nav=make()
        nav.observe_minimap(self.fix(0.,0.,100.),now=100.)
        nav.observe_minimap(self.fix(0.,0.,100.25),now=100.25)
        for t in (100.5,100.75,101.):
            self.assertFalse(nav.observe_minimap(self.fix(30.,0.,t),now=t))
        self.assertEqual(nav.last_fix.position,Point(0.,0.))

    def test_outlier_bigmap_never_resets_blind_budget(self):
        nav=make()
        nav.consume_motion(sample(0.,3.))
        with self.assertRaisesRegex(NavigationError,'可达'):
            nav.accept_bigmap(PositionFix(Point(1000.,0.),104.,'bigmap',2.,verified=True),now=104.)
        self.assertEqual(nav.blind_held,3.)
        self.assertEqual(nav.reanchors,0)

    def test_plausible_bigmap_is_not_vetoed_by_stable_minimap(self):
        nav=make()
        nav.observe_minimap(self.fix(0.,0.,100.),now=100.)
        nav.observe_minimap(self.fix(0.,0.,100.25),now=100.25)
        nav.consume_motion(sample(0.,1.))
        nav.accept_bigmap(PositionFix(Point(8.,0.),101.5,'bigmap',2.,verified=True),now=101.5)
        self.assertEqual(nav.estimate,Point(8.,0.))
        self.assertEqual(nav.blind_held,0.)

    def test_estimated_endpoint_is_not_completion(self):
        nav=make()
        nav.estimate=Point(80.,0.)
        self.assertFalse(nav.reached(Point(80.,0.),now=101.,final=True))
        action=nav.decide(Point(80.,0.),now=101.,final=True)
        self.assertNotEqual(action.kind,'reached')
        self.assertNotEqual(action.reason,'route_end_confirmation')

    def test_final_arrival_requires_fresh_bigmap_with_error_bound(self):
        nav=make()
        nav.consume_motion(sample(0.,7.))
        nav.accept_bigmap(PositionFix(Point(68.,0.),108.,'bigmap',2.,verified=True),now=108.)
        self.assertTrue(nav.reached(Point(70.,0.),now=108.1,final=True))
        self.assertFalse(nav.reached(Point(70.,0.),now=110.,final=True))

    def test_rejected_final_radius_does_not_open_map_again_without_moving(self):
        nav=make()
        nav.consume_motion(sample(0.,6.))
        nav.accept_bigmap(PositionFix(Point(55.,0.),107.,'bigmap',5.,verified=True),now=107.)
        action=nav.decide(Point(65.,0.),now=107.1,final=True)
        self.assertNotEqual(action.kind,'reanchor')

    def test_stopped_bigmap_processing_preserves_original_capture_time(self):
        nav=make()
        nav.consume_motion(sample(0.,1.,ended=True))
        fix=PositionFix(Point(5.,0.),102.,'bigmap',2.,verified=True)
        nav.accept_bigmap(fix,now=106.,stationary_verified=True)
        self.assertEqual(nav.last_fix.captured_at,102.)
        self.assertTrue(nav.reached(Point(5.,0.),now=106.,final=True))
        self.assertEqual(nav.blind_held,0.)

    def test_old_bigmap_while_moving_cannot_use_stopped_processing_window(self):
        nav=make()
        nav.start_forward(100.)
        nav.consume_motion(sample(0.,1.))
        with self.assertRaises(NavigationError):
            nav.accept_bigmap(PositionFix(Point(5.,0.),100.,'bigmap',2.,verified=True),now=104.)

    def test_aim_never_reacquires_another_leg(self):
        point=active_leg_aim(Point(50.,30.),Point(0.,0.),Point(100.,0.),units=1.)
        self.assertEqual(point,Point(75.,0.))

    def test_invalid_config_or_absolute_minimap_is_rejected(self):
        with self.assertRaises(NavigationError):CameraNavConfig(trusted_score=.2)
        with self.assertRaises(NavigationError):PositionFix(Point(0.,0.),100.,'minimap',2.,.9,verified=True)
        with self.assertRaises(NavigationError):make(speed=float('nan'))


if __name__=='__main__':unittest.main()
