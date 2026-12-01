"""无输入的镜头证据/状态机回归，覆盖真实角色 W 跟随语义。"""
import math
from types import SimpleNamespace
import unittest

from src.map.candidates.path_control_v1.camera_navigation import CameraNavConfig, CameraNavigation, PositionFix, active_leg_aim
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


class IndependentMotionTests(unittest.TestCase):
    def feed(self, nav, *, score=.6, method='', times=(100.,100.2,100.4,100.6,100.8), frame_id=''):
        for t in times:
            nav.observe_minimap(PositionFix(Point(10.*(t-100.), 2.*(t-100.)), t,
                'minimap', .2, score, method, frame_id=frame_id), now=t)

    def test_capture_fit_never_uses_prediction_or_speed_model(self):
        nav=make(speed=100.)
        self.feed(nav)
        motion=nav.motion_estimate(101.)
        self.assertTrue(motion.valid)
        self.assertEqual(motion.quality, 'trusted')
        self.assertAlmostEqual(motion.vx, 10.)
        self.assertAlmostEqual(motion.vy, 2.)
        self.assertAlmostEqual(motion.captured_at, 100.8)
        self.assertAlmostEqual(motion.residual_units, 0.)
        self.assertEqual(motion.stamp, motion.captured_at)
        self.assertEqual(motion.uncertainty_speed, motion.uncertainty_units)
        nav.consume_motion(sample(0.,1.))
        self.assertEqual(nav.motion_estimate(101.).vx, motion.vx)
        self.assertEqual(nav.motion_estimate(101.).sample_count, motion.sample_count)

    def test_duplicate_image_and_duplicate_capture_do_not_vote(self):
        nav=make()
        self.feed(nav, frame_id='one_image')
        self.assertFalse(nav.motion_estimate(100.8).valid)
        self.assertEqual(nav.motion_estimate(100.8).sample_count, 1)
        fix=nav.last_fix
        self.assertFalse(nav.observe_minimap(fix, now=fix.captured_at))
        self.assertEqual(nav.motion_estimate(100.8).sample_count, 1)

    def test_watch_and_structure_never_become_trusted_velocity(self):
        for score,method in ((.3,''),(.8,'structure_coarse')):
            with self.subTest(method=method):
                nav=make()
                self.feed(nav, score=score, method=method)
                motion=nav.motion_estimate(100.8)
                self.assertEqual(motion.quality, 'watch')
                self.assertFalse(motion.valid)
                self.assertAlmostEqual(motion.vx, 10.)
                self.assertFalse(nav.heading_confirmed)

    def test_gap_and_reanchor_break_measurement_epoch(self):
        nav=make()
        self.feed(nav)
        epoch=nav.motion_estimate(100.8).epoch
        nav.observe_minimap(PositionFix(Point(8.,1.6),102.,'minimap',.2,.6),now=102.)
        motion=nav.motion_estimate(102.)
        self.assertFalse(motion.valid)
        self.assertGreater(motion.epoch, epoch)
        self.assertEqual(motion.sample_count, 1)
        nav.accept_bigmap(PositionFix(Point(0.,0.),102.1,'bigmap',1.,verified=True),now=102.1)
        self.assertEqual(nav.motion_estimate(102.1).quality, 'missing')

    def test_fresh_boundary_matches_control_position(self):
        nav=make()
        self.feed(nav)
        nav.estimate=Point(-10., -10.)
        boundary=nav.last_fix.captured_at+nav.config.frame_max_age
        self.assertTrue(nav.motion_estimate(boundary).valid)
        self.assertEqual(nav.control_position(boundary), nav.last_fix.position)
        self.assertEqual(nav.motion_estimate(boundary+1e-6).quality, 'stale')
        self.assertEqual(nav.control_position(boundary+1e-6), nav.estimate)

    def test_velocity_residual_rejects_non_linear_capture_window(self):
        nav=make()
        for i,x in enumerate((0.,0.,7.,0.,7.,0.)):
            t=100.+i*.2
            nav.observe_minimap(PositionFix(Point(x,0.),t,'minimap',.1,.6),now=t)
        self.assertEqual(nav.motion_estimate(101.).quality, 'rejected')
        self.assertFalse(nav.motion_estimate(101.).valid)


class HeadingHistoryAndSeparationTests(unittest.TestCase):
    def test_delayed_motion_splits_capture_and_actual_yaw_history(self):
        nav=make()
        nav.start_forward(100.)
        nav.observe_character(0.,100.,now=100.)
        nav.commit_yaw(-360,at=100.25,moving=True)
        nav.observe_character(90.,100.8,now=100.8)
        nav.consume_motion(sample(0.,1.))
        slices=list(nav._history)
        self.assertEqual(slices[0].heading,0.)
        self.assertEqual(slices[0].turn_epoch,0)
        self.assertTrue(any(s.turn_epoch == 1 and s.heading == 24. for s in slices))
        self.assertEqual(slices[-1].heading,90.)
        self.assertEqual(nav.motion_heading_at(100.1),0.)

    def test_jump_rejected_without_clamping_and_wrapped_delta_allowed(self):
        nav=make(heading=355.)
        nav.observe_character(355.,100.,now=100.)
        nav.observe_character(5.,100.1,now=100.1)
        self.assertEqual(nav.character_heading,5.)
        self.assertFalse(nav.observe_character(170.,100.2,now=100.2))
        self.assertEqual(nav.follow_rejection,'character_heading_jump')
        self.assertEqual(nav.character_heading,5.)
        self.assertEqual(nav.motion_heading_at(100.3),5.)

    def test_lagging_quantized_role_does_not_drag_camera_prior(self):
        nav=make()
        nav.observe_character(0.,100.,now=100.)
        nav.start_forward(100.)
        nav.commit_yaw(-360,at=100.1,moving=True)
        for t,h in ((100.6,8.),(100.85,8.),(101.1,8.),(101.35,12.),(101.6,16.)):
            self.assertFalse(nav.observe_character(h,t,now=t))
            self.assertEqual(nav.camera_heading,24.)
        for t in (101.85,102.1,102.35):
            nav.observe_character(24.,t,now=t)
        self.assertTrue(nav.heading_confirmed)
        self.assertEqual(nav.camera_heading,24.)

    def test_independent_steady_response_confirms_with_one_bounded_correction(self):
        nav=make()
        nav.observe_character(0.,100.,now=100.)
        nav.start_forward(100.)
        nav.commit_yaw(-360,at=100.1,moving=True)
        for i in range(12):
            t=100.6+i*.2
            nav.observe_character(12.,t,now=t)
        self.assertTrue(nav.heading_confirmed)
        self.assertAlmostEqual(nav.camera_heading,19.8)
        self.assertEqual(len(nav._calib_samples),0)
        event=next(e for e in nav.events if e['event']=='heading_confirmed')
        self.assertAlmostEqual(event['correction_deg'],-4.2)
        self.assertAlmostEqual(event['measured_heading'],12.)

    def test_small_yaw_preserves_confirmation_but_cumulative_budget_does_not(self):
        nav=make()
        nav.start_forward(100.)
        nav.observe_character(0.,100.5,now=100.5)
        nav.observe_character(0.,100.75,now=100.75)
        nav.commit_yaw(-30,at=100.8,moving=True)
        self.assertTrue(nav.heading_confirmed)
        nav.commit_yaw(-30,at=100.9,moving=True)
        self.assertTrue(nav.heading_confirmed)
        nav.commit_yaw(-45,at=101.,moving=True)
        self.assertFalse(nav.heading_confirmed)

    def test_public_camera_state_does_not_confuse_phase_with_capture_freshness(self):
        nav=make()
        nav.start_forward(100.)
        nav.observe_character(0.,100.5,now=100.5)
        nav.observe_character(0.,100.75,now=100.75)
        state=nav.camera_estimate(102.)
        self.assertTrue(state.confirmed)
        self.assertFalse(state.fresh)
        self.assertEqual(state.confirmed_at,nav.heading_confirmed_at)

    def test_only_independent_stationary_evidence_resets_follow_wall_not_blind_budget(self):
        nav=make()
        nav.start_forward(100.)
        nav.consume_motion(sample(0.,1.,ended=True))
        wall=nav._follow_wall_started
        nav.start_forward(102.)
        self.assertEqual(nav._follow_wall_started,wall)
        nav.stop_forward(102.)
        nav.advance_coast(107.)
        before=(nav.blind_held,nav.blind_distance)
        nav.confirm_stationary(107.)
        self.assertIsNone(nav._follow_wall_started)
        self.assertEqual((nav.blind_held,nav.blind_distance),before)
        nav.start_forward(108.)
        self.assertEqual(nav._follow_wall_started,108.)
        self.assertEqual((nav.blind_held,nav.blind_distance),before)

    def test_complex_reverse_yaws_do_not_train_ppd(self):
        nav=make()
        source='minimap_arrow+W_follow'
        nav._confirm_heading(0.,100.,source)
        nav.commit_yaw(-360,at=100.1,moving=True)
        nav.commit_yaw(180,at=100.2,moving=True)
        nav.commit_yaw(-360,at=100.3,moving=True)
        nav._confirm_heading(36.,102.,source)
        self.assertEqual(len(nav._calib_samples),0)


if __name__=='__main__':unittest.main()
