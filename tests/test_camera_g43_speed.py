"""镜头动态速度的真实区间接线与学习门控，全部是纯模型/物理替身。"""
import math
import unittest
from types import SimpleNamespace

from src.image.flight_hud import HudSample
from src.map.camera_navigation import CameraNavConfig, CameraNavigation, PositionFix
from src.map.flight_speed_model import FlightSpeedModel
from src.map.geometry import Point
from src.map.wasd_navigation import Context, NavigationError
from tools.camera_navigation_sim import fixture, short_route


def make():
    speed=FlightSpeedModel(10.,1000.,started_at=100.)
    nav=CameraNavigation(PositionFix(Point(0.,0.),100.,'tp_cache',1.),0.,
        speed=10.,speed_model=speed,config=CameraNavConfig(units=1.))
    nav.start_forward(100.)
    return nav


def motion(before,after):
    return SimpleNamespace(key='W',epoch=1,pressed_at=100.,elapsed_before=before,
        elapsed_after=after,held_seconds=after-before,ended_at=None,interruption_reason=None)


class MotionIntegrationTests(unittest.TestCase):
    def test_new_panel_ratio_never_rewrites_consumed_motion(self):
        nav=make()
        nav.consume_motion(motion(0.,2.))
        old=tuple(nav._history)
        self.assertTrue(nav.observe_panel_speed(900,102.,now=102.))
        nav.consume_motion(motion(2.,4.))
        self.assertEqual(tuple(nav._history)[:len(old)],old)
        self.assertAlmostEqual(nav.estimate.x,10.*1.55+9.*2.)
        self.assertAlmostEqual(nav.motion_after(103.)[0].x,9.)
        self.assertAlmostEqual(nav.prediction_at(102.).x,15.5)
        self.assertAlmostEqual(nav.blind_distance,11.5*4.)
        self.assertAlmostEqual(nav.total_held,4.)

    def test_not_yet_drained_interval_splits_at_processing_effective_time(self):
        nav=make()
        nav.observe_panel_speed(900,101.9,now=102.)
        nav.consume_motion(motion(0.,4.))
        self.assertEqual([(p.before,p.after,p.speed) for p in nav._history],[(0.,2.,10.),(2.,4.,9.)])
        self.assertAlmostEqual(nav.estimate.x,33.5)

    def test_panel_expiry_splits_future_motion_without_resetting_acceleration(self):
        nav=make()
        nav.observe_panel_speed(900,100.,now=100.)
        nav.consume_motion(motion(0.,16.))
        self.assertEqual([(p.before,p.after,p.speed) for p in nav._history],[(0.,15.,9.),(15.,16.,10.)])
        self.assertAlmostEqual(nav.estimate.x,9.*14.55+10.)
        self.assertAlmostEqual(nav.blind_distance,11.5*16.)

    def test_unconfirmed_speed_increase_charges_only_future_budget(self):
        nav=make()
        nav.consume_motion(motion(0.,2.))
        spent=nav.blind_distance
        self.assertFalse(nav.observe_panel_speed(1200,102.,now=102.))
        self.assertEqual(nav.blind_distance,spent)
        self.assertEqual(nav.speed,10.)
        nav.consume_motion(motion(2.,3.))
        self.assertAlmostEqual(nav.blind_distance,spent+13.8)
        self.assertAlmostEqual(nav.estimate.x,25.5)

    def test_lower_speed_does_not_buy_extra_blind_budget(self):
        nav=make()
        nav.consume_motion(motion(0.,4.))
        spent=nav.blind_distance
        nav.observe_panel_speed(700,104.,now=104.)
        nav.observe_panel_speed(700,104.3,now=104.3)
        self.assertEqual(nav.blind_distance,spent)
        nav.consume_motion(motion(4.,6.))
        self.assertAlmostEqual(nav.blind_distance,11.5*6.)
        self.assertEqual(nav.decide(Point(500.,0.),now=106.).reason,'position_blind_budget')

    def test_capture_tail_budget_uses_saved_upper_not_current_low_speed(self):
        nav=make()
        nav.observe_panel_speed(900,100.,now=100.)
        nav.consume_motion(motion(0.,3.))
        for t in (102.5,102.8):
            nav.observe_minimap(PositionFix(nav.prediction_at(t),t,'minimap',45.,.6),now=103.)
        self.assertAlmostEqual(nav.blind_held,.2)
        self.assertAlmostEqual(nav.blind_distance,11.5*.2)
        self.assertFalse(nav.last_fix.verified)

    def test_speed_update_does_not_make_estimated_endpoint_actual(self):
        nav=make()
        nav.observe_panel_speed(900,100.,now=100.)
        nav.consume_motion(motion(0.,3.))
        self.assertFalse(nav.reached(nav.estimate,now=103.,final=True,radius=12.))
        self.assertIsNone(nav.arrival_evidence)


class CameraSpeedRunnerTests(unittest.TestCase):
    def test_explicit_selected_prior_is_current_hud_ratio_baseline(self):
        runner,task,physics,clock=fixture(panel_prior=907.)
        task.hud_panel=886
        frame,stamp=runner._guard()
        runner._detect(frame,stamp)
        self.assertEqual(runner.nav.speed_model.panel_prior,907.)
        self.assertAlmostEqual(runner.nav.speed,12.*886/907)
        self.assertEqual(runner.controller.speed,12.)
        self.assertEqual(runner.camera_report['last_speed_evidence']['captured_at'],stamp)

    def test_slow_OCR_is_rejected_without_changing_old_controller(self):
        runner,task,physics,clock=fixture(panel_prior=907.)
        task.hud_panel=886
        task.hud_latency=.8
        frame,stamp=runner._guard()
        runner._detect(frame,stamp)
        self.assertEqual(runner.nav.speed,12.)
        self.assertEqual(runner.controller.speed,12.)
        self.assertFalse(runner.camera_report['last_speed_evidence']['accepted'])

    def test_legacy_poll_start_is_not_treated_as_capture_timestamp(self):
        runner,task,physics,clock=fixture()
        task._publish_hud=lambda frame,**kw:HudSample(speed=880,speed_stamp=clock.monotonic())
        frame,stamp=runner._guard()
        runner._detect(frame,stamp)
        self.assertEqual(len(runner.nav.speed_model.states),1)
        self.assertEqual(runner.camera_report['last_speed_rejection'],'missing_exact_HUD_capture_timestamp')

    def test_steady_fine_motion_really_updates_camera_gain_only(self):
        runner,task,physics,clock=fixture(short_route((180.,0.)),speed=8.)
        result=runner.run()
        self.assertEqual(result['status'],'complete')
        updates=[e for e in runner.camera_report['events'] if e['event']=='relative_speed_gain_updated']
        self.assertGreater(len(updates),0)
        self.assertAlmostEqual(updates[0]['motion_gain'],.9)
        self.assertLess(runner.nav.speed,10.)
        self.assertEqual(runner.controller.speed,12.)
        self.assertTrue(all(not e['absolute_calibration'] for e in updates))
        self.assertTrue(all(not p['speed_prior_verified'] for p in task._first_report['pulses']))
        self.assertTrue(all(p['speed_slices'] for p in task._first_report['pulses'] if p['held_seconds']>0.))

    def test_structure_watch_never_learns_actual_speed(self):
        runner,task,physics,clock=fixture(short_route((150.,0.)),speed=8.)
        original=task._minimap_matcher.locate
        def locate(frame,**kwargs):
            position,score,method=original(frame,**kwargs)
            return position,.8,'structure_sim'
        task._minimap_matcher.locate=locate
        runner.run()
        self.assertFalse(any(e['event']=='relative_speed_gain_updated' for e in runner.camera_report['events']))
        self.assertEqual(runner.nav.speed_model.states[-1].motion_gain,1.)

    def test_high_uncertainty_arrow_cannot_train_motion_speed(self):
        runner,task,physics,clock=fixture(short_route((150.,0.)),speed=8.)
        original=runner.reader.read
        def read(frame,**kwargs):
            evidence=original(frame,**kwargs)
            return SimpleNamespace(heading=evidence.heading,uncertainty_deg=30.,to_dict=evidence.to_dict)
        runner.reader.read=read
        runner.run()
        self.assertFalse(any(e['event']=='relative_speed_gain_updated' for e in runner.camera_report['events']))
        self.assertEqual(runner.nav.speed_model.states[-1].motion_gain,1.)

    def test_displacement_heading_fallback_never_learns_speed(self):
        runner,task,physics,clock=fixture(short_route((150.,0.)),speed=8.)
        runner.reader.visible=lambda frame:False
        runner.run()
        self.assertFalse(any(e['event']=='relative_speed_gain_updated' for e in runner.camera_report['events']))
        self.assertEqual(runner.nav.speed_model.states[-1].motion_gain,1.)

    def test_changed_session_context_rejects_speed_and_input(self):
        runner,task,physics,clock=fixture()
        task._wasd_context=Context('other','camera','speed','session')
        with self.assertRaisesRegex(NavigationError,'会话'):
            runner.run()
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task._flight.events)


class MapCustodyGuardTests(unittest.TestCase):
    def accepted(self):
        nav=make()
        nav.stop_forward(100.1)
        fix=PositionFix(Point(2.,0.),100.2,'bigmap',1.,verified=True,frame_id='verified')
        nav.accept_bigmap(fix,now=100.3,stationary_verified=True)
        return nav,fix

    def test_slow_close_cannot_refresh_arrow_and_can_be_consumed_only_once(self):
        nav,fix=self.accepted()
        nav.complete_map_close(fix.captured_at,started_at=100.3,ready_at=120.3,keys_released=True)
        self.assertTrue(nav.reached(Point(3.,0.),now=120.31,final=True,radius=12.))
        self.assertFalse(nav.reached(Point(3.,0.),now=121.1,final=True,radius=12.))
        self.assertIsNone(nav.character_at)
        with self.assertRaises(NavigationError):
            nav.complete_map_close(fix.captured_at,started_at=120.4,ready_at=120.5,keys_released=True)

    def test_held_key_new_W_yaw_and_thirty_second_limit_reject_custody(self):
        for case in ('held','W','yaw','slow','wrong_capture'):
            with self.subTest(case=case):
                nav,fix=self.accepted()
                if case=='W':nav.start_forward(101.)
                if case=='yaw':nav.commit_yaw(-30,at=101.,moving=False)
                with self.assertRaises(NavigationError):
                    nav.complete_map_close(fix.captured_at+int(case=='wrong_capture'),started_at=100.3,
                        ready_at=131. if case=='slow' else 120.,keys_released=case!='held')


if __name__=='__main__':unittest.main()
