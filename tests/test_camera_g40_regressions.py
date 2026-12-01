"""G39真实短幅转向及G38重规划缺口回归，纯状态机、无真实输入。"""
import unittest

from src.map.camera_navigation import CameraNavConfig, CameraNavigation, PositionFix
from src.map.geometry import Point


def make(heading=0.):
    return CameraNavigation(PositionFix(Point(0.,0.),100.,'tp_cache',2.),heading,
                            speed=10.,config=CameraNavConfig(units=1.))


class SourceAndReplanRegressions(unittest.TestCase):
    def test_201_displacement_cannot_decide_mouse_sign(self):
        nav=make(114.52024859234257)
        nav.heading_phase='confirmed'
        nav.camera_source='minimap_displacement'
        nav.commit_yaw(115,at=101.,moving=True)
        nav._confirm_heading(125.76151877382698,102.,'minimap_displacement')
        self.assertIsNone(nav.stop_reason,'小幅转向的位移趋势不能证明鼠标符号错误')
        self.assertEqual(len(nav._calib_samples),0,'位移趋势不能训练鼠标灵敏度')
        self.assertLessEqual(abs((nav.heading-106.8535819256759+180)%360-180),8.)

    def test_stale_position_near_predicted_goal_is_not_endpoint_confirmation(self):
        nav=make()
        nav.last_fix=PositionFix(Point(0.,0.),100.5,'minimap',45.,.6)
        nav.estimate=Point(100.,0.)
        nav.heading_phase='confirmed'
        nav._held_since_fix=1.
        nav._distance_since_fix=10.
        action=nav.decide(Point(100.,0.),now=101.5,final=True)
        self.assertNotEqual(action.reason,'route_end_confirmation')
        self.assertEqual(action.kind,'forward')

    def test_accepted_bigmap_must_replan_opposite_goal_before_forward(self):
        nav=make()
        nav.heading_phase='confirmed'
        nav.accept_bigmap(PositionFix(Point(0.,0.),100.2,'bigmap',2.,verified=True),
                          now=100.2,character_heading=0.)
        action=nav.decide(Point(-80.,0.),now=100.3)
        self.assertEqual(action.kind,'yaw','新锚点不应恢复旧目标的前进许可')

    def test_new_leg_does_not_inherit_old_blind_forward_permission(self):
        nav=make()
        nav.heading_phase='confirmed'
        nav.enter_leg(Point(0.,-80.),at=100.2)
        action=nav.decide(Point(0.,-80.),now=100.3)
        self.assertEqual(action.kind,'yaw')


class SlowTurnAndEvidenceRegressions(unittest.TestCase):
    def test_two_large_direct_reverse_observations_stop_without_auto_invert(self):
        nav=make()
        nav.config=CameraNavConfig(units=1.,max_pixels=400)
        source='minimap_arrow+W_follow'
        nav._confirm_heading(0.,100.5,source)
        for cycle in range(2):
            for step,pixels in enumerate((-400,-400,-400,-150)):
                nav.commit_yaw(pixels,at=101.+cycle*2.+step*.1,moving=True)
            nav._confirm_heading(270. if cycle==0 else 180.,102.+cycle*2.,source)
            if cycle==0:
                self.assertIsNone(nav.stop_reason)
        self.assertEqual(nav.stop_reason,'yaw_sign_mismatch')
        self.assertFalse(nav.config.invert)
        self.assertEqual(len(nav._calib_samples),0)

    def test_alternating_displacement_cannot_train_or_trip_sign_gate(self):
        nav=make(110.)
        for i,bearing in enumerate((120.,101.,126.,109.,118.)):
            nav.heading_phase='confirmed'
            nav.camera_source='minimap_displacement'
            nav.commit_yaw(115 if i%2==0 else -139,at=101.+i,moving=True)
            prior=nav.heading
            nav._confirm_heading(bearing,101.8+i,'minimap_displacement')
            self.assertIsNone(nav.stop_reason)
            self.assertLessEqual(abs((nav.heading-prior+180)%360-180),8.)
        self.assertEqual(len(nav._calib_samples),0)

    def test_online_calibration_false_is_honoured(self):
        nav=make()
        nav.config=CameraNavConfig(units=1.,max_pixels=400,auto_calibrate=False)
        source='minimap_arrow+W_follow'
        nav._confirm_heading(0.,100.,source)
        for i in range(3):
            for step,pixels in enumerate((-400,-400,-400,-150)):
                nav.commit_yaw(pixels,at=101.+i*3.+step*.1,moving=True)
            nav._confirm_heading((i+1)*90.%360,102.+i*3.,source)
        self.assertFalse(nav.sensitivity_calibrated)
        self.assertEqual(len(nav._calib_samples),0)
        self.assertEqual(nav.config.pixels_per_degree,15.)

    def test_stop_and_route_change_preserve_blind_budget(self):
        from types import SimpleNamespace
        nav=make()
        nav.start_forward(100.)
        nav.consume_motion(SimpleNamespace(key='W',epoch=1,pressed_at=100.,sampled_at=101.,
            elapsed_before=0.,elapsed_after=1.,held_seconds=1.,ended_at=101.,interruption_reason=None))
        nav.enter_leg(Point(0.,80.),at=102.)
        self.assertEqual(nav.blind_held,1.)
        self.assertEqual(nav.blind_distance,10.)

    def test_turn_coasting_is_measured_before_new_leg_yaw(self):
        from tools.camera_navigation_sim import fixture,short_route
        runner,task,physics,clock=fixture(short_route((0.,65.),(-55.,65.)))
        physics.coast_seconds=.7
        task.guard_latency=.25
        task._flight.yaw_latency=.5
        task._minimap_matcher.latency=.1;task._minimap_matcher.clock=clock
        result=runner.run()
        self.assertEqual(result['status'],'complete')
        self.assertLessEqual(physics.position.distance_to(Point(-55.,65.))+1.,12.)
        events=runner.camera_report['events']
        self.assertTrue(any(e['event']=='corner_brake' for e in events))
        self.assertTrue(any(e['event']=='turn_stop_settled' for e in events))
        self.assertTrue(any(e['event']=='leg_replan_required' for e in events))
        self.assertFalse(task._flight._held_keys)
        self.assertLess(len(task.map_events),4)
        self.assertGreater(runner.camera_report['timing']['yaw']['max_seconds'],.4)

    def test_delay_near_original_1_3_seconds_never_revives_cancelled_input(self):
        from tools.camera_navigation_sim import fixture
        from src.map.wasd_navigation import NavigationError
        runner,task,physics,clock=fixture()
        task.guard_latency=.7
        task._flight.yaw_latency=.6
        task._minimap_matcher.latency=.15;task._minimap_matcher.clock=clock
        with self.assertRaisesRegex(NavigationError,'世界帧/飞行HUD/输入门拒绝'):
            runner.run()
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task._camera_navigation_active)
        self.assertTrue(task._flight.cancelled)
        self.assertGreater(runner.camera_report['timing']['guard']['max_seconds'],.65)


class SlowCharacterSampleTests(unittest.TestCase):
    def test_two_slow_but_individually_fresh_character_frames_confirm(self):
        nav=make()
        nav.observe_character(0.,100.,now=100.)
        nav.commit_yaw(-300,at=100.1,moving=False)
        nav.start_forward(100.2)
        self.assertFalse(nav.observe_character(20.,100.8,now=100.85))
        self.assertTrue(nav.observe_character(20.,102.,now=102.05))
        self.assertTrue(nav.heading_confirmed)

    def test_old_role_angle_during_W_follow_is_not_confirmed_by_slow_samples(self):
        nav=make()
        nav.observe_character(0.,100.,now=100.)
        nav.commit_yaw(-300,at=100.1,moving=False)
        nav.start_forward(100.2)
        self.assertFalse(nav.observe_character(0.,100.8,now=100.85))
        self.assertFalse(nav.observe_character(0.,102.,now=102.05))
        self.assertFalse(nav.heading_confirmed)


if __name__=='__main__':unittest.main()
