"""纯路径参考/控制测试；不导入任何输入后端。"""
import math
import unittest
from src.map.geometry import Point
from src.map.camera_path_control import (Actuator, ControlState, Observation, Velocity,
    build_references, step, wrap)


class PathControlTests(unittest.TestCase):
    def route(self, *points):
        return [dict(x=x,y=y,point_id=str(i)) for i,(x,y) in enumerate(points)]

    def test_fillet_tangent_curvature_and_feasibility(self):
        refs=build_references(Point(0,0),self.route((200,0),(350,150)),units=1,
                              speed_upper=10,allow_fillet=True)
        r=refs[0]
        self.assertEqual(r.corner_mode,'fillet')
        self.assertAlmostEqual(r.samples[1].curvature,0.)
        self.assertAlmostEqual(r.samples[-1].curvature,0.)
        self.assertAlmostEqual(r.samples[-1].heading_deg,45.)
        self.assertLess(r.max_curvature*10,math.radians(25)*.7)
        self.assertEqual(r.samples[-1].position,refs[1].samples[0].position)

    def test_short_sharp_or_blocked_corner_stops_without_cut_clamp(self):
        for points,kwargs in [(((20,0),(20,20)),{}),
                              (((200,0),(0,20)),{}),
                              (((200,0),(350,150)),dict(clearance=lambda p:0))]:
            r=build_references(Point(0,0),self.route(*points),units=1,speed_upper=10,
                               allow_fillet=True,**kwargs)[0]
            self.assertEqual(r.corner_mode,'stop')
            self.assertEqual(r.cut_units,0.)
            self.assertEqual(r.samples[-1].position,Point(*points[0]))

    def test_protected_point_cannot_be_fillet(self):
        for field in ('must_reach','altitude_seconds','ground_arrival'):
            route=self.route((200,0),(350,150));route[0][field]=True
            self.assertEqual(build_references(Point(0,0),route,units=1,speed_upper=10,
                allow_fillet=True)[0].corner_reason,'protected_point')

    def test_velocity_brakes_lateral_intercept_before_crossing_center(self):
        ref=build_references(Point(0,0),self.route((200,0)),units=1,speed_upper=10)[0]
        o=Observation(10,Point(30,1),True,350,10,350,Velocity(10,-4,10,0,'trusted',True),10,True,False)
        _,intent=step(ControlState(),o,ref,Actuator())
        self.assertGreater(wrap(intent.heading_deg),0.,'仍在中心上侧但向下冲时应提前向上回正')
        self.assertEqual(intent.lateral_velocity,-4)

    def test_ordered_progress_and_wrapped_angles_bad_time(self):
        r=build_references(Point(0,0),self.route((100,0)),units=1,speed_upper=10)[0]
        o=Observation(10,Point(30,0),True,359,10,359,Velocity(),10,True,False)
        state,intent=step(ControlState(),o,r,Actuator())
        self.assertLess(abs(intent.yaw_delta_deg),3)
        old=state.progress
        state,intent=step(state,Observation(9,Point(10,0),True,0,9,0,Velocity(),10,True,False),r,Actuator())
        self.assertGreaterEqual(state.progress,old)
        self.assertFalse(intent.hold_w)
        self.assertEqual(intent.reason,'invalid_time_step')

    def test_duplicate_observation_does_not_advance_progress_or_yaw(self):
        r=build_references(Point(0,0),self.route((100,0)),units=1,speed_upper=10)[0]
        o=Observation(10,Point(10,0),True,0,10,350,Velocity(),10,True,False,
                      position_captured_at=9.9)
        state,_=step(ControlState(),o,r,Actuator())
        repeated=Observation(10,Point(50,0),True,0,10,350,Velocity(),10,True,False,
                             position_captured_at=9.9)
        next_state,intent=step(state,repeated,r,Actuator())
        self.assertEqual(next_state.progress,state.progress)
        self.assertEqual(intent.yaw_delta_deg,0.)
        self.assertEqual(intent.time_quality,'duplicate')

    def test_starting_role_lag_acquires_before_infeasibility_stop(self):
        r=build_references(Point(0,0),self.route((100,0)),units=1,speed_upper=10)[0]
        o=Observation(10,Point(0,0),True,90,10,0,Velocity(),10,True,False,moving_seconds=.1)
        _,intent=step(ControlState(),o,r,Actuator())
        self.assertTrue(intent.hold_w)
        self.assertEqual(intent.phase,'acquire')
        self.assertEqual(intent.yaw_delta_deg,0.)

    def test_finite_terminal_recapture_does_not_follow_tangent_after_overshoot(self):
        r=build_references(Point(0,0),self.route((100,0)),units=1,speed_upper=10)[0]
        o=Observation(10,Point(105,1),True,0,10,0,Velocity(),10,False,True,
                      position_captured_at=10.)
        _,intent=step(ControlState(cursor=0,progress=100,last_at=9.),o,r,Actuator())
        self.assertGreater(abs(wrap(intent.heading_deg)),150.)
        self.assertFalse(intent.hold_w)

    def test_watch_velocity_does_not_authorize_measured_damping(self):
        r=build_references(Point(0,0),self.route((100,0)),units=1,speed_upper=10)[0]
        o=Observation(10,Point(20,0),True,0,10,0,Velocity(0,100,10,0,'watch',False),10,True,False)
        _,intent=step(ControlState(),o,r,Actuator())
        self.assertEqual(intent.lateral_velocity,0.)
        self.assertEqual(intent.velocity_quality,'unavailable')


if __name__=='__main__':unittest.main()
