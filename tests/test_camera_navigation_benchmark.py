"""基准门反例及仿真历史时序。纯离线，无controller/输入后端替换。"""
import json
import math
from pathlib import Path
import unittest

from src.map.geometry import Point
from tools.camera_navigation_benchmark_sim import SimClock, SimPhysics, SimTask, HistorySensor, SimMatcher
from tools.benchmark_camera_navigation import (evaluate, active_tracking, freeze_references,
                                               load_fixture, PROFILES)


def row(t,x,y,cursor=1):
    return dict(t=t,x=x,y=y,vx=1.,vy=0.,camera=0.,role=0.,W_held=True,cursor=cursor)


class MetricCounterexamples(unittest.TestCase):
    def setUp(self):
        self.acceptance=dict(load_fixture()['acceptance'])
        self.points=[dict(point_id='origin',x=0.,y=0.,radius_m=1.),
                     dict(point_id='a',x=50.,y=0.,radius_m=1.),
                     dict(point_id='b',x=100.,y=0.,radius_m=1.)]
        self.origin=dict(x=0.,y=0.)
        self.passed=[dict(point_id=p['point_id'],kind='arrival') for p in self.points]
    def metric(self,truth,**kwargs):
        return evaluate(truth,self.points,self.origin,1.,kwargs.get('passed',self.passed),
                        kwargs.get('events',[]),kwargs.get('status','complete'),self.acceptance)
    def test_complete_without_true_arrival_is_failure(self):
        result=self.metric([row(i,i,15.) for i in range(101)])
        self.assertFalse(result['pass_normal'])
        self.assertFalse(result['gates']['ordered_true_arrivals'])
        self.assertFalse(result['gates']['straight_max'])
    def test_exact_ordered_straight_passes(self):
        result=self.metric([row(i/2.,i,0.,1 if i<50 else 2) for i in range(101)])
        self.assertTrue(result['pass_normal'],result)
    def test_neighboring_parallel_line_cannot_hide_wrong_current_segment(self):
        self.points[2].update(x=50.,y=30.)
        self.points.append(dict(point_id='nearby',x=0.,y=30.,radius_m=1.))
        result=self.metric([row(i/2.,i,30.) for i in range(51)])
        self.assertGreater(result['straight_max_m'],20.)
        self.assertFalse(result['gates']['straight_max'])
    def test_later_return_does_not_retroactively_reach_wrong_order(self):
        result=self.metric([row(0,0.,0.),row(1,100.,0.,2),row(2,50.,0.,1)])
        self.assertIsNotNone(result['point_ranges'][1]['ordered_reach'])
        self.assertIsNone(result['point_ranges'][2]['ordered_reach'])
        self.assertEqual(result['point_ranges'][2]['global_min_range_m'],0.)
    def test_skipped_kind_or_missing_id_fails_even_with_true_path(self):
        truth=[row(i/2.,i,0.) for i in range(101)]
        passed=[dict(p) for p in self.passed];passed[1]['kind']='auto_skipped'
        self.assertFalse(self.metric(truth,passed=passed)['gates']['zero_skipped'])
    def test_tail_inertia_after_final_arrival_is_not_discarded(self):
        truth=[row(i/2.,i,0.) for i in range(101)]+[row(60,130.,0.,3)]
        result=self.metric(truth)
        self.assertTrue(result['gates']['ordered_true_arrivals'])
        self.assertFalse(result['gates']['overshoot'])
    def test_nonfinite_truth_fails(self):
        self.assertEqual(self.metric([row(0,math.nan,0.)])['failures'],['nonfinite_or_empty_truth'])
    def test_finite_but_excessive_budget_fails(self):
        result=self.metric([row(i*5.,i,0.) for i in range(101)])
        self.assertFalse(result['gates']['finite_duration'])
    def test_corner_far_detour_not_relabelled_as_corner(self):
        result=self.metric([row(i/2.,i,20. if 35<i<65 else 0.) for i in range(101)])
        self.assertFalse(result['gates']['straight_max'])
    def test_planned_leg_yaw_sign_change_not_counted_as_reversal(self):
        truth=[row(i/2.,i,0.,1 if i<50 else 2) for i in range(101)]
        events=[dict(event='yaw',at=10.,pixels=100),dict(event='yaw',at=30.,pixels=-100)]
        self.assertEqual(self.metric(truth,events=events)['unplanned_yaw_reversals_by_leg'],{})
    def test_active_tracking_diagnostic_cannot_override_arrival_gate(self):
        truth=[row(i/2.,i,2.,1 if i<50 else 2) for i in range(101)]
        self.assertEqual(active_tracking(truth,self.points,self.origin,1.)['p95_m'],2.)
        self.assertFalse(self.metric(truth)['gates']['ordered_true_arrivals'])
    def test_corner_gate_has_failing_counterexample(self):
        truth=[row(i/2.,i,20. if i==45 else 0.,1 if i<50 else 2) for i in range(101)]
        self.assertFalse(self.metric(truth)['gates']['corner_corridor'])
    def test_same_leg_repeated_yaw_reversals_fail(self):
        truth=[row(i/2.,i,0.,1 if i<50 else 2) for i in range(101)]
        events=[dict(event='yaw',at=2.+i,pixels=100 if i%2 else -100) for i in range(8)]
        result=self.metric(truth,events=events)
        self.assertFalse(result['gates']['yaw_reversals'])
    def test_excessive_left_right_crossings_fail(self):
        truth=[row(i/2.,i,2. if i%2 else -2.) for i in range(101)]
        self.assertFalse(self.metric(truth)['gates']['crossings'])
    def test_length_gate_rejects_finite_repeated_backtracking(self):
        truth=[row(i/10.,20.+(i%2)*20.,0.) for i in range(101)]
        self.assertFalse(self.metric(truth)['gates']['finite_length'])
    def test_isolated_large_outlier_fails_max_even_when_p95_passes(self):
        truth=[row(i/2.,i,11. if i==25 else 0.,1 if i<50 else 2) for i in range(101)]
        result=self.metric(truth)
        self.assertTrue(result['gates']['straight_p95'])
        self.assertFalse(result['gates']['straight_max'])
    def test_systematic_six_meter_offset_fails_p95_but_not_max(self):
        truth=[row(i/2.,i,0. if i in (0,50,100) else 6.,1 if i<50 else 2) for i in range(101)]
        result=self.metric(truth)
        self.assertFalse(result['gates']['straight_p95'])
        self.assertTrue(result['gates']['straight_max'])
    def test_reference_hash_is_deterministic_and_predeclared(self):
        data=load_fixture();origin=dict(zip(('x','y'),data['initial']['cached_pose']))
        one=freeze_references(origin,data['waypoints'],data['units_per_meter'],9.07*data['units_per_meter'])
        two=freeze_references(origin,data['waypoints'],data['units_per_meter'],9.07*data['units_per_meter'])
        self.assertEqual(one['sha256'],two['sha256'])
        self.assertEqual(len(one['references']),14)
    def test_frozen_fixture_identity_and_combined_pressure(self):
        data=load_fixture()
        self.assertEqual(data['source']['sha256'],'7f9f91fef6444adad8f4f993617a818634f590d1d7331995a44d3103c7624270')
        self.assertEqual(len(data['waypoints']),14)
        self.assertFalse(data['initial']['verified'])
        self.assertEqual(data['waypoints'][0]['actions']['altitude_seconds'],7.)
        self.assertEqual(data['waypoints'][13]['ui_1based'],14)
        p=PROFILES['slow25_noise']
        self.assertEqual((p['turn_rate'],p['noise_m']),(25.,.7));self.assertGreater(p['drop'],0.)
        self.assertEqual(PROFILES['slow_capture500']['processing'],.5)
        self.assertEqual(PROFILES['latency700']['processing'],.7)
        self.assertGreater(PROFILES['latency700']['frame_age']+PROFILES['latency700']['processing'],.75)


class HistoricalSimulatorTests(unittest.TestCase):
    def setup_sim(self,**options):
        clock=SimClock();physics=SimPhysics(clock,speed=10.)
        task=SimTask(clock,physics,[dict(x=0.,y=0.)]);task._patrol_units=1.
        sensor=HistorySensor(task,**options)
        return clock,physics,task,sensor
    def test_old_frame_has_old_pose_not_current_pose_with_fake_stamp(self):
        clock,physics,task,sensor=self.setup_sim(cadence=.1)
        physics.w_started=clock.now;clock.sleep(.6)
        old=sensor.frame(clock.now-.4)
        self.assertLess(old.position.x,physics.position.x)
        self.assertAlmostEqual(old.stamp,100.2)
        task.frame_age=.4;task._patrol_cruise_guard()
        self.assertEqual(task._frame.position,old.position)
    def test_capture_cadence_is_independent_of_reads_and_processing(self):
        clock,physics,task,sensor=self.setup_sim(cadence=.1)
        physics.w_started=clock.now;clock.sleep(.25)
        task._patrol_cruise_guard();frame=task._frame
        matcher=SimMatcher(latency=.23,clock=clock)
        measurement=matcher.locate(frame)
        self.assertEqual(measurement[0],(frame.position.x,frame.position.y))
        self.assertGreater(physics.position.x,frame.position.x)
        self.assertEqual(len(sensor.frames),5)
        self.assertTrue(all(abs(b-a-.1)<1e-8 for a,b in zip(sensor.stamps,sensor.stamps[1:])))
    def test_seed_fixes_noise_and_drop_sequence(self):
        first=self.setup_sim(cadence=.1,noise_m=.7,drop_probability=.3,seed=206)
        second=self.setup_sim(cadence=.1,noise_m=.7,drop_probability=.3,seed=206)
        first[0].sleep(2.);second[0].sleep(2.)
        self.assertEqual([(f.position,f.dropped) for f in first[3].frames],
                         [(f.position,f.dropped) for f in second[3].frames])
        self.assertTrue(any(f.dropped for f in first[3].frames))
    def test_yaw_effect_delay_is_not_send_latency(self):
        clock,physics,task,_=self.setup_sim()
        physics.yaw_effect_delay=.2;task._flight.yaw_latency=.03
        task._flight.camera_yaw(-150,screen_guard=lambda:True)
        self.assertEqual(physics.camera,0.)
        self.assertAlmostEqual(clock.now,100.03)
        clock.sleep(.18)
        self.assertAlmostEqual(physics.camera,10.)
    def test_continuous_response_not_reset_by_repeated_yaws(self):
        results={}
        for response in ('continuous_rate','restart_lag'):
            clock,physics,task,_=self.setup_sim()
            physics.response_model=response;physics.turn_rate=25.;physics.lag=.2
            physics.w_started=clock.now
            for _ in range(10):
                physics.send_yaw(-30.);clock.sleep(.1)
            results[response]=physics.character
        self.assertGreater(results['continuous_rate'],5.)
        self.assertEqual(results['restart_lag'],0.)
    def test_role_rate_and_vector_lag_are_independent(self):
        clock,physics,_,_=self.setup_sim()
        physics.response_model='continuous_rate';physics.turn_rate=25.;physics.lag=0.
        physics.vector_lag=.5;physics.w_started=clock.now;physics.camera=90.
        clock.sleep(1.)
        self.assertLessEqual(physics.character,25.00001)
        self.assertLess(math.degrees(math.atan2(physics.vy,physics.vx)),physics.character)
    def test_truth_cadence_and_required_fields(self):
        clock,_,_,sensor=self.setup_sim(truth_interval=.05)
        clock.sleep(.4)
        self.assertEqual(len(sensor.truth),9)
        for truth in sensor.truth:
            self.assertTrue({'t','x','y','vx','vy','camera','role','W_held','cursor'}<=truth.keys())
        self.assertTrue(all(abs(b['t']-a['t']-.05)<1e-8 for a,b in zip(sensor.truth,sensor.truth[1:])))


if __name__=='__main__':unittest.main()
