"""B转身/终点证据回归：原始角色角与预测分离，全部离线。"""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from src.autopilot.brain import Brain, BrainConfig, Waypoint, ALIGN, PIVOT, CRUISE, STOPPED, STOPPING, ANCHOR, DONE
from src.autopilot.estimator import EstimatorConfig, NavEstimator
from src.autopilot.guidance import GuidanceConfig
from src.autopilot.response_window_candidate import ResponseWindowBrain, ResponseWindowConfig


class MeasuredTurnTests(unittest.TestCase):
    def prepared(self):
        route=[Waypoint(0.,0.,12.),Waypoint(500.,0.,12.,final=True)]
        cfg=ResponseWindowConfig(units=1.,cruise_speed=10.)
        brain=ResponseWindowBrain(route,cfg,GuidanceConfig(units=1.),start_cursor=1,departure=(0.,0.))
        est=NavEstimator(EstimatorConfig(units=1.,speed=10.),(0.,0.),1.,0.,camera_yaw=0.)
        state=replace(est.state(0.),character_heading=0.,turn_rate=90.,arrow_heading=140.,
                      arrow_captured_at=0.,arrow_sigma=2.)
        brain.tick(0.,state,[])
        brain.tick(.2,replace(state,t=.2,arrow_captured_at=.2),[])
        self.assertEqual(brain.phase,PIVOT)
        return brain,state

    def state(self,base,t,arrow,*,holding=True,stamp=None):
        return replace(base,t=t,position=(max(0.,t-.3)*3.,0.),speed=3. if holding else 0.,holding=holding,
                       hold_seconds=max(0.,t-.3) if holding else 0.,
                       arrow_heading=arrow,arrow_captured_at=t if stamp is None else stamp,
                       last_fix_at=t)

    def release_window(self, brain, base, *, arrow=100.):
        cmd=brain.tick(.3,self.state(base,.3,140.,holding=False),[])
        self.assertTrue(cmd.hold)
        cmd=brain.tick(.61,self.state(base,.61,arrow),[])
        self.assertFalse(cmd.hold)
        self.assertTrue(cmd.brake)
        brain.tick(.8,self.state(base,.8,arrow,holding=False),[])

    def test_predicted_zero_gap_cannot_end_turn_without_raw_arrow_follow(self):
        brain,base=self.prepared()
        self.release_window(brain,base,arrow=83.)
        for t in (1.,1.2):
            brain.tick(t,self.state(base,t,83.,holding=False),[])
            self.assertEqual(brain.phase,PIVOT)
        self.assertFalse([e for e in brain.events if e['event']=='pivot_departure_ready'])

    def test_rebound_extends_next_window_and_waits_after_brake_completion(self):
        brain,base=self.prepared()
        self.release_window(brain,base,arrow=90.)
        cmd=brain.tick(.94,self.state(base,.94,120.,holding=False),[])
        self.assertFalse(cmd.hold,'刹车后最短间隔前不能再次 W')
        brain.tick(1.,self.state(base,1.,120.,holding=False),[])
        cmd=brain.tick(1.2,self.state(base,1.2,120.,holding=False),[])
        self.assertTrue(cmd.hold)
        self.assertEqual(brain._pivot['duration'],.6)
        self.assertFalse(brain.tick(1.81,self.state(base,1.81,95.),[]).hold)
        brain.tick(2.,self.state(base,2.,120.,holding=False),[])
        brain.tick(2.2,self.state(base,2.2,120.,holding=False),[])
        self.assertTrue(brain.tick(2.4,self.state(base,2.4,120.,holding=False),[]).hold)
        self.assertEqual(brain._pivot['duration'],1.2)
        self.assertTrue(brain.tick(3.,self.state(base,3.,80.),[]).hold)

    def test_stationary_ready_is_not_reported_as_W_follow_confirmation(self):
        brain,base=self.prepared()
        self.release_window(brain,base,arrow=10.)
        brain.tick(1.,self.state(base,1.,8.,holding=False),[])
        cmd=brain.tick(1.2,self.state(base,1.2,9.,holding=False),[])
        self.assertFalse(cmd.hold)
        self.assertEqual(brain.phase,ALIGN)
        event=next(e for e in brain.events if e['event']=='pivot_departure_ready')
        self.assertFalse(event['follow_confirmed'])
        self.assertEqual(event['evidence'],'fresh_arrow_after_brake')

    def test_repeated_or_pre_release_capture_cannot_supply_ready_window(self):
        brain,base=self.prepared()
        self.release_window(brain,base,arrow=0.)
        for t in (1.,1.1,1.2):
            brain.tick(t,self.state(base,t,0.,holding=False,stamp=.6),[])
            self.assertEqual(brain.phase,PIVOT)
        for t in (1.3,1.4,1.5):
            brain.tick(t,self.state(base,t,0.,holding=False,stamp=1.3),[])
            self.assertEqual(brain.phase,PIVOT)

    def test_timeout_does_not_treat_unfinished_turn_as_success(self):
        brain,base=self.prepared()
        cmd=brain.tick(15.3,self.state(base,15.3,90.,holding=False),[])
        self.assertEqual(brain.phase,STOPPING)
        self.assertFalse(cmd.hold)
        end=next(e for e in brain.events if e['event']=='pivot_end')
        self.assertFalse(end['reached'])
        self.assertEqual(end['reason'],'pivot_follow_timeout')

    def test_no_new_arrow_does_not_start_another_window(self):
        brain,base=self.prepared()
        self.release_window(brain,base)
        cmd=brain.tick(1.5,self.state(base,1.5,100.,holding=False,stamp=.4),[])
        self.assertFalse(cmd.hold)
        self.assertEqual(brain.phase,PIVOT)

    def test_resting_window_discards_stale_and_moving_samples(self):
        for condition in ('stale','moving'):
            with self.subTest(condition=condition):
                brain,base=self.prepared()
                self.release_window(brain,base,arrow=0.)
                if condition=='stale':
                    brain.tick(1.,self.state(base,1.,0.,holding=False),[])
                    brain.tick(2.,self.state(base,2.,0.,holding=False),[])
                else:
                    brain.tick(1.,replace(self.state(base,1.,0.,holding=False),speed=3.),[])
                    brain.tick(1.2,replace(self.state(base,1.2,0.,holding=False),speed=3.),[])
                    brain.tick(1.21,self.state(base,1.21,0.,holding=False,stamp=1.2),[])
                self.assertEqual(brain.phase,PIVOT)
                self.assertFalse([e for e in brain.events if e['event']=='pivot_departure_ready'])

    def test_external_release_resume_preserves_total_pivot_deadline(self):
        brain,base=self.prepared()
        started=brain._pivot['started']
        brain.resume(14.9,'guard_stale')
        brain.tick(14.9,self.state(base,14.9,140.,holding=False),[])
        brain.tick(15.1,self.state(base,15.1,140.,holding=False),[])
        self.assertEqual(brain._pivot['started'],started)
        cmd=brain.tick(15.3,self.state(base,15.3,140.,holding=False),[])
        self.assertFalse(cmd.hold)
        self.assertEqual(brain.phase,STOPPING)

    def test_raw_arrow_preserved_even_when_heading_filter_rejects(self):
        est=NavEstimator(EstimatorConfig(units=1.),(0.,0.),1.,0.,camera_yaw=0.,camera_sigma=1.)
        reading=SimpleNamespace(accepted=True,heading=83.,sigma_deg=2.)
        self.assertFalse(est.observe_arrow(reading,.1))
        state=est.state(.1)
        self.assertEqual(state.arrow_heading,83.)
        self.assertEqual(state.arrow_captured_at,.1)
        self.assertNotEqual(state.character_heading,state.arrow_heading)
        self.assertFalse(est.observe_arrow(SimpleNamespace(accepted=True,heading=0.,sigma_deg=2.),.1))
        self.assertEqual(est.state(.1).arrow_heading,83.)


class EndpointProofTests(unittest.TestCase):
    def prepared(self):
        brain=Brain([Waypoint(0.,0.,12.,final=True)],BrainConfig(units=1.),GuidanceConfig(units=1.))
        brain.phase=STOPPED
        brain._phase_at=brain._stopped_at=10.
        brain._endpoint_deadline=13.
        est=NavEstimator(EstimatorConfig(units=1.),(0.,0.),1.,10.,camera_yaw=0.)
        return brain,est.state(10.)

    def fixes(self,times):
        return [dict(position=(0.,0.),captured_at=t,sigma=1.,source='sift') for t in times]

    def test_three_fresh_independent_stopped_positions_finish_without_anchor(self):
        brain,state=self.prepared()
        cmd=brain.tick(10.7,replace(state,t=10.7),self.fixes((10.1,10.3,10.6)))
        self.assertEqual(cmd.request,'done')
        self.assertEqual(brain.phase,DONE)
        self.assertEqual(brain.passed[0]['captured_at'],10.6)
        self.assertEqual(brain.passed[0]['kind'],'minimap_endpoint_confirmed')

    def test_stale_future_repeat_and_pre_stop_observations_do_not_confirm(self):
        for now,times in ((12.8,(10.1,10.3,10.6)),(10.7,(10.2,10.4,10.9)),
                          (10.7,(10.1,10.6,10.6)),(10.7,(9.8,10.,10.6))):
            with self.subTest(now=now,times=times):
                brain,state=self.prepared()
                cmd=brain.tick(now,replace(state,t=now),self.fixes(times))
                self.assertIsNone(cmd.request)
                self.assertFalse(brain.passed)

    def test_movement_invalidates_stability_without_renewing_deadline(self):
        brain,state=self.prepared()
        brain.tick(10.7,replace(state,t=10.7,speed=1.7),self.fixes((10.1,10.3,10.6)))
        self.assertIsNone(brain._stopped_at)
        self.assertEqual(brain._endpoint_deadline,13.)
        brain.tick(10.9,replace(state,t=10.9),self.fixes((10.1,10.3,10.6)))
        self.assertEqual(brain._stopped_at,10.9)
        self.assertFalse(brain.passed)
        cmd=brain.tick(13.,replace(state,t=13.),[])
        self.assertEqual((cmd.request,cmd.reason),('anchor','route_end_confirmation'))

    def test_map_evidence_keeps_original_capture_time(self):
        brain,_=self.prepared()
        brain.on_anchor(15.,(0.,0.),1.,captured_at=14.)
        self.assertEqual(brain.passed[0]['captured_at'],14.)

    def test_fix_duplicates_and_reset_do_not_reuse_old_votes(self):
        est=NavEstimator(EstimatorConfig(units=1.),(0.,0.),1.,0.,camera_yaw=0.)
        def fix(t,x):return SimpleNamespace(accepted=True,position=(x,0.),sigma=1.,captured_at=t,inliers=10)
        est.advance(.2)
        self.assertTrue(est.observe_fix(fix(.1,0.)))
        self.assertFalse(est.observe_fix(fix(.1,0.)))
        self.assertEqual(len(est.recent_fixes),1)
        for t in (.3,.5,.7):
            est.advance(t)
            est.observe_fix(fix(t,200.))
        self.assertEqual(len(est.recent_fixes),1)
        self.assertEqual(est.recent_fixes[0]['captured_at'],.7)


if __name__=='__main__':
    unittest.main()
