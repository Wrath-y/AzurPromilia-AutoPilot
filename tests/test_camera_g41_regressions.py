"""G40终点被相对定位覆盖/停止仍算跟随超时的生产回归，无真实输入。"""
import unittest
from types import SimpleNamespace

from src.map.camera_navigation import CameraNavConfig,CameraNavigation,PositionFix
from src.map.geometry import Point
from src.map.wasd_navigation import Measurement
from tools.camera_navigation_sim import fixture


def nav():
    return CameraNavigation(PositionFix(Point(0.,0.),100.,'bigmap',1.,verified=True),
                            0.,speed=10.,config=CameraNavConfig(units=1.))


class StationaryArrivalTests(unittest.TestCase):
    def test_fresh_minimap_does_not_erase_accepted_stationary_absolute_arrival(self):
        navigation=nav()
        navigation.stop_forward(100.1)
        absolute=PositionFix(Point(3.,0.),100.2,'bigmap',1.,verified=True,frame_id='absolute-2')
        navigation.accept_bigmap(absolute,now=100.2,stationary_verified=True)
        navigation.observe_minimap(PositionFix(Point(3.,0.),100.4,'minimap',45.,.6),now=100.4)
        navigation.observe_minimap(PositionFix(Point(3.,0.),100.6,'minimap',45.,.6),now=100.6)
        self.assertFalse(navigation.last_fix.verified)
        self.assertTrue(navigation.reached(Point(4.,0.),now=100.65,final=True,radius=12.))
        action=navigation.decide(Point(4.,0.),now=100.65,final=True,radius=12.)
        self.assertEqual(action.reason,'bigmap_confirmed')

    def test_stopped_following_timer_cannot_trigger_zero_W_map_loop(self):
        navigation=nav()
        navigation.start_forward(100.)
        navigation.stop_forward(100.2)
        action=navigation.decide(Point(100.,0.),now=104.)
        self.assertNotEqual(action.reason,'W_follow_evidence_timeout')
        self.assertIsNone(navigation._follow_started)

    def test_nonmoving_stop_calls_do_not_expire_stationary_map_evidence(self):
        navigation=nav()
        navigation.stop_forward(100.1)
        navigation.accept_bigmap(PositionFix(Point(3.,0.),100.2,'bigmap',1.,verified=True),
                                now=100.2,stationary_verified=True)
        navigation.stop_forward(101.)
        self.assertTrue(navigation.reached(Point(4.,0.),now=101.,final=True,radius=12.))

    def test_runner_completes_before_relative_sensor_can_hide_final_map(self):
        runner,task,physics,clock=fixture()
        original=task._patrol_observe_with_retry
        def observe(label,**kwargs):
            measurement,error=original(label,**kwargs)
            # 复現真实配准/关闭处理窗口，下一世界相对定位立即有效但不应覆盖完成。
            if label.endswith('_verify'):clock.sleep(1.2)
            return measurement,error
        task._patrol_observe_with_retry=observe
        result=runner.run()
        self.assertEqual(result['status'],'complete')
        self.assertEqual(len(task.map_events),1)
        self.assertEqual(result['passed'][-1]['position_source'],'bigmap')
        self.assertFalse(task._flight._held_keys)


class BoundedOceanFallbackTests(unittest.TestCase):
    def prepared(self,*,absolute=True):
        origin=PositionFix(Point(0.,0.),100.,'bigmap' if absolute else 'tp_cache',1.,verified=absolute)
        n=CameraNavigation(origin,0.,speed=10.,config=CameraNavConfig(units=1.))
        n.start_forward(100.1)
        for at in (100.6,100.85,101.1):n.observe_character(0.,at,now=at)
        n.decide(Point(300.,0.),now=101.1)
        return n

    def consume(self,n,seconds):
        n.consume_motion(SimpleNamespace(key='W',epoch=1,pressed_at=100.1,sampled_at=100.1+seconds,
            elapsed_before=0.,elapsed_after=seconds,held_seconds=seconds,ended_at=None,interruption_reason=None))
        for at in (100.1+seconds-.5,100.1+seconds-.25,100.1+seconds):
            n.observe_character(0.,at,now=at)

    def test_absolute_anchor_and_stable_fresh_heading_allow_only_bounded_extra_flight(self):
        n=self.prepared();self.consume(n,7.)
        action=n.decide(Point(300.,0.),now=107.1,allow_extended_blind=True)
        self.assertEqual(action.kind,'forward')
        self.assertEqual(n.blind_held,7.)
        self.assertEqual(n._effective_blind_meters,120.)
        self.assertEqual(n._effective_blind_seconds,12.)
        self.assertFalse(n.reached(Point(n.estimate.x,0.),now=107.1,final=True))

    def test_no_absolute_anchor_cannot_extend_for_old_TP_cache(self):
        n=self.prepared(absolute=False);self.consume(n,7.)
        action=n.decide(Point(300.,0.),now=107.1,allow_extended_blind=True)
        self.assertEqual(action.reason,'position_blind_budget')
        self.assertEqual(n._effective_blind_meters,60.)

    def test_role_angle_stale_or_turn_nearby_restores_normal_budget(self):
        for kwargs,now in [({'allow_extended_blind':True},108.),({'allow_extended_blind':False},107.1)]:
            n=self.prepared();self.consume(n,7.)
            self.assertEqual(n.decide(Point(300.,0.),now=now,**kwargs).reason,'position_blind_budget')

    def test_extended_budget_still_stops_at_actual_12_seconds_or_120_meters(self):
        n=self.prepared();self.consume(n,12.)
        self.assertEqual(n.decide(Point(300.,0.),now=112.1,allow_extended_blind=True).reason,'position_blind_budget')
        self.assertEqual(n.total_held,12.)

    def test_new_turn_or_measured_heading_disagreement_cannot_renew_distance_budget(self):
        n=self.prepared();self.consume(n,7.)
        n.enter_leg(Point(0.,300.),at=107.1)
        self.assertEqual(n.decide(Point(0.,300.),now=107.1,allow_extended_blind=True).reason,'position_blind_budget')
        self.assertEqual(n.blind_distance,70.)

    def test_recovered_structure_tracking_is_relative_not_absolute(self):
        n=self.prepared();self.consume(n,5.)
        point=n.estimate
        for at in (105.15,105.4,105.65):
            n.observe_minimap(PositionFix(point,at,'minimap',45.,.7,'structure_anchored_masked_ncc'),now=at)
        self.assertEqual(n.blind_held,0.)
        self.assertFalse(n.last_fix.verified)
        self.assertEqual(n.position_phase,'minimap')
        self.assertFalse(n.reached(point,now=105.65,final=True))


class G40LiveArrivalAndRunnerTests(unittest.TestCase):
    def test_actual_G40_verified_goal_positions_survive_weak_minimap(self):
        cases=[(Point(114.61102614842366,85.52749870314938),19.09945860733292,
                Point(116.099,74.472),Point(116.19935344827627,81.15301724137953)),
               (Point(51.07708545060359,29.719633567470737),8.939195245139729,
                Point(61.87,25.257),Point(59.08189655172373,30.09590517241395))]
        for point,error,target,relative in cases:
            with self.subTest(target=target):
                n=CameraNavigation(PositionFix(point,100.,'bigmap',error,verified=True),0.,
                    speed=43.,config=CameraNavConfig(units=3.275))
                n.stop_forward(100.1)
                n.accept_bigmap(PositionFix(point,100.2,'bigmap',error,verified=True),
                               now=100.3,stationary_verified=True)
                for at in (100.5,100.8,101.1):
                    n.observe_minimap(PositionFix(relative,at,'minimap',147.375,.325),now=at)
                self.assertTrue(n.reached(target,now=101.2,final=True,radius=12.*3.275))
                self.assertEqual(n.arrival_evidence.position,point)
                self.assertEqual(n.decide(target,now=101.2,final=True).reason,'bigmap_confirmed')

    def test_new_actual_motion_invalidates_old_absolute_arrival(self):
        n=nav();n.stop_forward(100.1)
        n.accept_bigmap(PositionFix(Point(3.,0.),100.2,'bigmap',1.,verified=True),
                       now=100.2,stationary_verified=True)
        n.start_forward(100.3)
        n.consume_motion(SimpleNamespace(key='W',epoch=2,pressed_at=100.3,sampled_at=100.8,
            elapsed_before=0.,elapsed_after=.5,held_seconds=.5,ended_at=100.8,interruption_reason=None))
        self.assertFalse(n.reached(Point(4.,0.),now=100.85,final=True))

    def test_extra_ocean_budget_is_used_only_with_independent_origin(self):
        from tools.camera_navigation_sim import short_route
        for verified in (False,True):
            with self.subTest(verified=verified):
                r,t,p,c=fixture(short_route((250.,0.)),origin_verified=verified)
                t._minimap_matcher.visible=lambda f:not 25.<f.position.x<115.
                result=r.run()
                self.assertEqual(result['status'],'complete')
                self.assertFalse(t._flight._held_keys)
                self.assertLessEqual(p.position.distance_to(Point(250.,0.))+1.,12.)
                requests=[e['reason'] for e in r.camera_report['events'] if e['event']=='reanchor_requested']
                if verified:
                    self.assertNotIn('position_blind_budget',requests)
                    self.assertEqual(len(t.map_events),1)
                else:
                    self.assertIn('position_blind_budget',requests)

    def test_structure_fallback_runner_never_promotes_its_high_score(self):
        r,t,p,c=fixture()
        t._minimap_matcher.visible=lambda f:False
        t._minimap_matcher.locate_structure=lambda f,**kwargs:((f.position.x,f.position.y),.8,'structure_synthetic')
        result=r.run()
        self.assertEqual(result['status'],'complete')
        positions=[e for e in r.camera_report['events'] if e['event']=='position_accepted']
        self.assertTrue(positions)
        self.assertTrue(all(e['tier']=='watch' and not e['absolute_verified'] for e in positions))
        self.assertEqual(result['passed'][-1]['position_source'],'bigmap')

    def test_second_stopped_burst_denial_does_not_send_W_or_retry(self):
        r,t,p,c=fixture()
        original=t._flight._yaw
        calls=[]
        def dispatch(pixels,guard,moving):
            calls.append(pixels)
            if len(calls)==2:t._flight.fail_yaw=True
            return original(pixels,guard,moving)
        t._flight._yaw=dispatch
        from src.map.wasd_navigation import NavigationError
        with self.assertRaisesRegex(NavigationError,'派发未确认'):r.run()
        self.assertEqual(len(calls),2)
        self.assertEqual(r.nav.turn_epoch,1)
        self.assertFalse(any(e['event']=='W_down' for e in t._flight.events))
        self.assertFalse(t._flight._held_keys)

    def test_longer_bounded_approach_checks_full_window_clearance(self):
        r,t,p,c=fixture()
        r.nav.heading_phase='confirmed'
        r.controller.clearance=lambda point:max(0.,12.-max(point.x,point.y))  # 前方 12 单位处是墙
        from src.map.wasd_navigation import NavigationError
        with self.assertRaisesRegex(NavigationError,'安全包络'):
            r._forward(Point(0.,90.),bounded_approach=True)
        self.assertFalse(any(e['event']=='W_down' for e in t._flight.events))


    def test_blind_flight_without_position_does_not_count_as_measured_stuck(self):
        from tools.camera_navigation_sim import short_route
        r,t,p,c=fixture(short_route((250.,0.)),origin_verified=True)
        t._minimap_matcher.visible=lambda f:not 25.<f.position.x<115.
        result=r.run()
        self.assertEqual(result['status'],'complete')
        reasons=[e['reason'] for e in r.camera_report['events'] if e['event']=='reanchor_requested']
        self.assertNotIn('no_measured_progress',reasons)


    def test_textureless_blocked_flight_stops_after_absolute_progress_rejection(self):
        from src.map.wasd_navigation import NavigationError
        r,t,p,c=fixture(origin_verified=True,blocked=True)
        t._minimap_matcher.visible=lambda frame:False
        with self.assertRaisesRegex(NavigationError,'无足够实测进展'):
            r.run()
        self.assertEqual(len(t.map_events),1)
        self.assertFalse(t._flight._held_keys)
        self.assertTrue(any(e['event']=='blind_progress_rejected' for e in r.camera_report['events']))


if __name__=='__main__':unittest.main()
