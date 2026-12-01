"""A方案大角候选、宽容守向与折返进展回归；仅纯导航/模拟输入。"""
from dataclasses import dataclass, replace
from unittest.mock import patch
import unittest

from src.map.camera_navigation import CameraNavConfig, CameraNavigation, NavAction, PositionFix
from src.map.flight_speed_model import FlightSpeedModel
from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError
from tools.camera_navigation_sim import fixture, short_route


class LargeArcTests(unittest.TestCase):
    def runner(self, enabled=False):
        runner, task, physics, clock = fixture(short_route((500.,0.)),
            config={'镜头弧线过点':True, 'A大角快速转向':enabled})
        self.addCleanup(task._flight.release_all)
        runner.cursor=1
        runner._forward(Point(500.,0.))
        runner.nav.character_heading,runner.nav.character_at=0.,clock.now
        runner.nav.last_fix=PositionFix(Point(0.,0.),clock.now,'minimap',8.,.6)
        return runner,task,physics,clock

    def test_default_keeps_original_limit_and_optin_commits_one_large_input(self):
        for enabled in (False,True):
            runner,task,_,clock=self.runner(enabled)
            nav=runner.nav
            before=(nav.turn_epoch,nav.total_pixels,nav.total_turn_degrees)
            self.assertEqual(runner._arc_steer(Point(0.,500.)), 'stepped')
            yaw=[e for e in task._flight.events if e['event']=='yaw']
            self.assertEqual(len(yaw),1)
            expected=900 if enabled else nav.config.max_pixels
            self.assertEqual(abs(yaw[0]['pixels']),expected)
            self.assertEqual(nav.turn_epoch,before[0]+1)
            self.assertEqual(nav.total_pixels-before[1],expected)
            self.assertAlmostEqual(nav.total_turn_degrees-before[2],expected/15.)
            self.assertEqual(nav.config.max_pixels,200)
            if enabled:
                clock.sleep(.8)
                nav.character_at=clock.now
                self.assertEqual(runner._arc_steer(Point(0.,500.)), 'hold')
                self.assertEqual(len([e for e in task._flight.events if e['event']=='yaw']),1)

    def test_large_plan_honors_pixel_and_angle_bound_and_ordinary_commit_stays_strict(self):
        for ppd in (8.,15.,30.):
            nav=CameraNavigation(PositionFix(Point(0.,0.),100.,'tp_cache',2.),0.,speed=10.,
                                 config=CameraNavConfig(units=1.,pixels_per_degree=ppd,large_arc_snap=True))
            nav.start_forward(100.)
            action=nav.plan_arc_snap(120.)
            self.assertLessEqual(abs(action.mouse_dx),900)
            self.assertLessEqual(abs(action.mouse_dx)/ppd,60.)
            nav.commit_arc_snap(action.mouse_dx,at=100.2)
            with self.assertRaises(NavigationError):nav.commit_yaw(900,at=100.3,moving=True)
            with self.assertRaises(NavigationError):nav.commit_arc_snap(True,at=100.3)
            with self.assertRaises(NavigationError):nav.commit_arc_snap(901,at=100.3)
            nav.stop_forward(100.4)
            with self.assertRaises(NavigationError):nav.plan_arc_snap(240.)

    def test_failed_dispatch_never_commits_or_retries(self):
        runner,task,_,_=self.runner(True)
        task._flight.fail_yaw=True
        with self.assertRaisesRegex(NavigationError,'派发未确认'):
            runner._arc_steer(Point(0.,500.))
        self.assertEqual(runner.nav.turn_epoch,0)
        self.assertIsNone(runner._large_snap_pending)

    def test_large_guard_rechecks_freshness_before_mouse_dispatch(self):
        runner,task,_,_=self.runner(True)
        task.guard_latency=.8
        with self.assertRaisesRegex(NavigationError,'派发未确认'):
            runner._arc_steer(Point(0.,500.))
        self.assertEqual(runner.nav.turn_epoch,0)
        self.assertIsNone(runner._large_snap_pending)

    def test_remaining_budget_checked_before_large_dispatch(self):
        runner,task,_,_=self.runner(True)
        runner.nav.total_pixels=71900
        with self.assertRaisesRegex(NavigationError,'派发前转向预算'):
            runner._arc_steer(Point(0.,500.))
        self.assertFalse([e for e in task._flight.events if e['event']=='yaw'])


class ProgressAndGraceTests(unittest.TestCase):
    def test_folded_route_is_not_rejected_by_start_end_net_displacement(self):
        runner,task,physics,clock=fixture(short_route((200.,0.),(0.,0.)),origin_verified=True)
        self.addCleanup(task._flight.release_all)
        nav=runner.nav
        runner.cursor=2
        nav._anchor_motion=99.703
        nav._anchor_distance=3500.
        nav._anchor_turn_path=True
        clock.sleep(2.)
        runner._anchor('route_end_confirmation')
        self.assertEqual(nav.reanchors,1)
        self.assertTrue(any(e['event']=='absolute_progress_checked' for e in runner.camera_report['events']))
        self.assertFalse(any(e['event']=='blind_progress_rejected' for e in runner.camera_report['events']))

    def test_large_uncertainty_still_has_bounded_stationary_reanchors(self):
        runner,task,_,clock=fixture(short_route((250.,0.)),origin_verified=True)
        self.addCleanup(task._flight.release_all)
        runner.cursor=1
        original=task._patrol_observe_with_retry
        def uncertain(label,**kwargs):
            measurement,_=original(label,**kwargs)
            return measurement,8.
        task._patrol_observe_with_retry=uncertain
        runner.nav.last_absolute=replace(runner.nav.last_absolute,uncertainty=8.)
        runner.nav._anchor_origin=runner.nav.last_absolute
        for index in range(2):
            runner.nav._anchor_motion=8.
            runner.nav._anchor_distance=100.
            clock.sleep(1.)
            if index==0:
                runner._anchor('position_blind_budget')
            else:
                with self.assertRaisesRegex(NavigationError,'无足够实测进展'):
                    runner._anchor('position_blind_budget')
        self.assertEqual(runner._absolute_stall_streak,2)

    def test_known_relative_progress_preserves_historical_foldback(self):
        nav=CameraNavigation(PositionFix(Point(0.,0.),100.,'bigmap',1.,verified=True),0.,speed=10.,
                             config=CameraNavConfig(units=1.))
        nav._anchor_motion=10.
        nav.enter_leg(Point(100.,0.),at=101.)
        nav.enter_leg(Point(0.,0.),at=102.)
        self.assertTrue(nav._anchor_turn_path)
        nav.stop_forward(103.)
        nav.accept_bigmap(PositionFix(Point(0.,0.),103.2,'bigmap',1.,verified=True),now=103.2,
                          character_heading=0.,stationary_verified=True)
        self.assertFalse(nav._anchor_turn_path)
        self.assertIsNone(nav._anchor_progress_at)

    def test_ordinary_release_resets_follow_clock_but_episode_pause_does_not(self):
        nav=CameraNavigation(PositionFix(Point(0.,0.),100.,'tp_cache',2.),0.,speed=10.,
                             config=CameraNavConfig(units=1.))
        nav.start_forward(100.)
        nav.total_held=2.
        nav.stop_forward(102.)
        nav.start_forward(120.)
        self.assertEqual(nav._follow_wall_started,120.)
        self.assertEqual(nav._follow_held_origin,2.)
        nav.speed_learning_paused=True
        nav.stop_forward(121.)
        nav.start_forward(122.)
        self.assertEqual(nav._follow_wall_started,120.)

    def grace_runner(self):
        runner,task,_,clock=fixture(short_route((500.,0.)),config={'A跟随宽容恢复':True})
        self.addCleanup(task._flight.release_all)
        runner.cursor=1
        runner._forward(Point(500.,0.))
        clock.sleep(.7)
        nav=runner.nav
        nav._bearings.extend(PositionFix(Point(x,0.),t,'minimap',1.,.8)
                             for t,x in ((clock.now-.6,0.),(clock.now-.3,4.),(clock.now,8.)))
        nav.last_fix=nav._bearings[-1]
        nav.character_heading,nav.character_at=0.,clock.now
        nav.heading_phase='following'
        return runner,task,clock

    def test_grace_requires_measured_progress_and_does_not_renew_deadline(self):
        runner,task,clock=self.grace_runner()
        failure=NavAction('recover','W_follow_evidence_timeout')
        entry=runner.route[1]
        before=(runner.nav.blind_held,runner.nav.blind_distance)
        action,holding=runner._follow_grace_action(failure,Point(0.,0.),Point(500.,0.),entry,12.)
        self.assertTrue(holding)
        self.assertEqual(action.reason,'measured_course_follow_grace')
        deadline=runner._follow_grace['deadline']
        self.assertEqual((runner.nav.blind_held,runner.nav.blind_distance),before)
        clock.sleep(.1)
        _,holding=runner._follow_grace_action(failure,Point(0.,0.),Point(500.,0.),entry,12.)
        self.assertTrue(holding)
        self.assertEqual(runner._follow_grace['deadline'],deadline)
        runner.nav.character_at=clock.now-2.
        action,holding=runner._follow_grace_action(failure,Point(0.,0.),Point(500.,0.),entry,12.)
        self.assertFalse(holding)
        self.assertEqual(action,failure)
        self.assertTrue(runner._follow_grace['spent'])

    def test_grace_never_overrides_blind_budget_or_stall(self):
        runner,_,_=self.grace_runner()
        failure=NavAction('reanchor','position_blind_budget')
        action,holding=runner._follow_grace_action(failure,Point(0.,0.),Point(500.,0.),runner.route[1],12.)
        self.assertFalse(holding)
        self.assertEqual(action,failure)
        runner._stall_detected={'at':100.}
        action,holding=runner._follow_grace_action(NavAction('recover','W_follow_evidence_timeout'),
            Point(0.,0.),Point(500.,0.),runner.route[1],12.)
        self.assertFalse(holding)

    def test_grace_deadline_or_motion_identity_change_returns_original_recovery(self):
        for change in ('deadline','waypoint','W_owner','yaw'):
            with self.subTest(change=change):
                runner,_,clock=self.grace_runner()
                nav=runner.nav
                failure=NavAction('recover','W_follow_evidence_timeout')
                args=(Point(0.,0.),Point(500.,0.),runner.route[1],12.)
                self.assertTrue(runner._follow_grace_action(failure,*args)[1])
                deadline=runner._follow_grace['deadline']
                if change=='deadline':
                    clock.sleep(5.01)
                    self.assertGreaterEqual(clock.now,deadline)
                    nav._bearings.clear()
                    nav._bearings.extend(PositionFix(Point(x,0.),t,'minimap',1.,.8)
                        for t,x in ((clock.now-.6,50.),(clock.now-.3,54.),(clock.now,58.)))
                    nav.last_fix=nav._bearings[-1]
                    nav.character_at=clock.now
                elif change=='waypoint':runner.cursor+=1
                elif change=='W_owner':nav._w_started+=.01
                else:nav.turn_epoch+=1
                self.assertTrue(nav.following_progress(args[0],args[1],now=clock.now))
                action,holding=runner._follow_grace_action(NavAction('yaw','route_change'),*args)
                self.assertFalse(holding)
                self.assertEqual(action,failure)
                self.assertTrue(runner._follow_grace['spent'])
                self.assertEqual(runner._follow_grace['deadline'],deadline)
                self.assertFalse(runner._follow_grace_action(failure,*args)[1])

    def test_grace_rejects_discontinuous_or_outward_measured_motion(self):
        for condition in ('capture_gap','before_yaw','structure','outward','beyond_leg'):
            with self.subTest(condition=condition):
                runner,_,clock=self.grace_runner()
                nav=runner.nav
                if condition=='capture_gap':
                    nav._w_started=clock.now-2.
                    nav._bearings[0]=replace(nav._bearings[0],captured_at=clock.now-1.2)
                elif condition=='before_yaw':nav._last_yaw_at=clock.now-.2
                elif condition=='structure':
                    nav._bearings[1]=replace(nav._bearings[1],method='structure_fallback')
                else:
                    points=(Point(0.,0.),Point(4.,2.),Point(8.,3.)) if condition=='outward' else (
                        Point(494.,0.),Point(498.,0.),Point(502.,0.))
                    for index,point in enumerate(points):
                        nav._bearings[index]=replace(nav._bearings[index],position=point)
                    nav.last_fix=nav._bearings[-1]
                action,holding=runner._follow_grace_action(NavAction('recover','W_follow_evidence_timeout'),
                    Point(0.,0.),Point(500.,0.),runner.route[1],12.)
                self.assertFalse(holding)
                self.assertEqual(action.kind,'recover')
                self.assertIsNone(runner._follow_grace)

    def test_run_grace_holds_course_until_confirmation_or_original_deadline(self):
        for enabled,restored_early in ((False,False),(True,True),(True,False)):
            with self.subTest(enabled=enabled,restored_early=restored_early):
                runner,task,_,clock=fixture(short_route((500.,0.)),
                    config={'A跟随宽容恢复':enabled,'镜头弧线过点':True})
                self.addCleanup(task._flight.release_all)
                task.guard_latency=.05
                confirm=runner.nav._confirm_heading
                def deferred_confirmation(*args,**kwargs):
                    recovered=any(e['event']=='local_recovery_start' for e in runner.camera_report['events'])
                    if recovered or restored_early and clock.now>=111.:
                        return confirm(*args,**kwargs)
                def outside_grace(method):
                    def checked(*args,**kwargs):
                        grace=runner._follow_grace
                        self.assertFalse(grace is not None and not grace['spent'],
                                         '宽容守向中不能追加转向或弧线切点')
                        return method(*args,**kwargs)
                    return checked
                with patch.object(runner.nav,'_confirm_heading',side_effect=deferred_confirmation), \
                        patch.object(runner,'_arc_pass',side_effect=outside_grace(runner._arc_pass)), \
                        patch.object(runner,'_arc_steer',side_effect=outside_grace(runner._arc_steer)), \
                        patch.object(runner,'_yaw',side_effect=outside_grace(runner._yaw)):
                    result=runner.run()
                self.assertEqual(result['status'],'complete')
                events=runner.camera_report['events']
                grace=[e for e in events if e['event']=='follow_grace_started']
                recoveries=[e for e in events if e['event']=='local_recovery_start']
                anchors=[e['reason'] for e in events if e['event']=='reanchor_requested']
                self.assertEqual(len(grace),int(enabled))
                self.assertEqual(len(recoveries),int(not restored_early))
                self.assertEqual(anchors,['route_end_confirmation'])
                if enabled:
                    begin=grace[0]['at']
                    end=recoveries[0]['at'] if recoveries else 111.
                    self.assertFalse([e for e in task._flight.events
                        if e['event'] in ('W_up','yaw') and begin<=e['at']<end])
                    if not restored_early:
                        self.assertGreaterEqual(end,grace[0]['deadline'])
                        self.assertLess(end-grace[0]['deadline'],.3)
                self.assertFalse(task._flight._held_keys)

    def test_sprint_upper_is_future_only_and_does_not_train_nominal_speed(self):
        model=FlightSpeedModel(10.,900.,started_at=100.)
        model.reserve_upper(25.,now=101.,source='test_sprint_prior')
        self.assertEqual(model.speed_at(101.),10.)
        self.assertEqual(model.upper_at(100.5),11.5)
        self.assertEqual(model.upper_at(101.5),25.)
        model.release_action_upper(now=102.)
        self.assertEqual(model.upper_at(101.5),25.,'历史动作上界不反改')
        self.assertEqual(model.upper_at(102.),11.5)
        model.reserve_upper(25.,now=103.,source='second_sprint')
        model.observe_panel(1440.,103.1,now=103.1)
        model.release_action_upper(now=103.2)
        self.assertGreater(model.upper_at(103.2),11.5,'新的HUD上界不能被动作解除抹掉')
        with self.assertRaises(ValueError):model.reserve_upper(20.,now=100.9,source='invalid')


if __name__=='__main__':
    unittest.main()
