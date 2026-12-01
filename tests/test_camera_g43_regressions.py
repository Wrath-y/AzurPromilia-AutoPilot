"""G43完整207拐点时序与速度接线回归，全部为纯模型/FakeFlight。"""
import unittest
from types import SimpleNamespace

from src.map.camera_navigation import CameraNavConfig, CameraNavigation, PositionFix
from src.map.geometry import Point
from src.map.wasd_navigation import Context, NavigationError
from tools.camera_navigation_sim import fixture, short_route


def navigation():
    return CameraNavigation(PositionFix(Point(0., 0.), 100., 'tp_cache', 1.),
                            0., speed=10., config=CameraNavConfig(units=1.))


class CornerEvidenceTests(unittest.TestCase):
    def test_latest_stable_tail_does_not_wait_for_transient_old_angle(self):
        nav=navigation()
        nav.observe_character(0., 100., now=100.)
        nav.commit_yaw(-360, at=100.1, moving=False)
        nav.start_forward(100.2)
        self.assertFalse(nav.observe_character(8., 100.7, now=100.7))
        self.assertFalse(nav.observe_character(24., 101., now=101.))
        self.assertTrue(nav.observe_character(24., 101.3, now=101.3))
        self.assertAlmostEqual(nav.camera_heading, 24.)

    def test_ten_degree_quantized_arrow_jitter_needs_three_contiguous_frames(self):
        nav=navigation()
        nav.observe_character(0.,100.,now=100.)
        nav.commit_yaw(-360,at=100.1,moving=False)
        nav.start_forward(100.2)
        self.assertFalse(nav.observe_character(20.,100.7,now=100.7))
        self.assertFalse(nav.observe_character(30.,101.,now=101.))
        self.assertTrue(nav.observe_character(20.,101.3,now=101.3))
        self.assertAlmostEqual(nav.camera_heading,23.3295630553,places=5)

    def test_continuously_rotating_tail_and_unchanged_old_arrow_never_confirm(self):
        nav=navigation()
        nav.observe_character(0., 100., now=100.)
        nav.commit_yaw(-360, at=100.1, moving=False)
        nav.start_forward(100.2)
        for at in (100.7, 101., 101.3):
            self.assertFalse(nav.observe_character(0., at, now=at))
        for heading,at in ((9.,101.6),(20.,101.9),(31.,102.2)):
            self.assertFalse(nav.observe_character(heading, at, now=at))
        self.assertFalse(nav.heading_confirmed)

    def test_character_diagnostic_tail_survives_stop_but_never_renews_evidence(self):
        nav=navigation()
        for i in range(20):
            stamp=100.1+i*.1
            nav.observe_character(float(i),stamp,now=stamp)
        before=nav.snapshot()['character_observation_tail']
        self.assertEqual(len(before),12)
        self.assertFalse(any(s['w_active'] for s in before))
        nav.stop_forward(102.1)
        self.assertFalse(nav.observe_character(90.,102.,now=102.2))
        self.assertEqual(nav.snapshot()['character_observation_tail'],before)
        self.assertFalse(nav.heading_confirmed)

    def test_ordinary_point_waits_for_second_fresh_vote_before_reverse_yaw(self):
        nav=navigation()
        target=Point(0., 0.)
        for t in (100.2,100.5):
            nav.observe_minimap(PositionFix(Point(5.,0.),t,'minimap',45.,.6),now=t)
        action=nav.decide(target, now=100.5, radius=12.)
        self.assertEqual((action.kind,action.reason),('wait','ordinary_arrival_pending'))
        self.assertFalse(nav.reached(target,now=100.5,radius=12.))
        nav.observe_minimap(PositionFix(Point(5.,0.),100.8,'minimap',45.,.6),now=100.8)
        self.assertEqual(nav.decide(target,now=100.8,radius=12.).kind,'reached')
        self.assertFalse(nav.reached(target,now=100.8,final=True,radius=12.))
        self.assertFalse(nav.reached(target,now=100.8,must_reach=True,radius=12.))

    def test_saved_207_near_anchor_waits_for_minimap_rebuild_without_claiming_arrival(self):
        position=Point(-1135.7353347201306,1591.2431626567331)
        target=Point(-1113.,1598.5)
        nav=CameraNavigation(PositionFix(position,100.,'bigmap',19.90594,verified=True),220.,
            speed=43.,config=CameraNavConfig(units=3.275))
        nav.stop_forward(100.1)
        nav.accept_bigmap(PositionFix(position,100.2,'bigmap',19.90594,verified=True,frame_id='207-anchor'),
                          now=100.2,stationary_verified=True)
        nav.complete_map_close(100.2,started_at=100.3,ready_at=120.3,keys_released=True)
        self.assertFalse(nav.reached(target,now=121.2,final=True,radius=39.3))
        self.assertEqual(nav.decide(target,now=121.2,radius=39.3).kind,'wait')
        self.assertNotEqual(nav.decide(target,now=123.4,radius=39.3).kind,'wait')
        for t in (121.3,121.6):
            nav.observe_minimap(PositionFix(position,t,'minimap',147.375,.6),now=t)
            self.assertEqual(nav.decide(target,now=t,radius=39.3).kind,'wait')
        nav.observe_minimap(PositionFix(position,121.9,'minimap',147.375,.6),now=121.9)
        self.assertEqual(nav.decide(target,now=121.9,radius=39.3).kind,'reached')
        self.assertFalse(nav.reached(target,now=121.9,must_reach=True,radius=39.3))

    def test_stopped_yaw_after_near_anchor_is_deferred_until_relative_votes(self):
        runner,task,physics,clock=fixture(short_route((50.,0.),(50.,40.)))
        runner.cursor=1
        runner.nav=CameraNavigation(PositionFix(Point(45.,0.),100.,'bigmap',10.,verified=True),
            220.,speed=12.,config=CameraNavConfig(units=1.),speed_model=runner.nav.speed_model)
        runner.nav.stop_forward(100.1)
        runner.nav.accept_bigmap(PositionFix(Point(45.,0.),100.2,'bigmap',10.,verified=True,frame_id='near'),
                                now=100.2,stationary_verified=True)
        clock.sleep(.21)  # 避免假时钟逐步累加后略早于100.2的浮点误差。
        runner._yaw(runner.nav.plan_yaw(0.))
        self.assertFalse(task._flight.events)
        self.assertFalse(runner.nav.reached(Point(50.,0.),now=clock.now,final=True,radius=12.))

    def test_long_but_converging_coast_waits_with_keys_up_instead_of_opening_map(self):
        runner,task,physics,clock=fixture(short_route((90.,0.),(90.,60.)))
        physics.coast_seconds=4.2
        runner.cursor=1
        runner._forward(Point(90.,0.))
        clock.sleep(1.1)
        runner._stop()
        stopped=clock.now
        runner._settle_stop()
        self.assertGreater(clock.now-stopped,3.)
        self.assertLess(clock.now-stopped,6.7)
        self.assertFalse(task.map_events)
        self.assertFalse(task._flight._held_keys)
        self.assertTrue(any(e['event']=='turn_stop_settled' for e in runner.camera_report['events']))

    def test_nonconverging_drift_does_not_get_extended_wait_or_fake_stability(self):
        runner,task,physics,clock=fixture()
        physics.coast_seconds=100.
        runner.cursor=1
        runner._forward(Point(0.,90.))
        clock.sleep(1.1)
        runner._stop()
        started=clock.now
        with self.assertRaisesRegex(NavigationError,'位置仍在变化'):
            runner._settle_stop()
        wait=next(e for e in runner.camera_report['events'] if e['event']=='turn_stop_wait_exhausted')
        self.assertLess(wait['at']-started,3.5)
        self.assertEqual(wait['extensions'],0)
        self.assertFalse(task._flight._held_keys)

    def test_unknown_coast_does_not_extend_wait_indefinitely(self):
        runner,task,physics,clock=fixture()
        task._minimap_matcher.visible=lambda frame:False
        runner.cursor=1
        runner._forward(Point(0.,90.))
        clock.sleep(1.1)
        runner._stop()
        started=clock.now
        runner._settle_stop()
        # 原6s未包含残速账本补齐到4.8s的尾段；仍有独立硬上限，不续等待。
        self.assertLess(clock.now-started,runner.nav._coast_duration+2.)
        wait=next(e for e in runner.camera_report['events'] if e['event']=='turn_stop_wait_exhausted')
        self.assertLess(wait['at']-started,3.5)
        self.assertEqual(wait['extensions'],0)
        self.assertEqual(len(task.map_events),1)
        self.assertFalse(task._flight._held_keys)


class StationaryMapSequenceTests(unittest.TestCase):
    def test_twenty_second_close_does_not_expire_already_adopted_stable_fix(self):
        runner,task,physics,clock=fixture()
        task.map_close_latency=20.
        result=runner.run()
        self.assertEqual(result['status'],'complete')
        self.assertEqual(len(task.map_events),1)
        self.assertEqual(len(task.map_closes),1)
        self.assertEqual(result['passed'][-1]['position_source'],'bigmap')
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task.map_open)
        adopted=next(e for e in runner.camera_report['events'] if e['event']=='bigmap_anchor_accepted')
        self.assertEqual(adopted['at'],result['passed'][-1]['captured_at'])
        self.assertLessEqual(adopted['at'],task.map_closes[0]['started_at'])

    def test_saved_207_second_anchor_keeps_original_capture_through_slow_close(self):
        # 使用d2e0a2f保存的两个锚点和最后19.8s处理时序，不重放真实输入。
        origin=PositionFix(Point(-1135.7353347201306,1591.2431626567331),50601.6105649,
                           'bigmap',19.90594,verified=True,frame_id='207-first')
        nav=CameraNavigation(origin,353.,speed=43.,config=CameraNavConfig(units=3.275))
        nav.start_forward(50608.)
        nav.consume_motion(SimpleNamespace(key='W',epoch=1,pressed_at=50608.,elapsed_before=0.,
            elapsed_after=2.531,held_seconds=2.531,ended_at=None,interruption_reason=None))
        nav.stop_forward(50610.531)
        fix=PositionFix(Point(-1078.19895,1593.64997),50616.7099449,'bigmap',18.7872,
                        verified=True,frame_id='207-second-verify')
        nav.accept_bigmap(fix,now=50616.73,stationary_verified=True)
        nav.complete_map_close(fix.captured_at,started_at=50616.75,ready_at=50636.4922449,keys_released=True)
        self.assertEqual(nav.last_absolute.captured_at,50616.7099449)
        self.assertTrue(nav._stationary_map_fresh(fix,50636.5))
        self.assertIsNone(nav.character_at)
        self.assertFalse(nav.reached(Point(-700.,1600.),now=50636.5,final=True,radius=39.3))

    def test_snapshot_stale_before_adoption_is_not_refreshed_by_close(self):
        runner,task,physics,clock=fixture()
        task.map_processing_latency=lambda label:9. if '_verify' in label else 0.
        with self.assertRaisesRegex(NavigationError,'新鲜|过期'):
            runner.run()
        self.assertFalse(task._flight._held_keys)
        self.assertEqual(runner.nav.reanchors,0)
        self.assertLessEqual(len(task.map_samples),3)

    def test_one_fresh_reacquisition_stays_in_same_open_map(self):
        runner,task,physics,clock=fixture()
        task.map_processing_latency=lambda label:9. if label.endswith('_verify') else 0.
        result=runner.run()
        self.assertEqual(result['status'],'complete')
        self.assertEqual(len(task.map_events),1)
        self.assertEqual(len(task.map_samples),3)
        self.assertEqual(len(task.map_closes),1)

    def test_failed_close_does_not_advance_route_or_restart_W(self):
        runner,task,physics,clock=fixture()
        task.map_close_denied=True
        with self.assertRaisesRegex(NavigationError,'关图'):
            runner.run()
        self.assertEqual(runner.cursor,1)
        self.assertFalse(task._flight._held_keys)
        self.assertEqual(task._flight.events[-1]['event'],'W_up')

    def test_first_arrow_cannot_fill_missing_verify_arrow(self):
        runner,task,physics,clock=fixture()
        runner.cursor=1
        runner.nav.start_forward(100.)
        runner.nav.stop_forward(101.)
        clock.sleep(1.)
        task.map_heading_available=lambda label:'_verify' not in label
        with self.assertRaisesRegex(NavigationError,'箭头均不可用'):
            runner._anchor('W_follow_evidence_timeout')
        self.assertIsNone(runner.nav.character_at)
        self.assertFalse(task._flight._held_keys)


if __name__=='__main__':
    unittest.main()
