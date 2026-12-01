"""直接执行隔离生产适配器的完整 FakeFlight 时序，不发游戏输入。"""
import unittest

from src.map.geometry import Point
from src.map.wasd_navigation import NavigationError
from tools.camera_navigation_sim import SimMatcher, SimReader, fixture, short_route


class CameraRunnerTests(unittest.TestCase):
    def assert_success(self,runner,task,physics,target):
        result=runner.run()
        self.assertEqual(result['status'],'complete')
        self.assertLessEqual(physics.position.distance_to(target)+1.,12.)
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task._camera_navigation_active)
        self.assertEqual(result['passed'][-1]['kind'],'bigmap_confirmed')
        self.assertTrue(all(not p['pose_verified'] for p in task.detections))
        return result

    def test_takeoff_alignment_then_noninstant_W_follow_then_short_route(self):
        runner,task,physics,_=fixture()
        self.assert_success(runner,task,physics,Point(0.,90.))
        events=task._flight.events
        first_w=next(i for i,e in enumerate(events) if e['event']=='W_down')
        self.assertTrue(all(e['event']=='yaw' for e in events[:first_w]))
        self.assertGreater(first_w,0)
        self.assertEqual(len(task.map_events),1,'正常跟踪只为最后终点确认开图')
        headings=[e for e in runner.camera_report['events'] if e['event']=='heading_confirmed']
        self.assertTrue(headings)
        self.assertGreaterEqual(headings[0]['at']-events[first_w]['at'],.45)
        self.assertEqual(task._first_report['calibration_strategy']['trusted_score'],.35)
        self.assertEqual(task.config['小地图可信分数'],0.,'会话参数不能覆盖用户配置')

    def test_live_progress_does_not_claim_100_percent_before_endpoint_verification(self):
        runner,task,physics,_=fixture()
        self.assert_success(runner,task,physics,Point(0.,90.))
        self.assertTrue(all(info['扫描进度']=='1/2' for info in task.map_info))
        self.assertEqual(task.info['扫描进度'],'2/2')
        self.assertEqual(task.info['当前航点'],'02/02')

    def test_longer_character_delay_does_not_cause_old_arrow_counterturn(self):
        runner,task,physics,_=fixture(lag=1.1)
        self.assert_success(runner,task,physics,Point(0.,90.))
        first_w=next(e['at'] for e in task._flight.events if e['event']=='W_down')
        confirms=[e['at'] for e in runner.camera_report['events'] if e['event']=='heading_confirmed']
        self.assertGreaterEqual(confirms[0]-first_w,1.1)
        self.assertEqual(len(task.map_events),1)

    def test_position_texture_loss_recovers_without_midroute_map(self):
        runner,task,physics,_=fixture()
        task._minimap_matcher.visible=lambda f:not 22.<f.position.y<48.
        self.assert_success(runner,task,physics,Point(0.,90.))
        reasons=[e['reason'] for e in runner.camera_report['events'] if e['event']=='reanchor_requested']
        self.assertEqual(reasons,['route_end_confirmation'])
        self.assertTrue(any('有界盲推' in s for s in task.logs))
        self.assertTrue(task.detections,'无位置的水域仍检测图标')

    def test_long_texture_loss_uses_bounded_anchor_not_periodic_timer(self):
        runner,task,physics,_=fixture(short_route((0.,220.)))
        task._minimap_matcher.visible=lambda f:f.position.y<15.
        self.assert_success(runner,task,physics,Point(0.,220.))
        requests=[e for e in runner.camera_report['events'] if e['event']=='reanchor_requested']
        self.assertGreater(len(requests),1)
        self.assertTrue(all(e['reason'] in ('position_blind_budget','route_end_confirmation','blind_endpoint_guard') for e in requests))
        for e in requests:
            if e['reason']=='position_blind_budget':
                self.assertTrue(e['blind_held_seconds']>=8. or e['blind_distance_m']>=60.)
        self.assertTrue(all('不是周期校准' in s for s in task.logs if '最终重锚' in s))

    def test_arrow_missing_uses_same_epoch_measured_displacement(self):
        runner,task,physics,_=fixture()
        runner.reader.visible=lambda f:False
        self.assert_success(runner,task,physics,Point(0.,90.))
        self.assertTrue(any(e.get('source')=='minimap_displacement' for e in runner.camera_report['events']))

    def test_missing_both_channels_bigmap_heading_is_final_fallback(self):
        runner,task,physics,_=fixture()
        runner.reader.visible=lambda f:False
        task._minimap_matcher.visible=lambda f:False
        self.assert_success(runner,task,physics,Point(0.,90.))
        events=runner.camera_report['events']
        self.assertTrue(any(e.get('reason')=='W_follow_evidence_timeout' for e in events))
        self.assertTrue(any(e.get('source')=='bigmap_arrow+preceding_W_follow' for e in events))

    def test_initially_aligned_camera_still_has_bigmap_W_follow_fallback(self):
        runner,task,physics,_=fixture(short_route((90.,0.)))
        runner.reader.visible=lambda f:False
        task._minimap_matcher.visible=lambda f:False
        self.assert_success(runner,task,physics,Point(90.,0.))
        self.assertTrue(any(e.get('source')=='bigmap_arrow+preceding_W_follow'
                            for e in runner.camera_report['events']))

    def test_all_heading_fallbacks_unavailable_stops_with_keys_up(self):
        runner,task,_,_=fixture()
        runner.reader.visible=lambda f:False
        task._minimap_matcher.visible=lambda f:False
        task.map_heading_available=False
        with self.assertRaisesRegex(NavigationError,'均不可用'):runner.run()
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task._camera_navigation_active)
        self.assertEqual(len(task.map_events),1)

    def test_wrong_position_ahead_is_rejected_and_cannot_finish_early(self):
        runner,task,physics,_=fixture()
        task._minimap_matcher.offset=lambda f:Point(0.,70.) if 15.<f.position.y<45. else Point(0.,0.)
        self.assert_success(runner,task,physics,Point(0.,90.))
        verified=[t for t in task.traces if t['kind']=='verified']
        self.assertTrue(verified)
        self.assertTrue(all(Point(t['x'],t['y']).distance_to(Point(0.,90.))<12. for t in verified))

    def test_input_yaw_denial_never_retries_or_claims_heading(self):
        runner,task,_,_=fixture()
        task._flight.fail_yaw=True
        with self.assertRaisesRegex(NavigationError,'派发未确认'):runner.run()
        self.assertEqual(sum(e['event']=='yaw' for e in task._flight.events),1)
        self.assertFalse(any(e['event']=='W_down' for e in task._flight.events))
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task._camera_navigation_active)

    def test_forward_denial_has_no_blind_motion(self):
        runner,task,_,_=fixture(short_route((90.,0.)))
        task._flight.fail_forward=True
        with self.assertRaisesRegex(NavigationError,'W 派发未确认'):runner.run()
        self.assertEqual(runner.nav.total_held,0.)
        self.assertEqual(len(task.map_events),0)
        self.assertFalse(task._flight._held_keys)

    def test_pause_or_focus_denial_releases_and_stops(self):
        runner,task,_,_=fixture()
        task.pause_at=103.
        with self.assertRaisesRegex(NavigationError,'暂停/失焦'):runner.run()
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task._camera_navigation_active)
        self.assertEqual(len(task.map_events),0)

    def test_stale_world_frame_stops_without_map_fallback(self):
        runner,task,_,_=fixture()
        task.frame_age=1.
        with self.assertRaisesRegex(NavigationError,'新鲜世界帧'):runner.run()
        self.assertFalse(task._flight.events)
        self.assertFalse(task.map_events)

    def test_repeated_world_frame_cannot_renew_sensor_or_fly_indefinitely(self):
        runner,task,_,_=fixture(short_route((90.,0.)))
        task.repeat_frame=True
        with self.assertRaisesRegex(NavigationError,'新鲜世界帧'):runner.run()
        self.assertLess(runner.nav.total_held,1.)
        self.assertFalse(task.map_events)
        self.assertFalse(task._flight._held_keys)

    def test_unreachable_bigmap_is_not_recorded_as_actual_trajectory(self):
        runner,task,_,_=fixture()
        task._minimap_matcher.visible=lambda f:False
        task.anchor_offset=Point(1000.,0.)
        with self.assertRaisesRegex(NavigationError,'可达'):runner.run()
        self.assertFalse(any(t['kind']=='verified' for t in task.traces))
        self.assertFalse(task._flight._held_keys)
        self.assertGreater(runner.nav.blind_held,0.)

    def test_two_stopped_map_positions_must_agree_before_completion(self):
        runner,task,_,_=fixture()
        task.map_verify_offset=Point(10.,0.)
        with self.assertRaisesRegex(NavigationError,'位置仍在变化'):runner.run()
        self.assertFalse(any(t['kind']=='verified' for t in task.traces))
        self.assertEqual(len(task.map_events),1)
        self.assertEqual(len(task.map_samples),2)
        self.assertFalse(task._flight._held_keys)

    def test_blocked_character_does_not_spin_and_open_maps_forever(self):
        runner,task,_,_=fixture(blocked=True)
        with self.assertRaisesRegex(NavigationError,'无实测进展'):runner.run()
        self.assertEqual(len(task.map_events),1)
        self.assertFalse(task._flight._held_keys)

    def test_single_turn_route_keeps_W_and_does_not_mix_old_samples(self):
        route=short_route((0.,65.),(-55.,65.))
        runner,task,physics,_=fixture(route)
        self.assert_success(runner,task,physics,Point(-55.,65.))
        self.assertTrue(any(e['event']=='yaw' and e['moving'] for e in task._flight.events))
        self.assertTrue(any(e['event']=='yaw_committed' and e.get('moving') for e in runner.camera_report['events']))

    def test_speed_prior_error_is_bounded_and_final_map_still_required(self):
        for actual_speed in (10.,15.):
            with self.subTest(actual_speed=actual_speed):
                runner,task,physics,_=fixture(speed=actual_speed)
                self.assert_success(runner,task,physics,Point(0.,90.))

    def test_real_pixel_sensitivity_differs_from_prior_and_still_converges(self):
        for true_ppd in (12.,18.,22.):
            with self.subTest(true_ppd=true_ppd):
                runner,task,physics,_=fixture(true_ppd=true_ppd)
                self.assert_success(runner,task,physics,Point(0.,90.))
                self.assertLess(runner.nav.total_turn_degrees,360.)

    def test_moderately_slow_position_processing_still_uses_capture_tails(self):
        runner,task,physics,clock=fixture()
        task._minimap_matcher.latency=.25
        task._minimap_matcher.clock=clock
        self.assert_success(runner,task,physics,Point(0.,90.))
        reported=sum(s['held_seconds'] for s in task._first_report['pulses'])
        self.assertAlmostEqual(reported,runner.nav.total_held)
        self.assertFalse(task._flight.cancelled)

    def test_mixed_ground_route_rejected_before_input(self):
        # 开头陆行段（TP 后先步行，203）已支持；中途陆行仍在发任何输入前拒绝。
        route=short_route((0.,30.),(0.,60.));route[2]['ground_arrival']=True
        with self.assertRaisesRegex(NavigationError,'中途陆行'):fixture(route)

    def test_minimap_only_never_opens_bigmap_to_claim_completion(self):
        runner,task,_,_=fixture(strategy='仅小地图')
        with self.assertRaisesRegex(NavigationError,'不静默打开'):runner.run()
        self.assertFalse(task.map_events)
        self.assertFalse(task._flight._held_keys)


if __name__=='__main__':unittest.main()
