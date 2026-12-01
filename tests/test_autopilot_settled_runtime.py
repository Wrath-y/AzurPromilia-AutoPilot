"""真实runner通过假Flight验证延迟派发及倍率；不发游戏输入。"""
import unittest
from unittest.mock import patch
from src.autopilot import CAMERA_COURSE_CONFIG_KEY, PIVOT_TAP_SCALE_CONFIG_KEY, TWO_STAGE_CONFIG_KEY, RECOVERY_CONFIG_KEY
from src.autopilot.runner import SETTLED_COURSE_IMPLEMENTATION
from src.autopilot.settled_course import SettledCourseBrain
from src.map.wasd_navigation import NavigationError
from tests.test_autopilot_runtime import wp
from tests.test_autopilot_predictive_recovery_runtime import OffsetClock, receipt_runner
from tests.autopilot_settled_fixture import settled_runner


class SettledRuntimeTests(unittest.TestCase):
    def test_delayed_dispatch_preserves_requested_physical_tap(self):
        for scale in (.86,1.,1.2):
            with self.subTest(scale=scale):
                runner,task,world,clock=settled_runner([wp('tp',0,0),wp('end',100,0)],
                    heading_offset=90.,clock_type=OffsetClock,config={CAMERA_COURSE_CONFIG_KEY:True,
                    PIVOT_TAP_SCALE_CONFIG_KEY:scale,'镜头灵敏度在线标定':False})
                task._flight.press_delay=.15
                world.turn_rate=60.
                def budget(t):
                    self.assertLess(clock.perf_counter()-runner._started_at,30.)
                    if any(e['event']=='settled_tap_released' for e in runner.auto_report['events']):
                        t._patrol_run_pulse_cap=runner.counter
                task.on_budget=budget
                result=runner.run()
                self.assertEqual(result['status'],'bounded camera movement budget reached')
                self.assertIs(type(runner.brain),SettledCourseBrain)
                self.assertEqual(runner.auto_report['implementation'],SETTLED_COURSE_IMPLEMENTATION)
                started=next(e for e in runner.auto_report['events'] if e['event']=='settled_tap_started')
                released=next(e for e in runner.auto_report['events'] if e['event']=='settled_tap_released')
                receipt=next(r for r in task._flight.receipts if r.epoch==released['epoch'] and r.release_confirmed)
                target=.35*scale
                self.assertGreaterEqual(started['pressed_at']-started['requested_at'],.149)
                self.assertGreaterEqual(receipt.released_at-receipt.pressed_at,target-.001)
                self.assertLess(receipt.released_at-receipt.pressed_at,target+.12)
                self.assertAlmostEqual(released['held_seconds'],receipt.released_at-receipt.pressed_at)
                self.assertFalse(task._flight._held_keys)

    def test_scale_change_during_hold_stops_and_releases(self):
        runner,task,world,clock=settled_runner([wp('tp',0,0),wp('end',100,0)],heading_offset=0.,
                                             config={CAMERA_COURSE_CONFIG_KEY:True})
        def budget(t):
            if world.holding and clock.perf_counter()-runner._started_at>2.:
                t.config[PIVOT_TAP_SCALE_CONFIG_KEY]=1.1
        task.on_budget=budget
        with self.assertRaisesRegex(NavigationError,'A转身点按时长倍率已变更'):runner.run()
        self.assertFalse(task._flight._held_keys)

    def test_saved_scale_is_not_consumed_by_production_combinations(self):
        for value in (True,None,float('nan'),.59,1.61,'1.0'):
            with self.subTest(value=value):
                for flags in ({},{CAMERA_COURSE_CONFIG_KEY:True},
                              {CAMERA_COURSE_CONFIG_KEY:True,TWO_STAGE_CONFIG_KEY:True},
                              {CAMERA_COURSE_CONFIG_KEY:True,RECOVERY_CONFIG_KEY:True}):
                    runner,_,_,_=receipt_runner([wp('tp',0,0),wp('end',50,0)],config={**flags,PIVOT_TAP_SCALE_CONFIG_KEY:value})
                    self.assertFalse(runner.settled_course_enabled)

    def test_fake_route_completes_with_measured_turn_and_clean_release(self):
        runner,task,world,clock=settled_runner([wp('tp',0,0),wp('corner',70,0),wp('end',70,80)],
            heading_offset=90.,config={CAMERA_COURSE_CONFIG_KEY:True,'镜头灵敏度在线标定':False})
        def budget(t):self.assertLess(clock.perf_counter()-runner._started_at,90.)
        task.on_budget=budget
        result=runner.run()
        self.assertEqual(result['status'],'complete')
        self.assertFalse(any(r['kind']=='skipped' for r in result['passed']))
        events=runner.auto_report['events']
        self.assertTrue(any(e['event']=='settled_turn_start' for e in events))
        self.assertTrue(any(e['event']=='settled_launch_end' and e['reached'] for e in events))
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(task.anchors)


if __name__=='__main__':unittest.main()
