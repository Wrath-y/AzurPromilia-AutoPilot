"""镜头航迹纠偏的runner接线；假世界与临时trace，不发送真实输入。"""
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from src.autopilot import CAMERA_COURSE_CONFIG_KEY, TWO_STAGE_CONFIG_KEY, RECOVERY_CONFIG_KEY, PIVOT_TAP_SCALE_CONFIG_KEY
from src.autopilot.brain import Brain, BrainConfig
from src.autopilot.runner import IMPLEMENTATION, CAMERA_COURSE_IMPLEMENTATION
from src.map.wasd_navigation import NavigationError
from tests.test_autopilot_runtime import make_runner, wp, U


class CameraCourseRuntimeTests(unittest.TestCase):
    def test_default_off_uses_original_brain_and_identity(self):
        runner,_,_,_=make_runner([wp('tp',0,0),wp('end',50,0)])
        self.assertFalse(runner.ecfg.camera_course_sync)
        self.assertEqual(runner.auto_report['implementation'],IMPLEMENTATION)
        self.assertFalse(runner.auto_report['settings']['camera_course_sync'])

    def test_enabled_keeps_original_brain_and_records_fix_identity(self):
        recorder=Mock()
        runner,_,_,_=make_runner([wp('tp',0,0),wp('end',50,0)],
            config={CAMERA_COURSE_CONFIG_KEY:True},recorder_factory=lambda:recorder)
        runner.cursor=1
        try:
            runner._start((0.,0.),U,(0.,0.))
            self.assertIs(type(runner.brain),Brain)
            self.assertIs(type(runner.bcfg),BrainConfig)
            self.assertEqual(runner.bcfg.pivot_tap_s,.3)
            self.assertFalse(recorder.meta.call_args.kwargs['settled_course'])
            self.assertIsNone(recorder.meta.call_args.kwargs['pivot_tap_scale'])
            self.assertTrue(runner.ecfg.camera_course_sync)
            self.assertEqual(runner.auto_report['implementation'],CAMERA_COURSE_IMPLEMENTATION)
            self.assertTrue(recorder.meta.call_args.kwargs['camera_course_sync'])
            self.assertFalse(runner.two_stage_enabled)
            self.assertFalse(runner.recovery_enabled)
        finally:
            runner._shutdown()

    def test_saved_tap_scale_cannot_activate_or_block_default_navigation(self):
        for value in (None, True, .86, 1., 1.6, 'unused', float('nan')):
            with self.subTest(value=value):
                runner,_,_,_=make_runner([wp('tp',0,0),wp('end',50,0)],
                    config={CAMERA_COURSE_CONFIG_KEY:True,PIVOT_TAP_SCALE_CONFIG_KEY:value})
                self.assertFalse(runner.settled_course_enabled)
                self.assertIs(type(runner.bcfg),BrainConfig)
                self.assertTrue(runner.ecfg.camera_course_sync)
                self.assertIsNone(runner.auto_report['settings']['pivot_tap_scale'])
                self.assertEqual(runner.auto_report['implementation'],CAMERA_COURSE_IMPLEMENTATION)

    def test_invalid_value_refused_and_live_change_releases(self):
        for value in (1,'true',None):
            with self.assertRaisesRegex(NavigationError,'布尔值'):
                make_runner([wp('tp',0,0),wp('end',50,0)],config={CAMERA_COURSE_CONFIG_KEY:value})
        runner,task,world,clock=make_runner([wp('tp',0,0),wp('end',200,0)],
            heading_offset=0.,config={CAMERA_COURSE_CONFIG_KEY:True})
        def budget(t):
            if clock.perf_counter()-runner._started_at>3.:
                t.config[CAMERA_COURSE_CONFIG_KEY]=False
        task.on_budget=budget
        with self.assertRaisesRegex(NavigationError,'A实测航迹镜头纠正已变更'):
            runner.run()
        self.assertFalse(task._flight._held_keys)
        self.assertFalse(world.holding)

    def test_actual_runner_corrects_model_bias_and_finishes_with_old_trials_off(self):
        results=[]
        for enabled in (False,True):
            runner,task,world,clock=make_runner([wp('tp',0,0),wp('end',240,0)],heading_offset=0.,
                config={CAMERA_COURSE_CONFIG_KEY:enabled,TWO_STAGE_CONFIG_KEY:False,RECOVERY_CONFIG_KEY:False,
                        '镜头灵敏度在线标定':False})
            world.camera=30.
            max_late=[0.]
            def budget(t):
                elapsed=clock.perf_counter()-runner._started_at
                self.assertLess(elapsed,100.)
                if elapsed>20.:max_late[0]=max(max_late[0],abs(world.y)/U)
            task.on_budget=budget
            result=runner.run()
            self.assertEqual(result['status'],'complete')
            self.assertFalse(any(r['kind']=='skipped' for r in result['passed']))
            self.assertFalse(task._flight._held_keys)
            events=[r for r in runner.auto_report['events'] if r['event']=='camera_course_sync']
            if enabled:
                self.assertTrue(events)
                self.assertTrue(all(r['evidence']['fix_count']>=4 for r in events))
                self.assertTrue(all(abs(r['pixels_per_degree']-15.)<1e-9 for r in events))
            else:self.assertEqual(events,[])
            results.append((max_late[0],runner.auto_report['reanchors']))
        self.assertLess(results[1][0],results[0][0]*.6)
        self.assertLessEqual(results[1][1],results[0][1])

    def test_trace_marks_enabled_even_if_no_correction_needed(self):
        with TemporaryDirectory() as folder:
            runner,task,_,_=make_runner([wp('tp',0,0),wp('end',40,0)],heading_offset=0.,
                config={CAMERA_COURSE_CONFIG_KEY:True},out=Path(folder))
            runner.run()
            rows=[json.loads(line) for line in (Path(folder)/'autopilot/route_T1_1/trace.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(rows[0]['implementation'],CAMERA_COURSE_IMPLEMENTATION)
            self.assertTrue(rows[0]['camera_course_sync'])
            self.assertFalse(any(r.get('event')=='camera_course_sync' for r in rows))
            self.assertFalse(task._flight._held_keys)


if __name__=='__main__':unittest.main()
