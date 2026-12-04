"""AA只读调度入口与原A动作等价；内存世界/假输入，不运行游戏。"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from src.autopilot import (SCHEME_AA,SCHEME_DEFAULT,SCHEME_CONFIG_KEY,SCHEME_OPTIONS,
    SCHEME_LABEL_VERSION,CAMERA_COURSE_CONFIG_KEY,TWO_STAGE_CONFIG_KEY,RECOVERY_CONFIG_KEY,
    BACKGROUND_CONFIG_KEY,scheme_id,scheme_letter)
from src.autopilot.aa_runner import AAPatrolRunner,_AAPipeline
from src.autopilot.runner import AutopilotPatrolRunner
from src.map.wasd_navigation import NavigationError
from src import experiment_registry as experiments
from src.autopilot.brain import Brain
from src.autopilot.aa_brain import AABrain
from tests import test_autopilot_runtime as fixtures


class AARuntimeTests(unittest.TestCase):
    def aa(self,route,**kwargs):
        config=dict(kwargs.pop('config',{}) or {})
        config[SCHEME_CONFIG_KEY]=SCHEME_AA
        with patch.object(fixtures,'AutopilotPatrolRunner',AAPatrolRunner):
            return fixtures.make_runner(route,config=config,**kwargs)

    def test_identity_is_independent_and_default_unchanged(self):
        self.assertEqual(scheme_id(SCHEME_DEFAULT),'autopilot_sift')
        self.assertEqual(scheme_id(SCHEME_AA),'autopilot_aa')
        self.assertEqual(scheme_letter(SCHEME_AA),'AA')
        self.assertEqual(SCHEME_LABEL_VERSION,2)
        self.assertIn(SCHEME_AA,SCHEME_OPTIONS)
        self.assertIs(AAPatrolRunner._tick_control,AutopilotPatrolRunner._tick_control)
        self.assertIsNot(AAPatrolRunner._actuate,AutopilotPatrolRunner._actuate)
        self.assertNotIn(SCHEME_AA,AutopilotPatrolRunner.SUPPORTED_SCHEMES)

    def test_already_aligned_existing_mode_preserves_actions_with_same_camera_settings(self):
        route=[fixtures.wp('tp',0,0),fixtures.wp('a',50,0),fixtures.wp('end',90,25)]
        for camera_course in (False,True):
            with self.subTest(camera_course=camera_course):
                config={CAMERA_COURSE_CONFIG_KEY:camera_course}
                old,old_task,old_world,_=fixtures.make_runner(route,config=config,heading_offset=0.)
                aa,aa_task,aa_world,_=self.aa(route,config=config,heading_offset=0.)
                before=deepcopy(aa_task.config)
                old_result,aa_result=old.run(),aa.run()
                self.assertEqual(old_result['status'],'complete')
                self.assertEqual(aa_result['status'],old_result['status'])
                self.assertEqual(aa_result['passed'],old_result['passed'])
                self.assertEqual(aa_task._flight.calls,old_task._flight.calls)
                self.assertEqual(aa_world.position,old_world.position)
                self.assertEqual(aa.bcfg,old.bcfg)
                self.assertEqual(aa.gcfg,old.gcfg)
                self.assertEqual(aa.ecfg,old.ecfg)
                self.assertEqual(aa_task.config,before)
                self.assertFalse(aa.auto_report['aa_result_owner'])

    def test_aa_rejects_old_control_experiments_and_background_before_input(self):
        route=[fixtures.wp('tp',0,0),fixtures.wp('end',40,0)]
        for key in (TWO_STAGE_CONFIG_KEY,RECOVERY_CONFIG_KEY,BACKGROUND_CONFIG_KEY):
            with self.subTest(key=key),self.assertRaises(NavigationError):
                self.aa(route,config={key:True})
        with self.assertRaisesRegex(NavigationError,'未知'):
            fixtures.make_runner(route,config={SCHEME_CONFIG_KEY:SCHEME_AA})

    def test_pipeline_owns_pause_and_resume_without_model_close(self):
        base=SimpleNamespace(slow=Mock(),fix=Mock(),report_lock=object(),
            quiesce=Mock(return_value=True),resume=Mock(),stop=Mock(return_value=True))
        trial=Mock(quiesce=Mock(return_value=True),resume=Mock(return_value=True))
        pipe=_AAPipeline(base,trial)
        trial.bind_report_lock.assert_called_once_with(base.report_lock)
        self.assertTrue(pipe.quiesce())
        pipe.resume()
        self.assertTrue(pipe.stop())
        trial.close.assert_not_called()
        base.resume.assert_called_once()
        trial.resume.assert_called_once()
        trial.quiesce.return_value=False
        self.assertFalse(pipe.quiesce(.1))

    def test_all_live_legacy_restores_a_actions_and_brain(self):
        route=[fixtures.wp('tp',0,0),fixtures.wp('a',50,0),fixtures.wp('end',90,25)]
        config={key:'legacy' for key in (experiments.REPORT_KEY,experiments.HOLD_KEY,
                                       experiments.TURN_KEY,experiments.INTAKE_KEY)}
        old,old_task,old_world,_=fixtures.make_runner(route,heading_offset=40.)
        aa,aa_task,aa_world,_=self.aa(route,config=config,heading_offset=40.)
        old_result,aa_result=old.run(),aa.run()
        self.assertEqual(aa_result,old_result)
        self.assertEqual(aa_task._flight.calls,old_task._flight.calls)
        self.assertEqual(aa_world.position,old_world.position)
        self.assertIs(type(aa.brain),Brain)
        self.assertIsNone(aa.writer)
        self.assertIsNone(getattr(aa_task,'_aa_report_runner',None))
        self.assertFalse(hasattr(aa,'_shadow_sources'))
        self.assertIsNone(aa._shadow)

    def test_selection_snapshot_is_versioned_and_changes_rejected(self):
        route=[fixtures.wp('tp',0,0),fixtures.wp('end',40,0)]
        aa,task,_,clock=self.aa(route)
        frozen=deepcopy(aa.report['experiments'])
        self.assertEqual(frozen,aa.auto_report['experiments'])
        self.assertEqual(frozen['registry_version'],experiments.VERSION)
        self.assertEqual({m['module_id'] for m in frozen['modules']}, {m['id'] for m in experiments.MODULES})
        self.assertNotIn('smooth_altitude', aa.experiment_selection)
        self.assertNotIn('smooth_altitude', aa.auto_report['live_modules'])
        self.assertEqual(next(m for m in frozen['modules'] if m['module_id']=='scale_retry')['effective'], 'off')
        self.assertEqual(next(m for m in frozen['modules'] if m['module_id']=='pivot_fix_window')['effective'], 'bounded')
        self.assertEqual(aa.experiment_selection,experiments.selection({}))
        self.assertIn('report=async',aa.auto_report['implementation'])
        task.config[experiments.HOLD_KEY]='legacy'
        with self.assertRaisesRegex(NavigationError,'模块选项已变更'):
            aa._check(clock.t)
        self.assertEqual(aa.report['experiments'],frozen)
        task.config[experiments.HOLD_KEY]=True
        with self.assertRaisesRegex(NavigationError,'无效'):
            aa._check(clock.t)
        with self.assertRaises(TypeError):
            aa.experiment_selection['hold']='legacy'

    def test_queued_trim_reports_selected_version_only_with_applicable_terrain(self):
        route = [fixtures.wp('tp', 0, 0), fixtures.wp('end', 40, 0)]
        aa, task, _, _ = self.aa(route, config={experiments.QUEUED_TERRAIN_TRIM_KEY: 'authored'})
        row = next(m for m in aa.report['experiments']['modules'] if m['module_id'] == 'queued_terrain_trim')
        self.assertEqual((row['requested'], row['effective']), ('authored', 'not_applicable'))
        aa._terrain_alt = SimpleNamespace(enabled=True)
        for recorded, expected in ((False, 'authored'), (True, 'not_applicable')):
            task._patrol_recorded_path = recorded
            aa._report_terrain_trim_selection()
            self.assertEqual(row['effective'], expected)
            self.assertEqual(aa.auto_report['live_modules']['queued_terrain_trim'], expected)
            self.assertIn(f'queued_terrain_trim={expected}', aa.report['implementation'])

    def test_turn_legacy_and_hold_legacy_are_independent(self):
        route=[fixtures.wp('tp',0,0),fixtures.wp('end',40,0)]
        aa,_,_,_=self.aa(route,config={experiments.TURN_KEY:'legacy'})
        self.assertEqual(aa.auto_report['live_modules']['pivot_fix_window'], 'not_applicable')
        self.assertEqual(aa.auto_report['live_modules']['stopped_obstacle_clearance'], 'not_applicable')
        aa._start((0.,0.),1.,(0.,0.))
        try:
            self.assertIs(type(aa.brain),Brain)
            self.assertTrue(aa._before_yaw)
        finally:
            aa._shutdown()
        aa,_,_,_=self.aa(route,config={experiments.HOLD_KEY:'legacy'})
        aa._start((0.,0.),1.,(0.,0.))
        try:
            self.assertIs(type(aa.brain),AABrain)
            self.assertFalse(aa._before_yaw)
        finally:
            aa._shutdown()

    def test_task_dispatches_aa_explicitly(self):
        from src.tasks.onetime import special_kibo_scan_task as module
        fake=SimpleNamespace(config={SCHEME_CONFIG_KEY:SCHEME_AA},
            _patrol_control_settings=dict(mode=module.PATROL_CONTROL_CAMERA),
            _patrol_strategy_config=lambda:{'strategy':fixtures.HYBRID})
        with patch('src.autopilot.aa_runner.follow_aa_route',return_value={'status':'AA'}) as aa, \
                patch('src.autopilot.runner.follow_autopilot_route') as old:
            result=module.SpecialKiboScanTask._patrol_follow_route(fake,None,None,[],None,0.,start_counter=0)
        self.assertEqual(result,{'status':'AA'})
        aa.assert_called_once();old.assert_not_called()

    def test_task_scheme_gates_reject_unsupported_before_snapshot(self):
        from src.tasks.onetime import special_kibo_scan_task as module
        base={SCHEME_CONFIG_KEY:SCHEME_AA,'巡航控制方式':module.PATROL_CONTROL_CAMERA,
            BACKGROUND_CONFIG_KEY:False,TWO_STAGE_CONFIG_KEY:False,RECOVERY_CONFIG_KEY:False,
            CAMERA_COURSE_CONFIG_KEY:True}
        def task(config,strategy=fixtures.HYBRID):
            return SimpleNamespace(config=config,_patrol_strategy_config=lambda:{'strategy':strategy})
        target=task(dict(base))
        module.SpecialKiboScanTask._patrol_validate_scheme(target)
        self.assertEqual(target._patrol_scheme_snapshot,SCHEME_AA)
        self.assertTrue(target._patrol_camera_course_snapshot)
        for change in ({'巡航控制方式':module.PATROL_CONTROL_FIXED},{BACKGROUND_CONFIG_KEY:True},
                       {TWO_STAGE_CONFIG_KEY:True},{RECOVERY_CONFIG_KEY:True}):
            with self.subTest(change=change),self.assertRaises(NavigationError):
                module.SpecialKiboScanTask._patrol_validate_scheme(task(dict(base,**change)))
        with self.assertRaises(NavigationError):
            module.SpecialKiboScanTask._patrol_validate_scheme(task(base,module.CALIBRATION_STRATEGY_BIGMAP_ONLY))


if __name__=='__main__':unittest.main()
