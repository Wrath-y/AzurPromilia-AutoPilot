"""模块选择合同：只用内存导航、临时目录及假session，不发送真实输入。"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import builtins
import unittest
from unittest.mock import Mock, patch

from src import experiment_registry as registry
from src.autopilot import SCHEME_AA, SCHEME_CONFIG_KEY, SCHEME_DEFAULT
from src.autopilot.aa_runner import AAPatrolRunner, _AAPipeline
from src.perception.aa_session import AATrialSession
from src.perception.trial_session import EggTrialSession
from src.perception.selection import MODE_KEY, SHADOW, EXISTING
from skibo.server.api import Api
from tests import test_autopilot_runtime as fixtures


class ExperimentApiTests(unittest.TestCase):
    def setUp(self):
        temporary=TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        self.runtime=SimpleNamespace(simulate=True, task=None,
            snapshot=Mock(return_value={}), start=Mock(return_value=True))
        self.api=Api(self.runtime,self.root,readonly=True)
        defaults={**registry.DEFAULTS,SCHEME_CONFIG_KEY:SCHEME_AA,MODE_KEY:EXISTING}
        self.task=SimpleNamespace(default_config=defaults,config=deepcopy(defaults),
            config_description=registry.config_metadata()[0],config_type=registry.config_metadata()[1])
        self.api._meta_task=self.task
        self.api._meta_ready.set()
        self.api._vd=Mock(return_value=SimpleNamespace())

    def test_schema_has_catalog_and_task_defaults_without_runtime_imports(self):
        original=builtins.__import__
        def guarded(name,*args,**kwargs):
            self.assertFalse(name.startswith(('cv2','openvino','src.autopilot.aa_shadow','src.perception.icons')))
            return original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=guarded):
            schema=self.api.config_schema()
        self.assertEqual(schema['experiments']['version'],registry.VERSION)
        shell=next(m for m in schema['experiments']['modules'] if m['id']=='shell_shadow')
        self.assertFalse(next(v for v in shell['variants'] if v['value']=='local')['runtime_available'])
        self.assertEqual(len([item for cat in schema['categories'] for item in cat['items']]),len(registry.DEFAULTS)+2)
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
        task=SpecialKiboScanTask(metadata_only=True,data_root=self.root,ui_icons=False)
        # 输入轨的独立地速不是 AA 实验开关，默认 0 表示尚未提供。
        self.assertEqual(task.default_config['地面速度(单位)'],0)
        self.assertNotIn('地面速度(单位)',registry.DEFAULTS)
        self.assertEqual(len(task.default_config),71+len(registry.DEFAULTS))
        for key,value in registry.DEFAULTS.items():
            self.assertEqual(task.default_config[key],value)

    def test_core_icon_modules_accept_fused_and_shadow_modes_only_for_aa(self):
        for key, value in ((registry.ICON_TRACKING_KEY, 'tracked'), (registry.SITE_BINDING_KEY, 'catalog')):
            for mode in (EXISTING, SHADOW, 'eggtrial'):
                config = {**self.task.config, key: value, MODE_KEY: mode}
                self.assertIsNotNone(self.api._experiment_start_identity(config))
            config[SCHEME_CONFIG_KEY] = SCHEME_DEFAULT
            self.assertIsNone(self.api._experiment_start_identity(config))
        with self.assertRaises(ValueError):
            self.api._experiment_start_identity({**self.task.config, registry.ICON_TRACKING_KEY: 'invalid'})

    def test_exact_values_reset_and_all_runtime_locks(self):
        before=deepcopy(self.task.config)
        for value in (True,1,None,[],{},'async ','ASYNC'):
            self.assertFalse(self.api.config_set(registry.REPORT_KEY,value)['ok'])
        self.assertTrue(self.api.config_set(registry.REPORT_KEY,'legacy')['ok'])
        self.assertTrue(self.api.config_reset(registry.REPORT_KEY)['ok'])
        self.assertEqual(self.api._override[registry.REPORT_KEY],'async')
        for state in ('running','preparing','paused','enabled'):
            with patch.object(self.runtime,'snapshot',return_value={state:True}):
                self.assertFalse(self.api.config_set(registry.HOLD_KEY,'legacy')['ok'])
                self.assertFalse(self.api.config_reset(registry.HOLD_KEY)['ok'])
                self.assertFalse(self.api.config_reset()['ok'])
        self.assertEqual(self.task.config,before)
        self.assertEqual(list(self.root.iterdir()),[])

    def test_full_config_guard_and_missing_shell_reject_before_model_lookup(self):
        frozen={'mode':EXISTING,'model_ref':'','fingerprint':None}
        with patch.object(self.api,'_shell_resource_status',side_effect=AssertionError('off不读资源')):
            guard=self.api._perception_start_guard(self.task,self.task.config,frozen)
            self.assertTrue(guard())
            self.task.config[registry.HOLD_KEY]='legacy'
            self.assertFalse(guard())
        self.task.config.update({registry.SHELL_KEY:'local',MODE_KEY:SHADOW,
            registry.ICON_TRACKING_KEY:'legacy',registry.SITE_BINDING_KEY:'legacy'})
        with patch('src.inference.local_models.resolve_selection',side_effect=AssertionError('预热前拒绝')):
            result=self.api.command('start')
        self.assertFalse(result['ok'])
        self.assertIn('manifest.json',result['error'])
        self.runtime.start.assert_not_called()
        self.task.config[SCHEME_CONFIG_KEY]=SCHEME_DEFAULT
        self.assertIsNone(self.api._experiment_start_identity(self.task.config))


class ExperimentLifecycleTests(unittest.TestCase):
    def test_async_legacy_intake_and_sync_timely_pause_resume_close(self):
        for report,intake in (('async','legacy'),('legacy','timely')):
            with self.subTest(report=report,intake=intake),TemporaryDirectory() as directory:
                trial=(EggTrialSession.__new__(EggTrialSession) if intake=='legacy'
                       else AATrialSession.__new__(AATrialSession))
                for name in ('reset','bind_report_lock','quiesce','resume','close','flush','diagnostics'):
                    setattr(trial,name,Mock(return_value=True if name!='diagnostics' else {}))
                trial.flush_discoveries=Mock(return_value=True)
                config={SCHEME_CONFIG_KEY:SCHEME_AA,MODE_KEY:SHADOW,
                        registry.REPORT_KEY:report,registry.INTAKE_KEY:intake}
                def build(task,*args,**kwargs):
                    task._perception_trial=trial
                    return AAPatrolRunner(task,*args,**kwargs)
                with patch.object(fixtures,'AutopilotPatrolRunner',side_effect=build):
                    runner,task,_,clock=fixtures.make_runner(
                        [fixtures.wp('tp',0,0),fixtures.wp('end',40,0)],config=config,out=Path(directory))
                runner._start((0.,0.),1.,(0.,0.))
                try:
                    runner._resume()
                    self.assertEqual(isinstance(runner.pipeline,_AAPipeline),intake=='timely')
                    self.assertEqual(runner.writer is not None,report=='async')
                    self.assertEqual(getattr(task,'_aa_report_runner',None) is runner,report=='async')
                    runner._publish(clock.t,runner.est.state(clock.t))
                    runner._halt()
                    runner._resume()
                finally:
                    runner._shutdown()
                self.assertIsNone(getattr(task,'_aa_report_runner',None))
                from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
                target=SpecialKiboScanTask.__new__(SpecialKiboScanTask)
                target._perception_trial=trial
                target._first_out=Path(directory)
                target._first_report={}
                target._flight=SimpleNamespace(_held_keys=set())
                target._discoveries=SimpleNamespace(flush=Mock(),_egg_dirty=False)
                # 真实session类型决定合同；__new__假A任务没有config也应可安全flush/close。
                target._special_flush()
                self.assertEqual(trial.flush_discoveries.called,intake=='timely')
                self.assertTrue(target._close_perception_trial())
                self.assertIsNone(target._perception_trial)

    def test_shadow_pairs_raw_same_stamp_fix_and_keeps_output_in_report(self):
        from src.core.capture import FrameRegistry
        from src.map.wasd_navigation import Context
        from src.autopilot.runner import AutopilotPatrolRunner
        from src.inference.contracts import FrameContext
        from collections import OrderedDict
        import threading
        import numpy as np
        route=[fixtures.wp('tp',0,0),fixtures.wp('end',40,0)]
        with patch.object(fixtures,'AutopilotPatrolRunner',AAPatrolRunner):
            runner,task,_,clock=fixtures.make_runner(route,config={SCHEME_CONFIG_KEY:SCHEME_AA})
        runner._start((0.,0.),1.,(0.,0.))
        worker=Mock(poll=Mock(return_value={'samples':[{'comparison':{'baseline_available':True}}]}))
        runner._shadow=worker
        runner._shadow_sources=OrderedDict()
        runner._shadow_lock=threading.RLock()
        runner._shadow_pending=None
        runner._shadow_epoch=1
        runner._shadow_generation=0
        runner._shadow_accepting=True
        runner._shadow_requires_fix=True
        runner._shadow_source_invalid=0
        runner._shadow_current=None
        task._first_out=Path('source-run')
        runner._context=Context('map','camera','speed','calibration')
        frames=FrameRegistry()
        task.metadata_for_frame=frames.metadata_for_frame
        frame=np.zeros((1080,1920,3),np.uint8)
        frames.record(frame,clock.t)
        try:
            with patch.object(AutopilotPatrolRunner,'_perceive'):
                runner._perceive(frame,clock.t)
            with patch.object(AutopilotPatrolRunner,'_slow_job',return_value={'screen':'world','flight':'airborne'}):
                runner._slow_job(frame.copy(),clock.t,(0.,0.),1.)
            self.assertIsNotNone(runner._shadow_pending)
            fix=fixtures.Fix((1.,2.),1.,clock.t,accepted=True,backend='sift')
            with patch.object(AutopilotPatrolRunner,'_on_fix'),patch.object(AutopilotPatrolRunner,'_collect'):
                runner._on_fix(fix)
                runner._collect()
            payload=worker.submit.call_args.kwargs
            self.assertIs(payload['original_fix'],fix)
            self.assertEqual(payload['frame_context'].sequence,1)
            self.assertEqual(payload['predicted_at'],clock.t)
            self.assertTrue(payload['visible_world'])
            self.assertIn('aa_shadow',runner.auto_report)
            self.assertEqual(task.special_captures,0)
            runner._pause_shadow()
            self.assertEqual(runner._shadow_sources,{})
            self.assertIsNone(runner._shadow_pending)
        finally:
            runner._shutdown()
        worker.close.assert_called_once()


if __name__=='__main__':
    unittest.main()
