"""原定位帧与识别调度配对；假输入/内存帧，不运行游戏。"""
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.autopilot.runner import AutopilotPatrolRunner
from src.autopilot.localizer import Fix
from src.map.discovery_journal import DiscoveryJournal
from src.map.site_binding import qualified_site_binding
from tests.test_icon_tracking import _frame


class DiscoveryFramePairingTests(unittest.TestCase):
    def runner(self, journal):
        runner = AutopilotPatrolRunner.__new__(AutopilotPatrolRunner)
        runner.clock = SimpleNamespace(perf_counter=lambda: 10.1)
        runner.guard = SimpleNamespace(update=Mock())
        runner._flight_status = lambda frame: 'airborne'
        runner.pipeline = SimpleNamespace(report_lock=threading.RLock())
        if not hasattr(journal,'report'):
            journal.report = {}
        runner.task = SimpleNamespace(_diagnostic_screen=lambda frame: 'world',
            _discoveries=journal, _special_capture=Mock(), _publish_hud=Mock())
        return runner

    def test_detection_uses_current_source_without_waiting_for_successful_fix(self):
        journal = SimpleNamespace(site_binding_enabled=True, site_binding_variant='catalog_site',
                                  register_icon_source=Mock(), drain_binding_fixes=Mock())
        runner = self.runner(journal)
        current = np.zeros((1080,1920,3),np.uint8)
        context = {'frame_id':'current','captured_at':10.1}
        result = runner._slow_job(current, 10.1, (999.,999.), 1., context)
        self.assertEqual(result['errors'], [])
        self.assertEqual(runner.guard.update.call_args.args[0],10.1)
        args, kwargs = runner.task._special_capture.call_args
        self.assertIs(args[0], current)
        self.assertEqual(kwargs['frame_stamp'],10.1)
        self.assertEqual(kwargs['pose'],(999.,999.))
        self.assertFalse(kwargs['pose_verified'])
        self.assertTrue(kwargs['force'])
        self.assertEqual(kwargs['source_context'],context)
        runner.clock.perf_counter=lambda:10.2
        runner._slow_job(current,10.2,(999.,999.),1.,context)
        self.assertEqual(runner.task._special_capture.call_count,1)
        self.assertEqual(journal.report['discovery_frame_pairing']['skipped_cadence'],1)

    def test_stale_duplicate_reversed_sources_cannot_vote(self):
        journal = SimpleNamespace(site_binding_enabled=True,site_binding_variant='catalog_site',
                                  register_icon_source=Mock(),drain_binding_fixes=Mock())
        runner=self.runner(journal)
        frame=np.zeros((1080,1920,3),np.uint8)
        runner._slow_job(frame,9.,None,None)
        runner.task._special_capture.assert_not_called()
        runner._slow_job(frame,10.1,None,None)
        runner.task._special_capture.assert_called_once()
        for stamp in (10.1,10.,10.2):
            runner.clock.perf_counter=lambda:10.2
            runner._slow_job(frame,stamp,None,None)
        self.assertEqual(runner.task._special_capture.call_count,1)
        self.assertEqual(journal.report['discovery_frame_pairing']['skipped_stale'],1)
        runner.clock.perf_counter=lambda:10.4
        runner._slow_job(frame,10.4,None,None)
        self.assertEqual(runner.task._special_capture.call_count,2)

    def test_pending_strict_seed_and_confirmed_frame_reach_viewer_binding(self):
        clock=SimpleNamespace(now=10.)
        clock.perf_counter=lambda:clock.now
        clock.time=lambda:1_800_000_000.+clock.now
        center=(186.9,123.)
        journal=DiscoveryJournal(detector=SimpleNamespace(detect=lambda *a,**k:[]),sightings=None,
            egg_path=None,map_id='fixture',units_per_meter=1.,radius_m=60.,report={},
            log=Mock(),ocr=Mock(),show_count=Mock(),clock=clock,boss_sites=[],
            fixed_catalog=dict(status='ok',map_id='fixture',fingerprint='a'*64,
                eggs=[dict(site_id='egg1',kind='egg',position=[29.,0.])],habitats=[]))
        journal.configure_shared_icon_tracking(True,variant='multitracked')
        journal.configure_site_binding(True,variant='catalog_site')
        frame=_frame([center])
        with patch('src.image.minimap_special_icon.detect_special_minimap',return_value=[]), \
                patch('src.image.minimap_special_icon.detect_egg_minimap',return_value=[(center,90.,20.)]), \
                patch('src.image.minimap_special_icon.detect_egg_world',return_value=[]):
            for index in range(2):
                stamp=10.+index*.4;clock.now=stamp
                source=dict(frame_id=f'f{index}',captured_at=stamp,run_id='run',route_id='r',
                            map_id='fixture',icon_epoch=journal.shared_icon_epoch)
                journal.register_icon_source(source)
                journal.accept_binding_fix(Fix((0.,0.),1.,stamp,accepted=True))
                journal.drain_binding_fixes()
                journal.capture(frame,force=True,frame_id=f'f{index}',frame_stamp=stamp,
                                run_id='run',route_id='r')
                if index==0:self.assertEqual(journal.eggs,[])
        self.assertEqual(len(journal.eggs),1)
        self.assertEqual(journal.eggs[0]['fixed_site_binding']['status'],'catalog_associated')
        self.assertIsNotNone(qualified_site_binding(journal.eggs[0],1.))
        self.assertEqual(journal.eggs[0]['observations'],1)
        self.assertFalse(journal.eggs[0]['unconfirmed'])
        from copy import deepcopy
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        from viewer.data import ViewerData
        from src.map.special_kibo_sightings import shared_egg_temporal_confirmed, egg_category_confirmed
        record=journal.eggs[0]
        self.assertTrue(egg_category_confirmed(record))
        self.assertTrue(any(call.kwargs.get('notify') for call in journal._log.call_args_list))
        self.assertTrue(shared_egg_temporal_confirmed(record))
        for broken in ('duplicate','identity','single','center','stamp'):
            invalid=deepcopy(record)
            if broken=='duplicate':
                invalid['shared_icon_tracking']['source_history'][-1]['frame_id']='f0'
            elif broken=='identity':invalid['shared_track_identity'][-1]=999
            elif broken=='single':invalid['shared_icon_tracking']['source_history']=invalid['shared_icon_tracking']['source_history'][-1:]
            elif broken=='center':invalid['screen_xy']=[1.,2.]
            else:invalid['capture_timestamp']+=.1
            self.assertFalse(shared_egg_temporal_confirmed(invalid),broken)
        # 旧存档保留unconfirmed原值也只读修正展示，不改历史文件。
        with TemporaryDirectory() as directory:
            root=Path(directory)
            path=root/'checkpoints/short_full_patrol/run/eggs.json'
            path.parent.mkdir(parents=True)
            saved=deepcopy(record)
            saved['unconfirmed']=True
            path.write_text(json.dumps(dict(map_id='fixture',units_per_meter=1.,eggs=[saved])),encoding='utf-8')
            journal.egg_path=path
            journal._egg_dirty=True
            journal.flush_eggs()
            self.assertFalse(json.loads(path.read_text(encoding='utf-8'))['eggs'][0]['unconfirmed'])
            path.write_text(json.dumps(dict(map_id='fixture',units_per_meter=1.,eggs=[saved])),encoding='utf-8')
            original=path.read_bytes()
            def read_eggs():
                viewer=ViewerData(root)
                viewer.maps['fixture']=SimpleNamespace(name='fixture')
                return viewer.all_eggs('fixture')
            data=read_eggs()
            self.assertEqual(data['records'][0]['discovery_state'], 'located')
            self.assertEqual(data['pending_count'], 0)
            self.assertEqual(data['confirmed_record_count'], 1)
            self.assertEqual(data['groups'][0]['discovery_state'], 'located')
            self.assertEqual(data['located_count'],1)
            self.assertEqual(data['excluded_count'],0)
            self.assertEqual(path.read_bytes(),original)
            saved['shared_icon_tracking']['source_history']=saved['shared_icon_tracking']['source_history'][-1:]
            path.write_text(json.dumps(dict(map_id='fixture',units_per_meter=1.,eggs=[saved])),encoding='utf-8')
            rejected=read_eggs()
            self.assertEqual(rejected['located_count'],0)
            self.assertEqual(rejected['excluded_count'],1)
            self.assertEqual(rejected['pending_count'],1)
            self.assertEqual(rejected['groups'],[])
            self.assertEqual(rejected['records'][0]['discovery_state'],'pending')
            self.assertFalse(rejected['records'][0]['classification_excluded'])
            self.assertIsNotNone(qualified_site_binding(saved,1.))
            self.assertFalse(egg_category_confirmed(saved))
            # 无旧flag/错误缓存同样不能让绑定独立确认，但旧记录集合仍兼容。
            for flag in (False, None):
                if flag is None:
                    saved.pop('unconfirmed',None)
                else:
                    saved['unconfirmed']=flag
                path.write_text(json.dumps(dict(map_id='fixture',units_per_meter=1.,eggs=[saved])),encoding='utf-8')
                before=path.read_bytes()
                pending=read_eggs()
                self.assertEqual(pending['pending_count'],1)
                self.assertEqual(pending['located_count'],0)
                self.assertEqual(pending['groups'],[])
                self.assertEqual(pending['records'][0]['discovery_state'],'pending')
                self.assertEqual(path.read_bytes(),before)

    def test_clear_special_seed_and_next_source_bind_and_persist_without_egg_pooling(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        from src.map.special_kibo_sightings import SpecialKiboSightings
        from tests.test_icon_tracking import _special
        clock=SimpleNamespace(now=10.)
        clock.perf_counter=lambda:clock.now
        clock.time=lambda:1_800_000_000.+clock.now
        center=(186.9,123.)
        with TemporaryDirectory() as directory:
            sightings=SpecialKiboSightings(Path(directory)/'special',map_id='fixture',units_per_meter=1.)
            journal=DiscoveryJournal(detector=SimpleNamespace(detect=lambda *a,**k:[]),sightings=sightings,
                egg_path=None,map_id='fixture',units_per_meter=1.,radius_m=60.,report={},
                log=Mock(),ocr=Mock(),show_count=Mock(),clock=clock,boss_sites=[],
                fixed_catalog=dict(status='ok',map_id='fixture',fingerprint='a'*64,
                    eggs=[],habitats=[dict(site_id='habitat1',kind='habitat',position=[29.,0.])]))
            journal.configure_shared_icon_tracking(True,variant='multitracked')
            journal.configure_site_binding(True,variant='catalog_site')
            frame=_frame([center])
            with patch('src.image.minimap_special_icon.detect_special_minimap',return_value=[_special(center)]), \
                    patch('src.image.minimap_special_icon.can_exclude_special_minimap',return_value=False), \
                    patch('src.image.minimap_special_icon.detect_egg_minimap',return_value=[]), \
                    patch('src.image.minimap_special_icon.detect_world_marker',return_value=[]), \
                    patch('src.image.minimap_special_icon.detect_egg_world',return_value=[]):
                for index in range(2):
                    stamp=10.+index*.4;clock.now=stamp
                    source=dict(frame_id=f's{index}',captured_at=stamp,run_id='run',route_id='r',
                                map_id='fixture',icon_epoch=journal.shared_icon_epoch)
                    journal.register_icon_source(source)
                    journal.accept_binding_fix(Fix((0.,0.),1.,stamp,accepted=True))
                    journal.drain_binding_fixes()
                    journal.capture(frame,force=True,frame_id=f's{index}',frame_stamp=stamp,
                                    run_id='run',route_id='r')
                    if index==0:self.assertEqual(sightings.records,[])
            self.assertEqual(len(sightings.records),1)
            record=sightings.records[0]
            self.assertEqual(record['fixed_site_binding']['status'],'catalog_associated')
            self.assertIsNotNone(qualified_site_binding(record,1.))
            self.assertTrue(sightings.flush())
            saved=json.loads(sightings.path.read_text(encoding='utf-8'))['sightings'][0]
            self.assertIsNotNone(qualified_site_binding(saved,1.))
            self.assertFalse(saved['fixed_site_binding']['measurement'])

    def test_late_near_center_fix_retains_binding_after_record_advances_to_edge(self):
        clock=SimpleNamespace(now=10.)
        clock.perf_counter=lambda:clock.now
        clock.time=lambda:1_800_000_000.+clock.now
        center=(186.9,123.)
        journal=DiscoveryJournal(detector=SimpleNamespace(detect=lambda *a,**k:[]),sightings=None,
            egg_path=None,map_id='fixture',units_per_meter=1.,radius_m=60.,report={},
            log=Mock(),ocr=Mock(),show_count=Mock(),clock=clock,boss_sites=[],
            fixed_catalog=dict(status='ok',map_id='fixture',fingerprint='a'*64,
                eggs=[dict(site_id='egg1',kind='egg',position=[29.,0.])],habitats=[]))
        journal.configure_shared_icon_tracking(True,variant='multitracked')
        journal.configure_site_binding(True,variant='catalog_site')
        frame=_frame([center])
        with patch('src.image.minimap_special_icon.detect_special_minimap',return_value=[]), \
                patch('src.image.minimap_special_icon.detect_egg_minimap',return_value=[(center,90.,20.)]):
            for index in range(2):
                stamp=10.+index*.25;clock.now=stamp
                source=dict(frame_id=f'f{index}',captured_at=stamp,run_id='run',route_id='r',
                            map_id='fixture',icon_epoch=journal.shared_icon_epoch)
                journal.register_icon_source(source)
                if index==0:
                    journal.accept_binding_fix(Fix((0.,0.),1.,stamp,accepted=True))
                    journal.drain_binding_fixes()
                journal.capture(frame,force=True,frame_id=f'f{index}',frame_stamp=stamp,
                                run_id='run',route_id='r')
        record=journal.eggs[0]
        record.update(frame_id='f2',capture_timestamp=10.5,last_seen=1_800_000_010.5,
                      icon=dict(record['icon'],center=[212.,123.]))
        clock.now=10.5
        journal.accept_binding_fix(Fix((0.,0.),1.,10.25,accepted=True))
        journal.drain_binding_fixes()
        self.assertEqual(record['frame_id'],'f2')
        self.assertEqual(record['capture_timestamp'],10.5)
        fixed=qualified_site_binding(record,1.)
        self.assertIsNotNone(fixed)
        self.assertEqual(fixed['position'],[29.,0.])
        self.assertEqual(record['fixed_site_binding_source']['frame_id'],'f1')

    def test_pending_bearing_site_survives_same_track_category_confirmation_without_new_fix(self):
        clock=SimpleNamespace(now=10.)
        clock.perf_counter=lambda:clock.now
        clock.time=lambda:1_800_000_000.+clock.now
        center=(213.5,123.)
        journal=DiscoveryJournal(detector=SimpleNamespace(detect=lambda *a,**k:[]),sightings=None,
            egg_path=None,map_id='fixture',units_per_meter=1.,radius_m=60.,report={},
            log=Mock(),ocr=Mock(),show_count=Mock(),clock=clock,boss_sites=[],
            fixed_catalog=dict(status='ok',map_id='fixture',fingerprint='a'*64,
                eggs=[dict(site_id='egg1',kind='egg',position=[80.,0.])],habitats=[]))
        journal.configure_shared_icon_tracking(True,variant='multitracked')
        journal.configure_site_binding(True,variant='catalog_site')
        frame=_frame([center])
        with patch('src.image.minimap_special_icon.detect_special_minimap',return_value=[]), \
                patch('src.image.minimap_special_icon.detect_egg_minimap',return_value=[(center,90.,20.)]):
            for index in range(2):
                clock.now=10.+index*.4
                source=dict(frame_id=f'seed{index}',captured_at=clock.now,run_id='run',route_id='r',
                    map_id='fixture',icon_epoch=journal.shared_icon_epoch)
                journal.register_icon_source(source)
                if index==0:
                    journal.accept_binding_fix(Fix((0.,0.),1.,clock.now,accepted=True))
                    journal.drain_binding_fixes()
                journal.capture(frame,force=True,frame_id=source['frame_id'],frame_stamp=clock.now,
                                run_id='run',route_id='r')
                if index==0:self.assertEqual(journal.eggs,[])
        self.assertEqual(len(journal.eggs),1)
        row=journal.eggs[0]
        self.assertFalse(row['unconfirmed'])
        self.assertEqual(row['frame_id'],'seed1')
        self.assertEqual(row['fixed_site_binding_source']['frame_id'],'seed0')
        self.assertIsNotNone(qualified_site_binding(row,1.))
        self.assertFalse(row['fixed_site_binding']['measurement'])
        journal.reset_shared_icon_tracking('new_route')
        self.assertEqual(journal._shared_runtime.seed_bindings,{})

    def test_current_frame_recognition_survives_rejected_localization(self):
        clock=SimpleNamespace(now=10.)
        clock.perf_counter=lambda:clock.now
        clock.time=lambda:1_800_000_000.+clock.now
        center=(186.9,123.)
        journal=DiscoveryJournal(detector=SimpleNamespace(detect=lambda *a,**k:[]),sightings=None,
            egg_path=None,map_id='fixture',units_per_meter=1.,radius_m=60.,report={},
            log=Mock(),ocr=Mock(),show_count=Mock(),clock=clock,boss_sites=[],
            fixed_catalog=dict(status='ok',map_id='fixture',fingerprint='a'*64,
                eggs=[dict(site_id='egg1',kind='egg',position=[29.,0.])],habitats=[]))
        journal.configure_shared_icon_tracking(True,variant='multitracked')
        journal.configure_site_binding(True,variant='catalog_site')
        runner=self.runner(journal)
        runner.clock=clock
        runner.task._special_capture=lambda frame,**kwargs: journal.capture(frame,
            **{key:value for key,value in kwargs.items() if key!='source_context'},
            frame_id=kwargs['source_context']['frame_id'],run_id='run',route_id='r')
        frame=_frame([center])
        with patch('src.image.minimap_special_icon.detect_special_minimap',return_value=[]), \
                patch('src.image.minimap_special_icon.detect_egg_minimap',return_value=[(center,90.,20.)]):
            for index in range(2):
                clock.now=10.+index*.4
                source=dict(frame_id=f'current-{index}',captured_at=clock.now,run_id='run',route_id='r',
                            map_id='fixture',icon_epoch=journal.shared_icon_epoch)
                journal.register_icon_source(source)
                # 没有 accepted fix 也必须取得类别观测；估计位置不升级成坐标证明。
                journal.accept_binding_fix(Fix(None,1.,clock.now,accepted=False))
                runner._slow_job(frame,clock.now,(0.,0.),1.,source)
        self.assertEqual(len(journal.eggs),1)
        self.assertFalse(journal.eggs[0]['unconfirmed'])
        self.assertIsNone(journal.eggs[0].get('coordinate_anchor'))
        self.assertIsNone(qualified_site_binding(journal.eggs[0],1.))
        self.assertEqual(journal.report['discovery_frame_pairing']['captured_frames'],2)
        diagnostic=journal.eggs[0]['fixed_site_binding_diagnostics']
        self.assertEqual(diagnostic['status'],'same_frame_fix_rejected')
        self.assertEqual(diagnostic['frame_id'],'current-1')
        self.assertEqual(diagnostic['captured_at'],10.4)


if __name__=='__main__':unittest.main()
