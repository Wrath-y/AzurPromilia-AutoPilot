"""启动诊断合同：假COM和任务，不打开真实捕获或输入。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import time
import unittest
from unittest.mock import patch,Mock
from skibo.engine import EngineRuntime


class EngineBootContracts(unittest.TestCase):
    def setUp(self):
        directory=TemporaryDirectory();self.addCleanup(directory.cleanup)
        self.runtime=EngineRuntime(Path(directory.name))
        self.runtime._boot_started_at=time.monotonic()

    def test_com_base_exception_is_reported_not_silently_lost(self):
        events=[];self.runtime.bootStateChanged.connect(lambda *args:events.append(args))
        with patch('skibo.engine._co_init_thread',side_effect=SystemExit('synthetic COM failure')):
            self.runtime._boot()
        snapshot=self.runtime.snapshot()
        self.assertEqual(snapshot['phase'],'启动失败')
        self.assertIn('SystemExit',snapshot['boot_error'])
        self.assertIn('COM',snapshot['boot_error'])
        self.assertTrue(events[-1][1])

    def test_dead_boot_thread_without_task_is_failure(self):
        self.runtime._boot_thread=SimpleNamespace(is_alive=lambda:False)
        self.assertIn('已退出',self.runtime.snapshot()['boot_error'])

    def test_slow_boot_is_failed_with_stage_and_no_input(self):
        self.runtime._boot_started_at=time.monotonic()-61
        self.runtime._boot_stage='导入扫描任务模块…'
        self.runtime._boot_thread=SimpleNamespace(is_alive=lambda:True,ident=None)
        snapshot=self.runtime.snapshot()
        self.assertIn('超过60秒',snapshot['boot_error'])
        self.assertIn('导入扫描任务',snapshot['boot_error'])
        self.assertTrue(self.runtime._boot_timed_out)
        self.assertIsNone(self.runtime.task)

    def test_active_boot_reports_stage_and_elapsed(self):
        self.runtime._boot_stage='加载本地OCR模型…'
        self.runtime._boot_thread=SimpleNamespace(is_alive=lambda:True)
        snapshot=self.runtime.snapshot()
        self.assertEqual(snapshot['phase'],'加载本地OCR模型…')
        self.assertEqual(snapshot['info']['初始化阶段'],'加载本地OCR模型…')
        self.assertEqual(snapshot['boot_error'],'')


    def test_nonmetadata_desktop_task_constructs_without_qt_or_live_channels(self):
        import builtins
        from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
        original=builtins.__import__
        def guarded(name,*args,**kwargs):
            if name=='src.icons' or name.startswith(('skibo.ui','PySide6','shiboken6')):
                raise AssertionError('桌面真实任务不得加载旧Qt图标')
            return original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=guarded),patch('src.core.interaction.Controller',side_effect=AssertionError('禁止真实输入')),patch('src.core.task_engine.get_screen_capture',side_effect=AssertionError('禁止真实截图')):
            task=SpecialKiboScanTask(data_root=self.runtime.root,ui_icons=False)
            task.after_init()
        self.assertFalse(task.metadata_only)
        self.assertIsNone(task.icon)
        self.assertIsNone(task._interaction)
        self.assertIsNone(task._capture)
        self.assertIsNone(task._ocr_engine)


    def test_task_probe_does_not_migrate_legacy_configuration(self):
        from skibo.live_setup import task_setup_smoke
        import json
        root=self.runtime.root
        path=root/'configs/SpecialKiboScanTask.json';path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'小地图可信分数':.975,'运行模式':'短程全流程巡航'}),encoding='utf-8')
        before=path.read_bytes()
        from PIL import Image
        directory=root/'assets/map';directory.mkdir(parents=True)
        Image.new('RGB',(8,8),(1,2,3)).save(directory/'special_kibo_core8_source.png')
        Image.new('L',(12,14),255).save(directory/'bigmap_arrow_south_mask.png')
        (directory/'island.json').write_text(json.dumps({'name':'中文地图','base_image':'中文底图.png',
            'boundary':[[0,0],[10,0],[10,10],[0,10]]}),encoding='utf-8')
        Image.new('RGB',(12,14),(23,61,89)).save(directory/'中文底图.png')
        # 另一张地图仅随包metadata，未下载不能阻塞单地图任务自检。
        (directory/'other.json').write_text(json.dumps({'name':'未下载地图','base_image':'missing.png',
            'boundary':[[0,0],[10,0],[10,10],[0,10]]}),encoding='utf-8')
        result=task_setup_smoke(root)
        self.assertTrue(result['ok'])
        self.assertEqual(path.read_bytes(),before)
