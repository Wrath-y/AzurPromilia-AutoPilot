"""演示模式边界：不编造地名/业务证据，不初始化游戏通道。"""
from __future__ import annotations

import threading
from unittest import TestCase
from unittest.mock import Mock

from skibo.server.mock_runtime import MockRuntime


class MockRuntimeContracts(TestCase):
    def setUp(self):
        self.runtime=MockRuntime()
        self.addCleanup(self.runtime.shutdown)

    def test_boot_identifies_ui_demo_and_does_not_claim_game_ready(self):
        stages=[]
        self.runtime.bootStateChanged.connect(lambda stage,error:stages.append(stage))
        self.runtime.boot_async()
        self.assertTrue(stages)
        self.assertTrue(all('演示' in stage for stage in stages))
        self.assertIsNone(self.runtime.task)
        self.assertIsNone(self.runtime.runner)

    def test_start_contains_only_demo_explanation_not_fictional_metrics(self):
        self.runtime.start()
        snapshot=self.runtime.snapshot()
        self.assertTrue(snapshot['running'])
        self.assertEqual(snapshot['phase'],'演示运行中')
        self.assertEqual(set(snapshot['info']),{'运行模式','演示说明'})
        self.assertIn('未连接游戏',snapshot['info']['运行模式'])
        self.assertIn('不会执行所选航线',snapshot['info']['演示说明'])

    def test_wait_loop_does_not_generate_periodic_business_or_performance_values(self):
        self.runtime._stop_flag=Mock()
        self.runtime._info={'运行模式':'界面演示'}
        self.runtime.stateChanged=Mock()
        self.runtime._scan_loop()
        self.runtime._stop_flag.wait.assert_called_once_with()
        self.runtime.stateChanged.emit.assert_not_called()
        self.assertEqual(self.runtime._info,{'运行模式':'界面演示'})
        self.runtime._stop_flag=threading.Event()

    def test_repeated_snapshots_keep_same_info_and_enabled_state(self):
        self.runtime.start()
        first=self.runtime.snapshot()
        for _ in range(20):
            current=self.runtime.snapshot()
            self.assertEqual(current['info'],first['info'])
            self.assertEqual(current['running'],True)
            self.assertEqual(current['enabled'],True)
        self.assertIsNot(first['info'],self.runtime.snapshot()['info'])

    def test_pause_resume_stop_preserve_controls_without_game_channels(self):
        self.runtime.start();self.runtime.pause()
        self.assertEqual(self.runtime.snapshot()['phase'],'演示已暂停')
        self.assertTrue(self.runtime.snapshot()['paused'])
        self.runtime.resume()
        self.assertTrue(self.runtime.snapshot()['running'])
        self.runtime.stop()
        self.assertEqual(self.runtime.snapshot()['phase'],'演示待机')
        self.assertFalse(self.runtime.snapshot()['enabled'])
        self.assertIsNone(self.runtime.task)
        self.assertIsNone(self.runtime.runner)

    def test_stop_wakes_worker_and_repeated_start_does_not_add_threads(self):
        self.runtime.start();worker=self.runtime._thread
        self.runtime.start()
        self.assertIs(self.runtime._thread,worker)
        self.runtime.stop()
        self.assertFalse(worker.is_alive())
        self.assertIsNone(self.runtime._thread)

    def test_restart_creates_new_demo_session_with_no_saved_findings(self):
        self.runtime.start();self.runtime.stop();self.runtime.start()
        self.assertEqual(self.runtime.snapshot()['elapsed']<1,True)
        self.assertEqual(set(self.runtime.snapshot()['info']),{'运行模式','演示说明'})
