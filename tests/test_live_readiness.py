"""真实入口的只读门控合同；只用假窗口/任务，不创建输入和捕获通道。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from skibo.engine import EngineRuntime
from skibo.server.api import Api
from skibo.server.mock_runtime import MockRuntime


class LiveReadinessContracts(unittest.TestCase):
    def setUp(self):
        directory=TemporaryDirectory();self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        self.task=SimpleNamespace(_interaction=None,metadata_only=False)
        self.runtime=SimpleNamespace(simulate=False,task=self.task,runner=object(),snapshot=lambda:{'boot_error':''})
        self.api=Api(self.runtime,self.root,readonly=False)
        self.gate={'connected':True,'resolution_ok':True,'ok':True,'hwnd':42,'title':'目标窗口','width':1920,'height':1080}

    def rows(self,gate=None):
        with patch('skibo.gates.is_admin',return_value=True),patch('skibo.gates.game_gate',return_value=gate or self.gate) as query:
            result=self.api.gates()
        return {row['name']:row for row in result['rows']},query

    def test_uninitialized_input_channel_does_not_prevent_readonly_window_discovery(self):
        rows,query=self.rows()
        query.assert_called_once_with(None)
        self.assertTrue(rows['游戏窗口已连接']['ok'])
        self.assertTrue(rows['游戏画面 1920×1080']['ok'])
        self.assertIsNone(self.task._interaction)

    def test_explicit_input_target_is_preserved(self):
        self.task._interaction=SimpleNamespace(hwnd=42)
        _,query=self.rows();query.assert_called_once_with(42)

    def test_connection_and_resolution_are_distinct_and_use_real_field(self):
        rows,_=self.rows({**self.gate,'resolution_ok':False,'ok':False,'width':1280,'height':720})
        self.assertTrue(rows['游戏窗口已连接']['ok'])
        self.assertFalse(rows['游戏画面 1920×1080']['ok'])
        self.assertIn('1280×720',rows['游戏画面 1920×1080']['text'])
        self.assertIn('游戏设置',rows['游戏画面 1920×1080']['text'])

    def test_task_initialization_cannot_be_reported_ready_from_empty_boot_error_alone(self):
        self.runtime.task=None;self.runtime.runner=None
        rows,_=self.rows();self.assertFalse(rows['扫描任务初始化']['ok'])
        self.runtime.task=SimpleNamespace(_interaction=None,metadata_only=True);self.runtime.runner=object()
        rows,_=self.rows();self.assertFalse(rows['扫描任务初始化']['ok'])

    def test_mock_gates_never_call_game_window_or_admin_probes(self):
        api=Api(MockRuntime(self.root),self.root,readonly=False)
        with patch('skibo.gates.is_admin',side_effect=AssertionError('must stay mock')),patch('skibo.gates.game_gate',side_effect=AssertionError('must stay mock')):
            rows=api.gates()['rows']
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['name'],'界面演示')
        self.assertIn('不执行航线',rows[0]['text'])

    def test_engine_without_real_task_returns_explicit_error(self):
        runtime=EngineRuntime(self.root)
        api=Api(runtime,self.root,readonly=False)
        result=api.command('start')
        self.assertFalse(result['ok']);self.assertIn('尚未初始化',result['error'])
        self.assertIsNone(runtime._action_thread)

    def test_shutdown_cannot_silently_accept_start(self):
        runtime=EngineRuntime(self.root);runtime._shutting_down=True
        with self.assertRaisesRegex(RuntimeError,'已关闭'):runtime.start()

    def test_runtime_rejected_command_is_not_success(self):
        self.runtime.start=Mock(return_value=False)
        self.assertFalse(self.api.command('start')['ok'])
