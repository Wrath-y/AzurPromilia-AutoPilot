"""B1 契约：无 Qt 导入、实例信号隔离与跨线程同步投递，不启动真实引擎。"""
from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import threading
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from skibo.engine import EngineRuntime
from skibo.signals import Signal
from skibo.server.mock_runtime import MockRuntime


class EngineSignalContracts(unittest.TestCase):
    def test_engine_import_without_qt(self):
        import builtins
        original_import = builtins.__import__

        def without_qt(name, *args, **kwargs):
            if name.split('.')[0] in ('PySide6', 'shiboken6'):
                raise ModuleNotFoundError('测试禁止加载 Qt')
            return original_import(name, *args, **kwargs)

        spec = importlib.util.spec_from_file_location('engine_without_qt',
                                                     Path(__file__).resolve().parents[1] / 'skibo/engine.py')
        module = importlib.util.module_from_spec(spec)
        with patch('builtins.__import__', side_effect=without_qt):
            spec.loader.exec_module(module)
            runtime = module.EngineRuntime(Path.cwd())
            self.assertEqual(runtime.snapshot()['phase'], '未启动')
        self.assertEqual(module.EngineRuntime.__bases__, (object,))

    def test_runtime_signals_are_shared_implementation_but_instance_local(self):
        for factory in (EngineRuntime, MockRuntime):
            with self.subTest(runtime=factory.__name__):
                first, second = factory(Path.cwd()), factory(Path.cwd())
                for name in ('bootStateChanged', 'stateChanged'):
                    self.assertIsInstance(getattr(first, name), Signal)
                    self.assertIsNot(getattr(first, name), getattr(second, name))
                received = []
                first.stateChanged.connect(received.append)
                second.stateChanged.emit({'phase': '其他实例'})
                self.assertEqual(received, [])
                first.stateChanged.emit({'phase': '就绪'})
                self.assertEqual(received, [{'phase': '就绪'}])

    def test_worker_emits_both_signals_without_event_loop(self):
        runtime = EngineRuntime(Path.cwd())
        received = []
        runtime.bootStateChanged.connect(
            lambda stage, error: received.append((threading.get_ident(), stage, error)))
        runtime.stateChanged.connect(
            lambda snapshot: received.append((threading.get_ident(), snapshot)))

        def emit():
            runtime.bootStateChanged.emit('引擎就绪', '')
            runtime.stateChanged.emit({'phase': '就绪'})

        worker = threading.Thread(target=emit)
        worker.start()
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(received, [(worker.ident, '引擎就绪', ''),
                                    (worker.ident, {'phase': '就绪'})])

    def test_failing_slot_does_not_block_later_slots(self):
        signal = Signal('测试')
        received = []

        def fail(_value):
            raise ValueError('预期的回调错误')

        signal.connect(fail)
        signal.connect(received.append)
        with redirect_stdout(io.StringIO()) as output:
            signal.emit(42)
        self.assertEqual(received, [42])
        self.assertIn('预期的回调错误', output.getvalue())

    def test_connect_during_emit_applies_to_next_emission(self):
        signal = Signal('测试')
        received = []
        connected = threading.Event()

        def connect_once(value):
            received.append(('原订阅', value))
            if not connected.is_set():
                connected.set()
                signal.connect(lambda item: received.append(('新订阅', item)))

        signal.connect(connect_once)
        signal.emit(1)
        self.assertEqual(received, [('原订阅', 1)])
        signal.emit(2)
        self.assertEqual(received, [('原订阅', 1), ('原订阅', 2), ('新订阅', 2)])


if __name__ == '__main__':
    unittest.main()
