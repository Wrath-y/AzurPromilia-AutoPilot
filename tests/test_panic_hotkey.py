import ctypes
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from skibo.engine import EngineRuntime
from skibo.panic_hotkey import (MOD_ALT, MOD_CONTROL, MOD_SHIFT, SPECIAL_KEYS, WM_HOTKEY, HOTKEY_ID,
                                PanicHotkey, parse_hotkey)
from skibo.server.api import Api


class ParseHotkeyTests(unittest.TestCase):
    def test_empty_means_disabled(self):
        for spec in (None, '', '  '):
            self.assertIsNone(parse_hotkey(spec))

    def test_normalizes_case_aliases_and_modifier_order(self):
        self.assertEqual(parse_hotkey('shift+ctrl+f12'), ('Ctrl+Shift+F12', MOD_CONTROL | MOD_SHIFT, 0x7B))
        self.assertEqual(parse_hotkey('Pause'), ('Pause', 0, SPECIAL_KEYS['Pause']))
        self.assertEqual(parse_hotkey('alt+k'), ('Alt+K', MOD_ALT, ord('K')))
        self.assertEqual(parse_hotkey('Control + pgdn'), ('Ctrl+PageDown', MOD_CONTROL, 0x22))

    def test_rejects_keys_that_would_swallow_game_input(self):
        for spec in ('W', 'Shift+W', '1', 'Space', 'Ctrl', 'Ctrl+Shift', 'Ctrl++F1', 'Hyper+F1', 'Ctrl+Ctrl+F1', 'F25', 5):
            with self.assertRaises(ValueError, msg=spec):
                parse_hotkey(spec)


class PanicHotkeyTests(unittest.TestCase):
    def test_real_bind_dispatches_rebinds_and_clears(self):
        pressed, fired = [], threading.Event()
        hotkey = PanicHotkey(lambda name: (pressed.append(name), fired.set()))
        self.addCleanup(hotkey.stop)
        try:
            self.assertEqual(hotkey.bind('shift+ctrl+f12'), 'Ctrl+Shift+F12')
        except RuntimeError:
            self.skipTest('Ctrl+Shift+F12 已被其他程序占用')
        # 不按键，直接向消息线程投递 WM_HOTKEY。
        user32 = ctypes.WinDLL('user32')
        self.assertTrue(user32.PostThreadMessageW(hotkey._thread_id, WM_HOTKEY, HOTKEY_ID, 0))
        self.assertTrue(fired.wait(2))
        self.assertEqual(pressed, ['Ctrl+Shift+F12'])
        # 换绑后旧组合已注销，另一个实例能注册到它。
        try:
            self.assertEqual(hotkey.bind('Ctrl+Shift+F11'), 'Ctrl+Shift+F11')
        except RuntimeError:
            self.skipTest('Ctrl+Shift+F11 已被其他程序占用')
        other = PanicHotkey(lambda name: None)
        self.addCleanup(other.stop)
        self.assertEqual(other.bind('Ctrl+Shift+F12'), 'Ctrl+Shift+F12')
        other.stop()
        self.assertIsNone(hotkey.bind(''))
        self.assertIsNone(hotkey.active)
        self.assertIsNone(hotkey._thread)

    def test_refused_registration_raises_and_stays_off(self):
        class User32:
            def RegisterHotKey(self, *args):
                return 0

            def PostThreadMessageW(self, *args):
                return 1

        class Kernel32:
            def GetCurrentThreadId(self):
                return 1

        hotkey = PanicHotkey(lambda name: None, user32=User32(), kernel32=Kernel32())
        with self.assertRaisesRegex(RuntimeError, '被其他程序占用'):
            hotkey.bind('F8')
        self.assertIsNone(hotkey.active)
        self.assertIsNone(hotkey._thread)


class FakeRunner:
    def __init__(self):
        self.calls = []

    def stop(self, timeout=1.0):
        self.calls.append(threading.current_thread().name)
        return True


class PanicStopTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.runtime = EngineRuntime(Path(directory.name))

    def test_without_running_task_does_nothing(self):
        self.assertFalse(self.runtime.panic_stop())
        runner = self.runtime.runner = FakeRunner()
        self.runtime.task = SimpleNamespace(enabled=False)
        self.assertFalse(self.runtime.panic_stop())
        self.assertEqual(runner.calls, [])

    def test_releases_on_calling_thread_even_when_queue_is_busy(self):
        runner = self.runtime.runner = FakeRunner()
        self.runtime.task = SimpleNamespace(enabled=True)
        self.runtime.snapshot = lambda: {}  # 替身任务没有真实快照字段
        busy = threading.Event()
        self.addCleanup(busy.set)
        self.runtime._run_action('占用', lambda: busy.wait(5))
        self.assertTrue(self.runtime.panic_stop())
        # 队列被占住时，急停已在调用线程完成释放，不等常规停止。
        self.assertEqual(runner.calls, [threading.current_thread().name])
        busy.set()
        deadline = time.monotonic()+3
        while len(runner.calls) < 2 and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(runner.calls[1], 'engine-actions')

    def test_disabled_by_default_creates_no_hotkey(self):
        self.assertIsNone(self.runtime.apply_panic_hotkey(''))
        self.assertIsNone(self.runtime._panic)


class ConfigTask:
    def __init__(self):
        self.default_config = {'急停热键': ''}
        self.config = dict(self.default_config)
        self.config_description = {}
        self.config_type = {'急停热键': {'type': 'hotkey'}}


class Runtime:
    def __init__(self, error=None):
        self.error = error
        self.bound = []

    def snapshot(self):
        return {}

    def apply_panic_hotkey(self, spec):
        if self.error:
            raise self.error
        self.bound.append(spec)
        parsed = parse_hotkey(spec)
        return parsed[0] if parsed else None


class ApiConfigTests(unittest.TestCase):
    def api(self, runtime, readonly=False):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        api = Api(runtime, Path(directory.name), readonly=readonly)
        api._meta_task = ConfigTask()
        api._meta_ready.set()
        api._vd = lambda: SimpleNamespace(maps={})  # 本组只测热键，不读地图记录链
        return api

    def test_schema_types_hotkey_in_safety_category(self):
        schema = self.api(Runtime()).config_schema()
        safety = next(c for c in schema['categories'] if c['key'] == 'safety')
        self.assertEqual([(i['key'], i['type'], i['value']) for i in safety['items']], [('急停热键', 'hotkey', '')])

    def test_bind_saves_canonical_and_reset_unbinds(self):
        runtime = Runtime()
        api = self.api(runtime)
        self.assertEqual(api.config_set('急停热键', 'shift+ctrl+f12')['value'], 'Ctrl+Shift+F12')
        self.assertEqual(api._meta_task.config['急停热键'], 'Ctrl+Shift+F12')
        self.assertTrue(api.config_reset('急停热键')['ok'])
        self.assertEqual(api._meta_task.config['急停热键'], '')
        self.assertEqual(runtime.bound, ['shift+ctrl+f12', ''])

    def test_invalid_or_refused_binding_is_not_saved(self):
        api = self.api(Runtime())
        result = api.config_set('急停热键', 'W')
        self.assertFalse(result['ok'])
        self.assertIn('吞掉游戏按键', result['error'])
        refused = self.api(Runtime(RuntimeError('急停热键 F8 注册失败，可能已被其他程序占用；请换一个组合')))
        result = refused.config_set('急停热键', 'F8')
        self.assertFalse(result['ok'])
        self.assertIn('占用', result['error'])
        self.assertEqual(refused._meta_task.config['急停热键'], '')

    def test_readonly_validates_without_registering(self):
        runtime = Runtime()
        api = self.api(runtime, readonly=True)
        self.assertEqual(api.config_set('急停热键', 'pause')['value'], 'Pause')
        self.assertEqual(runtime.bound, [])
        self.assertFalse(api.config_set('急停热键', 'Space')['ok'])


if __name__ == '__main__':
    unittest.main()
