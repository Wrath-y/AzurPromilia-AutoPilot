"""查窗优先级的等价快路；全部假窗口/进程，不观察真实桌面。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.core import game_window as module


class GameWindowLookupTests(unittest.TestCase):
    def setUp(self):
        self.foreground = 7
        self.windows = {
            7: dict(visible=True, cls='UnityWndClass', pid=70, name='AzurPromilia.exe', rect=(0, 0, 1920, 1080)),
            9: dict(visible=True, cls='UnityWndClass', pid=90, name='AzurPromilia.exe', rect=(0, 0, 2500, 1500)),
            11: dict(visible=True, cls='OtherWindow', pid=110, name='other.exe', rect=(0, 0, 3000, 2000)),
        }
        self.enum = Mock(side_effect=self.enumerate)
        self.process = Mock(side_effect=lambda pid: SimpleNamespace(
            name=lambda: next(row['name'] for row in self.windows.values() if row['pid'] == pid)))
        for item in (
            patch.object(module.win32gui, 'GetForegroundWindow', side_effect=lambda: self.foreground),
            patch.object(module.win32gui, 'IsWindowVisible', side_effect=lambda hwnd: self.windows[hwnd]['visible']),
            patch.object(module.win32gui, 'GetClassName', side_effect=lambda hwnd: self.windows[hwnd]['cls']),
            patch.object(module.win32gui, 'GetWindowRect', side_effect=lambda hwnd: self.windows[hwnd]['rect']),
            patch.object(module.win32gui, 'EnumWindows', self.enum),
            patch.object(module.win32process, 'GetWindowThreadProcessId', side_effect=lambda hwnd: (1, self.windows[hwnd]['pid'])),
            patch.object(module.psutil, 'Process', self.process),
        ):
            item.start()
            self.addCleanup(item.stop)

    def enumerate(self, callback, context):
        for hwnd in self.windows:
            callback(hwnd, context)

    def test_matching_foreground_wins_without_enumerating_larger_game(self):
        self.assertEqual(module.find_game_hwnd(timeout=0), 7)
        self.enum.assert_not_called()
        self.assertEqual(self.process.call_count, 1)

    def test_other_foreground_keeps_original_largest_game_fallback(self):
        self.foreground = 11
        self.assertEqual(module.find_game_hwnd(timeout=0), 9)
        self.enum.assert_called_once()

    def test_matching_class_but_wrong_process_is_never_accepted(self):
        self.windows[7]['name'] = 'not-the-game.exe'
        self.assertEqual(module.find_game_hwnd(timeout=0), 9)
        self.enum.assert_called_once()

    def test_hidden_foreground_is_not_accepted(self):
        self.windows[7]['visible'] = False
        self.assertEqual(module.find_game_hwnd(timeout=0), 9)
        self.enum.assert_called_once()

    def test_process_name_remains_case_insensitive_and_class_exact(self):
        self.windows[7]['name'] = 'AZURPROMILIA.EXE'
        self.assertEqual(module.find_game_hwnd(timeout=0), 7)
        self.enum.assert_not_called()
        self.windows[7]['cls'] = 'unitywndclass'
        self.assertEqual(module.find_game_hwnd(timeout=0), 9)

    def test_zero_foreground_and_no_matching_window_return_zero(self):
        self.foreground = 0
        for row in self.windows.values():
            row['visible'] = False
        self.assertEqual(module.find_game_hwnd(timeout=0), 0)
        self.enum.assert_called_once()

    def test_no_cache_can_reuse_rebound_process_identity(self):
        self.assertEqual(module.find_game_hwnd(timeout=0), 7)
        self.windows[7]['name'] = 'replaced.exe'
        self.assertEqual(module.find_game_hwnd(timeout=0), 9)
        self.assertGreater(self.process.call_count, 1)

    def test_return_candidate_is_rechecked_after_enumeration(self):
        self.foreground = 11
        def enumerate_then_rebind(callback, context):
            self.enumerate(callback, context)
            self.windows[9]['name'] = 'another-process.exe'
        self.enum.side_effect = enumerate_then_rebind
        self.assertEqual(module.find_game_hwnd(timeout=0), 0)

    def test_equal_area_selection_is_stable_across_enumeration_order(self):
        self.foreground = 11
        self.windows[7]['rect'] = self.windows[9]['rect']
        self.enum.side_effect = lambda callback, context: [callback(hwnd, context) for hwnd in (9, 7, 11)]
        self.assertEqual(module.find_game_hwnd(timeout=0), 9)

    def test_retry_sleep_is_bounded_by_remaining_budget(self):
        for row in self.windows.values():
            row['visible'] = False
        now = [0.0]
        def sleep(seconds):
            self.assertLessEqual(seconds, .025)
            now[0] += seconds
        with patch.object(module.time, 'monotonic', side_effect=lambda: now[0]), \
                patch.object(module.time, 'sleep', side_effect=sleep) as wait:
            self.assertEqual(module.find_game_hwnd(timeout=.025, interval=1), 0)
        wait.assert_called_once()
        self.assertAlmostEqual(now[0], .025)

    def test_configured_exe_and_class_still_both_apply(self):
        self.assertEqual(module.find_game_hwnd({'exe': ['other.exe'], 'hwnd_class': 'OtherWindow'}, timeout=0), 11)
        self.foreground = 11
        self.enum.reset_mock()
        self.assertEqual(module.find_game_hwnd({'exe': ['other.exe'], 'hwnd_class': 'OtherWindow'}, timeout=0), 11)
        self.enum.assert_not_called()


if __name__ == '__main__':
    unittest.main()
