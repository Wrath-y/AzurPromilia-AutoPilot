"""物理输入原语离线合同：模块依赖、系统 API、控制器及等待全部隔离。"""
import ctypes
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, call, patch

from pynput.keyboard import Key, KeyCode

ROOT = Path(__file__).resolve().parents[1]


def load_source(name, relative, dependencies):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, dependencies):
        spec.loader.exec_module(module)
    return module


class MousePrimitiveTests(unittest.TestCase):
    def setUp(self):
        self.user32 = Mock(spec=["GetCursorPos", "SetCursorPos", "mouse_event"])
        self.user32.GetCursorPos.side_effect = self.read_cursor
        self.gui = Mock(spec=["IsWindow", "ClientToScreen"])
        self.gui.IsWindow.return_value = True
        self.gui.ClientToScreen.side_effect = lambda hwnd, p: (p[0] - 100, p[1] + 50)
        self.foreground = Mock(return_value=True)
        with patch.object(ctypes.windll, "user32", self.user32):
            self.mouse = load_source("_offline_mouse_primitives", "src/interaction/mouse.py", {
                "win32gui": self.gui,
                "src.interaction.foreground": SimpleNamespace(force_foreground=self.foreground),
            })
        # 替换模块时间对象，避免改变其他模块或真实等待。
        self.mouse.time = SimpleNamespace(sleep=Mock(), monotonic=Mock(return_value=0.0))

    @staticmethod
    def read_cursor(pointer):
        pointer._obj.x, pointer._obj.y = 700, -300
        return 1

    def moves(self):
        return [(entry.args[1], entry.args[2]) for entry in self.user32.mouse_event.call_args_list]

    def test_default_callable_and_strict_boolean_delegates_foreground(self):
        self.assertIs(self.mouse.active_and_send_mouse_delta(7), True)
        self.foreground.assert_called_once_with(7)
        self.assertEqual(tuple(map(sum, zip(*self.moves()))), (1, 1))
        self.assertEqual(len(self.moves()), 5)
        self.assertEqual(self.mouse.time.sleep.call_args_list, [call(.005)] * 5)

    def test_activation_failure_and_exceptions_never_move(self):
        for failure in (False, RuntimeError("前台确认失败")):
            with self.subTest(failure=failure):
                self.foreground.reset_mock()
                self.foreground.side_effect = failure if isinstance(failure, Exception) else None
                self.foreground.return_value = failure
                self.assertIs(self.mouse.active_and_send_mouse_delta(7, 20, -30), False)
                self.user32.mouse_event.assert_not_called()
        self.foreground.side_effect = None
        self.foreground.reset_mock()
        self.gui.IsWindow.return_value = False
        self.assertIs(self.mouse.active_and_send_mouse_delta(7), False)
        self.assertIs(self.mouse.active_and_send_mouse_delta(0), False)
        self.foreground.assert_not_called()
        self.user32.mouse_event.assert_not_called()

    def test_only_activate_overrides_skip_and_never_moves(self):
        self.assertIs(self.mouse.active_and_send_mouse_delta(
            7, 50, -50, activate=False, only_activate=True), True)
        self.foreground.assert_called_once_with(7)
        self.user32.mouse_event.assert_not_called()
        self.mouse.time.sleep.assert_not_called()

    def test_explicit_skip_does_not_activate_or_query_window(self):
        self.assertIs(self.mouse.active_and_send_mouse_delta(0, -3, 8, activate=False), True)
        self.foreground.assert_not_called()
        self.gui.IsWindow.assert_not_called()
        self.assertEqual(tuple(map(sum, zip(*self.moves()))), (-3, 8))

    def test_signed_displacement_totals_and_every_prefix_error_are_bounded(self):
        for dx, dy in ((17, -11), (-17, 11), (1, -1), (-1, 1), (0, 0), (0, -97)):
            for count in (1, 4, 5, 31):
                with self.subTest(delta=(dx, dy), steps=count):
                    self.user32.mouse_event.reset_mock()
                    self.mouse.active_and_send_mouse_delta(7, dx, dy, False, False, 0, count)
                    accumulated = [0, 0]
                    for index, point in enumerate(self.moves(), 1):
                        for axis, total in enumerate((dx, dy)):
                            accumulated[axis] += point[axis]
                            self.assertLessEqual(abs(accumulated[axis] - total * index / count), .5)
                    self.assertEqual(accumulated, [dx, dy])
                    self.assertEqual(len(self.moves()), count)
        self.mouse.time.sleep.assert_not_called()

    def test_nonpositive_steps_still_send_whole_delta_once(self):
        self.mouse.active_and_send_mouse_delta(7, -9, 12, False, False, 0, 0)
        self.assertEqual(self.moves(), [(-9, 12)])

    def test_cursor_callback_restores_and_forwards_arguments(self):
        callback = Mock()
        self.mouse.run_at_window_pos(7, callback, 20, 30, .1, "arg", flag=True)
        callback.assert_called_once_with("arg", flag=True)
        self.assertEqual(self.user32.SetCursorPos.call_args_list, [call(-80, 80), call(700, -300)])
        self.assertEqual(self.mouse.time.sleep.call_args_list, [call(.1), call(.1)])

    def test_cursor_restores_on_callback_or_either_wait_failure(self):
        for failure_stage in ("before", "callback", "after"):
            with self.subTest(stage=failure_stage):
                self.user32.SetCursorPos.reset_mock()
                callback = Mock(side_effect=RuntimeError("回调失败") if failure_stage == "callback" else None)
                self.mouse.time.sleep.side_effect = {
                    "before": [RuntimeError("等待失败")],
                    "callback": None,
                    "after": [None, RuntimeError("等待失败")],
                }[failure_stage]
                with self.assertRaises(RuntimeError):
                    self.mouse.run_at_window_pos(7, callback, 20, 30)
                self.assertEqual(self.user32.SetCursorPos.call_args_list[-1], call(700, -300))
                if failure_stage == "before":
                    callback.assert_not_called()

    def test_cursor_read_failure_never_moves_or_calls_back(self):
        self.user32.GetCursorPos.side_effect = None
        self.user32.GetCursorPos.return_value = 0
        callback = Mock()
        with self.assertRaises(OSError):
            self.mouse.run_at_window_pos(7, callback, 20, 30)
        self.user32.SetCursorPos.assert_not_called()
        callback.assert_not_called()

    def test_native_click_releases_on_wait_cancellation(self):
        self.mouse.time.sleep.side_effect = RuntimeError("等待取消")
        for button, down, up in (("left", 2, 4), ("right", 8, 16)):
            with self.subTest(button=button):
                self.user32.mouse_event.reset_mock()
                with self.assertRaisesRegex(RuntimeError, "等待取消"):
                    self.mouse.native_click(button)
                self.assertEqual(self.user32.mouse_event.call_args_list,
                                 [call(down, 0, 0, 0, 0), call(up, 0, 0, 0, 0)])

    def test_button_pair_uses_client_coordinates_and_drag_reaches_end(self):
        self.mouse.click_down(7, 20, 30, "right")
        self.mouse.click_up(7, "right")
        self.assertEqual(self.user32.mouse_event.call_args_list,
                         [call(8, 0, 0, 0, 0), call(16, 0, 0, 0, 0)])
        self.user32.mouse_event.reset_mock()
        self.user32.SetCursorPos.reset_mock()
        self.mouse.smooth_drag(7, (20, 30), (10, 10), duration=0)
        points = self.user32.SetCursorPos.call_args_list
        self.assertEqual(points[0], call(-80, 80))
        self.assertEqual(points[-1], call(-90, 60))
        self.user32.mouse_event.assert_not_called()

    def drag_clock(self, *, wake_lag=0, cursor_cost=0):
        clock = SimpleNamespace(now=10.0)
        recorded = []

        def sleep(seconds):
            self.assertGreater(seconds, 0)
            clock.now += seconds + wake_lag

        def move(x, y):
            recorded.append((clock.now - 10.0, (x, y)))
            clock.now += cursor_cost

        self.mouse.time = SimpleNamespace(monotonic=lambda: clock.now, sleep=Mock(side_effect=sleep))
        self.user32.SetCursorPos.side_effect = move
        return clock, recorded

    def test_drag_duration_sets_frame_budget_independent_of_pixel_distance(self):
        schedules = []
        for endpoint in ((21, 31), (3020, -1970)):
            with self.subTest(endpoint=endpoint):
                clock, recorded = self.drag_clock()
                self.mouse.smooth_drag(7, (20, 30), endpoint, duration=.1)
                self.assertAlmostEqual(clock.now, 10.1)
                self.assertEqual(len(recorded), 7)  # 起点、5 个中间帧、终点。
                self.assertEqual(recorded[0][1], (-80, 80))
                self.assertEqual(recorded[-1][1], (endpoint[0] - 100, endpoint[1] + 50))
                schedules.append([round(at, 8) for at, _ in recorded])
        self.assertEqual(schedules[0], schedules[1])
        self.user32.mouse_event.assert_not_called()
        self.foreground.assert_not_called()

    def test_drag_interpolates_elapsed_time_after_late_wakeup(self):
        _, recorded = self.drag_clock(wake_lag=.01)
        self.mouse.smooth_drag(7, (100, -50), (1100, -50), duration=.1)
        at, point = recorded[1]
        self.assertAlmostEqual(at, 1 / 60 + .01)
        self.assertEqual(point, (175, 0))  # 实际进度约 .267，经平滑起止插值。
        self.assertEqual(recorded[-1][1], (1000, 0))
        self.assertLessEqual(recorded[-1][0], .11 + 1e-9)
        self.user32.mouse_event.assert_not_called()

    def test_drag_skips_expired_frames_without_extending_duration_for_io(self):
        _, recorded = self.drag_clock(cursor_cost=.04)
        self.mouse.smooth_drag(7, (100, -50), (1100, -50), duration=.1)
        self.assertLess(len(recorded), 7)
        self.assertEqual(recorded[0][1], (0, 0))
        self.assertEqual(recorded[-1][1], (1000, 0))
        self.assertAlmostEqual(recorded[-1][0], .1)
        self.assertEqual(len(self.mouse.time.sleep.call_args_list), 2)
        self.user32.mouse_event.assert_not_called()

    def test_drag_cancelled_wait_propagates_without_releasing_callers_button(self):
        self.drag_clock()
        self.mouse.time.sleep.side_effect = RuntimeError("等待取消")
        with self.assertRaisesRegex(RuntimeError, "等待取消"):
            self.mouse.smooth_drag(7, (20, 30), (100, 200))
        self.assertEqual(self.user32.SetCursorPos.call_args_list, [call(-80, 80)])
        self.user32.mouse_event.assert_not_called()

    def test_direction_has_linear_response_deadzone_and_distance_cap(self):
        direction = self.mouse.calc_direction_step
        for distance, expected in ((10, 0), (20, 18), (60, 50), (110, 90), (1000, 90)):
            with self.subTest(distance=distance):
                self.assertEqual(direction((0, 0), (distance, 0), 90, 10, 110, 10), (expected, 0))
                self.assertEqual(direction((0, 0), (-distance, 0), 90, 10, 110, 10), (-expected, 0))
        self.assertEqual(direction((0, 0), (3, 0), 100, 20, 200, 0), (3, 0))
        self.assertEqual(direction((0, 0), (300, 400), 50, 5, 200, 8), (30, 40))

    def test_target_helper_skips_missing_and_deadzone_and_uses_box_center(self):
        sender = Mock(return_value=True)
        self.mouse.active_and_send_mouse_delta = sender
        center = Mock(return_value=(100, 100))
        self.assertIsNone(self.mouse.move_to_target_once(7, None, center))
        center.assert_not_called()
        box = SimpleNamespace(x=90, y=90, width=20, height=20)
        self.assertEqual(self.mouse.move_to_target_once(7, box, center), (0, 0))
        sender.assert_not_called()
        box.x, box.y = 290, 390
        delta = self.mouse.move_to_target_once(7, box, center)
        sender.assert_called_once_with(7, *delta)
        self.assertGreater(delta[0], 0)
        self.assertGreater(delta[1], 0)

    def test_target_helper_returns_false_when_dispatch_is_rejected(self):
        sender = Mock(return_value=False)
        self.mouse.active_and_send_mouse_delta = sender
        box = SimpleNamespace(x=290, y=390, width=20, height=20)
        self.assertIs(self.mouse.move_to_target_once(7, box, lambda: (100, 100)), False)
        sender.assert_called_once()
        self.assertEqual(sender.call_args.args[0], 7)
        self.assertNotEqual(sender.call_args.args[1:], (0, 0))


class NativeKeyboardPrimitiveTests(unittest.TestCase):
    def setUp(self):
        self.keyboard = Mock(spec=["press", "release"])
        self.gui = Mock(spec=["IsWindow", "GetForegroundWindow"])
        self.gui.IsWindow.return_value = True
        self.gui.GetForegroundWindow.return_value = 7
        self.module = load_source("_offline_native_primitives", "src/core/interaction.py", {
            "win32api": SimpleNamespace(), "win32con": SimpleNamespace(), "win32gui": self.gui,
            "src.core.game_window": SimpleNamespace(find_game_hwnd=Mock(return_value=7)),
            "src.core.logger": SimpleNamespace(Logger=SimpleNamespace(get_logger=Mock(return_value=Mock()))),
        })
        self.module.time = SimpleNamespace(sleep=Mock())
        self.native = self.module.NativeInteraction(7, keyboard=self.keyboard)

    def test_key_conversion_uses_native_attributes_and_semantic_aliases(self):
        for name, expected in (("escape", Key.esc), ("pageup", Key.page_up),
                               ("pagedown", Key.page_down), ("lshift", Key.shift_l),
                               ("rctrl", Key.ctrl_r), ("lalt", Key.alt_l),
                               ("shift_r", Key.shift_r), ("F12", Key.f12), ("W", "w")):
            with self.subTest(name=name):
                self.assertEqual(self.module.convert_key(name), expected)
        for key in (Key.enter, KeyCode.from_char("Q")):
            self.assertIs(self.module.convert_key(key), key)

    def test_key_press_releases_even_when_wait_is_interrupted(self):
        self.module.time.sleep.side_effect = RuntimeError("已取消")
        with self.assertRaisesRegex(RuntimeError, "已取消"):
            self.native.key_press("escape")
        self.keyboard.press.assert_called_once_with(Key.esc)
        self.keyboard.release.assert_called_once_with(Key.esc)
        self.assertEqual(self.native._pressed_keys, {})

    def test_key_press_wait_failure_releases_only_its_owned_press(self):
        self.assertIs(self.native.send_key_down("w"), True)
        self.module.time.sleep.side_effect = RuntimeError("已取消")
        with self.assertRaises(RuntimeError):
            self.native.key_press("w")
        self.assertEqual(self.native._pressed_keys, {"w": 1})
        self.assertIs(self.native.release_all(), True)
        self.assertEqual(self.keyboard.release.call_count, 2)

    def test_failed_down_never_waits_or_releases(self):
        self.keyboard.press.side_effect = RuntimeError("按下失败")
        self.assertIs(self.native.key_press("w"), False)
        self.module.time.sleep.assert_not_called()
        self.keyboard.release.assert_not_called()
        self.assertEqual(self.native._pressed_keys, {})

    def test_failed_up_returns_false_and_retains_cleanup_ownership(self):
        self.keyboard.release.side_effect = RuntimeError("释放失败")
        self.assertIs(self.native.key_press("w", down_time=0), False)
        self.assertEqual(self.native._pressed_keys, {"w": 1})
        self.keyboard.release.side_effect = None
        self.assertIs(self.native.release_all(), True)
        self.assertEqual(self.native._pressed_keys, {})


if __name__ == "__main__":
    unittest.main()
