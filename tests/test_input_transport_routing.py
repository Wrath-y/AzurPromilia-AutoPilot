"""输入路由与 HUD 避让契约；依赖和输入全部替身，不读取真实窗口或光标。"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from src.interaction.background import BackgroundInteraction
from src.interaction.input_regions import hud_path_blocked

ROOT = Path(__file__).resolve().parents[1]


def load_isolated(name, relative, modules):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class InputTransportRoutingTests(unittest.TestCase):
    def setUp(self):
        self.mouse = SimpleNamespace(
            active_and_send_mouse_delta=Mock(return_value=True),
            move_to_target_once=Mock(return_value=(2, 3)), smooth_drag=Mock(),
            native_click=Mock(), run_at_window_pos=Mock(),
        )
        self.hud = Mock(return_value=None)
        dynamic = patch.dict(sys.modules, {
            "src.interaction.mouse": self.mouse,
            "skibo.patrol_hud": SimpleNamespace(active_client_rect=self.hud),
        })
        dynamic.start()
        self.addCleanup(dynamic.stop)
        runtime = load_isolated("_routing_runtime", "src/core/base_mixin/runtime_mixin.py", {
            "cv2": Mock(), "numpy": Mock(), "src.config": SimpleNamespace(config={}),
            "src.core.exceptions": SimpleNamespace(WaitFailedException=RuntimeError),
            "src.core.geometry": SimpleNamespace(Box=object),
            "src.core.global_config_store": SimpleNamespace(KEY_CONFIG_NAME="keys", get_global_config=Mock()),
            "src.data.feature_list": SimpleNamespace(FeatureList=()),
            "src.interaction.key": SimpleNamespace(move_keys=Mock()),
            "src.interaction.key_config": SimpleNamespace(KeyConfigManager=object),
        })
        self.runtime = runtime
        self.task = runtime.RuntimeMixin()
        self.task.width, self.task.height = 1000, 800
        self.task.get_game_hwnd = Mock(return_value=7)
        self.task.sleep = Mock()
        self.task.send_key_down = Mock(return_value=True)
        self.task.send_key_up = Mock(return_value=True)
        self.task.click = Mock(return_value=True)
        self.task._background_interaction = None
        # 只需要真实类型判别；不运行构造、更不创建原生 wrapper。
        self.transport = object.__new__(BackgroundInteraction)
        self.transport.click = Mock(return_value=True)

        names = ("shift shift_l shift_r ctrl ctrl_l ctrl_r alt alt_l alt_r enter tab space "
                 "backspace delete esc up down left right home end page_up page_down").split()
        key_type = type("FakeKey", (), {name: name for name in names})
        keyboard = SimpleNamespace(Key=key_type, KeyCode=type("FakeKeyCode", (), {}),
                                   Controller=Mock(side_effect=AssertionError("禁止构造 Controller")))
        constants = SimpleNamespace(WM_MOUSEMOVE=0x200, WM_MOUSEWHEEL=0x20A,
            WM_LBUTTONDOWN=0x201, WM_LBUTTONUP=0x202, MK_LBUTTON=1,
            WM_RBUTTONDOWN=0x204, WM_RBUTTONUP=0x205, MK_RBUTTON=2,
            WM_MBUTTONDOWN=0x207, WM_MBUTTONUP=0x208, MK_MBUTTON=16)
        self.gui = SimpleNamespace(IsWindow=Mock(return_value=True),
                                   PostMessage=Mock(side_effect=AssertionError("禁止 OS 派发")))
        native = load_isolated("_routing_native", "src/core/interaction.py", {
            "win32api": Mock(), "win32con": constants, "win32gui": self.gui,
            "pynput": SimpleNamespace(__path__=[], keyboard=keyboard), "pynput.keyboard": keyboard,
            "src.core.game_window": SimpleNamespace(find_game_hwnd=Mock(side_effect=AssertionError("禁止查窗"))),
            "src.core.logger": SimpleNamespace(Logger=SimpleNamespace(get_logger=Mock(return_value=Mock()))),
        })
        self.native = native.NativeInteraction(7, keyboard=Mock(spec=["press", "release"]))
        self.native.post = Mock(return_value=True)

    def background(self):
        self.task._background_interaction = self.transport

    def assert_no_physical_calls(self):
        for method in vars(self.mouse).values():
            method.assert_not_called()

    def test_background_rejects_relative_activation_drag_and_target_move(self):
        self.background()
        for activate, only_activate in ((True, True), (False, True), (True, False), (False, False)):
            self.assertFalse(self.task.active_and_send_mouse_delta(10, -20,
                activate=activate, only_activate=only_activate))
        self.assertFalse(self.task.smooth_drag((0.1, 0.2), (0.8, 0.9)))
        self.assertFalse(self.task.move_to_target_once(SimpleNamespace(x=10, y=20, width=10, height=10)))
        self.assertFalse(self.task.move_to_target_once(None))
        self.task.get_game_hwnd.assert_not_called()
        self.task.sleep.assert_not_called()
        self.transport.click.assert_not_called()
        self.assert_no_physical_calls()

    def test_background_click_uses_transport_and_never_activates(self):
        self.background()
        self.assertTrue(self.task.click_at(50, 80, activate=True, after_sleep=0.3))
        self.transport.click.assert_called_once_with(50, 80)
        self.task.sleep.assert_called_once_with(0.3)
        self.task.get_game_hwnd.assert_not_called()
        self.task.send_key_down.assert_not_called()
        self.assert_no_physical_calls()

    def test_background_default_center_and_failed_click_propagate(self):
        self.background()
        self.assertTrue(self.task.click_at())
        self.transport.click.assert_called_once_with(500, 400)
        self.transport.click.return_value = False
        self.assertFalse(self.task.click_at(20, 30, after_sleep=0.5))
        self.task.sleep.assert_not_called()
        self.assert_no_physical_calls()

    def test_background_alt_and_alt_convenience_reject_without_plain_click(self):
        self.background()
        self.assertFalse(self.task.click_at(10, 20, alt=True, activate=True, after_sleep=0.5))
        box = SimpleNamespace(relative_with_variance=Mock(return_value=(10, 20)))
        self.assertFalse(self.task.click_at_box(box, alt=True))
        self.transport.click.assert_not_called()
        self.task.click.assert_not_called()
        self.task.send_key_down.assert_not_called()
        self.task.send_key_up.assert_not_called()
        self.task.sleep.assert_not_called()
        self.assert_no_physical_calls()

    def test_background_click_exception_does_not_fallback(self):
        self.background()
        self.transport.click.side_effect = RuntimeError("后台提交失败")
        with self.assertRaisesRegex(RuntimeError, "后台提交失败"):
            self.task.click_at(10, 20, activate=True)
        self.assert_no_physical_calls()

    def test_transport_detection_does_not_treat_lookalike_as_background(self):
        self.task._background_interaction = SimpleNamespace(click=Mock(), can_input=Mock(return_value=True))
        self.assertTrue(self.task.active_and_send_mouse_delta(10, 20, activate=False))
        self.mouse.active_and_send_mouse_delta.assert_called_once_with(7, 10, 20, False, False, 0.02, 3)
        self.task._background_interaction.click.assert_not_called()

    def test_foreground_relative_and_target_movement_keep_existing_route(self):
        self.assertTrue(self.task.active_and_send_mouse_delta(30, -40, activate=False,
                                                             only_activate=True, delay=0.1, steps=4))
        self.mouse.active_and_send_mouse_delta.assert_called_once_with(7, 30, -40, False, True, 0.1, 4)
        target = object()
        self.assertEqual(self.task.move_to_target_once(target), (2, 3))
        args = self.mouse.move_to_target_once.call_args
        self.assertEqual(args.args[:2], (7, target))
        self.assertEqual(args.kwargs, dict(max_step=52, min_step=10, slow_radius=104, deadzone=2))

    def test_physical_click_checks_hud_before_activation_alt_or_cursor_io(self):
        self.hud.return_value = (40, 60, 40, 40)
        for alt in (False, True):
            self.assertFalse(self.task.click_at(50, 80, alt=alt, activate=True, after_sleep=0.3))
        self.task.send_key_down.assert_not_called()
        self.task.sleep.assert_not_called()
        self.assert_no_physical_calls()
        self.hud.assert_called_with(7)

    def test_physical_click_outside_hud_keeps_existing_dispatch(self):
        self.hud.return_value = (40, 60, 40, 40)
        self.task.click_at(100, 100, after_sleep=0.2)
        self.mouse.run_at_window_pos.assert_called_once_with(7, self.mouse.native_click, 100, 100)
        self.task.sleep.assert_called_once_with(0.2)
        self.mouse.active_and_send_mouse_delta.assert_not_called()

    def test_failed_activation_does_not_click_or_press_alt(self):
        self.mouse.active_and_send_mouse_delta.return_value = False
        for alt in (False, True):
            self.assertFalse(self.task.click_at(100, 100, activate=True, alt=alt, after_sleep=.2))
        self.mouse.run_at_window_pos.assert_not_called()
        self.mouse.native_click.assert_not_called()
        self.task.send_key_down.assert_not_called()
        self.task.send_key_up.assert_not_called()
        self.task.sleep.assert_not_called()

    def test_resources_require_registration_and_follow_current_frame_width(self):
        self.assertEqual(self.task.get_feature_by_resolution("char_button"), "char_button")
        with self.assertRaises(AttributeError):
            self.task.get_feature_by_resolution("unregistered_4k")
        with patch.dict(self.runtime.RESOURCE_CANDIDATES, {
            "sample": ((1920, "low"), (2560, "medium"), (3840, "high")),
        }):
            for width, expected in ((1920, "low"), (2240, "low"), (2560, "medium"), (3800, "high")):
                self.task.width = width
                self.assertEqual(self.task.get_feature_by_resolution("sample"), expected)
            self.task.width = 1920
            self.assertEqual(self.task.get_feature_by_resolution("sample"), "low")

    def test_physical_click_rechecks_hud_after_activation_before_cursor_io(self):
        self.hud.side_effect = [None, (40, 60, 40, 40)]
        self.assertFalse(self.task.click_at(50, 80, activate=True))
        self.mouse.active_and_send_mouse_delta.assert_called_once()
        self.mouse.run_at_window_pos.assert_not_called()

    def test_physical_alt_recheck_failure_still_releases_alt(self):
        self.hud.side_effect = [None, (40, 60, 40, 40)]
        self.assertFalse(self.task.click_at(50, 80, alt=True))
        self.task.send_key_down.assert_called_once_with("alt")
        self.task.send_key_up.assert_called_once_with("alt")
        self.mouse.run_at_window_pos.assert_not_called()

    def test_physical_alt_click_exception_still_releases_alt(self):
        self.mouse.run_at_window_pos.side_effect = RuntimeError("点击失败")
        with self.assertRaisesRegex(RuntimeError, "点击失败"):
            self.task.click_at(50, 80, alt=True)
        self.task.send_key_up.assert_called_once_with("alt")

    def test_physical_drag_checks_crossing_segment_not_just_endpoints(self):
        self.hud.return_value = (450, 350, 100, 100)
        self.assertFalse(self.task.smooth_drag((0.1, 0.25), (0.9, 0.75)))
        self.mouse.smooth_drag.assert_not_called()
        self.task.smooth_drag((0.1, 0.1), (0.9, 0.1), duration=0.4)
        self.mouse.smooth_drag.assert_called_once_with(7, (100, 80), (900, 80), 0.4)

    def test_native_down_click_scroll_are_blocked_inside_hud_without_ownership(self):
        self.hud.return_value = (10, 20, 40, 50)
        for button in ("left", "right", "middle"):
            self.assertFalse(self.native.mouse_down(20, 30, button))
        self.assertFalse(self.native.click(20, 30, delay=0))
        self.assertFalse(self.native.scroll(20, 30, 120))
        self.native.post.assert_not_called()
        self.assertEqual(self.native._pressed_buttons, {})

    def test_native_outside_click_scroll_and_unowned_move_still_dispatch(self):
        self.hud.return_value = (10, 20, 40, 50)
        self.assertTrue(self.native.click(100, 100, delay=0))
        self.assertTrue(self.native.scroll(100, 100, -120))
        # 未持有鼠标键时仅移动消息不检查拖动路径。
        self.assertTrue(self.native.mouse_move(20, 30))
        self.assertEqual(self.native.post.call_args_list, [
            call(0x201, 1, (100 << 16) | 100), call(0x202, 0, (100 << 16) | 100),
            call(0x20A, 0xFF880000, (100 << 16) | 100), call(0x200, 0, (30 << 16) | 20),
        ])
        self.assertEqual(self.native._pressed_buttons, {})

    def test_native_drag_crossing_hud_is_denied_and_cleanup_is_unblocked(self):
        self.assertTrue(self.native.mouse_down(0, 50))
        self.hud.return_value = (40, 40, 20, 20)
        self.assertFalse(self.native.mouse_move(100, 50))
        self.assertEqual(self.native._pressed_buttons, {"left": (0, 50)})
        self.assertEqual(self.native.post.call_count, 1)
        self.hud.reset_mock()
        self.hud.side_effect = AssertionError("释放不应查询 HUD")
        self.assertTrue(self.native.release_all())
        self.hud.assert_not_called()
        self.native.post.assert_called_with(0x202, 0, 50 << 16)
        self.assertEqual(self.native._pressed_buttons, {})

    def test_native_drag_updates_last_point_and_checks_each_next_segment(self):
        self.assertTrue(self.native.mouse_down(0, 0, "right"))
        self.assertTrue(self.native.mouse_move(0, 80))
        self.assertEqual(self.native._pressed_buttons, {"right": (0, 80)})
        self.native.post.assert_called_with(0x200, 2, 80 << 16)
        self.hud.return_value = (40, 70, 20, 20)
        self.assertFalse(self.native.mouse_move(80, 80))
        self.assertEqual(self.native._pressed_buttons, {"right": (0, 80)})
        self.hud.return_value = None
        self.native.post.return_value = False
        self.assertFalse(self.native.mouse_move(20, 80))
        self.assertEqual(self.native._pressed_buttons, {"right": (0, 80)})
        self.native.post.return_value = True
        self.assertTrue(self.native.release_all())
        self.native.post.assert_called_with(0x205, 0, 80 << 16)

    def test_native_multi_button_move_combines_mask_and_updates_all_origins(self):
        self.assertTrue(self.native.mouse_down(0, 0, "left"))
        self.assertTrue(self.native.mouse_down(0, 0, "middle"))
        self.assertTrue(self.native.mouse_move(20, 30))
        self.native.post.assert_called_with(0x200, 17, (30 << 16) | 20)
        self.assertEqual(self.native._pressed_buttons, {"left": (20, 30), "middle": (20, 30)})
        self.assertTrue(self.native.release_all())
        self.assertEqual(self.native._pressed_buttons, {})

    def test_native_up_inside_hud_is_not_blocked_and_failure_keeps_ownership(self):
        self.assertTrue(self.native.mouse_down(10, 20))
        self.hud.return_value = (0, 0, 100, 100)
        self.native.post.return_value = False
        self.assertFalse(self.native.mouse_up(10, 20))
        self.assertEqual(self.native._pressed_buttons, {"left": (10, 20)})
        self.native.post.return_value = True
        self.assertTrue(self.native.mouse_up(10, 20))
        self.assertEqual(self.native._pressed_buttons, {})

    def test_hud_helper_handles_reversed_crossing_parallel_and_boundary_paths(self):
        self.hud.return_value = (40, 40, 20, 20)
        for start, end, blocked in (
            ((50, 50), None, True), ((10, 10), None, False),
            ((0, 50), (100, 50), True), ((100, 50), (0, 50), True),
            ((0, 10), (100, 10), False), ((10, 0), (10, 100), False),
            ((0, 40), (100, 40), True), ((0, 100), (100, 0), True),
            ((0, 0), (20, 20), False),
        ):
            with self.subTest(start=start, end=end):
                self.assertEqual(hud_path_blocked(7, start, end), blocked)
        self.hud.assert_called_with(7)


class GameWaitBudgetContracts(unittest.TestCase):
    def task(self):
        from src.core.base_game_task import BaseGameTask
        task = object.__new__(BaseGameTask)
        task.enabled, task.paused = True, False
        task.exit_event = threading.Event()
        task._state_lock = threading.RLock()
        task._pause_started_at, task._paused_total = None, 0.
        task.executor = SimpleNamespace(reset_scene=Mock(), wait_scene_timeout=1.,
            wait_until_settle_time=.2, exit_event=threading.Event())
        task.log_info = Mock()
        return task

    def test_stable_condition_resets_after_false_and_returns_last_result(self):
        task, now = self.task(), [0.]
        task.active_time = lambda: now[0]
        def capture():
            now[0] += .125
        task.next_frame = capture
        result = object()
        values = iter((True, False, True, result, result))
        post = Mock()
        self.assertIs(task.wait_until(lambda: next(values), post_action=post), result)
        self.assertEqual(now[0], .625)
        post.assert_called_once_with()
        task.executor.reset_scene.assert_called_once_with()

    def test_callback_overrun_cannot_return_success_or_start_another_action(self):
        task, now = self.task(), [0.]
        task.active_time = lambda: now[0]
        task.next_frame = Mock()
        def condition():
            now[0] += 2.
            return object()
        self.assertIsNone(task.wait_until(condition, time_out=1., settle_time=0))
        task.next_frame.assert_called_once_with()
        task.next_frame.reset_mock()
        def slow_pre():
            now[0] += 2.
        self.assertIsNone(task.wait_until(Mock(), time_out=1., pre_action=slow_pre))
        task.next_frame.assert_not_called()

    def test_pause_does_not_spend_timeout_or_settle_budget(self):
        task, now = self.task(), [0.]
        def capture():
            now[0] += .125
        task.next_frame = capture
        calls = [0]
        def condition():
            calls[0] += 1
            if calls[0] == 1:
                task.pause()
                now[0] += 40.
                task.unpause()
            return True
        with patch("time.monotonic", side_effect=lambda: now[0]):
            self.assertTrue(task.wait_until(condition, time_out=.5, settle_time=.2))
            self.assertAlmostEqual(task.active_time(), .375)
        self.assertEqual(calls[0], 3)

    def test_exit_during_condition_wins_over_success(self):
        from src.core.exceptions import TaskDisabledException
        task = self.task()
        task.next_frame = Mock()
        def condition():
            task.executor.exit_event.set()
            return True
        with self.assertRaises(TaskDisabledException):
            task.wait_until(condition, settle_time=0)

    def test_framework_clicks_unpack_hits_and_reject_empty_box_keyword(self):
        from src.core.base_mixin.framework_override_mixin import FrameworkOverrideMixin
        class Sink:
            def click(self, *args, **kwargs):
                return args, kwargs
            def click_box(self, *args, **kwargs):
                return args, kwargs
        class Task(FrameworkOverrideMixin, Sink):
            pass
        task, target = Task(), object()
        hit = SimpleNamespace(box=target)
        self.assertEqual(task.click(hit), ((target,), {}))
        self.assertEqual(task.click_box([hit, target]), (([target, target],), {}))
        self.assertEqual(task.click(box=hit), ((-1,), {"box": target}))
        self.assertFalse(task.click(None))
        self.assertFalse(task.click(box=None))
        self.assertFalse(task.click_box(SimpleNamespace(box=None)))

    def test_info_is_published_to_base_state(self):
        from src.core.base_game_task import BaseGameTask
        task = object.__new__(BaseGameTask)
        task.current_user, task.info = "", {}
        task.info_set("扫描进度", "2/4")
        task.info_set("缺失", None)
        self.assertEqual(task.info, {"扫描进度": "2/4", "缺失": None})
        task.current_user = "account1234"
        task.info_set("结果", "⭐3")
        self.assertEqual(task.info["结果(1234)"], "3")

    def test_loop_keeps_time_out_keyword_and_exception_forms(self):
        for failure in (False, True, ValueError, RuntimeError("budget")):
            task, now = self.task(), [0.]
            task.active_time = lambda: now[0]
            task.exit_event.wait = lambda seconds: now.__setitem__(0, now[0] + .125)
            task.next_frame = lambda: "frame"
            loop = task.loop(time_out=.125, raise_if_time_out=failure)
            self.assertEqual(next(loop), "frame")
            if failure is False:
                with self.assertRaises(StopIteration):
                    next(loop)
            else:
                expected = TimeoutError if failure is True else (type(failure) if isinstance(failure, Exception) else failure)
                with self.assertRaises(expected) as caught:
                    next(loop)
                if isinstance(failure, Exception):
                    self.assertIs(caught.exception, failure)

    def test_white_hud_mask_keeps_brightness_saturation_and_noninvert_contract(self):
        import cv2
        import numpy as np
        from src.data.main_hud import MAIN_HUD_FEATURE, main_hud_white_mask
        self.assertEqual(MAIN_HUD_FEATURE, "char_button")
        for hsv, expected in (((0, 0, 200), 255), ((120, 50, 255), 255),
                              ((0, 0, 199), 0), ((0, 55, 255), 0), ((0, 0, 0), 0)):
            image = cv2.cvtColor(np.full((6, 6, 3), hsv, np.uint8), cv2.COLOR_HSV2BGR)
            masked = main_hud_white_mask(image)
            self.assertEqual(masked.shape, image.shape)
            self.assertTrue(np.all(masked == expected), hsv)
        image = np.full((8, 8, 3), 255, np.uint8)
        image[3, 3] = 0
        self.assertTrue(np.all(main_hud_white_mask(image)[2:6, 2:6] == 255))


if __name__ == "__main__":
    unittest.main()
