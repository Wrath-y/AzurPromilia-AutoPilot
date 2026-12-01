"""后台输入离线契约：全部 API、HUD、等待均为 Mock，不调用真实 OS/输入。"""
import dataclasses
import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

# 导入阶段也不能通过 NativeInteraction 间接构造键鼠控制器。
_BLOCKED_IMPORTS = {name: None for name in (
    "pynput", "pynput.keyboard", "pynput.mouse", "win32api", "win32gui",
    "win32process", "psutil", "src.core.interaction", "src.interaction.mouse",
)}
with patch.dict(sys.modules, _BLOCKED_IMPORTS):
    from src.interaction import background


class BackgroundInputTests(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(
            exists=True, visible=True, minimized=False, pid=21,
            window_class="UnityWndClass", process_name="AzurPromilia.exe", created=100.,
            foreground=999, allowed=True, rect=(0, 0, 1920, 1080), origin=(-1600, 60),
        )
        self.events = []
        self.scans = {
            0x57: 0x11, 0x41: 0x1E, 0x53: 0x1F, 0x44: 0x20,
            0x4D: 0x32, 0x54: 0x14, 0x1B: 0x01, 0x20: 0x39,
            0xA0: 0x2A, 0xA1: 0x36, 0xA2: 0x1D, 0xA3: 0xE01D,
            0x25: 0xE04B, 0x26: 0xE048, 0x27: 0xE04D, 0x28: 0xE050,
            0x21: 0xE049, 0x22: 0xE051,
        }
        self.api = Mock(spec=[
            "IsWindow", "IsWindowVisible", "IsIconic", "GetWindowThreadProcessId",
            "GetClassName", "GetProcessIdentity", "GetForegroundWindow",
            "GetClientRect", "ClientToScreen", "MapVirtualKey", "PostMessage",
        ])
        self.api.IsWindow.side_effect = lambda hwnd: self.state.exists
        self.api.IsWindowVisible.side_effect = lambda hwnd: self.state.visible
        self.api.IsIconic.side_effect = lambda hwnd: self.state.minimized
        self.api.GetWindowThreadProcessId.side_effect = lambda hwnd: (3, self.state.pid)
        self.api.GetClassName.side_effect = lambda hwnd: self.state.window_class
        self.api.GetProcessIdentity.side_effect = lambda pid: (self.state.process_name, self.state.created)
        self.api.GetForegroundWindow.side_effect = lambda: self.state.foreground
        self.api.GetClientRect.side_effect = lambda hwnd: self.state.rect
        self.api.ClientToScreen.side_effect = lambda hwnd, point: (
            self.state.origin[0] + point[0], self.state.origin[1] + point[1])
        self.api.MapVirtualKey.side_effect = lambda vk, mode: self.scans.get(vk, 0x30)
        self.api.PostMessage.side_effect = self.record_post
        self.allowed = Mock(side_effect=lambda: self.state.allowed)
        self.hud = Mock(return_value=None)
        self.channel = self.make_channel()
        # 禁止测试等待实际时间；异常路径也通过该 Mock 模拟。
        sleeper = patch.object(background.time, "sleep")
        self.sleep = sleeper.start()
        self.addCleanup(sleeper.stop)

    def make_channel(self, **kwargs):
        return background.BackgroundInteraction(7, self.allowed, self.api,
                                                hud_avoid=kwargs.get("hud_avoid", self.hud))

    def record_post(self, hwnd, msg, wparam, lparam):
        self.events.append((hwnd, msg, wparam, lparam))
        # pywin32 的成功返回 None，也必须视为成功。
        return None

    def assert_empty(self):
        stats = self.channel.stats()
        self.assertEqual(stats["owned_keys"], {})
        self.assertEqual(stats["owned_buttons"], {})
        self.assertEqual(stats["residual_keys"], {})
        self.assertEqual(stats["residual_buttons"], {})

    def test_import_has_no_native_input_dependency_or_controller(self):
        name = "_background_import_contract"
        spec = importlib.util.spec_from_file_location(name, background.__file__)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {**_BLOCKED_IMPORTS, name: module}):
            spec.loader.exec_module(module)
            self.assertEqual(module.BackgroundInteraction.support, "unverified_game_consumption")
        self.assertFalse(hasattr(self.channel, "keyboard"))
        self.assertEqual(self.channel.__class__.__bases__, (object,))

    def test_native_wrapper_uses_physical_thread_context_and_restores_on_failure(self):
        wrapper = object.__new__(background._Win32Api)
        wrapper._gui = self.api
        wrapper._dpi_context = Mock(side_effect=[123, 456, 123, 456, 123, 456])
        self.assertEqual(wrapper.GetClientRect(7), (0, 0, 1920, 1080))
        self.assertEqual(wrapper.ClientToScreen(7, (20, 30)), (-1580, 90))
        self.api.GetClientRect.side_effect = OSError("几何查询失败")
        with self.assertRaises(OSError):
            wrapper.GetClientRect(7)
        self.assertEqual(wrapper._dpi_context.call_args_list,
                         [call(-4), call(123), call(-4), call(123), call(-4), call(123)])
        wrapper._dpi_context = Mock(return_value=0)
        self.api.GetClientRect.reset_mock()
        with self.assertRaisesRegex(OSError, "物理像素"):
            wrapper.GetClientRect(7)
        self.api.GetClientRect.assert_not_called()

    def test_default_constructor_checks_identity_without_post_or_lifecycle(self):
        self.allowed.reset_mock()
        self.api.reset_mock()
        with patch.object(background, "_Win32Api", return_value=self.api) as factory:
            channel = background.BackgroundInteraction(7, self.allowed)
        factory.assert_called_once_with()
        self.api.IsWindow.assert_called_once_with(7)
        self.api.IsWindowVisible.assert_called_once_with(7)
        self.api.IsIconic.assert_called_once_with(7)
        self.api.GetWindowThreadProcessId.assert_called_once_with(7)
        self.api.GetClassName.assert_called_once_with(7)
        self.api.GetProcessIdentity.assert_called_once_with(21)
        self.api.GetClientRect.assert_called_once_with(7)
        self.assertEqual(channel.status()["client_size"], (1920, 1080))
        self.api.PostMessage.assert_not_called()
        self.allowed.assert_not_called()
        self.assertEqual((channel.hwnd, channel.hwnd_window.hwnd, channel.pid), (7, 7, 21))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            channel.hwnd_window.hwnd = 8
        with self.assertRaises(AttributeError):
            channel.hwnd = 8

    def test_constructor_rejects_invalid_or_invisible_or_non_game_target(self):
        cases = (
            ("exists", False), ("visible", False), ("minimized", True),
            ("pid", 0), ("window_class", "OtherClass"),
            ("process_name", "OtherApp.exe"), ("created", 0.),
        )
        for name, value in cases:
            with self.subTest(name=name):
                old = getattr(self.state, name)
                setattr(self.state, name, value)
                with self.assertRaises(ValueError):
                    self.make_channel()
                setattr(self.state, name, old)
        self.api.PostMessage.assert_not_called()
        for hwnd in (0, -1, True, 7.5):
            with self.subTest(hwnd=hwnd), self.assertRaises((TypeError, ValueError)):
                background.BackgroundInteraction(hwnd, self.allowed, self.api)
        with self.assertRaises(ValueError):
            background.BackgroundInteraction(7, None, self.api)

    def test_constructor_rejects_every_size_except_physical_1920_by_1080(self):
        for rect in ((0, 0, 1280, 720), (0, 0, 2560, 1440), (0, 0, 1919, 1080),
                     (0, 0, 1920, 1079), (0, 0, 0, 0), (1, 0, 1921, 1080)):
            with self.subTest(rect=rect):
                self.state.rect = rect
                with self.assertRaisesRegex(ValueError, "1920×1080"):
                    self.make_channel()
        self.api.PostMessage.assert_not_called()

    def test_unfocused_keys_use_only_bound_window_messages_and_correct_bits(self):
        self.assertFalse(self.channel.in_foreground())
        self.api.GetForegroundWindow.reset_mock()
        self.assertTrue(self.channel.send_key_down("W", activate=True))
        self.assertTrue(self.channel.send_key_down("w", activate=False))
        self.assertEqual(self.channel.stats()["owned_keys"], {"w": 2})
        self.assertTrue(self.channel.send_key_up("W"))
        self.assertTrue(self.channel.release_all())
        self.assertTrue(self.channel.send_key_up("w"))  # 未拥有时不产生额外消息。
        self.assertEqual(self.events, [
            (7, 0x0100, 0x57, 0x00110001),
            (7, 0x0100, 0x57, 0x40110001),
            (7, 0x0101, 0x57, 0xC0110001),
            (7, 0x0101, 0x57, 0xC0110001),
        ])
        self.api.MapVirtualKey.assert_called_once_with(0x57, 4)
        self.api.GetForegroundWindow.assert_not_called()
        self.assert_empty()
        self.assertEqual(self.channel.status()["support"], "unverified_game_consumption")
        self.assertEqual(self.channel.status()["last_result"], "message_queued")
        self.assertEqual(self.channel.status()["queued_messages"], 4)

    def test_string_aliases_share_ownership_and_extended_scancodes(self):
        for down, up, vk, scan, extended in (
            ("escape", "esc", 0x1B, 0x01, False),
            ("shift", "shift_l", 0x10, 0x2A, False),
            ("ctrl_r", "rctrl", 0x11, 0x1D, True),
            ("LEFT", "left", 0x25, 0x4B, True),
            ("page_up", "pageup", 0x21, 0x49, True),
            (" ", "space", 0x20, 0x39, False),
        ):
            with self.subTest(key=down):
                self.assertTrue(self.channel.send_key_down(down))
                self.assertTrue(self.channel.send_key_up(up))
                bits = 1 | (scan << 16) | (int(extended) << 24)
                self.assertEqual(self.events[-2:], [(7, 0x100, vk, bits), (7, 0x101, vk, bits | 0xC0000000)])
                self.assert_empty()

    def test_unsupported_keys_and_bad_mapping_do_not_gain_ownership(self):
        for key in ("", "你好", "alt", "win", "ctrl+w", "WA", "f13", 87, None, object()):
            with self.subTest(key=key):
                self.assertFalse(self.channel.send_key_down(key))
                self.assertFalse(self.channel.send_key_up(key))
        self.api.MapVirtualKey.assert_not_called()
        for scan in (0, 0xE11D, -1, 0x10000):
            self.api.MapVirtualKey.side_effect = None
            self.api.MapVirtualKey.return_value = scan
            self.assertFalse(self.channel.send_key_down("w"))
        self.assertEqual(self.events, [])
        self.assert_empty()

    def test_lifecycle_failure_denies_all_new_input_and_does_not_activate(self):
        self.state.allowed = False
        for action in (
            lambda: self.channel.send_key_down("w"), lambda: self.channel.key_press("w"),
            lambda: self.channel.mouse_move(10, 20), lambda: self.channel.mouse_down(10, 20),
            lambda: self.channel.click(10, 20), lambda: self.channel.scroll(10, 20, 120),
        ):
            self.assertFalse(action())
        self.assertIsNone(self.channel.park_map_cursor(7, (1080, 1920, 3), lambda: True))
        self.allowed.side_effect = RuntimeError("生命周期不可读")
        self.assertFalse(self.channel.send_key_down("w"))
        self.assertFalse(self.channel.activate())
        self.assertFalse(self.channel.send_relative_mouse(20, -10))
        self.assertEqual(self.channel.stats()["last_error"], "relative_mouse_unsupported")
        self.assertEqual(self.events, [])
        self.assert_empty()

    def test_each_action_rechecks_visibility_minimize_pid_and_identity(self):
        cases = (
            ("exists", False), ("visible", False), ("minimized", True),
            ("pid", 22), ("window_class", "OtherClass"),
            ("process_name", "OtherApp.exe"), ("created", 101.),
        )
        for name, value in cases:
            with self.subTest(name=name):
                old = getattr(self.state, name)
                channel = self.make_channel()
                setattr(self.state, name, value)
                self.assertFalse(channel.send_key_down("w"))
                self.assertFalse(channel.mouse_down(10, 20))
                self.assertFalse(channel.mouse_move(10, 20))
                self.assertFalse(channel.scroll(10, 20, 120))
                setattr(self.state, name, old)
        self.assertEqual(self.events, [])

    def test_cancel_releases_only_owned_keys_and_buttons_without_allowed(self):
        self.assertTrue(self.channel.send_key_down("w"))
        self.assertTrue(self.channel.send_key_down("w"))
        self.assertTrue(self.channel.send_key_down("shift"))
        self.assertTrue(self.channel.mouse_down(10, 20, "middle"))
        self.state.allowed = False
        self.allowed.reset_mock()
        self.allowed.side_effect = AssertionError("清理不得检查生命周期")
        self.assertTrue(self.channel.release_all())
        self.allowed.assert_not_called()
        self.assertEqual([entry[1] for entry in self.events[4:]], [0x101, 0x101, 0x101, 0x208])
        self.assertTrue(all(entry[0] == 7 for entry in self.events))
        count = len(self.events)
        self.assertTrue(self.channel.release_all())
        self.assertTrue(self.channel.mouse_up(10, 20))
        self.assertEqual(len(self.events), count)
        self.assert_empty()

    def test_pid_reuse_never_releases_into_another_app_and_remains_invalidated(self):
        self.assertTrue(self.channel.send_key_down("w"))
        self.assertTrue(self.channel.mouse_down(10, 20))
        self.state.pid = 99
        self.assertFalse(self.channel.release_all())
        self.assertEqual(len(self.events), 2)
        status = self.channel.status()
        self.assertEqual(status["pid"], 21)
        self.assertEqual(status["residual_keys"], {"w": 1})
        self.assertEqual(status["residual_buttons"], {"left": (10, 20)})
        self.assertTrue(status["invalidated"])
        self.state.pid = 21
        self.assertFalse(self.channel.release_all())
        self.assertFalse(self.channel.send_key_down("s"))
        self.assertEqual(len(self.events), 2)
        self.assertEqual(self.channel.hwnd, 7)

    def test_same_pid_new_process_creation_time_rejects_cleanup(self):
        self.assertTrue(self.channel.send_key_down("w"))
        self.state.created += 1
        self.assertFalse(self.channel.release_all())
        self.assertEqual(len(self.events), 1)
        self.assertEqual(self.channel.stats()["residual_keys"], {"w": 1})

    def test_minimized_or_hidden_still_releases_owned_input_with_identity_guard(self):
        for attribute in ("minimized", "visible"):
            with self.subTest(attribute=attribute):
                self.assertTrue(self.channel.send_key_down("w"))
                self.assertTrue(self.channel.mouse_down(10, 20))
                setattr(self.state, attribute, attribute == "minimized")
                self.state.rect = (0, 0, 0, 0)
                self.state.allowed = False
                count = len(self.events)
                self.assertFalse(self.channel.send_key_down("s"))
                self.assertFalse(self.channel.mouse_down(10, 20, "right"))
                self.assertTrue(self.channel.release_all())
                self.assertEqual([event[1] for event in self.events[count:]], [0x101, 0x202])
                self.assert_empty()
                setattr(self.state, attribute, attribute != "minimized")
                self.state.rect = (0, 0, 1920, 1080)
                self.state.allowed = True

    def test_can_input_is_readonly_and_checks_lifecycle_identity_visibility_and_size(self):
        self.assertTrue(self.channel.can_input())
        for name, value in (("allowed", False), ("visible", False), ("minimized", True)):
            with self.subTest(name=name):
                previous = getattr(self.state, name)
                setattr(self.state, name, value)
                self.assertFalse(self.channel.can_input())
                setattr(self.state, name, previous)
                self.assertTrue(self.channel.can_input())
        for rect in ((0, 0, 0, 1080), (0, 0, 1920, 0), (1, 0, 1921, 1080),
                     (0, 0, 1280, 720), (0, 0, 2560, 1440)):
            with self.subTest(rect=rect):
                channel = self.make_channel()
                self.state.rect = rect
                self.assertFalse(channel.can_input())
                self.assertTrue(channel.status()["geometry_invalidated"])
                self.assertEqual(channel.status()["client_size"], (1920, 1080))
                self.state.rect = (0, 0, 1920, 1080)
                self.assertFalse(channel.can_input(), "尺寸恢复也不能复活旧会话")
        self.state.pid = 99
        self.assertFalse(self.channel.can_input())
        self.assertTrue(self.channel.stats()["identity_invalidated"])
        self.assertEqual(self.events, [])
        self.api.GetForegroundWindow.assert_not_called()
        self.assert_empty()

    def test_can_input_rechecks_identity_after_reading_geometry(self):
        def rect(_):
            self.state.pid = 99
            return self.state.rect
        self.api.GetClientRect.side_effect = rect
        self.assertFalse(self.channel.can_input())
        self.assertEqual(self.events, [])

    def test_failed_posts_keep_only_successful_ownership_and_retry_cleanly(self):
        for failure in (False, 0, OSError("提交失败")):
            with self.subTest(failure=failure):
                self.api.PostMessage.side_effect = failure if isinstance(failure, Exception) else None
                self.api.PostMessage.return_value = failure
                self.assertFalse(self.channel.send_key_down("w"))
                self.assertFalse(self.channel.mouse_down(10, 20))
                self.assert_empty()
        self.api.PostMessage.side_effect = self.record_post
        self.assertTrue(self.channel.send_key_down("w"))
        self.assertTrue(self.channel.mouse_down(10, 20))
        self.api.PostMessage.side_effect = OSError("松键失败")
        self.assertFalse(self.channel.release_all())
        self.assertEqual(self.channel.stats()["owned_keys"], {"w": 1})
        self.assertEqual(self.channel.stats()["residual_buttons"], {"left": (10, 20)})
        self.api.PostMessage.side_effect = self.record_post
        self.assertTrue(self.channel.release_all())
        self.assert_empty()

    def test_click_and_key_press_cleanup_when_wait_is_cancelled_or_raises(self):
        def cancel(_):
            self.state.allowed = False
            raise RuntimeError("已取消")
        self.sleep.side_effect = cancel
        for action in (lambda: self.channel.click(10, 20), lambda: self.channel.key_press("w")):
            self.state.allowed = True
            with self.assertRaisesRegex(RuntimeError, "已取消"):
                action()
            self.assert_empty()
        self.assertEqual([entry[1] for entry in self.events], [0x201, 0x202, 0x100, 0x101])

    def test_click_has_no_global_cursor_or_focus_io_and_reports_failed_up(self):
        self.assertTrue(self.channel.click(10, 20))
        self.assertEqual(self.events, [(7, 0x201, 1, 0x0014000A), (7, 0x202, 0, 0x0014000A)])
        self.api.GetForegroundWindow.assert_not_called()
        self.api.ClientToScreen.assert_not_called()
        # spec 没有全局光标/激活 API；若实现调用便无法通过测试。
        self.assert_empty()
        def stop_up(_):
            self.api.PostMessage.side_effect = OSError("up 失败")
        self.sleep.side_effect = stop_up
        self.assertFalse(self.channel.click(10, 20))
        self.assertEqual(self.channel.stats()["residual_buttons"], {"left": (10, 20)})
        self.api.PostMessage.side_effect = self.record_post
        self.assertTrue(self.channel.release_all())
        self.assert_empty()

    def test_client_bounds_reject_negative_fractional_or_overflow_without_guessing(self):
        for x, y in ((-1, 10), (10, -1), (1920, 10), (10, 1080), (1.5, 20), (True, 20), (32768, 1)):
            with self.subTest(point=(x, y)):
                self.assertFalse(self.channel.mouse_move(x, y))
                self.assertFalse(self.channel.mouse_down(x, y))
                self.assertFalse(self.channel.scroll(x, y, 120))
        self.assertEqual(self.events, [])
        self.assertTrue(self.channel.mouse_move(1919, 1079))
        self.state.rect = (0, 0, 0, 0)
        self.assertFalse(self.channel.mouse_move(1, 1))
        self.assert_empty()

    def test_wheel_converts_client_to_signed_screen_coordinates_and_preserves_mask(self):
        self.assertTrue(self.channel.send_key_down("ctrl"))
        self.assertTrue(self.channel.mouse_down(10, 20, "right"))
        self.assertTrue(self.channel.scroll(20, 30, -120))
        self.api.ClientToScreen.assert_called_once_with(7, (20, 30))
        self.assertEqual(self.events[-1], (7, 0x20A, 0xFF88000A, (90 << 16) | ((-1580) & 0xFFFF)))
        self.state.origin = (40000, 0)
        count = len(self.events)
        self.assertFalse(self.channel.scroll(20, 30, 120))
        self.assertFalse(self.channel.scroll(20, 30, 32768))
        self.assertEqual(len(self.events), count)
        self.assertTrue(self.channel.release_all())
        self.assert_empty()

    def test_button_masks_drag_and_duplicate_down_preserve_single_ownership(self):
        self.assertTrue(self.channel.mouse_down(10, 20, "right"))
        self.assertFalse(self.channel.mouse_down(10, 20, "right"))
        self.assertTrue(self.channel.mouse_down(10, 20, "left"))
        self.assertTrue(self.channel.mouse_move(30, 40))
        self.assertEqual(self.events[-1], (7, 0x200, 3, (40 << 16) | 30))
        self.assertTrue(self.channel.mouse_up(30, 40, "right"))
        self.assertEqual(self.events[-1][2], 1)
        self.assertTrue(self.channel.release_all())
        self.assertEqual(self.events[-1], (7, 0x202, 0, (40 << 16) | 30))
        self.assert_empty()
        with self.assertRaises(ValueError):
            self.channel.mouse_down(10, 20, "unknown")

    def test_hud_rect_blocks_down_click_and_wheel_but_not_cleanup(self):
        self.hud.return_value = (10, 20, 100, 50)
        for point in ((10, 20), (109, 69)):
            self.assertFalse(self.channel.mouse_down(*point))
            self.assertFalse(self.channel.click(*point))
            self.assertFalse(self.channel.scroll(*point, 120))
        self.assertEqual(self.events, [])
        self.assertTrue(self.channel.mouse_down(110, 70))
        self.hud.side_effect = OSError("HUD 状态不可读")
        self.assertFalse(self.channel.scroll(110, 70, 120))
        self.assertFalse(self.channel.mouse_down(110, 70, "right"))
        self.assertTrue(self.channel.release_all())
        self.assert_empty()
        self.hud.assert_called_with(7)

    def test_default_hud_reader_is_lazy_and_uses_bound_hwnd(self):
        reader = Mock(return_value=(10, 20, 100, 50))
        with patch.dict(sys.modules, {"skibo.patrol_hud": SimpleNamespace(active_client_rect=reader)}):
            channel = background.BackgroundInteraction(7, self.allowed, self.api)
            reader.assert_not_called()
            self.assertFalse(channel.mouse_down(10, 20))
            self.assertFalse(channel.scroll(10, 20, 120))
        self.assertEqual(reader.call_args_list, [call(7), call(7)])
        self.assertEqual(self.events, [])

    def test_park_queues_virtual_client_point_only_with_exact_physical_frame(self):
        allowed = Mock(return_value=True)
        self.assertEqual(self.channel.park_map_cursor(7, (1080, 1920, 3), allowed), (None, (40, 540)))
        self.assertEqual(self.events[-1], (7, 0x200, 0, (540 << 16) | 40))
        self.assertTrue(self.channel.mouse_move(10, 20))
        self.assertEqual(self.channel.park_map_cursor(7, (1080, 1920), allowed), ((10, 20), (40, 540)))
        count = len(self.events)
        for hwnd, shape in ((8, (1080, 1920)), (7, (720, 1280)), (7, (1080,)), (7, (1080, 1920.5))):
            self.assertIsNone(self.channel.park_map_cursor(hwnd, shape, allowed))
        self.state.rect = (0, 0, 40, 1080)
        self.assertIsNone(self.channel.park_map_cursor(7, (1080, 40), allowed))
        allowed.return_value = False
        self.assertIsNone(self.channel.park_map_cursor(7, (1080, 1920), allowed))
        self.assertEqual(len(self.events), count)
        self.api.GetForegroundWindow.assert_not_called()
        self.api.ClientToScreen.assert_not_called()
        self.assertEqual(self.channel.status()["virtual_cursor"], (40, 540))

    def test_invalid_wheel_delta_never_bypasses_screen_conversion(self):
        for delta in (None, True, 1.5, "120", 32768, -32769):
            with self.subTest(delta=delta):
                self.assertFalse(self.channel.scroll(20, 30, delta))
        self.assertEqual(self.events, [])
        self.api.ClientToScreen.assert_not_called()

    def test_park_rechecks_extra_permission_after_geometry_read(self):
        permission = Mock(side_effect=[True, False])
        self.assertIsNone(self.channel.park_map_cursor(7, (1080, 1920), permission))
        self.assertEqual(permission.call_count, 2)
        self.assertEqual(self.events, [])
        self.assertEqual(self.channel.stats()["last_error"], "park_not_allowed")

    def test_final_identity_guard_catches_target_changes_during_geometry(self):
        def rect(_):
            self.state.pid = 99
            return self.state.rect
        self.api.GetClientRect.side_effect = rect
        self.assertFalse(self.channel.mouse_down(10, 20))
        self.assertEqual(self.events, [])
        self.assert_empty()

    def test_resize_before_each_new_input_is_denied_without_preflight(self):
        actions = (
            lambda channel: channel.click(10, 20),
            lambda channel: channel.send_key_down("w"),
            lambda channel: channel.mouse_down(10, 20),
            lambda channel: channel.mouse_move(10, 20),
            lambda channel: channel.scroll(10, 20, 120),
        )
        for action in actions:
            channel = self.make_channel()
            self.state.rect = (0, 0, 1280, 720)
            self.assertFalse(action(channel))
            self.assertTrue(channel.stats()["geometry_invalidated"])
            self.assertFalse(channel.stats()["identity_invalidated"])
            self.state.rect = (0, 0, 1920, 1080)
            self.assertFalse(action(channel), "恢复尺寸不能自动继续")
        self.assertEqual(self.events, [])

    def test_resize_mid_drag_denies_move_but_owned_mouse_up_uses_frozen_coordinates(self):
        self.assertTrue(self.channel.mouse_down(1800, 1000))
        self.assertTrue(self.channel.mouse_move(1810, 1010))
        self.state.rect = (0, 0, 1280, 720)
        count = len(self.events)
        self.assertFalse(self.channel.mouse_move(1820, 1020))
        self.assertEqual(len(self.events), count)
        self.assertTrue(self.channel.stats()["invalidated"])
        self.api.GetClientRect.side_effect = AssertionError("清理不应查询当前几何")
        self.assertTrue(self.channel.release_all())
        self.assertEqual(self.events[-1], (7, 0x202, 0, (1010 << 16) | 1810))
        self.assert_empty()

    def test_resize_during_click_wait_still_queues_paired_up(self):
        def resize(_):
            self.state.rect = (0, 0, 1280, 720)
            self.assertFalse(self.channel.can_input())
        self.sleep.side_effect = resize
        self.assertTrue(self.channel.click(1800, 1000))
        self.assertEqual([event[1] for event in self.events], [0x201, 0x202])
        self.assertTrue(self.channel.stats()["geometry_invalidated"])
        self.assert_empty()

    def test_resize_does_not_block_owned_keys_cleanup_and_pid_change_still_does(self):
        self.assertTrue(self.channel.send_key_down("w"))
        self.assertTrue(self.channel.send_key_down("w"))
        self.assertTrue(self.channel.mouse_down(10, 20))
        self.state.rect = (0, 0, 2560, 1440)
        self.assertFalse(self.channel.can_input())
        self.state.allowed = False
        self.api.GetClientRect.side_effect = AssertionError("清理不应查询当前几何")
        self.assertTrue(self.channel.send_key_up("w"))
        self.state.pid = 99
        count = len(self.events)
        self.assertFalse(self.channel.release_all())
        self.assertEqual(len(self.events), count)
        self.assertTrue(self.channel.stats()["identity_invalidated"])
        self.assertEqual(self.channel.stats()["residual_keys"], {"w": 1})
        self.assertEqual(self.channel.stats()["residual_buttons"], {"left": (10, 20)})

    def test_resize_cleanup_releases_all_keys_after_cancel_without_geometry_query(self):
        self.assertTrue(self.channel.send_key_down("w"))
        self.assertTrue(self.channel.send_key_down("shift"))
        self.state.rect = (0, 0, 1280, 720)
        self.assertFalse(self.channel.send_key_down("s"))
        self.state.allowed = False
        self.api.GetClientRect.side_effect = AssertionError("清理不应查询当前几何")
        self.assertTrue(self.channel.release_all())
        self.assertEqual([event[1] for event in self.events], [0x100, 0x100, 0x101, 0x101])
        self.assert_empty()

    def test_resize_after_wheel_coordinate_conversion_is_caught_before_post(self):
        def screen_point(hwnd, point):
            self.state.rect = (0, 0, 2560, 1440)
            return (100, 100)
        self.api.ClientToScreen.side_effect = screen_point
        self.assertFalse(self.channel.scroll(10, 20, 120))
        self.assertTrue(self.channel.stats()["geometry_invalidated"])
        self.assertEqual(self.events, [])

    def test_screen_position_changes_are_allowed_when_client_size_is_unchanged(self):
        self.state.origin = (200, -500)
        self.assertTrue(self.channel.can_input())
        self.assertTrue(self.channel.click(10, 20, delay=0))
        self.assertTrue(self.channel.scroll(10, 20, 120))
        self.assertEqual(self.events[-1], (7, 0x20A, 120 << 16, ((-480 & 0xFFFF) << 16) | 210))
        self.assertFalse(self.channel.stats()["invalidated"])
        self.assertEqual(self.channel.stats()["client_size"], (1920, 1080))
        self.assert_empty()

    def test_status_is_independent_and_input_lock_can_reenter_for_release(self):
        self.assertTrue(self.channel.send_key_down("w"))
        snapshot = self.channel.status()
        snapshot["owned_keys"].clear()
        self.assertEqual(self.channel.stats()["owned_keys"], {"w": 1})
        self.assertTrue(self.channel._input_lock.acquire(blocking=False))
        try:
            self.assertTrue(self.channel.release_all())
        finally:
            self.channel._input_lock.release()
        self.assert_empty()


if __name__ == "__main__":
    unittest.main()
