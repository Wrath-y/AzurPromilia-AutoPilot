"""启动手交接只观察假窗口，不构造真实通道。"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.map.input_timeline import ReplayDenied
from src.map.wasd_navigation import NavigationError
from src.tasks.recorded_follow import FOCUS_WAIT_SECONDS, wait_for_foreground
from tests.test_input_track_jitter_v28 import Clock


class HandoffTests(unittest.TestCase):
    def wait_for(self, *, focused, active=lambda _: True, identify=None, activate=None, revalidate=None):
        clock = Clock()
        messages = []
        def run():
            return wait_for_foreground(hwnd=71,
                identify=(lambda hwnd: {71:(71,23,1.),72:(72,24,2.)}.get(hwnd)) if identify is None
                         else lambda hwnd:identify(hwnd,clock()),
                foreground=lambda:focused(clock()), active=lambda:active(clock()),
                publish=messages.append, activate=activate, revalidate=revalidate, clock=clock, wait=clock.wait)
        return run, clock, messages

    def test_stable_focus_after_click_and_off_focus_drop_reset(self):
        run,clock,messages = self.wait_for(focused=lambda t:71 if .5 <= t < .6 or t >= 1.3 else 99)
        self.assertEqual(run(),(71,23,1.))
        self.assertGreaterEqual(clock(),1.5)
        self.assertIn('剩余 10 秒',messages[0])
        self.assertTrue(all('不会发送按键' in row for row in messages))

    def test_auto_activation_once_then_stable_no_manual_prompt(self):
        selected = 99
        def activate(hwnd):
            nonlocal selected
            selected = hwnd
        request = Mock(side_effect=activate)
        run,clock,messages = self.wait_for(focused=lambda _:selected,activate=request)
        self.assertEqual(run(),(71,23,1.))
        self.assertGreaterEqual(clock(),.20)
        request.assert_called_once_with(71)
        self.assertFalse(any('请切回游戏' in row for row in messages))

    def test_auto_refusal_gives_manual_window_without_retry(self):
        request = Mock()
        run,clock,messages = self.wait_for(focused=lambda t:71 if t>=1 else 99,activate=request)
        self.assertEqual(run(),(71,23,1.))
        self.assertGreaterEqual(clock(),1.2)
        request.assert_called_once_with(71)
        self.assertIn('尝试自动切回',messages[0])
        self.assertTrue(any('剩余 10 秒' in row for row in messages))

    def test_focus_loss_during_revalidation_can_recover_without_second_activation(self):
        focused = 99
        calls = 0
        def activate(hwnd):
            nonlocal focused
            focused = hwnd
        def revalidate():
            nonlocal focused, calls
            calls += 1
            if calls == 1:
                focused = 99
        request = Mock(side_effect=activate)
        run,_,messages = self.wait_for(focused=lambda t:71 if t>=.85 else focused,
                                     activate=request,revalidate=revalidate)
        self.assertEqual(run(),(71,23,1.))
        self.assertEqual(calls,2)
        request.assert_called_once_with(71)
        self.assertTrue(any('请切回游戏' in text for text in messages))

    def test_already_focused_cancelled_and_wrong_target_skip_activation(self):
        for foreground,active,reason in ((71,True,None),(99,False,'取消或暂停'),(72,True,'另一个游戏窗口')):
            with self.subTest(foreground=foreground,active=active):
                request = Mock()
                run,_,_=self.wait_for(focused=lambda _:foreground,active=lambda _:active,activate=request)
                if reason:
                    with self.assertRaisesRegex(ReplayDenied,reason):run()
                else:
                    self.assertEqual(run(),(71,23,1.))
                request.assert_not_called()

    def test_shared_single_attempt_skips_ordinary_activation_ladder(self):
        from src.interaction import foreground
        first = Mock(return_value=False)
        request = Mock()
        with (patch.object(foreground,'is_foreground',first),
              patch.object(foreground,'request_foreground_once',request),
              patch.object(foreground.win32api,'keybd_event',side_effect=AssertionError('不注入 ALT'))):
            callback = Mock()
            self.assertFalse(foreground.force_foreground(71,single_attempt=True,bring_to_front=callback))
            callback.assert_not_called()
        request.assert_called_once_with(71)

    def test_timeout_cancel_and_wrong_instance_do_not_admit(self):
        for focused,active,reason in ((lambda _:99,lambda _:True,'等待超时'),
                                      (lambda t:71 if t>=.2 else 99,lambda t:t<.25,'取消或暂停'),
                                      (lambda t:72 if t>=.2 else 99,lambda _:True,'另一个游戏窗口')):
            with self.subTest(reason=reason):
                run,clock,_=self.wait_for(focused=focused,active=active)
                with self.assertRaisesRegex(ReplayDenied,reason):run()
                self.assertLessEqual(clock(),FOCUS_WAIT_SECONDS)

    def test_pid_or_create_time_change_invalidates_same_handle(self):
        for new in ((71,24,1.),(71,23,2.),None):
            with self.subTest(new=new):
                run,_,_=self.wait_for(focused=lambda _:99,
                    identify=lambda hwnd,t: ((71,23,1.) if t<.2 else new) if hwnd==71 else None)
                with self.assertRaisesRegex(ReplayDenied,'窗口已变化'):run()

    def test_post_handoff_focus_or_device_loss_never_refocuses(self):
        from src.tasks.onetime import special_kibo_scan_task as patrol
        for focus,hwnd in ((False,71),(True,72)):
            with self.subTest(focus=focus,hwnd=hwnd):
                task=SimpleNamespace(_recorded_follow_window=(71,23,1.),
                    executor=SimpleNamespace(interaction=SimpleNamespace(hwnd=hwnd)),_force_foreground=Mock())
                with patch.object(patrol,'game_input_allowed',return_value=focus):
                    with self.assertRaisesRegex(NavigationError,'不会抢回焦点'):
                        patrol.SpecialKiboScanTask._first_check_input(task,'测试')
                task._force_foreground.assert_not_called()

    def test_task_handoff_rechecks_saved_route_without_opening_channels(self):
        from src.tasks.onetime import special_kibo_scan_task as patrol
        import threading

        class Executor:
            paused = False
            exit_event = threading.Event()

            @property
            def interaction(self):
                raise AssertionError('等待前不得构造键鼠')

        task = SimpleNamespace(executor=Executor(),enabled=True,paused=False,_paused_total=0.,
            _interaction=None,_capture=None,info_set=Mock(),validate_patrol_resolution=Mock(return_value={'hwnd':71}),
            _recorded_follow_source=Mock(return_value=('saved route','compiled plan')))
        pin = (71,23,1.)
        request = {'route_id':'r'}
        def wait(**kw):
            self.assertTrue(kw['active']())
            self.assertTrue(task._patrol_no_refocus)
            self.assertIsNone(task._interaction)
            kw['activate'](pin[0])
            kw['revalidate']()
            return pin
        with (patch('src.tasks.recorded_follow.wait_for_foreground',side_effect=wait),
              patch('src.interaction.foreground.force_foreground',return_value=True) as shared_switch,
              patch.object(patrol,'game_input_allowed',return_value=True),
              patch('skibo.gates.game_gate',return_value={'resolution_ok':True})):
            self.assertEqual(patrol.SpecialKiboScanTask._recorded_follow_handoff(task,request),
                             ('saved route','compiled plan'))
            self.assertEqual(task._recorded_follow_window,pin)
            self.assertEqual(task._recorded_follow_source.call_count,2)
            shared_switch.assert_called_once_with(pin[0], single_attempt=True)
        self.assertIn('已确认游戏在前台',task.info_set.call_args.args[1])

    def test_guarded_capture_cannot_find_another_window(self):
        from src.core import capture
        gate=Mock(return_value=False)
        source=capture.ScreenCapture(71,backend='bitblt',target_guard=gate)
        with patch.object(capture,'find_game_hwnd',side_effect=AssertionError('不可重新选窗')):
            self.assertEqual(source.ensure_hwnd(),0)
            gate.return_value=True
            self.assertEqual(source.ensure_hwnd(),71)
