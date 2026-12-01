"""G9原生握手逻辑：假窗口、假运行时，不导入桌面入口或启动GUI。"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from skibo.desktop_close import CANCEL, CHECK, COMMIT, DesktopCloseGuard


class NativeClosing(unittest.TestCase):
    def fixture(self, decision=True, committed=True, loaded=True):
        jobs = []

        def evaluate(script):
            if script == CHECK:
                return decision
            if script == COMMIT:
                return committed
            return None

        window = SimpleNamespace(
            events=SimpleNamespace(loaded=SimpleNamespace(is_set=lambda: loaded)),
            evaluate_js=Mock(side_effect=evaluate),
            create_confirmation_dialog=Mock(return_value=True),
            destroy=Mock())
        runtime = SimpleNamespace(
            stop=Mock(), simulate=True,
            snapshot=Mock(return_value={'enabled': False, 'running': False, 'paused': False}))
        guard = DesktopCloseGuard(window, runtime, spawn=jobs.append)
        return guard, window, runtime, jobs

    def test_first_request_cancels_native_event_and_is_nonblocking(self):
        guard, window, runtime, jobs = self.fixture()
        self.assertFalse(guard())
        self.assertTrue(guard.pending)
        window.evaluate_js.assert_not_called()
        self.assertFalse(guard())
        self.assertEqual(len(jobs), 1)
        jobs.pop()()
        runtime.stop.assert_called_once_with()
        window.destroy.assert_called_once_with()
        self.assertTrue(guard())
        self.assertFalse(guard.pending)
        self.assertTrue(guard.stop_confirmed)
        self.assertFalse(guard.forced_cleanup)
        self.assertEqual(guard.confirmed, 1)

    def test_rejected_page_close_keeps_runtime_and_window(self):
        guard, window, runtime, jobs = self.fixture(False)
        self.assertFalse(guard())
        jobs.pop()()
        runtime.stop.assert_not_called()
        window.destroy.assert_not_called()
        self.assertEqual(guard.cancelled, 1)
        self.assertFalse(guard.allowed)

    def test_unknown_bridge_requires_explicit_native_confirmation(self):
        guard, window, runtime, jobs = self.fixture(None, None)
        window.create_confirmation_dialog.return_value = False
        guard()
        jobs.pop()()
        window.create_confirmation_dialog.assert_called_once()
        runtime.stop.assert_not_called()
        window.create_confirmation_dialog.return_value = True
        guard()
        jobs.pop()()
        runtime.stop.assert_called_once()
        window.destroy.assert_called_once()
        self.assertNotIn(COMMIT, [call.args[0] for call in window.evaluate_js.call_args_list])

    def test_not_loaded_uses_native_confirmation_without_waiting_for_js(self):
        guard, window, runtime, jobs = self.fixture(loaded=False)
        guard()
        jobs.pop()()
        window.evaluate_js.assert_not_called()
        window.create_confirmation_dialog.assert_called_once()
        runtime.stop.assert_called_once()
        self.assertEqual(guard.confirmed, 1)

    def test_unreadable_bridge_uses_native_confirmation(self):
        guard, window, runtime, jobs = self.fixture()
        window.evaluate_js.side_effect = RuntimeError('替身脚本不可读')
        with self.assertLogs('skibo.desktop_close', level='WARNING'):
            guard()
            jobs.pop()()
        window.create_confirmation_dialog.assert_called_once()
        runtime.stop.assert_called_once()
        self.assertEqual(guard.confirmed, 1)

    def test_failed_stop_restores_page_without_closing(self):
        guard, window, runtime, jobs = self.fixture()
        runtime.stop.side_effect = RuntimeError('替身停止失败')
        with self.assertLogs('skibo.desktop_close', level='ERROR'):
            guard()
            jobs.pop()()
        window.destroy.assert_not_called()
        self.assertFalse(guard.allowed)
        self.assertFalse(guard.stop_confirmed)
        self.assertIn(CANCEL, [call.args[0] for call in window.evaluate_js.call_args_list])

    def test_failed_commit_or_destroy_never_leaves_permanent_allowance(self):
        for commit in (False, True):
            with self.subTest(commit=commit):
                guard, window, runtime, jobs = self.fixture(committed=commit)
                if commit:
                    window.destroy.side_effect = RuntimeError('替身关窗失败')
                with self.assertLogs('skibo.desktop_close', level='ERROR'):
                    guard()
                    jobs.pop()()
                self.assertFalse(guard.allowed)
                self.assertFalse(guard.pending)
                self.assertEqual(guard.confirmed, 0)
                self.assertIn(CANCEL, [call.args[0] for call in window.evaluate_js.call_args_list])

    def test_cleanup_override_is_prohibited_for_real_runtime(self):
        guard, window, runtime, _ = self.fixture()
        runtime.simulate = False
        with self.assertRaises(RuntimeError):
            guard.force_mock_test_close()
        runtime.stop.assert_not_called()
        window.destroy.assert_not_called()

    def test_cleanup_is_never_counted_as_confirmed_close(self):
        guard, window, runtime, _ = self.fixture()
        guard.force_mock_test_close()
        runtime.stop.assert_called_once()
        window.destroy.assert_called_once()
        self.assertTrue(guard.forced_cleanup)
        self.assertEqual(guard.confirmed, 0)
        self.assertFalse(guard.stop_confirmed)

    def test_unconfirmed_stop_does_not_close_window(self):
        guard, window, runtime, jobs = self.fixture()
        guard.stop_timeout = 0
        runtime.snapshot.return_value = {'running': True}
        with self.assertLogs('skibo.desktop_close', level='ERROR'):
            guard()
            jobs.pop()()
        self.assertFalse(guard.allowed)
        window.destroy.assert_not_called()
        self.assertIn(CANCEL, [call.args[0] for call in window.evaluate_js.call_args_list])

    def test_idle_snapshot_does_not_bypass_busy_engine_worker(self):
        guard, window, runtime, jobs = self.fixture()
        guard.stop_timeout = 0
        runtime._is_busy = Mock(return_value=True)
        with self.assertLogs('skibo.desktop_close', level='ERROR'):
            guard()
            jobs.pop()()
        self.assertFalse(guard.allowed)
        window.destroy.assert_not_called()
        self.assertFalse(guard.stop_confirmed)

    def test_asynchronous_stop_waits_for_idle_worker(self):
        guard, window, runtime, jobs = self.fixture()
        runtime._is_busy = Mock(side_effect=[True, False])
        with patch('skibo.desktop_close.time.sleep'):
            guard()
            jobs.pop()()
        self.assertEqual(runtime.snapshot.call_count, 2)
        self.assertTrue(guard.stop_confirmed)
        window.destroy.assert_called_once()

    def test_failed_worker_spawn_is_retryable(self):
        guard, window, runtime, jobs = self.fixture()
        guard.spawn = Mock(side_effect=RuntimeError('替身线程启动失败'))
        with self.assertLogs('skibo.desktop_close', level='ERROR'):
            self.assertFalse(guard())
        self.assertFalse(guard.pending)
        runtime.stop.assert_not_called()
        guard.spawn = jobs.append
        self.assertFalse(guard())
        jobs.pop()()
        self.assertTrue(guard.allowed)
        window.destroy.assert_called_once()


    def test_idle_snapshot_does_not_bypass_live_task_or_boot_thread(self):
        for owner in ('runner', 'boot'):
            with self.subTest(owner=owner):
                guard, window, runtime, jobs = self.fixture()
                guard.stop_timeout = 0
                thread = SimpleNamespace(is_alive=Mock(return_value=True))
                if owner == 'runner':
                    runtime.runner = SimpleNamespace(thread=thread, stopping=True, cleanup_error=None)
                else:
                    runtime._boot_thread = thread
                with self.assertLogs('skibo.desktop_close', level='ERROR'):
                    guard()
                    jobs.pop()()
                self.assertFalse(guard.allowed)
                self.assertFalse(guard.stop_confirmed)
                window.destroy.assert_not_called()

    def test_unconfirmed_input_cleanup_keeps_window_even_with_idle_flags(self):
        guard, window, runtime, jobs = self.fixture()
        runtime.runner = SimpleNamespace(thread=None, stopping=False, cleanup_error='替身输入释放未确认')
        with self.assertLogs('skibo.desktop_close', level='ERROR'):
            guard()
            jobs.pop()()
        self.assertFalse(guard.allowed)
        self.assertFalse(guard.stop_confirmed)
        window.destroy.assert_not_called()
        self.assertIn(CANCEL, [call.args[0] for call in window.evaluate_js.call_args_list])

    def test_lingering_task_thread_is_waited_for_before_close(self):
        guard, window, runtime, jobs = self.fixture()
        thread = SimpleNamespace(is_alive=Mock(side_effect=[True, False]))
        runtime.runner = SimpleNamespace(thread=thread, stopping=False, cleanup_error=None)
        with patch('skibo.desktop_close.time.sleep'):
            guard()
            jobs.pop()()
        self.assertEqual(thread.is_alive.call_count, 2)
        self.assertTrue(guard.stop_confirmed)
        window.destroy.assert_called_once()


    def test_themed_pending_is_not_consent_or_native_fallback(self):
        guard, window, runtime, jobs = self.fixture()
        decisions=iter(['pending','pending',True])
        def evaluate(script):
            return next(decisions) if script==CHECK else True
        window.evaluate_js.side_effect=evaluate
        with patch('skibo.desktop_close.time.sleep'):
            guard(); jobs.pop()()
        window.create_confirmation_dialog.assert_not_called()
        runtime.stop.assert_called_once()
        self.assertTrue(guard.allowed)

    def test_themed_cancel_after_pending_does_not_stop(self):
        guard, window, runtime, jobs = self.fixture()
        decisions=iter(['pending',False])
        window.evaluate_js.side_effect=lambda script: next(decisions) if script==CHECK else True
        with patch('skibo.desktop_close.time.sleep'):
            guard(); jobs.pop()()
        window.create_confirmation_dialog.assert_not_called()
        runtime.stop.assert_not_called()
        window.destroy.assert_not_called()
        self.assertEqual(guard.cancelled,1)


    def test_themed_pending_timeout_fails_closed_and_cancels_page_handshake(self):
        guard, window, runtime, jobs = self.fixture()
        window.evaluate_js.side_effect=lambda script: 'pending' if script==CHECK else True
        with patch('skibo.desktop_close.time.monotonic',side_effect=[0,301]):
            guard(); jobs.pop()()
        runtime.stop.assert_not_called()
        window.destroy.assert_not_called()
        window.create_confirmation_dialog.assert_not_called()
        self.assertIn(CANCEL,[call.args[0] for call in window.evaluate_js.call_args_list])
        self.assertFalse(guard.pending)
        self.assertEqual(guard.cancelled,1)
