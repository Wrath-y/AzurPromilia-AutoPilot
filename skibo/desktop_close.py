"""原生关窗握手：GUI事件立即取消，后台确认后再真正关闭，避免GUI线程死锁。"""
from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)
CHECK = "typeof window.__kiboDesktopCloseCheck==='function' ? window.__kiboDesktopCloseCheck() : null"
COMMIT = "typeof window.__kiboDesktopCloseCommit==='function' ? window.__kiboDesktopCloseCommit() : null"
CANCEL = "typeof window.__kiboDesktopCloseCancel==='function' && window.__kiboDesktopCloseCancel()"


class DesktopCloseGuard:
    def __init__(self, window, runtime, spawn=None, stop_timeout=3.0):
        self.window = window
        self.runtime = runtime
        self.stop_timeout = stop_timeout
        self._lock = threading.Lock()
        self.pending = False
        self.allowed = False
        self.cancelled = 0
        self.confirmed = 0
        self.stop_confirmed = False
        self.forced_cleanup = False
        self.spawn = spawn or self._spawn

    @staticmethod
    def _spawn(fn):
        threading.Thread(target=fn, name='desktop-close-check', daemon=True).start()

    def __call__(self):
        with self._lock:
            if self.allowed:
                return True
            if self.pending:
                return False
            self.pending = True
        try:
            self.spawn(self._check)
        except Exception:
            with self._lock:
                self.pending = False
            logger.exception('无法启动关窗确认')
        return False

    def _check(self):
        closing = False
        try:
            decision = None
            if self.window.events.loaded.is_set():
                try:
                    decision = self.window.evaluate_js(CHECK)
                    # 应用主题确认是异步的；pending不是同意，也不应落入原生确认兜底。
                    confirm_deadline = time.monotonic() + 300
                    while decision == 'pending':
                        if time.monotonic() >= confirm_deadline:
                            self.window.evaluate_js(CANCEL)
                            decision = False
                            break
                        time.sleep(0.08)
                        decision = self.window.evaluate_js(CHECK)
                except Exception:
                    logger.warning('页面关窗状态不可读取，转为原生确认')
            page_checked = decision is True
            if type(decision) is not bool:
                decision = self.window.create_confirmation_dialog(
                    '关闭应用', '无法确认页面的未保存状态。关闭将停止任务并退出，是否继续？')
            if decision is not True:
                with self._lock:
                    self.cancelled += 1
                return
            self.runtime.stop()
            deadline = time.monotonic() + self.stop_timeout
            while True:
                state = self.runtime.snapshot()
                busy = getattr(self.runtime, '_is_busy', None)
                runner = getattr(self.runtime, 'runner', None)
                workers = (getattr(runner, 'thread', None), getattr(self.runtime, '_boot_thread', None))
                # task.disable先清enabled，不能据此推断工作线程退出或输入释放已确认。
                threads_alive = any(worker is not None and worker.is_alive() for worker in workers)
                idle = not any(state.get(key) for key in ('enabled', 'running', 'paused', 'recording_active'))
                if idle and not (callable(busy) and busy()) and not threads_alive and not getattr(runner, 'stopping', False):
                    if getattr(runner, 'cleanup_error', None):
                        raise RuntimeError('任务输入释放尚未确认，已保留窗口，请先停止后重试')
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError('任务尚未确认停止，已保留窗口，请先停止后重试')
                time.sleep(0.05)
            with self._lock:
                self.stop_confirmed = True
            # 桥接若存在，提交前必须获得明确确认；否则保留草稿且不退出。
            if page_checked and self.window.evaluate_js(COMMIT) is not True:
                raise RuntimeError('页面尚未确认关闭，已取消退出')
            with self._lock:
                self.allowed = True
                self.confirmed += 1
                closing = True
            self.window.destroy()
        except Exception as exc:
            with self._lock:
                self.allowed = False
                if closing:
                    self.confirmed -= 1
            try:
                self.window.evaluate_js(CANCEL)
            except Exception:
                pass
            logger.exception('关闭未完成；窗口保留，可重试')
            try:
                self.window.create_confirmation_dialog('退出未完成', str(exc) + '。窗口已保留，可检查运行日志后重试。')
            except Exception:
                pass
        finally:
            with self._lock:
                self.pending = False

    def force_mock_test_close(self):
        """仅替身窗口验收清理使用，真实引擎禁止调用此测试入口。"""
        if getattr(self.runtime, 'simulate', False) is not True:
            raise RuntimeError('真实引擎不能绕过关窗确认')
        self.runtime.stop()
        with self._lock:
            self.allowed = True
            self.forced_cleanup = True
        self.window.destroy()
