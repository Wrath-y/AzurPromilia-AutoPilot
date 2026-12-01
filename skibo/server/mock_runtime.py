"""仅供界面契约测试的状态机：不连接游戏、不执行航线、不生成扫描证据。

实现启动/暂停/继续/停止与状态信号。它验证的是控制流程，不代表真实截图、
OCR、定位、移动或路线执行已通过。演示信息不得冒充真实地名、命中或性能。
"""
from __future__ import annotations

import threading
import time

from skibo.signals import Signal


class MockRuntime:
    """界面状态机替身，不提供任何真实扫描结果。"""

    def __init__(self, root=None):
        self.root = root
        self.simulate = True
        self.task = None
        self.runner = None

        self.stateChanged = Signal('stateChanged')
        self.bootStateChanged = Signal('bootStateChanged')

        self._boot_stage = '未启动'
        self._boot_error: str | None = None
        self._running_since: float | None = None
        self._accumulated = 0.0
        self._thread: threading.Thread | None = None
        self._stop_flag = threading.Event()
        self._paused = threading.Event()
        self._info: dict = {}
        self._lock = threading.RLock()
        self._start_generation = 0

    # ── 生命周期（与 EngineRuntime 同签名）──────────────────

    def boot_async(self):
        if self._thread is not None:
            return
        self.bootStateChanged.emit('初始化界面演示…', '')
        self._boot_stage = '演示就绪'
        self.bootStateChanged.emit('界面演示就绪（未连接游戏）', '')
        self.stateChanged.emit(self.snapshot())

    def start_guard(self, allowed=None):
        with self._lock:
            generation = self._start_generation

        def current():
            if allowed is not None and not allowed():
                return False
            with self._lock:
                return self._start_generation == generation

        return current

    def start(self, *, guard=None, recorded_follow=None):
        if guard is not None and not guard():
            return False
        if recorded_follow is not None and (guard is None or self.snapshot()['enabled']):
            return False
        if self._thread is not None and self._thread.is_alive():
            if self._paused.is_set():
                self._paused.clear()
                self._running_since = time.monotonic()
                self.stateChanged.emit(self.snapshot())
            return
        self._stop_flag.clear()
        self._paused.clear()
        self._running_since = time.monotonic()
        self._accumulated = 0.0
        self._info = {'运行模式': '界面演示（未连接游戏）',
                      '演示说明': '不会执行所选航线、激活游戏窗口或生成扫描结果'}
        if recorded_follow is not None:
            self._info['演示说明'] = '仅演示录制跟飞启动；不会执行所选航线或发送游戏输入'
        self._thread = threading.Thread(target=self._scan_loop, name='mock-scan', daemon=True)
        self._thread.start()
        self.stateChanged.emit(self.snapshot())

    def pause(self):
        if self._running_since is not None:
            self._accumulated += time.monotonic() - self._running_since
            self._running_since = None
        self._paused.set()
        self.stateChanged.emit(self.snapshot())

    def resume(self):
        if self._paused.is_set():
            self._paused.clear()
            self._running_since = time.monotonic()
        self.stateChanged.emit(self.snapshot())

    def stop(self):
        with self._lock:
            self._start_generation += 1
        self._stop_flag.set()
        self._paused.clear()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        if self._running_since is not None:
            self._accumulated += time.monotonic() - self._running_since
            self._running_since = None
        self.stateChanged.emit(self.snapshot())

    def shutdown(self):
        self.stop()

    # ── 查询 ────────────────────────────────────────────────

    def elapsed(self) -> float:
        total = self._accumulated
        if self._running_since is not None:
            total += time.monotonic() - self._running_since
        return total

    def snapshot(self) -> dict:
        alive = self._thread is not None and self._thread.is_alive()
        enabled = alive
        paused = self._paused.is_set() and alive
        running = alive and not paused
        if self._boot_error:
            phase = self._boot_stage
        elif running:
            phase = '演示运行中'
        elif paused:
            phase = '演示已暂停'
        elif enabled:
            phase = '演示已启用'
        else:
            phase = '演示待机'
        with self._lock:
            info = dict(self._info)
        return {'phase': phase, 'running': running, 'paused': paused, 'enabled': enabled,
                'info': info, 'elapsed': self.elapsed(), 'boot_error': self._boot_error or ''}

    # ── 只维持生命周期，不循环编造业务结果 ──────────────────

    def _scan_loop(self):
        self._stop_flag.wait()
