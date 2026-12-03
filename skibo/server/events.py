"""引擎事件 → WebSocket 广播。

与旧 ``skibo.server.contract.Bridge`` 的区别：Bridge 只有一条共享队列，多个页面会
互相抢事件；这里每个订阅者一条 asyncio 队列，引擎线程通过 call_soon_threadsafe 投递。

另带一个快照轮询兜底：task.info 和运行计时可能在两次引擎信号之间变化；
轮询只在快照变化时推送，开销很小。
"""
from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from skibo.server.contract import jsonable


class EventHub:
    def __init__(self, runtime, poll_interval: float = 0.5, queue_size: int = 200, *, on_poll=None):
        self.runtime = runtime
        self._on_poll = on_poll
        self.poll_interval = poll_interval
        self.queue_size = queue_size
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subs: set[asyncio.Queue] = set()
        self._lock = threading.Lock()
        self._last_snapshot = ''
        self._poll_task: asyncio.Task | None = None
        self._callback_task: asyncio.Task | None = None
        self._callback_at = 0.

    # ── 生命周期（在 FastAPI lifespan 内调用）──────────────

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        for name, slot in (('stateChanged', self._on_state), ('bootStateChanged', self._on_boot)):
            connect = getattr(getattr(self.runtime, name, None), 'connect', None)
            if connect is None:
                continue
            try:
                connect(slot)
            except Exception as exc:  # 签名不兼容时不让服务崩掉
                print(f'[events] attach {name} failed: {exc}')
        self._poll_task = loop.create_task(self._poll())

    def stop(self) -> None:
        if self._poll_task is not None:
            self._poll_task.cancel()
            self._poll_task = None

        if self._callback_task is not None:
            self._callback_task.cancel()
            self._callback_task = None

    # ── 订阅 ────────────────────────────────────────────────

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self.queue_size)
        with self._lock:
            self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subs.discard(q)

    @property
    def clients(self) -> int:
        with self._lock:
            return len(self._subs)

    # ── 发布（任意线程）──────────────────────────────────────

    def publish(self, event: dict) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        data = jsonable(event)
        try:
            loop.call_soon_threadsafe(self._fanout, data)
        except RuntimeError:  # 事件循环已关闭
            pass

    def _fanout(self, event: Any) -> None:
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            if q.full():  # 慢客户端丢最旧的，保证最新状态能到
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(event)

    def _on_state(self, snapshot: Any) -> None:
        if isinstance(snapshot, dict):
            self._publish_snapshot(snapshot)

    def _on_boot(self, stage: Any, error: Any = '') -> None:
        self.publish({'type': 'boot', 'stage': str(stage), 'error': str(error or '')})

    def _publish_snapshot(self, snapshot: dict) -> None:
        # elapsed 每次都变，去重时剔除，避免轮询每 0.5s 都推一次
        key = json.dumps(jsonable({k: v for k, v in snapshot.items() if k != 'elapsed'}),
                         ensure_ascii=False, sort_keys=True)
        if key == self._last_snapshot:
            return
        self._last_snapshot = key
        self.publish({'type': 'state', 'data': snapshot})

    async def _poll_session_callback(self, snapshot):
        try:
            await asyncio.to_thread(self._on_poll, snapshot)
        except Exception as exc:
            # 可选提醒失败不能中断状态流或游戏任务。
            print(f'[events] 发现提醒更新失败：{type(exc).__name__}')

    async def _poll(self) -> None:
        interval = self.poll_interval
        while True:
            await asyncio.sleep(interval)
            try:
                snap = await asyncio.to_thread(self.runtime.snapshot)
            except Exception:
                continue
            if isinstance(snap, dict):
                # 只在输入轨运行且有客户端时缩短取样间隔；不在视觉/按键线程广播。
                interval = min(.12, self.poll_interval) if (self.clients and snap.get('running')
                    and 'input_track_pose' in snap) else self.poll_interval
                self._publish_snapshot(snap)
                if self._on_poll is not None:
                    loop = asyncio.get_running_loop()
                    now = loop.time()
                    if now >= self._callback_at and (self._callback_task is None or self._callback_task.done()):
                        self._callback_at = now + self.poll_interval
                        self._callback_task = loop.create_task(self._poll_session_callback(snap))
