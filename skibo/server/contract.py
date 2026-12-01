"""UI / 引擎契约。

当前桌面工作台与引擎共享同一份契约：命令集、快照字段和线程安全信号适配。

契约面（来自 skibo/engine.py，262 行）：

    命令：boot_async / start / pause / resume / stop / shutdown
    查询：elapsed() -> float
          snapshot() -> dict
          task       -> 任务实例与配置元数据
    信号：bootStateChanged(stage_text: str, error_text: str)
          stateChanged(snapshot: dict)
"""
from __future__ import annotations

import queue
import threading
from typing import Any

COMMANDS = ('start', 'pause', 'resume', 'stop')

SNAPSHOT_KEYS = ('phase', 'running', 'paused', 'enabled', 'info', 'elapsed', 'boot_error')


class Bridge:
    """把 runtime 的两个状态信号接到一个线程安全队列上。

    使用运行时和替身共有的connect/disconnect信号接口。
    """

    def __init__(self):
        self.events: 'queue.Queue[dict]' = queue.Queue(maxsize=200)
        self._slots: list = []
        self.clients = 0                 # 活跃 SSE 连接数
        self.ever_connected = False      # 是否曾有页面连上来过
        self._client_lock = threading.Lock()

    def attach(self, runtime) -> None:
        for name, wrap in (('stateChanged', self._on_state),
                           ('bootStateChanged', self._on_boot)):
            signal = getattr(runtime, name, None)
            connect = getattr(signal, 'connect', None)
            if connect is None:
                continue
            try:
                connect(wrap)
            except Exception as exc:  # 信号签名不兼容时不让桥接层崩掉
                print(f'[bridge] attach {name} failed: {exc}')

    # ── 信号回调（可能在任意线程）────────────────────────────

    def _on_state(self, snapshot: Any) -> None:
        if not isinstance(snapshot, dict):
            return
        self.publish({'type': 'state', 'data': snapshot})

    def _on_boot(self, stage: Any, error: Any = '') -> None:
        self.publish({'type': 'boot', 'stage': str(stage), 'error': str(error or '')})

    def publish(self, event: dict) -> None:
        try:
            self.events.put_nowait(event)
        except queue.Full:
            try:
                self.events.get_nowait()
            except queue.Empty:
                pass
            self.events.put_nowait(event)


def jsonable(value: Any) -> Any:
    """快照里可能混进 numpy / 自定义对象，统一降级成字符串而不是让序列化炸掉。"""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    return str(value)
