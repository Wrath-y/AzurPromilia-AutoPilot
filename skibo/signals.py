"""引擎与契约替身共用的无 Qt 信号。"""
from __future__ import annotations

import threading


class Signal:
    """线程安全的纯 Python 信号，提供 connect / emit 接口。

    回调在发射线程同步执行；需要切回 UI 线程时由界面侧负责投递。
    发射前复制订阅列表，回调可安全连接新订阅；单个回调失败不阻断其余订阅。
    """

    def __init__(self, name: str):
        self.name = name
        self._slots: list = []
        self._lock = threading.Lock()

    def connect(self, slot):
        with self._lock:
            self._slots.append(slot)

    def emit(self, *args):
        with self._lock:
            slots = list(self._slots)
        for slot in slots:
            try:
                slot(*args)
            except Exception as exc:
                print(f'[{self.name}] slot error: {exc}')
