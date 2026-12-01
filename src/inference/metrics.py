"""有限内存的阶段计时；不读取帧来源时钟。"""
from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import fields
from typing import Callable, Iterator

from .contracts import Timing


class StageTimer:
    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self.clock = clock
        self.started = clock()
        self.values: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if name not in {f.name for f in fields(Timing)} - {"end_to_end_ms"}:
            raise ValueError(f"未知计时阶段：{name}")
        started = self.clock()
        try:
            yield
        finally:
            # 失败和 fallback 重试也累计在对应阶段，未执行的阶段保持 None。
            self.values[name] = self.values.get(name, 0.0) + max(0.0, self.clock() - started) * 1000

    def snapshot(self) -> Timing:
        return Timing(**self.values, end_to_end_ms=max(0.0, self.clock() - self.started) * 1000)


class BoundedMetrics:
    def __init__(self, capacity: int = 128):
        if type(capacity) is not int or not 1 <= capacity <= 4096:
            raise ValueError("capacity 必须为 1..4096")
        self._samples: deque[dict] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def record(self, status: str, timing: Timing, *, phase: str = "call") -> None:
        with self._lock:
            self._samples.append({"phase": phase, "status": status, "timing": timing.to_dict()})

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [{**sample, "timing": dict(sample["timing"])} for sample in self._samples]
