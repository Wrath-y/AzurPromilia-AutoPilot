"""并行流水线（方案 B）：主线程独占取帧与控制；慢判定、绝对定位各一个后台线程。

线程分工：
* 主线程：``next_frame()``（唯一调用者，帧注册表要求时间戳严格递增）、箭头、VO、
  估计、决策、键鼠，约 12Hz。
* 慢线程：界面判定（OCR，只在此线程用）、飞行 HUD 像素、奇波图标识别、HUD 速度。
  结果写入 ``GuardState``——FlightController 的屏幕守卫只读这个缓存结论。
* 定位线程：SIFT 走廊定位（释放 GIL 的 OpenCV 调用为主）。

阻塞的任务方法（开大地图、升降、刷盘）运行前必须 ``quiesce()``：等两个后台线程
做完当前帧并暂停取新任务，避免与任务对象上的 OCR/报告写入并发。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


class LatestWorker:
    """只保留最新一份任务的后台线程：新任务覆盖未开始的旧任务。"""

    def __init__(self, name):
        self.name = name
        self._cv = threading.Condition()
        self._job = None
        self._busy = False
        self._paused = False
        self._stop = False
        self._result = None
        self._error = None
        self.completed = 0
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, name=f"autopilot-{name}", daemon=True)
        self._thread.start()

    def submit(self, fn, *args) -> bool:
        with self._cv:
            if self._paused or self._stop:
                return False
            if self._job is not None:
                self.dropped += 1
            self._job = (fn, args)
            self._cv.notify_all()
            return True

    @property
    def idle(self) -> bool:
        with self._cv:
            return self._job is None and not self._busy

    def take(self):
        """取走最近一次完成的结果（无则 None）；后台异常在这里重新抛出。"""
        with self._cv:
            if self._error is not None:
                error, self._error = self._error, None
                raise error
            result, self._result = self._result, None
            return result

    def quiesce(self, timeout=5.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._cv:
            self._paused = True
            self._job = None
            while self._busy:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cv.wait(remaining)
            return True

    def resume(self):
        with self._cv:
            self._paused = False

    def stop(self, timeout=5.0) -> bool:
        """停止线程；返回线程是否已退出（False = 当前任务仍卡在后台）。"""
        with self._cv:
            self._stop = True
            self._job = None
            self._cv.notify_all()
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self):
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                fn, args = self._job
                self._job = None
                self._busy = True
            try:
                result, error = fn(*args), None
            except BaseException as exc:  # noqa: BLE001 - 交给主线程处理
                result, error = None, exc
            with self._cv:
                self._busy = False
                if error is not None:
                    self._error = error
                else:
                    self._result = result
                    self.completed += 1
                self._cv.notify_all()


@dataclass(frozen=True)
class GuardVerdict:
    ok: bool
    stamp: float | None
    screen: str
    flight: str
    negatives: int
    sampled_at: float = 0.0
    completed_at: float | None = None
    age: float = float("inf")
    fresh: bool = False
    positive_stamp: float | None = None
    positive_completed_at: float | None = None
    last_fresh_at: float | None = None
    last_fresh_stamp: float | None = None


class GuardState:
    """慢线程写、主线程读的守卫结论。单帧误判不算数：连续 2 帧否定才判否。"""

    def __init__(self, *, max_age=0.6, require_airborne=True, clock=time):
        self.max_age = float(max_age)
        self.require_airborne = require_airborne
        self.clock = clock
        self._lock = threading.Lock()
        self._stamp = None
        self._positive = False
        self._negatives = 0
        self._screen = "unknown"
        self._flight = "unavailable"
        self._completed_at = None
        self._positive_stamp = self._positive_completed_at = None
        self._last_fresh_at = self._last_fresh_stamp = None

    def _fresh_locked(self, now):
        return (self._stamp is not None and self._positive and self._negatives == 0
                and 0.0 <= now - self._stamp <= self.max_age)

    def _note_fresh_locked(self, now):
        # 记录“当时源帧仍新鲜”的证据，绝不把判定完成时刻当作源帧时间。
        if self._fresh_locked(now):
            self._last_fresh_at, self._last_fresh_stamp = now, self._stamp
            return True
        return False

    def update(self, stamp, screen, flight):
        good = screen == "world" and (flight == "airborne" or not self.require_airborne)
        with self._lock:
            if self._stamp is not None and stamp <= self._stamp:
                return
            self._stamp = float(stamp)
            self._completed_at = self.clock.perf_counter()
            self._screen, self._flight = screen, flight
            if good:
                self._positive, self._negatives = True, 0
                self._positive_stamp = self._stamp
                self._positive_completed_at = self._completed_at
            else:
                self._negatives += 1
                if self._negatives >= 2:
                    self._positive = False
            self._note_fresh_locked(self._completed_at)

    def verdict(self) -> GuardVerdict:
        """同锁读取源帧、完成时刻和新鲜证据；主循环与执行器共享此判定。"""
        with self._lock:
            now = self.clock.perf_counter()
            fresh = self._note_fresh_locked(now)
            age = float("inf") if self._stamp is None else now - self._stamp
            return GuardVerdict(self._positive, self._stamp, self._screen, self._flight, self._negatives,
                                sampled_at=now, completed_at=self._completed_at, age=age, fresh=fresh,
                                positive_stamp=self._positive_stamp,
                                positive_completed_at=self._positive_completed_at,
                                last_fresh_at=self._last_fresh_at, last_fresh_stamp=self._last_fresh_stamp)

    def age(self) -> float:
        with self._lock:
            return float("inf") if self._stamp is None else self.clock.perf_counter() - self._stamp

    def fresh_positive(self) -> bool:
        """严格判据：新鲜、为正、且最近一帧不是否定（开始持 W/续心跳/转镜头前必须通过）。"""
        return self.verdict().fresh

    def lenient(self, slack=0.3) -> bool:
        """交给 FlightController 的回调：为正（容忍一帧否定）且不太旧。

        只在 ``fresh_positive`` 刚通过后被控制器调用；宽松部分只吸收两次读取之间的竞态，
        避免一次偶然否定让控制器被永久取消。
        """
        with self._lock:
            if self._stamp is None or not self._positive:
                return False
            return 0.0 <= self.clock.perf_counter() - self._stamp <= self.max_age + float(slack)

    def reset(self):
        with self._lock:
            self._stamp, self._positive, self._negatives = None, False, 0
            self._screen, self._flight = "unknown", "unavailable"
            self._completed_at = None
            self._positive_stamp = self._positive_completed_at = None
            self._last_fresh_at = self._last_fresh_stamp = None


class InlineWorker:
    """与 ``LatestWorker`` 同接口的同步替身：``submit`` 当场执行（离线测试用，结果确定）。"""

    def __init__(self, name):
        self.name = name
        self._paused = False
        self._stop = False
        self._result = None
        self._error = None
        self.completed = 0
        self.dropped = 0

    def submit(self, fn, *args) -> bool:
        if self._paused or self._stop:
            return False
        try:
            self._result, self._error = fn(*args), None
            self.completed += 1
        except BaseException as exc:  # noqa: BLE001 - 与 LatestWorker 一致，交给 take()
            self._result, self._error = None, exc
        return True

    @property
    def idle(self) -> bool:
        return True

    def take(self):
        if self._error is not None:
            error, self._error = self._error, None
            raise error
        result, self._result = self._result, None
        return result

    def quiesce(self, timeout=5.0) -> bool:
        self._paused = True
        return True

    def resume(self):
        self._paused = False

    def stop(self, timeout=5.0) -> bool:
        self._stop = True
        return True


class Pipeline:
    def __init__(self, worker_factory=LatestWorker):
        self.slow = worker_factory("slow")
        self.fix = worker_factory("fix")
        self.report_lock = threading.RLock()

    def quiesce(self, timeout=8.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        a = self.slow.quiesce(max(0.0, deadline - time.monotonic()))
        b = self.fix.quiesce(max(0.0, deadline - time.monotonic()))
        return a and b

    def resume(self):
        self.slow.resume()
        self.fix.resume()

    def stop(self, timeout=3.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        a = self.slow.stop(max(0.0, deadline - time.monotonic()))
        b = self.fix.stop(max(0.0, deadline - time.monotonic()))
        return a and b


__all__ = ["GuardState", "GuardVerdict", "InlineWorker", "LatestWorker", "Pipeline"]
