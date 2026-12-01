"""键鼠执行层（方案 B）：只经 FlightController 公开 API 按/松键，镜头小步直接发相对位移。

* 持 W：``start_direction('W')`` / ``refresh_direction``（0.45s 间隔，硬心跳 1.8s）；
  只在控制决策请求 W 时维护，旧画面不续期，runner守卫决定软释放；
* 刹车：``release_all`` 后 ``cardinal_pulse('S', 刹车时长)``（同步，点完才返回）；
* 转镜头：每 tick 一次单步相对位移（不拆 4 步×20ms），发送前检查输入门/控制器未取消/
  守卫结论新鲜；指针加速每次临时关闭、立刻恢复（与 FlightController 同一做法，不写持久设置）。

两级守卫（都不在这里截图，读 pipeline 的缓存结论）：
* ``strict``：结论新鲜且最近一帧为正。开始持 W、续心跳、转镜头、点 S 之前必须通过；
* ``guard``：交给 FlightController 的屏幕门回调，略宽松（容忍一帧否定/稍旧）。控制器的
  守卫一旦拒绝就**永久取消**整个控制器，所以只有 ``strict`` 已通过才会调用它，
  宽松只用来吸收两次检查之间的竞态，而不是放宽准入。
"""

from __future__ import annotations

import ctypes
import math
import time
from dataclasses import dataclass, field

_SPI_GETMOUSE = 0x0003
_SPI_SETMOUSE = 0x0004
MAX_YAW_PIXELS = 2000


def _read_pointer_acceleration():
    arr = (ctypes.c_int * 3)()
    if not ctypes.windll.user32.SystemParametersInfoW(_SPI_GETMOUSE, 0, arr, 0):
        return None
    return list(arr)


def _write_pointer_acceleration(values) -> bool:
    arr = (ctypes.c_int * 3)(*values)
    # fWinIni=0：仅本会话临时生效，不写注册表、不广播
    return bool(ctypes.windll.user32.SystemParametersInfoW(_SPI_SETMOUSE, 0, arr, 0))


def _default_input_allowed(task) -> bool:
    from src.interaction.flight import game_input_allowed
    return game_input_allowed(task)


class ActuatorError(RuntimeError):
    pass


@dataclass
class Actuator:
    task: object
    flight: object
    guard: object                      # FlightController 屏幕门回调（宽松）
    strict: object = None              # () -> bool；None 时与 guard 相同
    invert: bool = False
    brake_seconds: float = 0.12
    refresh_interval: float = 0.45
    clock: object = time
    pointer_io: tuple = (_read_pointer_acceleration, _write_pointer_acceleration)
    input_allowed: object = _default_input_allowed
    stats: dict = field(default_factory=lambda: dict(yaw_calls=0, yaw_pixels=0, yaw_seconds=0.0,
                                                     yaw_max_seconds=0.0, brakes=0, brakes_skipped=0,
                                                     holds=0, refreshes=0, refresh_deferred=0,
                                                     denied=0))

    def __post_init__(self):
        self._last_refresh = -math.inf
        if self.strict is None:
            self.strict = self.guard

    # ── 状态 ──

    def cancelled(self) -> bool:
        """控制器是否已被取消（取消是永久的；``interruption_reason`` 可能被下一次脉冲清空）。"""
        cancel = getattr(self.flight, "_cancel", None)
        return bool(self.flight.interruption_reason) or bool(cancel is not None and cancel.is_set())

    def _reason(self) -> str:
        return str(self.flight.interruption_reason or "控制器已取消")

    @property
    def holding(self) -> bool:
        return self.flight.direction_held == "W"

    def keys_released(self) -> bool:
        with self.flight._lock:
            return not self.flight._held_keys

    # ── W ──

    def _require_active(self):
        if self.cancelled():
            raise ActuatorError("控制器已取消：" + self._reason())

    def heartbeat_snapshot(self) -> dict:
        """只读实际输入心跳；不验证、不续期，也不把守卫完成时间当输入时间。"""
        with self.flight._lock:
            verified = getattr(self.flight, "_verified_at", None)
            allowance = getattr(self.flight, "HEARTBEAT_SECONDS", None)
            sampled = self.clock.monotonic()
            return dict(sampled_at_monotonic=sampled, verified_at_monotonic=verified,
                        heartbeat_age=None if verified is None else sampled - verified,
                        heartbeat_seconds=allowance,
                        deadline_monotonic=None if verified is None or allowance is None else verified + allowance,
                        refresh_completed_at=getattr(self, '_refresh_completed_at', None),
                        refresh_requested_at=None if not math.isfinite(self._last_refresh) else self._last_refresh,
                        refresh_interval=self.refresh_interval,
                        owned_keys=sorted(self.flight._held_keys))

    def hold(self, now, *, allow_start=True) -> bool:
        """沿历史控制节拍开始/维持W；旧画面只禁止续期，释放由runner守卫和硬看门狗负责。"""
        self._require_active()
        holding = self.holding
        self._require_active()
        if holding:
            if now - self._last_refresh < self.refresh_interval:
                return True
            if not self.strict():
                self.stats["refresh_deferred"] += 1
                return True
            if not self.flight.refresh_direction(screen_guard=self.guard):
                raise ActuatorError("持 W 续心跳被拒：" + self._reason())
            self._last_refresh = now
            self._refresh_completed_at = self.clock.perf_counter()
            self.stats["refreshes"] += 1
            return True
        if not allow_start or not (self.input_allowed(self.task) and self.strict()):
            self.stats["denied"] += 1
            return False
        if not self.flight.start_direction("W", screen_guard=self.guard):
            raise ActuatorError("W 派发未确认：" + self._reason())
        self._last_refresh = now
        self._refresh_completed_at = self.clock.perf_counter()
        self.stats["holds"] += 1
        return True

    def start_vertical(self, direction, seconds, token, *, active_guard, admission_deadline):
        """辅助升降不续 W；准入只消费本 tick 的新鲜守卫。"""
        self._require_active()
        if not (self.holding and self.input_allowed(self.task) and self.strict()):
            return None
        return self.flight.start_vertical_hold(direction, seconds, action_token=token,
            screen_guard=active_guard, active_guard=active_guard,
            admission_deadline=admission_deadline, guard_after_release=True)

    def release(self):
        self.flight.release_all()

    def brake(self, *, seconds=None) -> bool:
        """松 W 后短间隔点按 W 刹停（避免点 S 导致人物转身偏移箭头）；守卫不新鲜时只松键滑行。"""
        duration = self.brake_seconds if seconds is None else seconds
        if type(duration) not in (int,float) or not math.isfinite(duration) or not .05 <= duration <= .3:
            raise ActuatorError('刹车点按时长无效')
        self.flight.release_all()
        self.clock.sleep(0.04)
        if not (self.input_allowed(self.task) and self.strict()):
            self.stats["brakes_skipped"] += 1
            return False
        pulse = self.flight.cardinal_pulse("W", duration, max_wall_seconds=0.5,
                                           screen_guard=self.guard)
        if pulse is None:
            raise ActuatorError("点按 W 刹车被中断：" + self._reason())
        self.stats["brakes"] += 1
        return True

    # ── 镜头 ──

    def yaw(self, pixels: int) -> bool:
        """单步相对鼠标位移；``pixels`` 为逻辑像素（正 = 向右）。被门控拒绝返回 False。"""
        if not pixels:
            return True
        if abs(int(pixels)) > MAX_YAW_PIXELS:
            raise ActuatorError(f"单次镜头位移 {pixels} 超过 {MAX_YAW_PIXELS} 像素上限")
        if not (self.input_allowed(self.task) and self.strict()):
            self.stats["denied"] += 1
            return False
        if self.cancelled():
            raise ActuatorError("控制器已取消：" + self._reason())
        dx = -int(pixels) if self.invert else int(pixels)
        read, write = self.pointer_io
        started = self.clock.perf_counter()
        saved = read()
        if not isinstance(saved, (list, tuple)) or len(saved) != 3:
            raise ActuatorError("读取鼠标加速设置失败")
        restore = saved[2] != 0
        if restore and not write([0, 0, 0]):
            raise ActuatorError("临时关闭鼠标加速未确认")
        try:
            ok = self.task.active_and_send_mouse_delta(dx, 0, activate=False, steps=1, delay=0.0)
        finally:
            if restore and not write(saved):
                raise ActuatorError("恢复鼠标加速设置未确认")
        if ok is False:
            raise ActuatorError("镜头鼠标位移派发失败")
        elapsed = self.clock.perf_counter() - started
        self.stats["yaw_calls"] += 1
        self.stats["yaw_pixels"] += abs(dx)
        self.stats["yaw_seconds"] += elapsed
        self.stats["yaw_max_seconds"] = max(self.stats["yaw_max_seconds"], elapsed)
        return True


__all__ = ["Actuator", "ActuatorError", "MAX_YAW_PIXELS"]
