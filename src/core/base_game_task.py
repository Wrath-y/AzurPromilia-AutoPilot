"""游戏任务适配层：条件等待、比例坐标与现行识别/输入入口。"""

from src.config import config as app_config
from src.core.base_mixin.framework_override_mixin import FrameworkOverrideMixin
from src.core.base_mixin.runtime_mixin import RuntimeMixin
from src.core.exceptions import WaitFailedException
from src.core.game_window import find_game_hwnd
from src.core.task_engine import BaseTask
from src.data.lang import get_lang_accessor


def _round_ratio(value):
    """把比例坐标四舍五入到 3 位小数；不可转换时原样返回。"""
    try:
        return round(float(value), 3)
    except Exception:
        return value


class _ConditionBudget:
    """只接收活动时钟采样的预算状态机，不维护第二套暂停时钟。"""

    def __init__(self, now, timeout, settle):
        self.remaining = timeout
        self.settle = settle
        self.sampled_at = now
        self.stable_for = 0.0
        self.state = "searching"

    def charge(self, now):
        elapsed = max(0.0, now - self.sampled_at)
        self.sampled_at = now
        self.remaining -= elapsed
        if self.state == "settling":
            self.stable_for += elapsed
        if self.remaining <= 0:
            self.state = "expired"
        return self.state != "expired"

    def observe(self, now, matched):
        if not self.charge(now):
            return False
        if not matched:
            self.state, self.stable_for = "searching", 0.0
        elif self.settle <= 0 or (self.state == "settling" and self.stable_for >= self.settle):
            self.state = "ready"
        else:
            self.state = "settling"
        return self.state == "ready"


class BaseGameTask(RuntimeMixin, FrameworkOverrideMixin, BaseTask):
    """活动时钟和配置读写由 BaseTask 唯一维护。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.current_user = ""
        self.lang = get_lang_accessor(self)

    def wait_until(self, condition, time_out=0, pre_action=None, post_action=None,
                   settle_time=-1, raise_if_not_found=False):
        """按活动时间预算轮询；连续真值满足稳定期后返回最后一个条件结果。"""
        self._check_exit()
        self.executor.reset_scene()
        budget = _ConditionBudget(
            self.active_time(),
            self.executor.wait_scene_timeout if time_out == 0 else time_out,
            self.executor.wait_until_settle_time if settle_time == -1 else settle_time,
        )
        while self.enabled:
            self._wait_if_paused()
            if not budget.charge(self.active_time()):
                break
            if pre_action is not None:
                pre_action()
                self._check_exit()
                if not budget.charge(self.active_time()):
                    break
            self.next_frame()
            self._check_exit()
            if not budget.charge(self.active_time()):
                break
            result = condition()
            self._check_exit()
            if budget.observe(self.active_time(), bool(result)):
                return result
            if budget.state == "expired":
                break
            if not result and post_action is not None:
                post_action()
                self._check_exit()

        self._check_exit()
        if raise_if_not_found:
            raise WaitFailedException("等待条件超时")
        return None

    def box_of_screen(self, x=0, y=0, to_x=1.0, to_y=1.0, width=0.0, height=0.0,
                      name=None, hcenter=False, vcenter=False, confidence=1.0):
        """比例统一四舍五入到 3 位小数后交给基类。"""
        rounded = tuple(_round_ratio(value) for value in (x, y, to_x, to_y))
        return super().box_of_screen(
            *rounded, width=width, height=height, name=name,
            hcenter=hcenter, vcenter=vcenter, confidence=confidence)

    def box_of_screen_scaled(self, original_screen_width, original_screen_height,
                             x_original, y_original, to_x=0, to_y=0,
                             width_original=0, height_original=0, name=None,
                             hcenter=False, vcenter=False, confidence=1.0):
        rounded = tuple(_round_ratio(value) for value in
                        (x_original, y_original, to_x, to_y))
        return super().box_of_screen_scaled(
            original_screen_width, original_screen_height, *rounded,
            width_original=width_original, height_original=height_original,
            name=name, hcenter=hcenter, vcenter=vcenter, confidence=confidence)

    def load_config(self):
        """汇总继承声明；键和值迁移只由 BaseTask 执行一次。"""
        for name in ("config_key_migrations", "config_value_migrations"):
            merged = {}
            for owner in reversed(type(self).__mro__):
                merged.update(owner.__dict__.get(name, {}))
            setattr(self, name, merged)
        return super().load_config()

    def get_game_hwnd(self) -> int:
        """按配置查找游戏窗口，缺失时取执行器持有的句柄。"""
        hwnd = find_game_hwnd(app_config.get("windows", {}))
        if hwnd:
            return hwnd
        manager = getattr(getattr(self, "executor", None), "device_manager", None)
        return getattr(getattr(manager, "hwnd_window", None), "hwnd", 0)

    def loop(self, time_out=10.0, yield_frame=True, raise_if_time_out=True):
        """保留 time_out 及异常实例/类型兼容，所有预算使用继承的活动时钟。"""
        deadline = self.active_time() + time_out if time_out > 0 else None
        while self.enabled:
            self._wait_if_paused()
            if deadline is not None and self.active_time() >= deadline:
                self._check_exit()
                if not raise_if_time_out:
                    return
                if isinstance(raise_if_time_out, Exception):
                    raise raise_if_time_out
                if isinstance(raise_if_time_out, type) and issubclass(raise_if_time_out, Exception):
                    raise raise_if_time_out("循环等待超时。")
                raise TimeoutError("循环等待超时。")
            yield self.next_frame() if yield_frame else None
            self.exit_event.wait(0.01)
        self._check_exit()
