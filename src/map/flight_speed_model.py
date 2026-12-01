"""镜头巡航本次速度先验：面板比例 + 合格直航位移，保持证据/时间边界。

HUD是标称面板数，不是地图单位/秒。本模型以既有控制器速度为基线，
只利用相对变化，不改用户配置或WASD模型，也不校准镜头符号。
更新从处理完成起生效；安全上界不会因降速/过期而收窄。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import statistics


def number(value, lo=0., hi=1e12):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not lo <= value <= hi):
        raise ValueError('飞行速度证据数值非法')
    return float(value)


@dataclass(frozen=True)
class SpeedState:
    effective_at: float
    panel_at: float | None
    panel_ratio: float
    motion_gain: float
    upper_speed: float
    source: str


class FlightSpeedModel:
    """纯内存先验时间线；不读屏、不发输入、不持久化。"""
    PANEL_MAX_AGE = 15.
    PANEL_CONFIRM_MAX_GAP = 31.  # 兼容原HUD最高30s采样周期，但不接受任意久远的确认。
    FRAME_MAX_AGE = .75

    def __init__(self, prior_speed, panel_prior, *, started_at):
        self.prior_speed = number(prior_speed, .01, 1e5)
        self.panel_prior = number(panel_prior, 1., 9999.)
        self._base_upper = self.prior_speed*1.15
        self._action_upper = 0.
        self.states = deque([SpeedState(number(started_at), None, 1., 1.,
            self._base_upper, 'configured_mileage_prior')], maxlen=256)
        self._capture_watermark = None
        self._pending = None
        self._motion_samples = deque(maxlen=9)
        self._motion_last_end = None
        self.last_panel = None
        self.last_rejection = None
        self.events = []

    def _event(self, event, at, **values):
        self.events.append(dict(event=event, at=at, **values))
        if len(self.events) > 128:
            del self.events[:64]

    def state_at(self, at):
        at = number(at)
        if at < self.states[0].effective_at:
            # 已消费区间保存在MotionSlice，截断的时间线不能用未来状态反推。
            raise ValueError('速度时间线已截断或查询早于本次起点')
        return next(s for s in reversed(self.states) if s.effective_at <= at)

    def ratio_at(self, at, state=None):
        at = number(at)
        state = state or self.state_at(at)
        if state.panel_at is None or at-state.panel_at >= self.PANEL_MAX_AGE:
            return 1.
        return state.panel_ratio

    def nominal_at(self, at):
        return self.prior_speed*self.ratio_at(at)

    def speed_at(self, at):
        state = self.state_at(at)
        return self.prior_speed*self.ratio_at(at, state)*state.motion_gain

    def upper_at(self, at):
        # 上界属于各段历史；动作预留只在独立停稳后解除，不回改旧段。
        return self.state_at(at).upper_speed

    def changes_between(self, start, end):
        start, end = number(start), number(end)
        if end < start:
            raise ValueError('速度积分时间范围倒置')
        self.state_at(start)
        points = {start, end}
        for state in self.states:
            if start < state.effective_at < end:
                points.add(state.effective_at)
            expiry = state.panel_at+self.PANEL_MAX_AGE if state.panel_at is not None else None
            if expiry is not None and start < expiry < end:
                points.add(expiry)
        return sorted(points)

    def _append(self, now, panel_at, ratio, gain, source):
        old = self.states[-1]
        self._base_upper = max(self._base_upper, self.prior_speed*max(1., ratio)*gain*1.15)
        upper = max(old.upper_speed, self._base_upper, self._action_upper)
        self.states.append(SpeedState(now, panel_at, ratio, gain, upper, source))

    def _fresh_times(self, captured_at, now):
        return (0 <= now-captured_at <= self.FRAME_MAX_AGE
                and now >= self.states[-1].effective_at)

    def reserve_upper(self, upper, *, now, source):
        """动作前声明更宽的未来安全先验；不提高名义速度，不回改已消费区间。"""
        upper,now=number(upper,.01,1e5),number(now)
        if now<self.states[-1].effective_at:
            raise ValueError('速度上界不能追溯生效')
        old=self.states[-1]
        self._action_upper=max(self._action_upper,upper)
        if upper>old.upper_speed:
            self.states.append(SpeedState(now,old.panel_at,old.panel_ratio,old.motion_gain,upper,source))
            self._event('action_speed_upper_reserved',now,speed_upper_world=upper,source=source,
                        nominal_speed_changed=False,actual_speed_verified=False)

    def release_action_upper(self, *, now):
        """仅调用者已取得独立停稳证据后释放动作先验；历史切片/既有HUD上界不变。"""
        now=number(now)
        if now<self.states[-1].effective_at:
            raise ValueError('动作速度上界不能追溯解除')
        if not self._action_upper:
            return
        old=self.states[-1]
        self._action_upper=0.
        self.states.append(SpeedState(now,old.panel_at,old.panel_ratio,old.motion_gain,
                                      self._base_upper,'stationary_after_sprint'))
        self._event('action_speed_upper_released',now,speed_upper_world=self._base_upper,
                    independent_stationary=True,historical_bounds_unchanged=True)

    def observe_panel(self, value, captured_at, *, now, satiety=None):
        try:
            value = number(value, 1., 9999.)
            captured_at, now = number(captured_at), number(now)
        except ValueError:
            self.last_rejection = 'invalid_panel_evidence'
            return False
        if (not self._fresh_times(captured_at, now)
                or self._capture_watermark is not None and captured_at <= self._capture_watermark):
            self.last_rejection = 'stale_or_repeated_panel'
            return False
        self._capture_watermark = captured_at
        ratio = value/self.panel_prior
        if not .4 <= ratio <= 1.6:
            self._pending = None
            self.last_rejection = 'panel_ratio_outlier'
            return False
        old = self.states[-1]
        previous = self.ratio_at(now, old)
        if abs(ratio/previous-1.) > .15:
            pending = self._pending
            self._pending = (captured_at, ratio)
            if (pending is None or not .2 <= captured_at-pending[0] <= self.PANEL_CONFIRM_MAX_GAP
                    or abs(ratio/pending[1]-1.) > .05):
                self.last_rejection = 'panel_change_needs_confirmation'
                # 大幅提速尚未确认也先提高未来安全包络；名义速度不变，防止低估盲飞距离。
                upper = self.prior_speed*ratio*max(1., old.motion_gain)*1.15
                self._base_upper=max(self._base_upper,upper)
                if upper > old.upper_speed:
                    self.states.append(SpeedState(now, old.panel_at, old.panel_ratio,
                        old.motion_gain, upper, old.source))
                    self._event('speed_panel_safety_upper', now, captured_at=captured_at,
                        panel_value=value, speed_upper_world=upper, nominal_speed_changed=False,
                        panel_change_confirmed=False)
                return False
        self._pending = None
        context_changed = abs(ratio/old.panel_ratio-1.) > .05
        resumed = old.panel_at is not None and now-old.panel_at >= self.PANEL_MAX_AGE
        if context_changed or resumed:
            self.reset_motion_windows('panel_ratio_changed_or_resumed')
        # 工况变化时旧位移增益可能已经吸收了尚未采到的面板变化，不能再乘一遍。
        gain = 1. if context_changed else old.motion_gain
        self.last_panel = dict(value=value, captured_at=captured_at, observed_at=now, satiety=satiety)
        self._append(now, captured_at, ratio, gain, 'HUD_panel_ratio_prior')
        self.last_rejection = None
        self._event('speed_panel_accepted', now, captured_at=captured_at,
            panel_value=value, panel_baseline=self.panel_prior, panel_ratio=ratio,
            speed_world_per_second=self.speed_at(now), source='HUD_panel_ratio_prior',
            actual_speed_verified=False, relative_gain_reset=context_changed)
        return True

    def reset_motion_windows(self, reason):
        self._motion_samples.clear()
        self._motion_last_end = None
        # 已有本次有界增益保留，下一次学习必须重新取得三个同直航窗。

    def observe_motion_speed(self, speed, start_at, end_at, *, now):
        """调用者已证明同W/稳态箭头/细纹理/小残差，至少三个非重叠窗。"""
        try:
            speed = number(speed, .01, 1e5)
            start_at, end_at, now = number(start_at), number(end_at), number(now)
            if (end_at-start_at < 1.5-1e-6 or not self._fresh_times(end_at, now)
                    or self._motion_last_end is not None and start_at < self._motion_last_end-1e-6):
                self.last_rejection = 'invalid_or_overlapping_motion_window'
                return False
            if self._pending is not None:
                if now-self._pending[0] > self.PANEL_CONFIRM_MAX_GAP:
                    self._pending = None
                else:
                    self.last_rejection = 'pending_panel_change_no_motion_learning'
                    return False
            current = self.states[-1]
            if current.panel_at is not None and now-current.panel_at >= self.PANEL_MAX_AGE:
                self.last_rejection = 'stale_panel_no_relative_gain_learning'
                return False
            points = self.changes_between(start_at, end_at)
            for a in points[:-1]:
                state = self.state_at(a)
                if state.panel_at is not None and a-state.panel_at >= self.PANEL_MAX_AGE:
                    self.last_rejection = 'stale_panel_no_relative_gain_learning'
                    return False
            nominal = sum(self.nominal_at(a)*(b-a) for a,b in zip(points, points[1:]))/(end_at-start_at)
        except ValueError:
            self.last_rejection = 'invalid_motion_evidence'
            return False
        gain = speed/nominal
        self._motion_last_end = end_at
        if not .6 <= gain <= 1.4:
            self._motion_samples.clear()
            self.last_rejection = 'relative_speed_outlier'
            return False
        self._motion_samples.append((end_at, gain))
        samples = [g for t,g in self._motion_samples if end_at-t <= 15.]
        if len(samples) < 3:
            self.last_rejection = 'relative_speed_needs_three_windows'
            return False
        median = statistics.median(samples)
        consistent = [g for g in samples if abs(g-median) <= .12*median]
        if len(consistent) < 3:
            self.last_rejection = 'relative_speed_inconsistent'
            return False
        old = self.states[-1]
        gain = max(.6, min(1.4, max(old.motion_gain*.9,
                   min(old.motion_gain*1.1, statistics.median(consistent)))))
        self._append(now, old.panel_at, old.panel_ratio, gain, 'HUD_ratio+steady_relative_motion')
        self.last_rejection = None
        self._event('relative_speed_gain_updated', now, captured_at=end_at,
            motion_gain=gain, measured_relative_speed=speed, samples=len(consistent),
            speed_world_per_second=self.speed_at(now), absolute_calibration=False)
        return True

    def snapshot(self, now):
        state = self.state_at(now)
        fresh = state.panel_at is not None and 0 <= now-state.panel_at < self.PANEL_MAX_AGE
        source = state.source if fresh or state.panel_at is None else 'stale_HUD_mileage_prior'
        return dict(prior_speed_world=self.prior_speed, panel_prior=self.panel_prior,
            speed_world_per_second=self.speed_at(now), speed_upper_world=self.upper_at(now),
            panel_ratio=self.ratio_at(now), panel_fresh=fresh, motion_gain=state.motion_gain,
            source=source, last_panel=self.last_panel, last_rejection=self.last_rejection,
            nonoverlapping_motion_windows=len(self._motion_samples), actual_speed_verified=False)
