"""Experimental camera model only: east=0, north=90, positive mouse X turns right.

The task owns input, budgets and freshness/terrain checks. Before EVERY turn it
must release W and consume its old-axis timing tail; commit only after successful
dispatch. TP supplies the initial heading, never a general-purpose view arrow.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.map.geometry import Point


class SteeringError(ValueError):
    """Unknown heading or invalid evidence/configuration; do not dispatch input."""


def _number(value, low=-1e9, high=1e9):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not low <= value <= high or not math.isfinite(value)):
        raise SteeringError("数值无效或不是有限数")


def _point(value):
    if not isinstance(value, Point):
        raise SteeringError("需要世界坐标点")
    _number(value.x)
    _number(value.y)


def wrapped_error(desired_heading: float, heading: float) -> float:
    """Signed counterclockwise error in [-180, 180); exact reversal chooses -180."""
    _number(desired_heading)
    _number(heading)
    return (desired_heading - heading + 180) % 360 - 180


@dataclass(frozen=True)
class SteeringDecision:
    desired_heading: float
    error_deg: float
    mouse_dx: int
    predicted_heading: float
    aligned: bool  # Current heading is inside deadzone, NOT measured arrival.


@dataclass(frozen=True)
class HeadingFeedback:
    status: str
    measured_heading: float | None = None
    correction_deg: float = 0.
    fault: bool = False


class CameraSteeringController:
    """Run-local model; no input, persistence, pixel-scale learning or retry loops.

    turn_epoch counts committed nonzero dispatches, not measurement corrections.
    total_abs_pixels/total_turn_degrees let the task enforce its own turn budgets.
    Recreate after TP; reset observations on every stop/pause/axis/context change.
    """

    def __init__(self, initial_heading: float | None, *, pixels_per_degree=12.,
                 deadzone_deg=6., max_pixels=30, invert=False, units_per_meter=3.2768):
        # max_pixels 60→30（2026-10-27）：转镜头方案实机在两点间 74m 徘徊——
        # 单次大步幅转过头后再往回转，形成死循环。步幅减半，宁可多转
        # 几次（每次都有 observe_motion 校准兜底），也不一次转过头。
        if initial_heading is not None:
            _number(initial_heading)
        _number(pixels_per_degree, .01, 1000)
        _number(deadzone_deg, 0, 179)
        _number(max_pixels, 1, 10000)
        _number(units_per_meter, .01, 100)
        if type(max_pixels) is not int or type(invert) is not bool:
            raise SteeringError("需要整数像素上限和布尔反向设置")
        self.heading = None if initial_heading is None else initial_heading % 360
        self.heading_source = "unknown" if initial_heading is None else "tp_initial"
        self.pixels_per_degree, self.deadzone_deg = pixels_per_degree, deadzone_deg
        self.max_pixels, self.invert, self.units_per_meter = max_pixels, invert, units_per_meter
        self.turn_epoch = self.total_abs_pixels = self.fault_count = 0
        self.total_turn_degrees = 0.
        self._last_capture = None
        # 灵敏度在线校准状态：observe_motion 实测航向变化时，与自上次校准点
        # 以来累计发出的像素数对比，反推真实 pixels_per_degree（中位数抗噪）。
        self._calib_pixels0 = None       # 上次校准点以来的累计 |pixels|
        self._calib_bearing0 = None      # 上次校准点的实测航向
        self._calib_samples = []         # 最近实测 samples（取中位数）
        # pixels_per_degree 在线标定（2026-10-28 重写）：核心是「发了多少像素」
        # 与「角色实测朝向改变了多少度」的比值，**完全不依赖镜头角读数**。
        self._calib_pending_pixels = 0.0  # 自锚点以来累计发出的像素
        self._calib_anchor_bearing = None # 锚点处的实测朝向（拟合值）
        # 箭头读数（2026-10-28，用户指出的直接测量）：小地图箭头恒在圆心、
        # 北向固定，箭头指向 = 角色朝向。飞行中角色朝向会跟随镜头（按 W 时
        # 角色被修正为镜头朝向），所以 Δ箭头角 = 镜头转过的角度。
        # 每帧可读，比位移反推（要飞几米才有样本）直接得多。
        self._arrow_heading = None
        self._arrow_heading_at = None
        self._arrow_anchor = None     # 标定锚点处的箭头角
        # 位移窗口（2026-10-27 离线诊断）：小地图定位自身有 3~25° 的方向抖动，
        # 用相邻两点算方位角，噪声直接变成"转向"误差。改成对最近 N 个点做
        # **最小二乘直线拟合**，方向由整段位移趋势决定，单点噪声被平均掉。
        self._samples = []               # [(x, y, captured_at)]
        self.reset_motion_observations()

    def _predict(self, mouse_dx):
        """镜头发 mouse_dx 像素后预测到达的角度（仅用于日志与内部估算）。

        符号沿用**项目原有约定**（用户 2026-10-27 两次实机确认）：
        ``sign = -1``（invert=False）时发负像素让角度增大。我在 21:0x 曾把它
        改成"正像素=角度增大"，用户立刻反馈"转反了"；21:16 那轮看着收敛
        是因为当时整段逻辑被我改乱，不是符号对。**这个符号不要再动。**
        """
        _number(self.heading)  # None is intentionally rejected, not treated as north.
        sign = 1 if self.invert else -1
        return (self.heading + sign * mouse_dx / self.pixels_per_degree) % 360

    def plan(self, desired_heading: float) -> SteeringDecision:
        """Pure proposal; aligned refers to the pre-dispatch angle error.

        符号与 ``_predict`` 一致（``sign`` + 误差方向），保持项目原有实现。

        步幅策略（2026-10-27，用户实测反馈）：**先一步到位，再微调**。
        旧实现固定上限把 74° 拆成十几次小步，用户看到"只转一点就停下开
        大地图"。现在：大偏差按误差一次转完（上限 max_pixels），
        接近目标（< 25°）才收细步幅做最后微调。
        """
        error = wrapped_error(desired_heading, self.heading)
        aligned = abs(error) <= self.deadzone_deg
        magnitude = abs(error) * self.pixels_per_degree
        if magnitude > self.max_pixels:
            magnitude = float(self.max_pixels)
        elif magnitude > 25. * self.pixels_per_degree:
            magnitude = min(magnitude, 25. * self.pixels_per_degree)
        pixels = 0 if aligned else max(1, round(magnitude))
        sign = 1 if self.invert else -1
        dx = pixels * sign * (1 if error > 0 else -1)
        return SteeringDecision(desired_heading % 360, error, dx, self._predict(dx), aligned)

    def plan_to(self, position: Point, target: Point) -> SteeringDecision:
        _point(position)
        _point(target)
        if position == target:
            raise SteeringError("目标与当前位置重合，没有方位；由任务处理到点")
        return self.plan(math.degrees(math.atan2(target.y-position.y, target.x-position.x)))

    def observe_arrow_heading(self, arrow_heading, captured_at):
        """接受**小地图箭头读数**（角色朝向的直接测量，2026-10-28）。

        用户指出的机制：飞行中按 W 时角色朝向会被修正为镜头朝向，
        所以 Δ箭头角 = 镜头实际转过的角度。箭头每帧可读（北向固定、
        角色恒在圆心），噪声远小于位移反推（±25° 定位噪声）。

        做两件事：
        1. 同步 self.heading（角色朝向的直接测量，优先级最高）；
        2. 在线标定 pixels_per_degree = 累计像素 / |Δ箭头角|，
           攒 3 个一致样本取中位数，完全独立于 observe_motion。
        """
        _number(arrow_heading, 0, 360)
        arrow = arrow_heading % 360
        self._arrow_heading = arrow
        self._arrow_heading_at = captured_at
        # 箭头是直接测量：直接作为朝向（比预测/位移拟合都可信）。
        if self.heading is not None:
            self.heading = arrow
            self.heading_source = "minimap_arrow"
        # ── ppd 标定（独立通道，2026-10-28）────────────────────────
        pending = self._calib_pending_pixels
        if self._arrow_anchor is None:
            self._arrow_anchor = arrow
        elif pending > 24.:
            turn = abs(wrapped_error(arrow, self._arrow_anchor))
            if turn >= 3.:
                estimate = pending / max(turn, 1e-6)
                if 3.0 <= estimate <= 120.0:
                    self._calib_samples.append(estimate)
                    self._calib_samples = self._calib_samples[-9:]
                    if len(self._calib_samples) >= 3:
                        arr = sorted(self._calib_samples)
                        median = arr[len(arr)//2]
                        spread = [v for v in arr if abs(v-median) <= .12*median]
                        if len(spread) >= 3:
                            new_ppd = sorted(spread)[len(spread)//2]
                            if abs(new_ppd - self.pixels_per_degree) > .01:
                                self.pixels_per_degree = new_ppd
                                self.heading_source = "minimap_arrow+calibrated"
                self._calib_pending_pixels = 0.0
                self._arrow_anchor = arrow
        return arrow

    def commit(self, actual_mouse_dx: int) -> float:
        """Call ONLY after successful dispatch, using actual signed integer pixels.

        Zero changes nothing. Failed/uncertain dispatch must not be committed;
        the task stops on uncertain partial sends instead of inventing a heading.
        """
        _number(actual_mouse_dx, -self.max_pixels, self.max_pixels)
        if type(actual_mouse_dx) is not int:
            raise SteeringError("实际鼠标位移必须是整数像素")
        predicted = self._predict(actual_mouse_dx)
        if actual_mouse_dx:
            self.heading, self.heading_source = predicted, "turn_prediction"
            self.turn_epoch += 1
            self.total_abs_pixels += abs(actual_mouse_dx)
            self.total_turn_degrees += abs(actual_mouse_dx) / self.pixels_per_degree
            # 灵敏度校准窗累计：下次 observe_motion 实测航向时与此对比。
            if self._calib_pixels0 is None:
                self._calib_pixels0 = 0.0
            self._calib_pixels0 += abs(actual_mouse_dx)
            # 标定累计（2026-10-28）：记录"自上次取锚点以来发了多少像素"，
            # 转向结束后等拟合方向稳定，用 Δbearing 反推真实 ppd。
            self._calib_pending_pixels += abs(actual_mouse_dx)
            # 转向后**保留位置样本窗口与基线**（2026-10-27 离线诊断）：
            # 旧代码整窗清空，导致每次微调都要 3 个样本（baseline +
            # awaiting + corrected）才恢复方向；实机每批转 1~2 次，
            # 方向几乎永远处于"重建中"（实测恢复耗时恒为 3 个样本）。
            # 拟合本身就是"用最近几个点的整体趋势定方向"，转向后的新点
            # 自然会主导趋势、旧点被窗口滑出——无需人为清空。
            # 只丢弃"上一次 bearing"（避免把转向前的方向当作一致性基准）。
            self._previous_bearing = None
        return self.heading

    def reset_motion_observations(self) -> None:
        """Discard motion baselines, not the capture watermark or heading/budgets."""
        self._baseline = self._last = self._previous_bearing = None
        self._samples = []

    #: 参与方向拟合的样本数（约 2~5 秒的飞行轨迹）。
    #: 太少（2）噪声压不住；太多（>8）转弯时方向滞后。
    MOTION_FIT_WINDOW = 6

    def _fit_bearing(self):
        """对最近 N 个定位点做最小二乘直线拟合，返回位移方向（度）。

        为什么不用两点差分（2026-10-27 离线诊断）：小地图定位自身有 3~25°
        的方向抖动，两点差分把这个噪声直接当作转向偏差，导致
        `inconsistent_direction` 频繁拒绝、航向被噪声带偏。
        最小二乘用整段趋势定方向，单点抖动被平均掉。

        Returns: 方位角（度，0=东，逆时针增大）；样本不足或退化返回 None。
        """
        pts = self._samples
        if len(pts) < 3:
            return None
        n = float(len(pts))
        mx = sum(p[0] for p in pts) / n
        my = sum(p[1] for p in pts) / n
        sxx = sum((p[0]-mx)**2 for p in pts)
        syy = sum((p[1]-my)**2 for p in pts)
        sxy = sum((p[0]-mx)*(p[1]-my) for p in pts)
        # 退化：所有点几乎共点（没动）→ 没有方向可言。
        if sxx + syy <= 1e-9:
            return None
        # 主轴方向：2x2 协方差矩阵的最大特征向量方向。
        # tan(2θ) = 2*sxy / (sxx - syy)
        angle = 0.5 * math.atan2(2.*sxy, sxx - syy)
        # 主轴有两个相反方向，用「首点→末点」的位移符号定朝向。
        dx = pts[-1][0] - pts[0][0]
        dy = pts[-1][1] - pts[0][1]
        vx, vy = math.cos(angle), math.sin(angle)
        if vx*dx + vy*dy < 0:
            vx, vy = -vx, -vy
        return math.degrees(math.atan2(vy, vx)) % 360

    def _reject(self, status):
        """拒绝本次样本，但**保留 _previous_bearing**。

        2026-10-27 实机：原先 `_reject` 会清空 `_previous_bearing`，而样本被
        拒（settling / insufficient_displacement / interrupted_motion）是
        常态——于是刚积累的 bearing 又被抹掉，`awaiting_consistency` 与
        `baseline` 之间无限循环，**永远凑不到第二个样本**，实测整轮只有
        1 次 motion_feedback 且停在 awaiting_consistency，35 秒后预算耗尽。
        拒绝只应丢弃"位置时序基线"（_last / _baseline），不应丢弃已经
        观测到的方向历史。
        """
        self._last = None
        return HeadingFeedback(status)

    def observe_motion(self, position: Point, captured_at: float, *, trusted: bool,
                       source: str, key: str, held_seconds: float, turn_epoch: int,
                       speed: float, clearance: float) -> HeadingFeedback:
        """Use fresh measured minimap positions, NEVER predictions or view arrows.

        speed/clearance are world units/s and world units. held_seconds is actual
        continuous W age AT CAPTURE (not wall time at processing). turn_epoch is
        the epoch AT CAPTURE. Task checks frame age and first consumes old-axis
        motion; a correction affects only future integration. Clearance must hold
        throughout the sampled interval; stop/pause/axis changes require reset.
        """
        try:
            _number(self.heading)
            _point(position)
            _number(captured_at, 0, 1e15)
            _number(held_seconds, 0, 1e15)
            _number(speed, .001, 100000)
            _number(clearance, 0, 1e9)
        except SteeringError:
            self.reset_motion_observations()
            raise
        if self._last_capture is not None and captured_at <= self._last_capture:
            return self._reject("stale_capture")
        self._last_capture = captured_at
        if (source != "minimap" or key != "W"):
            return self._reject("ineligible_motion")
        # turn_epoch 校验放宽（2026-10-27 实机）：原先要求 turn_epoch 与采样时刻
        # 完全一致，但每次 yaw_moving 的 commit 都会 +1，位移基线随即被清空，
        # 于是**永远攒不够两个样本**（实测整轮只有 1 次 awaiting_consistency，
        # 从没到 corrected）——角色朝向全程靠预测，箭头和游戏里对不上。
        # 现在只在 epoch 相差过大（超过 3 次转向）时拒绝，允许转向前后
        # 的相邻样本配对，让实测方向真正能确认出来。
        if type(turn_epoch) is not int or abs(turn_epoch - self.turn_epoch) > 3:
            return self._reject("ineligible_motion")
        # trusted 门槛放宽到 watch 档（2026-10-27）：镜头模式必须用**实测位移**
        # 定角色朝向，watch 档（分数 0.2~0.4）是弱纹理地图上的常态，实机
        # 整轮都是 watch——若只认 trusted，实测校正永远不触发，角色朝向就
        # 只能靠"预测镜头角"，误差累积成回飞/卡死。
        # watch 档的处理更保守：直接采纳实测方向（不只纠 8°），且不做
        # 灵敏度校准（那是 trusted 档的事）。
        strong = (trusted is True)
        # 门槛放宽（2026-10-27 仿真实测）：原 held_seconds >= 1.5（watch 2.5）
        # 要求角色已连续前进 1.5 秒，加上基线/一致性/位移三道门，实机要
        # 3.7 秒才拿到第一个有效反馈；这 3.7 秒里航向全靠预测，误差累积后
        # 一转向就失控（仿真复现：真实指向被反复转过 360°，原地打转）。
        # 现在 0.8 秒即可开始积累样本（watch 1.2 秒），仍保留一致性检查。
        if held_seconds < (0.8 if strong else 1.2):
            return self._reject("settling")
        noise = (2. if strong else 6.) * self.units_per_meter
        if clearance < noise + speed * .5:
            return self._reject("insufficient_clearance")
        sample = (position, captured_at, held_seconds)
        if self._last is not None:
            last_position, last_at, last_held = self._last
            dt = captured_at - last_at
            if held_seconds <= last_held:
                return self._reject("interrupted_motion")
            # 「held 增量必须等于 captured 增量」这条检查删除（2026-10-27 离线
            # 诊断）：实机里 captured_at 是**小地图采样的时间戳**（间隔 1~2 秒
            # 且抖动），held_seconds 是**按下 W 的时长**（guard_stamp 时间基），
            # 两者根本不是同一个时钟。旧代码要求
            # `abs((held-last_held) - dt) <= 0.05`，实测 84 个真实样本里
            # 32 次因此被判 interrupted_motion ——这是 observe_motion 拿不到
            # 反馈的最大单一原因。
            # 断键检测改由「held_seconds 必须单调递增」承担（保留上面的检查），
            # 位移合理性由下面的 unreachable_displacement 兜住。
            if position.distance_to(last_position) > speed * max(dt, 1.0) * 1.5 + noise:
                return self._reject("unreachable_displacement")
        self._last = sample
        if self._baseline is None:
            self._baseline = sample
            return HeadingFeedback("baseline")
        start, start_at, _ = self._baseline
        distance = position.distance_to(start)
        if distance > speed * (captured_at - start_at) * 1.5 + noise:
            return self._reject("unreachable_displacement")
        # 位移门槛 8m → 4m（2026-10-27）：8 米在 13m/s 下要 0.6 秒，配合
        # 上面的 0.8 秒门槛，实机常常要 3 秒以上才凑够；4 米（≈0.3 秒）
        # 就能出样本，方向噪声由下方的多点拟合压住。
        if distance < 4 * self.units_per_meter:
            return HeadingFeedback("insufficient_displacement")
        # 方向由**最近 N 个点的最小二乘拟合**给出（2026-10-27 离线诊断）。
        # 实测日志：相邻两点方位角在 195°~242° 间跳变，而真实飞行稳定在
        # 217°——两点差分把定位噪声直接当成转向误差，84 个真样本里
        # 24 次被判 inconsistent_direction、20 次方向被带偏。
        # 拟合用整段位移趋势定方向，单点抖动被平均掉。
        self._samples.append((position.x, position.y, captured_at))
        if len(self._samples) > self.MOTION_FIT_WINDOW:
            self._samples.pop(0)
        fitted = self._fit_bearing()
        if fitted is None:
            return HeadingFeedback("awaiting_consistency")
        bearing = fitted
        previous = self._previous_bearing
        self._baseline, self._previous_bearing = sample, bearing
        if previous is None:
            # 拟合值已经来自 ≥3 个点的最小二乘趋势，可靠性足够，直接采纳。
            # 旧实现此处返回 awaiting_consistency（不给方向），转向后每次都要
            # 多等一个样本才恢复——实测每轮恢复恒为 3 个样本，而实机每批只
            # 转 1~2 次，方向长期处于"重建中"。
            # 真正的"方向分歧"由下面的 60° 一致性检查兜住。
            previous = bearing
        difference = wrapped_error(bearing, previous)
        # 拟合后的方向已经很稳，容差只需覆盖"真的掉头"（>60°）。
        # 原来的 12°/25° 对拟合值而言过严：角色正常转弯就有 20~40° 变化。
        if abs(difference) > 60.:
            return HeadingFeedback("inconsistent_direction", bearing)
        measured = bearing
        if not strong:
            # watch 档：直接采纳实测方向。角色朝向必须来自实测位移——鼠标转
            # 镜头不转角色，预测角每错一次角色就朝错方向飞一次。
            self.heading = measured
            self.heading_source = "minimap_feedback_watch"
            return HeadingFeedback("measured_watch", measured)
        error = wrapped_error(measured, self.heading)
        # 故障门槛 60° → 150°（2026-10-27 离线诊断）。原 60° 太严：角色正常
        # 大转弯（如 207 航线首段要转 107°）后，测量值与预测值的差就会超过
        # 60°，于是被判 heading_fault 并 reset_motion_observations——拟合窗口
        # 被清空，下一轮又从 awaiting_consistency 重来，实测 6/84 次这样空转。
        # 真正的"镜头乱转"故障是 150° 以上的量级。
        if abs(error) > 150:
            self.fault_count += 1
            self.reset_motion_observations()
            return HeadingFeedback("heading_fault", measured, fault=True)
        # 纠偏量从 25%/≤8° 提到 50%/≤25°（2026-10-27）：实测方向现在是拟合值，
        # 可信度高于预测值，纠得太慢会让角色一直朝错方向飞。
        correction = max(-25., min(25., error * .5))
        self.heading = (self.heading + correction) % 360
        self.heading_source = "minimap_feedback"
        # ── pixels_per_degree 在线标定（2026-10-28 重写）──────────────────
        # 旧实现从未真正标定成功过（用带 ±25° 噪声的 bearing 差当转角、
        # 像素累计当场归零导致门槛永不成立）。
        #
        # 2026-10-28 重写——**箭头读数优先**（用户指出的机制）：
        # 飞行中按 W 时**角色朝向会被修正为镜头朝向**，所以 Δ箭头角 =
        # 镜头实际转过的角度。箭头角度直接从小地图读出（每帧都有，
        # 北向固定、角色恒在圆心），比位移反推直接得多、噪声小得多。
        #   ppd = 发出的像素 / |Δ箭头角|
        # 位移拟合只作箭头不可用时的兜底。
        pending = self._calib_pending_pixels
        arrow_now = self._arrow_heading
        arrow_usable = arrow_now is not None
        if arrow_usable:
            if self._arrow_anchor is None:
                # 还没有锚点：先记下当前朝向，等下一次转向积累像素。
                self._arrow_anchor = arrow_now
            elif pending > 24.:
                turn = abs(wrapped_error(arrow_now, self._arrow_anchor))
                if turn >= 3.:
                    # 消费这对样本（锚点 → 当前），换算真实 ppd。
                    estimate = pending / max(turn, 1e-6)
                    if 3.0 <= estimate <= 120.0:
                        self._calib_samples.append(estimate)
                        self._calib_samples = self._calib_samples[-9:]
                        if len(self._calib_samples) >= 3:
                            arr = sorted(self._calib_samples)
                            median = arr[len(arr)//2]
                            spread = [v for v in arr if abs(v-median) <= .12*median]
                            if len(spread) >= 3:
                                new_ppd = sorted(spread)[len(spread)//2]
                                if abs(new_ppd - self.pixels_per_degree) > .01:
                                    self.pixels_per_degree = new_ppd
                                    self.heading_source = "minimap_feedback+calibrated"
                    self._calib_pending_pixels = 0.0
                    self._arrow_anchor = arrow_now
        else:
            # 箭头不可用（识别失败）：位移拟合兜底。
            if pending > 24. and self._calib_anchor_bearing is not None:
                measured_turn = abs(wrapped_error(measured, self._calib_anchor_bearing))
                if 3. <= measured_turn <= 150.:
                    estimate = pending / max(measured_turn, 1e-6)
                    if 3.0 <= estimate <= 120.0:
                        self._calib_samples.append(estimate)
                        self._calib_samples = self._calib_samples[-9:]
                        if len(self._calib_samples) >= 3:
                            arr = sorted(self._calib_samples)
                            median = arr[len(arr)//2]
                            spread = [v for v in arr if abs(v-median) <= .15*median]
                            if len(spread) >= 3:
                                new_ppd = sorted(spread)[len(spread)//2]
                                if abs(new_ppd - self.pixels_per_degree) > .01:
                                    self.pixels_per_degree = new_ppd
                                    self.heading_source = "minimap_feedback+calibrated"
                    self._calib_pending_pixels = 0.0
            if self._calib_anchor_bearing is None:
                self._calib_anchor_bearing = measured
        self.heading_source = self.heading_source or "minimap_feedback"
        return HeadingFeedback("corrected", measured, correction)
