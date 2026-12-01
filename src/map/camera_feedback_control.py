"""v2 实测反馈纯核；不读时钟、不发输入、不判定业务到达。

坐标/速度/加速度使用同一地图单位，角为 atan2 度，时间为同域单调秒。
适配器负责安全边界、镜头预测、实测速度质量及 W deadline 的独立执行。
max_hold_seconds 是一次授权的最晚松键时间，不是占空比；到期后须新实测。
几何捕获仅为当前位置在半径内的事实，不能替代外层到达证据。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

from src.map.geometry import Point
from src.map.camera_turn_geometry import build_hairpin_reference, build_turn_reference

VERSION = 'camera-feedback-control-v2'
TRACK, APPROACH, ROTATE_ACQUIRE, RECOVER = 'TRACK', 'APPROACH', 'ROTATE_ACQUIRE', 'RECOVER'


def wrap(angle: float) -> float:
    return (angle + 180.) % 360. - 180.


def _heading(x: float, y: float) -> float:
    return math.degrees(math.atan2(y, x)) % 360.


@dataclass(frozen=True)
class Config:
    cruise_speed: float = 8.
    acquire_speed: float = 1.5
    brake_deceleration: float = 1.5  # 必须是可信减速度下界
    acceleration_bound: float = 12.
    delay_seconds: float = .35  # 包括动作/采样响应延迟，不替代帧龄
    response_delay_seconds: float = .15  # 角色每次 W 的实际起转延迟
    min_response_window_seconds: float = .1
    min_resolvable_angle_deg: float = 5.  # 现有箭头模板的5°量化档，不要求跨越额外档位  # 角色角量化/噪声之上的最小可辨进展
    capture_radius: float = 3.
    switch_radius: float = 8.  # 仅用于有限端点参考切换，绝非到点证据
    corridor_radius: float = 15.
    turn_time_budget: float = 180.
    turn_distance_budget: float = 60.  # 实测轨迹累计长度，与走廊半径独立
    allow_s_brake: bool = False
    control_horizon: float = .1
    max_observation_age: float = 1.5
    entry_angle_deg: float = 10.
    role_rate_deg: float = 25.
    speed_hysteresis: float = .25
    lookahead: float = 12.
    lateral_damping: float = .8
    brake_speed_threshold: float = 3.
    brake_coast_seconds: float = .6
    brake_cooldown: float = 3.
    max_velocity_error: float = 2.


@dataclass(frozen=True)
class Reference:
    cursor: int
    start: Point
    end: Point
    next_heading_deg: float | None = None


@dataclass(frozen=True)
class Observation:
    now: float
    captured_at: float
    position: Point
    role_heading_deg: float
    camera_heading_deg: float  # 适配器预测值；不可当作角色实测值
    vx: float
    vy: float
    velocity_quality: str = 'measured'
    velocity_error: float = 0.
    w_held: bool = False
    brake_applied: bool = False
    position_measured: bool = True
    velocity_captured_at: float | None = None  # 拟合有效时刻，不是最新位置帧时刻
    position_error: float | None = None  # 原始位置误差声明；None表示适配器未提供
    velocity_window_started_at: float | None = None
    brake_completed_at: float | None = None  # executor确认，不能把请求当成已刹停


@dataclass(frozen=True)
class ControlState:
    cursor: int = -1
    phase: str = TRACK
    last_at: float | None = None
    last_capture: float | None = None
    last_position: Point | None = None
    acquire_goal: float | None = None
    corner_latched: bool = False
    turn_acquired: bool = False
    turn_started: float | None = None
    turn_origin: Point | None = None
    turn_distance: float = 0.
    release_at: float | None = None
    last_brake_at: float | None = None
    brake_requested: bool = False
    fault: str = ''
    hold_deadline: float | None = None  # 不可被后续观测滚动续期
    rearm_after: float | None = None  # 授权结束后的新观测才能批准下一次起步
    approach_distance: float = 0.  # 同向制动接近与角点内转向分别核算
    corner_progress: float = 0.  # 单调转向进展，不用每帧端点bearing重置
    path_index: int = -1
    path_radius: float | None = None
    path_offset: Point | None = None
    raw_turn_distance: float = 0.
    distance_anchor: Point | None = None
    turn_distance_upper: float = 0.
    fallback_stage: str = ''
    fallback_release_at: float | None = None
    fallback_goal: float | None = None
    fallback_budget_upper: float = 0.  # 授权运动与未确认滑行的速度时间账，不是噪声弦长
    fallback_index: int = 0
    fallback_entry: Point | None = None


@dataclass(frozen=True)
class Intent:
    heading_deg: float
    yaw_delta_deg: float
    hold_w: bool
    brake_s: bool
    target_speed: float
    phase: str
    reason: str
    geometric_captured: bool = False
    turn_acquired: bool = False
    cross_track: float = 0.
    lateral_velocity: float = 0.
    remaining_distance: float = 0.
    turn_elapsed: float = 0.
    turn_distance: float = 0.
    max_hold_seconds: float | None = None
    brake_at_deadline: bool = False  # 同次速度上界授权的制动，不能等下一次重识别
    path_index: int = -1
    raw_turn_distance: float = 0.
    turn_distance_lower: float = 0.
    turn_chord_error_upper: float = 0.  # 观测弦误差上端，不是连续轨迹路程上界
    velocity_age: float = 0.


def step(state: ControlState, o: Observation, ref: Reference,
         config: Config = Config()) -> tuple[ControlState, Intent]:
    """仅新实测帧推进状态；重复/过期帧不能续发 W 授权或自证速度。

    S 为独立意图：须先确认实际 W 已松开，且受允许配置、阈值和冷却限制。
    ROTATE_ACQUIRE 固定镜头目标，角色只能通过受速度反馈约束的 W 获取方向。
    """
    c = config
    s = state
    if o.brake_completed_at is not None:
        if not math.isfinite(o.brake_completed_at) or o.brake_completed_at > o.now:
            return s, Intent(o.camera_heading_deg % 360., 0., False, False, 0., RECOVER,
                             'invalid_brake_timestamp')
        if s.last_brake_at is None or o.brake_completed_at > s.last_brake_at:
            s = replace(s, last_brake_at=o.brake_completed_at, brake_requested=False)

    def stopped(reason: str, phase: str = RECOVER):
        # 缺测不续期、不重启已批准动作；executor仍独立执行原deadline及预授权S。
        if (reason in ('stale_or_predicted_position', 'untrusted_velocity') and
                s.fallback_stage and s.hold_deadline is not None and o.w_held and
                math.isfinite(o.now) and o.now < s.hold_deadline and not s.fault):
            return s, Intent(o.camera_heading_deg % 360., 0., True, False,
                             c.cruise_speed, ROTATE_ACQUIRE,
                             'fallback_existing_authorization_'+reason,
                             max_hold_seconds=s.hold_deadline-o.now,
                             brake_at_deadline=True)
        return s, Intent(o.camera_heading_deg % 360., 0., False, False, 0., phase, reason)

    scalars = (o.now, o.captured_at, o.position.x, o.position.y,
               o.role_heading_deg, o.camera_heading_deg, o.vx, o.vy, o.velocity_error)
    if not all(math.isfinite(v) for v in scalars):
        return stopped('invalid_observation')
    if o.captured_at > o.now or (s.last_at is not None and o.now <= s.last_at):
        return stopped('invalid_time_step')
    if s.last_capture is not None and o.captured_at <= s.last_capture:
        return stopped('duplicate_or_old_frame', s.phase)
    if o.now - o.captured_at > c.max_observation_age or not o.position_measured:
        return stopped('stale_or_predicted_position')
    if (o.velocity_quality not in ('measured', 'trusted') or
            not 0. <= o.velocity_error <= c.max_velocity_error):
        return stopped('untrusted_velocity')
    if min(c.acceleration_bound, c.brake_deceleration, c.control_horizon,
           c.lookahead, c.role_rate_deg) <= 0.:
        return stopped('invalid_config')
    if s.cursor != ref.cursor:
        s = ControlState(cursor=ref.cursor, last_brake_at=s.last_brake_at)
    distance = o.position.distance_to(ref.end)
    geometric = distance <= c.capture_radius
    dx, dy = ref.end.x-ref.start.x, ref.end.y-ref.start.y
    length = math.hypot(dx, dy)
    ux, uy = (dx/length, dy/length) if length > 1e-9 else (1., 0.)
    along = (o.position.x-ref.start.x)*ux+(o.position.y-ref.start.y)*uy
    cross = -(o.position.x-ref.start.x)*uy+(o.position.y-ref.start.y)*ux
    lateral = -o.vx*uy+o.vy*ux
    tangent = _heading(ux, uy)
    # 同一个 LOS 参考同时纳入横差和横速度阻尼，不能互相争抢镜头目标。
    measured_speed = math.hypot(o.vx, o.vy)
    observed_lag = max(0., o.now-(o.velocity_captured_at if o.velocity_captured_at is not None
                                      else o.captured_at))
    lookahead = max(c.lookahead, measured_speed*(observed_lag+c.response_delay_seconds+1.))
    correction = cross+(c.lateral_damping+observed_lag)*lateral
    goal = _heading(lookahead*ux+correction*uy, lookahead*uy-correction*ux)
    if along >= length-c.switch_radius or length < c.switch_radius:
        goal = _heading(ref.end.x-o.position.x, ref.end.y-o.position.y)
    speed = math.hypot(o.vx, o.vy)
    age = o.now-o.captured_at
    # 预测只提高上界；刹过/松键并不构成已停止的证据。
    velocity_at = o.captured_at if o.velocity_captured_at is None else o.velocity_captured_at
    if not math.isfinite(velocity_at) or velocity_at > o.captured_at:
        return stopped('invalid_velocity_timestamp')
    velocity_age = o.now-velocity_at
    # 窗口均速有效时刻与位置帧龄分开。未提供stamp的旧caller不声称窗口精度。
    upper = speed+o.velocity_error+(c.acceleration_bound*velocity_age if o.w_held else 0.)
    if o.brake_completed_at is not None and velocity_at < o.brake_completed_at:
        upper = max(upper, speed+o.velocity_error)
    position_error = 0. if o.position_error is None else o.position_error
    if not math.isfinite(position_error) or position_error < 0.:
        return stopped('invalid_position_error')
    stop_distance = upper*c.delay_seconds+upper*upper/(2.*c.brake_deceleration)
    segment_turn = 0. if ref.next_heading_deg is None else abs(wrap(ref.next_heading_deg-tangent))
    needs_stop = ref.next_heading_deg is None or segment_turn >= 30.
    near = distance <= stop_distance+c.switch_radius
    path = None
    fallback = False
    if segment_turn >= 60.:
        on = c.response_delay_seconds+math.sqrt(c.response_delay_seconds**2+
                                               2.*c.response_delay_seconds*.12)
        macro_angle = math.radians(c.role_rate_deg)*(on-c.response_delay_seconds)
        radius = (.5*c.acceleration_bound*on*on+c.acceleration_bound*on*.12)/macro_angle
        radius = s.path_radius if s.path_radius is not None else radius
        path = build_turn_reference(ref.end, tangent, ref.next_heading_deg, radius,
                                    capture_radius=c.capture_radius,
                                    corridor_radius=c.corridor_radius)
        if not path.feasible_geometry:
            fallback = True
            path = None
        if fallback and (s.fallback_stage or near):
            return _fallback_step(s, o, ref, c, tangent, upper, position_error)
        if fallback:
            # 参考不可行不能拒绝整条路线；远离角点时仍按原直航LOS前进。
            needs_stop = False
        if path is not None and s.path_index < 0 and distance <= 2.*c.corridor_radius+path.radius:
            entry_cross = -(o.position.x-path.entry.x)*uy+(o.position.y-path.entry.y)*ux
            entry_along = (path.entry.x-o.position.x)*ux+(path.entry.y-o.position.y)*uy
            goal = _heading(max(4., entry_along)*ux+(entry_cross+.8*lateral)*uy,
                            max(4., entry_along)*uy-(entry_cross+.8*lateral)*ux)
            if o.position.distance_to(path.entry) <= c.capture_radius and speed+o.velocity_error < .5:
                s = replace(s, path_index=0, path_radius=radius, turn_started=o.now,
                            turn_origin=o.position, turn_distance=0., distance_anchor=o.position)
        if path is not None and s.path_index >= 0:
            samples = path.samples
            dt = max(.1, o.now-(s.last_at if s.last_at is not None else o.now-.1))
            reachable = max(4, math.ceil(math.degrees((speed+o.velocity_error)*dt/path.radius)*2.)+6)
            end_index = min(len(samples), s.path_index+min(60, reachable))
            index = min(range(s.path_index, end_index),
                        key=lambda j: samples[j].position.distance_to(o.position))
            s = replace(s, path_index=index)
            preview = (max(24, math.ceil(math.degrees((speed+o.velocity_error)*
                         (velocity_age+c.response_delay_seconds)/path.radius)*2.))
                       if segment_turn >= 175. and samples[index].arc == 1 else
                       24 if segment_turn >= 175. else 12)
            sample = samples[min(len(samples)-1, index+preview)]
            a = math.radians(sample.heading_deg)
            ex, ey = o.position.x-sample.position.x, o.position.y-sample.position.y
            err = -ex*math.sin(a)+ey*math.cos(a)
            lv = -o.vx*math.sin(a)+o.vy*math.cos(a)
            goal = (sample.heading_deg-math.degrees(math.atan2(err+.4*lv, 3.))) % 360.
            s = replace(s, acquire_goal=goal, corner_latched=s.corner_latched or geometric)
            needs_stop = False
    # 在原始3m捕获圆内预置转向起点，给带位移的角色获取留出两侧空间。
    # 几何到达仍相对原航点判定，不用偏移位置伪造业务点。
    capture_control = geometric
    if path is None and needs_stop and ref.next_heading_deg is not None and not s.corner_latched:
        turn_sign = 1. if wrap(ref.next_heading_deg-tangent) > 0. else -1.
        bias = .8*c.capture_radius
        staging = Point(ref.end.x+turn_sign*uy*bias, ref.end.y-turn_sign*ux*bias)
        if distance <= stop_distance+2.*c.switch_radius:
            goal = _heading(staging.x-o.position.x, staging.y-o.position.y)
            capture_control = geometric and o.position.distance_to(staging) <= .5*c.capture_radius
    phase = s.phase
    if phase == TRACK and needs_stop and near:
        phase = APPROACH
    if s.turn_started is None and abs(wrap(goal-o.role_heading_deg)) > 45.:
        s = replace(s, turn_started=o.now, turn_origin=o.position, turn_distance=0.)
    travel = 0. if s.last_position is None else s.last_position.distance_to(o.position)
    if s.turn_started is not None:
        anchor = s.distance_anchor or s.last_position or o.position
        chord = anchor.distance_to(o.position)
        # 只在位移可从原始位置误差中分辨时形成独立轨迹弦；raw仍报告而不冒充真路程。
        # 下界可证明超预算，上界另报，不能把下界当已证实的剩余预算使用。
        resolved = position_error == 0. or chord > max(1., 4.*position_error)
        lower = max(0., chord-2.*position_error) if resolved else 0.
        upper_chord = chord+2.*position_error if resolved else 0.
        s = replace(s, turn_distance=s.turn_distance+lower,
                    turn_distance_upper=s.turn_distance_upper+upper_chord,
                    raw_turn_distance=s.raw_turn_distance+travel,
                    distance_anchor=o.position if resolved else anchor)
    elapsed = 0. if s.turn_started is None else o.now-s.turn_started
    # 预算覆盖整个转向过程，不因 release、S、RECOVER 或重取方向而重置。
    fault = s.fault
    if elapsed > c.turn_time_budget:
        fault = fault or 'turn_time_budget'
    if s.turn_distance > c.turn_distance_budget:
        fault = fault or 'turn_distance_budget'
    # 换段前仍受入线的有限段廊约束，不能拿角点圆盘代替整段线廊。
    finite_corridor = math.hypot(cross, max(0., -along, along-length))
    if s.corner_latched and ref.next_heading_deg is not None:
        out_angle = math.radians(ref.next_heading_deg)
        px, py = o.position.x-ref.end.x, o.position.y-ref.end.y
        out_along = px*math.cos(out_angle)+py*math.sin(out_angle)
        out_cross = -px*math.sin(out_angle)+py*math.cos(out_angle)
        # 仅角点局部可用相邻出段，远端仍由当前有限段管辖。
        local_extent = (max(0., (path.exit.x-ref.end.x)*math.cos(out_angle)+
                                (path.exit.y-ref.end.y)*math.sin(out_angle))+c.capture_radius
                        if path is not None else c.corridor_radius)
        if 0. <= out_along <= local_extent:
            finite_corridor = min(finite_corridor, abs(out_cross))
    if s.corner_latched and finite_corridor > c.corridor_radius:
        fault = fault or 'corner_corridor'
    if (not s.corner_latched and needs_stop and capture_control and
            ref.next_heading_deg is not None):
        s = replace(s, corner_latched=True, acquire_goal=ref.next_heading_deg % 360.,
                    approach_distance=s.turn_distance, turn_distance=0.,
                    turn_started=o.now, turn_origin=o.position,
                    rearm_after=o.now, hold_deadline=None)
        elapsed = 0.
        phase = ROTATE_ACQUIRE
    elif path is None and phase in (TRACK, APPROACH) and abs(wrap(goal-o.role_heading_deg)) > 30.:
        s = replace(s, acquire_goal=goal)
        phase = ROTATE_ACQUIRE
    if s.path_index >= 0:
        phase = ROTATE_ACQUIRE
    if phase == ROTATE_ACQUIRE:
        goal = s.acquire_goal if s.acquire_goal is not None else goal
        outgoing_cross = 0.
        if s.corner_latched and ref.next_heading_deg is not None and s.path_index < 0:
            # 出线LOS包含位置和横速度；此分支不是采样路径。
            a = math.radians(ref.next_heading_deg)
            ox, oy = math.cos(a), math.sin(a)
            px, py = o.position.x-ref.end.x, o.position.y-ref.end.y
            progress = max(s.corner_progress, px*ox+py*oy, 0.)
            s = replace(s, corner_progress=progress)
            outgoing_cross = -px*oy+py*ox
            out_lateral = -o.vx*oy+o.vy*ox
            correction = outgoing_cross+c.lateral_damping*out_lateral
            goal = (ref.next_heading_deg-math.degrees(math.atan2(correction, c.lookahead*.5))) % 360.
            # 一旦角色接近出线方向且尚处3m横差内立即交接，不能追过校正LOS。
            if (abs(outgoing_cross) <= c.capture_radius and
                    abs(wrap(ref.next_heading_deg-o.role_heading_deg)) <= c.entry_angle_deg):
                s = replace(s, turn_acquired=True)
        if path is not None and s.corner_latched and s.path_index >= len(path.samples)-20:
            a = math.radians(ref.next_heading_deg)
            exit_cross = (-(o.position.x-ref.end.x)*math.sin(a)+
                          (o.position.y-ref.end.y)*math.cos(a))
            if (abs(exit_cross) <= c.capture_radius and
                    abs(wrap(ref.next_heading_deg-o.role_heading_deg)) <= c.entry_angle_deg):
                s = replace(s, turn_acquired=True)
        gap = abs(wrap(goal-o.role_heading_deg))
        if gap <= c.entry_angle_deg:
            if s.corner_latched:
                if path is not None:
                    a = math.radians(ref.next_heading_deg)
                    outgoing_cross = (-(o.position.x-ref.end.x)*math.sin(a)+
                                      (o.position.y-ref.end.y)*math.cos(a))
                if (abs(outgoing_cross) <= c.capture_radius and
                        (path is None or s.path_index >= len(path.samples)-20) and
                        abs(wrap(ref.next_heading_deg-o.role_heading_deg)) <= c.entry_angle_deg):
                    s = replace(s, turn_acquired=True)
            elif s.path_index < 0:
                phase = TRACK
                s = replace(s, acquire_goal=None, turn_started=None,
                            turn_origin=None, turn_distance=0., raw_turn_distance=0.,
                            turn_distance_upper=0., distance_anchor=None)
    gap = abs(wrap(goal-o.role_heading_deg))
    target = c.cruise_speed
    if gap > c.entry_angle_deg and phase == ROTATE_ACQUIRE:
        target = min(target, c.acquire_speed+(c.cruise_speed-c.acquire_speed)*
                     max(0., 1.-gap/60.))
    if phase == ROTATE_ACQUIRE:
        # 起转前每次重按 W 都要熬过角色响应延迟；低于此门槛的短脉冲只会
        # 平移而不转角色。此为物理可行性下界，不是事后放宽走廊预算。
        effective_window = c.response_delay_seconds+max(
            c.min_response_window_seconds, c.min_resolvable_angle_deg/c.role_rate_deg)
        if s.corner_latched or s.path_index >= 0:
            effective_window = max(effective_window, c.response_delay_seconds+math.sqrt(
                c.response_delay_seconds**2+2.*c.response_delay_seconds*.12))
        effective_speed = c.acceleration_bound*effective_window+c.speed_hysteresis
        acquire_cap = min(c.cruise_speed, max(c.acquire_speed, upper+effective_speed))
        # 半径不是脉冲的位移证明，实际有限廊和时距门持续独立监测。
        if effective_speed > c.cruise_speed:
            fault = fault or 'role_response_window_exceeds_speed_cap'
        target = min(target if gap <= c.entry_angle_deg else c.cruise_speed, acquire_cap)
    elif needs_stop:
        # v*delay+v²/(2b)<=距有限目标的剩余量；没有投影饱和直飞。
        terminal_distance = o.position.distance_to(path.entry) if path is not None else distance
        room = max(0., terminal_distance-(.5 if path is not None else c.capture_radius*.5))
        terminal_cap = math.sqrt((c.brake_deceleration*c.delay_seconds)**2+
                                 2.*c.brake_deceleration*room)-c.brake_deceleration*c.delay_seconds
        target = min(target, terminal_cap)
        if path is not None and s.path_index < 0:
            entry_remaining = (path.entry.x-o.position.x)*ux+(path.entry.y-o.position.y)*uy
            if terminal_distance <= 1.5 or entry_remaining <= 0.:
                target = 0.
                if speed+o.velocity_error < .5 and terminal_distance <= c.capture_radius:
                    # 停止证据来自新实测，entry半径只是参考初始化，不是corner捕获。
                    s = replace(s, path_index=0, path_radius=path.radius,
                                turn_started=o.now, turn_origin=o.position,
                                turn_distance=0., distance_anchor=o.position)
                    phase = ROTATE_ACQUIRE
    if geometric and ref.next_heading_deg is None:
        target = 0.
    if s.turn_acquired:
        target = 0.  # 外层消费 turn_acquired 后换段，纯核不抢业务游标
    if s.turn_started is None and phase == ROTATE_ACQUIRE:
        s = replace(s, turn_started=o.now, turn_origin=o.position, turn_distance=0.)
        elapsed = 0.
    if fault:
        phase, target = RECOVER, 0.
    # 正常直航可连续 W；限速工况每次授权按实测速上界计算，不按固定时长轮流开关。
    limited = phase == ROTATE_ACQUIRE or target < c.cruise_speed-1e-6
    hold = target > 0. and upper < target
    duration = None
    if limited and hold:
        duration = max(0., (target-upper)/c.acceleration_bound)
        # 新一轮角色获取必须留出真正起转窗口；残速尚高时只滑行，不能
        # 反复发送短于响应延迟的无效 W。已 held 时允许缩短既有授权。
        effective = c.response_delay_seconds+max(
            c.min_response_window_seconds, c.min_resolvable_angle_deg/c.role_rate_deg)
        hold = duration > 1e-4 and (phase != ROTATE_ACQUIRE or o.w_held or duration >= effective)
    elif not limited:
        # 巡航不是采样节拍油门：正常达到名义速度时持续 W；加速预测上界
        # 只用于将要限速/转向的授权，不让有龄但恒速的直线帧造成假超速。
        hold = speed <= c.cruise_speed+c.speed_hysteresis
    deadline = s.hold_deadline
    rearm_after = s.rearm_after
    if phase == ROTATE_ACQUIRE and not fault and not s.turn_acquired:
        if deadline is not None and o.now >= deadline:
            # 截止释放后，采集于释放之前的窗口均速不能重新批准另一轮加速。
            rearm_after = max(deadline, rearm_after if rearm_after is not None else deadline)
            deadline = None
        if rearm_after is not None:
            window_start = (velocity_at if o.velocity_window_started_at is None
                            else o.velocity_window_started_at)
            if window_start <= rearm_after or (s.corner_latched and s.path_index < 0 and
                    (o.brake_completed_at is None or o.brake_completed_at < rearm_after)):
                hold, duration = False, None
            else:
                rearm_after = None
        if deadline is not None:
            # 已批准的响应窗不可被滞后的拟合反复截短；独立 executor 必须
            # 按原 deadline 松键，不能利用新帧不断把授权向后滚动。
            duration = max(0., deadline-o.now)
            hold = duration > 1e-4 and speed <= target+c.speed_hysteresis
        elif hold:
            # 提前检查预授权S能否合法执行；不能先起步，再在deadline碰冷却拒刹。
            proposed = o.now+duration
            if (c.allow_s_brake and s.last_brake_at is not None and
                    proposed < s.last_brake_at+c.brake_cooldown):
                hold, duration = False, None
            else:
                deadline = proposed
    elif not limited:
        deadline = None
    if not hold:
        deadline = None
    release_at = s.release_at
    if o.w_held:
        release_at = None
    elif release_at is None:
        release_at = o.now
    brake_requested = s.brake_requested
    if o.w_held or o.brake_applied:
        brake_requested = False
    coast_time = 0. if release_at is None else o.now-release_at
    cooldown = s.last_brake_at is None or o.now-s.last_brake_at >= c.brake_cooldown
    entry_brake = (s.corner_latched and s.rearm_after is not None and
                   o.brake_completed_at is not None and o.brake_completed_at < s.rearm_after)
    entry_brake = entry_brake or (s.corner_latched and s.rearm_after is not None and
                                  s.last_brake_at is None)
    # 非每帧/每短 W 都 S；必须已滑行仍超保守绝对阈值，且无未确认请求。
    # 起转授权结束后需要回到可再次起转的低残速，而不是仅在超过峰值速度时刹车。
    # 否则角色只转几度、随后沿旧轴自由滑行数秒，会耗尽转弯走廊。
    restart_speed = (c.speed_hysteresis if phase == ROTATE_ACQUIRE
                     else max(c.brake_speed_threshold, target+c.speed_hysteresis))
    brake = (c.allow_s_brake and not o.w_held and not o.brake_applied and not hold
             and not brake_requested and cooldown
             and (entry_brake or coast_time >= c.brake_coast_seconds)
             and max(0., speed-o.velocity_error) > restart_speed
             and (o.brake_completed_at is None or velocity_at > o.brake_completed_at))
    reason = fault or ('turn_acquired' if s.turn_acquired else
             'geometric_capture_pending_evidence' if geometric and not s.corner_latched else
             'role_acquire' if phase == ROTATE_ACQUIRE else
             'speed_feedback_release' if not hold else 'feedback_track')
    s = replace(s, phase=phase, last_at=o.now, last_capture=o.captured_at,
                last_position=o.position, release_at=release_at, fault=fault,
                last_brake_at=o.now if brake else s.last_brake_at,
                brake_requested=brake_requested or brake, hold_deadline=deadline,
                rearm_after=rearm_after)
    intent = Intent(goal % 360., wrap(goal-o.camera_heading_deg), hold, brake, target,
                    phase, reason, geometric, s.turn_acquired, cross, lateral,
                    distance, elapsed, s.turn_distance, duration if hold else None,
                    c.allow_s_brake and phase == ROTATE_ACQUIRE and hold and duration is not None,
                    s.path_index, s.raw_turn_distance, s.turn_distance,
                    s.turn_distance_upper, velocity_age)
    return s, intent


def _fallback_step(s, o, ref, c, incoming, upper, position_error):
    """角前终端停稳与小角度角色获取；不拿静止镜头方向作为角色进展。"""
    angle = math.radians(incoming)
    ux, uy = math.cos(angle), math.sin(angle)
    signed = wrap(ref.next_heading_deg-incoming)
    sign = 1. if signed >= 0. else -1.
    out = math.radians(ref.next_heading_deg)
    ox, oy = math.cos(out), math.sin(out)
    px, py = o.position.x-ref.end.x, o.position.y-ref.end.y
    cross = -px*uy+py*ux
    out_cross = -px*oy+py*ox
    out_along = px*ox+py*oy
    speed = math.hypot(o.vx, o.vy)
    stamp = o.captured_at if o.velocity_captured_at is None else o.velocity_captured_at
    window = stamp if o.velocity_window_started_at is None else o.velocity_window_started_at
    geometric = o.position.distance_to(ref.end) <= c.capture_radius
    captured = s.corner_latched or geometric
    stage = s.fallback_stage or 'PREPARE'
    # 预置点仍在原有限段廊内，准备动作不把原角点挪走。
    entry = s.fallback_entry or Point(ref.end.x-12.*ux+sign*uy*4.,
                                     ref.end.y-12.*uy-sign*ux*4.)
    elapsed = 0. if s.turn_started is None else o.now-s.turn_started
    raw = s.raw_turn_distance
    if s.last_position is not None and s.turn_started is not None:
        raw += o.position.distance_to(s.last_position)
    finite_in = math.hypot(cross, max(0., px*ux+py*uy))
    corridor = min(finite_in, math.hypot(out_cross, max(0., -out_along))) if captured else finite_in
    fault = s.fault
    if elapsed > c.turn_time_budget:
        fault = fault or 'turn_time_budget'
    if corridor+position_error > c.corridor_radius:
        fault = fault or 'fallback_corridor_uncertainty'
    if s.fallback_budget_upper > c.turn_distance_budget:
        fault = fault or 'turn_distance_budget'
    goal = o.camera_heading_deg
    hold = brake = False
    duration = None
    target_speed = 0.
    reason = 'fallback_'+stage.lower()
    deadline = s.hold_deadline
    completed = o.brake_completed_at
    cooldown = s.last_brake_at is None or o.now >= s.last_brake_at+c.brake_cooldown
    settled = (window > (completed if completed is not None else -math.inf) and
               speed <= o.velocity_error+c.speed_hysteresis)
    # 请求过制动须等实际完成账，完成账不是停稳证据。
    if deadline is not None and o.now >= deadline:
        s = replace(s, fallback_release_at=deadline, rearm_after=deadline)
        deadline = None
        stage = 'OBSERVE'
    if stage == 'OBSERVE':
        after = max(s.rearm_after or -math.inf, completed or -math.inf)
        if completed is not None and completed >= (s.rearm_after or -math.inf) and window > after and settled:
            stage = 'CAPTURE' if not captured else 'EXIT'
            s = replace(s, fallback_goal=None, rearm_after=None)
        else:
            reason = 'fallback_postbrake_window'
    if stage == 'PREPARE':
        dx, dy = entry.x-o.position.x, entry.y-o.position.y
        remaining = math.hypot(dx, dy)
        goal = _heading(dx, dy)
        # 角前正常接近，有限目标减速；到点后先停稳，不立即W换向。
        room = max(0., remaining-c.capture_radius)
        target_speed = min(c.cruise_speed, math.sqrt(2.*c.brake_deceleration*room))
        if remaining <= c.capture_radius or (dx*ux+dy*uy < 0.):
            target_speed = 0.
            if settled:
                stage = 'CAPTURE'
        hold = target_speed > upper
        if hold and target_speed < c.cruise_speed:
            duration = (target_speed-upper)/c.acceleration_bound
    if stage in ('CAPTURE', 'EXIT'):
        if s.turn_started is None:
            s = replace(s, turn_started=o.now, turn_origin=o.position,
                        raw_turn_distance=0., distance_anchor=o.position)
            elapsed = 0.
        if captured:
            stage = 'EXIT'
            correction = out_cross+(c.lateral_damping+o.now-stamp)*(-o.vx*oy+o.vy*ox)
            desired = (ref.next_heading_deg-math.degrees(math.atan2(correction, c.lookahead))) % 360.
        else:
            desired = _heading(ref.end.x-o.position.x, ref.end.y-o.position.y)
        if s.fallback_goal is None:
            change = max(-60., min(60., wrap(desired-o.role_heading_deg)))
            goal = (o.role_heading_deg+change) % 360.
            s = replace(s, fallback_goal=goal)
        else:
            goal = s.fallback_goal
        aligned = abs(wrap(ref.next_heading_deg-o.role_heading_deg)) <= c.entry_angle_deg
        if captured and abs(out_cross)+position_error <= c.capture_radius and aligned:
            s = replace(s, turn_acquired=True)
            stage, reason = 'DONE', 'turn_acquired'
        elif deadline is not None:
            duration = max(0., deadline-o.now)
            hold = duration > 1e-4
            target_speed = c.cruise_speed
        elif o.w_held:
            # 意外释放/中断不能凭旧均速重新起步；先release、确认S及新完整窗。
            stage = 'OBSERVE'
            s = replace(s, rearm_after=o.now)
        elif settled and c.allow_s_brake:
            gap = abs(wrap(goal-o.role_heading_deg))
            efficient = c.response_delay_seconds+math.sqrt(c.response_delay_seconds**2+
                                                            2.*c.response_delay_seconds*.12)
            on = min(efficient, c.response_delay_seconds+max(
                     c.min_resolvable_angle_deg/c.role_rate_deg, gap/c.role_rate_deg))
            # 先核冷却和速度/位移授权，不能起步后再等冷却自由滑行。
            peak = min(c.cruise_speed, upper+c.acceleration_bound*on)
            displacement = upper*on+.5*c.acceleration_bound*on*on+peak*.12
            # 持续授权期间的坏帧可能撤销预授权S，保留完整coast的账本由适配器
            # 执行历史提供；本地声明不冒充已确认运动或安全证书。
            # 此为授权上界而非事后对噪声弦减budget。
            if s.fallback_budget_upper+displacement > c.turn_distance_budget:
                fault = fault or 'fallback_motion_budget_unobservable'
            elif cooldown or o.now+on >= s.last_brake_at+c.brake_cooldown:
                hold, duration, target_speed = True, on, peak
                deadline = o.now+on
                s = replace(s, fallback_budget_upper=s.fallback_budget_upper+displacement)
            else:
                reason = 'fallback_brake_cooldown'
        else:
            reason = 'fallback_wait_settled_velocity'
    if not hold and not o.w_held and cooldown and not s.brake_requested:
        # 静止噪声不得反复空S，必须有可辨的残速下界。
        brake = max(0., speed-o.velocity_error) > c.speed_hysteresis
    if fault:
        hold, duration, stage, reason = False, None, RECOVER, fault
    if not hold:
        deadline = None
    s = replace(s, fallback_stage=stage, fallback_entry=entry,
                phase=ROTATE_ACQUIRE if stage not in ('PREPARE', RECOVER) else
                      APPROACH if stage == 'PREPARE' else RECOVER,
                last_at=o.now, last_capture=o.captured_at, last_position=o.position,
                corner_latched=captured, raw_turn_distance=raw, hold_deadline=deadline,
                fault=fault, brake_requested=brake or (s.brake_requested and not o.brake_applied),
                last_brake_at=o.now if brake else s.last_brake_at)
    return s, Intent(goal, wrap(goal-o.camera_heading_deg), hold, brake, target_speed,
                     s.phase, reason, geometric, s.turn_acquired, cross,
                     -o.vx*uy+o.vy*ux, o.position.distance_to(ref.end), elapsed,
                     s.turn_distance, duration, hold and duration is not None and stage != 'PREPARE',
                     raw_turn_distance=raw, velocity_age=o.now-stamp)
