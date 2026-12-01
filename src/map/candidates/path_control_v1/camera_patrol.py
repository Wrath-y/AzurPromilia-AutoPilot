"""实验镜头巡航的隔离执行适配器。

通过传入任务/Flight 调用现有授权输入接口，模块本身不导入任何 OS 输入
后端。完整路径可用 FakeFlight 和假时钟测试；固定镜头 WASD 不进入这里。
"""
from __future__ import annotations

from dataclasses import asdict
import math
import time

from src.image.heading_manager import CharacterHeadingFacade
from src.image.minimap_local import minimap_motion_sample, minimap_terrain_unchanged
from src.map.camera_navigation import (CameraNavConfig, CameraNavigation, PositionFix,
                                       active_leg_aim, finite)
from src.map.geometry import Point
from src.map.camera_path_control import (VERSION as PATH_CONTROL_VERSION, Actuator,
    ControlState, Observation, Velocity, build_references, step as path_step)
from src.map.flight_speed_model import FlightSpeedModel
from src.map.wasd_navigation import NavigationError


REASONS={
    'position_blind_budget':'盲推实际持键/距离预算耗尽',
    'W_follow_evidence_timeout':'角色 W 跟随确认超时',
    'route_end_confirmation':'航线终点实测确认',
    'must_reach_confirmation':'必须到达航点的实测确认',
    'no_measured_progress':'持续持键但没有实测航线进展',
    'arrival_uncertainty_exceeds_radius':'终点定位误差大于到点半径',
    'yaw_sign_mismatch':'实测转向与鼠标方向约定冲突',
    'input_interrupted':'输入被中断',
    'coincident_prediction_needs_measurement':'估计位置重合，需要独立测量',
    'turn_settle_evidence_timeout':'转折停键后位置尚未稳定',
    'blind_endpoint_guard':'实际盲推即将越过终点，需要安全核对',
    'blind_heading_disagreement':'盲推角色方向偏离已确定航向',
    'ordinary_arrival_pending':'普通航点等待第二张新鲜到点证据',
    'route_end_minimap_settle':'终点停键等待小地图静止确认',
    'wall_stall':'持 W 但小地图地形不动（疑似顶住未建模墙体）',
    'envelope_uncertainty':'贴近边界时小地图定位误差过大，需要大地图确认位置',
}


def compute_vector_field_guidance(position: Point, start: Point, end: Point,
                                  char_heading: float, speed_units: float, units: float) -> tuple[float, float, float]:
    """基于矢量场/Stanley导引律计算最优期望航向。
    返回: (guidance_heading, cross_track_m, along_track_m)
    """
    dx = end.x - start.x
    dy = end.y - start.y
    length = math.hypot(dx, dy)
    if length <= 1e-6:
        return char_heading, 0.0, 0.0

    tx, ty = dx / length, dy / length
    nx, ny = -ty, tx

    leg_heading = math.degrees(math.atan2(dy, dx)) % 360.0

    px = position.x - start.x
    py = position.y - start.y
    along_m = (px * tx + py * ty) / units
    cross_m = (px * nx + py * ny) / units

    MAX_ENTRY_DEG = 45.0
    K_CROSS = 0.65
    speed_m = max(speed_units / units, 5.0)

    corr_deg = MAX_ENTRY_DEG * math.tanh((K_CROSS * cross_m) / speed_m)
    guidance_heading = (leg_heading - corr_deg) % 360.0

    return guidance_heading, cross_m, along_m


class CameraPatrolRunner:
    WINDOW_SECONDS = .35
    TURN_W_ON_SECONDS = .8
    TURN_W_OFF_SECONDS = .35
    TURN_ENTER_DEG = 35.
    TURN_EXIT_DEG = 18.
    TURN_EXIT_STABLE_SECONDS = .45
    TURN_MAX_CYCLES = 12
    TURN_MAX_SECONDS = 18.
    MAX_REANCHORS = 12
    BRAKE_MIN_HOLD = 1.
    BRAKE_RETRY_AFTER = 1.2
    MAX_BRAKES_PER_STOP = 2
    # ── 新控制律：矢量场制导 + 一次大转向到位 + 航向阻尼微调 ──────────
    ARC_SNAP_THRESHOLD_DEG = 25.   # 超过 25° 触发一次大转向直接到位
    ARC_SNAP_MAX_DEG = 90.         # 一次大转向最大步长 (度)：瞬时指向新航向
    ARC_SNAP_DAMPING = 0.92        # 一次大转向阻尼系数：保留约 8% 余量防单帧超调
    ARC_SNAP_COOLDOWN_S = 1.0      # 一次大转向锁频冷却时间 (秒)：杜绝连续连甩
    ARC_FINE_STEP_DEG = 15.        # 后续微调区单步上限 (度)：平滑消除残差
    ARC_STEP_DEG = 20.             # 兼容旧逻辑的单步上限
    ARC_TURN_RATE_DEG = 25.        # 角色持 W 跟随角速度
    ARC_MAX_CUT_M = 20.            # 提前切入上限
    ARC_STOP_TURN_DEG = 150.       # 绝大部分航段保持持 W 连续飞行，不频繁刹车停顿，追求全流程效率
    ARC_DIVERGE_SECONDS = 3.       # 基础发散超时时间
    ARC_RECOVERY_DEG = 60.        # 大角度才评估长时间持W绕飞
    ARC_MAX_FOLLOW_SECONDS = 3.5
    MAX_RECOVERIES_PER_LEG = 2
    MAX_RECOVERY_SECONDS_PER_LEG = 24.
    RECOVERY_ALIGN_SECONDS = 8.
    RECOVERY_MAX_YAWS = 12
    ARC_SETTLED_DEG = 12.
    ARC_CUT_LEG_FRACTION = .4      # 切入距离不超过相邻航段的 40%，短段不被一并跳过
    ARC_TRIGGER_RADIUS_FRACTION = .5
    LEG_LOOKAHEAD_M = 25.          # 航段前视距离（米）
    # 包络只因定位误差（非几何）不足时开大地图重锚；重锚后误差约为此值。
    ANCHORED_ERROR_M = 8.
    # 撞墙检测（212 实测：顶住未建模墙体时小地图定位仍按推算前移）。小地图地形画面
    # 不随定位器先验变化，持 W 满速却 ≥1.5s 未动就是独立的卡住证据；海面无纹理算未知。
    # 小地图定位误差（米）：原先一律 45m，使离边界 <52m 的航段（212 wp06 34m、06→07 24.5m）必停。
    # 近 8 次实飞 600 帧对相邻帧线性拟合残差：可信帧 p98 3.7m/max 6.9m，watch 帧（低分/结构法）
    # p98 3.4m/max 4.8m；停稳时与大地图重锚只差 0.5～2.1m。45m 让 watch 段误差顶满、贴边航段必停。
    # 留约 2～4 倍余量；结构法误锁仍由先验三角约束与撞墙检测兜底。
    TRUSTED_MINIMAP_ERROR_M = 8.
    WATCH_MINIMAP_ERROR_M = 20.
    MAX_ENVELOPE_ANCHORS_IN_PLACE = 2  # 同一停点连续重锚上限（大地图单帧误差偶尔 13m）
    STALL_SECONDS = 1.5
    STALL_MIN_TRAVEL_M = 8.
    MAX_STALLS_PER_POINT = 2
    # 停键后有限等待拿不到新鲜小地图：盲推预算仍有余量时按盲推继续（用户顺序：
    # 小地图→盲推→预算耗尽才开大地图）。同一次定位之后最多连续两次，避免反复空等。
    MAX_SETTLE_BLIND = 2
    SETTLE_COAST_BRAKED_SECONDS = 1.5   # 点 S 后残余滑行上界（202 实测停键后误差 2～16m）
    SETTLE_COAST_UNBRAKED_SECONDS = 4.8  # 长持 W 只松键：G43 实测匀速滑 4.8s

    def __init__(self, task, controller, route, origin, error, *, start_counter,
                 clock=None, heading_reader=None):
        self.task,self.controller,self.route=task,controller,route
        self.flight=task._flight
        self.clock=clock or time
        self.initial_counter=self.counter=start_counter
        self.route_cap=min(int(task._patrol_route_pulse_cap),int(task._patrol_run_pulse_cap))
        self.settings=dict(task._patrol_control_settings)
        self.strategy=task._patrol_strategy_config()['strategy']
        if self.strategy=='仅大地图':
            raise NavigationError('镜头巡航需要小地图优先链路；仅大地图请使用固定镜头 WASD')
        if not route:
            raise NavigationError('镜头巡航航线为空')
        # 陆行缺少同一飞行运动模型：只接受紧跟 TP 起点的开头陆行段（203 主城禁飞区先步行），
        # 用固定镜头小步行走 + 小地图逐窗定位走完再起飞；中途陆行仍明确拒绝。
        self.leading_ground=0
        while (1+self.leading_ground<len(route)
               and route[1+self.leading_ground].get('ground_arrival')):
            self.leading_ground+=1
        if any(p.get('ground_arrival') for p in route[1+self.leading_ground:]) or route[0].get('ground_arrival'):
            raise NavigationError('镜头巡航只支持开头陆行段（TP 后先步行再起飞）；中途陆行请使用固定镜头 WASD')
        if self.strategy=='仅小地图' and task._minimap_matcher is None:
            raise NavigationError('仅小地图模式缺少匹配器，未发送任何移动')
        raw_trusted=finite(task.config.get('小地图可信分数',.35),low=0.,high=1.)
        raw_watch=finite(task.config.get('小地图警戒分数',.25),low=0.,high=1.)
        # 真任务的 Config 总带默认值；缺键回退只服务旧离线替身，保持原行为。
        brake=task.config.get('停键点按S刹车',False)
        endpoint=task.config.get('终点允许小地图确认',False)
        if type(brake) is not bool or type(endpoint) is not bool:
            raise NavigationError('停键刹车/终点小地图确认必须是布尔值')
        self._brake_enabled=brake
        self._brake_seconds=finite(task.config.get('刹车点按时长(秒)',.12),low=.05,high=.3)
        arc=task.config.get('镜头弧线过点',False)
        if type(arc) is not bool:
            raise NavigationError('镜头弧线过点必须是布尔值')
        self._arc_enabled=arc
        self._arc_best=None
        self._arc_best_at=None
        self._last_snap_at=None
        self._arc_trend=[]
        self._turn_episode=None
        # 间断 W 仍仅供内部协议测试；生产不自动创建 episode，不改用户配置。
        self._turn_throttle_enabled=False
        self._turn_episode_serial=0
        self._heading_recovery=None
        self._heading_stable_since=None
        self._arc_recovery_reason=None
        self._recoveries={}
        self._recovery_align=False
        self._recovery_aligned_at=None
        self._stop_reason='initial'
        max_px=min(400,int(self.settings.get('max_pixels',360)))
        cfg=CameraNavConfig(units=float(task._patrol_units),
             pixels_per_degree=float(self.settings['pixels_per_degree']),
             invert=self.settings['invert'],max_pixels=max_px,
             deadzone_deg=max(6.,float(self.settings['deadzone_deg'])),
             trusted_score=max(.35,min(1.,raw_trusted)),
             watch_score=min(max(.35,min(1.,raw_trusted)),max(.25,min(1.,raw_watch))),
             watch_weight=min(.5,max(0.,float(task.config.get('小地图watch融合权重',.3)))),
             auto_calibrate=task.config.get('镜头灵敏度在线标定', True),
             minimap_endpoint=endpoint)
        # 真任务的 Config 总带默认值（1.5）；缺键的旧离线替身保持 1 倍原预算。
        cfg=cfg.scaled_blind(finite(task.config.get('盲推额度倍率',1.),low=1.,high=2.))
        panel_prior=finite(task._first_report.get('speed_source',{}).get('value',
            task.config.get('飞行速度(单位)',894)),low=1.,high=9999.)
        # 镜头 W 直航实测约为面板/100 m/s；固定镜头控制器的 12.96m/s@894 基线含历史增益，不在此复用。
        prior=getattr(task,'_camera_speed_prior',None)
        speed=finite(prior(panel_prior),low=.01,high=1e5) if callable(prior) else controller.speed
        speed_model=FlightSpeedModel(speed,panel_prior,started_at=self.clock.perf_counter())
        self.nav=CameraNavigation(self._fix(origin,error),controller.heading,speed=speed,
                                  config=cfg,speed_model=speed_model)
        self._path_state=ControlState()
        self._path_intent=None
        self._path_intent_at=None
        self._path_references=build_references(origin.position,route,units=cfg.units,
            speed_upper=self.nav.speed_upper,allow_fillet=arc,
            clearance=controller.clearance,safe_leg=controller.safe_leg,
            margin_units=self.nav.uncertainty)
        self._context=task._wasd_context
        factory=getattr(task,'_patrol_heading_reader',None)
        self.reader=(heading_reader or (factory() if callable(factory) else None)
                     or CharacterHeadingFacade(task.storage_root,
                         mode=task.config.get('小地图朝向算法','legacy'),
                         shadow_output=(task._first_out/'heading_shadow_compare.jsonl'
                                        if getattr(task,'_first_out',None) is not None else None)))
        run_id=(getattr(task,'_first_run_id',None)
                or getattr(getattr(task,'_first_out',None),'name',None))
        self._heading_context(**({'run_id':run_id} if run_id else {}),
                              route_id=getattr(task,'_patrol_active_route_id',''))
        self.offset=self.clock.monotonic()-self.clock.perf_counter()
        self.cursor=0
        self.departure=origin.position
        # 开头陆行段从本次 TP 落点起步；不能用 task._patrol_last_fix（镜头模式不重置，可能是上一条航线终点）。
        self._origin=(origin,float(error))
        self.passed=[]
        self._last_frame=None
        self._last_sensor_at=None
        self._last_window_at=None
        self._last_trace_at=None
        # 今日已访问：连续轨迹折线按间隔写入（重锚/传送跳变处断开，不把跳变当飞过）。
        self._visit_path=[]
        self._visit_uncertainty=0.
        self._visit_flushed_at=None
        self._progress_held=0.
        self._best_distance=None
        self._no_progress_anchors=0
        self._heading_anchors=0
        self._anchor_serial=0
        self._started_at=self.clock.perf_counter()
        self._initial_yaws=0
        self._leg_cursor=None
        self._coast_pending=False
        self._stopped_at=None
        self._stop_reference=None
        self._coast_reserve_seconds=.9
        self._brakes=0
        self._stop_held=0.
        self._settle_blind=(None,0)  # (上次定位采集时刻, 该定位之后已盲推兜底次数)
        self._braked_corners=set()
        self._stall_base=None
        self._stall_detected=None
        self._stalls={}
        self._envelope_held=None; self._envelope_streak=0
        self._control_latency=.35
        self._last_state=None
        self.report=task._first_report
        self.camera_report=dict(route_id=getattr(task,'_patrol_active_route_id',''),
            initial_heading=controller.heading,heading_source=getattr(task,'_patrol_heading_quality',{}),
            sensitivity_calibrated=False,events=[],implementation=PATH_CONTROL_VERSION,
            policy='角色箭头与镜头先验分开；W 跟随后确认；小地图→有限盲推→大地图最终重锚；预测不完成航线')
        self.report.setdefault('camera_steering_routes',[]).append(self.camera_report)
        self.camera_report['timing']={}
        self.report['camera_steering']=self.camera_report
        self.report['control_mode']=self.settings['mode']
        self.report['control_settings']=self.settings
        self.report['run_passed']=self.passed
        self.report['calibration_strategy']=dict(strategy=self.strategy,
            minimap_matcher=task._minimap_matcher is not None,
            trusted_score=cfg.trusted_score,watch_score=cfg.watch_score,
            periodic_bigmap_interval_seconds=None,
            configured_legacy_interval_seconds=task.config.get('大地图校准间隔(秒)',60),
            steering=PATH_CONTROL_VERSION,
            minimap_localizations=0,minimap_attempts=0,minimap_accepted=0,bigmap_midroute_fixes=0,
            bigmap_policy='只在盲推预算/证据故障、必达/终点确认时打开，稳定跟踪不周期打断')
        self.report['continuous_motion']=dict(heartbeat_seconds=self.flight.HEARTBEAT_SECONDS,
            blind_held_seconds=cfg.blind_seconds,blind_distance_m=cfg.blind_meters,
            anchored_blind_seconds=cfg.anchored_blind_seconds,anchored_blind_distance_m=cfg.anchored_blind_meters,
            same_axis_no_release=True,budget_clock='actual_W_and_timestamped_coast_intervals',
            turn_throttle=dict(enabled=self._turn_throttle_enabled,
                on_seconds=self.TURN_W_ON_SECONDS,off_seconds=self.TURN_W_OFF_SECONDS,
                enter_deg=self.TURN_ENTER_DEG,exit_deg=self.TURN_EXIT_DEG,
                max_cycles=self.TURN_MAX_CYCLES,max_wall_seconds=self.TURN_MAX_SECONDS),
            stop_brake='S_tap' if self._brake_enabled else None,brake_seconds=self._brake_seconds,
            brake_min_hold_seconds=self.BRAKE_MIN_HOLD,minimap_endpoint=cfg.minimap_endpoint,
            arc_pass=self._arc_enabled,arc_step_deg=self.ARC_STEP_DEG,
            arc_max_cut_m=self.ARC_MAX_CUT_M,arc_stop_turn_deg=self.ARC_STOP_TURN_DEG,
            tracked_blind_seconds=cfg.tracked_blind_seconds,tracked_blind_distance_m=cfg.tracked_blind_meters,
            blind_scale=cfg.blind_scale,arc_trigger_radius_fraction=self.ARC_TRIGGER_RADIUS_FRACTION,
            speed_prior_world=speed,speed_prior_basis='panel/100 m/s' if callable(prior) else 'controller')
        self.report['motion_model']='镜头本次面板比例+合格直航位移增益；历史分段积分/保守里程上界；不改WASD，不用于实际完成'
        if raw_trusted<.35 or raw_watch<.25 or cfg.deadzone_deg!=self.settings['deadzone_deg']:
            task.log_info(f'镜头本次会话安全参数：可信 {cfg.trusted_score:g} / 警戒 {cfg.watch_score:g} / '
                          f'角死区 {cfg.deadzone_deg:g}°；仅会话生效，未覆盖用户配置')

    def _heading_context(self, **context):
        setter=getattr(self.reader,'set_context',None)
        if callable(setter):
            setter(**context)

    def _heading_reset(self, reason):
        reset=getattr(self.reader,'reset',None)
        if callable(reset):
            reset(reason)

    def _heading_diagnostics(self):
        diagnostics=getattr(self.reader,'diagnostics',{})
        return dict(diagnostics) if isinstance(diagnostics,dict) else {}

    @staticmethod
    def _fix(measurement,error):
        return PositionFix(measurement.position,measurement.captured_at,
            'bigmap' if measurement.verified else 'tp_cache',float(error),
            verified=measurement.verified,frame_id=measurement.frame_id)

    def _measure(self, name, operation):
        started=self.clock.perf_counter()
        try:
            return operation()
        finally:
            elapsed=max(0.,self.clock.perf_counter()-started)
            timings=self.camera_report['timing']
            row=timings.setdefault(name,dict(count=0,total_seconds=0.,max_seconds=0.,last_seconds=0.))
            row.update(count=row['count']+1,total_seconds=row['total_seconds']+elapsed,
                       max_seconds=max(row['max_seconds'],elapsed),last_seconds=elapsed)

    def _consume(self):
        for sample in self.flight.drain_direction_motion():
            direction=self.nav.motion_heading_at(sample.pressed_at-self.offset+sample.elapsed_before)
            transient=not self.nav.heading_confirmed
            self.nav.consume_motion(sample,clock_offset=self.offset)
            a=math.radians(direction)
            self.report.setdefault('pulses',[]).append(dict(**asdict(sample),
                axis_world=[math.cos(a),math.sin(a)],camera_heading_deg=self.nav.camera_heading,
                character_heading_deg=self.nav.character_heading,turn_transient=transient,
                event_type='direction_end' if sample.ended_at is not None else 'hold_window',
                route_cursor=self.cursor,target_id=self.route[self.cursor]['point_id'] if self.cursor<len(self.route) else None,
                route_id=getattr(self.task,'_patrol_active_route_id',''),speed_prior_verified=False,
                speed_slices=[dict(elapsed_before=item.before,elapsed_after=item.after,
                    speed_world_per_second=item.speed,speed_upper_world=item.speed_upper)
                    for item in self.nav._history if item.owner_epoch==sample.epoch
                    and item.before>=sample.elapsed_before-1e-6 and item.after<=sample.elapsed_after+1e-6],
                # 心跳窗只留速度切片；完整模型快照只在 W 结束时记一次（原来占报告 40%）。
                speed_model=(self.nav.speed_model.snapshot(self.clock.perf_counter())
                             if sample.ended_at is not None else None)))
            if sample.interruption_reason:
                raise NavigationError('镜头输入被中断：'+str(sample.interruption_reason))
        self.nav.advance_coast(self.clock.perf_counter())
        self.nav.update_speed(self.clock.perf_counter())
        self.task._special_pose=self.nav.estimate.as_tuple()
        self.task._special_pose_error=self.nav.uncertainty
        self.task._special_pose_verified=False
        self.controller.heading=self.nav.camera_heading

    def _stop(self, reason=None):
        reason=reason or self._stop_reason
        now=self.clock.perf_counter()
        nav=self.nav
        target=(Point(self.route[self.cursor]['x'],self.route[self.cursor]['y'])
                if self.cursor<len(self.route) else None)
        position=nav.control_position(now)
        desired=(math.degrees(math.atan2(target.y-position.y,target.x-position.x))%360.
                 if target is not None and target!=position else nav.camera_heading)
        self.camera_report['events'].append(dict(event='camera_stop',at=now,reason=reason,
            cursor=self.cursor,camera_error_deg=(desired-nav.camera_heading+180.)%360.-180.,
            character_error_deg=(None if nav.character_heading is None else
                                 (desired-nav.character_heading+180.)%360.-180.),
            position_evidence_age=now-nav.last_fix.captured_at,
            character_evidence_age=None if nav.character_at is None else now-nav.character_at,
            follow_rejection=nav.follow_rejection,blind_held_seconds=nav.blind_held,
            blind_distance_m=nav.blind_distance/nav.config.units,
            effective_blind_seconds=nav._effective_blind_seconds,
            effective_blind_distance_m=nav._effective_blind_meters))
        was_moving=self.flight.direction_held=='W'
        w_started=self.nav._w_started
        self.flight.release_all()
        self._consume()
        self.nav.stop_forward(self.clock.perf_counter())
        if was_moving:
            self._coast_pending=True
            self._stopped_at=self.clock.perf_counter()
            self._stop_reference=(self.nav.control_position(self._stopped_at),
                self.nav._position_fresh(self._stopped_at) and self.nav.last_fix.score is not None
                and self.nav.last_fix.score>=self.nav.config.trusted_score
                and not self.nav.last_fix.method.startswith('structure_'))
            self._brakes=0
            held=self._stopped_at-w_started if w_started is not None else 0.
            self._stop_held=held
            # 短持键也可能继承上一段残速；仅凭本次W时长不能认定无需刹车。
            # 使用独立位置拟合速度或残速上界，不把短owner当成从零起步。
            motion=self.nav.motion_estimate(self._stopped_at)
            measured_fast=(motion.valid and math.hypot(motion.vx,motion.vy)>=.5*self.nav.speed)
            if held>=self.BRAKE_MIN_HOLD or measured_fast or self.nav.residual_fraction(self._stopped_at)>=.6:
                self._brake('W_release',held)
        # 释放确认不是推断；未清空物理按键时禁止进入地图或下一航段。
        with self.flight._lock:
            if self.flight._held_keys:
                raise NavigationError('镜头巡航按键释放未确认')

    def _brake(self,reason,held=None):
        """松 W 后点按 S 收住惯性；仍走同一授权脉冲与屏幕门，不计入 W 位移。"""
        if not self._brake_enabled or self._brakes>=self.MAX_BRAKES_PER_STOP:
            return False
        self._brakes+=1
        at=self.clock.perf_counter()
        pulse=self.flight.cardinal_pulse('S',self._brake_seconds,max_wall_seconds=.5,
                                         screen_guard=self.task._patrol_cruise_guard)
        self._consume()
        if pulse is None:
            raise NavigationError('停键点按 S 刹车被中断；安全停止，不继续飞行')
        self.camera_report['events'].append(dict(event='stop_brake_tap',at=at,key='S',reason=reason,
            requested_seconds=self._brake_seconds,held_seconds=pulse.held_seconds,
            w_held_seconds=held,brake_index=self._brakes))
        return True

    def _settle_stop(self):
        """持续松键；只有实测滑行收敛才从3s有限延长，硬上限6s。"""
        if not self._coast_pending:
            return
        started=self.clock.perf_counter()
        deadline=started+3.
        hard_deadline=started+6.
        samples=[]
        extensions=0
        while self.clock.perf_counter()<deadline:
            self.task._patrol_budget()
            frame,stamp=self._measure('turn_settle_guard',self._guard)
            self._measure('turn_settle_sense',lambda:self._sense(frame,stamp))
            self._consume()
            now=self.clock.perf_counter()
            fix=self.nav.last_fix
            if (fix.source=='minimap' and fix.captured_at>=self._stopped_at
                    and 0<=now-fix.captured_at<=self.nav.config.frame_max_age
                    and (not samples or fix.captured_at>samples[-1][0])):
                fine=(fix.score>=self.nav.config.trusted_score and not fix.method.startswith('structure_'))
                samples.append((fix.captured_at,fix.position,fine))
                samples=samples[-3:]
                if len(samples)==3 and samples[-1][0]-samples[0][0]>=.35:
                    dt1=samples[1][0]-samples[0][0]
                    dt2=samples[2][0]-samples[1][0]
                    v1=samples[1][1].distance_to(samples[0][1])/dt1
                    v2=samples[2][1].distance_to(samples[1][1])/dt2
                    jitter=max(p.distance_to(q) for _,p,_ in samples for _,q,_ in samples)
                    # 已刹过一次却仍以明显速度滑行：游戏可能没吃到 S，再点一次（每次停键最多两次）。
                    if (self._brakes>=1 and now-started>=self.BRAKE_RETRY_AFTER and all(f for _,_,f in samples)
                            and v2>max(2.*self.nav.config.units,.35*self.nav.speed)
                            and self._brake('coast_persists')):
                        samples=[]
                        continue
                    if jitter<=1.5*self.nav.config.units and v2<=2.*self.nav.config.units:
                        self._coast_pending=False
                        self.nav.confirm_stationary(now)
                        coast_distance=None
                        if self._stop_reference is not None and self._stop_reference[1] and all(f for _,_,f in samples):
                            coast_distance=self._stop_reference[0].distance_to(fix.position)
                            equivalent=coast_distance/max(self.nav.speed_upper,1.)
                            self._coast_reserve_seconds=max(self._coast_reserve_seconds,min(2.5,equivalent+.15))
                        self.nav.enter_leg(Point(self.route[self.cursor]['x'],self.route[self.cursor]['y']),
                            at=now,reason='turn_settled')
                        self.camera_report['events'].append(dict(event='turn_stop_settled',at=now,
                            samples=3,position_jitter_world=jitter,stopped_at=self._stopped_at,
                            settle_seconds=now-self._stopped_at,coast_distance_world=coast_distance,
                            coast_reserve_seconds=self._coast_reserve_seconds,extensions=extensions))
                        return
                    # 缺帧/重复/结构watch/恒速不放宽等待；两段新鲜细纹理位移需持续减速。
                    if (all(f for _,_,f in samples) and dt1<=1. and dt2<=1.
                            and v1>2.*self.nav.config.units and v2<=v1*.98
                            and now>=started+2.4 and now<hard_deadline):
                        extended=min(hard_deadline,now+.65)
                        if extended>deadline:
                            deadline=extended
                            extensions+=1
            self.clock.sleep(.08)
        self.camera_report['events'].append(dict(event='turn_stop_wait_exhausted',
            at=self.clock.perf_counter(),wait_seconds=self.clock.perf_counter()-started,
            extensions=extensions,hard_limit_seconds=6.))
        # 只在小地图没给够 3 次新鲜定位时盲推兜底；已有 3 次实测仍在滑行说明角色确实没停，照旧开大地图。
        if not self._recovery_align and len(samples)<3 and self._settle_blind_fallback(fresh_samples=len(samples)):
            return
        self._anchor('turn_settle_evidence_timeout')

    def _settle_blind_fallback(self, *, fresh_samples=0):
        """停键等待没拿到足够新鲜小地图：把未实测滑行上界计入盲推，预算够就继续，不开大地图。

        必达点/终点、仅小地图模式、同一定位后已连续兜底 MAX_SETTLE_BLIND 次时不兜底。
        """
        if self.cursor>=len(self.route) or self.strategy=='仅小地图':
            return False
        entry=self.route[self.cursor]
        if entry.get('must_reach') or self.cursor==len(self.route)-1:
            return False
        fix_at=self.nav.last_fix.captured_at
        count=self._settle_blind[1] if self._settle_blind[0]==fix_at else 0
        if count>=self.MAX_SETTLE_BLIND:
            return False
        if self._brakes:
            coast=max(self.SETTLE_COAST_BRAKED_SECONDS,self._coast_reserve_seconds)
        elif self._stop_held>=self.BRAKE_MIN_HOLD:
            coast=self.SETTLE_COAST_UNBRAKED_SECONDS
        else:
            coast=max(.35,self._control_latency)  # 短持键几乎不滑行
        now=self.clock.perf_counter()
        bound=self.nav.speed_upper*coast
        if not self.nav.coast_unmeasured(bound,now=now):
            return False
        self._settle_blind=(fix_at,count+1)
        self._coast_pending=False
        self.nav.enter_leg(Point(entry['x'],entry['y']),at=now,reason='turn_settle_blind')
        self.camera_report['events'].append(dict(event='turn_settle_blind_fallback',at=now,
            coast_bound_world=bound,coast_seconds=coast,blind_held_seconds=self.nav.blind_held,
            blind_distance_m=self.nav.blind_distance/self.nav.config.units,
            effective_blind_seconds=self.nav._effective_blind_seconds,
            effective_blind_distance_m=self.nav._effective_blind_meters,
            uncertainty_world=self.nav.uncertainty,fallback_index=count+1,fresh_minimap_samples=fresh_samples))
        self.task.log_info(f'停键后小地图未确认，按盲推继续（第 {count+1} 次）：滑行上界 '
                           f'{bound/self.nav.config.units:.1f}m，盲推 {self.nav.blind_distance/self.nav.config.units:.1f}m'
                           f'/{self.nav._effective_blind_meters:g}m')
        return True

    def _check_context(self):
        if self.task._wasd_context!=self._context:
            raise NavigationError('镜头航线会话/地图/速度基线已变化；禁止混用速度和定位证据')

    def _guard(self):
        self._check_context()
        if not self.flight.refresh_direction(screen_guard=self.task._patrol_cruise_guard):
            self.flight.release_all()
            self._consume()
            raise NavigationError('镜头巡航世界帧/飞行HUD/输入门拒绝；安全停止，不复活已取消的控制器')
        self._consume()
        frame=getattr(self.task,'_patrol_last_world_frame',None)
        stamp=getattr(self.task,'_patrol_last_world_stamp',None)
        if frame is None or stamp is None or not 0<=self.clock.perf_counter()-stamp<=self.nav.config.frame_max_age:
            raise NavigationError('镜头巡航缺少新鲜世界帧；不把缺帧伪装成定位盲推')
        return frame,stamp

    def _watch_stall(self,frame,stamp):
        """持 W 期间比较小地图地形画面；不看定位结果，避免定位先验跟着推算一起“前进”。"""
        nav=self.nav
        started=nav._w_started
        if (getattr(frame,'ndim',None)!=3 or self.flight.direction_held!='W'
                or started is None or stamp<started+.5):
            self._stall_base=None
            return
        sample=minimap_motion_sample(frame)
        if sample is None:
            self._stall_base=None  # 海面/遮挡无纹理：未知不是静止。
            return
        base=self._stall_base
        if base is None or base[0]<started:
            self._stall_base=(stamp,sample)
            return
        if minimap_terrain_unchanged(base[1],sample) is not True:
            self._stall_base=(stamp,sample)
            return
        expected=nav.distance_after(base[0])-nav.distance_after(stamp)
        if (stamp-base[0]>=self.STALL_SECONDS
                and expected>=self.STALL_MIN_TRAVEL_M*nav.config.units):
            self._stall_detected=dict(since=base[0],at=stamp,expected_world=expected)
            self._stall_base=None

    def _can_skip_waypoint(self) -> bool:
        """检查当前航点是否允许跳过（非必达且后续还有航点）。"""
        return False  # 安全失败必须显式终止，不伪造过点。

    def _skip_current_waypoint(self, reason: str):
        """跳过当前无法到达的航点，推进游标并校准后继续巡航后续航点。"""
        entry = self.route[self.cursor]
        self._stop()
        self._settle_stop()
        name = entry.get('name') or entry.get('point_id') or f'wp-{self.cursor+1}'
        self.task.log_info(
            f'【自动跳过失败航点】航点 {self.cursor+1:02d}/{len(self.route)} ({name}) 无法到达（原因: {reason}），自动跳过前往下一航点',
            notify=True
        )
        now = self.clock.perf_counter()
        self.passed.append(dict(
            point_id=entry.get('point_id') or entry.get('id') or f'wp-{self.cursor}',
            kind='skipped',
            status='skipped',
            reason=reason,
            captured_at=now
        ))
        self.camera_report['events'].append(dict(
            event='waypoint_skipped',
            cursor=self.cursor,
            point_id=entry.get('point_id') or entry.get('id'),
            reason=reason,
            at=now
        ))
        self._stalls.pop(self.cursor, None)
        self._envelope_streak = 0
        self._progress_held = self.nav.total_held
        self._best_distance = None
        self._arc_best = self._arc_best_at = None
        self._stall_base = self._stall_detected = None

        self.cursor += 1
        next_entry = self.route[self.cursor]
        self.nav.enter_leg(Point(next_entry['x'], next_entry['y']), at=now, reason='skip_fallback')
        self._leg_cursor = self.cursor
        self.nav.reset_leg_turn_budget()
        self._anchor('skip_fallback')

    def _handle_stall(self):
        stall,self._stall_detected=self._stall_detected,None
        count=self._stalls.get(self.cursor,0)+1
        self._stalls[self.cursor]=count
        entry=self.route[self.cursor]
        self.camera_report['events'].append(dict(event='wall_stall',at=self.clock.perf_counter(),
            cursor=self.cursor,point_id=entry['point_id'],count=count,
            still_seconds=stall['at']-stall['since'],expected_world=stall['expected_world'],
            estimate_x=self.nav.estimate.x,estimate_y=self.nav.estimate.y))
        self.task.log_info(f'镜头巡航疑似顶墙：持 W {stall["at"]-stall["since"]:.1f}s 小地图地形未动'
                           f'（推算应移动 {stall["expected_world"]/self.nav.config.units:.0f}m），'
                           f'航点 {self.cursor+1:02d}/{len(self.route)} 第 {count} 次')
        if count>=self.MAX_STALLS_PER_POINT:
            if self._can_skip_waypoint():
                self._skip_current_waypoint('repeated_wall_stall')
                return
            self._stop()
            raise NavigationError(f'镜头航段 {self.cursor:02d}→{self.cursor+1:02d} 反复顶墙；'
                                  f'请在地图工作台调整该段航线绕开障碍')
        self._anchor('wall_stall')

    def _sense(self,frame,stamp):
        if self._last_frame is not None and stamp<=self._last_frame:
            return
        self._last_frame=stamp
        self._watch_stall(frame,stamp)
        # 角色角不依赖底图纹理，即使水域位置无解也继续读。
        self._heading_context(frame=frame,frame_id=str(stamp),captured_at=stamp)
        character=self.reader.read(frame,source='minimap_arrow')
        self.camera_report['heading_algorithm']=self._heading_diagnostics()
        self._consume()
        if character.heading is not None:
            self.nav.observe_character(character.heading,stamp,now=self.clock.perf_counter(),
                                       uncertainty_deg=getattr(character,'uncertainty_deg',12.))
            self.camera_report['last_character_evidence']=dict(captured_at=stamp,**character.to_dict())
            if self.nav.character_at==stamp:
                self.task._patrol_motion_heading=character.heading
        else:
            self.camera_report['last_character_rejection']=character.to_dict()
        if self._last_sensor_at is not None and stamp-self._last_sensor_at<.25:
            return
        self._last_sensor_at=stamp
        matcher=self.task._minimap_matcher
        if matcher is None:
            return
        prediction=self.nav.prediction_at(stamp)
        radius=max(12.*self.nav.config.units,min(self.nav.uncertainty,60.*self.nav.config.units))
        masked=bool(self.task.config.get('小地图图标遮挡掩膜',False))
        stats=self.report['calibration_strategy']
        stats['minimap_attempts']+=1
        result=matcher.locate(frame,world_visible=True,threshold=self.nav.config.watch_score,
                             occlusion_mask=masked,prior_world=prediction.as_tuple(),max_distance_units=radius)
        fallback=False
        if result is None and masked:
            # 可选遮挡掩膜失效时用同帧、同阈值、同可达范围的无掩膜候选；不降分。
            result=matcher.locate(frame,world_visible=True,threshold=self.nav.config.watch_score,
                                 occlusion_mask=False,prior_world=prediction.as_tuple(),max_distance_units=radius)
            fallback=result is not None
        fine_result=result
        structural_score=None
        structure=getattr(matcher,'locate_structure',None)
        structural_diagnostic=None
        if (callable(structure) and (result is None or result[1] < self.nav.config.trusted_score)):
            stats['structural_attempts']=stats.get('structural_attempts',0)+1
            candidate=structure(frame,world_visible=True,threshold=.4,occlusion_mask=False,
                                prior_world=prediction.as_tuple(),max_distance_units=radius)
            structural_diagnostic=getattr(matcher,'last_localization_diagnostics',None)
            if candidate is not None:
                structural_score=candidate[1]
                if result is None or math.dist(result[0],candidate[0]) <= 8.*self.nav.config.units:
                    result=candidate  # 方法标记保证只走watch一致性，分数高也不能升为trusted。
                    stats['structural_candidates']=stats.get('structural_candidates',0)+1
                else:
                    stats['structural_conflicts']=stats.get('structural_conflicts',0)+1
        self._consume()
        if result is None:
            self.nav._reset_speed_learning('minimap_unavailable')
            self.nav.last_rejection='minimap_unavailable'
            self.camera_report['last_position_rejection']=structural_diagnostic
            return
        (x,y),score,method=result
        # 细纹理可信帧（且须连续两帧一致才被采纳）峰位误差远小于小地图半径；结构/警戒帧仍按 45m。
        strong=float(score)>=self.nav.config.trusted_score and not str(method).startswith('structure_')
        error=(self.TRUSTED_MINIMAP_ERROR_M if strong else self.WATCH_MINIMAP_ERROR_M)*self.nav.config.units
        fix=PositionFix(Point(float(x),float(y)),stamp,'minimap',error,
                        float(score),str(method),False,str(stamp))
        if self.nav.observe_minimap(fix,now=self.clock.perf_counter()):
            stats['minimap_accepted']+=1
            stats['minimap_localizations']=stats['minimap_accepted']
            self.camera_report['last_position_evidence']=dict(captured_at=stamp,x=x,y=y,score=score,
                method=method,occlusion_mask_fallback=fallback,absolute_verified=False,
                fine_score=fine_result[1] if fine_result is not None else None,structural_score=structural_score)
            distance=fix.position.distance_to(Point(self.route[self.cursor]['x'],self.route[self.cursor]['y']))
            if self._best_distance is None or distance<self._best_distance-3.*self.nav.config.units:
                self._best_distance=distance
                self._progress_held=self.nav.total_held
        else:
            self.nav._reset_speed_learning('minimap_rejected')

    def _detect(self,frame,stamp):
        # 特殊图标维持 sensed/estimated 边界：不把高分位置提升为坐标认证。
        if callable(getattr(self.task,'_special_capture',None)):
            self.task._special_capture(frame,pose=self.nav.prediction_at(stamp).as_tuple(),
                pose_error=self.nav.uncertainty,pose_verified=False,frame_stamp=stamp)
            self._consume()
        if callable(getattr(self.task,'_publish_hud',None)):
            sample=None
            try:
                sample=self.task._publish_hud(frame,captured_at=stamp)
            except Exception as exc:
                self.task.log_info(f'镜头巡航附加 HUD 读取失败：{type(exc).__name__}: {exc}')
            self._consume()  # OCR处理尾部仍按旧时间段；新比例从现在生效。
            self._check_context()
            if sample is not None and sample.speed is not None:
                capture=getattr(sample,'speed_captured_at',None)
                if capture==stamp:
                    accepted=self.nav.observe_panel_speed(sample.speed,capture,now=self.clock.perf_counter(),
                        satiety=getattr(getattr(sample,'satiety',None),'level',None))
                    self.camera_report['last_speed_evidence']=dict(captured_at=capture,
                        panel_value=sample.speed,accepted=accepted,
                        model=self.nav.speed_model.snapshot(self.clock.perf_counter()))
                else:
                    self.camera_report['last_speed_rejection']='missing_exact_HUD_capture_timestamp'

    def _walk_leading_ground(self):
        """开头陆行段：先确认落地（飞行中传送来的要先退出飞行），按固定镜头步行到点，
        再原地起飞、按最后一个陆行点的升降爬升，并从步行终点重建镜头导航。"""
        task=self.task
        measurement,error=self._origin
        task._patrol_last_fix=(measurement,error)
        task._patrol_approach=None  # 逼近预算按航点重新计时，不继承上一条航线
        for _ in range(self.leading_ground):
            entry=self.route[self.cursor]
            task._first_stage(f'camera ground leg {self.cursor}/{len(self.route)}: walking to {entry["point_id"]}')
            self.flight.release_all()
            measurement,error=task._patrol_walk_leg(self.controller,None,self.route,self.cursor,measurement,error)
            task._patrol_last_fix=(measurement,error)
            self.passed.append(dict(point_id=entry['point_id'],kind='ground_walk'))
            task._patrol_approach=None
            self.cursor+=1
        walked=self.route[self.cursor-1]
        if self.cursor<len(self.route):
            task._first_stage('ground leg complete; takeoff, then this waypoint altitude')
            task._patrol_takeoff()
            task._patrol_record(measurement,error,'ground_walk_takeoff')
            task._patrol_waypoint_altitude(walked,self.cursor-1,measurement.position,brake=False)
        self._publish(force=True)
        old=self.nav
        # 步行没有转镜头：TP 落地朝向仍是镜头先验；位置是步行终点的小地图融合估计（未认证）。
        self.nav=CameraNavigation(PositionFix(measurement.position,self.clock.perf_counter(),'tp_cache',
                                              max(float(error),4.*old.config.units),verified=False,
                                              frame_id=measurement.frame_id),
                                  self.controller.heading,speed=old.speed,config=old.config,
                                  speed_model=old.speed_model)
        self.departure=measurement.position
        self._visit_path=[]
        self._leg_cursor=None
        self.camera_report.setdefault('ground_legs',[]).append(
            dict(walked=self.leading_ground,end_x=measurement.position.x,end_y=measurement.position.y,
                 uncertainty_world=float(error)))

    def _publish(self, *, force=False):
        now=self.clock.perf_counter()
        snapshot=self.nav.snapshot(now)
        self.camera_report['events'].extend(self.nav.events)
        self.nav.events.clear()
        self.camera_report['navigation']=snapshot
        self.camera_report['sensitivity_calibrated']=self.nav.sensitivity_calibrated
        self.report.update(route_cursor=self.cursor,current_target=self.route[self.cursor] if self.cursor<len(self.route) else None,
                           pulse_count=self.counter)
        state=(snapshot['heading_phase'],snapshot['position_phase'])
        if state!=self._last_state:
            labels={'align':'起飞镜头先验对齐','following':'W 前进确认角色跟随','confirmed':'角色航向已确认',
                    'minimap':'小地图跟踪','blind':'有界盲推'}
            text=' / '.join(labels.get(v,v) for v in state)
            self.task._first_stage(text)
            self.task.log_info('镜头导航阶段：'+text)
            self._last_state=state
        if force or self._last_trace_at is None or now-self._last_trace_at>=.35:
            self.task._patrol_trace(self.nav.estimate,self.nav.uncertainty,'estimated',
                                    label=f'camera:{self.cursor}',captured_at=now)
            self._last_trace_at=now
            self._visit_path.append(self.nav.estimate)
            self._visit_uncertainty=max(self._visit_uncertainty,self.nav.uncertainty)
            if self._visit_flushed_at is None:
                self._visit_flushed_at=now
            elif force or now-self._visit_flushed_at>=self.VISIT_FLUSH_SECONDS:
                self._flush_visits(now)
        self.controller.heading=self.nav.camera_heading
        if callable(getattr(self.task,'info_set',None)):
            self.task.info_set('当前坐标',f'{self.nav.estimate.x:.1f}, {self.nav.estimate.y:.1f}')
            fresh_character=(self.nav.character_at is not None
                             and 0<=now-self.nav.character_at<=self.nav.config.frame_max_age)
            self.task.info_set('当前朝向',f'{self.nav.character_heading:.1f}°' if fresh_character else '未确认')
            self.task.info_set('镜头先验',f'{self.nav.camera_heading:.1f}°（镜头先验，非静止角色角）')
            self.task.info_set('当前航点',f'{min(self.cursor+1,len(self.route)):02d}/{len(self.route):02d}')
            self.task.info_set('扫描进度',f'{min(self.cursor,len(self.route))}/{len(self.route)}')
            self.task.info_set('配准状态','观测' if self.nav.position_phase=='minimap' else '推算')

    def _check_turn_budget(self) -> bool:
        """检查转向预算：防死循环打转并按航点数动态分配全局预算。"""
        if self.nav.stop_reason:
            return False
        max_turn_deg = max(7200.0, len(self.route) * 540.0)
        max_pixels = max(72000, len(self.route) * 7200)
        if self.nav.total_pixels > max_pixels or self.nav.total_turn_degrees > max_turn_deg:
            if self._can_skip_waypoint():
                self._skip_current_waypoint('turn_budget_exhausted')
                return True
            raise NavigationError('镜头航线总转向预算耗尽；请核对灵敏度/识别，不继续旋转')
        return False

    def _path_control(self):
        """显式映射导航证据；没有实测速度时不以面板速度冒充。"""
        now=self.clock.perf_counter()
        nav=self.nav
        motion=getattr(nav,'motion_estimate',None)
        value=motion(now) if callable(motion) else None
        velocity=(Velocity(value.vx,value.vy,value.captured_at,value.residual_units,
                           value.quality,value.valid) if value is not None else Velocity())
        reference=self._path_references[self.cursor]
        position=nav.control_position(now)
        observation=Observation(now,position,nav._position_fresh(now),
            nav.character_heading,nav.character_at,nav.camera_heading,velocity,
            nav.speed_upper,self.flight.direction_held=='W',not self._coast_pending,
            self.controller.clearance(position),nav.last_fix.captured_at,
            max(0.,now-nav._w_started) if nav._w_started is not None else 0.)
        # 留出角色响应/位移确认窗；每帧重舵会反复清空同epoch证据。
        follow_gate=(self.flight.direction_held=='W' and nav.heading_phase=='following'
                     and nav._last_yaw_at is not None
                     and now-nav._last_yaw_at<min(2.0,nav.config.follow_timeout_seconds-.2))
        ready=(not follow_gate and (nav._last_yaw_at is None or now-nav._last_yaw_at>=.35))
        actuator=Actuator(nav.config.max_pixels/nav.config.pixels_per_degree,ready,
            max(1.5,.5/nav.config.pixels_per_degree),latency_seconds=min(.7,self._control_latency))
        self._path_state,intent=path_step(self._path_state,observation,reference,actuator)
        self._path_intent,self._path_intent_at=intent,now
        self.camera_report['controller']=dict(version=PATH_CONTROL_VERSION,
            intent=asdict(intent),reference=dict(cursor=reference.cursor,mode=reference.corner_mode,
            reason=reference.corner_reason,length=reference.length,cut_units=reference.cut_units,
            speed_bound=reference.speed_bound,max_curvature=reference.max_curvature),
            stats=dict(progress_units=self._path_state.progress,velocity_quality=velocity.quality))
        return intent

    def _dispatch_path_yaw(self,intent):
        """唯一yaw门：预算/屏幕检查→输入→消费旧运动尾→确认→commit。"""
        now=self.clock.perf_counter()
        if self.nav._last_yaw_at is not None and now-self.nav._last_yaw_at<.35:
            return False
        if not intent.yaw_delta_deg or intent.phase=='settle':
            return False
        moving=self.flight.direction_held=='W'
        dx=round(intent.yaw_delta_deg*self.nav.config.pixels_per_degree)*(1 if self.nav.config.invert else -1)
        dx=max(-self.nav.config.max_pixels,min(self.nav.config.max_pixels,dx))
        if not dx:
            return False
        self.task._patrol_budget()
        if self.nav.total_held==0.:
            if self._initial_yaws>=12 or now-self._started_at>=20.:
                raise NavigationError('起飞镜头先验对齐超过 20 秒/12 次；未进入无限转向')
            self._initial_yaws+=1
        operation=self.flight.camera_yaw_moving if moving else self.flight.camera_yaw
        accepted=operation(dx,screen_guard=self.task._patrol_cruise_guard)
        self._consume()
        detail=getattr(self.flight,'last_yaw_dispatch',None)
        if isinstance(detail,dict):
            self.camera_report['events'].append(dict(event='yaw_dispatch_timing',burst_index=0,**detail))
        if accepted is not True:
            raise NavigationError('镜头转向派发未确认；安全停止，不更新航向或盲目重试')
        self.nav.commit_yaw(dx,at=self.clock.perf_counter(),moving=moving)
        self.camera_report['events'].append(dict(event='path_yaw',at=now,version=PATH_CONTROL_VERSION,
            cursor=self.cursor,mouse_dx=dx,moving=moving,reason=intent.reason,
            desired_deg=intent.heading_deg,reference_s=intent.reference_s,
            actual_delta_deg=(1 if self.nav.config.invert else -1)*dx/self.nav.config.pixels_per_degree))
        self._check_turn_budget()
        return True

    def _acquire_role(self,intent):
        """计划停转后的低速角色跟随；与默认关闭的巡航duty完全分离。

        预算在进入前固定，不因停稳/重取帧/盲推重锚续期。
        """
        nav=self.nav
        now=self.clock.perf_counter()
        if nav.character_heading is None or nav.character_at is None or not nav._fresh(nav.character_at,now):
            return False  # 失箭头交给原有位移/大地图证据链，不伪称角色已对齐。
        gap=abs((intent.heading_deg-nav.character_heading+180.)%360.-180.)
        if gap<=25.:
            return False
        if not self._brake_enabled:
            # 无S时仍允许一次有界正常W跟随，不能悄悄打开用户刹车配置。
            return False
        started=now
        origin=nav.control_position(now)
        held_origin=nav.total_held
        max_seconds,max_held,max_cycles,max_distance=35.,10.,16,12.*nav.config.units
        desired=intent.heading_deg
        self.camera_report['events'].append(dict(event='follow_acquire_start',at=now,cursor=self.cursor,
            desired_deg=desired,max_seconds=max_seconds,max_held=max_held,max_cycles=max_cycles,
            max_distance_units=max_distance))
        previous_gap=gap
        stagnant=0
        for cycle in range(max_cycles):
            self.task._patrol_budget()
            now=self.clock.perf_counter()
            position=nav.control_position(now)
            if (now-started>=max_seconds or nav.total_held-held_origin>=max_held
                    or position.distance_to(origin)>max_distance):
                raise NavigationError('计划停转角色跟随预算耗尽；未续盲推预算')
            if not nav._position_fresh(now):
                raise NavigationError('计划停转角色跟随缺少新鲜位置证据')
            role=nav.character_heading
            gap=abs((desired-role+180.)%360.-180.)
            if gap<=15.:
                self.camera_report['events'].append(dict(event='follow_acquire_complete',at=now,
                    cursor=self.cursor,cycles=cycle,held_seconds=nav.total_held-held_origin,
                    elapsed_seconds=now-started,role_error_deg=gap,displacement_units=position.distance_to(origin)))
                self._path_state=ControlState(self.cursor,self._path_state.progress)
                return True
            if not self.controller.safe_leg(position,origin):
                raise NavigationError('计划停转角色跟随越过安全包络')
            # 每窗最多消耗12m转向区域的1/16；由加速积分上界反算，
            # 且保留至少.35s响应机会。慢响应若不足由固定预算明确失败。
            pulse_seconds=max(.35,min(.65,math.sqrt(2.*.9*(max_distance/16.)/nav.speed_upper)))
            stop_at=now+pulse_seconds
            while self.clock.perf_counter()<stop_at:
                outcome=self._forward(position)
                if outcome is not None:
                    raise NavigationError('计划停转角色跟随安全包络不足')
                frame,stamp=self._guard()
                self._sense(frame,stamp)
            self._stop('follow_acquire_brake')
            if self._brakes==0:
                self._brake('follow_acquire_low_speed')
            self._settle_stop()
            now=self.clock.perf_counter()
            current_gap=abs((desired-nav.character_heading+180.)%360.-180.)
            stagnant=stagnant+1 if current_gap>previous_gap-2. else 0
            self.camera_report['events'].append(dict(event='follow_acquire_cycle',at=now,cursor=self.cursor,
                cycle=cycle+1,role_error_deg=current_gap,held_seconds=nav.total_held-held_origin,
                elapsed_seconds=now-started,brakes=self._brakes))
            if stagnant>=3:
                raise NavigationError('计划停转角色跟随没有实测角进展')
            previous_gap=current_gap
        raise NavigationError('计划停转角色跟随次数耗尽')

    def _yaw(self,action):
        # 兼容旧入口；action不再拥有第二套目标。
        if self.flight.direction_held=='W':
            self._stop('path_alignment')
            self._settle_stop()
        return self._dispatch_path_yaw(self._path_control())

    def _recover_alignment(self, reason):
        """有界停稳→当前位置静止对准→交还W确认；绝不重置盲推额度。"""
        recovery_cursor=self.cursor
        count, spent=self._recoveries.get(recovery_cursor,(0,0.))
        self._stop(reason)
        self._turn_episode=None
        self.nav.speed_learning_paused=False
        if count>=self.MAX_RECOVERIES_PER_LEG or spent>=self.MAX_RECOVERY_SECONDS_PER_LEG:
            raise NavigationError('镜头本航段本地恢复次数/总时长耗尽；安全停止')
        started=self.clock.perf_counter()
        self._recoveries[self.cursor]=(count+1,spent)
        self._recovery_align=True
        self.camera_report['events'].append(dict(event='local_recovery_start',at=started,
            cursor=self.cursor,reason=reason,recovery_index=count+1))
        try:
            self._settle_stop()
            align_started=self.clock.perf_counter()
            for _ in range(self.RECOVERY_MAX_YAWS+1):
                now=self.clock.perf_counter()
                if (now-align_started>self.RECOVERY_ALIGN_SECONDS
                        or spent+now-started>=self.MAX_RECOVERY_SECONDS_PER_LEG):
                    raise NavigationError('镜头本航段本地恢复对准超时；安全停止')
                self.task._patrol_budget()
                frame,stamp=self._guard()
                self._sense(frame,stamp)
                now=self.clock.perf_counter()
                entry=self.route[self.cursor]
                target=Point(entry['x'],entry['y'])
                radius=(self.task._patrol_must_reach_radius() if entry.get('must_reach') else
                        self.task._patrol_waypoint_radius(entry))
                if (self.nav.reached(target,now=now,radius=radius,
                        must_reach=bool(entry.get('must_reach')),final=self.cursor==len(self.route)-1)
                        or not entry.get('must_reach') and self.cursor<len(self.route)-1
                        and self.nav.arrival_pending(target,now=now,radius=radius)):
                    self._finish_current_arrival(entry,target,radius)
                    return  # 一张粗位置仅交回等待；不能在本地恢复里反复空派发。
                if (not self.nav._position_fresh(now) or self.nav.character_at is None
                        or not self.nav._fresh(self.nav.character_at,now)):
                    self._anchor('W_follow_evidence_timeout')
                    return
                entry=self.route[self.cursor]
                target=Point(entry['x'],entry['y'])
                position=self.nav.control_position(now)
                intent=self._path_control()
                desired=intent.heading_deg
                error=(desired-self.nav.camera_heading+180.)%360.-180.
                if abs(error)<=max(self.nav.config.deadzone_deg,min(15.,self.nav.heading_uncertainty_deg)):
                    # 静止箭头只用于证据可用性，不用于改写镜头先验。
                    self.nav.heading_phase='align'
                    self.nav._follow_started=self.nav._follow_wall_started=None
                    self.nav._follow_held_origin=self.nav.total_held
                    self._recovery_aligned_at=now
                    self.nav._recovery_follow_seconds=min(8.,max(self.nav.config.follow_timeout_seconds,
                        abs((self.nav.camera_heading-self.nav.character_heading+180.)%360.-180.)/self.ARC_TURN_RATE_DEG+.8))
                    self.nav.enter_leg(target,at=now,reason='local_recovery_aligned')
                    self._arc_best=self._arc_best_at=None
                    self._arc_trend=[]
                    self.camera_report['events'].append(dict(event='local_recovery_aligned',at=now,
                        cursor=self.cursor,reason=reason,camera_error_deg=error,
                        blind_held_seconds=self.nav.blind_held,
                        blind_distance_m=self.nav.blind_distance/self.nav.config.units))
                    return
                # 复用派发权限门和maxpx；下一轮仍重新取当前位置，不能直接起步。
                if self._dispatch_path_yaw(intent)=='arrival':
                    self._finish_current_arrival(entry,target,radius)
                    return
            raise NavigationError('镜头本地恢复静止转向次数耗尽；安全停止')
        finally:
            self._recovery_align=False
            self._recoveries[recovery_cursor]=(count+1,spent+self.clock.perf_counter()-started)

    def _leg_start(self):
        if self.cursor==0 or self.cursor==1 and self.passed and self.passed[0]['kind']=='tp_departure':
            return self.departure
        return Point(self.route[self.cursor-1]['x'],self.route[self.cursor-1]['y'])

    def _corner_turn(self):
        """当前航点处的转角（度）；终点返回 None。"""
        if self.cursor+1>=len(self.route):
            return None
        start=self._leg_start()
        here=self.route[self.cursor]
        after=self.route[self.cursor+1]
        incoming=math.degrees(math.atan2(here['y']-start.y,here['x']-start.x))
        outgoing=math.degrees(math.atan2(after['y']-here['y'],after['x']-here['x']))
        return abs((outgoing-incoming+180.)%360.-180.)

    def _arc_point(self):
        """只有完整通过曲率/长度/clearance门的路径才允许连续。"""
        return (self.cursor<len(self._path_references)
                and self._path_references[self.cursor].corner_mode=='fillet')

    def _arc_pass(self,radius):
        if not self._arc_point() or self.flight.direction_held!='W':
            return False
        intent=self._path_control()
        if not intent.reference_complete:
            return False
        now=self.clock.perf_counter()
        entry=self.route[self.cursor]
        self.passed.append(dict(point_id=entry['point_id'],kind='path_fillet_measured_pass',
            position_source='minimap',captured_at=self.nav.last_fix.captured_at))
        self.camera_report['events'].append(dict(event='path_fillet_pass',at=now,cursor=self.cursor,
            reference_s=intent.reference_s,cross_track_units=intent.cross_track_units))
        self.cursor+=1
        self._progress_held=self.nav.total_held
        self._best_distance=None
        self.nav.reset_leg_turn_budget()
        return True

    def _check_coast_envelope(self):
        now=self.clock.perf_counter()
        p=self.nav.control_position(now)
        # 松键后的包络必须沿残速账本的释放轴，不能被后来箭头/镜头先验换轴。
        heading=(self.nav._coast_heading if self.nav._coast_origin is not None
                 else self.nav.motion_heading_at(now))
        a=math.radians(heading)
        bound=self.nav.speed_upper*max(self.WINDOW_SECONDS,self.TURN_W_OFF_SECONDS)
        step=Point(p.x+math.cos(a)*bound,p.y+math.sin(a)*bound)
        margin=self.nav.uncertainty+2.*self.nav.config.units
        if (not self.controller.safe_leg(p,step) or self.controller.clearance(p)<margin
                or self.controller.clearance(step)<margin+bound*.5):
            raise NavigationError('间断W滑行越过安全包络；不把off当作静止')

    def _turn_throttle(self, error=None):
        """明显转向才间断 W；off 继续主循环感知，绝不进入 S/settle。"""
        now=self.clock.perf_counter()
        episode=self._turn_episode
        if episode is None:
            if not self._turn_throttle_enabled:
                return False
            if (error is None or abs(error)<self.TURN_ENTER_DEG or self.flight.direction_held!='W'
                    or not self.nav._position_fresh(now) or self.nav.character_at is None
                    or not self.nav._fresh(self.nav.character_at,now)
                    or self.nav.blind_held>=self.nav.config.blind_seconds*.75):
                return False
            # 贴边watch误差应交回原有包络→重锚链路，不先松W再发现无滑行余量。
            p=self.nav.control_position(now)
            reserve=self.nav.speed_upper*(self.TURN_W_OFF_SECONDS+self.TURN_W_ON_SECONDS)
            if self.controller.clearance(p)<self.nav.uncertainty+reserve+2.*self.nav.config.units:
                return False
            self._turn_episode_serial+=1
            episode=self._turn_episode=dict(started=now,phase_at=now,phase='on',cycles=0,
                held_origin=self.nav.total_held,settled_since=None,id=self._turn_episode_serial)
            self.nav.speed_learning_paused=True
            # 首次进入 episode 给一次有限角色转弯窗；松按/后续 yaw 不续期。
            self.nav._recovery_follow_seconds=max(self.nav._recovery_follow_seconds,8.)
            self.nav._reset_speed_learning('turn_throttle_start')
            self.camera_report['events'].append(dict(event='turn_throttle_start',at=now,
                episode=episode['id'],error_deg=error,on_seconds=self.TURN_W_ON_SECONDS,
                off_seconds=self.TURN_W_OFF_SECONDS))
        if now-episode['started']>=self.TURN_MAX_SECONDS or episode['cycles']>=self.TURN_MAX_CYCLES:
            self._arc_recovery_reason='turn_throttle_budget_exhausted'
            self._recover_alignment(self._arc_recovery_reason)
            return True
        if error is not None and abs(error)<=self.TURN_EXIT_DEG:
            if episode['settled_since'] is None:
                episode['settled_since']=now
            if now-episode['settled_since']>=self.TURN_EXIT_STABLE_SECONDS and episode['phase']=='on':
                self.camera_report['events'].append(dict(event='turn_throttle_end',at=now,
                    episode=episode['id'],cycles=episode['cycles'],
                    held_seconds=self.nav.total_held-episode['held_origin']))
                self._turn_episode=None
                self.nav.speed_learning_paused=False
                self.nav._reset_speed_learning('turn_throttle_end_reaccelerating')
                return False
        elif error is not None:
            episode['settled_since']=None
        if episode['phase']=='on' and now-episode['phase_at']>=self.TURN_W_ON_SECONDS:
            self.flight.release_all()
            self._consume()
            self.nav.stop_forward(self.clock.perf_counter())
            with self.flight._lock:
                if self.flight._held_keys:
                    raise NavigationError('间断W松键未确认；禁止冒充off继续转向')
            episode.update(phase='off',phase_at=self.clock.perf_counter(),cycles=episode['cycles']+1)
            self.camera_report['events'].append(dict(event='turn_throttle_off',at=self.clock.perf_counter(),
                episode=episode['id'],cycle=episode['cycles']))
        if episode['phase']=='off':
            self._check_coast_envelope()
            if now-episode['phase_at']<self.TURN_W_OFF_SECONDS:
                return True
            episode.update(phase='on',phase_at=now)
            # 仅 _forward 的包络检查后可重按；不在 off 发 moving yaw。
            return False
        return False

    def _arc_steer(self,aim,start=None,target=None):
        """兼容入口；生产不再运行vector-field/snap。"""
        intent=self._path_control()
        if not intent.hold_w:
            return 'diverged'
        return 'stepped' if self._dispatch_path_yaw(intent) else 'hold'

    def _forward(self,aim,*,bounded_approach=False):
        now=self.clock.perf_counter()
        if self._turn_throttle():
            self.clock.sleep(.05)
            return None
        p=self.nav.control_position(now)
        heading=math.radians(self.nav.motion_heading_at(now))
        sleep_seconds=.10
        if bounded_approach and self.nav.heading_confirmed:
            # 0.3s反复起步几乎耗在加速；依据到点剩余距离选择0.2～0.6s有界窗。
            target=Point(self.route[self.cursor]['x'],self.route[self.cursor]['y'])
            radius=self.task._patrol_waypoint_radius(self.route[self.cursor])
            remaining=max(0.,p.distance_to(target)-radius*.65)
            sleep_seconds=min(.6,max(.2,math.sqrt(2.*.9*remaining/max(self.nav.speed,1.))))
        travel_window=max(self.WINDOW_SECONDS,sleep_seconds)
        step=Point(p.x+math.cos(heading)*self.nav.speed_upper*travel_window,
                    p.y+math.sin(heading)*self.nav.speed_upper*travel_window)
        # 按本窗终点离墙距离判定：正对墙时等价于旧式（当前点余量 ≥1.5 窗+误差），
        # 贴墙平行飞时不再因“假设正对墙”误停（用户手绘精确边界后 212 最近仅 17.6m）。
        if not self.controller.safe_leg(p,step) or not self.controller.safe_leg(p,aim):
            raise NavigationError('镜头航段越过已知边界/障碍安全包络；未发送前进')
        here,ahead=self.controller.clearance(p),self.controller.clearance(step)
        reserve=self.nav.speed_upper*travel_window*.5
        def fits(error):
            margin=2.*self.nav.config.units+error
            return here>=margin and ahead>=margin+reserve
        if not fits(self.nav.uncertainty):
            anchored=self.ANCHORED_ERROR_M*self.nav.config.units
            # 几何上够宽、只是小地图 watch 帧把误差撑大：停下开大地图重锚，而不是终止航线。
            if self.nav.uncertainty>anchored*1.5 and fits(anchored):
                moved=self._envelope_held is None or self.nav.total_held-self._envelope_held>.5
                self._envelope_streak=1 if moved else self._envelope_streak+1
                self._envelope_held=self.nav.total_held
                if self._envelope_streak>self.MAX_ENVELOPE_ANCHORS_IN_PLACE:
                    raise NavigationError('贴边航段原地重锚后定位误差仍过大；请在地图工作台把该段航线移离边界')
                self.camera_report['events'].append(dict(event='envelope_uncertainty',at=now,
                    clearance_world=here,step_clearance_world=ahead,uncertainty_world=self.nav.uncertainty))
                return 'envelope_uncertainty'
            raise NavigationError('镜头航段越过已知边界/障碍安全包络；未发送前进')
        if self.flight.direction_held!='W':
            if self._heading_recovery is not None:
                self._heading_recovery['attempts']+=1
                self._check_heading_recovery()
            if self.flight.start_direction('W',screen_guard=self.task._patrol_cruise_guard) is not True:
                raise NavigationError('镜头 W 派发未确认；未开始盲推')
            self.nav.start_forward(self.clock.perf_counter())
            if self._turn_episode is None:
                self._arc_best=self._arc_best_at=None
                self._arc_trend=[]
        now=self.clock.perf_counter()
        if self._last_window_at is None or now-self._last_window_at>=self.WINDOW_SECONDS:
            self.counter+=1
            self.task._patrol_run_pulses=self.counter
            self._last_window_at=now
        self.clock.sleep(sleep_seconds)
        if bounded_approach and self.nav.heading_confirmed:
            self._stop()
            self._settle_stop()

    VISIT_FLUSH_SECONDS=3.

    def _flush_visits(self,now=None,*,break_line=False):
        """把累积的轨迹折线写入今日已访问。``break_line``：后面的位置会跳变（重锚），不与本段相连。"""
        record=getattr(self.task,'_record_path_visits',None)
        path=self._visit_path
        if callable(record) and len(path)>=2:
            ids=record(list(path),self._visit_uncertainty,f'camera_path:{self.cursor}')
            if ids:
                self.camera_report['events'].append(dict(event='path_visits',
                    at=self.clock.perf_counter() if now is None else now,points=len(path),visited=len(ids),
                    uncertainty_world=self._visit_uncertainty))
        # 下一段从本段末点接上，保证折线连续；跳变处整段清空。
        self._visit_path=[] if break_line or not path else [path[-1]]
        self._visit_uncertainty=0. if not self._visit_path else self.nav.uncertainty
        self._visit_flushed_at=None if now is None else now

    def _anchor(self,reason):
        self._stop(reason)
        self._turn_episode=None
        self.nav.speed_learning_paused=False
        self._heading_reset('bigmap_reanchor')
        self._flush_visits(break_line=True)
        if self.strategy=='仅小地图':
            raise NavigationError(f'仅小地图证据不足（{reason}）；不静默打开大地图')
        if self.nav.reanchors>=self.MAX_REANCHORS:
            raise NavigationError('镜头本航线重锚次数上限；安全停止')
        if reason=='W_follow_evidence_timeout':
            self._heading_anchors+=1
            if self._heading_anchors>2:
                raise NavigationError('角色跟随证据连续缺失；不反复开图')
        if reason=='no_measured_progress':
            self._no_progress_anchors+=1
            if self._no_progress_anchors>1:
                raise NavigationError('大地图重锚后仍无实测进展；请检查障碍，不自动乱飞/传送')
        self._anchor_serial+=1
        label=f'camera_anchor_{self._anchor_serial}'
        self.camera_report['events'].append(dict(event='reanchor_requested',at=self.clock.perf_counter(),
                                                   reason=reason,**self.nav.snapshot()))
        self.task.log_info(f'镜头最终重锚：{REASONS.get(reason,reason)}；实际 W {self.nav.blind_held:.2f}s / '
                          f'盲推距离 {self.nav.blind_distance/self.nav.config.units:.1f}m（不是周期校准）')
        self.task._camera_bigmap_heading=None
        previous_absolute=self.nav.last_absolute
        held_since_absolute=self.nav._anchor_motion
        # 松 W 不是停稳；开图前继续屏幕门/感知，等残速保守窗结束。
        # 不递归调用 settle（它自身可触发重锚），也不靠模拟器清零速度。
        if self.nav._coast_origin is not None:
            deadline=self.nav._coast_origin+self.nav._coast_duration
            samples=[]
            while self.clock.perf_counter()<deadline:
                self.task._patrol_budget()
                frame,stamp=self._guard()
                # 跟随故障重锚不能让开图前顺手读到的世界箭头替代缺失的verify箭头。
                if reason!='W_follow_evidence_timeout':
                    self._sense(frame,stamp)
                fix=self.nav.last_fix
                if (self.nav._position_fresh(self.clock.perf_counter())
                        and fix.captured_at>=self.nav._coast_origin
                        and (not samples or fix.captured_at>samples[-1].captured_at)):
                    samples=(samples+[fix])[-3:]
                    if (len(samples)==3 and samples[-1].captured_at-samples[0].captured_at>=.35
                            and max(p.position.distance_to(q.position) for p in samples for q in samples)<=1.5*self.nav.config.units):
                        # watch只省去开图前等待，不确认静止；仍必须同次大图两帧独立验证。
                        break
                self.clock.sleep(min(.08,max(0.,deadline-self.clock.perf_counter())))
            self._consume()
        # 同一次开图内先核对/采纳，再关闭；关闭处理不能让有效快照反过期。
        first,first_error=self._measure('bigmap_first',lambda:
            self.task._patrol_observe_with_retry(label,leave_map_open=True))
        first_heading=getattr(self.task,'_camera_bigmap_heading',None)
        self.clock.sleep(.25)
        measurement,error=self._measure('bigmap_verify',lambda:
            self.task._patrol_observe_with_retry(label+'_verify',leave_map_open=True))
        frames=2
        if self.clock.perf_counter()-measurement.captured_at>8.:
            # 如果慢的是识别本身而非关图，只允许再取一帧；绝不伪造采集时刻。
            first,first_error=measurement,error
            first_heading=getattr(self.task,'_camera_bigmap_heading',None)
            measurement,error=self._measure('bigmap_fresh_retry',lambda:
                self.task._patrol_observe_with_retry(label+'_verify_fresh',attempts=1,leave_map_open=True))
            frames+=1
        self._check_context()
        if (measurement.context!=self.task._wasd_context or first.context!=measurement.context
                or not first.verified or not measurement.verified
                or measurement.captured_at-first.captured_at<.2 or measurement.frame_id==first.frame_id):
            raise NavigationError('重锚缺少同会话两张不同采集时刻的已验证帧')
        if first.position.distance_to(measurement.position)>3.*self.nav.config.units:
            raise NavigationError('大地图停键后位置仍在变化或配准冲突；不确认终点/重置预算')
        evidence=getattr(self.task,'_camera_bigmap_heading',None)
        heading=(evidence.get('heading') if isinstance(evidence,dict)
                 and evidence.get('captured_at')==measurement.captured_at else None)
        if (heading is not None and isinstance(first_heading,dict)
                and first_heading.get('captured_at')==first.captured_at and first_heading.get('heading') is not None
                and abs((heading-first_heading['heading']+180)%360-180)>8.):
            raise NavigationError('大地图角色箭头在停键复核期间仍转动；不作为镜头确认')
        if previous_absolute is not None and held_since_absolute>=2.:
            moved=previous_absolute.position.distance_to(measurement.position)
            margin=previous_absolute.uncertainty+error
            if moved+margin < self.nav._anchor_distance*.15:
                self.camera_report['events'].append(dict(event='blind_progress_rejected',
                    at=measurement.captured_at,measured_distance_world=moved,
                    measurement_margin_world=margin,held_seconds=held_since_absolute))
                raise NavigationError('盲推后大地图仍无足够实测进展；请核对障碍或速度，不重复盲飞')
        if reason=='W_follow_evidence_timeout' and heading is None:
            raise NavigationError('朝向拒识：小地图跟随/位移方向及大地图箭头均不可用；安全停止')
        self.nav.accept_bigmap(self._fix(measurement,error),now=self.clock.perf_counter(),
                               character_heading=heading,stationary_verified=True)
        needs_follow=reason=='W_follow_evidence_timeout' and not self.nav.heading_confirmed
        if needs_follow and heading is None:
            raise NavigationError('朝向拒识：小地图跟随/位移方向及大地图箭头均不可用；安全停止')
        self._coast_pending=False
        self.nav.enter_leg(Point(self.route[self.cursor]['x'],self.route[self.cursor]['y']),
                           at=self.clock.perf_counter(),reason='bigmap_anchor')
        self.camera_report['last_stationary_anchor']=dict(first_capture=first.captured_at,
            verified_capture=measurement.captured_at,position_jitter_world=first.position.distance_to(measurement.position),
            first_error_world=first_error,verified_error_world=error,frames=frames)
        self.report['calibration_strategy']['bigmap_midroute_fixes']+=1
        self.task._patrol_last_fix=(measurement,error)
        # 潜在刷盘放在关图前，关图后只交还已采纳证据和短处理窗。
        self.task._patrol_trace(measurement.position,error,'verified',label=label,captured_at=measurement.captured_at)
        self.task._patrol_record(measurement,error,label)
        self._visit_path=[]  # 新轨迹从大地图实测点起，不连旧推算（防把重锚跳变当飞过）
        self._consume()
        with self.flight._lock:
            if self.flight._held_keys:
                raise NavigationError('关图前移动键未释放')
        close_started=self.clock.perf_counter()
        self._measure('bigmap_close',lambda:self.task._first_transition('world'))
        self._consume()
        self._check_context()
        with self.flight._lock:
            released=not self.flight._held_keys
        ready=self.clock.perf_counter()
        self.nav.complete_map_close(measurement.captured_at,started_at=close_started,
                                    ready_at=ready,keys_released=released)
        self.task._first_world_ready_at=ready
        self._progress_held=self.nav.total_held
        self._best_distance=None
        self._last_frame=self._last_sensor_at=None
        self._stall_base=self._stall_detected=None
        self._last_trace_at=ready
        if needs_follow:
            # 有效静止箭头仅证明角色角可读。关图一次后，有界 W 才能确认镜头。
            self.nav.heading_phase='align'
            self.nav._follow_started=self.nav._follow_wall_started=None
            self._heading_recovery=dict(started=ready,held=self.nav.total_held,
                distance=self.nav._anchor_distance,attempts=0,anchor=self.nav.reanchors)
            self.camera_report['events'].append(dict(event='anchor_W_validation_pending',at=ready,
                character_heading=heading,camera_prior=self.nav.camera_heading,
                max_seconds=8.,max_held_seconds=4.,max_distance_m=45.,max_starts=4))
        self._publish()

    def _check_heading_recovery(self):
        recovery=self._heading_recovery
        now=self.clock.perf_counter()
        if recovery is not None:
            if self.nav.heading_confirmed:
                self.camera_report['events'].append(dict(event='anchor_W_validation_confirmed',at=now,
                    held_seconds=self.nav.total_held-recovery['held']))
                self._heading_recovery=None
            elif (now-recovery['started']>=8. or self.nav.total_held-recovery['held']>=4.
                  or self.nav._anchor_distance-recovery['distance']>=45.*self.nav.config.units
                  or recovery['attempts']>=4):
                self._stop('anchor_W_validation_budget_exhausted')
                raise NavigationError('重锚后W跟随验证不足：时间/距离/次数预算耗尽；不循环开图')
        healthy=(self.nav.heading_confirmed and self.nav._position_fresh(now)
                 and self.nav.camera_source in ('minimap_arrow+W_follow','minimap_displacement'))
        if not healthy:
            self._heading_stable_since=None
        elif self._heading_stable_since is None:
            self._heading_stable_since=(now,self.nav.total_held,self.nav.last_fix.position)
        else:
            at,held,position=self._heading_stable_since
            if (now-at>=1.5 and self.nav.total_held-held>=1.
                    and self.nav.last_fix.position.distance_to(position)>=6.*self.nav.config.units):
                if self._heading_anchors:
                    self.camera_report['events'].append(dict(event='heading_failure_streak_cleared',at=now,
                        previous_failures=self._heading_anchors,total_reanchors=self.nav.reanchors))
                self._heading_anchors=0

    def _control_radius(self,entry,radius):
        # 业务12m到达容差不等于可从半径外沿切换下个控制参考。
        protected=entry.get('must_reach') or self.cursor==len(self.route)-1
        return radius if protected or self._arc_point() else min(radius,3.*self.nav.config.units)

    def _finish_current_arrival(self, entry, target, radius):
        control_radius=self._control_radius(entry,radius)
        now=self.clock.perf_counter()
        if (not entry.get('must_reach') and self.cursor<len(self.route)-1
                and self.nav.control_position(now).distance_to(target)>control_radius):
            return False
        self._stop()
        self._settle_stop()
        if self.nav.control_position(self.clock.perf_counter()).distance_to(target)>control_radius:
            return False
        if not self.nav.reached(target, now=self.clock.perf_counter(),
                must_reach=bool(entry.get('must_reach')), final=self.cursor==len(self.route)-1, radius=radius):
            return False
        proof=self.nav.arrival_evidence
        kind=self.nav.arrival_kind
        self.task._patrol_waypoint_altitude(entry,self.cursor,proof.position)
        self.passed.append(dict(point_id=entry['point_id'],kind=kind,
            position_source=proof.source,captured_at=proof.captured_at))
        if kind=='minimap_endpoint_confirmed':
            # 终点静止小地图证据：轨迹标为实测点痕，但不写每日“已确认”（仍需大地图）。
            self.task._patrol_trace(proof.position,proof.uncertainty,'estimated',
                label=f'camera_endpoint_minimap:{self.cursor}',captured_at=proof.captured_at)
            self.task.log_info(f'镜头终点小地图静止确认：{proof.position.x:.1f}, {proof.position.y:.1f}'
                               f'（分数 {proof.score:.3f}，未打开大地图）')
        self.cursor+=1
        self._progress_held=self.nav.total_held
        self._best_distance=None
        self.nav.reset_leg_turn_budget()
        return True

    def run(self):
        self.task._camera_navigation_active=True
        self.task._camera_navigation_reader=self.reader
        try:
            tp=self.report.get('teleport',{}).get('target',{})
            if (not self.route[0].get('must_reach') and all(isinstance(tp.get(k),(int,float)) for k in ('x','y'))
                    and math.dist((self.route[0]['x'],self.route[0]['y']),(tp['x'],tp['y']))<=2.):
                self.task._patrol_waypoint_altitude(self.route[0],0,self.nav.estimate,brake=False)
                self.passed.append(dict(point_id=self.route[0]['point_id'],kind='tp_departure'))
                self.cursor=1
            if self.leading_ground:
                if self.cursor!=1:
                    raise NavigationError('开头陆行段要求航点 1 是本次传送的 TP 起点；未发送移动')
                self._walk_leading_ground()
            while self.cursor<len(self.route):
                self.task._patrol_budget()
                if self.counter-self.initial_counter>=self.route_cap or self.counter>=self.task._patrol_run_pulse_cap:
                    return dict(status='bounded camera movement budget reached',pulses=self.counter,
                                passed=self.passed,waypoints=len(self.route))
                if self.clock.perf_counter()-self._started_at>300. and self.counter==self.initial_counter:
                    raise NavigationError('镜头未发出有效 W；停止空转')
                iteration_started=self.clock.perf_counter()
                if self._leg_cursor!=self.cursor:
                    self.nav.enter_leg(Point(self.route[self.cursor]['x'],self.route[self.cursor]['y']),
                                       at=iteration_started)
                    self._leg_cursor=self.cursor
                entry=self.route[self.cursor]
                target=Point(entry['x'],entry['y'])
                radius=(self.task._patrol_must_reach_radius() if entry.get('must_reach') else
                        self.task._patrol_waypoint_radius(entry))
                # 先消费刚复核好的静止绝对到达证据，再取世界小地图；后者不能夺走终点结论。
                if (self.nav.reached(target,now=self.clock.perf_counter(),
                        must_reach=bool(entry.get('must_reach')),final=self.cursor==len(self.route)-1,radius=radius)
                        and self.nav.arrival_evidence.verified):
                    if self._finish_current_arrival(entry,target,radius):
                        continue
                frame,stamp=self._measure('guard',self._guard)
                self._measure('sense',lambda:self._sense(frame,stamp))
                self._measure('detect',lambda:self._detect(frame,stamp))
                self._consume()
                self._check_heading_recovery()
                if self._stall_detected is not None:
                    self._handle_stall()
                    continue
                entry=self.route[self.cursor]
                target=Point(entry['x'],entry['y'])
                start=(self.departure if self.cursor==0 or self.cursor==1 and self.passed and self.passed[0]['kind']=='tp_departure' else
                       Point(self.route[self.cursor-1]['x'],self.route[self.cursor-1]['y']))
                position=self.nav.control_position(self.clock.perf_counter())
                aim=active_leg_aim(position,start,target,units=self.nav.config.units,
                                   lookahead_m=self.LEG_LOOKAHEAD_M)
                radius=(self.task._patrol_must_reach_radius() if entry.get('must_reach') else
                        self.task._patrol_waypoint_radius(entry))
                if self._arc_pass(radius):
                    continue  # 不停键换段；下一轮按新航段前视点继续弧线转向。
                control_radius=(max(.1,.05*self.nav.config.units) if self._arc_point()
                                else self._control_radius(entry,radius))
                action=self.nav.decide(target,now=self.clock.perf_counter(),aim=aim,
                    final=self.cursor==len(self.route)-1,must_reach=bool(entry.get('must_reach')),radius=control_radius,
                    allow_extended_blind=(not entry.get('must_reach')
                        and position.distance_to(target)>40.*self.nav.config.units+self.nav.uncertainty))
                if (action.kind=='forward' and self.nav.heading_confirmed
                        and self.nav._position_fresh(self.clock.perf_counter())
                        and self.nav.total_held-self._progress_held>=6.
                        and self._best_distance is not None and self._best_distance>radius):
                    self._anchor('no_measured_progress')
                    continue
                turning_corner=False
                if self.cursor+1<len(self.route):
                    after=self.route[self.cursor+1]
                    outgoing=Point(after['x'],after['y'])
                    incoming_angle=math.degrees(math.atan2(target.y-start.y,target.x-start.x))
                    outgoing_angle=math.degrees(math.atan2(outgoing.y-target.y,outgoing.x-target.x))
                    turning_corner=abs((outgoing_angle-incoming_angle+180.)%360.-180.)>=5.
                braking_radius=radius+self.nav.speed_upper*(max(.35,self._control_latency)+self._coast_reserve_seconds)
                if (turning_corner and not self._arc_point() and self.nav._position_fresh(self.clock.perf_counter())
                        and position.distance_to(target)<=braking_radius and self.nav.heading_confirmed
                        and self.flight.direction_held=='W' and self.cursor not in self._braked_corners):
                    self._braked_corners.add(self.cursor)
                    self.camera_report['events'].append(dict(event='corner_brake',at=self.clock.perf_counter(),
                        cursor=self.cursor,distance_world=position.distance_to(target),
                        braking_radius_world=braking_radius,control_latency_seconds=self._control_latency,
                        coast_reserve_seconds=self._coast_reserve_seconds,speed_upper_world=self.nav.speed_upper))
                    self._stop()
                    self._settle_stop()
                    continue
                self._measure('publish',self._publish)
                self._stop_reason=action.reason
                if self._heading_recovery is not None and action.kind in ('recover','reanchor') and action.reason not in ('route_end_confirmation','must_reach_confirmation'):
                    self._stop('anchor_W_validation_failed')
                    raise NavigationError('重锚后W跟随验证不足：'+str(self.nav.follow_rejection or action.reason)+'；不循环开图')
                if action.kind=='recover':
                    self._recover_alignment(action.reason)
                    continue
                if action.kind=='stop':
                    raise NavigationError('镜头导航安全停止：'+REASONS.get(action.reason,action.reason))
                if action.kind=='reanchor':
                    self._anchor(action.reason)
                    continue
                if action.kind=='reached':
                    self._finish_current_arrival(entry,target,radius)
                    continue  # 停键滑行后若离开半径，继续逼近而非提前推进航段。
                if action.kind=='wait':
                    self._stop()
                    self._settle_stop()
                    self.clock.sleep(.08)
                    continue
                bounded=(turning_corner and self.cursor in self._braked_corners
                         and position.distance_to(target)<=braking_radius)
                intent=self._path_control()
                if not intent.hold_w:
                    if self.flight.direction_held=='W':
                        self._stop(intent.reason)
                        self._settle_stop()
                        self._path_state=ControlState(self.cursor,self._path_state.progress)
                        continue
                    if intent.phase=='settle':
                        self._settle_stop()
                        self._path_state=ControlState(self.cursor,self._path_state.progress)
                        self.clock.sleep(.08)
                        continue
                    self._dispatch_path_yaw(intent)
                    self.clock.sleep(.05)
                    continue
                self._dispatch_path_yaw(intent)
                if self.flight.direction_held!='W' and self._acquire_role(intent):
                    continue
                forward_res=self._measure('forward',lambda:self._forward(aim,bounded_approach=bounded))
                if forward_res is not None:
                    self._anchor('envelope_uncertainty')
                    continue
                elapsed=self.clock.perf_counter()-iteration_started
                self._control_latency=min(1.5,max(.35,.8*self._control_latency+.2*elapsed))
            self._publish(force=True)
            return dict(status='complete',pulses=self.counter,passed=self.passed,waypoints=len(self.route))
        except Exception as exc:
            self._stop_reason=f'{type(exc).__name__}: {exc}'
            raise
        finally:
            try:
                if self.flight.direction_held=='W':
                    # 异常停机也要点 S：长持 W 后只松键会满速惯性滑 ~40m（212 实测安全包络停机后滑进边界墙）。
                    try:
                        self._stop()
                    except Exception as exc:
                        self.camera_report['events'].append(dict(event='exit_brake_failed',
                            at=self.clock.perf_counter(),error=f'{type(exc).__name__}: {exc}'))
                self.flight.release_all()
                self._consume()
                self.nav.stop_forward(self.clock.perf_counter())
                self._publish(force=True)
                self._flush_visits(break_line=True)
            finally:
                try:
                    flush=getattr(self.reader,'flush',None)
                    if callable(flush):
                        flush()  # 仅路线结束使用 facade 的默认有限等待，不在每帧阻塞。
                    self.camera_report['heading_algorithm']=self._heading_diagnostics()
                except Exception as exc:
                    self.camera_report['events'].append(dict(event='heading_flush_failed',
                        error=f'{type(exc).__name__}: {exc}'))
                self.task._camera_navigation_active=False
                self.task._special_motion=None


def follow_camera_route(task,controller,learning,route,origin,error,*,start_counter):
    # 镜头速度学习必须有独立直线/绝对锚证据；首轮不沿用转向瞬态训练速度。
    learning.reset()
    return CameraPatrolRunner(task,controller,route,origin,error,start_counter=start_counter).run()
