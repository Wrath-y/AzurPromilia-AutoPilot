"""AA复用A的运动顺序；独立领取发现结果与发布报告，不修改任务配置。"""
from __future__ import annotations

from base64 import b64encode
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, replace
import math
import re
import sys
import threading
import time
from types import MappingProxyType

from src import experiment_registry
from src.perception.selection import MODE_KEY as PERCEPTION_MODE_KEY, EXISTING as PERCEPTION_EXISTING
from src.map.altitude_diagnostics import ALTITUDE_INTERRUPTION_REASONS
from src.map.geometry import Point
from src.map.patrol_recovery import FailureCode
from src.map.wasd_navigation import NavigationError, SmoothAltitudeInterrupted
from .aa_report import AAReportWriter, IOContext, ReportFreezer, FreezeBudgetExceeded
from .aa_brain import AABrain
from .aa_terrain_evidence import LocalTerrainResult, TerrainEvidence
from src.map.patrol_routes import effective_altitude_mode
from .aa_continuity import (has_stopping_room, native_progress, sift_speed, straight_heading,
                            altitude_room, transit_corner, shape_pause_room, shape_window)
from .arrow import ROI_HALF
from .brain import ALIGN, ANCHOR, CRUISE, Command
from .geometry import MINIMAP_CENTER_RATIO, REF_HEIGHT, angle_diff, bearing
from .localizer import Fix
from .terrain_altitude import (
    TerrainAltitudeLoop,
    effective_waypoint_altitude_seconds,
    vertical_delta_m,
    vertical_seconds_for_delta,
)
from .scan_pulse import ScanPulseController, effective_sphere_ground_radius, make_nonblocking_key_tap
from .recorder import AARecorder
from . import (SCHEME_AA, SCHEME_CONFIG_KEY, BACKGROUND_CONFIG_KEY, TWO_STAGE_CONFIG_KEY,
               RECOVERY_CONFIG_KEY)
from .runner import AutopilotPatrolRunner, PHASES, _DiscoveryFixResult


@dataclass(frozen=True)
class _AAReconfirmFix:
    fix: object
    cursor: int
    started: float
    deadline: float
    released_since: float


@dataclass(frozen=True)
class _PivotFixWindow:
    epoch: tuple
    anchor_at: float
    gates: tuple
    center: tuple
    radius: float


class _AAPipeline:
    def __init__(self, base, trial):
        self.base, self.trial = base, trial
        self.slow, self.fix, self.report_lock = base.slow, base.fix, base.report_lock
        if trial is not None:
            try:
                if not trial.quiesce(timeout=.5):
                    raise NavigationError('推荐导航发现线程未停稳，不能切换本航线报告锁')
                trial.bind_report_lock(self.report_lock)
            except Exception:
                base.stop(timeout=.5)
                raise

    def quiesce(self, timeout=8.):
        started = time.monotonic()
        owned = self.trial is None or self.trial.quiesce(timeout=min(.5, timeout))
        stopped = self.base.quiesce(timeout=max(0., timeout-(time.monotonic()-started)))
        return owned and stopped

    def resume(self):
        if self.trial is not None and self.trial.resume() is False:
            raise NavigationError('推荐导航发现线程尚未恢复，未恢复巡航')
        self.base.resume()

    def stop(self, timeout=3.):
        started = time.monotonic()
        owned = self.trial is None or self.trial.quiesce(timeout=min(.5, timeout))
        stopped = self.base.stop(timeout=max(0., timeout-(time.monotonic()-started)))
        return owned and stopped


class AAPatrolRunner(AutopilotPatrolRunner):
    VERTICAL_ARROW_GAP_DEG = 35.
    SUPPORTED_SCHEMES = (SCHEME_AA,)
    SCHEME_BACKENDS = {SCHEME_AA: 'sift'}
    CONTROL_SCHEMES = (SCHEME_AA,)
    # 无构造的离线执行器替身保持既有AA默认合同；真实实例总由冻结选择覆盖。
    _async_report = _before_yaw = _continuous_turn = _timely_intake = True
    _terrain_alt = _deferred_takeoff_climb = None
    _ALTITUDE_MODE_REASONS = {
        'guarded_dispatch': '到点及导航守卫通过，已确认前进中升降派发',
        'ordinary_auto_stopped': '普通路线自动升降先停车执行，保留原动作时长与顺序',
        'smooth_disabled': '未选择平滑升降，按原方式停车升降',
        'legacy_turn': '基础转身控制不支持平滑升降，按原方式停车升降',
        'point_not_eligible': '航点类型或状态不支持平滑升降',
        'duration_not_eligible': '动作时长不符合平滑升降范围，保留原停车动作时长',
        'hold_not_owned': '前进键未处于同一次持续持有',
        'flight_guard': '当前没有新鲜的空中世界画面',
        'navigation_interrupted': '定位丢失或当前已有导航恢复／动作',
        'frame_stale': '当前控制帧已失鲜',
        'current_arrow_missing': '当前控制帧没有通过认证的角色箭头',
        'arrow_support_lost': '取证窗内连续丢失箭头或未能及时重获',
        'hold_not_settled': '持键时间不足或最近镜头修正后尚未取得直航证据',
        'before_approach': '尚未进入本航点取证区',
        'native_fix_missing': '缺少当前原生小地图定位',
        'watchdog_denied': '无法确认当前前进键的独立截止',
        'next_action_or_ground': '当前或下一航段为陆行',
        'approach_ended': '有限到点取证窗已结束，恢复停车流程',
        'not_straight': '航向或转弯走廊未通过认证',
        'arrival_not_verified': '缺少新鲜原生小地图到点证据',
        'no_stopping_room': '下一航段未留出足够安全停车距离',
        'dispatch_not_admitted': '本轮导航决定未许可平滑升降派发',
        'dispatch_not_fresh': '派发时飞行守卫、前进所有权或源帧不再有效',
        'no_dispatch': '平滑升降未发出输入；仅在仍允许时走停车分支',
        'dispatch_not_confirmed': '不能确认平滑升降派发；停止且不重试',
    }
    # 失败时最多保留三个无损小裁剪；每边最多 64 原始像素，不额外采帧、不缩放或重跑识别。
    _ALTITUDE_ARROW_ROI_SPACING = (0., .5, 2.)
    _ALTITUDE_ARROW_ROI_MAX_SIDE = 64

    def __init__(self, task, *args, **kwargs):
        if task.config.get(SCHEME_CONFIG_KEY) != SCHEME_AA:
            raise NavigationError('推荐导航入口需要明确选择推荐导航')
        if task.config.get(BACKGROUND_CONFIG_KEY, False) is not False:
            raise NavigationError('推荐导航首版仅支持前台镜头＋W')
        if any(task.config.get(key, False) is not False for key in (TWO_STAGE_CONFIG_KEY, RECOVERY_CONFIG_KEY)):
            raise NavigationError('推荐导航本轮不混用两阶段转向或预测恢复，请关闭原实验选项')
        try:
            selected = experiment_registry.selection(task.config)
        except ValueError as exc:
            raise NavigationError(str(exc)) from exc
        self.experiment_selection = MappingProxyType(selected)
        self._async_report = selected['report'] == 'async'
        self._before_yaw = selected['hold'] == 'before_yaw'
        self._continuous_turn = selected['turn'] == 'continuous'
        self._anchored_terrain = (TerrainEvidence() if selected.get('anchored_terrain_fix') == 'paired'
                                  and self._continuous_turn and not getattr(task, '_patrol_recorded_path', False)
                                  else None)
        self._anchored_frame = None
        self._timely_intake = selected['intake'] == 'timely'
        self._vertical_queue = deque()
        self._deferred_passes = deque()
        self._unstick = None
        self._vertical = None
        self._vertical_offer = None
        self._vertical_interrupted = False
        self._vertical_attempted = set()
        self._vertical_sequence = 0
        self._vertical_fallback = None
        self._terrain_alt = None
        self._deferred_takeoff_climb = None
        self._blind = None
        self._blind_anchor = None
        self._altitude_resume = None
        self._altitude_resume_diagnostics = None
        self._position_reanchor_used = False
        self._reconfirm_local_results = None
        self._rejoin_sources = OrderedDict()
        self._rejoin_base = self._rejoin_pending = self._rejoin_ready = None
        self._rejoin_observations = deque(maxlen=24)
        self._rejoin_forward_receipt = None
        self._perception_mode = task.config.get(PERCEPTION_MODE_KEY, PERCEPTION_EXISTING)
        super().__init__(task, *args, **kwargs)
        trial = getattr(task, '_perception_trial', None)
        if self._timely_intake and trial is not None:
            from src.perception.aa_session import AATrialSession
            if not isinstance(trial, AATrialSession):
                raise NavigationError('推荐导航的发现处理未就绪，无法启动')
            factory = self._pipeline_factory
            self._pipeline_factory = lambda: _AAPipeline(factory(), trial)
        frozen = experiment_registry.snapshot(task.config, scheme_id=self.auto_report['scheme_id'],
                                               perception_mode=self._perception_mode)
        ordinary = self._continuous_turn and not getattr(task,'_patrol_recorded_path',False)
        unavailable = set() if ordinary else {'ordinary_altitude', 'stopped_rejoin', 'deferred_altitude_recovery'}
        if not ordinary or self.backend != 'sift':
            unavailable.update(('pivot_fix_window', 'pivot_quiet_origin'))
        actual = {item['id']: selected[item['id']] for item in experiment_registry.MODULES
                  if item['mode'] == 'live'}
        for row in frozen['modules']:
            if row['module_id'] in unavailable:
                row['effective'] = actual[row['module_id']] = 'not_applicable'
        self.report['experiments'] = self.auto_report['experiments'] = frozen
        if trial is None:
            actual['intake'] = 'not_applicable'
        self.auto_report['live_modules'] = actual
        self._report_terrain_trim_selection()
        self.auto_report['aa_result_owner'] = self._timely_intake and trial is not None
        self.auto_report['aa_scope'] = 'AA逐模块选择；legacy复用A完整生命周期；影子结果不进入控制或发现；实机待验'
        self.writer = None
        self._freezer = ReportFreezer()
        self._checkpoint_at = float('-inf')
        self._aa_quiesced = True
        self._aa_final_published = False
        self._aa_closed = False
        self._aa_io_failure = None
        self._aa_retry_used = False
        self._shadow = None
        self._shadow_enabled = any(selected[key] != 'off' for key in (
            'localization_shadow', 'icon_mask_shadow', 'recovery_shadow', 'shell_shadow'))
        if self._shadow_enabled:
            self._shadow_sources = OrderedDict()
            self._shadow_lock = threading.RLock()
            self._shadow_generation = 0
            self._shadow_current = None
            self._shadow_accepting = False
            self._shadow_epoch = len(self.report['autopilot_routes'])
            self._shadow_source_invalid = 0
            self._shadow_pending = None
            self._shadow_requires_fix = any(selected[key] != 'off' for key in (
                'localization_shadow', 'icon_mask_shadow', 'recovery_shadow'))

    def _report_terrain_trim_selection(self):
        available = (self._continuous_turn and self._terrain_alt is not None and self._terrain_alt.enabled
                     and not getattr(self.task, '_patrol_recorded_path', False))
        actual = self.auto_report['live_modules']
        actual['queued_terrain_trim'] = self.experiment_selection['queued_terrain_trim'] if available else 'not_applicable'
        actual['transit_climb_clearance'] = self.experiment_selection['transit_climb_clearance'] if available else 'not_applicable'
        can_match = self._continuous_turn and self.backend == 'sift' and not getattr(self.task, '_patrol_recorded_path', False)
        actual['anchored_terrain_fix'] = self.experiment_selection['anchored_terrain_fix'] if can_match else 'not_applicable'
        can_escape = available and self.backend == 'sift' and self.experiment_selection['stopped_rejoin'] == 'shared'
        actual['stopped_obstacle_clearance'] = self.experiment_selection['stopped_obstacle_clearance'] if can_escape else 'not_applicable'
        departure = self.auto_report.get('departure_clearance', {})
        actual['departure_clearance'] = departure.get('effective', 'not_applicable')
        for row in self.auto_report['experiments']['modules']:
            if row['module_id'] in ('queued_terrain_trim', 'transit_climb_clearance', 'stopped_obstacle_clearance',
                                    'departure_clearance', 'anchored_terrain_fix'):
                row['effective'] = actual[row['module_id']]
        implementation = 'autopilot-aa-modular-v1:' + ','.join(f'{key}={value}' for key, value in actual.items())
        self.report['implementation'] = self.auto_report['implementation'] = implementation

    def _check_experiments(self):
        try:
            current = experiment_registry.selection(self.task.config)
        except ValueError as exc:
            raise NavigationError(f'推荐导航模块选项无效：{exc}') from exc
        if current != self.experiment_selection:
            raise NavigationError('推荐导航模块选项已变更；请停止后重新开始')
        if self.task.config.get(PERCEPTION_MODE_KEY, PERCEPTION_EXISTING) != self._perception_mode:
            raise NavigationError('发现识别方式已变更；请停止后重新开始')

    def _check_mask_config(self):
        self._check_experiments()
        return super()._check_mask_config()

    def _check(self, now):
        self._check_experiments()
        return super()._check(now)

    def _depart(self):
        self.task._patrol_aa_takeoff_smooth_supported = True
        self.task._patrol_deferred_takeoff_climb = None
        selection = getattr(self, 'experiment_selection', {}).get('departure_clearance', 'deferred')
        clearance = self.auto_report['departure_clearance'] = dict(effective='not_applicable', reason='route_shape')
        # 新版动作流（actions_version=1）起点若为 [起飞, 边飞边调升降] 且首段空间足够，
        # 先在起飞点只执行起飞，把边飞边调升降延迟到起步对准稳定前飞后执行，避免退化原地抬升。
        w0 = self.route[0] if self.route else None
        deferred_w0 = None
        saved_w0_actions = None
        if (w0 is not None and w0.get('_actions_version') == 1 and len(self.route) > 1
                and not self.route[1].get('ground_arrival') and not self.leading_ground):
            acts = list(w0.get('actions') or ())
            if (len(acts) == 2 and acts[0].get('kind') == 'takeoff'
                    and acts[1].get('kind') in ('ascend', 'descend')):
                v_act = acts[1]
                raw_s = float(v_act.get('seconds', 0.) or 0.)
                signed_s = raw_s if v_act.get('kind') == 'ascend' else -raw_s
                if (v_act.get('mode') == 'smooth' and abs(signed_s) >= 0.25
                        and self._corner_smooth_room(0, signed_s)):
                    identity = v_act['id']
                    if identity in getattr(self.task, '_patrol_action_unknown', ()):
                        raise SmoothAltitudeInterrupted('起点升降已有未确认输入，停止本次出发')
                    if (identity not in getattr(self.task, '_patrol_action_done', ())
                            and identity not in getattr(self.task, '_patrol_retry_action_suppress', ())):
                        saved_w0_actions = w0['actions']
                        w0['actions'] = [acts[0]]
                        deferred_w0 = {'index': 0, 'seconds': float(signed_s), 'corner': True}
                        clearance.update(effective='deferred', reason='authored_smooth', action_id=identity,
                                         planned_smooth_seconds=signed_s)
                    else:
                        clearance['reason'] = 'action_settled'
        try:
            position, sigma, departure = super()._depart()
        finally:
            if saved_w0_actions is not None and w0 is not None:
                w0['actions'] = saved_w0_actions
        self._deferred_takeoff_climb = deferred_w0 or getattr(self.task, '_patrol_deferred_takeoff_climb', None)
        self._terrain_alt = TerrainAltitudeLoop(
            getattr(self.task, 'storage_root', None),
            getattr(self.task, '_patrol_map_id', None),
            departure,
        )
        if (deferred_w0 and selection == 'split' and self._continuous_turn and self.cursor == 1
                and not w0.get('must_reach') and not getattr(self.task, '_patrol_recorded_path', False)
                and deferred_w0['seconds'] > 2.5):
            self._split_departure_climb(w0, departure, sigma, deferred_w0, clearance)
        self._report_terrain_trim_selection()
        # 若 w0 执行了原地起飞爬升（含旧 altitude_seconds 或新版 actions 动作流），将其计入 3D 高度估计器
        if self._deferred_takeoff_climb is not None:
            pop_s = float(self._deferred_takeoff_climb.get('pop_stop_seconds', 0.) or 0.)
            if pop_s > 0.:
                self._terrain_alt.on_stationary_vertical(pop_s, departure)
        else:
            w0 = self.route[0] if self.route else {}
            w0_acts = w0.get('actions') or []
            w0_act_done = any(
                isinstance(a, dict) and a.get('kind') in ('ascend', 'descend')
                and a.get('id') in getattr(self.task, '_patrol_action_done', ())
                for a in w0_acts
            )
            if clearance['reason'] != 'action_settled' and (0 in self.task._patrol_altitude_done or w0_act_done):
                w0_sec = effective_waypoint_altitude_seconds(w0)
                if w0_sec:
                    self._terrain_alt.on_stationary_vertical(w0_sec, departure)
        self.auto_report['terrain_altitude_loop'] = self._terrain_alt.summary()
        cfg = getattr(self.task, 'config', {}) or {}
        self._scan_pulse = ScanPulseController(
            enabled=bool(cfg.get('快速扫描刷新', False)),
            interval_s=float(cfg.get('快速扫描间隔(秒)', 4.5) or 4.5),
            party_keys=cfg.get('快速扫描角色键', '1,2,3'),
            tap_fn=make_nonblocking_key_tap(self.task),
        )
        self._sdiag_pulse_queue = []
        self._last_live_radius_at = -1e9
        try:
            setattr(self.task, '_patrol_live_pulses', [])
        except Exception:
            pass
        self.auto_report['scan_pulse'] = self._scan_pulse.summary()
        self._sprint_enabled = bool(cfg.get('直线冲刺加速（实验）', False))
        self._sprint_cd_s = 6.0
        self._sprint_last_at = -1e9
        self._sprint_count = 0
        self._sprint_tap = make_nonblocking_key_tap(self.task)
        self.auto_report['sprint'] = dict(enabled=self._sprint_enabled, cd_s=self._sprint_cd_s, count=0)
        return position, sigma, departure

    def _split_departure_climb(self, entry, departure, sigma, deferred, diag):
        """同一原始动作先取得停车前缀的回执，再交回原有前飞动作队列。"""
        task, terrain = self.task, self._terrain_alt
        takeoff, ascent = entry['actions']
        if takeoff['id'] not in getattr(task, '_patrol_action_done', ()):
            diag['reason'] = 'takeoff_not_confirmed'
            return
        authored = deferred['seconds']
        rise = vertical_delta_m(authored, 'smooth')
        pop = 1.5
        field = terrain.field or {}
        bounds = field.get('bounds') or ()
        x, y = departure
        if (not terrain.enabled or terrain.est_z is None or not math.isfinite(terrain.est_z)
                or type(field.get('ceiling_z')) not in (int,float) or not math.isfinite(field['ceiling_z'])
                or len(bounds) != 4 or not math.isfinite(sigma)
                or not bounds[0] <= x-sigma <= x+sigma <= bounds[2]
                or not bounds[1] <= y-sigma <= y+sigma <= bounds[3]):
            diag['reason'] = 'terrain_unavailable'
            return
        ground = terrain.ground_z(departure)
        if (ground is None or not math.isfinite(ground) or ground >= terrain.est_z
                or terrain.est_z + max(rise,vertical_delta_m(pop+.10,'stop')) > field['ceiling_z']):
            diag['reason'] = 'height_clearance'
            return
        identity = ascent['id']
        row = dict(action_version=1, action_id=identity, kind='ascend', route_id=self.auto_report['route_id'],
                   waypoint_id=entry['point_id'], waypoint_index=0, seconds=authored, requested_mode='smooth',
                   trigger='departure_before_first_leg', status='dispatched_or_unknown', timestamp=time.time())
        self.report.setdefault('route_actions', []).append(row)
        task._patrol_action_unknown.add(identity)
        # 起飞子动作已签收，但 execute() 对临时单动作列表设置的航点完成位不代表完整出发。
        task._patrol_altitude_done.discard(0)
        stationary = {k:v for k,v in entry.items() if k not in ('actions','_actions_version')}
        stationary.update(altitude_seconds=pop, altitude_mode='stop')
        offset = len(self.report.get('altitude_actions', ()))
        started = self.clock.monotonic()
        diag.update(effective='split', reason='stationary_prefix', requested_stop_seconds=pop,
                    planned_rise_m=rise, ground_z=ground, est_z_before=terrain.est_z, ceiling_z=field['ceiling_z'])
        try:
            self._report_terrain_trim_selection()
            task._patrol_waypoint_altitude(stationary, 0, self.origin.position, brake=False)
            issued = self.report.get('altitude_actions', ())[offset:]
            proof = issued[0].get('hold_receipt') if len(issued) == 1 else None
            if (not proof or issued[0].get('status') != 'completed' or proof.get('key') != self.flight.ascend_key
                    or proof.get('requested') != pop or proof.get('release_confirmed') is not True
                    or proof.get('reason') not in ('completed','deadline_expired')
                    or not all(type(proof.get(k)) in (int,float) and math.isfinite(proof[k])
                               for k in ('pressed_at','released_at','held_seconds'))
                    or not started <= proof['pressed_at'] <= proof['released_at'] <= self.clock.monotonic()
                    or abs(proof['released_at']-proof['pressed_at']-proof['held_seconds']) > .001
                    or not pop-.05 <= proof['held_seconds'] <= pop+.10):
                raise NavigationError('起点原地爬升的本次按键回执未确认')
            held = proof['held_seconds']
            remain = vertical_seconds_for_delta(rise-vertical_delta_m(held,'stop'), 'smooth')
            if remain < .25:
                raise NavigationError('起点爬升剩余量不足以安全派发')
            deferred.update(seconds=remain, pop_stop_seconds=held, departure_action=row)
            diag.update(reason='awaiting_smooth', remaining_smooth_seconds=remain, actual_stop_seconds=held)
        except Exception as exc:
            self._deferred_takeoff_climb = None
            self._vertical_interrupted = True
            terrain.end_vertical(unknown_height=True)
            self.auto_report['terrain_altitude_loop'] = terrain.summary()
            row['reason'] = diag['reason'] = str(exc)
            raise SmoothAltitudeInterrupted(f'起点原地爬升未完整确认：{exc}') from exc
        finally:
            task._patrol_altitude_done.discard(0)
            for record in self.report.get('altitude_actions', ())[offset:]:
                record.update(action_id=identity, source='departure_clearance', segment='stationary_prefix')
                row['stationary_receipt'] = diag['receipt'] = record.get('hold_receipt')

    def _start(self, position, sigma, departure):
        self._check_experiments()
        super()._start(position, sigma, departure)
        if self._continuous_turn:
            self.brain = AABrain(self.waypoints, self.bcfg, self.gcfg, start_cursor=self.cursor,
                                departure=departure, now=self.clock.perf_counter())
            if getattr(self.task, '_patrol_recorded_path', False) is True:
                self.brain.recorded_context = self.controller, self.route
                self._recorded_since = self.clock.perf_counter()
                self._recorded_epoch = None
                self.auto_report['recorded_planning'] = dict(version='recorded-shape-corridor-v2', source='prior',
                    prior_m_s=self.bcfg.cruise_speed/self.units, planning_m_s=self.bcfg.cruise_speed/self.units,
                    last_sift_m_s=None, captured_at=None, windows=0, veto='startup')
            self.brain.position_reanchor_allowed = self._position_reanchor_allowed
            self.brain.position_reanchor_resume_allowed = self._position_reanchor_resume_allowed
            self.auto_report['aa_navigation'] = dict(version='bounded-reconfirm-feedback-v3',
                pivot_distance_m=AABrain.PIVOT_DISTANCE_M, pivot_max_s=self.bcfg.pivot_max_s,
                reconfirm_max_s=AABrain.RECONFIRM_MAX_S, recovery_max_s=AABrain.RECOVERY_MAX_S,
                retry_limit_per_cursor=1, camera_evidence='independent_sift_and_arrow',
                reconfirm_prior='frozen_stop_origin_local_only', reconfirm_frame_max_age_s=.3,
                reconfirm_fix_admission='released_epoch_not_kf_speed',
                reconfirm_diagnostics='separate_timeout_drift_and_evidence_gates')
        if self._shadow_enabled:
            from .aa_shadow import AAShadowWorker
            self._shadow = AAShadowWorker(getattr(self.localizer, 'corridor', None),
                self.experiment_selection, data_root=self.task.storage_root,
                epoch=self._shadow_epoch, clock=self.clock, units_per_meter=self.units)
            self.task._aa_shadow_runner = self

    def _read_current_arrow(self, frame, stamp, now):
        reading = super()._read_current_arrow(frame, stamp, now)
        action = self._vertical
        if action is not None and reading.accepted:
            source_at, previous = action['last_arrow']
            if abs(angle_diff(reading.heading, previous)) > self.VERTICAL_ARROW_GAP_DEG:
                # 在进入估计器和续证之前隔离跳变，原动作的方向基准和绝对截止均保留。
                self._event(dict(event='aa_vertical_arrow_jump', at=now, captured_at=stamp,
                                 source_at=source_at, previous_heading=previous, candidate=reading.heading,
                                 source=reading.source, action_token=action['token'], cursor=action['cursor']))
                return replace(reading, heading=None, raw_heading=reading.heading, reason='vertical_heading_jump')
        return reading

    def _perceive(self, frame, stamp):
        self._capture_quiet_origin(stamp)
        terrain = getattr(self, '_anchored_terrain', None)
        if terrain is not None:
            # 父实现提交 private copy，须先从原捕获对象领取帧号，不能从副本伪造元数据。
            getter = getattr(self.task, 'metadata_for_frame', None)
            meta = getter(frame) if callable(getter) else None
            self._anchored_frame = ((stamp, meta.sequence) if meta is not None and meta.timestamp == stamp
                                    and type(meta.sequence) is int and meta.sequence > 0 else None)
        if self._shadow is not None and self._shadow_accepting:
            from src.inference.contracts import FrameContext
            from src.map.wasd_navigation import Context
            getter = getattr(self.task, 'metadata_for_frame', None)
            metadata = getter(frame) if callable(getter) else None
            out = getattr(self.task, '_first_out', None)
            route = getattr(self.task, '_patrol_active_route_id', None)
            if (metadata is not None and metadata.timestamp == stamp and out is not None
                    and route and isinstance(self._context, Context)):
                source = FrameContext(f'{out.name}:{metadata.sequence}', stamp,
                    sequence=metadata.sequence, run_id=out.name, route_id=str(route),
                    original_size=(frame.shape[1], frame.shape[0]))
                state = self.est.state(stamp)
                fix = self._tick_fix
                if fix is None or fix.captured_at != stamp:
                    fix = None
                with self._shadow_lock:
                    self._shadow_current = source
                    self._shadow_sources[stamp] = (source, tuple(state.position), fix, self._shadow_generation)
                    while len(self._shadow_sources) > 8:
                        self._shadow_sources.popitem(last=False)
            else:
                self._shadow_source_invalid += 1
                self.auto_report['aa_shadow_source_invalid'] = self._shadow_source_invalid
        result = super()._perceive(frame, stamp)
        if self._ordinary_rejoin_enabled():
            from .aa_rejoin import source_token
            getter = getattr(self.task,'metadata_for_frame',None)
            meta = getter(frame) if callable(getter) else None
            verdict = self._world_airborne()
            if meta is not None and meta.timestamp == stamp and verdict is not None:
                self._rejoin_sources[stamp] = (meta.sequence,self._tick_arrow,verdict.stamp,source_token(self))
                while len(self._rejoin_sources) > 16:
                    self._rejoin_sources.popitem(last=False)
        # 本帧已有箭头及原生定位时立即发布，避免先查上帧截止再在 safety 中迟续期。
        if getattr(self,'_vertical',None) is not None:
            self._renew_vertical_evidence(self.clock.perf_counter())
        if self._altitude_resume is not None:
            try:
                self._sample_altitude_arrow(frame, stamp)
            except Exception as exc:
                self.auto_report['altitude_resume_diagnostics_error'] = type(exc).__name__
        return result

    def _slow_job(self, frame, stamp, pose, pose_error, source_context=None):
        result = super()._slow_job(frame, stamp, pose, pose_error, source_context)
        if self._shadow is not None:
            with self._shadow_lock:
                frozen = self._shadow_sources.get(stamp)
                if (frozen is not None and self._shadow_accepting and self._shadow_pending is None
                        and frozen[3] == self._shadow_generation):
                    # 只保留一个原slow共享帧引用；不复制/堆积整帧，主线程同stamp配对。
                    self._shadow_pending = (frame, stamp, frozen,
                        result['screen'] == 'world' and result['flight'] == 'airborne')
        return result

    def _aa_reconfirm(self):
        brain = getattr(self, 'brain', None)
        if self._continuous_turn and isinstance(brain, AABrain):
            return brain._reconfirm
        return None

    def _quiet_origin_token(self, recovery):
        # 感知、领取工作结果、决策之间出现新融合时，不能凭前后两个低速值推断中途始终停稳。
        if (self.act.holding or self.est.heading.holding or self.act.cancelled()
                or not self.act.keys_released()):
            return None
        stats = self.auto_report['stats']
        epoch = (self.brain.cursor, recovery['released_since'], self._resumed_at, self.act.stats['holds'])
        fusions = (stats.get('vo_fused', 0), stats.get('fixes_fused', 0), stats.get('scale_retry_fused', 0))
        return epoch, fusions

    def _capture_quiet_origin(self, stamp):
        recovery = self._aa_reconfirm()
        if recovery is None:
            return
        recovery.pop('quiet_frame', None)
        since = recovery['released_since']
        if (getattr(self, 'experiment_selection', {}).get('pivot_quiet_origin') != 'capture_verified'
                or self.backend != 'sift' or getattr(self.task, '_patrol_recorded_path', False)
                or recovery.get('position_reanchor') or recovery.get('deferred_altitude') or since is None
                or stamp != getattr(self, '_control_frame_stamp', None) or stamp is None
                or not self.brain._last_t < stamp or not 0 <= self.clock.perf_counter()-stamp <= .3):
            return
        pos = self.est.pos
        last = pos.latest
        # state_at 只能从最新锚向前预测。旧帧/旧锚不可把当前速度倒签在曝光上。
        if (not max(since, self._resumed_at, stamp-.3) <= last.t <= stamp
                or last.vcmd != (0., 0.)):
            return
        token = self._quiet_origin_token(recovery)
        if token is None:
            return
        velocity = pos.state_at(stamp)[0][2:4]
        speed = math.hypot(*velocity)
        if math.isfinite(speed):
            recovery['quiet_frame'] = (stamp, speed, token)

    def _verify_quiet_origin(self, now, st):
        recovery = self._aa_reconfirm()
        if recovery is None:
            return
        sample = recovery.pop('quiet_frame', None)
        recovery.pop('quiet_source_at', None)
        recovery.pop('quiet_source_rebound', None)
        if sample is None:
            return
        stamp, speed, token = sample
        if (stamp != getattr(self, '_control_frame_stamp', None) or not 0 <= now-stamp <= .3
                or not self.brain._last_t < stamp
                or not now < min(recovery['deadline'], self.brain._recovery_deadline)):
            return
        current = self._quiet_origin_token(recovery)
        if current is None or current[0] != token[0]:
            return
        limit = self.bcfg.stop_speed_m*self.units
        if speed > limit:
            recovery['quiet_source_rebound'] = True
        elif (recovery['quiet_since'] is None and not st.holding and 0 <= st.speed <= limit
                and self._current_arrow(now, st) and self._world_airborne() is not None
                and current == token):
            recovery['quiet_source_at'] = stamp

    def _fix_prior(self, stamp):
        recovery = self._aa_reconfirm()
        if recovery is None:
            return super()._fix_prior(stamp)
        # 冻结的是停键前最后位置与原搜索半径，不沿仍带移动速度的KF外推找错地。
        radius = min(60.*self.units, max(10.*self.units,
                     3.*recovery['origin_sigma']+6.*self.units))
        return recovery['origin'], radius

    def _pivot_fix_epoch(self, now):
        b = self.brain
        if (not self._continuous_turn or not isinstance(b, AABrain) or b.phase != 'pivot'
                or not b._pivot or b._reconfirm is not None or b._recovery_deadline is not None
                or b._retry_used or b._alignment_deadline is None or now >= b._alignment_deadline
                or getattr(self.task, '_patrol_recorded_path', False) or self.backend != 'sift'
                or getattr(self, 'experiment_selection', {}).get('pivot_fix_window', 'bounded') != 'bounded'
                or not self.act.holding or not self.est.heading.holding or self.act.cancelled()):
            return None
        since = self.est.heading.hold_since
        if since is not None:
            return (b.cursor, b._pivot['started'], self._resumed_at, since, self.act.stats['holds'])

    def _note_pivot_fix(self, fix, fused):
        if not isinstance(fix, Fix) or fix.backend != 'sift' or not fix.accepted:
            return
        fusion = getattr(self.est, '_last_fix_fusion', None)
        if not fusion or fusion['captured_at'] != fix.captured_at:
            return
        if fused and not fusion['reason']:
            self._pivot_native_anchor = fix.captured_at
        elif fusion['reason'] == 'gate' and fusion['allow_reset']:
            epoch = self._pivot_fix_epoch(self.clock.perf_counter())
            if epoch is None or fix.captured_at <= max(epoch[1:4]):
                return
            previous, stamps = getattr(self, '_pivot_gate_stamps', (None, ()))
            if previous != epoch:
                stamps = ()
            if not stamps or stamps[-1] < fix.captured_at:
                self._pivot_gate_stamps = (epoch, stamps[-1:] + (fix.captured_at,))

    def _pivot_fix_window(self, stamp, now, radius=None):
        """两张近时原生门外定位只给下一张图选窗，不能更新 KF 或重置期限。"""
        epoch, gates = getattr(self, '_pivot_gate_stamps', (None, ()))
        if (epoch is None or len(gates) != 2 or not 0 <= now-stamp <= .3
                or not 0 < stamp-gates[-1] <= .6 or epoch != self._pivot_fix_epoch(now)
                or epoch == getattr(self, '_pivot_window_used', None)):
            return None
        pos = self.est.pos
        anchor_at = getattr(self, '_pivot_native_anchor', None)
        if (anchor_at is None or pos.last_fix_at != anchor_at or not anchor_at < gates[0]
                or now-anchor_at > 1.5 or not self.est.recent_fixes):
            return None
        anchor = self.est.recent_fixes[-1]
        pair = pos.consistent_gate_pair(gates)
        if (pair is None or anchor['captured_at'] != anchor_at or anchor['source'] != 'sift'
                or anchor.get('reset') or not 0 < anchor['sigma'] <= 4.*self.units):
            return None
        # 从真融合锚（非漂移后的 KF）检查两票的可达距离。速度取原一致性门的面板余量，
        # 限制各点测量误差；单个远处纹理或两个彼此相近的远处纹理都不能搬动搜索中心。
        speed = 1.2 * pos.cfg.speed
        for at, xy, sigma in pair:
            reach = speed*(at-anchor_at) + 2.*(anchor['sigma']+sigma)
            if not (0 < sigma <= 4.*self.units and math.dist(xy, anchor['position']) <= reach):
                return None
        at, center, sigma = pair[-1]
        if radius is None:
            _, radius = super()._fix_prior(stamp)
        radius = min(radius, max(10.*self.units, speed*(stamp-at) + 2.*sigma))
        return _PivotFixWindow(epoch, anchor_at, gates, center, radius)

    def _submit_local_fix(self, frame, stamp, prior, radius, now):
        # 上一票的消费也用墙钟时间；接纳新图时不沿用领取该票之前的时刻。
        window = self._pivot_fix_window(stamp, self.clock.perf_counter(), radius)
        if window is None:
            terrain = getattr(self, '_anchored_terrain', None)
            if terrain is not None and self.backend == 'sift':
                submitted = terrain.submit(self, frame, stamp, prior, radius, self._anchored_frame)
                if submitted is not None:
                    return submitted
            return super()._submit_local_fix(frame, stamp, prior, radius, now)
        # 基类已领取上个结果，当前工作槽只提交一次；提交失败不消耗本次持键的机会。
        if not super()._submit_local_fix(frame, stamp, window.center, window.radius, now):
            return False
        self._pivot_window_used = window.epoch
        self._pivot_window_pending = (stamp, window)
        stats = self.auto_report['stats']
        stats['pivot_fix_window_submitted'] = stats.get('pivot_fix_window_submitted', 0) + 1
        self.auto_report['last_pivot_fix_window'] = dict(captured_at=stamp, cursor=window.epoch[0],
            anchor_at=window.anchor_at, gated_at=window.gates, center=window.center,
            radius_m=window.radius/self.units, result='pending')
        return True

    def _submit_fix(self, frame, stamp, prior, radius, now):
        recovery = self._aa_reconfirm()
        if recovery is None:
            return super()._submit_fix(frame, stamp, prior, radius, now)
        ready = self.pipeline.fix.take()
        if ready is not None:
            self._on_fix(ready)
        since = recovery['released_since']
        if (self.brain.phase == 'failed' or since is None
                or self.act.holding or self.est.heading.holding
                or not since <= stamp <= now or now-stamp > .3
                or now >= min(recovery['deadline'], self.brain._recovery_deadline)):
            return False
        # 取证不以前一次KF的低速/quiet为前提；否则残余速度只能等新SIFT却永远不提交。
        # 仍只占原fix线程/原节拍；每个新鲜原帧一次local，无全局补搜或额外重试额度。
        prior, radius = self._fix_prior(stamp)
        submitted = self.pipeline.fix.submit(self._aa_reconfirm_fix_job, frame, stamp, prior, radius,
            self.brain.cursor, recovery['started'], recovery['deadline'], since)
        if submitted:
            self._last_fix_submit = now
        return submitted

    def _aa_reconfirm_fix_job(self, frame, stamp, prior, radius, cursor, started, deadline, since):
        return _AAReconfirmFix(self._fix_job(frame, stamp, prior, radius),
                               cursor, started, deadline, since)

    def _on_fix(self, fix):
        if isinstance(fix, LocalTerrainResult):
            result = self._on_fix(fix.raw)
            if self._anchored_terrain is not None:
                self._anchored_terrain.receive(self, fix, result)
            return result
        pending = getattr(self, '_pivot_window_pending', None)
        window_report = None
        if pending is not None and isinstance(fix, Fix) and fix.captured_at == pending[0]:
            self._pivot_window_pending = None
            stamp, window = pending
            now = self.clock.perf_counter()
            window_report = self.auto_report['last_pivot_fix_window']
            if (fix.backend != 'sift' or window.epoch != self._pivot_fix_epoch(now)
                    or not 0 <= now-stamp <= .6 or now-window.anchor_at > 1.5
                    or self.est.pos.last_fix_at != window.anchor_at
                    or self.est.pos.consistent_gate_pair(window.gates) is None):
                window_report['result'] = 'stale_context_or_non_native'
                return False
        if isinstance(fix, _AAReconfirmFix):
            recovery = self._aa_reconfirm()
            now = self.clock.perf_counter()
            raw = fix.fix
            valid = (recovery is not None and self.brain.phase != 'failed'
                and self.brain.cursor == fix.cursor and recovery['started'] == fix.started
                and recovery['released_since'] == fix.released_since
                and now < min(fix.deadline, self.brain._recovery_deadline)
                and fix.released_since <= raw.captured_at <= now and now-raw.captured_at <= .6
                and not self.act.holding and not self.est.heading.holding)
            self._event(dict(event='aa_pivot_reconfirm_fix', at=now, cursor=fix.cursor,
                captured_at=raw.captured_at, accepted=raw.accepted, keypoints=raw.keypoints,
                reason=(raw.reason or ('accepted' if raw.accepted else 'rejected'))
                       if valid else 'stale_reconfirm_context',
                prior_policy='frozen_stop_origin_local_only'))
            if not valid:
                return False  # 迟到/暂停/旧松键代次结果不得买回预算或进入导航融合。
            results = getattr(self, '_reconfirm_local_results', None)
            if results is None or results[0] is not recovery:
                results = self._reconfirm_local_results = (recovery, deque(maxlen=12))
            results[1].append(raw)
            fix = raw
        result = super()._on_fix(fix)
        self._note_pivot_fix(fix, result)
        if window_report is not None:
            fusion = self.est._last_fix_fusion or {}
            window_report['result'] = (fix.reason or 'no_candidate') if not fix.accepted else (
                fusion.get('reason') or ('fused' if result else 'rejected'))
        sp = getattr(self, '_scan_pulse', None)
        if not result and not isinstance(fix, _DiscoveryFixResult) and not (sp is not None and sp.in_loc_grace(self.clock.perf_counter())):
            self._sdiag('anomaly_loc_reject', cursor=self.brain.cursor, min_interval_s=1.5,
                        extra=dict(reason=getattr(fix, 'reason', None), backend=getattr(fix, 'backend', None)))
        if isinstance(fix, _DiscoveryFixResult):
            return result  # 发现旁路不得进入导航影子、融合定位或终点证据。
        if self._ordinary_rejoin_enabled() and result and getattr(fix,'backend',None) == 'sift':
            source = self._rejoin_sources.get(fix.captured_at)
            fusion = getattr(self.est,'_last_fix_fusion',{}) or {}
            if source is not None and fusion.get('reason') != 'reset':
                from .aa_rejoin import observation, source_token
                seq,arrow,world_stamp,token = source
                if token == source_token(self):
                    observed = observation(self,fix,seq,arrow,world_stamp,token=token)
                    if observed is not None:
                        self._rejoin_base = observed
                        if self.experiment_selection.get('stopped_obstacle_clearance') == 'visual_once':
                            history = getattr(self, '_rejoin_observations', None)
                            if history is None:
                                history = self._rejoin_observations = deque(maxlen=24)
                            history.append(observed)
        if self._shadow is not None:
            raw = fix if isinstance(fix, Fix) else getattr(fix, 'fix', None)
            if isinstance(raw, Fix):
                with self._shadow_lock:
                    source = self._shadow_sources.get(raw.captured_at)
                    if source is not None:
                        self._shadow_sources[raw.captured_at] = (source[0], source[1], raw, source[3])
                    pending = self._shadow_pending
                    if pending is not None and pending[1] == raw.captured_at:
                        frame, stamp, source, visible = pending
                        self._shadow_pending = (frame, stamp, (source[0], source[1], raw, source[3]), visible)
        return result

    def _collect(self):
        super()._collect()
        if self._shadow is not None and self._shadow_current is not None:
            with self._shadow_lock:
                pending = self._shadow_pending
                if pending is not None:
                    frame, stamp, frozen, visible = pending
                    source = self._shadow_sources.get(stamp, frozen)
                    if (source[2] is not None or not self._shadow_requires_fix
                            or self.clock.perf_counter() - stamp >= .5):
                        self._shadow_pending = None
                        self._shadow_sources.pop(stamp, None)
                        if self._shadow_accepting and source[3] == self._shadow_generation:
                            self._shadow.submit(frame, captured_at=stamp, frame_context=source[0],
                                context=self._context, epoch=self._shadow_epoch,
                                predicted=source[1], predicted_at=stamp, original_fix=source[2],
                                visible_world=visible)
            report = self._shadow.poll(frame_context=self._shadow_current,
                                       context=self._context, epoch=self._shadow_epoch)
            if report is not None:
                self.auto_report['aa_shadow'] = report

    def _pause_shadow(self):
        if self._shadow is None:
            return
        with self._shadow_lock:
            self._shadow_accepting = False
            self._shadow_generation += 1
            self._shadow_sources.clear()
            self._shadow_pending = None
            self._shadow_current = None
        if not self._shadow.pause(timeout=.5):
            raise NavigationError('推荐导航影子线程暂停未确认，不能进入下一场景')

    def finish_shadow(self, timeout=1.):
        if self._shadow is None:
            return True
        with self._shadow_lock:
            self._shadow_accepting = False
            self._shadow_generation += 1
            self._shadow_sources.clear()
            self._shadow_pending = None
        if self._shadow_current is not None:
            report = self._shadow.poll(frame_context=self._shadow_current,
                                       context=self._context, epoch=self._shadow_epoch)
            if report is not None:
                self.auto_report['aa_shadow'] = report
        self.auto_report['aa_shadow_close_note'] = '关闭只保留已领取样本；未领取/处理中样本撤销，不宣称全部记录'
        if not self._shadow.close(timeout=timeout):
            self.auto_report['aa_shadow_close_error'] = '影子线程关闭未确认；保留资源，禁止下一轮'
            return False
        self._shadow = None
        if getattr(self.task, '_aa_shadow_runner', None) is self:
            self.task._aa_shadow_runner = None
        return True

    def _event(self, row):
        if (row.get('event') == 'W_motion_receipt' and self._ordinary_rejoin_enabled()
                and self.experiment_selection.get('stopped_obstacle_clearance') == 'visual_once'):
            from .aa_rejoin import source_token
            self._rejoin_forward_receipt = dict(row, token=source_token(self))
        if (self._continuous_turn and row.get('event') == 'yaw_dispatched'
                and isinstance(self.brain, AABrain)):
            ppd = self.est.state(row['at']).pixels_per_degree
            self.brain.note_yaw(row['pixels'], ppd)
        result = super()._event(row)
        recovery = getattr(self, '_unstick', None)
        owned_start = (row.get('event') == 'W_started' and self.act.holding
                       and getattr(self.flight, 'forward_key', None) in (row.get('input') or {}).get('owned_keys', ()))
        if recovery and owned_start:
            if (row.get('cursor') == recovery['cursor'] and self.brain.phase in ('pivot', CRUISE)
                    and recovery['started'] is None):
                recovery.update(started=row['at'], epoch=self.act.stats['holds'])
            else:
                self._unstick = None  # 后续另一次普通起步不能继承这次动作预算。
        if (owned_start and getattr(self, '_altitude_resume', None) is not None
                and row.get('cursor') == self._altitude_resume):
            self._altitude_resume_diagnostics.update(forward_at=row['at'], forward_epoch=self.act.stats['holds'])
            self._note_altitude_resume(row['at'], 'forward_dispatched')
        return result

    def _recorded_planning(self, now, st):
        brain = self.brain
        diag = self.auto_report['recorded_planning']
        brain.recorded_clear = brain.recorded_speed = None
        index = brain.cursor
        fixes = self.est.recent_fixes
        gap = any(e.get('recording_gap_before') or e.get('ground_arrival') for e in self.route[index:index+2])
        current = (st.last_fix_at is not None and 0 <= now-st.last_fix_at <= .6 and fixes
                   and fixes[-1]['captured_at'] == st.last_fix_at and fixes[-1]['source'] == 'sift'
                   and not fixes[-1].get('reset') and 0 < fixes[-1]['sigma'] <= 2.5*self.units
                   and all(math.isfinite(v) for v in fixes[-1]['position']))
        current_arrow = self._current_arrow(now, st)
        veto = ('gap_or_ground' if gap else 'fix' if not current else
                'flight_guard' if self._world_airborne() is None or not self._tick_frame_fresh(now) else
                'phase' if brain.phase not in ('align', CRUISE) or self._blind
                or brain._recovery_deadline is not None else
                'current_arrow_missing' if not current_arrow else
                'arrow_sigma' if st.arrow_sigma is None or not 0 < st.arrow_sigma <= 8. else None)
        if veto is None:
            brain.recorded_clear = st.t
            if not self.act.holding or not st.holding or brain.phase != CRUISE:
                veto = 'not_cruising'
        epoch = self.act.stats['holds']
        # 单张低分只暂停使用，不删掉本次实测样本窗；失帧/连丢/改段/松键不能继承。
        previous = getattr(self, '_planning_arrow', None)
        benign_miss = (veto == 'current_arrow_missing' and self._benign_arrow_miss()
                       and previous is not None and previous[:2] == (index, epoch)
                       and 0 < self._control_frame_stamp-previous[2] <= .2
                       and brain.phase == CRUISE and st.holding and self.act.holding and st.steady)
        self._planning_arrow = (index, epoch, self._control_frame_stamp) if veto is None else None
        if (veto and not benign_miss) or epoch != self._recorded_epoch:
            self._recorded_since, self._recorded_epoch = now, epoch
        stamp = diag['captured_at']
        if veto is None and (stamp is None or st.last_fix_at-stamp >= 1.2):
            measured = sift_speed(st, fixes, since=max(self._recorded_since, stamp or -math.inf),
                                  prior=self.bcfg.cruise_speed, units=self.units)
            if measured is not None:
                diag.update(last_sift_m_s=measured/self.units, captured_at=st.last_fix_at, windows=diag['windows']+1)
                stamp = st.last_fix_at
        if veto is None and stamp is not None and self._recorded_since <= stamp and 0 <= now-stamp <= 2.4:
            brain.recorded_speed = diag['last_sift_m_s']*self.units
        diag.update(source='native_sift' if brain.recorded_speed is not None else 'prior_or_vo',
                    planning_m_s=brain._planning_speed(st)/self.units,
                    veto=veto or (None if brain.recorded_speed is not None else 'no_stable_window'))

    _shape_previous = _shape_pause = _shape_recover = _shape_tail = None
    _SHAPE_PAUSE_LIMIT = .24  # 从上一合格帧的采集时刻算起，绝不从拒绝帧重新计时。

    def _shape_scope(self, now, st):
        b,tail = self.brain,self._shape_tail
        if b._shape_cursor == b.cursor:
            return True
        # 只在刚由实测横截面交接的下一腿、同次 W、原圈内短尾保护；不把整条录制线纳入此门。
        return (tail is not None and (b.cursor,self.act.stats['holds']) == tail[:2]
                and st.holding and self.act.holding and 0 <= now-tail[2] <= 1.
                and math.dist(st.position,b.route[b.cursor-1].xy) <= b.route[b.cursor-1].radius)

    def _stop_shape_reading(self, now, reason, *, evidence_only=True):
        self._shape_recover = (self.brain.cursor, now, now+self.brain.RECONFIRM_MAX_S,
                               self.act.stats['holds'], evidence_only)
        self.brain._begin_stop(now,after=ALIGN,reason=reason)
        return Command()

    def _shape_pause_tick(self, now, st, prev):
        b = self.brain
        if self._shape_pause is not None:
            cursor,epoch,until,miss = self._shape_pause
            self._shape_pause = None
            if (now < until and cursor == b.cursor and epoch == self.act.stats['holds'] and st.holding
                    and self.act.holding and b._recorded_clear_at(st) and self._control_frame_stamp > miss
                    and shape_window(b,cursor,st,st.speed) is not None and self.flight.clear_forward_hold_limit()):
                return None  # 真正的新箭头/原生定位/净空恢复，交回原决策，不复用被拒帧。
            pure = (self.auto_report['recorded_planning']['veto'] == 'current_arrow_missing'
                    and cursor == b.cursor and epoch == self.act.stats['holds'] and self.act.holding
                    and st.holding and not self.act.cancelled())
            return self._stop_shape_reading(now,'shape_arrow_pause_ended',evidence_only=pure)
        if prev is None or self.auto_report['recorded_planning']['veto'] != 'current_arrow_missing':
            return None
        cursor,epoch,stamp,heading = prev
        if (cursor != b.cursor or epoch != self.act.stats['holds'] or b._shape is None or not b.target
                or not b._plan or b._plan.reason != 'recorded_shape_corridor' or b.phase != CRUISE
                or self._blind or b._recovery_deadline or self._vertical or self._vertical_queue
                or self._altitude_resume is not None or not st.holding or not self.act.holding or self.act.cancelled()):
            return None
        frame = self._control_frame_stamp; reading = self._tick_arrow
        until = stamp+self._SHAPE_PAUSE_LIMIT
        # raw 只作否决：不是角色真值，不写入滤波器。缺少候选/方向冲突/别的拒绝均不能暂停。
        if (not 0 < frame-stamp <= .14 or not 0 <= now-frame <= .1 or until <= now
                or reading is None or reading.accepted or reading.reason != 'score'
                or not .70 <= reading.score < .80 or not reading.margin >= .04 or reading.raw_heading is None
                or not abs(angle_diff(reading.raw_heading,heading)) <= 15.
                or not abs(angle_diff(st.camera_yaw,b._shape.course)) <= 12.
                or not abs(angle_diff(bearing(*st.velocity),st.camera_yaw)) <= 12.
                or not shape_pause_room(b._shape,st,self.est.recent_fixes[-1],seconds=until-now,
                    speed=1.4*max(b._planning_speed(st),self.speed),units=self.units,controller=self.controller)):
            return None
        # 同一真实 W 的独立硬墙，安装时复核前台和原有心跳；不启动也不续期。
        deadline = self.clock.monotonic()+(until-self.clock.perf_counter())
        if not self.flight.limit_forward_hold_until(deadline):
            return self._stop_shape_reading(now,'shape_arrow_watchdog_denied',evidence_only=False)
        self._shape_pause = cursor,epoch,until,frame
        self._event(dict(event='aa_shape_arrow_pause', at=now, cursor=cursor, source_at=stamp, until=until))
        cmd = self._straight_tick(now,st)
        cmd.reason = 'shape_arrow_pause'
        return cmd

    def _ordinary_rejoin_enabled(self):
        return (getattr(self,'experiment_selection',{}).get('stopped_rejoin') == 'shared'
                and self._continuous_turn and isinstance(self.brain,AABrain)
                and self.brain.recorded_context is None
                and not getattr(self.task,'_patrol_recorded_path',False))

    def _request_stopped_rejoin(self, now, reason):
        from .aa_rejoin import source_token
        base = getattr(self,'_rejoin_base',None)
        if (not self._ordinary_rejoin_enabled() or base is None or base.token != source_token(self)
                or not 0 <= now-base.stamp <= self.bcfg.lost_fix_age_s or self.act.cancelled()
                or self._vertical or self._vertical_queue or self._deferred_passes
                or getattr(self,'_vertical_interrupted',False)):
            return None
        self._rejoin_pending = base,reason,now
        return Command(request='stopped_rejoin',reason=reason)

    def _decide(self, now, st):
        if isinstance(self.brain, AABrain):
            self.brain._control_frame_missing = getattr(self, '_control_frame_stamp', None) is None
            self._verify_quiet_origin(now, st)
        ready = getattr(self,'_rejoin_ready',None)
        if ready is not None:
            from .aa_rejoin import ObstacleEscapeDenied, source_token
            failure = ObstacleEscapeDenied if ready.get('obstacle_escape') else NavigationError
            if now >= ready['until'] or self.brain.cursor != ready['cursor'] or self.act.cancelled():
                raise failure('接回后的新帧准入已到原截止，不重新计时或补按')
            base = getattr(self,'_rejoin_base',None)
            if (not self._current_arrow(now,st) or self._control_frame_stamp <= ready['after']
                    or base is None or base.token != source_token(self)
                    or base.stamp <= ready['after'] or now >= base.expires
                    or self._world_airborne() is None):
                return Command()
            if ready.get('needs_align'):
                self._rejoin_ready = None
                self.brain._last_t = now
                self.brain._set(ALIGN, now)
                if isinstance(self.brain, AABrain):
                    self.brain._current_frame_arrow_ok = self._current_arrow(now, st)
                return super()._decide(now, st)
            if abs(angle_diff(ready['aim'],st.arrow_heading)) > 12.:
                raise failure('接回后的实测方向改变，保持松键')
            self.brain._last_t = now
            self.brain._set(CRUISE,now)
            self.brain._progress = (self.brain._held_total,math.dist(st.position,self.brain.target.xy))
            return Command(hold=True,reason='rejoin_fresh_start')
        if getattr(self,'_rejoin_pending',None) is not None:
            return Command(request='stopped_rejoin',reason=self._rejoin_pending[1])
        self._vertical_offer = None
        if self._vertical is not None:
            wait = self._poll_vertical(now, st)
            if wait is not None:
                return wait  # 不进入规划、过点、排队、yaw 或心跳路径。
        ordinary_cruise = (not (self._vertical or self._vertical_queue) and self.brain.phase == CRUISE
                           and st.holding and self._ordinary_rejoin_enabled())
        sift_healthy = (not self.brain._lost(now, st) and st.last_fix_at is not None
                        and 0 <= now - st.last_fix_at <= 2.5)
        prev_sdiag_cursor = getattr(self, '_last_sdiag_cursor', None)
        if prev_sdiag_cursor is None:
            self._last_sdiag_cursor = self.brain.cursor
        elif self.brain.cursor != prev_sdiag_cursor:
            self._sdiag('wp_arrived', cursor=prev_sdiag_cursor, st=st, extra=dict(next_cursor=self.brain.cursor))
            self._last_sdiag_cursor = self.brain.cursor
        if isinstance(self.brain, AABrain) and self.brain.phase == CRUISE and self.brain._raw_heading(now, st) is None:
            self._sdiag('anomaly_arrow_miss', cursor=self.brain.cursor, st=st, min_interval_s=1.2)
        if ordinary_cruise and self.brain._raw_heading(now,st) is None and not sift_healthy:
            # 仅在箭头失读且 SIFT 定位也失鲜时才停车接回；黄色路面遮挡箭头但 SIFT 正常时直接平滑通过。
            recovery = self._request_stopped_rejoin(now,'current_arrow_missing')
            if recovery is not None:
                return recovery
            self.act.release()
            raise NavigationError('普通航段失读且缺少同源停车接回证据，已松键停止')
        prev, self._shape_previous = self._shape_previous, None
        if isinstance(self.brain, AABrain) and self.brain.recorded_context is not None:
            self._recorded_planning(now, st)
            if self._shape_recover is not None:
                cursor,stopped,until,epoch,evidence_only = self._shape_recover
                if cursor != self.brain.cursor or epoch != self.act.stats['holds']:
                    raise NavigationError('录制航段停键重确认期间游标或输入代次变更')
                if now >= until:
                    message = '录制航段失去当前箭头，已停键；未在限时内取得新的飞行证据'
                    # 仅纯证据超时可请求原路线局部失败。所有键松开、守卫、前台及最终清理仍独立验证。
                    if (evidence_only and self.brain.phase == ALIGN
                            and self.auto_report['recorded_planning']['veto'] == 'current_arrow_missing'
                            and not self.brain._lost(now,st) and st.last_fix_at is not None
                            and stopped < st.last_fix_at <= now and not st.holding and not self.act.holding
                            and self.act.keys_released() and not self.act.cancelled() and not self._vertical
                            and not self._vertical_queue and not self._deferred_passes and not self._vertical_offer
                            and 0 <= st.speed <= self.bcfg.stop_speed_m*self.units and self._tick_frame_fresh(now)
                            and self._world_airborne() is not None):
                        cmd = Command()
                        self.brain._fail_alignment(now,st,cmd,message,code='reconfirm_timeout')
                        cmd.route_failure = FailureCode.RECONFIRM_TIMEOUT
                        return cmd
                    raise NavigationError(message)
                if self.brain.phase == ALIGN:
                    if (st.holding or self.act.holding or not self.brain._recorded_clear_at(st) or st.arrow_captured_at <= stopped
                            or st.last_fix_at <= stopped):
                        return Command()  # 不让原地转身流程凭保留的旧箭头重新按 W。
                    self._shape_recover = None
            pause = self._shape_pause_tick(now, st, prev)
            if pause is not None:
                return pause
            wp = self.brain.target
            if (wp and self.brain.phase == CRUISE and not (wp.has_action or wp.final or wp.must_reach)
                    and not self._vertical and not self._vertical_queue and not self._blind
                    and not self._current_arrow(now,st) and self._shape_scope(now,st)):
                # 仅走廊及交接短尾不可回退为旧直通；其他普通航段沿用既有保护。
                pure = self.auto_report['recorded_planning']['veto'] == 'current_arrow_missing'
                return self._stop_shape_reading(now,'recorded_cruise_arrow_missing',evidence_only=pure)
        brain = self.brain
        if not isinstance(brain, AABrain):
            return super()._decide(now, st)
        if self._altitude_resume is not None:
            if (brain.cursor == self._altitude_resume and brain.phase == CRUISE and not st.holding
                    and self._current_arrow(now, st)):
                # 上一帧申请可能被输入门否决，不能在别的方向上补发旧起步。
                desired = brain._pursuit(st, brain.cursor, 0.)
                if (brain._raw_heading(now, st) is None or abs(angle_diff(desired, st.camera_yaw)) > self.bcfg.align_tolerance_deg
                        or abs(angle_diff(desired, st.arrow_heading)) > self.bcfg.pivot_exit_gap_deg):
                    brain._set('align', now)
            if brain.cursor == self._altitude_resume and not self._current_arrow(now, st):
                # 不改变估计器、原始分数或拒绝诊断，只禁止本步使用上一帧的箭头。
                st = replace(st, arrow_heading=None, arrow_captured_at=None, arrow_sigma=None)
                if brain.phase == CRUISE and not st.holding and (brain._lost(now, st) or self._world_airborne() is None):
                    # 仅在定位也丢失或非空中时才等待当前帧箭头；黄色路面遮挡箭头但 SIFT 正常时允许直接起步由位移测向接管。
                    diag = self._altitude_resume_diagnostics
                    until = diag.setdefault('start_arrow_deadline', now+self.bcfg.pivot_max_s)
                    self._note_altitude_resume(now, 'waiting_fresh_arrow')
                    if now >= until:
                        cmd = Command()
                        brain._fail_alignment(now, st, cmd, '升降后前进起步缺少当前帧箭头')
                        return cmd
                    return Command()
            if brain.cursor != self._altitude_resume:
                self._note_altitude_resume(now, 'cursor_changed')
                self._altitude_resume = self._altitude_resume_diagnostics = None
            elif brain.phase in ('align', 'pivot'):
                reason = ('waiting_world_airborne' if self._world_airborne() is None else
                          'waiting_fresh_arrow' if brain._raw_heading(now, st) is None else
                          'reconfirming_next_leg' if brain._reconfirm is not None else 'aligning_next_leg')
                self._note_altitude_resume(now, reason)
            elif brain.phase == CRUISE:
                diag = self._altitude_resume_diagnostics
                owned = st.holding and self.act.holding and diag.get('forward_epoch') == self.act.stats['holds']
                progress_course = st.arrow_heading if self._current_arrow(now, st) else st.camera_yaw
                if (owned and self._world_airborne() is not None and progress_course is not None
                        and native_progress(self.est.recent_fixes, since=diag['forward_at'], now=now,
                                            last=st.last_fix_at, course=progress_course, units=self.units)):
                    self._note_altitude_resume(now, 'forward_continues')
                    self._altitude_resume = self._altitude_resume_diagnostics = None
                else:
                    self._note_altitude_resume(now, 'waiting_forward_motion' if owned else 'waiting_forward_dispatch')
        index = brain.cursor
        busy = bool(self._vertical or self._vertical_queue)
        brain.transit_cursor = brain.transit_stamp = None
        offer = None
        if brain.phase == CRUISE and brain.target.has_action and self._deferred_takeoff_climb is None:
            reason = self._stationary_reason(index)
            if reason is None:
                offer, reason = self._can_start_vertical(now, st)
                if offer or reason == 'arrival_not_verified':
                    if brain._plan and brain._plan.reason == 'action':
                        brain._plan_latched = False
                    brain.transit_cursor = index
                    brain.transit_stamp = offer['proof'] if offer else None
                else:
                    brain._plan = None
                    brain._plan_latched = False
            if index not in self._vertical_attempted:
                self._vertical_fallback = (index, reason)
        if not busy and brain.transit_cursor is None:
            blind = self._decide_blind(now, st)
            if blind is not None:
                return blind
        prior, event_start = len(brain.passed), len(brain.events)
        brain._current_frame_arrow_ok = self._current_arrow(now, st)
        cmd = super()._decide(now, st)
        if brain.cursor != index:
            self._shape_tail = None
            if (not busy and not offer and brain.cursor == index+1 and cmd.hold and st.holding and self.act.holding
                    and len(brain.passed) > prior and brain.passed[-1].get('arrival_evidence') == 'native_sift_ordered_cross_section'):
                self._shape_tail = brain.cursor,self.act.stats['holds'],now
            if offer:
                self._vertical_offer = offer
        vertical_pending = bool(self._vertical_offer or busy)
        if vertical_pending or (cmd.request == 'action' and self._ordinary_smooth_requested(index)):
            for event in brain.events[event_start:]:
                if event['event'] == 'waypoint_passed':
                    event['event'] = 'waypoint_position_verified'
            self._deferred_passes.extend(brain.passed[prior:])
            del brain.passed[prior:]
        if vertical_pending:
            if not cmd.hold or cmd.brake or cmd.request or brain.phase != CRUISE:
                if self._vertical_offer:
                    self._queue_vertical(self._vertical_offer, st)
                    self._vertical_offer = None
                self._vertical_failure('navigation_interrupted')
            cmd.continue_only = True  # 不限制导航鼠移，也不允许重新起 W。
        elif (cmd.hold and not cmd.yaw_pixels and not cmd.brake and not cmd.request and index == brain.cursor
                and st.holding and self.act.holding and brain._shape_state is st and brain._shape is not None
                and brain._plan and brain._plan.reason == 'recorded_shape_corridor' and brain._recorded_clear_at(st)):
            self._shape_previous = index,self.act.stats['holds'],self._control_frame_stamp,st.arrow_heading
        if ordinary_cruise and not self._current_arrow(now,st):
            # 原箭头许可内保留正常导航的刹停/动作决定；拒读帧不发新 yaw 或补起 W。
            # 后续仍经过原安全包络、卡住及世界守卫，不创建新的等待许可。
            cmd.yaw_pixels = 0
            if cmd.hold and not cmd.brake and not cmd.request:
                cmd.continue_only = True
        return cmd

    def _sync_hold(self, now):
        if (getattr(self,'_blind',None) is not None and self._ordinary_rejoin_enabled()
                and self.est.heading.holding and not self.act.holding and not self.act.cancelled()):
            self._request_stopped_rejoin(self.clock.perf_counter(),'blind_window_ended')
        return super()._sync_hold(now)

    def _position_reanchor_allowed(self, now, recovery):
        if (recovery.get('deferred_altitude') or self._position_reanchor_used or self._reanchors >= self.MAX_REANCHORS
                or self.strategy != '大地图+小地图' or not self._tick_frame_fresh(now)
                or self._world_airborne() is None or self.act.cancelled() or not self.act.keys_released()):
            return False
        d = recovery['diagnostics']
        gates = d['gates']
        if (d['fix_count'] != 0 or not gates['released'] or not gates['stop_speed'] or not gates['drift']
                or not all(ok for key, ok in gates.items() if key.startswith('arrow_'))):
            return False
        results = self._reconfirm_local_results
        if results is None or results[0] is not recovery:
            return False
        since = recovery['quiet_since']
        if since is None:
            return False
        # rejected few_inliers 的散票不是坐标；accepted 后被滤波拒绝的点却是冲突，不能开图兜底。
        weak = {'few_inliers', 'few_matches', 'few_query_keypoints', 'query_mask_too_small'}
        recent = {f.captured_at: f for f in results[1] if recovery['released_since'] <= f.captured_at <= now}
        if (not recent or any(f.accepted or f.backend != 'sift' or f.reason not in weak | {'votes_outside_window'}
                              for f in recent.values())):
            return False
        # 单次窗外散票不当真测量，连续或占多数的窗外结果仍拒；要求静止后的重复弱纹理证据。
        usable = [stamp for stamp, fix in recent.items() if stamp >= since and fix.reason in weak]
        return (len(usable) >= 3 and max(usable)-min(usable) >= .35 and now-max(usable) <= .6
                and sum(f.reason == 'votes_outside_window' for f in recent.values()) <= 1)

    def _position_reanchor_resume_allowed(self, now, st):
        verdict = self._world_airborne()
        return (verdict is not None and verdict.stamp >= self._resumed_at
                and self._tick_frame_fresh(now) and self._control_frame_stamp >= self._resumed_at
                and not self.act.cancelled() and self.act.keys_released()
                and self.brain._raw_heading(now, st) is not None
                and st.arrow_captured_at >= self._resumed_at
                and self._envelope(st) == 'ok')

    def _request(self, cmd):
        if cmd.request == 'stopped_rejoin':
            from .aa_rejoin import perform
            base,reason,started = self._rejoin_pending
            self._rejoin_pending = None
            perform(self,base,reason,started_at=started)
            return None
        if cmd.request == 'anchor' and cmd.reason in ('lost','blind_window_ended','envelope_uncertainty','stuck'):
            recovery = self._request_stopped_rejoin(self.clock.perf_counter(),cmd.reason)
            if recovery is not None:
                return self._request(recovery)
        if cmd.request == 'position_reanchor':
            self._position_reanchor()
            return None
        return super()._request(cmd)

    def _position_reanchor(self):
        task, brain = self.task, self.brain
        now = self.clock.perf_counter()
        recovery = self._aa_reconfirm()
        if recovery is None or not self._position_reanchor_allowed(now, recovery):
            raise NavigationError('停稳位置复核条件已变化；不打开大地图')
        # 读图与转身共用原有总恢复硬限；留出关图后新鲜箭头的窗口。
        deadline = brain._recovery_deadline - .7
        self._event(dict(event='position_reanchor_requested', at=now, cursor=brain.cursor, deadline=deadline))

        def checkpoint(*, transition_key=None):
            with self.flight._lock:
                keys = set(self.flight._held_keys)
            if (self.clock.perf_counter() >= deadline or self._aa_reconfirm() is not recovery
                    or self.act.cancelled() or not self.act.input_allowed(task)
                    or keys - ({transition_key} if transition_key else set())):
                raise NavigationError('停稳位置复核超时或失去输入授权；不恢复飞行')
            self._check_context()
            self._check_mask_config()

        accepted = False
        try:
            checkpoint()
            self._halt()
            checkpoint()
            after_halt = self.clock.perf_counter()
            if not self._position_reanchor_allowed(after_halt, recovery):
                raise NavigationError('停稳证据已变化；不打开大地图')
            stopped = self.est.state(after_halt)
            if (stopped.holding or not math.isfinite(stopped.speed)
                    or stopped.speed > self.bcfg.stop_speed_m*self.units
                    or math.dist(stopped.position, recovery['origin']) > brain.STOP_DRIFT_M*self.units):
                raise NavigationError('位置复核前角色尚未停稳或漂移过大；不开图')
            self._position_reanchor_used = True
            self._reanchors += 1
            label = f'autopilot_position_reanchor_{self._reanchors}'
            first, error1, measurement, error = task._patrol_position_reanchor_pair(label, deadline, checkpoint)
            checkpoint()
            at = self.clock.perf_counter()
            if (not first.verified or not measurement.verified or first.context != self._context
                    or measurement.context != self._context or first.frame_id == measurement.frame_id
                    or first.source != 'bigmap_player_marker' or measurement.source != 'bigmap_player_marker'
                    or not now <= first.captured_at <= measurement.captured_at <= at
                    or measurement.captured_at-first.captured_at < .2 or at-measurement.captured_at > 3.
                    or not all(math.isfinite(v) and 0 <= v <= self.ANCHORED_ERROR_M*self.units for v in (error1, error))):
                raise NavigationError('大地图补位缺少同会话两张新鲜已验证的测量')
            position = measurement.position.as_tuple()
            p = Point(*position)
            sigma = max(error1, error, .5*self.units)
            margin = sigma + 2.*self.units
            if (not all(math.isfinite(v) for v in position + first.position.as_tuple())
                    or first.position.distance_to(measurement.position) > 3.*self.units
                    or any(math.dist(sample.position.as_tuple(), recovery['origin']) > brain.STOP_DRIFT_M*self.units
                           for sample in (first, measurement))
                    or self.controller.clearance(p) < margin
                    or not self.controller.safe_leg(p, Point(*brain.target.xy))):
                raise NavigationError('大地图补位与停稳位置冲突或安全余量不足')
            # 只替换估计位置，不写到点/发现/路径证据，不复用大图朝向。
            self.est.observe_anchor(position, sigma, measurement.captured_at, source='bigmap_position_only')
            self._raw_fixes.clear()
            self._stage = None
            self._resume()
            checkpoint()
            brain.on_position_reanchor(recovery, captured_at=measurement.captured_at,
                                       world_after=self.clock.perf_counter())
            self.report['calibration_strategy']['bigmap_midroute_fixes'] += 1
            self.auto_report['stats']['anchors'] += 1
            accepted = True
            self._event(dict(event='position_reanchor_verified', at=self.clock.perf_counter(), cursor=brain.cursor,
                             captured_at=measurement.captured_at, x=position[0], y=position[1], error=sigma))
        finally:
            if not accepted:
                self._event(dict(event='position_reanchor_failed', at=self.clock.perf_counter(), cursor=brain.cursor))

    def _note_altitude_resume(self, now, reason):
        current = self.auto_report.get('altitude_resume')
        if current is None or (current['cursor'], current['reason']) != (self._altitude_resume, reason):
            row = dict(event='altitude_resume', cursor=self._altitude_resume, at=now, reason=reason)
            self.auto_report['altitude_resume'] = row
            self._event(row)

    def _begin_altitude_resume_diagnostics(self, index):
        self._altitude_resume = self.brain.cursor
        self._unstick = dict(cursor=self.brain.cursor, started=None, last=None, attempts=0, epoch=None)
        self._altitude_resume_diagnostics = dict(
            action_cursor=index, cursor=self.brain.cursor, after=self.brain._post_altitude[1],
            reads=0, accepted=0, rejections={}, last_read=None, samples=[])

    def _sample_altitude_arrow(self, frame, stamp):
        diag = self._altitude_resume_diagnostics
        reading = self._tick_arrow
        if (diag is None or reading is None or self.brain.cursor != diag['cursor']
                or not math.isfinite(stamp) or stamp <= diag['after']):
            return
        if diag['last_read'] is not None and stamp <= diag['last_read']['captured_at']:
            return
        # 只保存本 tick 已有的冻结读数；只在失败终态转换分数，不在控制节拍重复识别或格式化。
        accepted = reading.accepted
        diag['reads'] += 1
        if accepted:
            diag['accepted'] += 1
        else:
            rejected = diag['rejections']
            rejected[reading.reason] = rejected.get(reading.reason, 0) + 1
        row = dict(captured_at=stamp, accepted=accepted, reading=reading)
        diag['last_read'] = row
        samples = diag['samples']
        if (len(samples) >= len(self._ALTITUDE_ARROW_ROI_SPACING)
                or stamp - diag['after'] < self._ALTITUDE_ARROW_ROI_SPACING[len(samples)]):
            return
        try:
            sample = dict(row, roi_status='failure_images_disabled')
            if getattr(self.task, '_patrol_failure_evidence', None) is not None:
                sample['roi_status'] = 'source_identity_unavailable'
                metadata = self.task.metadata_for_frame(frame)
                if metadata is not None and metadata.timestamp == stamp:
                    sample.update(frame_sequence=int(metadata.sequence), roi_status='unsupported_roi')
                    roi = self._altitude_arrow_roi(frame)
                    if roi is not None:
                        sample.update(roi_status='buffered', roi=roi)
            samples.append(sample)
        except Exception:
            # 诊断读取失败不掩盖导航错误，也不补拍或重试该样本槽。
            samples.append(dict(row, roi_status='sample_unavailable'))

    def _altitude_arrow_roi(self, frame):
        if (getattr(frame, 'ndim', 0) != 3 or frame.shape[2] != 3 or frame.dtype.name != 'uint8'):
            return None
        h, w = frame.shape[:2]
        # 包住现有箭头读取窗在原帧中的位置，不走 crop_minimap 的整帧滤波与重采样。
        cx, cy = MINIMAP_CENTER_RATIO[0]*w, MINIMAP_CENTER_RATIO[1]*h
        radius = (ROI_HALF+1)*h/REF_HEIGHT
        x0, y0 = math.floor(cx-radius), math.floor(cy-radius)
        x1, y1 = math.ceil(cx+radius), math.ceil(cy+radius)
        if (not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h
                or max(x1-x0, y1-y0) > self._ALTITUDE_ARROW_ROI_MAX_SIDE):
            return None
        return dict(bbox_xyxy=[x0, y0, x1, y1], frame_size=[w, h], shape=[y1-y0, x1-x0, 3],
                    data=frame[y0:y1, x0:x1].tobytes(order='C'))

    def _freeze(self, status):
        try:
            diag = getattr(self, '_altitude_resume_diagnostics', None)
            if diag is not None and self.brain.cursor == diag['cursor'] and 'altitude_resume_failure' not in self.auto_report:
                last = self.auto_report.get('altitude_resume', {})
                def arrow_row(row):
                    result = dict(row)
                    result.update(result.pop('reading').to_dict())
                    return result

                samples = []
                for row in diag['samples']:
                    sample = arrow_row(row)
                    if sample['roi_status'] == 'buffered':
                        roi = dict(sample['roi'])
                        roi.update(encoding='base64_raw_bgr8', data=b64encode(roi['data']).decode('ascii'))
                        sample.update(roi_status='saved_in_report', roi=roi)
                    samples.append(sample)
                last_read = diag['last_read']
                text = str(status)
                termination = ('foreground_lost' if '游戏失去前台' in text else
                               'input_gate' if '焦点/输入门控拒绝' in text else
                               'direction_reconfirm' if '重确认超时' in text or '缺少当前帧箭头' in text else
                               'other')
                self.auto_report['altitude_resume_failure'] = dict(
                    diag, samples=samples, rejections=dict(diag['rejections']),
                    last_read=arrow_row(last_read) if last_read is not None else None,
                    status=text[:500], stage=last.get('reason'), termination=termination,
                    clock='perf_counter', scope='diagnostics_only')
        except Exception as exc:
            self.auto_report['altitude_resume_diagnostics_error'] = type(exc).__name__
        return super()._freeze(status)

    def _straight_tick(self, now, st):
        # 不调用旧航点判定，也不能把本 tick 时间累加两次。
        self.brain._held_total += max(0., now-self.brain._last_t) if st.holding else 0.
        self.brain._last_t = now
        return Command(hold=True, continue_only=True)

    def _world_airborne(self):
        verdict = self.guard.verdict()
        return verdict if verdict.fresh and verdict.screen == 'world' and verdict.flight == 'airborne' else None

    def _vertical_screen_guard(self):
        # FlightController 的独立 watchdog 仅查守卫缓存，不启动捕获或判断模型。
        # 使用与 W 相同的宽松守卫（容忍单帧抖动和短时刷新延迟），仅在真正离开世界或落地时才打断平滑升降。
        if not self.guard.lenient(slack=0.6):
            return False
        verdict = self.guard.verdict()
        return verdict.screen in ('world', None) and verdict.flight != 'grounded'

    def _drain(self, *, strict=True):
        if strict and (getattr(self, '_vertical', None) is not None or getattr(self, '_vertical_queue', None)):
            interrupted = super()._drain(strict=False)
            if interrupted is not None and ('升降辅助键' in interrupted or '空中世界' in interrupted):
                return interrupted
            if interrupted is not None:
                raise NavigationError(f"{self.scheme_label} 输入被中断：" + interrupted)
            return interrupted
        return super()._drain(strict=strict)

    def _decide_blind(self, now, st):
        brain, active = self.brain, self._blind
        anchor = st.last_fix_at
        fusion = getattr(self.est, '_last_fix_fusion', None) or {}
        reset = fusion.get('captured_at') == anchor and fusion.get('reason') == 'reset'
        native = any(f['source'] == 'sift' and f['captured_at'] == anchor
                     and not f.get('reset') for f in self.est.recent_fixes)
        if (active is not None and anchor is not None and anchor > active['anchor']
                and native and not reset and 0 <= now-anchor <= .6 and now < active['until'] and brain.phase == CRUISE
                and brain.cursor == active['cursor'] and st.holding
                and self.act.stats['holds'] == active['forward_epoch']
                and self._world_airborne() is not None and self._tick_frame_fresh(now)
                and self.flight.clear_forward_hold_limit()):
            self._blind = None
            self._event(dict(event='aa_blind_end', at=now, cursor=brain.cursor, reason='fresh_absolute_fix'))
            return None
        if active is None and (anchor is None or anchor == self._blind_anchor
                               or not .8 <= now-anchor < 1.8 or brain.phase != CRUISE or not st.holding):
            return None
        wp = brain.target
        possible = (brain.phase == CRUISE and wp is not None and not (wp.has_action or wp.must_reach or wp.final)
                    and not reset and native
                    and not brain._switched and brain._recovery_deadline is None
                    and self._world_airborne() is not None and self.act.holding and not brain._lost(now, st)
                    and self._tick_frame_fresh(now))
        heading = None
        if possible:
            a, b = brain.leg()
            heading = straight_heading(st, a, b, self.units)
            nxt = brain.route[brain.cursor+1] if brain.cursor+1 < len(brain.route) else None
            if (heading is not None and (nxt is None or math.dist(b, nxt.xy) <= self.units
                    or abs(angle_diff(bearing(nxt.x-b[0], nxt.y-b[1]), heading[0])) > 6.)):
                heading = None
            if heading is not None:
                # VO 只作同向运动和来源连续性的旁证，绝不是新的绝对位置。
                quality = self.est.bridge_quality(now)
                vo = quality.get('last_odometry') or {}
                velocity = vo.get('velocity')
                if (not quality.get('vo_continuous') or not vo.get('fused') or not vo.get('provenance_valid')
                        or quality['last_trusted_absolute_at'] != anchor
                        or quality['vo_gap_s'] > .6 or quality['motion_envelope_m'] >= 20.
                        or not isinstance(velocity, (tuple, list)) or len(velocity) != 2
                        or math.hypot(*velocity) < 2.*self.units
                        or abs(angle_diff(bearing(*velocity), heading[0])) > 6.
                        or not has_stopping_room(st, a, b, wp.radius, heading[0], seconds=1.,
                            controller=self.controller, cfg=self.bcfg, guidance=self.gcfg)):
                    heading = None
        if (heading is not None and active is not None and active['cursor'] == brain.cursor
                and anchor == active['anchor'] and now < active['until']
                and self.act.stats['holds'] == active['forward_epoch']
                and abs(angle_diff(heading[0], active['heading'])) <= 2.):
            return self._straight_tick(now, st)
        if active is not None:
            self._blind = None
            self._event(dict(event='aa_blind_end', at=now, cursor=brain.cursor, reason='evidence_or_budget'))
            if brain.phase == CRUISE:
                brain._begin_stop(now, after=ANCHOR, reason='blind_window_ended')
                if self._world_airborne() is None or not self._tick_frame_fresh(now):
                    return Command()  # 缺新画面时只松键，不派发刹车。
                return brain._finish(st, Command())
            return None
        if heading is not None:
            until = min(now+1., anchor+2., anchor+self.bcfg.lost_fix_age_s)
            # 以同一次采样估计两个单调时钟的差，不把 perf_counter 当成按键时钟。
            monotonic = self.clock.monotonic()
            deadline = monotonic + (until-self.clock.perf_counter())
            self._blind_anchor = anchor
            limit = getattr(self.flight, 'limit_forward_hold_until', None)
            if not callable(limit) or not limit(deadline):
                brain._begin_stop(now, after=ANCHOR, reason='blind_window_ended')
                return Command()
            self._blind = dict(cursor=brain.cursor, anchor=anchor, heading=heading[0],
                               forward_epoch=self.act.stats['holds'], until=until)
            self._event(dict(event='aa_blind_start', at=now, **self._blind))
            return self._straight_tick(now, st)
        return None

    def _tick_frame_fresh(self, now):
        stamp = getattr(self, '_control_frame_stamp', None)
        return stamp is not None and 0 <= now-stamp <= .85

    def _current_arrow(self, now, st):
        # 本帧被 score/margin 等门拒绝时，不能用估计器保留的上一张箭头代替。
        reading = getattr(self, '_tick_arrow', None)
        return (self._tick_frame_fresh(now) and reading is not None and reading.accepted
                and st.arrow_captured_at == self._control_frame_stamp)

    def _benign_arrow_miss(self):
        reading = getattr(self, '_tick_arrow', None)
        return reading is not None and not reading.accepted and reading.reason in ('score', 'margin')

    def _stationary_reason(self, index):
        wp = self.brain.route[index]
        entry = self.route[index]
        if (index <= self.leading_ground or index+1 >= len(self.route) or wp.must_reach or wp.final
                or index in self._vertical_attempted or index in self.task._patrol_altitude_done):
            return 'point_not_eligible'
        if any(e.get('ground_arrival') or e.get('recording_gap_before') for e in self.route[index:index+2]):
            return 'next_action_or_ground'
        seconds = entry.get('altitude_seconds')
        identity = entry.get('_single_vertical_action')
        if identity and identity in getattr(self.task, '_patrol_retry_action_suppress', ()):
            return 'point_not_eligible'
        maximum = getattr(self.flight, 'MAX_ROUTE_VERTICAL_HOLD_SECONDS', 0.)
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < abs(seconds) <= maximum:
            return 'duration_not_eligible'
        if effective_altitude_mode(seconds, entry.get('altitude_mode')) != 'smooth':
            return 'smooth_disabled' if entry.get('altitude_mode') == 'stop' else 'duration_not_eligible'
        if (getattr(self,'experiment_selection',{}).get('ordinary_altitude') == 'stopped'
                and self.brain.recorded_context is None and not getattr(self.task,'_patrol_recorded_path',False)
                and entry.get('altitude_mode') != 'smooth'):
            return 'ordinary_auto_stopped'
        return None

    def _live_vertical_evidence(self, now, st, *, age, allow_terrain=True):
        if not st.holding or not self.act.holding or self.act.cancelled():
            return 'hold_not_owned'
        if not self._vertical_screen_guard():
            return 'flight_guard'
        if not self._tick_frame_fresh(now):
            return 'frame_stale'
        stamp = TerrainEvidence.source_at(self, st) if allow_terrain else st.last_fix_at
        if (self._blind is not None or self.brain._recovery_deadline is not None or self.brain._lost(now, st)
                or stamp is None
                or not (0 <= now-stamp <= age
                        or (st.position_sigma <= 10. * self.units and 0 <= now-stamp <= 8.))):
            return 'native_fix_missing'
        if not self._current_arrow(now, st) or st.arrow_sigma is None or not 0 < st.arrow_sigma <= 12.:
            return 'current_arrow_missing'
        return None

    def _work_seconds(self):
        work = sum(abs(item['seconds'])+.35 for item in self._vertical_queue)
        if self._vertical and self._vertical['release_seen_at'] is None:
            receipt = self._vertical['record']['hold_receipt']
            work += max(0., receipt['deadline']-self.clock.monotonic())+.35
        return work

    def _room(self, st, index, seconds):
        return altitude_room(st, self.brain, index, seconds, self.controller,
            stationary=lambda i: self._stationary_reason(i) is not None,
            barrier=lambda i: self.route[i].get('ground_arrival') or self.route[i].get('recording_gap_before'))

    def _vertical_source_deadline(self, st, *, allow_terrain=True):
        # 沿用巡航续持原先较短的源帧墙；处理耗时、同帧重判均不增加许可。
        stamp = TerrainEvidence.source_at(self, st) if allow_terrain else st.last_fix_at
        return min(self._control_frame_stamp + 1.25, stamp + 8.)

    def _trim_smooth_seconds(self, index, planned_seconds, position):
        terrain = self._terrain_alt
        if (terrain is None or not terrain.enabled or terrain.est_z is None
                or getattr(self.task, '_patrol_recorded_path', False)):
            return planned_seconds
        if ((self._vertical or self._vertical_queue)
                and getattr(self, 'experiment_selection', {}).get('queued_terrain_trim') == 'authored'):
            return planned_seconds
        pending = []
        for item in (self._vertical, *self._vertical_queue):
            if item is None or item['record'].get('height_update') or not item['seconds']:
                continue
            record = item['record']
            pending.append((item['seconds'], (record['x'], record['y'])))
        seconds = terrain.trim_waypoint_seconds(self.route, index, planned_seconds, 'smooth', position,
            pending_smooth=pending, transit_crest=self._continuous_turn and
            getattr(self,'experiment_selection',{}).get('transit_climb_clearance','next_point') == 'crest')
        self.auto_report['terrain_altitude_loop'] = terrain.summary()
        return seconds

    def _can_start_vertical(self, now, st):
        brain, index = self.brain, self.brain.cursor
        reason = self._stationary_reason(index)
        if reason:
            return None, reason
        # 两次入圈实测限于本段；不复用上一航点同一时刻的定位，锚定/重置前的定位不可拼接。
        fixes = self.est.recent_fixes
        cut = max((f['captured_at'] for f in fixes if f.get('reset') or f['source'] != 'sift'), default=-math.inf)
        fixes = [f for f in fixes if f['captured_at'] > max(cut, brain._cursor_at)]
        proof = brain._minimap_arrival_stamp(now, brain.target, fixes)
        if math.dist(st.position, brain.target.xy) > brain.target.radius + .6*max(st.speed, self.speed):
            return None, 'arrival_not_verified'
        reason = self._live_vertical_evidence(now, st, age=4., allow_terrain=False)
        if reason:
            return None, reason
        # 低纹理草地/海面允许光流+卡尔曼融合盲推入圈（sigma <= 6m 且未丢失定位），不再硬卡圈内双 SIFT 导致急刹卡顿。
        if math.dist(st.position, brain.target.xy) > brain.target.radius:
            return None, 'arrival_not_verified'
        if proof is None:
            if st.position_sigma > 6. * self.units:
                return None, 'arrival_not_verified'
            proof = st.last_fix_at
        if not transit_corner(brain, index, st):
            return None, 'not_straight'
        planned = self.route[index]['altitude_seconds']
        seconds = self._trim_smooth_seconds(index, planned, st.position)
        skip = abs(seconds) < 0.25 and seconds != planned
        work = self._work_seconds()+abs(seconds)+.35
        if (len(self._vertical_queue) >= 8 or work > 30.
                or not self._room(st, index, self._vertical_source_deadline(st, allow_terrain=False) - now)):
            return None, 'no_stopping_room'
        offer = dict(cursor=index, proof=proof, seconds=0. if skip else seconds, epoch=self.act.stats['holds'],
                     max_seconds=self.flight.MAX_ROUTE_VERTICAL_HOLD_SECONDS)
        if not skip and getattr(self, '_anchored_terrain', None) is not None:
            self._anchored_terrain.bind(self, offer)
        if skip:
            offer['terrain_skip_planned_seconds'] = planned
        return offer, ''

    def _queue_vertical(self, offer, st):
        index = offer['cursor']
        if not offer.get('is_terrain_boost'):
            self._vertical_attempted.add(index)
        record = dict(route_id=self.auto_report['route_id'], waypoint_id=self.route[index]['point_id'],
            waypoint_index=index, altitude_seconds=offer['seconds'], mode='smooth', requested_mode='smooth',
            actual_mode=None, altitude_mode=self.route[index].get('altitude_mode'), smooth_max_seconds=offer['max_seconds'],
            x=st.position[0], y=st.position[1], arrival_fix_at=offer['proof'], timestamp=time.time(), status='queued')
        record['source'] = 'terrain_boost' if offer.get('is_terrain_boost') else 'route'
        if offer.get('is_terrain_boost'):
            record.update(clearance_m=offer['clearance_m'], ahead_ground_z=offer['ahead_ground_z'])
        self.report.setdefault('altitude_actions', []).append(record)
        self._vertical_queue.append(dict(**offer, record=record))

    def _queue_deferred_climb(self, st):
        item = self._deferred_takeoff_climb
        offer = dict(cursor=item['index'], proof=st.last_fix_at, seconds=float(item['seconds']),
                     epoch=self.act.stats['holds'], max_seconds=self.flight.MAX_ROUTE_VERTICAL_HOLD_SECONDS)
        if 'departure_action' in item:
            offer['departure_action'] = item['departure_action']
        self._queue_vertical(offer, st)
        self._deferred_takeoff_climb = None

    def _start_vertical(self, now, st, cmd):
        offer = self._vertical_queue[0]
        index, record = offer['cursor'], offer['record']
        self._check_context()
        actual = self.clock.perf_counter()
        reason = self._live_vertical_evidence(actual, st, age=4.)
        if self.act.stats['holds'] != offer['epoch']:
            reason = 'hold_not_owned'
        elif not cmd.hold or not cmd.continue_only or cmd.brake or cmd.request or self.brain.phase != CRUISE:
            reason = 'navigation_interrupted'
        if reason:
            self._vertical_failure(reason)
        until = self._vertical_source_deadline(st)
        reason = self._vertical_path_block(actual, st, until, cmd=cmd)
        if reason:
            self._vertical_failure(reason)
        if 'terrain_skip_planned_seconds' in offer:
            # 前序已完成且模型已按回执结算。只复核“可免升降”，不按新时长补发。
            planned = offer['terrain_skip_planned_seconds']
            terrain = self._terrain_alt
            if (terrain is None or not terrain.enabled or terrain.est_z is None
                    or abs(terrain.trim_waypoint_seconds(self.route, index, planned, 'smooth',
                              (record['x'], record['y']), record_trim=False,
                              transit_crest=self._continuous_turn and not getattr(self.task,'_patrol_recorded_path',False)
                              and getattr(self,'experiment_selection',{}).get('transit_climb_clearance','next_point') == 'crest')) >= .25):
                self._vertical_failure('terrain_skip_unconfirmed')
            self._vertical_queue.popleft()
            record.update(status='skipped', mode_reason='已结算的模型高度确认本航点无需升降',
                          planned_seconds=planned)
            self.task._patrol_altitude_done.add(index)
            action_id = self.route[index].get('_single_vertical_action')
            if action_id:
                self.task._patrol_action_done.add(action_id)
                record['action_id'] = action_id
            self._event(dict(event='aa_smooth_altitude_skipped', at=actual, cursor=index,
                             reason='terrain_closed_loop_skip'))
            self._publish_deferred_passes(actual)
            return
        previous = self.flight.vertical_hold_snapshot()
        token = max(self._vertical_sequence, previous.action_token if previous is not None else 0)+1
        self._vertical_sequence = token
        seconds = offer['seconds']
        self._vertical_queue.popleft()
        record['status'] = 'started'
        is_terrain_boost = bool(offer.get('is_terrain_boost'))
        action_id = None if is_terrain_boost else self.route[index].get('_single_vertical_action')
        if 'departure_action' in offer:
            action_id = offer['departure_action']['action_id']
        if action_id:
            self.task._patrol_action_unknown.add(action_id)
            record['action_id'] = action_id
        self._vertical = action = dict(**offer, token=token, release_seen_at=None, pause=None,
            last_arrow=(self._control_frame_stamp, st.arrow_heading),
            evidence_until=until)
        pre_brake_deadline = offer.get('pre_dispatch_brake_deadline')
        guarded = self._vertical_coord().build_active_guard(action, pre_brake_deadline)
        try:
            receipt = self.act.start_vertical('ascend' if seconds > 0 else 'descend', abs(seconds), token,
                                              active_guard=guarded,
                                              admission_deadline=self.clock.monotonic()+.1)
        except Exception:
            self._abort_vertical('dispatch_exception')
            raise
        if receipt is None or (receipt.status == 'ended' and receipt.dispatch_started_at is None):
            if receipt is not None:
                record['hold_receipt'] = asdict(receipt)
            guard_reason = action.get('guard_failure')
            self._abort_vertical(guard_reason or 'no_dispatch', not_dispatched=True)
            record['status'] = 'not_dispatched'
            if guard_reason == 'deferred_smooth_window_ended':
                raise SmoothAltitudeInterrupted(
                    '平滑升降：派发前已越过沿线刹车边界，动作未派发；已停止输入，不重复执行',
                    reason='deferred_smooth_window_ended',
                    dispatched=False,
                    release_confirmed=not getattr(self.flight, '_held_keys', None),
                )
            raise SmoothAltitudeInterrupted(
                '升降辅助键未派发；已停止，未记为通过',
                reason=guard_reason or 'no_dispatch',
                dispatched=False,
                release_confirmed=not getattr(self.flight, '_held_keys', None),
            )
        action['down_confirmed'] = True
        record['hold_receipt'] = asdict(receipt)
        if (receipt.action_token != token or receipt.requested_seconds != abs(seconds)
                or receipt.direction != ('ascend' if seconds > 0 else 'descend')
                or receipt.status != 'active' or not receipt.down_confirmed or not receipt.vertical_owned):
            record['mode_reason'] = self._ALTITUDE_MODE_REASONS['dispatch_not_confirmed']
            self._abort_vertical('dispatch_not_confirmed')
            raise SmoothAltitudeInterrupted('平滑升降派发未确认；停止且不重复执行')
        action['direction_epoch'] = receipt.direction_epoch
        record.update(actual_mode='smooth', mode_reason=(
            '巡航前瞻净空不足，已确认地形自动补升派发' if is_terrain_boost
            else self._ALTITUDE_MODE_REASONS['guarded_dispatch']))
        if self._terrain_alt is not None:
            self._terrain_alt.begin_vertical(1.0 if seconds > 0 else -1.0, now, 'smooth',
                                             terrain_boost=is_terrain_boost)
            if is_terrain_boost:
                self.auto_report['terrain_altitude_loop'] = self._terrain_alt.summary()
        self._event(dict(event='aa_smooth_altitude_start', at=now, cursor=index, action_token=token))
        self._sdiag('smooth_alt_start', cursor=index, st=st,
                    extra=dict(seconds=float(seconds), is_terrain_boost=bool(action.get('is_terrain_boost'))))

    def _sdiag(self, tag, *, cursor=None, st=None, min_interval_s=0.0, fresh=False, extra=None):
        fn = getattr(self.task, '_super_diag_capture', None)
        if not callable(fn):
            return None
        try:
            est_z = getattr(getattr(self, '_terrain_alt', None), 'est_z', None)
            pos = getattr(st, 'position', None) if st is not None else None
            heading = getattr(st, 'arrow_heading', None) if st is not None else None
            route_id = self.auto_report.get('route_id') if isinstance(getattr(self, 'auto_report', None), dict) else None
            return fn(tag, route_id=route_id, cursor=cursor, est_z=est_z, pos=pos, heading=heading,
                      min_interval_s=min_interval_s, fresh=fresh, extra=extra)
        except Exception:
            return None

    def _vertical_failure(self, reason):
        action = self._vertical or (self._vertical_queue[0] if self._vertical_queue else None)
        reason = self._abort_vertical(reason)
        if action is not None and reason == 'vertical_stuck':
            stats = self.auto_report['stats']
            stats['stuck'] = stats.get('stuck', 0) + 1
        self._event(dict(event='aa_smooth_altitude_interrupted', at=self.clock.perf_counter(),
                         cursor=action['cursor'] if action else self.brain.cursor, reason=reason))
        detail = (ALTITUDE_INTERRUPTION_REASONS.get(reason) or self._ALTITUDE_MODE_REASONS.get(reason)
                  or f'未分类的输入保护（{reason}）')
        rec = action.get('record', {}) if isinstance(action, dict) else {}
        dispatched = rec.get('status') != 'not_dispatched'
        keys_clear = not getattr(self.flight, '_held_keys', None)
        flight_ok = not getattr(self.flight, 'interruption_reason', None)
        rel_ok = bool(keys_clear and flight_ok and ((not dispatched) or rec.get('release_confirmed') is True))
        raise SmoothAltitudeInterrupted(
            f'平滑升降：{detail}；已停止输入，不重复执行',
            reason=reason, dispatched=dispatched, release_confirmed=rel_ok,
        )

    def _pause_vertical_arrow(self, now, st, action, receipt):
        frame, reading = self._control_frame_stamp, self._tick_arrow
        stamp, heading = action['last_arrow']
        # 平滑升降期间允许短时（最多 1.2s）箭头失读，保持直飞不转镜头等待恢复，避免单帧模糊/地形干扰误杀。
        if reading is not None and reading.accepted:
            self._vertical_failure('current_arrow_missing')
        if not (0 < frame-stamp <= 1.2 and 0 <= now-frame <= .85):
            self._vertical_failure('frame_stale')
        fix = self.est.recent_fixes[-1] if self.est.recent_fixes else None
        if (fix is None or fix['source'] not in ('sift', 'dense_ncc') or fix.get('reset') or fix['captured_at'] != st.last_fix_at
                or not 0 < fix['sigma'] <= 4.0*self.units or not 0 <= now-st.last_fix_at < 4.
                or not all(math.isfinite(v) for v in fix['position'])):
            self._vertical_failure('native_fix_missing')
        until = min(stamp+1.2, action['evidence_until'], st.last_fix_at+4.)
        wall = min(receipt.deadline, self.clock.monotonic()+(until-self.clock.perf_counter()))
        # 全向位移圆保护无 yaw 的短窗，含原生定位误差与采集后的移动；正常路径/制动门仍须通过。
        speed = 1.4*max(st.speed, self.speed, self.brain._planning_speed(st))
        if not math.isfinite(speed) or not all(self.controller.clearance(Point(*pos)) >=
                sigma+speed*(until-at)+2*self.units for pos,sigma,at in (
                    (st.position,st.position_sigma,now), (fix['position'],fix['sigma'],fix['captured_at']))):
            self._vertical_failure('vertical_envelope')
        reason = self._vertical_path_block(now, st, until)
        if reason:
            self._vertical_failure(reason)
        if self.clock.monotonic() >= wall:
            self._vertical_failure('arrow_pause_deadline')
        if not self.flight.vertical_arrow_pause(action['token'], receipt.direction_epoch, wall):
            self._vertical_failure('hold_not_owned')
        action['pause'] = (frame, wall, self.brain.cursor)
        self._event(dict(event='aa_vertical_arrow_pause', at=now, cursor=action['cursor'], action_token=action['token'],
                         captured_at=frame, source_at=stamp, until_monotonic=wall))
        cmd = self._straight_tick(now, st)
        cmd.reason = 'vertical_arrow_pause'
        return cmd

    def _renew_vertical_evidence(self, now, st=None):
        action = self._vertical
        if (action is None or action['pause'] or now >= action['evidence_until']):
            return False  # 已过墙不能靠新帧挽回。
        st = self.est.state(now) if st is None else st
        if (self._live_vertical_evidence(now, st, age=4.) is not None
                or self._control_frame_stamp <= action['last_arrow'][0]):
            return False
        until = self._vertical_source_deadline(st)
        need_room = action['release_seen_at'] is None
        if self._vertical_path_block(now, st, until, need_room=need_room):
            return False
        # 检查耗时不能跨过旧墙；原动作截止由独立输入看门狗保留。
        if self.clock.perf_counter() >= min(until, action['evidence_until']):
            return False
        action['last_arrow'] = self._control_frame_stamp, st.arrow_heading
        action['evidence_until'] = until
        return True

    def _poll_vertical(self, now, st):
        self._renew_vertical_evidence(self.clock.perf_counter(),st)
        action = self._vertical
        receipt = self.flight.vertical_hold_snapshot(action['token'])
        now = self.clock.perf_counter()  # 获取回执可能等待 I/O，不能沿用等待前的 now。
        if (receipt is None or receipt.action_token != action['token'] or self.act.stats['holds'] != action['epoch']
                or receipt.direction_epoch != action['record']['hold_receipt']['direction_epoch']):
            self._vertical_failure('hold_not_owned')
        if receipt.safety_reason:
            self._vertical_failure(self._vertical_watch_reason(action, receipt))
        if self.brain.phase != CRUISE:
            self._vertical_failure('navigation_interrupted')
        if not self._vertical_screen_guard():
            self._vertical_failure('flight_guard')
        verdict = self.guard.verdict()
        pause = action['pause']
        if pause and self.clock.monotonic() >= pause[1]:
            self._vertical_failure('arrow_pause_deadline')
        if self.clock.perf_counter() >= action['evidence_until']:
            self._vertical_failure('evidence_deadline')
        active = receipt.status == 'active' and receipt.down_confirmed and receipt.vertical_owned
        reason = self._live_vertical_evidence(now, st, age=4.)
        if (reason == 'current_arrow_missing' and self._tick_arrow is not None
                and self._tick_arrow.reason == 'vertical_heading_jump'
                and (not active or (pause and self._control_frame_stamp > pause[0]))):
            self._vertical_failure('arrow_conflict')
        if reason == 'current_arrow_missing' and active:
            if not pause:
                return self._pause_vertical_arrow(now, st, action, receipt)
            block = self._vertical_path_block(now, st, action['evidence_until'])
            if block:
                self._vertical_failure(block)
            cmd = self._straight_tick(now, st)
            cmd.reason = 'vertical_arrow_pause'
            return cmd
        # 按键已正常释放后的收尾确认阶段：单帧失读且近期箭头仍新鲜时，直接等下一帧或放行收尾，不再因单帧抖动误杀整段航线。
        if (reason == 'current_arrow_missing' and not active and receipt.status == 'ended'
                and receipt.release_confirmed and not pause
                and st.arrow_captured_at is not None and 0 <= now - st.arrow_captured_at <= 1.4):
            reason = None
        if reason:
            self._vertical_failure('arrow_pause_rejected' if pause and reason == 'current_arrow_missing' else reason)
        if pause:
            if abs(angle_diff(st.arrow_heading, action['last_arrow'][1])) > self.VERTICAL_ARROW_GAP_DEG:
                self._vertical_failure('arrow_conflict')
            if not active or pause[2] != self.brain.cursor:
                self._vertical_failure('hold_not_owned')
            if self._control_frame_stamp <= pause[0]:
                self._vertical_failure('arrow_pause_rejected')
            block = self._vertical_path_block(now, st, action['evidence_until'])
            if block:
                self._vertical_failure(block)
            if not self.flight.vertical_arrow_pause(action['token'], receipt.direction_epoch, pause[1], recover=True):
                self._vertical_failure('arrow_pause_deadline' if self.clock.monotonic() >= pause[1] else 'hold_not_owned')
            action['pause'] = None
            self._renew_vertical_evidence(self.clock.perf_counter(), st)
            self._event(dict(event='aa_vertical_arrow_resume', at=now, cursor=action['cursor'], action_token=action['token'],
                             captured_at=self._control_frame_stamp))
        if active:
            return
        if receipt.status == 'active':
            self._vertical_failure('hold_not_owned')
        if (receipt.status != 'ended' or receipt.reason != 'deadline_expired' or not receipt.down_confirmed
                or not receipt.release_confirmed or receipt.released_at is None or receipt.deadline is None
                or receipt.held_seconds+1e-6 < abs(action['seconds'])):
            self._vertical_failure('release_or_duration_not_confirmed')
        if receipt.late_seconds > .35:
            self._vertical_failure('release_late')
        post_window = getattr(self.flight, 'VERTICAL_POST_SECONDS', 1.5)
        if self.clock.monotonic() >= receipt.deadline+post_window:
            self._vertical_failure('no_post_release_frame')
        if action['release_seen_at'] is None:
            # 观察到已松键时的 perf_counter 是保守采集下界；只用 monotonic 比较原动作绝对截止。
            action['release_seen_at'] = self.clock.perf_counter()
        if min(verdict.stamp, self._control_frame_stamp) <= action['release_seen_at']:
            return
        # 已确认 up：只核当前运动安全，不为已结束的辅助键虚留工期；后续动作须另过派发门。
        block = self._vertical_path_block(now, st, action['evidence_until'], need_room=False)
        if block:
            self._vertical_failure(block)
        if self.clock.monotonic() >= receipt.deadline+post_window:
            self._vertical_failure('no_post_release_frame')
        if receipt.post_guarded and not self.flight.finish_vertical_confirmation(action['token'], receipt.direction_epoch):
            latest = self.flight.vertical_hold_snapshot(action['token'])
            self._vertical_failure(self._vertical_watch_reason(action, latest) if latest and latest.safety_reason
                                   else 'no_post_release_frame' if self.clock.monotonic() >= receipt.deadline+post_window else 'hold_not_owned')
        action['record'].update(status='completed', actual_hold_seconds=receipt.held_seconds,
                                release_confirmed=True, hold_receipt=asdict(receipt))
        index = action['cursor']
        self._settle_vertical_height(action, self._paired_hold_seconds(action, receipt), st.position)
        is_terrain_boost = bool(action.get('is_terrain_boost'))
        if not is_terrain_boost:
            self.task._patrol_altitude_done.add(index)
            split = action.get('departure_action')
            action_id = split['action_id'] if split else self.route[index].get('_single_vertical_action')
            if action_id:
                self.task._patrol_action_done.add(action_id)
                self.task._patrol_action_unknown.discard(action_id)
                if split:
                    split.update(status='completed', mode='split', hold_receipt=asdict(receipt))
                    self.auto_report['departure_clearance'].update(reason='completed', smooth_receipt=asdict(receipt))
                else:
                    self.report.setdefault('route_actions', []).append(dict(action_version=1, action_id=action_id,
                        route_id=self.auto_report['route_id'], waypoint_id=self.route[index]['point_id'],
                        waypoint_index=index, kind='ascend' if action['seconds'] > 0 else 'descend',
                        seconds=abs(action['seconds']), status='completed', mode='smooth',
                        hold_receipt=asdict(receipt), trigger='after_arrival_before_next_leg'))
            self.auto_report['stats']['actions'] += 1
        self._publish_deferred_passes(now)
        self._vertical = None
        self._event(dict(event='aa_smooth_altitude_done', at=now, cursor=index, action_token=action['token']))
        self._sdiag('smooth_alt_done', cursor=index, st=st,
                    extra=dict(seconds=float(action['seconds']),
                               held_s=round(float(receipt.held_seconds or 0.0), 3),
                               is_terrain_boost=bool(action.get('is_terrain_boost'))))

    def _publish_deferred_passes(self, now):
        # 位置到达不冒充动作成功；仅顺序发布已结算动作及其后的普通过点。
        while self._deferred_passes:
            row = self._deferred_passes[0]
            if row['has_action'] and row['cursor'] not in self.task._patrol_altitude_done:
                break
            self.brain.passed.append(self._deferred_passes.popleft())
            self.brain.events.append(dict(event='waypoint_passed', at=now, cursor=row['cursor'],
                point_id=row['point_id'], kind=row['kind'], captured_at=row['captured_at']))

    @staticmethod
    def _vertical_watch_reason(action, receipt):
        if receipt.safety_reason == 'active_guard_denied':
            return action.get('guard_failure', 'flight_guard')
        return receipt.safety_reason or 'hold_not_owned'

    @staticmethod
    def _paired_hold_seconds(action, receipt):
        paired = (
            receipt is not None and receipt.action_token == action['token']
            and receipt.direction_epoch == action.get('direction_epoch')
            and receipt.requested_seconds == abs(action['seconds'])
            and receipt.direction == ('ascend' if action['seconds'] > 0 else 'descend')
            and receipt.status == 'ended' and receipt.down_confirmed and receipt.release_confirmed
            and all(isinstance(v, (int, float)) and math.isfinite(v)
                    for v in (receipt.pressed_at, receipt.released_at, receipt.held_seconds))
            and receipt.released_at >= receipt.pressed_at and receipt.held_seconds >= 0
            and math.isclose(receipt.held_seconds, receipt.released_at - receipt.pressed_at, abs_tol=1e-6)
        )
        return receipt.held_seconds if paired else None

    def _settle_vertical_height(self, action, held, position=None):
        """模型只结算同一动作已确认的持键时长；路线完成状态另由导航判定。"""
        terrain = self._terrain_alt
        record = action['record']
        if terrain is None or not terrain.enabled or 'height_update' in record:
            return
        if held is not None:
            terrain.on_smooth_vertical(held if action['seconds'] > 0 else -held, position)
            record['height_update'] = 'paired_hold'
        else:
            terrain.end_vertical(unknown_height=True)
            record['height_update'] = 'unconfirmed'
        self.auto_report['terrain_altitude_loop'] = terrain.summary()

    def _abort_vertical(self, reason, *, not_dispatched=False):
        action = getattr(self, '_vertical', None)
        if action is not None:
            # 硬看门狗可能先于主循环（drain/守卫/退出）松键，保留首个实际原因。
            receipt = self.flight.vertical_hold_snapshot(action['token'])
            if receipt is not None and receipt.safety_reason:
                reason = self._vertical_watch_reason(action, receipt)
        queue = getattr(self, '_vertical_queue', ())
        for item in queue:
            item['record'].update(status='not_dispatched', interruption_reason=reason)
        if queue:
            queue.clear()
            if action is None:
                self._vertical_interrupted = True
                self.flight.release_all()
        if action is None:
            return reason
        self._vertical = None
        self._vertical_interrupted = True
        try:
            self.flight.release_all()  # 硬中断只松键，不调用刹车或任何额外动作。
        finally:
            record = action['record']
            record.update(status='interrupted', interruption_reason=reason, release_confirmed=False,
                          actual_hold_seconds=None)
            held = None
            try:
                receipt = self.flight.vertical_hold_snapshot(action['token'])
                if receipt is not None:
                    held = self._paired_hold_seconds(action, receipt)
                    record.update(hold_receipt=asdict(receipt), actual_hold_seconds=held,
                                  release_confirmed=bool(receipt.release_confirmed
                                      and receipt.action_token == action['token']
                                      and receipt.direction_epoch == action.get('direction_epoch')))
            except Exception:
                record['release_confirmed'] = False
            if not_dispatched:
                record['height_update'] = 'not_dispatched'
            else:
                # 前进受阻时，按键回执仍可计时，无法据此推算碰撞期间的垂向位移。
                self._settle_vertical_height(action, None if reason == 'vertical_stuck' else held)
        return reason

    def run(self):
        try:
            result = super().run()
        except NavigationError as exc:
            departure = self.auto_report.get('departure_clearance', {})
            if (departure.get('effective') == 'split' and departure.get('receipt') is not None
                    and departure.get('action_id') in getattr(self.task, '_patrol_action_unknown', ())
                    and (not isinstance(exc, SmoothAltitudeInterrupted) or not exc.dispatched)):
                # 批次按整个原始动作判断能否回传送点重试；只有前飞余量未按，停车前段已经按过。
                raise SmoothAltitudeInterrupted(str(exc), reason=getattr(exc, 'reason', None), dispatched=True,
                    release_confirmed=getattr(exc, 'release_confirmed', False)) from exc
            # 有些门控在升降轮询前抛错；退出已清理按键，仍不能回 TP 重放。
            if self._vertical_interrupted and not isinstance(exc, SmoothAltitudeInterrupted):
                raise SmoothAltitudeInterrupted(str(exc)) from exc
            raise
        if self._vertical_interrupted:
            raise SmoothAltitudeInterrupted('移动升降未完成；已停止输入，不重复执行')
        return result

    def _can_in_place_recover(self, exc, attempts, max_attempts):
        # 通用原地恢复会重置输入取消状态；未完成的升降不能进入该分支。
        if (self._vertical_interrupted or self._vertical or self._vertical_queue
                or self._deferred_takeoff_climb is not None or isinstance(exc, SmoothAltitudeInterrupted)):
            return False
        return super()._can_in_place_recover(exc, attempts, max_attempts)

    def _corner_smooth_room(self, index, seconds, *, from_pos=None):
        """按实测边飞边调水平推进速度（升 7.64 m/s、降 6.70 m/s）计算急弯后飞行航段是否足够容纳边飞边调。"""
        if index + 1 >= len(self.route) or self.units <= 0:
            return False
        horiz_mps = 7.64 if seconds >= 0 else 6.70
        # 含起步稳态 4.5m（若已开始前飞 from_pos 则不再重复计入）+ 到达前 12m 余量
        need_m = (0.0 if from_pos is not None else 4.5) + abs(seconds) * horiz_mps + 12.0
        avail_u = 0.0
        cur_xy = from_pos if from_pos is not None else (float(self.route[index]['x']), float(self.route[index]['y']))
        for k in range(index, len(self.route) - 1):
            nxt = self.route[k + 1]
            if nxt.get('ground_arrival') or nxt.get('recording_gap_before'):
                break
            nxt_xy = (float(nxt['x']), float(nxt['y']))
            avail_u += math.hypot(nxt_xy[0] - cur_xy[0], nxt_xy[1] - cur_xy[1])
            cur_xy = nxt_xy
            if avail_u / self.units >= need_m:
                return True
            # 若下一航点本身需要停靠/急弯/终结，则不跨过它借空间
            brain_route = getattr(getattr(self, 'brain', None), 'route', None)
            wp_nxt = brain_route[k + 1] if (brain_route is not None and k + 1 < len(brain_route)) else None
            if wp_nxt is not None and (wp_nxt.must_reach or wp_nxt.final):
                break
            elif wp_nxt is None and (nxt.get('must_reach') or k + 1 == len(self.route) - 1):
                break
            if k + 2 < len(self.route):
                nxt2 = self.route[k + 2]
                v1 = (nxt_xy[0] - float(self.route[k]['x']), nxt_xy[1] - float(self.route[k]['y']))
                v2 = (float(nxt2['x']) - nxt_xy[0], float(nxt2['y']) - nxt_xy[1])
                l1, l2 = math.hypot(*v1), math.hypot(*v2)
                if l1 > 1e-3 and l2 > 1e-3:
                    cos_v = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
                    if math.degrees(math.acos(cos_v)) > 45.0:
                        break
        return avail_u / self.units >= need_m

    def _ordinary_smooth_requested(self, index):
        if (not self._continuous_turn or getattr(self.task, '_patrol_recorded_path', False)
                or index >= len(self.route) or index in self.task._patrol_altitude_done):
            return False
        entry = self.route[index]
        if entry.get('_actions_version') != 1:
            return bool(entry.get('altitude_seconds')) and entry.get('altitude_mode') == 'smooth'
        settled = (set(getattr(self.task, '_patrol_action_done', ()))
                   | set(getattr(self.task, '_patrol_retry_action_suppress', ())))
        return any(a['kind'] in ('ascend', 'descend') and a.get('mode') == 'smooth' and a['id'] not in settled
                   for a in entry.get('actions', ()))

    def _action(self):
        index = self.brain.cursor
        offset = len(self.report.get('altitude_actions', ()))
        entry = self.route[index] if index < len(self.route) else None
        planned_sec = float(entry.get('altitude_seconds', 0.) or 0.) if entry is not None else 0.0
        fallback = getattr(self, '_vertical_fallback', None)
        fb_reason = fallback[1] if (fallback and fallback[0] == index) else None
        # 1) 急弯延迟边飞边调：若仅因转弯角度未通过直行门（not_straight）而未能在入圈前平滑升降，
        #    且下一航段具备足够空间，则跳过原地抬升，先转向对准下一段并在稳定前飞后补发边飞边调。
        corner_deferred = False
        temp_suppressed_action_id = None
        converted_smooth_from = None
        saved_entry_sec = None
        saved_action_secs = []
        if (entry is not None and self._continuous_turn
                and entry.get('altitude_mode') == 'smooth'
                and fb_reason not in ('flight_guard', 'watchdog_denied', 'hold_not_owned')
                and self._deferred_takeoff_climb is None
                and self._stationary_reason(index) is None
                and (entry.get('_actions_version') != 1 or entry.get('_single_vertical_action'))):
            st_now = self.est.state(self.clock.perf_counter())
            defer_sec = self._trim_smooth_seconds(index, planned_sec, st_now.position)
            if abs(defer_sec) < 0.25:
                corner_deferred = True
                self.task._patrol_altitude_done.add(index)
                temp_suppressed_action_id = entry.get('_single_vertical_action')
                self._event(dict(event='aa_smooth_altitude_skipped', at=self.clock.perf_counter(), cursor=index,
                                 reason='terrain_closed_loop_skip'))
                self._publish_deferred_passes(self.clock.perf_counter())
                self._sdiag('corner_smooth_skipped_by_terrain', cursor=index,
                            extra=dict(planned_seconds=planned_sec, trimmed_seconds=defer_sec))
            elif self._ordinary_smooth_requested(index) or self._corner_smooth_room(index, defer_sec):
                self._halt()
                self._deferred_takeoff_climb = {
                    'index': index,
                    'target_cursor': index + 1,
                    'route_id': self.auto_report.get('route_id') if isinstance(self.auto_report, dict) else None,
                    'action_id': entry.get('_single_vertical_action'),
                    'seconds': float(defer_sec),
                    'corner': True,
                }
                self.task.log_info(
                    f"航点 {index} 急弯转向，先对准下一航段，起步稳定前飞后延迟边飞边调 {defer_sec:+.2f}s",
                    notify=False,
                )
                self._sdiag('corner_smooth_deferred', cursor=index,
                            extra=dict(planned_seconds=planned_sec, deferred_seconds=defer_sec,
                                       fallback_reason=fb_reason))
                # 只完成该航点的转段；辅助键账本留到下段实际持有并确认松键。
                now = self.clock.perf_counter()
                self.brain.on_action_done(now)
                self._stage = None
                self._resume()
                self._begin_altitude_resume_diagnostics(index)
                self._note_altitude_resume(now, 'waiting_post_action_frame')
                return
        if not corner_deferred and self._ordinary_smooth_requested(index):
            # 明确指定边飞边调的普通动作没有合格航段，不用原地动作冒充完成。
            if planned_sec:
                st_now = self.est.state(self.clock.perf_counter())
                self._queue_vertical(dict(cursor=index, proof=None, seconds=planned_sec, epoch=self.act.stats['holds'],
                    max_seconds=self.flight.MAX_ROUTE_VERTICAL_HOLD_SECONDS), st_now)
                self._vertical_failure(fb_reason or 'point_not_eligible')
            self._vertical_interrupted = True
            self.flight.release_all()
            raise SmoothAltitudeInterrupted('当前航点的复合动作不能安全边飞边调；未派发，不改成原地升降')
        # 2) 到点前已决定停车的兼容动作，按实测垂速与死区等效折算秒数，
        #    避免用边飞边调秒数（6.21 m/s）直接原地拉升（8.74 m/s）导致实际高度大幅超调。
        if not corner_deferred and entry is not None and index not in self.task._patrol_altitude_done:
            if entry.get('_actions_version') == 1:
                done_ids = getattr(self.task, '_patrol_action_done', ())
                unk_ids = getattr(self.task, '_patrol_action_unknown', ())
                sup_ids = getattr(self.task, '_patrol_retry_action_suppress', ())
                for act in entry.get('actions', ()):
                    aid = act.get('id')
                    kind = act.get('kind')
                    if kind not in ('ascend', 'descend') or aid in done_ids or aid in unk_ids or aid in sup_ids:
                        continue
                    raw_s = float(act.get('seconds', 0.) or 0.)
                    signed_s = raw_s if kind == 'ascend' else -raw_s
                    if act.get('mode') == 'smooth' and effective_altitude_mode(signed_s, act.get('mode')) == 'smooth':
                        eq_stop = round(vertical_seconds_for_delta(vertical_delta_m(signed_s, 'smooth'), 'stop'), 2)
                        if abs(eq_stop) >= 0.1:
                            saved_action_secs.append((act, act['seconds']))
                            act['seconds'] = abs(eq_stop)
                            converted_smooth_from = signed_s
            elif (planned_sec != 0.0
                  and entry.get('altitude_mode') == 'smooth'
                  and effective_altitude_mode(planned_sec, entry.get('altitude_mode')) == 'smooth'):
                eq_stop = round(vertical_seconds_for_delta(vertical_delta_m(planned_sec, 'smooth'), 'stop'), 2)
                if abs(eq_stop) >= 0.1:
                    saved_entry_sec = entry['altitude_seconds']
                    entry['altitude_seconds'] = eq_stop
                    converted_smooth_from = planned_sec
        if planned_sec != 0.0 and not corner_deferred:
            self._sdiag('stop_alt_start', cursor=index,
                        extra=dict(planned_seconds=planned_sec,
                                   converted_stop_seconds=(entry.get('altitude_seconds') if saved_entry_sec is not None else None)))
        if temp_suppressed_action_id:
            done_set = getattr(self.task, '_patrol_action_done', None)
            if done_set is None:
                self.task._patrol_action_done = done_set = set()
            done_set.add(temp_suppressed_action_id)
        try:
            return super()._action()
        finally:
            if temp_suppressed_action_id and self._deferred_takeoff_climb is not None:
                getattr(self.task, '_patrol_action_done', set()).discard(temp_suppressed_action_id)
            if saved_entry_sec is not None and entry is not None:
                entry['altitude_seconds'] = saved_entry_sec
            for act, orig_s in saved_action_secs:
                act['seconds'] = orig_s
            fallback = getattr(self, '_vertical_fallback', None)
            stopped_records = self.report.get('altitude_actions', ())[offset:]
            if stopped_records:
                last_r = stopped_records[-1]
                self._sdiag('stop_alt_done', cursor=index,
                            extra=dict(status=last_r.get('status'),
                                       altitude_seconds=last_r.get('altitude_seconds'),
                                       actual_hold_seconds=last_r.get('actual_hold_seconds'),
                                       converted_from_smooth_seconds=converted_smooth_from))
            for record in stopped_records:
                record['mode'] = 'stopped'
                if converted_smooth_from is not None:
                    record['converted_from_smooth_seconds'] = converted_smooth_from
                receipt = record.get('hold_receipt') or {}
                if self._terrain_alt is not None and record.get('status') == 'completed':
                    sec_val = float(record.get('altitude_seconds', 0.) or 0.)
                    held_val = float(record.get('actual_hold_seconds') or receipt.get('held_seconds') or abs(sec_val))
                    if sec_val and held_val > 0:
                        sign = 1.0 if sec_val > 0 else -1.0
                        xy = (float(record.get('x', 0.)), float(record.get('y', 0.)))
                        self._terrain_alt.on_stationary_vertical(sign * held_val, xy)
                        self.auto_report['terrain_altitude_loop'] = self._terrain_alt.summary()
                record['actual_mode'] = ('stopped' if record['status'] == 'completed'
                                         or receipt.get('pressed_at') is not None else None)
                mode = self.route[index].get('altitude_mode')
                record['altitude_mode'] = mode
                record['requested_altitude_mode'] = mode or 'auto'
                if getattr(self,'experiment_selection',{}).get('ordinary_altitude') == 'stopped':
                    record['admission_version'] = 'ordinary-auto-stopped-altitude-v66'
                record.setdefault('requested_mode', effective_altitude_mode(self.route[index]['altitude_seconds'], mode))
                record['smooth_max_seconds'] = getattr(self.flight, 'MAX_ROUTE_VERTICAL_HOLD_SECONDS',
                                                       getattr(self.flight, 'MAX_VERTICAL_HOLD_SECONDS', None))
                if not self._continuous_turn:
                    reason = 'legacy_turn'
                elif mode == 'stop':
                    reason = 'smooth_disabled'
                else:
                    reason = fallback[1] if fallback and fallback[0] == index else 'point_not_eligible'
                    record['fallback_reason'] = reason
                record['mode_reason'] = self._ALTITUDE_MODE_REASONS[reason]
            if self._terrain_alt is not None and index < len(self.route) and self.route[index].get('ground_arrival'):
                st_cur = self.est.state(self.clock.perf_counter())
                self._terrain_alt.reset_at_ground(st_cur.position, reason='ground_arrival_reset')
                self.auto_report['terrain_altitude_loop'] = self._terrain_alt.summary()
            if isinstance(self.brain, AABrain) and self.brain.phase == 'align' and self.brain._post_altitude is not None and self.brain.cursor != index:
                self._begin_altitude_resume_diagnostics(index)
                self._note_altitude_resume(self.clock.perf_counter(), 'waiting_post_action_frame')

    def _unstick_ready(self, now, st, cmd):
        recovery = getattr(self, '_unstick', None)
        if recovery is None or recovery['started'] is None:
            return False
        start = recovery['started']
        if (self.brain.phase not in ('pivot', CRUISE) or self.brain.cursor != recovery['cursor']
                or recovery['epoch'] != self.act.stats['holds'] or not st.holding or not self.act.holding
                or now-start > self.STUCK_HOLD_S or self.brain._recovery_deadline is not None
                or self._blind is not None or self._vertical is not None
                or not cmd.hold or cmd.continue_only or cmd.brake or cmd.request):
            self._unstick = None
            return False
        # 整个起步窗（最多2秒）先查真实位移。冷却中、即使刚重按过也不能忽略已走动的证据。
        fixes = [f for f in self.est.recent_fixes if start < f['captured_at'] <= now]
        if not fixes:
            return False
        if any(f['source'] != 'sift' or f.get('reset') for f in fixes):
            self._unstick = None
            return False
        # 固定首次实测原点；离开静止抖动圈立即永久撤销，不等传统2米卡住阈值。
        origin = recovery.setdefault('origin', fixes[0]['position'])
        if any(math.dist(f['position'], origin) > .5*self.units for f in fixes):
            self._unstick = None
            return False
        if (cmd.yaw_pixels or recovery['attempts'] >= 2 or now-start < .5
                or recovery['last'] is not None and now-recovery['last'] < .5
                or not self._current_arrow(now, st) or self.brain._raw_heading(now, st) is None
                or self._world_airborne() is None or self.brain._lost(now, st)):
            return False
        since = max(start, recovery['last'] or start, now-.65)
        fixes = [f for f in fixes if f['captured_at'] > since]
        if not fixes or fixes[-1]['captured_at'] != st.last_fix_at or now-st.last_fix_at > .3:
            return False
        span = fixes[-1]['captured_at']-fixes[0]['captured_at']
        return (.25 <= span and self.speed*st.speed_gain*span >= 2.*self.units
                and self._envelope(st) == 'ok')

    def _repress_after_altitude(self, now, st, cmd):
        if not self._unstick_ready(now, st, cmd):
            return False
        recovery = self._unstick
        until = recovery['started'] + self.STUCK_HOLD_S
        if self.brain.phase == 'pivot' and self.brain._alignment_deadline is not None:
            until = min(until, self.brain._alignment_deadline)
        wall = self.clock.monotonic()+min(.1, until-self.clock.perf_counter())
        def guard():
            t = self.clock.perf_counter()
            return (self._current_arrow(t, st) and t-st.last_fix_at <= .3
                    and self._world_airborne() is not None and self.act.strict()
                    and self.task._wasd_context == self._context and self._unstick is recovery)
        recovery['attempts'] += 1
        if not self.flight.repress_owned_forward(guard=guard, deadline=wall):
            self._unstick = None
            self.act.release()
            raise NavigationError('升降后前进复按未获确认；已停键，不补发')
        stamp = self.clock.perf_counter()
        recovery['last'] = stamp
        self.act.stats['holds'] += 1
        recovery['epoch'] = self.act.stats['holds']
        if self._altitude_resume == self.brain.cursor and self.act.holding:
            self._altitude_resume_diagnostics.update(forward_at=stamp, forward_epoch=recovery['epoch'])
        self._event(dict(event='aa_post_altitude_W_repressed', at=stamp, cursor=self.brain.cursor,
                         attempt=recovery['attempts'], fix_at=st.last_fix_at))
        return True

    def _vertical_path_block(self, now, st, until, *, cmd=None, need_room=True):
        if now >= until:
            return 'evidence_deadline'
        if self._envelope(st) != 'ok':
            return 'vertical_envelope'
        if self._recovery_envelope(st, cmd or Command(hold=True, continue_only=True)) != 'ok':
            return 'vertical_turn_envelope'
        # 原速度上界、硬航点和刹停余量不变。长升降可在这次许可过期前被看门狗截断，
        # 所以只为实际获准继续运动的时间留空间，不为尚未取证的剩余秒数预留整腿。
        if need_room and not self._room(st, self.brain.cursor, until - now):
            return 'vertical_stopping_room'
        if self._stuck(now, st):
            return 'vertical_stuck'
        return None

    def _vertical_coord(self):
        coord = getattr(self, '_vcoord', None)
        if coord is None:
            from .vertical_coordinator import MobileVerticalCoordinator
            coord = self._vcoord = MobileVerticalCoordinator(self)
        return coord

    def _deferred_brake_deadline(self, st, target_cursor):
        return self._vertical_coord().brake_deadline(st, target_cursor)

    def _past_deferred_brake_boundary(self, actual, st, target_cursor):
        return self._vertical_coord().past_brake_boundary(actual, st, target_cursor)

    def _safety(self, now, st, cmd):
        coord = self._vertical_coord()
        stationary = coord.check_deferred_safety(now, st, cmd)
        if stationary is not None:
            return stationary
        if cmd.reason == 'rejoin_fresh_start' and self._envelope(st) != 'ok':
            self.act.release()
            raise NavigationError('接回起步未通过原安全包络，保持原游标停止')
        if cmd.reason == 'vertical_arrow_pause':
            return cmd  # 准入已查过净空；不能用拒绝帧改写源证据墙。
        if coord.admit_and_check_active_safety(now, st, cmd):
            return cmd
        safe = super()._safety(now, st, cmd)
        if safe is not cmd and self._deferred_takeoff_climb is not None and coord.recovery_enabled():
            # 基础包络/卡住保护也可能在本拍改成刹车、重锚或跳过。
            stationary = coord.check_deferred_safety(now, st, safe)
            if stationary is not None:
                return stationary
        return safe

    def _actuate(self, now, st, cmd):
        if getattr(self,'_rejoin_ready',None) is not None:
            from .aa_rejoin import source_token
            ready = self._rejoin_ready
            base = self._rejoin_base
            actual = self.clock.perf_counter()
            if (actual >= ready['until'] or not self._current_arrow(actual,st)
                    or base is None or base.token != source_token(self) or actual >= base.expires
                    or base.stamp <= ready['after']
                    or self._control_frame_stamp <= ready['after'] or self._world_airborne() is None):
                self.act.release()
                if actual >= ready['until']:
                    raise NavigationError('接回起步已到原截止，不补按')
                return
        if cmd.reason == 'vertical_arrow_pause':
            action = self._vertical
            if self.clock.monotonic() >= action['pause'][1]:
                self._vertical_failure('arrow_pause_deadline')
            if not self._vertical_screen_guard():
                self._vertical_failure('flight_guard')
            if (not self.act.holding or self.act.cancelled() or self.act.stats['holds'] != action['epoch']
                    or self.brain.cursor != action['pause'][2]):
                self._vertical_failure('hold_not_owned')
            return  # 此帧没有任何续期、鼠移、补按或队列派发。
        if cmd.reason == 'shape_arrow_pause':
            active = self._shape_pause
            if (not active or not cmd.hold or not cmd.continue_only or cmd.yaw_pixels or cmd.brake or cmd.request
                    or self.clock.perf_counter() >= active[2] or self.brain.cursor != active[0]
                    or not self.act.holding or self.act.stats['holds'] != active[1] or self.act.cancelled()
                    or self._world_airborne() is None):
                self._release(now,'shape_pause_evidence_lost')
            return  # 真正的空操作；continue_only 的常规路径会续 W 心跳，本帧不能经过。
        # 停车升降后首次起步：仅在非空中或定位也丢失时阻止起步；黄色路面遮挡箭头但 SIFT 正常时允许直接起步由位移测向接管。
        if (getattr(self, '_altitude_resume', None) == self.brain.cursor and cmd.hold and not self.act.holding
                and not cmd.continue_only and (self._world_airborne() is None
                                               or (not self._current_arrow(self.clock.perf_counter(), st)
                                                   and self.brain._lost(self.clock.perf_counter(), st)))):
            cmd.hold = False
        if getattr(self, '_vertical', None) or getattr(self, '_vertical_queue', None):
            if not cmd.hold or not cmd.continue_only or cmd.brake or cmd.request:
                self._vertical_failure('navigation_interrupted')
            actual = self.clock.perf_counter()
            if self._vertical and actual >= self._vertical['evidence_until']:
                self._vertical_failure('evidence_deadline')
            reason = self._live_vertical_evidence(actual, st, age=4.)
            if reason == 'current_arrow_missing' and self._vertical and actual < self._vertical['evidence_until']:
                cmd.yaw_pixels = 0
            elif reason:
                self._vertical_failure(reason)
        # 仅续期已经持有且本tick仍决定持有的W；新起步仍先转镜头再按W。
        if self._repress_after_altitude(self.clock.perf_counter(), st, cmd):
            return  # 原有巡航/卡住计时不重置，本 tick 没有第二次 W 命令。
        if self._before_yaw and cmd.hold and not cmd.brake and self.act.holding:
            before = self.act.stats['refreshes']
            if cmd.continue_only:
                self.act.hold(self.clock.perf_counter(), allow_start=False)
            else:
                self.act.hold(self.clock.perf_counter())
            if self.act.stats['refreshes'] != before:
                self._event(dict(event='aa_renew_before_yaw', at=self.clock.perf_counter(),
                                 cursor=self.brain.cursor, input=self.act.heartbeat_snapshot()))
        if (getattr(self, '_vertical', None) or getattr(self, '_vertical_queue', None)) and (
                not cmd.hold or not cmd.continue_only or cmd.brake or cmd.request
                or not self._tick_frame_fresh(self.clock.perf_counter())
                or not self.act.holding or not self._vertical_screen_guard()):
            self._vertical_failure('navigation_interrupted')
            return
        if getattr(self, '_blind', None) is not None:
            if not cmd.hold or cmd.brake or cmd.request:
                self._blind = None
            elif (self.clock.perf_counter() >= self._blind['until']
                  or not self.act.holding or self._world_airborne() is None
                  or self.act.stats['holds'] != self._blind['forward_epoch']):
                self._blind = None
                self._release(now, 'blind_input_evidence_lost')
                return
        if getattr(self, '_vertical_queue', None) and self._vertical is None:
            self._start_vertical(now, st, cmd)
        super()._actuate(now, st, cmd)
        if cmd.reason == 'rejoin_fresh_start' and self.act.holding:
            self._rejoin_ready = None
        # 1) w0 起点/弯道后延迟平滑升降：等稳定前飞且航向已对准目标（偏差 ≤ 18°、无大转向指令）再启动，
        #    避免刚从 pivot 切入 cruise 尚未摆正时立即触发 align 松开 W 导致退化原地抬升
        cruise_aligned = (
            st.arrow_heading is not None
            and self.brain.target is not None
            and abs(getattr(cmd, 'yaw_pixels', 0) or 0) <= 120
            and abs(angle_diff(
                st.arrow_heading,
                bearing(self.brain.target.xy[0] - st.position[0], self.brain.target.xy[1] - st.position[1]),
            )) <= 18.0
        )
        coord = self._vertical_coord()
        if not coord.try_dispatch_deferred(now, st, cmd, cruise_aligned=cruise_aligned):
            coord.try_dispatch_terrain_boost(now, st, cmd, cruise_aligned=cruise_aligned)
        # 3) v77 纯水平巡航快速扫描切人脉冲（升降期间自动挂起，不打断边飞边调）
        sp = getattr(self, '_scan_pulse', None)
        if sp is not None and sp.enabled:
            v_active = bool(self._vertical is not None or self._vertical_queue)
            h_cruise = bool(
                self.act.holding and cmd.hold and not cmd.brake and not cmd.request
                and self.brain.phase == CRUISE and self.brain._reconfirm is None
                and self._deferred_takeoff_climb is None
            )
            sw_key = sp.maybe_pulse(now, is_horizontal_cruise=h_cruise, vertical_active=v_active)
            if sw_key is not None:
                prev_pulses = self.auto_report.get('scan_pulse', {}).get('pulses') if isinstance(self.auto_report.get('scan_pulse'), dict) else None
                sp_sum = sp.summary()
                if isinstance(prev_pulses, list):
                    sp_sum['pulses'] = prev_pulses
                self.auto_report['scan_pulse'] = sp_sum
                # 记录切人脉冲时刻的真实 3D 球面地面切圆半径（扣 5m 定位误差余量），供地图「55m 原生底带 + 切人大圆」实测并集显示
                pulse_r_m = 78.0
                if self._terrain_alt is not None and self._terrain_alt.enabled and self._terrain_alt.est_z is not None:
                    gz_p = self._terrain_alt.ground_z(st.position)
                    if gz_p is not None:
                        agl_p = max(0.0, float(self._terrain_alt.est_z) - float(gz_p))
                        pulse_r_m = max(55.0, min(93.0, round(effective_sphere_ground_radius(agl_p) - 5.0, 1)))
                pulse_rec = dict(
                    x=round(float(st.position[0]), 1),
                    y=round(float(st.position[1]), 1),
                    radius_units=round(pulse_r_m * float(self.units), 2),
                    radius_m=pulse_r_m,
                )
                self.auto_report['scan_pulse'].setdefault('pulses', []).append(pulse_rec)
                live_pulses = getattr(self.task, '_patrol_live_pulses', None)
                if not isinstance(live_pulses, list):
                    live_pulses = []
                    setattr(self.task, '_patrol_live_pulses', live_pulses)
                live_pulses.append(pulse_rec)
                if len(live_pulses) > 600:
                    del live_pulses[:-600]
                self._event(dict(event='v77_scan_pulse', at=now, cursor=self.brain.cursor, key=sw_key, radius_m=pulse_r_m))
                # 超级诊断开启时，自动在 +0.35s(光圈扩散) / +1.10s(光圈散开+3D浮标XXm) / +2.20s(稳定) 自动留帧，无需人工截图
                if getattr(self.task, '_super_diagnostic_enabled', lambda: False)():
                    q = getattr(self, '_sdiag_pulse_queue', None)
                    if q is None:
                        q = self._sdiag_pulse_queue = []
                    q.extend([
                        (now + 0.35, 'pulse_ripple_035s', sw_key, self.brain.cursor),
                        (now + 1.10, 'pulse_clear_110s', sw_key, self.brain.cursor),
                        (now + 2.20, 'pulse_stable_220s', sw_key, self.brain.cursor),
                    ])
            # 消费到点的切人后自动抓拍队列（直接复用现有 WGC 帧，不阻塞）
            q = getattr(self, '_sdiag_pulse_queue', None)
            while q and now >= q[0][0]:
                _, ptag, pkey, pcur = q.pop(0)
                self._sdiag(ptag, cursor=pcur, st=st, extra=dict(key=pkey))
            # 每 0.5s 实时计算 100m 球面地面切圆半径（<0.02ms，零卡顿）并同步到地图实测覆盖带
            if self._terrain_alt is not None and self._terrain_alt.enabled and self._terrain_alt.est_z is not None:
                if now - getattr(self, '_last_live_radius_at', -1e9) >= 0.5:
                    self._last_live_radius_at = now
                    gz = self._terrain_alt.ground_z(st.position)
                    if gz is not None:
                        agl = max(0.0, float(self._terrain_alt.est_z) - float(gz))
                        live_r_m = round(effective_sphere_ground_radius(agl), 1)
                        self.auto_report['scan_pulse']['live_agl_m'] = round(agl, 1)
                        self.auto_report['scan_pulse']['live_scan_radius_m'] = live_r_m
        # 4) v77 实验性安全直线 Shift 冲刺（6.0s 冷却；1/2/3 始终优先，独立异步触发且与切人瞬间错开 0.25s，绝不卡 1/2/3）
        if getattr(self, '_sprint_enabled', False):
            v_active_s = bool(self._vertical is not None or self._vertical_queue)
            h_cruise_s = bool(
                self.act.holding and cmd.hold and not cmd.brake and not cmd.request
                and self.brain.phase == CRUISE and self.brain._reconfirm is None
            )
            if (h_cruise_s and not v_active_s and self._deferred_takeoff_climb is None
                    and (now - self._sprint_last_at) >= self._sprint_cd_s):
                pulse_ok = True
                if sp is not None and sp.enabled:
                    since_sw = now - sp.last_switch_at
                    if since_sw < 0.25 or (sp.interval_s - since_sw) < 0.25 or getattr(sp, '_pending_after_vertical', False):
                        pulse_ok = False
                if pulse_ok:
                    wp_tgt = getattr(self.brain, 'target', None)
                    tgt_xy = getattr(wp_tgt, 'xy', None)
                    if tgt_xy is not None and st.position is not None and st.heading is not None:
                        dx = float(tgt_xy[0]) - float(st.position[0])
                        dy = float(tgt_xy[1]) - float(st.position[1])
                        dist_m = math.hypot(dx, dy) / max(1e-6, float(self.units))
                        if dist_m >= 55.0:
                            desired_deg = math.degrees(math.atan2(dy, dx))
                            herr = abs(((desired_deg - float(st.heading) + 180.0) % 360.0) - 180.0)
                            if herr <= 12.0:
                                if self._sprint_tap('shift'):
                                    self._sprint_last_at = now
                                    self._sprint_count += 1
                                    self.auto_report['sprint'] = dict(
                                        enabled=True, cd_s=self._sprint_cd_s, count=self._sprint_count
                                    )
                                    self._event(dict(
                                        event='v77_sprint_shift', at=now, cursor=self.brain.cursor,
                                        dist_m=round(dist_m, 1), herr_deg=round(herr, 1),
                                    ))

    def _release(self, now, reason):
        if getattr(self, '_vertical', None) or getattr(self, '_vertical_queue', None):
            self._vertical_failure(reason)
        if (reason == 'frame_miss' and self._deferred_takeoff_climb is not None
                and self._vertical_coord().recovery_enabled()
                and self.brain.phase in (ALIGN, 'pivot', CRUISE)):
            super()._release(now, reason)
            released = self.clock.perf_counter()
            self._vertical_coord().begin_stopped_recovery(released, self.est.state(released), reason)
            return
        if self._ordinary_rejoin_enabled() and reason in ('frame_miss','guard_stale','aa_renewal_stale'):
            self._request_stopped_rejoin(now,reason)
        return super()._release(now, reason)

    def _exit_brake(self):
        if self._deferred_takeoff_climb is not None and self.est is not None and self.act is not None:
            self._queue_deferred_climb(self.est.state(self.clock.perf_counter()))
        if getattr(self, '_vertical', None) or getattr(self, '_vertical_queue', None):
            self._abort_vertical('route_exit')
            return
        if not getattr(self, '_vertical_interrupted', False):
            return super()._exit_brake()

    def _guard_check(self, now):
        super()._guard_check(now)
        if (self._continuous_turn and isinstance(self.brain, AABrain) and self.brain.phase in ('align', 'pivot', 'cruise')
                and self.brain._reconfirm is None
                and self.act.holding and self.guard.fresh_positive()):
            # 使用同一段连续W的原箭头/SIFT位移证据，保持既有校正资格与冷却不变。
            self.est.sync_camera_course(self.clock.perf_counter())
        if not self._before_yaw or not self.act.holding or self.guard.fresh_positive():
            return
        sp = getattr(self, '_scan_pulse', None)
        if sp is not None and sp.in_hud_debounce(now):
            return
        # 慢线程短暂正判不能延后真实输入截止。沿用原0.9s软释放间隔。
        heartbeat = self.act.heartbeat_snapshot()
        age = heartbeat.get('heartbeat_age')
        if age is not None and age >= self.GUARD_STALE_RELEASE:
            self._release(self.clock.perf_counter(), 'aa_renewal_stale')

    def _make_recorder(self):
        if not self._async_report:
            return super()._make_recorder()
        out = getattr(self.task, '_first_out', None)
        if out is None and self._recorder_factory is None and not hasattr(self.task, '_patrol_store'):
            return None  # 无存储的纯内存 Mock；绝不回退 task 的同步写盘。
        if out is None:
            raise NavigationError('推荐导航报告输出目录未就绪')
        route = re.sub(r'[^0-9A-Za-z_-]+', '_', self.auto_report['route_id'])[:40] or 'route'
        diag_images = bool(
            getattr(self.task, 'config', {}).get('诊断模式', False)
            or getattr(self.task, 'config', {}).get('超级诊断模式', False)
        )
        recorder = (self._recorder_factory() if self._recorder_factory is not None else
                    AARecorder(out / 'autopilot' / f'route_{route}_{len(self.report["autopilot_routes"])}',
                               image_cap=600 if diag_images else 0))
        if not isinstance(recorder, AARecorder):
            raise NavigationError('推荐导航需要可靠报告 Recorder，未启动巡航')
        try:
            self.writer = AAReportWriter(recorder, IOContext.capture(self.task, self.auto_report['route_id']))
        except Exception:
            recorder.close()
            raise
        self.task._aa_report_runner = self
        self.auto_report['aa_report_identity'] = self.writer.context.identity(0)
        return recorder

    def _resume(self, *, grace=AutopilotPatrolRunner.STARTUP_GRACE):
        self._check_experiments()
        if self._shadow is not None:
            if not self._shadow.resume():
                self.auto_report['aa_shadow'] = dict(status='owner_unavailable',
                    reason='worker_resume_unconfirmed', selections=dict(self.experiment_selection))
                raise NavigationError('推荐导航影子线程尚未恢复，未恢复巡航')
            with self._shadow_lock:
                self._shadow_accepting = True
        if not self._async_report:
            return super()._resume(grace=grace)
        self._receive_io()
        if self._aa_io_failure:
            raise NavigationError(f'推荐导航报告写入未确认：{self._aa_io_failure}')
        if self.writer is not None:
            self.writer.resume()
            self.auto_report['aa_report_identity'] = self.writer.context.identity(self.writer.epoch)
        self._freezer = ReportFreezer()
        self._visit_path = []
        self._visit_uncertainty, self._visit_flushed_at = 0., None
        self._aa_quiesced = False
        super()._resume(grace=grace)

    def _receive_io(self):
        if self.writer is None:
            return
        for row in self.writer.take_events():
            # 即使旧线程迟到也不能污染下一轮或下一 epoch 的报告。
            identity = row['identity']
            if (self.task._first_report is not self.report or
                    identity != self.writer.context.identity(self.writer.epoch)):
                self.auto_report['aa_stale_results'] = self.auto_report.get('aa_stale_results', 0) + 1
                continue
            if not row['ok']:
                self._aa_io_failure = row['error']
                self.auto_report['aa_io_error'] = row['error']
            if row.get('visited'):
                self.report['confirmed_visits'] = sorted(set(self.report.get('confirmed_visits', ())) |
                                                        set(row['visited']))
            self._event(row)
        self.auto_report['aa_summary_coalesced'] = self.writer.coalesced

    def _publish(self, now, st, *, force=False):
        if not self._async_report:
            return super()._publish(now, st, force=force)
        task = self.task
        task._special_pose, task._special_pose_error = st.position, st.position_sigma
        task._special_pose_verified = False
        self.controller.heading = st.camera_yaw
        self._receive_io()
        if not force and self._aa_io_failure:
            raise NavigationError(f'推荐导航报告写入失败：{self._aa_io_failure}')
        if not force and now - self._last_publish_at < self.PUBLISH_INTERVAL:
            return
        gate = self.writer.gate if self.writer is not None else None
        if gate is not None and not gate.acquire(blocking=False):
            if force:
                raise NavigationError('推荐导航最终发布准入锁未释放，尾段未确认')
            return
        lock = self.pipeline.report_lock if self.pipeline is not None else None
        locked = False
        try:
            if self.writer is not None and self.writer.sealed and not force:
                return
            if lock is not None:
                locked = lock.acquire(blocking=False)
                if not locked:
                    if force:
                        raise NavigationError('推荐导航最终报告锁未释放，未确认尾段')
                    return
            self._last_publish_at = now
            wp = self.brain.target
            self.report.update(route_cursor=self.cursor, pulse_count=self.counter,
                current_target=self.route[self.cursor] if self.cursor < len(self.route) else None)
            stage = PHASES.get(self.brain.phase, self.brain.phase)
            if stage != self._stage:
                self._stage = stage
                # 不调用带日志磁盘 handler 的 _first_stage；保留内存及轻 UI。
                text = f'{self.scheme_label}：{stage}（航点 {min(self.cursor + 1, len(self.route))}/{len(self.route)}）'
                self.report['stage'] = text
                task.info_set('WASD', text)
            position = Point(*st.position)
            from skibo.live_trajectory import runner_metadata
            trajectory = self.report.setdefault('trajectory', [])
            trajectory.append(dict(kind='estimated', x=position.x, y=position.y,
                timestamp=time.time(), capture_timestamp=now, uncertainty_world=st.position_sigma,
                segment_id=getattr(task, '_patrol_segment_id', 0), label=f'autopilot:{self.cursor}',
                seq=len(trajectory) + 1, **runner_metadata(self, now, st)))
            self._visit_path.append(position)
            self._visit_uncertainty = max(self._visit_uncertainty, st.position_sigma)
            if self._visit_flushed_at is None:
                self._visit_flushed_at = now
            if force or now - self._visit_flushed_at >= self.VISIT_FLUSH_SECONDS:
                self._flush_visits(now, break_line=force)
            self._sync_report(st)
            if force or now - self._checkpoint_at >= .75:
                self.report['status'] = f'patrol running: autopilot:{self.cursor}'
                self.report['elapsed_seconds'] = now - getattr(task, '_patrol_started', self._started_at)
                self._checkpoint_at = now
                self._queue_checkpoint(now, stopped=force)
            if force:
                self._aa_final_published = True
        finally:
            if locked:
                lock.release()
            if gate is not None:
                gate.release()
        fresh = st.last_fix_at is not None and now - st.last_fix_at <= 1.5
        task.info_set('当前坐标', f'{st.position[0]:.1f}, {st.position[1]:.1f}')
        task.info_set('当前朝向', '未确认' if st.character_heading is None else f'{st.character_heading:.1f}°')
        task.info_set('镜头先验', f'{st.camera_yaw:.1f}°（{self.scheme_label} 估计）')
        task.info_set('当前航点', f'{min(self.cursor + 1, len(self.route)):02d}/{len(self.route):02d}'
                      + ('' if wp is None else f'（半径 {wp.radius / self.units:.0f}m）'))
        task.info_set('扫描进度', f'{min(self.cursor, len(self.route))}/{len(self.route)}')
        task.info_set('配准状态', '观测' if fresh else '推算')

    def _queue_checkpoint(self, now, *, stopped=False):
        if self.writer is None:
            return
        started = time.perf_counter()
        try:
            frozen = self._freezer.freeze(self.report, stopped=stopped)
        except FreezeBudgetExceeded as exc:
            self.auto_report['aa_freeze_deferred'] = self.auto_report.get('aa_freeze_deferred', 0) + 1
            self.auto_report['aa_freeze_last_error'] = str(exc)
            return
        finally:
            self._timing('aa_report_freeze', time.perf_counter() - started)
        self.writer.checkpoint(now, frozen, final=stopped)
        self.auto_report['aa_snapshot_at'] = now

    def _flush_visits(self, now=None, *, break_line=False):
        if not self._async_report:
            return super()._flush_visits(now, break_line=break_line)
        path = self._visit_path
        if len(path) >= 2 and self.writer is not None:
            ctx = self.writer.context
            row = dict(path=tuple(p.as_tuple() for p in path), uncertainty=self._visit_uncertainty,
                at=now, segment_id=getattr(self.task, '_patrol_segment_id', 0),
                evidence_id=f'{ctx.session}:aa:{ctx.route}:{self.writer.epoch}:autopilot_path:{self.cursor}')
            if not self.writer.path(row, final=break_line):
                self._aa_io_failure = '覆盖队列已满，尾段保留；未静默丢弃'
                self.auto_report['aa_io_error'] = self._aa_io_failure
                raise NavigationError(f'推荐导航{self._aa_io_failure}')
        self._visit_path = [] if break_line or not path else [path[-1]]
        self._visit_uncertainty = 0. if not self._visit_path else self._visit_uncertainty
        self._visit_flushed_at = now

    def _halt(self):
        if getattr(self, '_anchored_terrain', None) is not None:
            self._anchored_terrain = TerrainEvidence()
            self._anchored_frame = None
        if self._shadow is not None:
            self.act.release()
            self._pause_shadow()
        if not self._async_report:
            return super()._halt()
        # 与 A 相同的松键/quiesce/领取顺序，IO 屏障放在所有报告锁之外。
        self._endpoint_suspended = True
        self._invalidate_endpoint()
        self.act.release()
        now = self.clock.perf_counter()
        if self.est.heading.holding:
            self.est.on_hold(False, now)
        if not self.pipeline.quiesce():
            raise NavigationError('推荐导航后台识别线程未能及时暂停')
        self._collect()
        self._drain()
        with self.flight._lock:
            if self.flight._held_keys:
                raise NavigationError('推荐导航按键释放未确认')
        self._aa_quiesced = True
        self._flush_visits(now, break_line=True)
        if not self._report_barrier():
            raise NavigationError('推荐导航报告写入屏障未确认，未进入阻塞动作')
        if self._aa_io_failure:
            raise NavigationError(f'推荐导航报告写入失败：{self._aa_io_failure}')

    def _report_barrier(self, timeout=3.):
        if self.writer is None:
            return True
        drained = self.writer.drain(timeout)
        self._receive_io()
        self.auto_report['aa_io_pending'] = dict(paths=len(self.writer.paths),
            inflight=self.writer.inflight, failed=self.writer.failed_batch is not None,
            summary=self.writer.summary is not None)
        if drained:
            self._aa_io_failure = None
        if not drained:
            self.auto_report['aa_io_timeout'] = '报告写入屏障超时；保留 writer，禁止同步写入/下一轮'
        return drained

    def interrupt_reports(self, payload, timeout=3.):
        """watcher 只封住发布并排入中断；不取 report_lock，不读取当前 store。"""
        if self.writer is None:
            return True
        with self.writer.gate:
            if self._aa_closed:
                return True
            self.writer.sealed = True
            self.writer.interruption = dict(payload, tail_pending=True)
            self.writer._pump()
        # watcher 仅等候/缓存回执，不能从这里改 task confirmed_visits。
        return self.writer.drain(timeout)

    def assert_sync_reports(self):
        if self.writer is not None and (not self._aa_quiesced or not self.writer.idle or
                                        self.writer.failure or self.writer.failed_batch is not None):
            raise NavigationError('推荐导航报告单写屏障未确认，禁止同步 checkpoint/store 写入')
        self._receive_io()

    def finish_reports(self, timeout=3.):
        """超时保句柄，task 下一轮入口可重试清理；最终 summary 之前必须成功。"""
        if self._aa_closed:
            return True
        if not self._aa_quiesced:
            return False
        if self.writer is not None:
            if not self._report_barrier(timeout):
                if self._aa_retry_used or not self.writer.retry_failed():
                    return False
                self._aa_retry_used = True
                if not self._report_barrier(timeout):
                    return False
            if not self._aa_final_published and self.est is not None:
                self._publish(self.clock.perf_counter(), self.est.state(self.clock.perf_counter()), force=True)
                if not self._report_barrier(timeout):
                    return False
            with self.writer.gate:
                if not self.writer.idle or self.writer.failure:
                    return False
                if self.recorder.close(timeout) is False:
                    return False
                self._receive_io()
                self.auto_report['recorder'] = self.recorder.summary()
                self._aa_closed = True
        self._aa_closed = True
        if getattr(self.task, '_aa_report_runner', None) is self:
            self.task._aa_report_runner = None
        return True

    def _shutdown(self):
        original = sys.exc_info()[0] is not None
        try:
            return self._shutdown_reports()
        finally:
            if not self.finish_shadow() and not original and sys.exc_info()[0] is None:
                raise NavigationError('推荐导航影子线程关闭未确认；禁止下一轮')

    def _shutdown_reports(self):
        """先遵守 A 的退出刹车/松键顺序；IO 错误不覆盖原导航异常。"""
        if not self._async_report:
            return super()._shutdown()
        original = sys.exc_info()[0] is not None
        rep = self.auto_report
        self._endpoint_suspended = True
        self._invalidate_endpoint()
        try:
            try:
                self._exit_brake()
            except Exception as exc:
                rep['exit_brake_error'] = f'{type(exc).__name__}: {exc}'[:300]
            try:
                self.flight.release_all()
            except Exception as exc:
                rep['exit_release_error'] = f'{type(exc).__name__}: {exc}'[:300]
            try:
                interrupted = self._drain(strict=False)
                if interrupted:
                    rep['exit_interruption'] = interrupted[:300]
            except Exception as exc:
                rep['exit_drain_error'] = f'{type(exc).__name__}: {exc}'[:300]
            started_workers = []
            if self.pipeline is not None:
                started_workers.append('pipeline')
            # 先停止上游 pipeline，确保最后一个慢任务不会在停止之后才首次创建测距工作器
            self._aa_quiesced = self.pipeline is None or bool(self.pipeline.stop())
            rep['pipeline_stopped'] = self._aa_quiesced
            probe = getattr(self, '_world_range_probe', None)
            if probe is not None:
                started_workers.append('world_range')
                try:
                    rep['world_range_stopped'] = bool(probe.close())
                except Exception:
                    rep['world_range_stopped'] = False
            rep['started_workers'] = started_workers
            if not self._aa_quiesced:
                raise NavigationError('推荐导航后台线程未停止；不冻结最终报告')
            if probe is not None and rep.get('world_range_stopped') is not True:
                raise NavigationError('独立测距工作器未停止；不冻结最终报告')
            if None not in (self.pipeline, self.act, self.est, self.brain):
                now = self.clock.perf_counter()
                if self.est.heading.holding:
                    self.est.on_hold(False, now)
                self._sync_brain(now)
                self.est.advance(now)
                self._publish(now, self.est.state(now), force=True)
            if not self.finish_reports():
                raise NavigationError('推荐导航报告关闭未确认；保留句柄，禁止下一轮')
        except Exception as exc:
            rep['aa_cleanup_error'] = f'{type(exc).__name__}: {exc}'[:300]
            if not original:
                raise
        finally:
            rep.update(elapsed_seconds=self.clock.perf_counter() - self._started_at,
                passed=len(self.passed), reanchors=self._reanchors,
                pulses=self.counter - self.initial_counter, held_seconds=self._held_total)
            self.task._camera_navigation_active = False
            self.task._special_motion = None
        if self._aa_io_failure and not original:
            raise NavigationError(f'推荐导航报告写入失败：{self._aa_io_failure}')


def follow_aa_route(task, controller, learning, route, origin, error, *, start_counter):
    learning.reset()
    return AAPatrolRunner(task, controller, route, origin, error, start_counter=start_counter).run()
