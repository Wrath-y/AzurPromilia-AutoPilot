"""Web UI 后端 API。

职责：把引擎契约、任务配置元数据、ViewerData 记录链三件事暴露给前端。
原则：读真实数据，不做假造；模拟模式下不写盘。
"""
from __future__ import annotations

import io
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

from skibo.server.contract import COMMANDS, jsonable
from skibo.server.playback import (RECORDED_FOLLOW_MODE, RECORDED_FOLLOW_TTL, check_recorded_follow,
                                   recorded_follow_fingerprint, saved_recorded_follow_route)
from src.autopilot import (BACKGROUND_CONFIG_KEY, HUD_CONFIG_KEY, LEGACY_SCHEME_CONFIG_KEY,
                           MAP_EXPLORATION_CONFIG_KEY, MINIMAP_MASK_CONFIG_KEY, PIVOT_TAP_SCALE_CONFIG_KEY,
                           SCHEME_CONFIG_KEY, SCHEME_AA, SCHEME_DEFAULT, SCHEME_LEGACY, SCHEME_RESERVED,
                           SCHEME_LABELS, config_label)
from src import experiment_registry
from src.map.patrol_recovery import POLICY_KEY, Policy, policy_for
from src.perception.selection import (MODE_KEY as PERCEPTION_MODE_KEY, MODEL_KEY as PERCEPTION_MODEL_KEY,
                                      EXISTING as PERCEPTION_EXISTING, MODES as PERCEPTION_MODES,
                                      POLICY as PERCEPTION_POLICY, selection as perception_selection)

# ── 任务配置分类（与 Qt 版 page_task.py 一致）──────────────
PANIC_HOTKEY_KEY = '急停热键'

CATEGORIES = [
    ('base', '基础与模式', ['运行模式', '地图', '扫描方式', '校准策略', '截图后端']),
    ('camera', '镜头与起飞', ['巡航控制方式', '镜头导航方案', '镜头转向灵敏度(像素/度)', '镜头灵敏度在线标定', '镜头转向反向',
                              '镜头转向死区(度)', '镜头单次转向上限(像素)', '停键点按S刹车', '刹车点按时长(秒)',
                              '终点允许小地图确认', '镜头弧线过点', 'A大角快速转向', 'A跟随宽容恢复', 'B大角两阶段转向', 'B预测偏航恢复', 'B实测航迹镜头纠正', PIVOT_TAP_SCALE_CONFIG_KEY, '起飞方式',
                              'TP落地朝向覆盖']),
    ('cruise', '巡航与标定', ['飞行速度(单位)', '地面速度(单位)', '米↔单位换算', '大地图校准间隔(秒)',
                              '冲刺加速', '冲刺时长(秒)', '冲刺冷却(秒)',
                              '速度采样间隔(秒)', '饱食度采样间隔(秒)']),
    ('minimap', '小地图识别', ['小地图可信分数', '小地图警戒分数', '小地图watch融合权重',
                               '小地图低分连击上限', '小地图图标遮挡掩膜', '盲推额度倍率', '小地图朝向算法']),
    ('test', '测试与诊断', ['巡航测试按键时长(秒)', '失败截图调试', '诊断模式', '超级诊断模式', '识别框叠加显示', '快速扫描刷新', '快速扫描间隔(秒)', '快速扫描角色键']),
    ('safety', '安全', ['急停热键', POLICY_KEY]),
    ('output', '输出与航线', ['输出坐标清单', '输出标注图', '巡航航线']),
]

# 图层定义（与 reviewer/helpers.py 的 LAYERS 对齐）
LAYERS = [
    ('diagnostics', 'TP 缓存 / 定位误差', '#ffffff', False, 'solid'),
    ('bounds', '地图边界 / 禁区', '#f59e0b', True, 'solid'),
    ('target', '当前 / 记录目标', '#ffe6a0', True, 'solid'),
    ('coverage',    '航线覆盖 · 两侧各 45m',                     '#2ee6ff', True,  'solid'),
    ('estimated',   '实际航线 · 运行轨迹',                       '#ff5964', True,  'solid'),
    ('trajectoryRaw', '原始散点对照 · 不去齿',                   '#c084fc', False, 'solid'),
    ('estCoverage', '实际覆盖 · 实际扫掠带',                     '#ff5964', True,  'solid'),
    ('otherRoutes', '其他航线覆盖 · 每条一色半透明带（默认关）', '#c99bff', False, 'rainbow'),
    ('visited',     '今日已访问奇波 · 实际覆盖扫过（04:00 刷新）', '#22c55e', True,  'solid'),
    ('spawns',      '待访问奇波 · 奇波栖息地刷新点',               '#00edff', True,  'solid'),
    ('names',       '奇波名称',                                  '#00edff', False, 'solid'),
    ('tp',          '传送点 / Boss',                             '#78c8ff', True,  'solid'),
    ('planned',     '规划航线',                                  '#63b6ff', True,  'solid'),
    ('sightings',   '特殊奇波发现 · 实时识别',                   '#ff91ce', True,  'rainbow'),
    ('eggs',        '奇波蛋发现 · 实时识别',                     '#f5e6b8', True,  'solid'),
]
# 仅新桌面服务使用；旧Web继续原LAYERS，避免出现没有实现的原点开关。
DESKTOP_LAYERS = [
    ('grid', '坐标网格 · 世界单位（非米）', '#94a3b8', False, 'solid'),
    ('origin', '世界原点 · 底图中心(0,0)', '#e2e8f0', True, 'solid'),
    *LAYERS,
    ('weakSignals', '候选弱信号 · 低置信度小点（默认关）', '#a1a1aa', False, 'solid'),
    ('macroPlan', '录制参考线（奇波与蛋短段）', '#38bdf8', False, 'rainbow'),
    ('officialEggs', '待访问奇波蛋 · 已知蛋点位与蛋巢',            '#fbbf24', False, 'solid'),
    ('visitedEggs',  '今日已访问奇波蛋 · 实际覆盖扫过（04:00 刷新）', '#a3e635', False, 'solid'),
    ('colBerry', '浆果', '#fb7185', False, 'solid'),
    ('colHerb', '药材', '#2dd4bf', False, 'solid'),
    ('colFlower', '花卉', '#f472b6', False, 'solid'),
    ('colFood', '食材', '#facc15', False, 'solid'),
    ('colBuild', '建材', '#f97316', False, 'solid'),
    ('colTrees', '树木/灌木', '#4ade80', False, 'solid'),
    ('colOther', '其他采集物', '#94a3b8', False, 'solid'),
    ('colChest', '固定宝箱', '#f59e0b', False, 'solid'),
    ('colDailyChest', '每日随机宝箱', '#fb923c', False, 'solid'),
    ('colCollection', '野外采集建筑', '#34d399', False, 'solid'),
    ('colPuzzle', '奇波解谜', '#a78bfa', False, 'solid'),
    ('colChallenge', '探索挑战', '#38bdf8', False, 'solid'),
]
RAINBOW = ['#ff91ce', '#c99bff', '#80b4ff', '#75e6fa', '#9cf1ce', '#ffe6a0']

# 重启新实例不继承的构建/会话环境变量：令牌、构建信息与OCR模型目录由新进程自行确定。
RESTART_STRIPPED_ENV = frozenset({'KIBO_TOKEN', 'KIBO_STAGE_ROOT', 'KIBO_BUILD_INFO', 'SKIBO_OCR_MODEL_DIR'})


@dataclass(frozen=True)
class _RecordedFollowLaunch:
    token: str
    expires_at: float
    permitted: object
    task: object
    config: dict
    world: object
    map_revision: int
    map_id: str
    route_id: str
    route_fingerprint: str
    config_fingerprint: str
    use_patrol_selection: bool

    def route_identity(self):
        return dict(map_id=self.map_id, route_id=self.route_id, route_fingerprint=self.route_fingerprint)

    def manifest(self):
        return dict(self.route_identity(), config_fingerprint=self.config_fingerprint)


class Api:
    def __init__(self, runtime, root: Path, readonly: bool | None = None):
        self.runtime = runtime
        self.root = Path(root).resolve()
        self.readonly = readonly if readonly is not None else bool(getattr(runtime, 'simulate', True))
        self._lock = threading.RLock()
        from skibo.recording import RecordingService
        from skibo.manual_observation import ManualObservationService
        from skibo.ui_preferences import UiPreferences
        self._preferences = UiPreferences(self.root, readonly=self.readonly)
        self._manual = ManualObservationService(runtime)
        self._manual_reconcile_lock = threading.Lock()
        self._manual_next_try = 0.
        self._manual_preference_generation = 0
        self._recording = RecordingService(runtime)  # 被动容器：仅显式 start 创建观测器。
        self._meta_task = None          # SpecialKiboScanTask(metadata_only=True)
        self._meta_error = ''
        self._meta_ready = threading.Event()
        self._viewer = None
        self._route_selections: dict[str, list[str]] = {}  # 各地图本次会话的巡航选择
        self._recorded_follow_launch: _RecordedFollowLaunch | None = None
        self._override: dict = {}       # 模拟模式下的内存配置改写
        self._appearance_override: dict | None = None
        self._appearance_path = self.root / 'configs' / 'webui-appearance.json'
        self._img_cache_dir = self.root / 'cache' / 'webui'
        self.map_revision = time.time_ns()
        self._image_cache = OrderedDict()
        # PNG 裁剪仍需解码源图；所有显示请求共用单路，避免拖动/多窗口并行解码。
        self._map_image_lock = threading.Lock()
        self._tile_indexes = {}
        self._map_display = None
        self.desktop_chrome = None
        from skibo.desktop import resource_root
        from skibo.runtime_identity import RuntimeIdentity
        from skibo.special_kibo_alarm import ConfirmedSightingGate, SpecialKiboAlarm
        self.identity = RuntimeIdentity(resource_root())
        self.special_kibo_alarm = SpecialKiboAlarm(self.root, resource_root(), readonly=self.readonly)
        self._alarm_gate = ConfirmedSightingGate()
        self._alarm_source = None
        self.frontend_dir = None
        self._resource_setup = None
        self.resource_install_enabled = False
        self.on_restart = None  # 桌面层注册的重启钩子；仅由用户显式点击“重启软件”触发。

    def ui_preferences(self):
        from skibo.ui_preferences import PreferencesError
        try:
            return {'ok': True, 'readonly': self.readonly, 'preferences': self._preferences.read()}
        except PreferencesError as exc:
            return {'ok': False, 'readonly': self.readonly, 'error': str(exc)}

    def mark_route_started(self, map_id, route_id, run_id):
        """仅供已有执行事件适配使用；HTTP 不提供伪造最近执行的入口。"""
        from skibo.ui_preferences import PreferencesError
        try:
            return {'ok': True, 'readonly': self.readonly,
                    'preferences': self._preferences.mark_route_started(map_id, route_id, run_id)}
        except PreferencesError as exc:
            return {'ok': False, 'readonly': self.readonly, 'error': str(exc)}

    def set_ui_preferences(self, patch):
        from skibo.ui_preferences import PreferencesError
        try:
            with self._lock:
                preferences = self._preferences.patch(patch)
                self._manual_preference_generation += 1
                any_manual = bool(preferences.get('persistent_coordinates') or preferences.get('persistent_scan'))
                if (not any_manual
                        or self._manual.map_id not in (None, preferences['last_map_id'])):
                    self._manual.stop()
                else:
                    self._manual.set_scan_enabled(bool(preferences.get('persistent_scan')))
                    self._manual.set_auto_refresh(bool(preferences.get('persistent_auto_refresh')))
                    self._manual.set_coverage_mode(str(preferences.get('persistent_coverage') or '60m'))
                if ('persistent_coordinates' in patch or 'persistent_scan' in patch
                        or 'persistent_auto_refresh' in patch or 'persistent_coverage' in patch
                        or 'last_map_id' in patch):
                    self._manual.rearm()
                self._manual_next_try = 0.
            return {'ok': True, 'readonly': self.readonly, 'preferences': preferences}
        except PreferencesError as exc:
            return {'ok': False, 'readonly': self.readonly, 'error': str(exc)}

    def change_special_kibo_alarm(self, *, enabled=None, filename=None, audio=None, reset=False):
        from skibo.special_kibo_alarm import AlarmError
        with self._lock:
            try:
                if self.readonly:
                    raise AlarmError('只读模式不能修改提示音。')
                if error := self._config_write_error():
                    raise AlarmError(error)
                if reset:
                    return self.special_kibo_alarm.reset_sound()
                if audio is not None:
                    return self.special_kibo_alarm.set_sound(filename, audio)
                return self.special_kibo_alarm.set_enabled(enabled)
            except AlarmError as exc:
                return {'ok': False, 'error': str(exc)}

    def test_special_kibo_alarm(self):
        from skibo.special_kibo_alarm import AlarmError
        try:
            return self.special_kibo_alarm.test_play()
        except AlarmError as exc:
            return {'ok': False, 'error': str(exc)}

    def _alarm_discovery_source(self, state):
        if state.get('paused') or state.get('preparing') or state.get('recording_active'):
            return None
        if state.get('running'):
            task = getattr(self.runtime, 'task', None)
            if getattr(task, 'paused', False) or getattr(task, 'metadata_only', False):
                return None
            if getattr(getattr(self.runtime, 'runner', None), 'stopping', False):
                return None
            return self._live_discovery_snapshot()
        if not state.get('enabled'):
            return self._manual.scan_discovery_snapshot()
        return None

    def poll_special_kibo_alarm(self, state):
        """独立于发现页 GET；只读实时提交，识别与飞行线程不负责播放。"""
        if getattr(self.runtime, 'simulate', True) is not False:
            return
        armed_at = self.special_kibo_alarm.armed_at()
        if armed_at is None:
            self._alarm_source = None
            return
        source = self._alarm_discovery_source(state)
        if source is None or not source.sightings:
            return
        identity = (source.run_id, source.map_id, source.route_id)
        signature = (armed_at, identity, source.sightings)
        if signature == self._alarm_source:
            return  # 快照可反复发布，但原始成员证据未变不重新分组。
        from viewer.data import kibo_cycle_start
        mid, _ = self._resolve_task_map(source.map_id)
        data = self._vd().all_sightings(mid, snapshot=source)
        reviews = self.discovery_reviews(mid)['reviews']
        current = self._alarm_discovery_source(state)
        if (current is None or (current.run_id, current.map_id, current.route_id) != identity
                or self.special_kibo_alarm.armed_at() != armed_at):
            return
        self._alarm_source = signature
        if self._alarm_gate.receive(source, data, reviews, cycle=kibo_cycle_start(time.time()), armed_at=armed_at):
            self.special_kibo_alarm.notify(armed_at)

    def manual_observation_status(self):
        service = getattr(self, '_manual', None)
        return service.status() if service is not None else {'status': 'idle', 'current': None}

    def manual_hud_enabled(self) -> bool:
        preferences = self.ui_preferences()
        return bool(preferences.get('ok') and preferences['preferences'].get('persistent_coordinates'))

    def manual_observation_read(self):
        """受保护的只读状态；HUD 与地图消费同一个源帧封装。"""
        self.reconcile_manual_observation()
        preferences = self.ui_preferences()
        prefs = preferences.get('preferences', {}) if preferences.get('ok') else {}
        hud_on = bool(prefs.get('persistent_coordinates'))
        scan_on = bool(prefs.get('persistent_scan'))
        enabled = hud_on or scan_on
        status = self.manual_observation_status()
        if not enabled:
            status = {**status, 'status': 'idle', 'current': None, 'stage': '常驻观察已关闭'}
        elif getattr(self.runtime, 'simulate', True):
            status = {**status, 'status': 'idle', 'current': None, 'stage': '演示模式不读取游戏画面'}
        elif self._resource_busy():
            status = {**status, 'status': 'idle', 'current': None, 'stage': '任务期间使用任务自身的位置观察'}
        return {'ok': True, 'readonly': self.readonly, 'enabled': enabled,
                'hud_enabled': hud_on, 'scan_enabled': scan_on, 'observation': status}

    def manual_observation_window(self):
        service = getattr(self, '_manual', None)
        return service.window() if service is not None else None

    def reconcile_manual_observation(self):
        """HUD 宿主低频协调；勾选常驻HUD或常驻扫描且引擎空闲时启动被动观察源。"""
        if getattr(self, '_manual', None) is None:
            return
        if not self._manual_reconcile_lock.acquire(blocking=False):
            return
        try:
            with self._lock:
                generation = self._manual_preference_generation
                preferences = self.ui_preferences()
            prefs = preferences.get('preferences', {}) if preferences.get('ok') else {}
            hud_on = bool(prefs.get('persistent_coordinates'))
            scan_on = bool(prefs.get('persistent_scan'))
            auto_refresh_on = bool(prefs.get('persistent_auto_refresh'))
            coverage_mode = str(prefs.get('persistent_coverage') or '60m')
            if (not (hud_on or scan_on)
                    or getattr(self.runtime, 'simulate', True)
                    or self._resource_busy() or self._start_resources_busy()
                    or not callable(getattr(self.runtime, 'acquire_manual_observation', None))):
                self._manual.stop()
                return
            mid = prefs['last_map_id']
            with self._lock:
                viewer = self._route_viewer(mid)
                world = viewer.maps[mid]
                task = self._task()
                config = self._current_config(task, getattr(task, 'default_config', {}) or {})
                units = float(config.get('米↔单位换算', 3.2768))
                if not math.isfinite(units) or units <= 0:
                    raise ValueError('米与地图单位的换算无效')
                try:
                    refresh_interval = float(config.get('快速扫描间隔(秒)', 4.5))
                    if not math.isfinite(refresh_interval) or refresh_interval < 1.8:
                        refresh_interval = 4.5
                except (TypeError, ValueError):
                    refresh_interval = 4.5
                party_keys = str(config.get('快速扫描角色键', '1,2,3') or '1,2,3')
                preference = self._exploration_preference(config, mid)
                mask = preference['mask'] if preference else (config.get('地图') in viewer._map_names[mid]
                                                            and config.get(MINIMAP_MASK_CONFIG_KEY) is True)
                key = mid, units, mask, str(self.map_revision)
            if self._manual.worker is not None:
                if self._manual.key == key and not self._manual.done.is_set():
                    self._manual.set_scan_enabled(scan_on)
                    self._manual.set_auto_refresh(auto_refresh_on, interval_s=refresh_interval, party_keys=party_keys)
                    self._manual.set_coverage_mode(coverage_mode)
                    return
                if not self._manual.stop():
                    return
            now = time.monotonic()
            if now < self._manual_next_try:
                return
            from skibo.desktop import resource_root
            from skibo.persistent_scanner import PersistentScanner
            from skibo.recording_observer import ManualWindowSource, production_observer
            assets = resource_root() / 'assets/map'
            def _make_scanner():
                return PersistentScanner(
                    world=world,
                    units_per_meter=units,
                    data_root=self.root,
                    assets_root=assets,
                    load_active_eggs=lambda m: (self._vd().all_eggs(m).get('groups') or []),
                    auto_refresh=auto_refresh_on,
                    refresh_interval_s=refresh_interval,
                    party_keys=party_keys,
                    coverage_mode=coverage_mode,
                )
            with self._lock:
                if generation != self._manual_preference_generation or key[-1] != str(self.map_revision):
                    return
                self._manual_next_try = now + 3.
                self._manual.set_auto_refresh(auto_refresh_on, interval_s=refresh_interval, party_keys=party_keys)
                self._manual.set_coverage_mode(coverage_mode)
                self._manual.start(mid, ManualWindowSource,
                    lambda checkpoint: production_observer(world, units, mask, assets, self.root, checkpoint, manual=True),
                    key=key, scanner_factory=_make_scanner, scan_enabled=scan_on)
        except (KeyError, ValueError, RuntimeError, OSError) as exc:
            self._manual.stop()
            if isinstance(exc, RuntimeError) and '清理' in str(exc):
                self._manual._withdraw('坐标观察尚未完成清理，请等待或重启软件')
            else:
                self._manual._withdraw('坐标观察暂不可用，请检查所选地图和识别资源')
        finally:
            self._manual_reconcile_lock.release()

    def close_manual_observation(self, timeout=1.):
        service = getattr(self, '_manual', None)
        return service.close(timeout) if service is not None else True

    def recording_status(self):
        return self._recording.status()

    def recording_window(self):
        return self._recording.window()

    def recording_start(self, map_id, takeoff_mode):
        from skibo.desktop import resource_root
        from skibo.recording_observer import ForegroundSource, production_observer
        from skibo.recording_trace import MODES
        with self._lock:
            if self.readonly or getattr(self.runtime, 'simulate', True) or not callable(getattr(self.runtime, 'acquire_recording', None)):
                raise ValueError('演示或只读模式不能录制真实游戏')
            if takeoff_mode == '双击空格':
                takeoff_mode = '连续跳跃'
            elif takeoff_mode == '长按空格':
                takeoff_mode = '长按跳跃'
            if takeoff_mode not in MODES:
                raise ValueError('请选择连续跳跃或长按跳跃')
            if self._start_resources_busy():
                raise ValueError('请等待运行资源准备结束')
            viewer = self._vd()
            if not isinstance(map_id, str) or map_id not in viewer.maps:
                raise ValueError('所选录制地图不存在')
            world = viewer.maps[map_id]
            config = self._current_config(self._task(), {})
            units = float(config.get('米↔单位换算', 3.2768))
            if not math.isfinite(units) or units <= 0:
                raise ValueError('米与地图单位的换算无效')
            preference = self._exploration_preference(config, map_id)
            mask = preference['mask'] if preference else (config.get('地图') in viewer._map_names[map_id]
                                                        and config.get(MINIMAP_MASK_CONFIG_KEY) is True)
            assets = resource_root() / 'assets/map'
            alt_gather_key = str(config.get('F替代键', 'i') or 'i').strip().lower()
            capture_backend = str(config.get('截图后端', 'wgc') or 'wgc').strip().lower()
            return self._recording.start(map_id, takeoff_mode, world,
                lambda: ForegroundSource(alt_gather_key=alt_gather_key, capture_backend=capture_backend),
                lambda checkpoint: production_observer(world, units, mask, assets, self.root, checkpoint),
                reference_speed=config.get('飞行速度(单位)'), ground_reference_speed=config.get('地面速度(单位)'),
                units_per_meter=units)

    def recording_stop(self, session_id):
        return self._recording.end(session_id)

    def recording_cancel(self, session_id):
        return self._recording.end(session_id, discard=True)

    def recording_draft(self, session_id, segment=None, smoothing=None):
        return self._recording.draft(session_id, segment, smoothing)

    def recording_save_macro(self, session_id, mode='macro', smoothing=50):
        if mode not in ('macro', 'both'):
            raise ValueError('保存模式须为 macro 或 both')
        with self._lock:
            if error := self._config_write_error():
                raise ValueError(error)
            if self.readonly:
                return {'ok': True, 'readonly': True, 'saved_ids': [], 'saved_names': []}
        map_id, macro_res = self._recording.macro_draft(session_id, smoothing=smoothing)
        routes_to_save = []
        if mode == 'both':
            std_res = self._recording.draft(session_id, None, smoothing)
            routes_to_save.append(std_res['route'])
        routes_to_save.append(macro_res['route'])
        saved_ids, saved_names = [], []
        last_result = None
        for r in routes_to_save:
            last_result = self.save_routes(map_id, r, activate=False)
            saved_ids.append(r['id'])
            saved_names.append(r['name'])
        return {
            'ok': True,
            'map_id': map_id,
            'mode': mode,
            'saved_ids': saved_ids,
            'saved_names': saved_names,
            'stats': macro_res.get('stats', {}),
            'route_store': (last_result or {}).get('route_store'),
        }

    def close_recording(self):
        return self._recording.close()

    def _resource_busy(self):
        if getattr(self.runtime, 'recording_active', False) is True:
            return True
        try:
            state = self.runtime.snapshot()
            return any(state.get(key) for key in ('enabled', 'running', 'paused', 'preparing'))
        except Exception:
            return True

    def _resources(self):
        with self._lock:
            if getattr(self, '_resource_setup', None) is None:
                from skibo.desktop import resource_root
                from skibo.resource_setup import ResourceSetup
                self._resource_setup = ResourceSetup(self.root, resource_root(),
                    readonly=self.readonly and not getattr(self, 'resource_install_enabled', False),
                    is_busy=self._resource_busy, on_map_installed=self._register_display_download)
            return self._resource_setup

    def resource_setup_status(self):
        return self._resources().status()

    def resource_setup_start(self, package_ids, source=None):
        with self._lock:
            if self._resource_busy():
                raise ValueError('请停止巡航后准备运行资源')
            return self._resources().start(package_ids, source=source)

    def resource_setup_cancel(self):
        return self._resources().cancel()

    def close_resource_setup(self):
        service = self._resource_setup
        return service.close(timeout=3.) if service is not None else True

    def environment(self):
        """令牌保护的本机文件级诊断，不初始化识别/输入，不写盘。"""
        return self.identity.inspect(self.root, simulate=getattr(self.runtime, 'simulate', None),
            readonly=self.readonly, frontend_dir=self.frontend_dir, native_window=self.desktop_chrome is not None)


    def _perception_reason(self, error) -> str:
        """底层文件异常可能携带本机路径，公开状态仅保留不含路径的说明。"""
        message = str(error)
        reasons = {
            'missing_dependencies': '缺少 OpenVINO CPU 试用所需的 openvino / numpy 发行包元数据',
            'invalid_dependency_metadata': 'OpenVINO CPU 依赖元数据不可读',
            'invalid_manifest': '模型清单、资源结构或文件哈希未通过校验',
            'missing_foreground_mask': '模型缺少前景掩膜资源',
            'invalid_mask_metadata': '前景掩膜声明不匹配',
            'unreadable_model': '本地模型文件不可读',
            'case_collision': '本地模型目录存在大小写冲突',
            'unsafe_path': '模型路径包含不支持的链接或目录结构',
            'incompatible_model': '模型不符合蛋图标分类接口',
            'incompatible_classes': '模型类别与蛋试用策略不一致',
            'development_only': '开发试用模型，尚未完成生产验证',
        }
        if message in reasons:
            return reasons[message]
        import re
        root = getattr(self, 'root', None)
        root_text = str(root) if root is not None else ''
        if ((root_text and root_text in message) or re.search(r'[A-Za-z]:[\\/]|file://|(?:^|[\s\'\"])/', message)
                or '\\' in message):
            return '本地模型文件校验失败，请检查安装文件后刷新'
        return message[:300] or '本地模型元数据不可用'

    def perception_models(self) -> dict:
        """只读模型目录/校验元数据；不创建推理、截图、输入或任务通道。"""
        with self._lock:
            task = self._task()
            current = deepcopy(self._current_config(task, getattr(task, 'default_config', {}))) if task else {}
        mode = current.get(PERCEPTION_MODE_KEY, PERCEPTION_EXISTING)
        reference = current.get(PERCEPTION_MODEL_KEY, '')
        # 外部编辑的非法值也不通过此接口回显路径。
        safe_reference = reference if isinstance(reference, str) and not any(char in reference for char in '/\\:') else ''
        selected = {'mode': mode if mode in PERCEPTION_MODES else 'invalid', 'model_ref': safe_reference,
                    'fingerprint': None, 'ready': False, 'reason': ''}
        try:
            from src.inference.local_models import list_models, resolve_selection
            keys = ('id', 'label', 'model_id', 'version', 'manifest_sha256', 'usable', 'reason',
                    'development', 'backend', 'device', 'policy_version')
            rows = [{key: row.get(key) for key in keys} for row in list_models(self.root)]
            for row in rows:
                row['reason'] = self._perception_reason(row['reason']) if row.get('reason') else ''
            if task is None:
                selected['reason'] = '任务元数据未就绪'
            else:
                try:
                    snapshot = resolve_selection(self.root, current, verify=True)
                    selected.update(mode=snapshot['mode'], model_ref=snapshot['model_ref'],
                                    fingerprint=snapshot.get('fingerprint'), ready=True)
                except Exception as exc:
                    selected['reason'] = self._perception_reason(exc)
            return {'ok': True, 'models': rows, 'selected': selected, 'policy': dict(PERCEPTION_POLICY)}
        except Exception as exc:
            selected['reason'] = self._perception_reason(exc)
            return {'ok': False, 'error': selected['reason'], 'models': [], 'selected': selected,
                    'policy': dict(PERCEPTION_POLICY)}

    @staticmethod
    def _validate_perception_mode(value):
        if not isinstance(value, str) or value not in PERCEPTION_MODES:
            raise ValueError('发现识别方式必须为现有识别、同帧对照或蛋模型试用的精确标识')

    def _validate_perception_model(self, value):
        if not isinstance(value, str):
            raise ValueError('发现识别模型必须为本地模型标识')
        if value == '':
            return  # 留空/恢复默认不隐式选模型，也不读取模型目录。
        import re
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', value) or '..' in value or value.endswith('.'):
            raise ValueError('发现识别模型必须为列表中的本地模型标识，不能使用路径')
        from src.inference.local_models import list_models
        if not any(row.get('id') == value for row in list_models(self.root)):
            raise ValueError('发现识别模型不在本地模型列表中，请刷新后明确选择')

    def map_icon(self, key):
        from viewer.map_icons import read_map_icon
        return read_map_icon(self.root, key)

    def _experiment_catalog(self):
        """仅文件元数据：不加载图像、推理或影子工作器。"""
        result = experiment_registry.catalog()
        available, reason = self._shell_resource_status()
        for module in result['modules']:
            for variant in module['variants']:
                variant.setdefault('runtime_available', True)
                variant.setdefault('unavailable_reason', '')
                if module['id'] == 'shell_shadow' and variant['value'] != 'off':
                    variant.update(runtime_available=available, unavailable_reason=reason)
        return result

    def _shell_resource_status(self):
        manifest = self.root / experiment_registry.SHELL_TEMPLATE_RELATIVE
        directory = manifest.parent
        try:
            def safe_file(path):
                relative = path.relative_to(self.root)
                current = self.root
                for part in relative.parts:
                    current /= part
                    if current.is_symlink() or getattr(current, 'is_junction', lambda: False)():
                        raise ValueError('蛋白壳影子资源不支持链接或重解析目录')
                    if current.exists() and getattr(current.stat(), 'st_file_attributes', 0) & 0x400:
                        raise ValueError('蛋白壳影子资源不支持重解析文件')
                return path.is_file()

            if not safe_file(manifest):
                return False, '缺少本地蛋白壳模板 manifest.json；请先安装已审核资源'
            if not 0 < manifest.stat().st_size <= experiment_registry.SHELL_MANIFEST_MAX_BYTES:
                raise ValueError('蛋白壳模板清单超过64KiB预算或为空')
            data = json.loads(manifest.read_text(encoding='utf-8'))
            assets = data.get('assets') if isinstance(data, dict) else None
            required = {'template', 'mask', 'white_mask', 'gold_mask', 'silhouette',
                        'reviewed_foreground', 'reference_crop', 'template_rgba', 'comparison'}
            if (not isinstance(assets, dict) or not required.issubset(assets)
                    or len(assets) > experiment_registry.SHELL_MAX_ASSETS):
                raise ValueError('蛋白壳模板清单缺少必要素材或超过文件数预算')
            total = 0
            for record in assets.values():
                if not isinstance(record, dict) or set(record) != {'path', 'sha256'}:
                    raise ValueError('蛋白壳模板素材记录无效')
                name = record['path']
                if (type(name) is not str or not name or ':' in name or '\\' in name
                        or Path(name).is_absolute() or '..' in Path(name).parts):
                    raise ValueError('蛋白壳模板素材路径无效')
                path = directory / name
                if not safe_file(path):
                    raise ValueError('蛋白壳模板素材文件缺失')
                size = path.stat().st_size
                total += size
                if (not 0 < size <= experiment_registry.SHELL_MAX_ASSET_BYTES
                        or total > experiment_registry.SHELL_MAX_TOTAL_BYTES):
                    raise ValueError('蛋白壳模板素材超过文件预算或为空')
            return True, ''
        except ValueError as exc:
            return False, str(exc) if not isinstance(exc, json.JSONDecodeError) else '蛋白壳模板清单不是有效JSON'
        except (OSError, TypeError):
            return False, '蛋白壳模板资源元数据不可读'

    def _experiment_start_identity(self, config):
        if config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT) != SCHEME_AA:
            return None
        selected = experiment_registry.selection(config)
        catalog = experiment_registry.catalog()
        resource_identity = None
        if selected['shell_shadow'] != 'off':
            available, reason = self._shell_resource_status()
            if not available:
                raise ValueError(reason)
            import hashlib
            manifest = self.root / experiment_registry.SHELL_TEMPLATE_RELATIVE
            resource_identity = hashlib.sha256(manifest.read_bytes()).hexdigest()
        rows = []
        for module in catalog['modules']:
            value = selected[module['id']]
            variant = next(v for v in module['variants'] if v['value'] == value)
            rows.append((module['id'], value, variant['version']))
        return catalog['version'], tuple(rows), resource_identity

    def _perception_start_guard(self, task, currentcfg, snapshot):
        """冻结请求配置，队列等待时的变化取消启动；文件哈希由引擎入队后再校验。"""
        frozen = deepcopy(currentcfg)
        identity = (snapshot.get('mode'), snapshot.get('model_ref'), snapshot.get('fingerprint'))
        experiments = self._experiment_start_identity(frozen)
        invalidated = False

        def current():
            nonlocal invalidated
            with self._lock:
                if invalidated or self._task() is not task:
                    invalidated = True
                    return False
                now = self._current_config(task, getattr(task, 'default_config', {}))
                try:
                    valid = (now == frozen and perception_selection(now) == identity[:2]
                             and snapshot.get('fingerprint') == identity[2]
                             and self._experiment_start_identity(now) == experiments)
                except (TypeError, ValueError):
                    valid = False
                invalidated = not valid
                return valid
        return current

    # ── 预热（任务元数据加载要 import cv2，约 2-4 秒）────────

    def warmup_async(self):
        def worker():
            try:
                from src.tasks.onetime.special_kibo_scan_task import SpecialKiboScanTask
                t = SpecialKiboScanTask(metadata_only=True, data_root=self.root)
                try:
                    t.after_init()
                except Exception:
                    pass
                with self._lock:
                    self._meta_task = t
                self._meta_ready.set()
            except Exception as exc:
                with self._lock:
                    self._meta_error = f'{type(exc).__name__}: {exc}'
                self._meta_ready.set()
        threading.Thread(target=worker, name='webui-meta', daemon=True).start()

    def _task(self):
        """优先用真引擎的任务实例，否则用 metadata_only 替身。"""
        real = getattr(self.runtime, 'task', None)
        if real is not None:
            return real
        return self._meta_task

    # ── 任务配置 ────────────────────────────────────────────

    def config_schema(self) -> dict:
        task = self._task()
        if task is None:
            return {'ready': False, 'hint': ((self._meta_error or '任务元数据不可用')
                    if self._meta_ready.is_set() else '任务元数据加载中…')}
        default = dict(getattr(task, 'default_config', {}) or {})
        desc = dict(getattr(task, 'config_description', {}) or {})
        ctype = dict(getattr(task, 'config_type', {}) or {})
        cur = self._current_config(task, default)
        map_id, route_error = None, ''
        try:
            viewer = self._vd()
            if '地图' in default:
                ctype['地图'] = {'type': 'drop_down', 'options': [m.name for m in viewer.maps.values()]}
                map_id, _ = self._resolve_task_map(cur.get('地图'))
            if '巡航航线' in default and map_id:
                routes = viewer.route_store_state(map_id)['routes']
                ctype['巡航航线'] = {'type': 'multi_selection', 'options': [r['id'] for r in routes]}
        except (KeyError, ValueError, OSError) as exc:
            route_error = str(exc)
            if '巡航航线' in default:
                ctype['巡航航线'] = {'type': 'multi_selection', 'options': []}

        used, cats = set(), []
        for key, title, keys in CATEGORIES:
            items = [self._item(k, default, desc, ctype, cur) for k in keys if k in default]
            used.update(k for k in keys if k in default)
            cats.append({'key': key, 'title': title, 'items': items})
        rest = [self._item(k, default, desc, ctype, cur) for k in default if k not in used]
        cats.append({'key': 'advanced', 'title': '高级选项', 'items': rest})

        # 仅投影只读适用范围，不回写 raw/default，也不导入或创建运行器。
        for category in cats:
            for item in category['items']:
                item['applicability'] = self._config_applicability(item['key'], cur)

        return {'ready': True, 'readonly': self.readonly, 'map_id': map_id, 'route_options_error': route_error,
                'map_route_selections': self._merged_route_selections(cur, map_id),
                'task_name': getattr(task, 'name', '') or 'SpecialKiboScanTask',
                'description': getattr(task, 'description', '') or '',
                'categories': cats, 'experiments': self._experiment_catalog()}

    def _merged_route_selections(self, config: dict, current_mid: str | None) -> dict[str, list[str]]:
        merged: dict[str, list[str]] = {}
        stored = config.get('_多图巡航航线')
        if isinstance(stored, dict):
            for k, v in stored.items():
                if isinstance(k, str) and isinstance(v, list):
                    merged[k] = [str(r) for r in v if isinstance(r, str) and r]
        for k, v in self._route_selections.items():
            if isinstance(k, str) and isinstance(v, list):
                merged[k] = [str(r) for r in v if isinstance(r, str) and r]
        if current_mid:
            cur_routes = config.get('巡航航线')
            if isinstance(cur_routes, list):
                merged[current_mid] = [str(r) for r in cur_routes if isinstance(r, str) and r]
        return {k: v for k, v in merged.items() if v}

    @staticmethod
    def _config_applicability(key: str, config: dict) -> dict:
        """配置组合的消费者映射；effective 表示该分支读取，不是运行/效果证明。

        依据 special_kibo_scan_task 的分派、runner/aa_runner 与 registry，
        不读取报告、模块评分或资源，不替代任何启动安全门。
        """
        scheme = config.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT)
        control = config.get('巡航控制方式', '固定镜头 WASD')
        perception = config.get(PERCEPTION_MODE_KEY, PERCEPTION_EXISTING)
        strategy = config.get('校准策略', '大地图+小地图')
        camera = control == '转镜头 + W（实验）'
        wasd = control == '固定镜头 WASD'
        aa = scheme == SCHEME_AA and camera
        supported = scheme in (SCHEME_DEFAULT, SCHEME_AA) and (camera or wasd)
        combination_reason = ''
        if not supported:
            combination_reason = '当前导航已停用、预留或控制方式未知，不能新启动。'
        elif scheme == SCHEME_AA and (not camera or config.get(BACKGROUND_CONFIG_KEY, False) is not False):
            combination_reason = '推荐导航仅支持前台镜头＋W。'
        elif strategy not in ('大地图+小地图', '仅小地图'):
            combination_reason = '当前可启动导航需要混合或小地图定位。'
        elif camera and config.get(BACKGROUND_CONFIG_KEY, False) is True:
            combination_reason = '后台运行仅支持基准导航的固定镜头 WASD。'
        elif perception not in PERCEPTION_MODES:
            combination_reason = '发现识别方式未知。'
        elif scheme == SCHEME_AA and any(config.get(k, False) is not False
                for k in ('B大角两阶段转向', 'B预测偏航恢复')):
            combination_reason = '推荐导航不能混用两阶段转向或预测恢复。'

        def projection(applies, consumer, scope, reason='', *, compatibility=False):
            status = 'compatibility' if compatibility else 'applicable' if applies else 'inapplicable'
            effective = applies and not compatibility and not combination_reason
            return dict(status=status, effective=bool(effective), consumer=consumer, scope=scope,
                        reason=reason or ('当前组合适用，具体动作仍取决于开关、观测及安全门。' if applies
                                          else '当前组合不使用；保存值仍保留。'),
                        context_reason=combination_reason, basis='configuration', runtime_verified=False)

        if key == POLICY_KEY:
            applies = (aa and config.get('运行模式', '全地图巡航') == '全地图巡航'
                       and '奇波' not in str(config.get('扫描方式', '')))
            return projection(applies, 'SpecialKiboScanTask / EngineRuntime', '推荐导航 · 已保存航线',
                              '仅停稳、释放输入并确认收尾的航线失败允许重试或延后。')

        # 这些旧键没有生产执行消费者；不能因 schema 可保存就称为生效。
        dormant = {
            '输出坐标清单', '输出标注图', '画调试框',
            '_配准置信度阈值', '_配准重试时限(秒)', '_图标聚类距离(米)', '_最少观测次数',
            '_到点容差(米)', '_校准间隔站数', '_转向增益', '_转向死区(度)',
            '_转向校正间隔(秒)', '_单次转向限幅(像素)', '_单次运行时长上限(秒)', '_检测间隔(秒)',
        }
        if key in dormant:
            return projection(False, '无生产执行消费者；仅配置保存／历史读取', '历史配置兼容',
                              '当前输出、发现确认、到点及安全门使用各自实现，不读取此旧参数。', compatibility=True)
        if key in ('冲刺加速', '冲刺时长(秒)', '冲刺冷却(秒)'):
            return projection(False, '旧冲刺辅助函数（当前可启动导航不调用）', '历史冲刺试用',
                              '基准与推荐导航均不执行冲刺；保留旧值不会启用冲刺。', compatibility=True)
        if key in ('小地图可信分数', '小地图警戒分数'):
            return projection(False, '旧地形定位分档／CameraPatrolRunner', '已停用导航的 NCC 定位链',
                              '当前镜头及基准 WASD 使用 SIFT 原生 Fix 质量；不以此分数判定适用。', compatibility=True)
        if key in ('盲推额度倍率', '镜头转向死区(度)', 'A大角快速转向', 'A跟随宽容恢复', LEGACY_SCHEME_CONFIG_KEY):
            return projection(False, '旧 CameraPatrolRunner／CameraSteeringController', '已停用旧导航',
                              '旧导航启动已关闭；部分值仍经过兼容校验，但不控制当前导航动作。', compatibility=True)
        if key == PIVOT_TAP_SCALE_CONFIG_KEY:
            return projection(False, '停稳转身离线候选（生产 settled_course_enabled=False）', '历史停稳转身试用',
                              '生产不接入此倍率；镜头纠正不会隐式启用停稳转身。', compatibility=True)

        if key in experiment_registry.KEYS:
            module = experiment_registry.BY_KEY[key]
            value = config.get(key, experiment_registry.DEFAULTS[key])
            applies = aa
            scope = '推荐导航 · 前台镜头＋W'
            reason = ''
            if key == experiment_registry.INTAKE_KEY:
                applies = aa and perception in ('shadow', 'eggtrial')
                scope += ' · 同帧对照／蛋模型试用'
                reason = '现有识别没有模型结果领取；两种模型方式分别使用所选领取实现。'
            elif key in (experiment_registry.ICON_TRACKING_KEY, experiment_registry.SITE_BINDING_KEY):
                applies = aa
                scope += ' · 规则与蛋模型同帧融合；对照不改正式发现，legacy 保留原链'
            elif module['mode'] == 'shadow':
                applies = aa and value != 'off'
                scope += ' · 仅影子记录，不参与控制或正式发现'
                reason = '当前关闭，不调度影子计算。' if value == 'off' else '启用只表示调度影子对照，不代表效果已验证。'
            return projection(applies, f"experiment_registry.{module['id']} / AAPatrolRunner", scope, reason)

        camera_keys = {
            '镜头转向灵敏度(像素/度)', '镜头转向反向', '镜头灵敏度在线标定',
            '镜头单次转向上限(像素)', '终点允许小地图确认', '镜头弧线过点', 'B实测航迹镜头纠正',
        }
        if key in camera_keys:
            return projection(camera and supported, 'AutopilotPatrolRunner / AAPatrolRunner',
                              '基准／推荐导航 · 镜头＋W；固定镜头不使用')
        if key in ('B大角两阶段转向', 'B预测偏航恢复'):
            return projection(camera and scheme == SCHEME_DEFAULT, 'AutopilotPatrolRunner 的显式试用分支',
                              '仅基准导航 · 镜头＋W；推荐导航要求关闭')
        if key in ('小地图低分连击上限', '大地图校准间隔(秒)', '_特殊巡航校准间隔秒',
                   '巡航测试按键时长(秒)', '_速度增益(实测)'):
            applies = wasd and scheme == SCHEME_DEFAULT
            scope = '基准导航 · 固定镜头 WASD'
            if key == '大地图校准间隔(秒)':
                applies = applies and strategy == '大地图+小地图'
                scope += ' · 混合定位；间隔限制30～120秒'
            elif key == '_特殊巡航校准间隔秒':
                applies = False
                scope += ' · 仅大地图或匹配器缺失的回退路径（限制20～30秒）'
            elif key == '巡航测试按键时长(秒)':
                scope += ' · 按键窗口限制0.05～2秒'
            elif key == '_速度增益(实测)':
                scope += ' · 速度先验限制0.5～2；镜头使用独立面板速度换算'
            return projection(applies, 'SpecialKiboScanTask._patrol_follow_route / CruiseTestController', scope)
        if key == '小地图watch融合权重':
            return projection(False, 'SpecialKiboScanTask._patrol_watch_blend_weight / 旧 CameraPatrolRunner',
                              '旧地形定位 watch 分档；当前 SIFT Fix 不生成 watch 分档',
                              '基准 WASD 的原生 SIFT 结果仅 accepted/rejected，不消费该融合权重。', compatibility=True)
        if key == '小地图朝向算法':
            return projection(camera and supported, 'SpecialKiboScanTask._patrol_heading_reader / CharacterHeadingFacade',
                              '镜头模式 TP 落地朝向先验；飞行中 ArrowReader 不使用该选择',
                              '基准 WASD 的 TP 与飞行使用独立 ArrowReader；该项不是 SIFT 定位阈值。')
        if key == BACKGROUND_CONFIG_KEY:
            return projection(wasd and scheme == SCHEME_DEFAULT, 'background_runtime.install_background',
                              '仅基准导航 · 固定镜头 WASD；后台固定WGC')
        if key == '截图后端':
            return projection(config.get(BACKGROUND_CONFIG_KEY, False) is not True, 'SpecialKiboScanTask 截图生命周期',
                              '前台 BitBlt／WGC；后台强制WGC，不使用此选择')
        if key == PERCEPTION_MODEL_KEY:
            return projection(supported and perception in ('shadow', 'eggtrial'), '本地发现模型选择／感知试用 session',
                              '同帧对照／蛋模型试用；现有识别不加载模型',
                              '模型可用性与文件指纹另由启动门核对；此处不加载模型。')
        common = {
            '地图': '任务地图解析', '运行模式': 'SpecialKiboScanTask.run 的全地图／录制分派',
            '扫描方式': 'SpecialKiboScanTask 的航点／站点规划分派', '校准策略': '定位策略与启动组合门',
            '巡航航线': '当前地图航线选择', '巡航控制方式': 'WASD／镜头控制分派',
            SCHEME_CONFIG_KEY: '导航分派与启动门', PERCEPTION_MODE_KEY: '发现识别分派',
            MAP_EXPLORATION_CONFIG_KEY: '当前地图探索偏好／掩膜准备',
            MINIMAP_MASK_CONFIG_KEY: 'SIFT 小地图遮挡掩膜',
            '起飞方式': 'FlightController 起飞动作', '飞行速度(单位)': '显式面板速度先验',
            '米↔单位换算': '地图距离／速度换算', '固定镜头标识': 'Context / TP 朝向缓存身份',
            'TP落地朝向覆盖': 'TP 到达朝向人工覆盖',
            '停键点按S刹车': '镜头 Guidance / WASD 停键刹车',
            '刹车点按时长(秒)': '镜头 Guidance / WASD 停键刹车时长',
            '速度采样间隔(秒)': 'FlightHudMonitor 面板速度 OCR（非控制速度写回）',
            '饱食度采样间隔(秒)': 'FlightHudMonitor 饱食度提示（不自动喂食）',
            HUD_CONFIG_KEY: '原生巡航 HUD 宿主', PANIC_HOTKEY_KEY: '全局急停注册与运行时',
            '_全图巡航时长上限(秒)': '全地图任务总时长预算', '失败截图调试': '失败证据记录器',
            '诊断模式': '开启后保存起飞、升降、重锚、小地图 ROI 和候选过程调试图',
            '超级诊断模式': '开启后通过 WGC 在 TP 结束、起飞前后、航点到达、边飞边调起止、原地升降起止及异常瞬间留存截图',
            '快速扫描刷新': '纯水平巡航轮切角色重置 15s 扫描 CD（升降期间自动挂起）',
            '快速扫描间隔(秒)': '快速扫描轮切角色时间间隔（默认 4.5s，最低 1.8s）',
            '快速扫描角色键': '快速扫描轮切的角色键位（默认 1,2，可设 1,2,3）',
            '识别框叠加显示': '游戏画面防截屏透明识别框叠加 + 软件发现截图预览叠加框（排查用）',
        }
        if key in common:
            return projection(True, common[key], '当前巡航共享；开关关闭时不执行对应可选动作')
        return {**projection(False, '尚未登记消费者', '未知参数', '适用范围待核对，不推断已经生效。'),
                'status': 'unknown', 'effective': None}

    def _current_config(self, task, default: dict) -> dict:
        cur = dict(default)
        try:
            cur.update(dict(task.config))
        except Exception:
            pass
        cur.update(self._override)
        return cur

    def _item(self, key, default, desc, ctype, cur) -> dict:
        val = cur.get(key, default.get(key))
        if key == POLICY_KEY and val == '':
            val = policy_for(cur).value
        meta = dict(ctype.get(key) or {})
        if not meta.get('type'):
            meta['type'] = ('bool' if isinstance(val, bool) else
                            'float' if isinstance(val, float) else
                            'int' if isinstance(val, int) else
                            'multi_selection' if isinstance(val, list) else
                            'json' if isinstance(default.get(key), dict) else 'str')
        label = config_label(key)
        return {'key': key, 'label': label, 'value': val, 'default': default.get(key),
                'desc': desc.get(key, ''), 'type': meta.get('type'),
                'options': meta.get('options') or [],
                'option_labels': SCHEME_LABELS if key == SCHEME_CONFIG_KEY else meta.get('option_labels', {}),
                'hidden': meta.get('hidden', False),
                'min': meta.get('min'), 'max': meta.get('max'), 'step': meta.get('step') or 1}

    def _config_write_error(self) -> str | None:
        """沿用巡航页的保守约定：启用、运行或暂停时不修改任务配置。"""
        if getattr(self.runtime, 'recording_active', False) is True:
            return '请先结束手飞录制再修改任务配置或地图'
        try:
            state = self.runtime.snapshot()
        except Exception:
            return '无法确认任务状态，请稍后重试配置修改'
        if any(state.get(key) for key in ('enabled', 'running', 'paused', 'preparing')):
            return '任务已启用，请停止后修改配置或恢复默认'
        return None

    def _resolve_task_map(self, value):
        if not isinstance(value, str):
            raise ValueError('地图名称必须是文本')
        viewer = self._vd()
        if value in viewer.maps:
            return value, viewer.maps[value]
        matches = [(mid, world_map) for mid, world_map in viewer.maps.items()
                   if value in viewer._map_names.get(mid, ())]
        if len(matches) != 1:
            raise ValueError('任务地图不可用，请选择已加载的地图')
        return matches[0]

    def _validate_patrol_routes(self, mid, route_ids):
        options = {route['id'] for route in self._vd().route_store_state(mid)['routes']}
        if not isinstance(route_ids, list) or any(not isinstance(rid, str) or rid not in options for rid in route_ids):
            raise ValueError('巡航航线必须是当前地图内的航线ID列表')

    def config_set(self, key: str, value, *, patrol_routes=None) -> dict:
        if error := self._config_write_error():
            return {'ok': False, 'error': error}
        task = self._task()
        if task is None:
            return {'ok': False, 'error': '任务元数据未就绪'}
        if key == PERCEPTION_MODEL_KEY:
            try:
                self._validate_perception_model(value)  # 目录校验在写锁外；锁内再次确认任务状态。
            except Exception as exc:
                return {'ok': False, 'error': self._perception_reason(exc)}
        with self._lock:
            try:
                current = self._current_config(task, task.default_config)
                patch = {key: value}
                previous_mid = None
                if key == '地图':
                    mid, world_map = self._resolve_task_map(value)
                    patch[key] = world_map.name
                    try:
                        previous_mid, _ = self._resolve_task_map(current.get('地图'))
                    except ValueError:
                        pass
                    merged_sel = self._merged_route_selections(current, previous_mid)
                    if patrol_routes is not None:
                        self._validate_patrol_routes(mid, patrol_routes)
                        patch['巡航航线'] = patrol_routes
                        merged_sel[mid] = list(patrol_routes)
                    elif '巡航航线' in task.default_config and mid != previous_mid:
                        patch['巡航航线'] = list(merged_sel.get(mid, []))
                    patch['_多图巡航航线'] = {k: v for k, v in merged_sel.items() if v}
                    preference = self._exploration_preference(current, mid)
                    if mid != previous_mid:
                        # 旧版可能只保存了当前执行图的布尔值；随切图一次性归属，不在启动时写入。
                        if (previous_mid and current.get(MINIMAP_MASK_CONFIG_KEY) is True
                                and self._exploration_preference(current, previous_mid) is None):
                            patch.update(self._exploration_patch(current, previous_mid, mask=True))
                        patch[MINIMAP_MASK_CONFIG_KEY] = preference['mask'] if preference is not None else False
                    elif preference is not None:
                        patch[MINIMAP_MASK_CONFIG_KEY] = preference['mask']
                elif key == MINIMAP_MASK_CONFIG_KEY:
                    mid, _ = self._resolve_task_map(current.get('地图'))
                    patch.update(self._exploration_patch(current, mid, mask=value))
                elif key == MAP_EXPLORATION_CONFIG_KEY:
                    raise ValueError('地图探索偏好请通过当前地图的探索度接口修改')
                elif key in experiment_registry.KEYS:
                    patch[key] = experiment_registry.validate_value(key, value)
                elif key == PERCEPTION_MODE_KEY:
                    self._validate_perception_mode(value)
                elif key == '截图后端':
                    if not isinstance(value, str) or value not in ('auto', 'wgc', 'bitblt', 'gdi'):
                        raise ValueError('截图后端必须为 auto、wgc、bitblt 或 gdi')
                elif key in (LEGACY_SCHEME_CONFIG_KEY, HUD_CONFIG_KEY, BACKGROUND_CONFIG_KEY):
                    if type(value) is not bool:
                        raise ValueError(f'{config_label(key)}必须是布尔值')
                elif key == SCHEME_CONFIG_KEY:
                    if value not in (SCHEME_DEFAULT, SCHEME_LEGACY, SCHEME_AA):
                        raise ValueError('预留导航暂不可用，请选择推荐导航' if value == SCHEME_RESERVED else '未知导航，请选择推荐导航')
                    if value == SCHEME_LEGACY:
                        raise ValueError('旧导航已停止支持，请选择推荐导航')
                elif key == POLICY_KEY:
                    if not isinstance(value, str) or value not in tuple(Policy):
                        raise ValueError('航线失败处理必须选择三种策略之一')
                elif key == '巡航航线':
                    mid, _ = self._resolve_task_map(current.get('地图'))
                    self._validate_patrol_routes(mid, value)
                    merged_sel = self._merged_route_selections(current, mid)
                    merged_sel[mid] = list(value)
                    patch['_多图巡航航线'] = {k: v for k, v in merged_sel.items() if v}
                elif key == '_多图巡航航线':
                    if not isinstance(value, dict):
                        raise ValueError('多图巡航航线必须是对象')
                    clean_multi: dict[str, list[str]] = {}
                    for m_k, r_v in value.items():
                        if not isinstance(m_k, str) or not isinstance(r_v, list):
                            raise ValueError('多图巡航航线格式无效')
                        clean_list = [str(r) for r in r_v if isinstance(r, str) and r]
                        if clean_list:
                            clean_multi[m_k] = clean_list
                    patch['_多图巡航航线'] = clean_multi
                    cur_mid, _ = self._resolve_task_map(current.get('地图'))
                    if cur_mid in clean_multi:
                        patch['巡航航线'] = list(clean_multi[cur_mid])
                elif key == PIVOT_TAP_SCALE_CONFIG_KEY:
                    if (type(value) not in (int, float) or not 0.60 <= value <= 1.60
                            or not math.isfinite(value)):
                        raise ValueError(f'{key}必须是0.60～1.60的有限数值（不能是布尔值）')
                    patch[key] = float(value)
                elif isinstance(task.default_config.get(key), dict) and not isinstance(value, dict):
                    raise ValueError(f'{key}必须是JSON对象')
                elif key == PANIC_HOTKEY_KEY:
                    # 先注册成功再保存：被占用的组合不会写进配置。
                    patch[key] = self._apply_panic_hotkey(value) or ''
                if (key in (BACKGROUND_CONFIG_KEY, '巡航控制方式')
                        and patch.get(BACKGROUND_CONFIG_KEY, current.get(BACKGROUND_CONFIG_KEY)) is True
                        and patch.get('巡航控制方式', current.get('巡航控制方式')) != '固定镜头 WASD'):
                    raise ValueError('后台运行首版仅支持固定镜头 WASD，镜头转向模式不能启动')
                if error := self._config_write_error():
                    raise ValueError(error)
                if self.readonly:
                    self._override.update(patch)
                else:
                    # Config.update 一次保存，失败时同时回滚地图与依赖配置。
                    task.config.update(patch)
                if key == '地图' and previous_mid and '巡航航线' in current:
                    self._route_selections[previous_mid] = list(current['巡航航线'])
                elif key == '巡航航线':
                    mid, _ = self._resolve_task_map(current.get('地图'))
                    self._route_selections[mid] = list(patch['巡航航线'])
                elif key == '_多图巡航航线':
                    self._route_selections = {k: list(v) for k, v in patch['_多图巡航航线'].items()}
                result = {'ok': True, 'readonly': self.readonly, 'key': key, 'value': patch[key]}
                if key in ('地图', '巡航航线', '_多图巡航航线', MINIMAP_MASK_CONFIG_KEY, LEGACY_SCHEME_CONFIG_KEY):
                    result['schema'] = self.config_schema()
                return result
            except Exception as exc:
                return {'ok': False, 'error': str(exc)}

    def confirm_takeoff(self, mode: str) -> dict:
        """一次确认同时保存方式和标记；Config.update 原子落盘，失败整体回滚。"""
        with self._lock:
            try:
                if mode == '双击空格':
                    mode = '连续跳跃'
                elif mode == '长按空格':
                    mode = '长按跳跃'
                if not isinstance(mode, str) or mode not in ('连续跳跃', '长按跳跃'):
                    raise ValueError('起飞方式必须选择连续跳跃或长按跳跃')
                if error := self._config_write_error():
                    raise ValueError(error)
                task = self._task()
                if task is None:
                    raise ValueError('任务元数据未就绪')
                if any(key not in task.default_config for key in ('起飞方式', '_起飞方式已确认')):
                    raise ValueError('任务配置缺少起飞确认项')
                patch = {'起飞方式': mode, '_起飞方式已确认': True}
                if self.readonly:
                    self._override.update(patch)
                else:
                    task.config.update(patch)
                return {'ok': True, 'readonly': self.readonly, 'mode': mode, 'confirmed': True,
                        'schema': self.config_schema()}
            except Exception as exc:
                return {'ok': False, 'error': str(exc)}

    @staticmethod
    def _exploration_preference(current, mid):
        preferences = current.get(MAP_EXPLORATION_CONFIG_KEY, {})
        if not isinstance(preferences, dict):
            raise ValueError('地图探索偏好格式无效，请检查配置')
        value = preferences.get(mid)
        if value is None:
            return None
        if (not isinstance(value, dict) or type(value.get('mask')) is not bool
                or value.get('choice') not in (None, 'high', 'low')):
            raise ValueError('当前地图探索偏好格式无效，请检查配置')
        return {'choice': value.get('choice'), 'mask': value['mask']}

    def _exploration_patch(self, current, mid, *, choice=None, mask=None):
        if choice is not None and choice not in ('high', 'low'):
            raise ValueError('探索度必须选择高或低')
        if mask is not None and type(mask) is not bool:
            raise ValueError('小地图图标遮挡掩膜必须是布尔值')
        if choice is None and mask is None:
            raise ValueError('请提供探索度或掩膜设置')
        if choice is not None and mask is not None:
            raise ValueError('探索度回答与手动掩膜请分别提交')
        previous = self._exploration_preference(current, mid)
        if choice is not None:
            # 首次明确回答决定掩膜；之后迟到/重复回答保留已确认偏好和手动调整。
            preference = previous if previous and previous['choice'] in ('high', 'low') else {
                'choice': choice, 'mask': choice == 'low'}
        else:
            preference = {'choice': (previous or {}).get('choice'), 'mask': mask}
        actual_mask = preference['mask']
        preferences = dict(current.get(MAP_EXPLORATION_CONFIG_KEY, {}))
        preferences[mid] = preference
        return {MAP_EXPLORATION_CONFIG_KEY: preferences, MINIMAP_MASK_CONFIG_KEY: actual_mask}

    def map_exploration(self, mid: str, choice=None, mask=None) -> dict:
        """按稳定地图ID读取/保存；只读会话仅覆盖内存，保存失败原子回滚。"""
        with self._lock:
            try:
                task = self._task()
                if task is None:
                    raise ValueError('任务元数据未就绪')
                current = self._current_config(task, task.default_config)
                current_mid, _ = self._resolve_task_map(current.get('地图'))
                if mid != current_mid:
                    raise ValueError('当前任务地图已变化，请重新确认探索度')
                writing = choice is not None or mask is not None
                if writing:
                    if error := self._config_write_error():
                        raise ValueError(error)
                    patch = self._exploration_patch(current, mid, choice=choice, mask=mask)
                    if self.readonly:
                        self._override.update(patch)
                    else:
                        task.config.update(patch)
                    current.update(patch)
                result = {'ok': True, 'readonly': self.readonly, 'map_id': mid,
                          'preference': self._exploration_preference(current, mid)}
                if writing:
                    result['schema'] = self.config_schema()
                return result
            except Exception as exc:
                return {'ok': False, 'error': str(exc)}

    def _apply_panic_hotkey(self, spec):
        """校验写法；真引擎同时换绑。返回规范写法（None = 关闭）。"""
        from skibo.panic_hotkey import parse_hotkey
        parsed = parse_hotkey(spec)
        apply = None if self.readonly else getattr(self.runtime, 'apply_panic_hotkey', None)
        if callable(apply):
            return apply(spec)
        return parsed[0] if parsed else None

    def config_reset(self, key: str | None = None) -> dict:
        if error := self._config_write_error():
            return {'ok': False, 'error': error}
        task = self._task()
        if task is None:
            return {'ok': False, 'error': '任务元数据未就绪'}
        if key in experiment_registry.KEYS or key in (
                   '地图', MINIMAP_MASK_CONFIG_KEY, LEGACY_SCHEME_CONFIG_KEY, HUD_CONFIG_KEY,
                   BACKGROUND_CONFIG_KEY, SCHEME_CONFIG_KEY, MAP_EXPLORATION_CONFIG_KEY,
                   PERCEPTION_MODE_KEY, PERCEPTION_MODEL_KEY, '截图后端'):
            result = self.config_set(key, task.default_config.get(key))
            if result.get('ok'):
                result['schema'] = self.config_schema()
            return result
        try:
            with self._lock:
                if error := self._config_write_error():
                    raise ValueError(error)
                if key is None:
                    experiment_registry.selection(task.default_config)
                    self._validate_perception_mode(task.default_config.get(PERCEPTION_MODE_KEY, PERCEPTION_EXISTING))
                    self._validate_perception_model(task.default_config.get(PERCEPTION_MODEL_KEY, ''))
                if key in (None, PANIC_HOTKEY_KEY) and PANIC_HOTKEY_KEY in task.default_config:
                    self._apply_panic_hotkey(task.default_config[PANIC_HOTKEY_KEY])
                if key:
                    self._override.pop(key, None)
                    if not self.readonly:
                        task.config[key] = task.default_config.get(key)
                else:
                    self._override.clear()
                    if self.readonly:
                        # 覆盖已加载文件中的旧值，恢复默认不能重新显露磁盘上的WGC。
                        self._override.update(deepcopy(task.default_config))
                    else:
                        task.config.reset_to_default()
                return {'ok': True, 'key': key, 'schema': self.config_schema()}
        except Exception as exc:
            return {'ok': False, 'error': str(exc)}

    # ── ViewerData（记录链）────────────────────────────────

    def _live_discovery_snapshot(self):
        """只读当前运行的不可变引用；不等待识别锁，也不从元数据替身取旧run。"""
        task = getattr(self.runtime, 'task', None)
        if task is None or not getattr(task, 'enabled', False):
            return None
        journal = getattr(task, '_discoveries', None)
        snapshot = getattr(journal, 'live_snapshot', None)
        output = getattr(task, '_first_out', None)
        if (snapshot is None or output is None or getattr(task, '_first_report', {}).get('finalized')
                or snapshot.run_id != Path(output).name
                or snapshot.map_id != str(journal.map_id)
                or snapshot.route_id != (str(task._patrol_active_route_id)
                    if getattr(task, '_patrol_active_route_id', None) is not None else None)):
            return None
        if getattr(self.runtime, 'task', None) is not task or getattr(task, '_discoveries', None) is not journal:
            return None
        return snapshot

    def _vd(self):
        with self._lock:
            if self._viewer is None:
                from viewer.data import ViewerData
                # Web 读取不能隐式落盘；基线在显式保存 / 重置时创建。
                self._viewer = ViewerData(self.root, create_baseline=False,
                                          live_snapshot_provider=self._live_discovery_snapshot)
            return self._viewer

    def maps(self) -> dict:
        try:
            vd = self._vd()
            payload = vd.map_payload()
            maps = [{'id': m.get('id'), 'name': m.get('name'), 'revision': str(self.map_revision),
                     'units_per_meter': m.get('units_per_meter'),
                     'world_size': list(m.get('world_size') or []),
                     'spawns': len(m.get('spawns') or []),
                     'teleports': len(m.get('teleports') or [])} for m in payload.get('maps', [])]
            return {'ok': True, 'maps': maps}
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}', 'maps': []}

    def map_geometry(self, mid: str) -> dict:
        try:
            vd = self._vd()
            payload = vd.map_payload()
            for m in payload.get('maps', []):
                if m.get('id') == mid:
                    extra = {}
                    ot = Path(self.root) / 'assets' / 'map' / 'official_tables'
                    areas_file = ot / 'explore_areas.json'
                    if areas_file.is_file():
                        extra['explore_areas'] = json.loads(areas_file.read_text(encoding='utf-8')).get('maps', {}).get(mid, [])
                    th_file = ot / 'terrain_heightmaps.json'
                    if th_file.is_file():
                        th = json.loads(th_file.read_text(encoding='utf-8')).get('maps', {}).get(mid)
                        if th:
                            from src.map.terrain import _load_transform
                            tf = _load_transform(Path(self.root) / 'assets' / 'map', mid)
                            extra['terrain'] = {**th, **tf}
                    return {'ok': True, 'map': {**jsonable(m), **extra, 'revision': str(self.map_revision), 'image_available': bool(m.get('image_path'))}}
            return {'ok': False, 'error': f'no map {mid}'}
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def map_management(self):
        from src.map.map_source import BWIKI_HOME, BWIKI_MAP_PAGES
        return {'ok': True, 'readonly': self.readonly, 'directory': 'assets/map',
                'sources': [{'name': '既有来源首页（自行核实使用权限）', 'url': BWIKI_HOME},
                            *[{'name': name, 'url': url} for name, url in BWIKI_MAP_PAGES.items()]],
                'issues': self._vd().map_issues()}

    def _refresh_map_catalog(self):
        self._vd().reload_maps()
        # 只刷新已经绑定同一数据目录的任务注册表，不偷偷切换真实引擎目录。
        task = self._task()
        registry = getattr(task, '_registry', None)
        if registry is not None and Path(registry.directory).resolve() == (self.root / 'assets/map').resolve():
            registry.reload()
        self.map_revision += 1
        self._image_cache.clear()
        self._tile_indexes.clear()
        if self._map_display is not None:
            self._map_display.cancel()
        return {**self.maps(), 'readonly': self.readonly, 'map_revision': str(self.map_revision),
                'issues': self._vd().map_issues()}

    def reload_maps(self):
        if error := self._config_write_error():
            return {'ok': False, 'error': error}
        with self._lock:
            return self._refresh_map_catalog()

    def import_maps(self, files, *, preview=True, replace=False, revision=None):
        if not preview and self.readonly:
            return {'ok': True, 'readonly': True, 'preview': False, 'copied': []}
        if not preview and (error := self._config_write_error()):
            return {'ok': False, 'error': error}
        with self._lock:
            try:
                result = self._vd().import_maps(files, preview=preview, replace=replace, revision=revision)
                if not preview:
                    result.update(self._refresh_map_catalog())
                return {**result, 'readonly': self.readonly}
            except (ValueError, OSError) as exc:
                return {'ok': False, 'error': str(exc)}

    def map_image(self, mid: str, width: int = 2000, *,
                  region: tuple[float, float, float, float] | None = None) -> tuple[bytes, str]:
        """显示专用：归一化左上原点裁剪，最多2048px；只缓存4份编码结果，不写盘。

        原图PNG仍需单份完整解码；单路锁避免并行峰值。先裁剪/缩小再转RGB，
        不保留解码大图，也不制造第二份8192全图。已有整图调用保持兼容。
        """
        width = max(1, min(int(width or 2000), 2048 if region is not None else 4096))
        if region is not None and (len(region) != 4 or not all(math.isfinite(v) for v in region)
                                   or not (0 <= region[0] < region[2] <= 1
                                           and 0 <= region[1] < region[3] <= 1)):
            return b'', 'image/jpeg'
        if region is not None:
            # 准备期间返回未就绪，不把大图解码转嫁给导航GET线程。
            with self._map_image_lock:
                service = self._display_service()
                return service.image_region(self._display_job(mid), width, region), 'image/jpeg'
        from PIL import Image
        with self._map_image_lock:
            try:
                vd = self._vd()
                target = next((m for m in vd.map_payload().get('maps', []) if m.get('id') == mid), None)
                path = Path(target['image_path']) if target and target.get('image_path') else None
                # 放大时必须从已校验原图取细节，而不是 *_display.png 的缩略副本。
                if region is not None:
                    world = vd.maps.get(mid)
                    original = world.base_image_path if world is not None else None
                    if original is not None:
                        path = original
                if path is None:
                    return b'', 'image/jpeg'
                stat = path.stat()
                key = (mid, str(path), stat.st_mtime_ns, stat.st_size, width, region, self.map_revision)
                with self._lock:
                    if key in self._image_cache:
                        self._image_cache.move_to_end(key)
                        return self._image_cache[key], 'image/jpeg'
                with Image.open(path) as image:
                    x0, y0, x1, y1 = region or (0, 0, 1, 1)
                    box = (x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height)
                    sw, sh = box[2] - box[0], box[3] - box[1]
                    # 不上采样；高清请求超过原图分辨率时由浏览器自然放大。
                    scale = min(1., width / sw, (2048 if region is not None else 4096) / sh)
                    size = (max(1, round(sw * scale)), max(1, round(sh * scale)))
                    with image.resize(size, Image.Resampling.LANCZOS, box=box) as resized:
                        with resized.convert('RGB') as rgb:
                            buffer = io.BytesIO()
                            rgb.save(buffer, 'JPEG', quality=95 if region is not None else 82,
                                     subsampling=0, optimize=True)
                            data = buffer.getvalue()
                with self._lock:
                    self._image_cache[key] = data
                    while len(self._image_cache) > 4:
                        self._image_cache.popitem(last=False)
                return data, 'image/jpeg'
            except (OSError, ValueError, KeyError, Image.DecompressionBombError):
                return b'', 'image/jpeg'

    def _display_service(self):
        with self._lock:
            if self._map_display is None:
                from skibo.desktop import resource_root
                from skibo.map_display import MapDisplay, checked_path
                output = None if self.readonly else checked_path(self.root / 'resource_setup/display_generations', self.root)
                self._map_display = MapDisplay(self.root,
                    catalog=resource_root() / 'resources/setup-catalog.json', output=output,
                    is_busy=self._resource_busy)
            return self._map_display

    def _register_display_download(self, source, entry, proofs):
        self._display_service().register_download(source, entry, proofs)

    def _display_job(self, mid):
        world = self._vd().maps.get(mid)
        if world is None or world.base_image_path is None:
            return None
        return self._display_service().request(mid, world.base_image_path,
                                               world.world_size or [8192, 8192])

    def map_tiles_meta(self, mid):
        service = self._display_service()
        return {**service.status(self._display_job(mid)), 'mid': mid, 'revision': str(self.map_revision)}

    def map_tile_path(self, mid, z, x, y, revision=''):
        return self._display_service().path(self._display_job(mid), z, x, y, revision)

    def close_map_display(self):
        service = self._map_display
        return service.close() if service is not None else True

    # ── 旧底图瓦片索引兼容读取 ─────────

    def _tile_index(self, mid: str):
        key = (mid, self.map_revision)
        if key in self._tile_indexes:
            return self._tile_indexes[key]
        try:
            from src.map.map_tiles import TileIndex
            target = next((m for m in self._vd().map_payload().get('maps', []) if m.get('id') == mid), None)
            if not target:
                return None
            index = TileIndex(self.root, mid, target.get('world_size') or [8192, 8192])
            image = target.get('image_path')
            if image:
                # Viewer显示图可能是*_display.png，但高清瓦片从原图生成；二者都是已校验目录中的合法源。
                # 不读取meta里任意source路径，只与当前地图原图/显示图的实际指纹核对。
                candidates = [Path(image)]
                world = self._vd().maps.get(mid)
                original = world.base_image_path if world is not None else None
                if original is not None and original not in candidates:
                    candidates.append(original)
                meta = index.meta()
                valid = False
                for source in candidates:
                    stat = source.stat()
                    if meta.get('source_size') == stat.st_size and meta.get('source_mtime') == round(stat.st_mtime, 3):
                        valid = True
                        break
                if not valid:
                    index = None  # 真正过期或无指纹时回退，不删除用户缓存。
            self._tile_indexes[key] = index
            return index
        except (OSError, ValueError, KeyError):
            return None

    def map_tile(self, mid: str, z: int, x: int, y: int) -> tuple[bytes, str]:
        index = self._tile_index(mid)
        if index is None:
            return b'', 'image/jpeg'
        p = index.path(z, x, y)
        try:
            data = p.read_bytes() if p.is_file() else b''
        except Exception:
            return b'', 'image/jpeg'
        ctype = {'png': 'image/png', 'webp': 'image/webp'}.get(index.ext, 'image/jpeg')
        return data, ctype

    def observation_delta(self, mid, *, stream_id=None, after=0, limit=512):
        # 当前接口只读内存；不初始化Viewer/地图/OCR，不以文件存在与否决定可见性。
        from skibo.live_trajectory import PatrolObservationStream
        read = getattr(self.runtime, 'observation_delta', None)
        delta = (read(mid, stream_id=stream_id, after=after, limit=limit) if callable(read) else
                 PatrolObservationStream().read(None, map_id=mid))
        return {'ok': True, 'delta': delta}

    def viewer_state(self, mid: str, run_id: str | None = None) -> dict:
        try:
            st = self._vd().state(mid, run_id)
            return {'ok': True, 'state': jsonable(st)}
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def sightings(self, mid: str) -> dict:
        try:
            return {'ok': True, 'data': jsonable(self._vd().all_sightings(mid))}
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def sightings_json_bytes(self, mid: str) -> bytes | None:
        try:
            return self._vd().cached_http_json_bytes('sightings', mid)
        except Exception:
            return None

    def eggs(self, mid: str) -> dict:
        try:
            return {'ok': True, 'data': jsonable(self._vd().all_eggs(mid))}
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def eggs_json_bytes(self, mid: str) -> bytes | None:
        try:
            return self._vd().cached_http_json_bytes('eggs', mid)
        except Exception:
            return None

    def last_result_json_bytes(self, mid: str) -> bytes | None:
        try:
            return self._vd().cached_http_json_bytes('last_result', mid)
        except Exception:
            return None

    def official_points(self, mid: str) -> dict:
        """读取官方数据表提取的奇波蛋（不含装饰蛋）与全分类采集物点位，供前端按类别图层渲染。"""
        try:
            cat_map = {
                '树木/灌木': 'colTrees',
                '建材': 'colBuild',
                '矿石/岩石': 'colBuild',
                '花卉': 'colFlower',
                '药材': 'colHerb',
                '食材': 'colFood',
                '浆果': 'colBerry',
                '其他采集物': 'colOther',
            }
            layers = {k: [] for k in (
                'officialEggs', 'colBerry', 'colHerb', 'colFlower', 'colFood', 'colBuild', 'colTrees', 'colOther',
                'colChest', 'colDailyChest', 'colCollection', 'colPuzzle', 'colChallenge',
            )}
            base = Path(self.root) / 'assets' / 'map' / 'official_tables'
            eggs_file = base / 'kibo_eggs.json'
            seen_egg_xy = set()
            if eggs_file.is_file():
                edoc = json.loads(eggs_file.read_text(encoding='utf-8')).get('maps', {}).get(mid, {})
                for item in edoc.get('fixed_kibo_eggs', []):
                    ex, ey = float(item['map_x']), float(item['map_y'])
                    seen_egg_xy.add((round(ex, 1), round(ey, 1)))
                    layers['officialEggs'].append([ex, ey, item.get('name') or '固定奇波蛋', item.get('world_y_alt')])
                for item in edoc.get('wild_egg_nests', []):
                    ex, ey = float(item['map_x']), float(item['map_y'])
                    seen_egg_xy.add((round(ex, 1), round(ey, 1)))
                    layers['officialEggs'].append([ex, ey, '野外奇波蛋巢', item.get('world_y_alt')])
            fixed_sites_file = Path(self.root) / 'assets' / 'map' / 'fixed_sites' / f'{mid}.json'
            if fixed_sites_file.is_file():
                fdoc = json.loads(fixed_sites_file.read_text(encoding='utf-8'))
                for site in fdoc.get('sites', []):
                    if site.get('kind') != 'egg':
                        continue
                    pos = site.get('position')
                    if not isinstance(pos, list) or len(pos) < 2:
                        continue
                    ex, ey = float(pos[0]), float(pos[1])
                    key_xy = (round(ex, 1), round(ey, 1))
                    if key_xy in seen_egg_xy:
                        continue
                    seen_egg_xy.add(key_xy)
                    sw = site.get('source_world')
                    alt = float(sw[1]) if isinstance(sw, list) and len(sw) >= 2 and isinstance(sw[1], (int, float)) else None
                    layers['officialEggs'].append([ex, ey, site.get('name') or '奇波蛋刷新点', alt])
            exp_file = base / 'exploration_points.json'
            if exp_file.is_file():
                xdoc = json.loads(exp_file.read_text(encoding='utf-8')).get('maps', {}).get(mid, {})
                for src_k, dst_k in (
                    ('chest', 'colChest'),
                    ('dailyChest', 'colDailyChest'),
                    ('collection', 'colCollection'),
                    ('kiboPuzzle', 'colPuzzle'),
                    ('exploreChallenge', 'colChallenge'),
                ):
                    for item in xdoc.get(src_k, []):
                        layers[dst_k].append([item['map_x'], item['map_y'], item.get('name') or item.get('label') or dst_k, item.get('world_y_alt')])
            name_alias = {
                '普通鹰咬豆': '鹰咬豆',
                '星结之辉': '细碎的星结之辉',
            }
            col_file = base / f'collectibles_{mid}.json'
            if col_file.is_file():
                cdoc = json.loads(col_file.read_text(encoding='utf-8'))
                for item in cdoc.get('items', []):
                    raw_nm = item.get('name', '')
                    nm = name_alias.get(raw_nm, raw_nm)
                    if nm.endswith(('矿', '原石', '尘石', '坚岩')) or nm == '云棉':
                        key = 'colBuild'
                    else:
                        key = cat_map.get(item.get('category', ''), 'colOther')
                    layers[key].append([item['map_x'], item['map_y'], nm, item.get('world_y_alt')])
            icon_map_file = base / 'collectible_icon_map.json'
            icon_map = json.loads(icon_map_file.read_text(encoding='utf-8')) if icon_map_file.is_file() else {}
            for old_n, new_n in name_alias.items():
                if old_n in icon_map and new_n not in icon_map:
                    icon_map[new_n] = icon_map[old_n]
            # 严格按游戏内图鉴顺序排列采集物（建材已与矿石/岩石合并）
            ingame_order = {
                'colBerry': ['红果', '清月果', '苦阳果', '桃荔子', '汁石', '斑红菇', '雾荧蕈', '赤化汁石', '晶幽莓'],
                'colHerb': ['曼德龙草', '水霖花', '余烬菇', '空之莲', '霜狼茅', '震雷果', '喵须草', '夜明菇', '薰影草'],
                'colFlower': ['金露花', '岚灵花', '飞燕花', '加杜莲'],
                'colFood': [
                    '鹰咬豆', '普通金麦', '普通新月薯', '普通丰盈玉米',
                    '普通脆心红萝', '普通红茄', '普通糖心包菜', '普通狼椒',
                    '普通水灵瓜', '普通金沙南瓜', '普通派派',
                ],
                'colBuild': [
                    '空铁矿', '硬木', '坚岩', '镜铁矿', '云棉', '闪锡矿',
                    '软木', '尘石', '风铜矿', '苍火黄矿', '闪硝矿', '焰光石原石',
                    '月麻', '细碎的星结之辉', '纤维',
                ],
            }
            catalog = {}
            for key, pts in layers.items():
                counts = {}
                for pt in pts:
                    nm = pt[2] or key
                    counts[nm] = counts.get(nm, 0) + 1
                order_list = ingame_order.get(key) or ()
                order_idx = {n: i for i, n in enumerate(order_list)}
                catalog[key] = [
                    {
                        'name': nm,
                        'count': cnt,
                        'icon_key': 'egg' if key == 'officialEggs' else icon_map.get(nm),
                    }
                    for nm, cnt in sorted(
                        counts.items(),
                        key=lambda kv: (0 if kv[0] in order_idx else 1, order_idx.get(kv[0], 999), -kv[1], kv[0]),
                    )
                ]
            return {'ok': True, 'data': {'map_id': mid, 'layers': layers, 'catalog': catalog, 'icon_map': icon_map}}
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def macro_plan(self, mid: str) -> dict:
        """读取奇波与奇波蛋短段录制参考路线，供录制人员在地图上直观对照录制。"""
        try:
            plan_file = Path(self.root) / 'assets' / 'map' / 'official_tables' / 'macro_plan_kibo_eggs.json'
            if not plan_file.is_file():
                return {'ok': True, 'data': {'map_id': mid, 'routes': []}}
            doc = json.loads(plan_file.read_text(encoding='utf-8'))
            m = doc.get('maps', {}).get(mid, {})
            return {'ok': True, 'data': {'map_id': mid, 'routes': m.get('routes', [])}}
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def trial_discoveries(self, mid: str) -> dict:
        return {'ok': True, 'data': self._vd().trial_discoveries(mid)}

    def discovery_image(self, mid: str, run_id: str, kind: str, source_id: str):
        return self._vd().discovery_image(mid, run_id, kind, source_id)

    def logs(self) -> dict:
        try:
            return {'ok': True, 'data': jsonable(self._vd().logs())}
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def open_output(self) -> dict:
        """只打开固定数据目录；只读会话不启动本机程序，不接受客户端任意路径。"""
        if self.readonly:
            return {'ok': True, 'readonly': True}
        try:
            root = self.root.resolve()
            target = (root / 'special_kibo_outputs').resolve()
            if not target.is_relative_to(root) or not target.is_dir():
                raise ValueError('输出目录尚不存在或位于数据目录之外')
            if not hasattr(os, 'startfile'):
                raise ValueError('当前平台不支持打开本机目录')
            os.startfile(str(target))
            return {'ok': True, 'readonly': False}
        except (OSError, ValueError) as exc:
            return {'ok': False, 'error': str(exc)}

    def _list_write_error(self):
        if self.readonly:
            return '只读模式：未修改列表或归档索引'
        try:
            state = self.runtime.snapshot()
            if not isinstance(state, dict) or any(type(state.get(k)) is not bool
                    for k in ('enabled', 'running', 'paused')):
                return '无法确认任务状态，请停止后重试'
        except Exception:
            return '无法确认任务状态，请停止后重试'
        if any(state[k] for k in ('enabled', 'running', 'paused')):
            return '任务已启用、运行或暂停，请停止后管理列表'
        return None

    def last_result(self, mid):
        try:
            return {'ok': True, **self._vd().last_result(mid)}
        except Exception as exc:
            return {'ok': False, 'error': str(exc)}

    def report_index(self, mid):
        try:
            return {'ok': True, **self._vd().report_index(mid)}
        except Exception as exc:
            return {'ok': False, 'error': str(exc)}

    def archive_runs(self, mid, action, ids):
        with self._lock:
            if error := self._list_write_error():
                return {'ok': False, 'readonly': self.readonly, 'error': error}
            try:
                return {'ok': True, **self._vd().archive_runs(mid, action, ids)}
            except Exception as exc:
                return {'ok': False, 'error': str(exc)}

    def dismiss(self, mid: str, kind: str, action: str, refs=None) -> dict:
        with self._lock:
            if error := self._list_write_error():
                return {'ok': False, 'readonly': self.readonly, 'error': error}
            try:
                if not isinstance(refs, list) or not refs:
                    raise ValueError('必须明确提供待操作的观测ref集合')
                result = self._vd().dismiss(mid, kind, action, refs)
                return {key: result[key] for key in ('map_id', 'kind', 'action', 'changed')} | {'ok': True}
            except Exception as exc:
                return {'ok': False, 'error': str(exc)}

    def _discovery_reviews_path(self) -> Path:
        return self.root / 'special_kibo_outputs' / 'discovery_reviews.json'

    def _load_discovery_reviews_locked(self) -> dict:
        path = self._discovery_reviews_path()
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def discovery_reviews(self, mid: str) -> dict:
        with self._lock:
            data = self._load_discovery_reviews_locked()
            per_map = data.get(mid, {})
            return {'ok': True, 'map_id': mid, 'reviews': per_map if isinstance(per_map, dict) else {}}

    def set_discovery_review(self, mid: str, key: str, status: str) -> dict:
        with self._lock:
            if self.readonly:
                return {'ok': False, 'readonly': True, 'error': '只读模式：无法更新归档状态'}
            if not isinstance(key, str) or not key.strip() or len(key) > 256:
                return {'ok': False, 'error': '无效的发现项标识'}
            if status not in ('captured', 'false_positive', 'active'):
                return {'ok': False, 'error': '无效的归档状态（仅支持 captured / false_positive / active）'}
            data = self._load_discovery_reviews_locked()
            per_map = data.setdefault(mid, {})
            if not isinstance(per_map, dict):
                per_map = data[mid] = {}
            if status == 'active':
                per_map.pop(key, None)
            else:
                per_map[key] = {'status': status, 'updated_at': time.time()}
            path = self._discovery_reviews_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
            os.replace(tmp, path)
            return {'ok': True, 'readonly': False, 'map_id': mid, 'key': key, 'status': status, 'reviews': per_map}

    # ── 航线读写与导入导出 ──────────────────────────────────

    def _route_viewer(self, mid):
        viewer = self._vd()
        if mid not in viewer.maps:
            raise KeyError(mid)
        return viewer

    def _route_fingerprint(self, route: dict) -> str:
        import hashlib
        wps = route.get('waypoints') if isinstance(route, dict) else None
        if not isinstance(wps, list) or not wps:
            return ''
        norm = []
        for w in wps:
            if not isinstance(w, dict):
                continue
            acts = []
            for a in (w.get('actions') or []):
                if not isinstance(a, dict):
                    continue
                sec = a.get('seconds')
                sec_v = round(float(sec), 3) if isinstance(sec, (int, float)) else None
                acts.append([str(a.get('kind') or ''), sec_v, str(a.get('mode') or '')])
            norm.append([
                round(float(w.get('x', 0.0)), 1),
                round(float(w.get('y', 0.0)), 1),
                bool(w.get('must_reach', False)),
                round(float(w.get('altitude_seconds', 0.0) or 0.0), 3),
                acts,
            ])
        return hashlib.sha256(json.dumps(norm, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest()[:8].upper()

    def _route_result(self, store):
        # 不向浏览器暴露 save_routes 附带的本机走廊图路径；附加只读内容指纹便于与线路库核对。
        routes_out = []
        for r in (store.get('routes') or []):
            if isinstance(r, dict):
                item = dict(r)
                item['fingerprint'] = self._route_fingerprint(r)
                routes_out.append(item)
            else:
                routes_out.append(r)
        return {'ok': True, 'readonly': self.readonly, 'route_store': {
            'active_route_id': store['active_route_id'], 'routes': routes_out}}

    def route_store(self, mid):
        return self._route_result(self._route_viewer(mid).route_store_state(mid))

    def save_routes(self, mid, route, activate=False):
        with self._lock:
            if error := self._config_write_error():
                raise ValueError(error)
            if self.readonly:
                return {'ok': True, 'readonly': True}
            clean_route = {k: v for k, v in route.items() if k != 'fingerprint'} if isinstance(route, dict) else route
            return self._route_result(self._route_viewer(mid).save_routes(mid, clean_route, activate))

    def set_active(self, mid, route_id):
        with self._lock:
            if error := self._config_write_error():
                raise ValueError(error)
            if self.readonly:
                return {'ok': True, 'readonly': True}
            return self._route_result(self._route_viewer(mid).set_active(mid, route_id))

    def reset_routes(self, mid, route_id=None):
        with self._lock:
            if error := self._config_write_error():
                raise ValueError(error)
            if self.readonly:
                return {'ok': True, 'readonly': True}
            return self._route_result(self._route_viewer(mid).reset_routes(mid, route_id))

    def delete_route(self, mid, route_id):
        with self._lock:
            if error := self._config_write_error():
                raise ValueError(error)
            if self.readonly:
                return {'ok': True, 'readonly': True}
            return self._route_result(self._route_viewer(mid).delete_route(mid, route_id))

    def generate_route_previews(self, mid, scope='pending'):
        if error := self._config_write_error():
            raise ValueError(error)
        with self._lock:
            task = self._task()
            units = self._current_config(task, task.default_config).get('米↔单位换算') if task is not None else None
            return {'ok': True, 'readonly': self.readonly, 'map_revision': str(self.map_revision),
                    **self._route_viewer(mid).generate_route_previews(mid, scope, units_per_meter=units)}

    def route_draft_from_report(self, mid, run_id, route_id):
        if error := self._config_write_error():
            raise ValueError(error)
        with self._lock:
            return {'ok': True, 'readonly': self.readonly, 'map_revision': str(self.map_revision),
                    **self._route_viewer(mid).route_draft_from_report(mid, run_id, route_id)}

    def confirm_ground_space(self, mid, route):
        """仅返回本版草稿的确认指纹。既不保存声明，也不创建游戏输入。"""
        from src.map.input_origin import departure_digest
        from src.map.patrol_routes import validate_route
        with self._lock:
            world = self._route_viewer(mid).maps[mid]
            raw = {k:v for k,v in route.items() if k not in ('departure_input', 'departure_input_digest')}
            normalized = validate_route(raw, world).to_dict()
            return {'ok': True, 'digest': departure_digest(normalized)}

    def playback_check(self, mid, route):
        from skibo.server.playback import check_playback
        # 在同一锁内取得目录、版本与当前配置；耗时的原轨几何检查不占用配置锁。
        with self._lock:
            world = self._route_viewer(mid).maps[mid]
            revision = str(self.map_revision)
            task = self._task()  # 只读已有实例，不触发预热、巡航或输入。
            config = (self._current_config(task, getattr(task, 'default_config', {}) or {})
                      if task is not None else None)
        return {'ok': True, 'map_revision': revision, **check_playback(route, world, config)}

    def _recorded_follow_ready(self):
        simulated = bool(getattr(self.runtime, 'simulate', False))
        if self.readonly and not simulated:
            raise ValueError('只读模式不能启动录制跟飞。')
        if self._start_resources_busy():
            raise ValueError('请等待运行资源准备结束。')
        state = self.runtime.snapshot()
        if (getattr(self.runtime, 'recording_active', False) or
                any(state.get(key) for key in ('recording_active', 'paused', 'preparing', 'running', 'enabled'))):
            raise ValueError('请先结束当前巡航或手飞录制，再检查录制跟飞。')
        task = self._task()
        if (task is None or state.get('boot_error') or
                (not simulated and (task is not getattr(self.runtime, 'task', None)
                                    or getattr(task, 'metadata_only', False)))):
            raise ValueError('扫描任务尚未就绪，请稍后重试。')
        return task

    def _recorded_follow_source(self, task, config, mid, route_id, *, use_patrol_selection=False):
        from src.map.daily_patrol import map_identity

        if config.get('运行模式', '全地图巡航') != '全地图巡航' or config.get('扫描方式', '航点位巡航') != '航点位巡航':
            raise ValueError('录制跟飞只支持全地图的航点位巡航模式。')
        if config.get(BACKGROUND_CONFIG_KEY, False) is not False:
            raise ValueError('录制跟飞只支持前台，请关闭后台运行。')
        selected, world = self._resolve_task_map(config.get('地图'))
        if mid != selected:
            raise ValueError('所选地图不是当前任务的执行地图，请先切换任务地图。')
        if use_patrol_selection and config.get('巡航航线') != [route_id]:
            raise ValueError('路线跟飞要求在巡航列表中只勾选要执行的一条已保存录制航线。')
        viewer = self._route_viewer(mid)
        path = viewer.route_store
        if not getattr(self.runtime, 'simulate', False):
            registry, root = getattr(task, '_registry', None), getattr(task, 'storage_root', None)
            if registry is None or root is None:
                raise ValueError('当前引擎未提供执行地图或航线库。')
            world = registry.get(config.get('地图'))
            if map_identity(world) != mid:
                raise ValueError('引擎的执行地图与所选地图不一致。')
            path = Path(root) / 'special_kibo_outputs/patrol_routes.json'
        return world, saved_recorded_follow_route(world, path, route_id)

    def _recorded_follow_current(self, launch):
        """锁内复核授权；调用者在启动前另行检查引擎空闲。"""
        if time.monotonic() >= launch.expires_at or not launch.permitted():
            raise ValueError('录制跟飞许可已失效，请重新检查。')
        if self._task() is not launch.task or self.map_revision != launch.map_revision:
            raise ValueError('任务或地图目录已变化，请重新检查录制跟飞。')
        config = self._current_config(launch.task, launch.task.default_config)
        if config != launch.config:
            raise ValueError('任务配置已变化，请重新检查录制跟飞。')
        world, route = self._recorded_follow_source(launch.task, config, launch.map_id, launch.route_id,
                                                   use_patrol_selection=launch.use_patrol_selection)
        if world is not launch.world or recorded_follow_fingerprint(route) != launch.route_fingerprint:
            raise ValueError('执行地图或已保存航线已变化，请重新检查录制跟飞。')

    def recorded_follow_preflight(self, mid, route_id, *, use_patrol_selection=False):
        from src.map.input_timeline import ReplayDenied
        from src.tasks.recorded_follow import follow_config_digest

        if not isinstance(route_id, str) or not route_id.strip() or len(route_id) > 80:
            return {'ok': False, 'error': '请选择一条已保存的航线。'}
        try:
            # 编译只用快照，耗时的几何检查不占用配置写锁。
            with self._lock:
                task = self._recorded_follow_ready()
                config = deepcopy(self._current_config(task, task.default_config))
                world, route = self._recorded_follow_source(task, config, mid, route_id,
                                                           use_patrol_selection=use_patrol_selection)
                revision = self.map_revision
                make_guard = getattr(self.runtime, 'start_guard', None)
                permitted = make_guard() if callable(make_guard) else lambda: True
            fingerprint = check_recorded_follow(route, world, config)
            launch = _RecordedFollowLaunch(secrets.token_hex(32), time.monotonic() + RECORDED_FOLLOW_TTL,
                                           permitted, task, config, world, revision, mid, route_id, fingerprint,
                                           follow_config_digest(config), use_patrol_selection)
            with self._lock:
                self._recorded_follow_ready()
                self._recorded_follow_current(launch)
                self._recorded_follow_launch = launch  # 每个会话只保留最后一次成功的授权。
        except (OSError, ValueError, TypeError, ReplayDenied) as exc:
            return {'ok': False, 'error': str(exc)}
        except OverflowError:
            return {'ok': False, 'error': '航线数值超出可计算范围。'}
        return {'ok': True, 'mode': RECORDED_FOLLOW_MODE, **launch.route_identity(), 'launch_token': launch.token,
                'expires_in_seconds': RECORDED_FOLLOW_TTL}

    def preview_saved_shape(self, route, low, high, wanted, tolerance):
        from skibo.recording_shape_preview import saved_shape_preview
        return {'ok': True, **saved_shape_preview(route, low, high, wanted, tolerance)}

    def recorded_edit_preview(self, mid, route, candidate):
        from src.map.recorded_route_edit import preview_edit
        with self._lock:
            world = self._route_viewer(mid).maps[mid]
        # 纯计算可在巡航/录制/只读时复核，保存仍须经过统一写门。
        return preview_edit(route, candidate, world_map=world)

    def recorded_vertical_preview(self, mid, route, source_id, start, seconds):
        from src.map.recorded_vertical import preview_vertical
        with self._lock:
            world = self._route_viewer(mid).maps[mid]
        return preview_vertical(route, source_id, start, seconds, world_map=world)

    def inspect_route(self, mid, route):
        """仅检查当前目录中的几何与动作，不保存、不生成走廊或创建输入通道。"""
        from src.map.patrol_routes import validate_route, RouteError
        with self._lock:
            viewer = self._route_viewer(mid)
            try:
                validate_route(route, viewer.maps[mid])
                issues = []
            except RouteError as exc:
                issues = exc.issues
            return {'ok': True, 'readonly': self.readonly, 'valid': not issues,
                    'map_revision': str(self.map_revision), 'issues': issues}

    def import_route(self, mid, document):
        from src.map.patrol_routes import parse_route_document
        viewer = self._route_viewer(mid)
        route = parse_route_document(document, mid, viewer.maps[mid])
        # 与旧 Qt 行为一致：导入只产生草稿，用户点保存后才调用 save_routes。
        return {'ok': True, 'readonly': self.readonly, 'route': route}

    def export_route(self, mid, route_id):
        routes = self._route_viewer(mid).route_store_state(mid)['routes']
        route = next((route for route in routes if route['id'] == route_id), None)
        if route is None:
            raise KeyError(route_id)
        route = {key: value for key, value in route.items() if key != 'is_default'}
        if route.get('recorded_vertical') is not None:
            schema_version = 3
        else:
            schema_version = 2 if route.get('actions_version') == 1 or route.get('recorded_edit') is not None else 1
        return {'schema_version': schema_version, 'map_id': mid, 'route': route}

    # ── 门控 ────────────────────────────────────────────────

    def gates(self) -> dict:
        if bool(getattr(self.runtime, 'simulate', False)):
            return {'ok': True, 'readonly': self.readonly, 'rows': [
                {'name': '界面演示', 'ok': True, 'text': '未连接游戏；仅演示控制状态，不执行航线'}]}
        rows = []
        try:
            from skibo import gates as g
            admin = bool(g.is_admin())
            rows.append({'name': '管理员权限', 'ok': admin, 'text': '已获得' if admin else '未获得'})
            task = getattr(self.runtime, 'task', None)
            # 只访问已存在的通道；尚未创建时由同一窗口选择器只读发现，不为GET创建Controller。
            interaction = getattr(task, '_interaction', None)
            hwnd = getattr(interaction, 'hwnd', None) if interaction is not None else None
            res = g.game_gate(hwnd)
            connected = bool(res.get('connected'))
            rows.append({'name': '游戏窗口已连接', 'ok': connected,
                         'text': str(res.get('title') or '已检测') if connected else '未检测到目标游戏窗口'})
            size = f"{res.get('width', 0)}×{res.get('height', 0)}"
            resolution = bool(res.get('resolution_ok'))
            current = res.get('current') or (size if connected else '未知')
            rows.append({'name': '游戏画面 1920×1080', 'ok': resolution,
                         'text': size if resolution else (res.get('reason') or
                             f'当前游戏画面 {current}；请在游戏设置中改为 1920×1080 窗口化或无边框窗口')})
        except Exception as exc:
            rows.append({'name': '门控检查', 'ok': False, 'text': f'{type(exc).__name__}: {exc}'})
        task = getattr(self.runtime, 'task', None)
        snap = self.runtime.snapshot() if hasattr(self.runtime, 'snapshot') else {}
        ready = (task is not None and getattr(self.runtime, 'runner', None) is not None
                 and not bool(getattr(task, 'metadata_only', False)) and not snap.get('boot_error'))
        rows.append({'name': '扫描任务初始化', 'ok': ready,
                     'text': snap.get('boot_error') or ('已初始化；识别与移动仍需实测' if ready else str(snap.get('phase') or '真实任务尚未就绪'))})
        from src.image.detection_assets import inspect_detection_assets
        assets = inspect_detection_assets(self.root)
        rows.append({'name': '扫描识别素材', 'ok': all(row['ok'] for row in assets),
                     'text': '特殊图标/箭头模板已读取' if all(row['ok'] for row in assets) else '；'.join(row['detail'] for row in assets if not row['ok'])})
        return {'ok': True, 'readonly': self.readonly, 'rows': rows}

    # ── 外观（只影响 Web 界面，不碰 Qt 的 app-ui.ini）────────

    @staticmethod
    def _appearance_patch_error(patch):
        options = {'theme': {'dark', 'light', 'auto'}, 'palette': {'sprout', 'neutral'},
                   'corner': {'rounded', 'square'}}
        if not isinstance(patch, dict):
            return '外观设置必须是对象。'
        for key, value in patch.items():
            if key in options:
                if not isinstance(value, str) or value not in options[key]:
                    return f'外观选项 {key} 的取值无效。'
            elif key == 'reduced_motion':
                if type(value) is not bool:
                    return '减少动画必须是布尔值。'
            elif key == 'accent':
                if not isinstance(value, str) or len(value) > 32:
                    return '强调色取值无效。'
            else:
                return f'不支持的外观选项：{key}'
        return None

    def appearance(self) -> dict:
        with self._lock:
            base = {'theme': 'light', 'palette': 'sprout', 'corner': 'rounded',
                    'reduced_motion': False, 'accent': 'purple'}
            if self._appearance_override is not None:
                return {'ok': True, 'readonly': self.readonly, 'settings': dict(self._appearance_override)}
            try:
                stored = json.loads(self._appearance_path.read_text(encoding='utf-8'))
            except FileNotFoundError:
                stored = {}
            except (OSError, ValueError, UnicodeError):
                return {'ok': False, 'error': '外观配置无法读取或已损坏，原文件保持不变。'}
            if not isinstance(stored, dict):
                return {'ok': False, 'error': '外观配置必须是对象，原文件保持不变。'}
            base.update(stored)
            error = self._appearance_patch_error({key: base[key] for key in ('theme', 'palette', 'corner', 'reduced_motion', 'accent')})
            if error:
                return {'ok': False, 'error': error}
            return {'ok': True, 'readonly': self.readonly, 'settings': base}

    def set_appearance(self, patch: dict) -> dict:
        error = self._appearance_patch_error(patch)
        if error:
            return {'ok': False, 'error': error}
        with self._lock:
            current = self.appearance()
            if not current.get('ok'):
                return current
            settings = {**current['settings'], **patch}
            if self.readonly:
                self._appearance_override = settings
                return {'ok': True, 'readonly': True, 'settings': dict(settings)}
            try:
                from src.core.file_util import atomic_write_json
                atomic_write_json(self._appearance_path, settings)
            except OSError:
                return {'ok': False, 'error': '外观保存失败，请检查磁盘与文件权限；原设置未改动。'}
            return {'ok': True, 'readonly': False, 'settings': settings}

    # ── 引擎命令 ────────────────────────────────────────────

    def _start_resources_busy(self):
        # 直接构造的 Api（测试/特殊宿主）可能未初始化资源服务；按未占用处理。
        service = getattr(self, '_resource_setup', None)
        return service is not None and service.status()['status'] in ('running', 'cancelling')

    def command(self, action: str, *, allowed=None, expected_perception=None, recovery_token=None,
                mode=None, map_id=None, route_id=None, launch_token=None,
                expected_patrol: tuple[str, list[str]] | None = None) -> dict:
        recorded_start = any(value is not None for value in (mode, map_id, route_id, launch_token))
        if recorded_start and (action != 'start' or mode != RECORDED_FOLLOW_MODE or recovery_token is not None
                or not all(isinstance(value, str) and value for value in (map_id, route_id, launch_token))
                or len(launch_token) != 64 or any(c not in '0123456789abcdef' for c in launch_token)):
            return {'ok': False, 'error': '录制跟飞必须使用独立的地图、航线与启动许可，不能与失败恢复混用。'}
        if recovery_token is not None and (action != 'start' or not isinstance(recovery_token, str)
                or len(recovery_token) != 64 or any(c not in '0123456789abcdef' for c in recovery_token)):
            return {'ok': False, 'error': '失败恢复请求无效'}
        if action not in COMMANDS:
            return {'ok': False, 'error': f'unknown action: {action}', 'allowed': list(COMMANDS)}
        fn = getattr(self.runtime, action, None)
        if fn is None:
            return {'ok': False, 'error': f'runtime has no {action}'}
        try:
            perception_snapshot = None
            perception_guard = None
            deferred_start = None
            map_to_check = None
            recovery = None
            follow_launch = None
            follow_invalidated = False

            def follow_current():
                nonlocal follow_invalidated
                with self._lock:
                    if follow_invalidated:
                        return False
                    try:
                        self._recorded_follow_current(follow_launch)
                    except (OSError, ValueError, TypeError):
                        follow_invalidated = True
                    return not follow_invalidated

            def dispatch_locked():
                nonlocal deferred_start
                if action == 'start' and allowed is not None:
                    # 仅向声明支持的签名传参；旧同步替身保持无参兼容。
                    from inspect import signature
                    parameters = signature(fn).parameters
                    if 'guard' in parameters:
                        deferred_start = {'guard': allowed}
                        if perception_snapshot is not None and 'perception_snapshot' in parameters:
                            deferred_start['perception_snapshot'] = perception_snapshot
                        if recovery is not None:
                            if 'recovery' not in parameters:
                                raise ValueError('当前引擎不支持失败后继续')
                            deferred_start['recovery'] = recovery
                        if follow_launch is not None:
                            if 'recorded_follow' not in parameters:
                                raise ValueError('当前引擎不支持录制跟飞。')
                            deferred_start['recorded_follow'] = follow_launch.manifest()
                        return None
                if follow_launch is not None:
                    raise ValueError('当前引擎不支持录制跟飞。')
                if recovery_token is not None:
                    raise ValueError('当前引擎不支持失败后继续')
                return fn()

            if action == 'start':
                make_guard = getattr(self.runtime, 'start_guard', None)
                if callable(make_guard):
                    allowed = make_guard(allowed)
                if allowed is not None and not allowed():
                    return {'ok': False, 'error': '操作已取消'}
                with self._lock:
                    if recorded_start:
                        launch = self._recorded_follow_launch
                        if launch is None or not secrets.compare_digest(launch.token, launch_token):
                            raise ValueError('录制跟飞许可不存在或已用过，请重新检查。')
                        self._recorded_follow_launch = None  # 原子领取，失败也不能重用。
                        if (launch.map_id, launch.route_id) != (map_id, route_id):
                            raise ValueError('录制跟飞许可与地图或航线不匹配，请重新检查。')
                        self._recorded_follow_ready()
                        self._recorded_follow_current(launch)
                        follow_launch = launch
                        previous_allowed = allowed
                        allowed = lambda original=previous_allowed: ((original is None or original()) and follow_current())
                    else:
                        self._recorded_follow_launch = None  # 普通启动不能继承已确认的单次跟飞。
                # 先固定配置，再在锁外验证文件；停止命令不必等待模型哈希。
                with self._lock:
                    if self._start_resources_busy():
                        return {'ok': False, 'error': '运行资源正在准备，请完成或取消后再开始'}
                    start_state = self.runtime.snapshot()
                    task = self._task()
                    current = deepcopy(self._current_config(task, getattr(task, 'default_config', {}))) if task else None
                    if expected_patrol is not None:
                        if current is None:
                            raise ValueError('任务元数据未就绪')
                        if any(start_state.get(key) for key in ('paused', 'preparing', 'running', 'enabled')):
                            raise ValueError('巡航已启动，请先结束当前任务')
                        mid, route_ids = expected_patrol
                        current_mid, _ = self._resolve_task_map(current['地图'])
                        if (current_mid, current['巡航航线']) != expected_patrol:
                            raise ValueError('执行地图或路线选择已变化，请重新选择')
                        if (current['运行模式'], current['扫描方式']) != ('全地图巡航', '航点位巡航'):
                            raise ValueError('请先将配置切为全地图的航点位巡航模式')
                        self._validate_patrol_routes(mid, route_ids)
                        if current[SCHEME_CONFIG_KEY] == SCHEME_DEFAULT and current['校准策略'] != '大地图+小地图':
                            calibration = self.config_set('校准策略', '大地图+小地图')
                            if not calibration['ok']:
                                return calibration
                            current['校准策略'] = calibration['value']
                if recovery_token is not None:
                    prepare_recovery = getattr(self.runtime, 'prepare_recovery', None)
                    if (not callable(prepare_recovery) or getattr(self.runtime, 'simulate', False)
                            or current is None or any(start_state.get(k) for k in ('paused', 'preparing', 'running', 'enabled'))):
                        raise ValueError('当前状态不能恢复失败航线')
                    recovery = prepare_recovery(recovery_token, current)
                # 重复启动仍走原素材/分辨率门控，但不读取模型或改变方案快照。
                if current is not None and not any(start_state.get(key) for key in ('paused', 'preparing', 'running', 'enabled')):
                    scheme = current.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT)
                    if scheme == SCHEME_LEGACY:
                        raise ValueError('旧导航已停止支持，请选择推荐导航')
                    if scheme == SCHEME_RESERVED:
                        raise ValueError('预留导航暂不可用，请选择推荐导航')
                    if scheme not in (SCHEME_DEFAULT, SCHEME_AA):
                        raise ValueError('未知导航，请选择推荐导航')
                    mode, reference = perception_selection(current)
                    if current.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT) == SCHEME_AA:
                        self._experiment_start_identity(current)
                        if (current.get('巡航控制方式') != '转镜头 + W（实验）'
                                or current.get(BACKGROUND_CONFIG_KEY, False) is not False):
                            raise ValueError('推荐导航仅支持前台镜头＋W；小地图须为锁定方向')
                        if current.get('校准策略') not in ('大地图+小地图', '仅小地图'):
                            raise ValueError('推荐导航需要混合或小地图校准')
                        if any(current.get(key, False) is not False for key in ('B大角两阶段转向', 'B预测偏航恢复')):
                            raise ValueError('推荐导航不支持两阶段转向或预测恢复，请关闭对应实验选项')
                    if mode != PERCEPTION_EXISTING:
                        if current.get(SCHEME_CONFIG_KEY, SCHEME_DEFAULT) not in (SCHEME_DEFAULT, SCHEME_AA):
                            raise ValueError('发现识别试验仅支持推荐导航和基准导航')
                        from src.inference.local_models import resolve_selection
                        try:
                            perception_snapshot = resolve_selection(self.root, current, verify=True)
                        except Exception as exc:
                            return {'ok': False, 'error': f'{type(exc).__name__}: {self._perception_reason(exc)}'}
                    elif expected_perception is not None:
                        raise ValueError('发现识别方式已变化，请重新检查后开始')
                    frozen = perception_snapshot or {'mode': mode, 'model_ref': reference, 'fingerprint': None}
                    perception_guard = self._perception_start_guard(task, current, frozen)
                    previous_allowed = allowed
                    allowed = lambda: ((previous_allowed is None or previous_allowed()) and perception_guard())
            # 与列表写入串行，避免检查停止状态后同时由HTTP启动任务。
            with self._lock:
                if perception_snapshot is not None and expected_perception is not None and (
                        not isinstance(expected_perception, str)
                        or expected_perception != perception_snapshot['fingerprint']):
                    raise ValueError('发现识别模型已变化，请刷新模型状态后重新开始')
                if allowed is not None and not allowed():
                    return {'ok': False, 'error': '操作已取消'}
                if action == 'start':
                    simulated = bool(getattr(self.runtime, 'simulate', False))
                    if not simulated:
                        actual = getattr(self.runtime, 'task', None)
                        if actual is None:
                            return {'ok': False, 'error': '扫描任务尚未初始化'}
                        # 具体素材/尺寸错误优先于配置提示；这里只读校验，不排队或激活窗口。
                        for name in ('validate_detection_assets', 'validate_patrol_resolution'):
                            validator = getattr(actual, name, None)
                            if callable(validator):
                                validator()
                    if allowed is not None and not allowed():
                        return {'ok': False, 'error': '操作已取消'}
                    snapshot = self.runtime.snapshot()
                    if (snapshot.get('preparing') or (expected_patrol is not None and snapshot.get('paused'))
                            or (not snapshot.get('paused') and (snapshot.get('running') or snapshot.get('enabled')))):
                        return {'ok': False, 'error': '巡航已启动，请先结束当前任务'}
                if action == 'start' and not snapshot.get('paused'):
                    task = self._task()
                    if task is None:
                        return {'ok': False, 'error': '任务元数据未就绪'}
                    current = self._current_config(task, task.default_config)
                    _, world = self._resolve_task_map(current.get('地图'))
                    if not simulated:
                        failed = [row['text'] for row in self.gates()['rows'] if not row['ok']]
                        if failed:
                            return {'ok': False, 'error': '；'.join(failed)}
                        if allowed is not None and not allowed():
                            return {'ok': False, 'error': '操作已取消'}
                        validate = getattr(task, '_patrol_validate_scheme', None)
                        if callable(validate):
                            validate()
                        # 起飞方式默认采用“连续跳跃”（2次短按空格+1次0.5秒长按空格），不再弹窗阻塞首次启动；如需修改可在设置中切换。
                        # 与实际导航读取同一注册表；不使用浏览图或缩小后的显示图。
                        registry = getattr(task, '_registry', None)
                        if registry is not None:
                            world = registry.get(current.get('地图'))
                        if world is not None:
                            map_revision = getattr(self, 'map_revision', None)
                            map_to_check = (world, getattr(task, '_patrol_load_base_image', None))
                if allowed is not None and not allowed():
                    return {'ok': False, 'error': '操作已取消'}
                if map_to_check is None:
                    result = dispatch_locked()
            if map_to_check is not None:
                from skibo.live_setup import navigation_image_shape

                world, loader = map_to_check
                # 完整底图可达 8192×8192。锁外解码，停止与配置修改无需等待。
                image_ready = navigation_image_shape(world, load=loader) is not None
                with self._lock:
                    if allowed is not None and not allowed():
                        return {'ok': False, 'error': '操作已取消'}
                    if map_revision != getattr(self, 'map_revision', None):
                        return {'ok': False, 'error': '地图目录已变化，请重新开始'}
                    if self._start_resources_busy():
                        return {'ok': False, 'error': '运行资源正在准备，请完成或取消后再开始'}
                    snapshot = self.runtime.snapshot()
                    if any(snapshot.get(key) for key in ('paused', 'preparing', 'running', 'enabled')):
                        return {'ok': False, 'error': '巡航状态已变化，请重新开始'}
                    if not image_ready:
                        return {'ok': False, 'error': (f'所选地图“{world.name}”的底图缺失或无法解码；'
                                                       '请在“下载地图”中准备该底图，或选择已安装的地图。')}
                    allowed = lambda original=allowed: ((original is None or original())
                                                         and map_revision == getattr(self, 'map_revision', None))
                    result = dispatch_locked()
            if deferred_start is not None:
                # 真引擎先登记 preparing 再复核 guard；后续校验/排队不持有 API 写锁。
                result = fn(**deferred_start)
            if result is False:
                return {'ok': False, 'error': '引擎未接受此操作，请检查任务就绪状态'}
            if action == 'start':
                # 巡航开始后自动关闭常驻扫描和自动刷新，避免冲突与性能开销；保留常驻覆盖半径偏好待重新开启时恢复。
                try:
                    with self._lock:
                        cur_prefs = self._preferences.read()
                        if cur_prefs.get('persistent_scan') or cur_prefs.get('persistent_auto_refresh'):
                            self._preferences.patch({'persistent_scan': False, 'persistent_auto_refresh': False})
                            self._manual_preference_generation += 1
                            if getattr(self, '_manual', None) is not None:
                                self._manual.set_scan_enabled(False)
                                self._manual.set_auto_refresh(False)
                except Exception:
                    pass
            return {'ok': True, 'action': action}
        except Exception as exc:
            # 默认链路保留素材、分辨率等原门控原因；模型文件错误在解析处单独脱敏。
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}


    def _gather_store(self):
        from src.tasks.gathering import GatherStore
        return GatherStore(self.root)

    def gathering_state(self, map_id: str | None = None) -> dict:
        store = self._gather_store()
        return {'ok': True, 'readonly': self.readonly,
                'config': store.load_config(), 'summary': store.summary(map_id or None)}

    def update_gathering_config(self, patch: dict) -> dict:
        if self.readonly:
            return {'ok': False, 'error': '只读模式不能修改采集识别设置'}
        try:
            store = self._gather_store()
            config = store.save_config(patch if isinstance(patch, dict) else {})
            return {'ok': True, 'config': config}
        except ValueError as exc:
            return {'ok': False, 'error': str(exc)}

    def clear_gathering_records(self) -> dict:
        if self.readonly:
            return {'ok': False, 'error': '只读模式不能清空采集记录'}
        store = self._gather_store()
        store.clear_records()
        return {'ok': True, 'summary': store.summary()}

    def window_state(self):
        """原生窗口当前是否最大化；浏览器/服务模式下明确声明没有窗口。"""
        if self.desktop_chrome is None:
            return {'ok': False, 'maximized': False, 'error': '当前为浏览器页面，没有原生窗口'}
        return self.desktop_chrome.state()

    def window_command(self, action):
        if self.desktop_chrome is None:
            return {'ok': False, 'error': '当前为浏览器页面，没有原生窗口'}
        try:
            return self.desktop_chrome.command(action)
        except Exception as exc:
            return {'ok': False, 'error': str(exc)}

    def restart_app(self) -> dict:
        """用户显式请求的重启：不写用户数据，仅冻结 EXE 支持自动重启。

        流程：先以 DETACHED 方式启动冻结 EXE 自身（--data-root 指向当前数据根，
        不继承令牌/构建/会话环境变量），成功后才调用桌面层注册的 on_restart 钩子
        受控关闭当前进程；源码模式或无钩子宿主一律拒绝，只提示手动重启，不启动进程。
        """
        if not getattr(sys, 'frozen', False):
            return {'ok': False, 'error': '当前以源码方式运行，请手动重启软件使新资源生效。'}
        hook = getattr(self, 'on_restart', None)
        if not callable(hook):
            # 无桌面层宿主（如纯服务进程）不启动新实例，避免留下无人管理的进程。
            return {'ok': False, 'error': '当前会话未注册自动重启，请手动退出并重新打开软件。'}
        resource_setup = getattr(self, '_resource_setup', None)
        if resource_setup is not None and resource_setup.status()['status'] in ('running', 'cancelling'):
            return {'ok': False, 'error': '运行资源正在准备，请完成或取消后再重启'}
        executable = Path(sys.executable).resolve()
        env = {key: value for key, value in os.environ.items() if key not in RESTART_STRIPPED_ENV}
        command = [str(executable), '--data-root', str(self.root)]
        detached = {'creationflags': subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP} \
            if os.name == 'nt' else {'start_new_session': True}
        try:
            subprocess.Popen(command, cwd=str(executable.parent), env=env, close_fds=True, **detached)
        except OSError as exc:
            return {'ok': False, 'error': f'重启进程启动失败：{exc}'}
        try:
            hook()  # 桌面层在后台线程受控关闭；先返回本响应，再销毁窗口。
        except Exception as exc:
            return {'ok': False, 'error': f'已启动新实例，但关闭当前软件失败：{exc}。请手动退出。'}
        return {'ok': True, 'restarting': True, 'message': '已启动新实例，正在关闭当前软件。'}
