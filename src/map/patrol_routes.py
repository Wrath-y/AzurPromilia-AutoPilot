"""Validated user-authored routes shared by the offline viewer and navigation.

Only explicit saves write the store. Corrupt/unknown schemas are never replaced.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
import threading
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from src.map.daily_patrol import map_identity, segment_allowed
from src.map.input_track import number as track_number, validate_input_track
from src.map.route_actions import MAX_ACTIONS, RouteAction, validate_actions

DEFAULT_PATH = Path(__file__).resolve().parents[2] / 'special_kibo_outputs/patrol_routes.json'
#: 出厂默认航线：新芽山谷(100) 100001-100012，弗利斯城邦(101) 101001-101012（兼容旧版 101-112 / 201-212，
#: 不可删除；可原位编辑保存，重置时从基线还原）。
MAP_CODES = {'sprout_valley': 100, 'felis': 101}
DEFAULT_ROUTE_IDS = frozenset(
    [str(n) for n in range(100001, 100013)] + [str(n) for n in range(101001, 101013)]
    + [str(n) for n in range(201, 213)] + [str(n) for n in range(101, 113)]
    + [f'qs-felis-{n:03d}' for n in range(1, 10)] + [f'qs-sv-{n:03d}' for n in range(1, 9)]
)
_BASELINE_PATH = DEFAULT_PATH.with_name('patrol_routes_baseline.json')
MAX_ROUTE_DOCUMENT_BYTES = 4 * 1024 * 1024
_LOCK = threading.RLock()
# list_routes 校验结果按（文件版本, 地图对象）缓存：实时地图每秒轮询，逐条航线对 384 顶点边界
# 校验约 1.6 秒纯 Python，会抢 GIL 把巡航控制环拖过 1.8 秒看门狗。本进程写入时整体清空。
_LISTED = {}
_ID = re.compile(r'^[A-Za-z0-9_-]{1,80}$')


class RouteError(ValueError):
    """校验失败保持原异常文字，并附加可定位的安全结构化信息。"""
    def __init__(self, message, *, issues=None):
        super().__init__(message)
        self.issues = issues or [{'code': 'route_invalid', 'message': str(message)}]



# 只保存录制/编辑的 Shift 区间。巡航动作分派不读取这个字段。
SPRINT_KEYS = ('W', 'A', 'S', 'D', 'Space', 'Ctrl')
MAX_SPRINT_INTERVALS = 4096


@dataclass(frozen=True)
class SprintInterval:
    offset_seconds: float
    duration_seconds: float
    keys: tuple[str, ...]

    def to_dict(self):
        return dict(offset_seconds=self.offset_seconds, duration_seconds=self.duration_seconds, keys=list(self.keys))


@dataclass(frozen=True)
class DepartureRef:
    """目录标识不依赖本地化显示名；同一张图的同类坐标必须唯一。"""
    map_id: str
    kind: str
    x: float
    y: float

    def to_dict(self):
        return dict(map_id=self.map_id, kind=self.kind, x=self.x, y=self.y)

    def resolve(self, world_map):
        if self.map_id != map_identity(world_map):
            return None
        catalog = world_map.teleports if self.kind == 'teleport' else world_map.bosses
        hits = [tp for tp in catalog if (tp['x'], tp['y']) == (self.x, self.y)]
        return hits[0] if len(hits) == 1 else None


@dataclass(frozen=True)
class RouteWaypoint:
    """Arrival action metadata, not an absolute height or an immediate input.

    After reaching this waypoint, before flying the NEXT leg: positive seconds
    hold Space (ascent), negative seconds hold Ctrl (descent), zero does nothing.
    ``ground_arrival`` marks the leg ARRIVING at this waypoint as ground travel
    (陆行)：the character walks it without taking off (multiplayer zones such as
    Felis City forbid flight); takeoff happens only when the NEXT leg is a
    flight leg. The defaulted fields are appended to preserve legacy positional
    constructors; schema-1 routes without them remain valid and require no
    on-disk migration.
    """
    waypoint_id: str
    x: float
    y: float
    name: str = ''
    must_reach: bool = False
    altitude_seconds: float = 0.0
    ground_arrival: bool = False
    #: 陆行段（ground_arrival）开始前若仍在飞：按 T 退出飞行后等多少秒落地。默认 0。
    landing_seconds: float = 0.0
    altitude_mode: str | None = None
    sprint_intervals: tuple[SprintInterval, ...] = ()
    departure_ref: DepartureRef | None = None
    recording_gap_before: bool = False
    track_t: float | None = None
    actions: tuple[RouteAction, ...] = ()
    #: 到达该航点后按 F 采集的时长（秒）；0 表示不采集。支持普通线路与录制线路。
    gather_seconds: float = 0.0
    gather_item: str = ''
    #: 到达该航点后执行自动刷怪战斗循环的时长（秒）；0 表示不刷怪。
    farm_seconds: float = 0.0
    #: 刷怪模式：'orbit'（聚集区转圈刷怪）或 'spot'（定点刷怪）。
    farm_mode: str = ''
    #: 可自选循环战斗动作序列（如 ('e', 'r', 'lmb', 'lmb', 'lmb')）。
    farm_actions: tuple[str, ...] = ()
    farm_target: str = ''


def effective_altitude_mode(seconds, mode=None):
    """仅推导航点意图；不改原草稿，运行时仍须满足飞行条件。"""
    return mode if mode is not None else ('smooth' if 0 < abs(seconds) <= 3 else 'stop')


#: 落地等待上限（秒）。
LANDING_SECONDS_MAX = 10.0
#: 单次按 F 采集时长上限（秒）。
GATHER_SECONDS_MAX = 30.0
#: 单航点自动刷怪时长上限（秒）。
FARM_SECONDS_MAX = 180.0
FARM_MODES = frozenset(('orbit', 'spot'))
FARM_ACTION_TOKENS = frozenset(('lmb', 'e', 'r', 'f', '1', '2', '3'))


def is_recorded_path(route_id, follow_mode=None):
    return follow_mode == 'recorded_path' or bool(re.fullmatch(r'rec-[0-9a-f]{12}-(?:all|[1-9][0-9]*)', route_id or ''))


@dataclass(frozen=True)
class PatrolRoute:
    route_id: str
    name: str
    waypoints: tuple[RouteWaypoint, ...]
    follow_mode: str | None = None
    input_track: dict | None = None
    departure_input: str | None = None
    departure_input_digest: str | None = None
    actions_version: int | None = None
    recorded_edit: dict | None = None
    recorded_vertical: dict | None = None
    macro_track: dict | None = None

    @property
    def recorded_path(self):
        return (self.input_track is not None or self.macro_track is not None
                or is_recorded_path(self.route_id, self.follow_mode))

    @property
    def positions(self):
        return [(p.x, p.y) for p in self.waypoints]

    def to_dict(self):
        return {'id': self.route_id, 'name': self.name,
                **({'input_track': deepcopy(self.input_track)} if self.input_track is not None else {}),
                **({'macro_track': deepcopy(self.macro_track)} if self.macro_track is not None else {}),
                **({'departure_input':self.departure_input, 'departure_input_digest':self.departure_input_digest}
                   if self.departure_input else {}),
                **({'follow_mode': self.follow_mode} if self.follow_mode else {}),
                **({'actions_version': self.actions_version} if self.actions_version is not None else {}),
                **({'recorded_edit': deepcopy(self.recorded_edit)} if self.recorded_edit is not None else {}),
                **({'recorded_vertical': deepcopy(self.recorded_vertical)} if self.recorded_vertical is not None else {}),
                'waypoints': [
            {'id': p.waypoint_id, 'x': p.x, 'y': p.y, 'name': p.name,
             'must_reach': p.must_reach, 'altitude_seconds': p.altitude_seconds,
             'ground_arrival': p.ground_arrival, 'landing_seconds': p.landing_seconds,
             **({'actions': [action.to_dict() for action in p.actions]} if self.actions_version is not None else {}),
             **({'track_t': p.track_t} if p.track_t is not None else {}),
             **({'departure_ref': p.departure_ref.to_dict()} if p.departure_ref else {}),
             **({'recording_gap_before': True} if p.recording_gap_before else {}),
             **({'altitude_mode': p.altitude_mode} if p.altitude_mode is not None else {}),
             **({'sprint_intervals': [item.to_dict() for item in p.sprint_intervals]} if p.sprint_intervals else {}),
             **({'gather_seconds': p.gather_seconds} if p.gather_seconds > 0 else {}),
             **({'gather_item': p.gather_item} if p.gather_item else {}),
             **({'farm_seconds': p.farm_seconds} if p.farm_seconds > 0 else {}),
             **({'farm_mode': p.farm_mode} if p.farm_mode else {}),
             **({'farm_actions': list(p.farm_actions)} if p.farm_actions else {}),
             **({'farm_target': p.farm_target} if p.farm_target else {})}
            for p in self.waypoints]}


def plan_authored_departure(route, world_map, units):
    """单航线、全图与重试共用同一份运行投影；不迁移用户库。"""
    first = route.waypoints[0]
    ref = first.departure_ref
    if (ref is None and route.recorded_path and first.must_reach and not first.ground_arrival
            and not first.altitude_seconds and not first.landing_seconds and not first.sprint_intervals
            and re.fullmatch(r'wp-[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}', first.waypoint_id)
            and route.waypoints[1].waypoint_id == 'w1'):
        # 旧编辑器插入的空动作 UUID 点 + 录制首样本，不靠显示名或接近程度解除必达。
        for kind, prefix in (('teleport', 'TP · '), ('boss', 'Boss · ')):
            candidate = DepartureRef(map_identity(world_map), kind, first.x, first.y)
            if first.name.startswith(prefix) and candidate.resolve(world_map) is not None:
                ref = candidate
                break
    entries = []
    for p in route.to_dict()['waypoints']:
        p.update(point_id=p.pop('id'), kind='waypoint')
        if route.actions_version is not None:
            p['_actions_version'] = route.actions_version
        entries.append(p)
    if ref is not None:
        target = ref.resolve(world_map)
        if target is None:
            raise RouteError('传送出发点已不在本图目录中')
        entries[0]['departure_ref'] = ref.to_dict()
        return entries, dict(target, catalog_kind=ref.kind, catalog_map_id=ref.map_id)
    start = (first.x, first.y)
    candidates = [tp for tp in [*world_map.teleports, *world_map.bosses]
                  if math.dist((tp['x'], tp['y']), start) <= 500 * units
                  and segment_allowed((tp['x'], tp['y']), start, world_map)]
    return entries, min(candidates, key=lambda tp: math.dist((tp['x'], tp['y']), start), default=None)


def consume_departure(task, route, origin, error, record_pass):
    """只消费有身份的目录标记和有独立实测的原始录制起点；不按半径批量收点。"""
    from src.map.wasd_navigation import NavigationError
    teleport = task._first_report.get('teleport', {})
    tp = teleport.get('target', {})
    first = route[0]
    ref = first.get('departure_ref')
    if ref is None:
        # 旧航线首点既有 2 世界单位容差、可用缓存；不外推到必达点或任何后续点。
        xy = (tp.get('x'), tp.get('y'))
        if (first.get('must_reach') or not all(type(v) in (float, int) and math.isfinite(v) for v in xy)
                or math.dist((first['x'], first['y']), xy) > 2.):
            return 0
        count = 1
    else:
        # 明确的目录标记不是可追逐的世界目标；身份/落点不确定时停下，不退回追图标。
        from src.map.tp_arrival import matches
        current_minimap = matches(task, origin, error)
        if ((ref['map_id'], ref['kind'], ref['x'], ref['y']) !=
                (tp.get('catalog_map_id'), tp.get('catalog_kind'), tp.get('x'), tp.get('y'))
                or ref['map_id'] != getattr(task, '_patrol_map_id', None)
                or origin.context != getattr(task, '_wasd_context', None)
                or teleport.get('landing_frame_id') != origin.frame_id
                or not (current_minimap or teleport.get('arrival_visual_verified') is True and origin.verified
                        and origin.source == 'bigmap_player_marker')
                or not math.isfinite(error) or error < 0):
            raise NavigationError('传送出发点身份或本次实测落点未确认；不追图标、不执行出发动作')
        count = 1
        if len(route) > 2 and getattr(task, '_patrol_recorded_path', False):
            w1 = route[1]
            if (w1['point_id'] == 'w1' and not w1.get('must_reach') and not w1.get('ground_arrival')
                    and not w1.get('recording_gap_before') and not route[2].get('ground_arrival')):
                distance = math.dist(origin.position.as_tuple(), (w1['x'], w1['y']))
                # 位置中心与误差盘同时满足；若中心就在起点但实测过宽，不把它交给宽松普通到点门。
                if distance <= 2 * task._patrol_units:
                    if distance + error > 6 * task._patrol_units:
                        raise NavigationError('录制起点落点误差过大；不执行出发动作')
                    count = 2
    for index in range(count):
        entry = route[index]
        task._patrol_budget()
        defer_smooth = (
            index == 0
            and getattr(task, '_patrol_aa_takeoff_smooth_supported', False)
            and effective_altitude_mode(entry.get('altitude_seconds', 0.), entry.get('altitude_mode')) == 'smooth'
            and float(entry.get('altitude_seconds', 0.) or 0.) != 0.
            and len(route) > 1
            and not route[1].get('ground_arrival')
            and not entry.get('must_reach')
        )
        if defer_smooth:
            total_smooth = float(entry['altitude_seconds'])
            # 起飞先做 1.5s 原地短拉起（约 +11.5m）避开 TP 点周边树冠，剩余爬升折算后转好方向再边飞边升
            pop_stop = 1.5 if total_smooth > 2.5 else 0.0
            if pop_stop > 0.0:
                pop_entry = dict(entry, altitude_seconds=pop_stop, altitude_mode='stop')
                task._patrol_waypoint_altitude(pop_entry, index, origin.position, brake=False)
                task._patrol_altitude_done.discard(index)
                rem_smooth = round(max(0.0, total_smooth - (pop_stop / 0.71)), 1)
            else:
                rem_smooth = total_smooth
            if rem_smooth >= 0.4:
                task._patrol_deferred_takeoff_climb = dict(
                    index=0,
                    waypoint_id=entry['point_id'],
                    seconds=rem_smooth,
                    pop_stop_seconds=pop_stop,
                )
                task.log_info(
                    f"waypoint 0: popped {pop_stop:g}s above TP trees, deferring smooth takeoff climb "
                    f"({rem_smooth:+g}s) until heading aligned to waypoint 1",
                    notify=True,
                )
            else:
                task._patrol_altitude_done.add(index)
        else:
            task._patrol_waypoint_altitude(entry, index, origin.position, brake=False)
        task._patrol_budget()
        record_pass(dict(point_id=entry['point_id'], kind='tp_departure' if index == 0 else 'recorded_departure_action'))
    return count


def _text(value, identifier=False):
    if not isinstance(value, str) or len(value) > 160 or (identifier and not _ID.fullmatch(value)):
        raise RouteError('航线名称或 ID 无效')
    return value


def _sprint_intervals(raw, remaining):
    if not isinstance(raw, list) or len(raw) > remaining:
        raise ValueError('Shift 区间数量超限或格式不是列表')
    result = []
    for interval in raw:
        if not isinstance(interval, dict) or set(interval) != {'offset_seconds', 'duration_seconds', 'keys'}:
            raise ValueError('Shift 区间需包含起始偏移、持续秒数和同时按住的键')
        start, duration, keys = (interval[k] for k in ('offset_seconds', 'duration_seconds', 'keys'))
        if (type(start) not in (float, int) or not 0 <= start <= 1800
                or type(duration) not in (float, int) or not 0 < duration <= 1800):
            raise ValueError('Shift 起始偏移须在 0～1800 秒内，持续时长须大于 0 且不超过 1800 秒')
        if (not isinstance(keys, list) or len(keys) > len(SPRINT_KEYS) or any(k not in SPRINT_KEYS for k in keys)
                or len(set(keys)) != len(keys)):
            raise ValueError('Shift 组合键只接受不重复的 W/A/S/D/Space/Ctrl')
        result.append(SprintInterval(float(start), float(duration), tuple(k for k in SPRINT_KEYS if k in keys)))
    return tuple(result)


def validate_route(data, world_map=None):
    def fail(message, code, explanation, **context):
        raise RouteError(message, issues=[{'code': code, 'message': explanation, **context}])
    if not isinstance(data, dict):
        fail('Route must be an object', 'route_type', '航线必须是对象。')
    try:
        identity = _text(data.get('id'), True)
    except RouteError:
        fail('航线名称或 ID 无效', 'route_id', '航线ID无效。', field='id')
    try:
        name = _text(data.get('name', ''))
    except RouteError:
        fail('航线名称或 ID 无效', 'route_name', '航线名称须为160字以内的文本。', field='name')
    follow_mode = data.get('follow_mode')
    if 'follow_mode' in data and follow_mode != 'recorded_path':
        fail('未知的跟随方式', 'follow_mode', '手飞录制航线可设为 recorded_path；普通航线请省略此字段。', field='follow_mode')
    points = data.get('waypoints')
    if not isinstance(points, list) or not 2 <= len(points) <= 2048:
        fail('Route requires 2–2048 waypoints', 'waypoint_count', '航线需要2～2048个航点。', field='waypoints')
    track = None
    if 'input_track' in data:
        try:
            track = validate_input_track(data['input_track'])
        except ValueError as exc:
            fail(str(exc), 'input_track', str(exc), field='input_track')
    actions_version = data.get('actions_version')
    if 'actions_version' in data and (type(actions_version) is not int or actions_version != 1):
        fail('未知动作版本。', 'actions_version', '仅支持动作版本1。', field='actions_version')
    if track is not None and actions_version is not None:
        fail('录制动作由原输入轨或派生进度调度。', 'track_action_conflict', '录制不能叠加普通到点动作。')
    sample_times = {s['t'] for s in track['samples']} if track is not None else set()
    previous_t = -1
    result, ids = [], set()
    action_ids, remaining_actions = set(), MAX_ACTIONS
    remaining_intervals = MAX_SPRINT_INTERVALS
    for index, p in enumerate(points):
        context = {'waypoint_index': index}
        if not isinstance(p, dict):
            fail('Invalid waypoint', 'waypoint_type', f'第{index+1}个航点必须是对象。', **context)
        try:
            pid = _text(p.get('id'), True)
        except RouteError:
            fail('航线名称或 ID 无效', 'waypoint_id', f'第{index+1}个航点的ID无效。', field='id', **context)
        context['waypoint_id'] = pid
        if pid in ids:
            fail('Duplicate waypoint ID', 'duplicate_waypoint_id', f'第{index+1}个航点的ID与前面的航点重复。', field='id', **context)
        ids.add(pid)
        for key in ('x', 'y'):
            if isinstance(p.get(key), bool) or not isinstance(p.get(key), (int, float)) or not -1e12 <= p[key] <= 1e12 or not math.isfinite(p[key]):
                fail('Coordinates must be finite numbers', 'coordinate_range', f'第{index+1}个航点的{key.upper()}须为绝对值不超过10¹²的有限数。', field=key, **context)
        must_reach = p.get('must_reach', False)
        if must_reach is None:
            must_reach = False
        if not isinstance(must_reach, bool):
            fail('must_reach must be a boolean', 'must_reach_type', f'第{index+1}个航点的必达标记须为布尔值。', field='must_reach', **context)
        altitude_seconds = p.get('altitude_seconds', 0.0)
        if (isinstance(altitude_seconds, bool) or not isinstance(altitude_seconds, (int, float))
                or not -15 <= altitude_seconds <= 15 or not math.isfinite(altitude_seconds)):
            fail('altitude_seconds must be a finite number in [-15, 15] seconds (not boolean)', 'altitude_range', f'第{index+1}个航点的升降秒数须在−15～15之间。', field='altitude_seconds', **context)
        altitude_mode = p.get('altitude_mode')
        if 'altitude_mode' in p and altitude_mode not in ('stop', 'smooth'):
            fail('altitude_mode must be stop or smooth', 'altitude_mode_value',
                 f'第{index+1}个航点的升降方式须为 stop 或 smooth；自动方式请省略该字段。',
                 field='altitude_mode', **context)
        ground_arrival = p.get('ground_arrival', False)
        if ground_arrival is None:
            ground_arrival = False
        if not isinstance(ground_arrival, bool):
            fail('ground_arrival must be a boolean', 'ground_arrival_type', f'第{index+1}个航点的到达方式标记须为布尔值。', field='ground_arrival', **context)
        if index == 0 and ground_arrival:
            # 首点为传送起点没有入段，自动归零避免巡航落地后触发非法陆行报错
            ground_arrival = False
        landing_seconds = p.get('landing_seconds', 0.0)
        if landing_seconds is None:
            landing_seconds = 0.0
        if (isinstance(landing_seconds, bool) or not isinstance(landing_seconds, (int, float))
                or not math.isfinite(landing_seconds) or not 0 <= landing_seconds <= LANDING_SECONDS_MAX):
            fail(f'landing_seconds must be a finite number in [0, {LANDING_SECONDS_MAX:g}] seconds',
                 'landing_range', f'第{index+1}个航点的落地等待须在0～{LANDING_SECONDS_MAX:g}秒之间。',
                 field='landing_seconds', **context)
        try:
            point_name = _text(p.get('name', ''))
        except RouteError:
            fail('航线名称或 ID 无效', 'waypoint_name', f'第{index+1}个航点的名称须为160字以内的文本。', field='name', **context)
        try:
            intervals = _sprint_intervals(p['sprint_intervals'], remaining_intervals) if 'sprint_intervals' in p else ()
        except ValueError as exc:
            fail(str(exc), 'sprint_intervals', str(exc), field='sprint_intervals', **context)
        remaining_intervals -= len(intervals)
        gap = p.get('recording_gap_before', False)
        if type(gap) is not bool:
            fail('录制缺口标记须为布尔值', 'recording_gap_before', '录制缺口标记须为布尔值。', field='recording_gap_before', **context)
        ref = None
        if 'departure_ref' in p:
            raw = p['departure_ref']
            if (index != 0 or must_reach or ground_arrival or gap or not isinstance(raw, dict)
                    or set(raw) != {'map_id', 'kind', 'x', 'y'} or raw['kind'] not in ('teleport', 'boss')
                    or not isinstance(raw['map_id'], str) or not 0 < len(raw['map_id']) <= 160
                    or any(type(raw[k]) not in (int, float) or raw[k] != p[k] for k in ('x', 'y'))):
                fail('传送出发点引用无效', 'departure_ref', '出发点须为首点、非必达，其坐标须与本图 TP / Boss 引用完全一致。', field='departure_ref', **context)
            ref = DepartureRef(**raw)
            if world_map is not None and ref.resolve(world_map) is None:
                fail('未找到唯一的本图目录点', 'departure_catalog', '出发点与当前地图的 TP / Boss 目录不符。', field='departure_ref', **context)
        track_t = p.get('track_t')
        if 'track_t' in p:
            if (ref is not None or track is None or not track_number(track_t, 0, track['duration'])
                    or track_t <= previous_t or track_t not in sample_times):
                fail('航点时间必须按顺序引用原始样本，传送标记不占时间。', 'track_t', '无效的原始样本时间。', field='track_t', **context)
            previous_t = track_t
        actions = ()
        if 'actions' in p:
            if actions_version != 1:
                fail('动作列表需要明确版本。', 'actions_version', '请声明动作版本1。', field='actions', **context)
            try:
                actions = validate_actions(p['actions'], action_ids, remaining_actions)
            except ValueError as exc:
                fail(str(exc), 'route_actions', str(exc), field='actions', **context)
            remaining_actions -= len(actions)
        if actions_version is not None and (altitude_seconds or landing_seconds or altitude_mode is not None):
            fail('独立动作不能与旧升降／落地字段重复。', 'legacy_action_conflict', '独立动作线路请清空旧动作字段。', **context)
        if track is not None and (altitude_seconds or landing_seconds or intervals or altitude_mode is not None or actions):
            fail('输入轨已是动作来源，不能再叠加航点升降、落地等待或冲刺动作。', 'track_action_conflict', '动作来源冲突。', **context)
        gather_seconds = p.get('gather_seconds', 0.0)
        if gather_seconds is None:
            gather_seconds = 0.0
        if (isinstance(gather_seconds, bool) or not isinstance(gather_seconds, (int, float))
                or not math.isfinite(gather_seconds) or not 0 <= gather_seconds <= GATHER_SECONDS_MAX):
            fail(f'gather_seconds must be a finite number in [0, {GATHER_SECONDS_MAX:g}] seconds',
                 'gather_range', f'第{index+1}个航点的采集时长须在0～{GATHER_SECONDS_MAX:g}秒之间。',
                 field='gather_seconds', **context)
        gather_item = p.get('gather_item', '') or ''
        if not isinstance(gather_item, str) or len(gather_item.strip()) > 80:
            fail('gather_item must be a string up to 80 chars', 'gather_item',
                 f'第{index+1}个航点的采集物名称须为80字以内文本。', field='gather_item', **context)
        gather_item = gather_item.strip() if gather_seconds > 0 else ''
        farm_seconds = p.get('farm_seconds', 0.0)
        if farm_seconds is None:
            farm_seconds = 0.0
        if (isinstance(farm_seconds, bool) or not isinstance(farm_seconds, (int, float))
                or not math.isfinite(farm_seconds) or not 0 <= farm_seconds <= FARM_SECONDS_MAX):
            fail(f'farm_seconds must be a finite number in [0, {FARM_SECONDS_MAX:g}] seconds',
                 'farm_seconds', f'第{index+1}个航点的刷怪时长须在 0~{FARM_SECONDS_MAX:g} 秒之间。',
                 field='farm_seconds', **context)
        farm_mode = str(p.get('farm_mode', '') or '').strip().lower()
        if farm_seconds > 0:
            if not farm_mode:
                farm_mode = 'orbit'
            elif farm_mode not in FARM_MODES:
                fail('farm_mode must be orbit or spot', 'farm_mode',
                     f'第{index+1}个航点的刷怪模式仅支持 orbit（转圈）或 spot（定点）。',
                     field='farm_mode', **context)
        else:
            farm_mode = ''
        raw_farm_actions = p.get('farm_actions')
        farm_actions: tuple[str, ...] = ()
        if farm_seconds > 0 and raw_farm_actions is not None:
            if not isinstance(raw_farm_actions, list) or len(raw_farm_actions) > 24:
                fail('farm_actions must be a list of up to 24 actions', 'farm_actions',
                     f'第{index+1}个航点的战斗动作列表最多 24 步。', field='farm_actions', **context)
            cleaned_actions = []
            for tok in raw_farm_actions:
                val = str(tok or '').strip().lower()
                if val not in FARM_ACTION_TOKENS:
                    fail(f'unsupported farm action: {tok}', 'farm_actions',
                         f'第{index+1}个航点包含不支持的战斗动作：{tok}。', field='farm_actions', **context)
                cleaned_actions.append(val)
            farm_actions = tuple(cleaned_actions)
        farm_target = p.get('farm_target', '') or ''
        if not isinstance(farm_target, str) or len(farm_target.strip()) > 80:
            fail('farm_target must be a string up to 80 chars', 'farm_target',
                 f'第{index+1}个航点的刷怪目标名称须为80字以内文本。', field='farm_target', **context)
        farm_target = farm_target.strip() if farm_seconds > 0 else ''
        result.append(RouteWaypoint(pid, float(p['x']), float(p['y']), point_name, must_reach, float(altitude_seconds),
                                    ground_arrival, float(landing_seconds), altitude_mode, intervals, ref, gap, track_t,
                                    actions, float(gather_seconds), gather_item,
                                    float(farm_seconds), farm_mode, farm_actions, farm_target))
    mode, digest = data.get('departure_input'), data.get('departure_input_digest')
    if 'departure_input' in data or 'departure_input_digest' in data:
        from src.map.input_origin import departure_digest
        try:
            if mode != 'ground_space_confirmed' or type(digest) is not str or digest != departure_digest(data):
                raise ValueError('输入轨或传送点的地面起飞确认已失效，请重新确认。')
        except ValueError as exc:
            fail(str(exc), 'departure_input', str(exc), field='departure_input')
    edit = None
    if 'recorded_edit' in data:
        from src.map.recorded_route_edit import canonical_edit
        try:
            edit = canonical_edit(track, points, data['recorded_edit'])
        except ValueError as exc:
            fail(str(exc), 'recorded_edit', str(exc), field='recorded_edit')
    vertical = None
    if 'recorded_vertical' in data:
        from src.map.recorded_vertical import canonical_vertical
        try:
            vertical = canonical_vertical(track, data['recorded_vertical'])
        except ValueError as exc:
            fail(str(exc), 'recorded_vertical', str(exc), field='recorded_vertical')
    macro_track = None
    if 'macro_track' in data and data['macro_track'] is not None:
        raw_macro = data['macro_track']
        if not isinstance(raw_macro, dict) or not isinstance(raw_macro.get('events'), list):
            fail('按键宏数据格式无效', 'macro_track', '按键宏必须包含有效的事件列表。', field='macro_track')
        macro_track = deepcopy(raw_macro)
    route = PatrolRoute(identity, name, tuple(result), follow_mode, track, mode, digest,
                        actions_version, edit, vertical, macro_track)
    if len(json.dumps(route.to_dict(), ensure_ascii=False, separators=(',', ':')).encode('utf-8')) > MAX_ROUTE_DOCUMENT_BYTES:
        fail('航线 JSON 超过 4 MiB。', 'route_size', '请按原始分段导出，不会截断输入轨。')
    if world_map is not None:
        for index, (a, b) in enumerate(zip(route.positions, route.positions[1:])):
            if not segment_allowed(a, b, world_map):
                fail('路线越过地图边界或禁区；请增加绕行航点', 'segment_outside', f'第{index+1}段（航点{index+1}到{index+2}）越过边界或禁区。',
                     segment_index=index, waypoint_index=index+1, waypoint_id=result[index+1].waypoint_id,
                     start_waypoint_id=result[index].waypoint_id, end_waypoint_id=result[index+1].waypoint_id)
    return route


def parse_route_document(data, map_id, world_map=None):
    """校验版本化航线文档或裸航线，只生成导入草稿。"""
    if not isinstance(data, dict):
        raise RouteError('路线 JSON 必须是对象。')
    raw = data
    if 'schema_version' in data or 'route' in data:
        if type(data.get('schema_version')) is not int or data['schema_version'] not in (1, 2, 3):
            raise RouteError('仅支持 schema_version 1、2 或 3。')
        if isinstance(data.get('route'), dict):
            has_vertical = 'recorded_vertical' in data['route']
            if has_vertical and data['schema_version'] < 3:
                raise RouteError('录制升降编辑需要 schema_version 3。')
            if not has_vertical and data['schema_version'] == 3:
                raise RouteError('schema_version 3 文档缺少录制升降编辑。')
        if data['schema_version'] == 1 and isinstance(data.get('route'), dict) and any(
                key in data['route'] for key in ('actions_version', 'recorded_edit')):
            raise RouteError('独立动作和派生录制需要 schema_version 2。')
        if data.get('map_id') != map_id:
            raise RouteError('map_id 必须与当前地图相同。')
        raw = data.get('route')
    if not isinstance(raw, dict):
        raise RouteError('route 必须是航线对象。')
    # 旧版导入允许这些可选字段为 null；只规范化副本，不改调用方数据。
    normalized = dict(raw)
    if normalized.get('name') is None:
        normalized['name'] = ''
    if isinstance(raw.get('waypoints'), list):
        normalized['waypoints'] = []
        for point in raw['waypoints']:
            if isinstance(point, dict):
                point = dict(point)
                for key, default in (('name', ''), ('must_reach', False),
                                     ('altitude_seconds', 0.0), ('ground_arrival', False),
                                     ('landing_seconds', 0.0)):
                    if point.get(key) is None:
                        point[key] = default
            normalized['waypoints'].append(point)
    return validate_route(normalized, world_map).to_dict()


def _route_source(path):
    """用户库优先；全新目录只读回退基线，不创建或覆盖用户文件。"""
    if path.exists():
        return path
    local = path.with_name('patrol_routes_baseline.json')
    if local.is_file():
        return local
    if getattr(sys, 'frozen', False):
        bundled = Path(sys._MEIPASS) / 'special_kibo_outputs/patrol_routes_baseline.json'
        if bundled.is_file():
            return bundled
    return path


def _read(path):
    path = _route_source(path)
    if not path.exists():
        return {'schema_version': 1, 'maps': {}}
    try:
        if path.stat().st_size > 16 * 1024 * 1024:
            raise RouteError('航线库文件过大')
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or type(data.get('schema_version')) is not int or data.get('schema_version') != 1 or not isinstance(data.get('maps'), dict):
            raise RouteError('不支持的航线数据结构')
        for key, state in data['maps'].items():
            if not isinstance(key, str) or not isinstance(state, dict) or not isinstance(state.get('routes'), dict):
                raise RouteError('地图航线状态无效')
            for rid, raw in state['routes'].items():
                if validate_route(raw).route_id != rid:
                    raise RouteError('航线 ID 与记录不一致')
            active = state.get('active_route_id')
            if active is not None and active not in state['routes']:
                raise RouteError('当前激活的航线不存在')
        return data
    except (OSError, ValueError, TypeError) as exc:
        raise RouteError(f'无法读取航线库：{exc}') from exc


def _write(path, data):
    _LISTED.clear()
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    if len(payload.encode('utf-8')) > 16 * 1024 * 1024:
        raise RouteError('航线库文件过大')
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as handle:
            name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def list_routes(world_map, path=None):
    target = Path(path or DEFAULT_PATH)
    with _LOCK:
        source = _route_source(target)
        try:
            stat = source.stat()
            version = (str(source.absolute()), stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns, stat.st_ino)
        except FileNotFoundError:
            version = None
        key = (str(target.absolute()), id(world_map))
        cached = _LISTED.get(key)
        if cached is not None and cached[0] == version and cached[1] is world_map:
            return deepcopy(cached[2])
        state = _read(target)['maps'].get(map_identity(world_map), {})
        result = {'active_route_id': state.get('active_route_id'), 'routes': [
            {**validate_route(raw, world_map).to_dict(),
             'is_default': raw.get('id') in DEFAULT_ROUTE_IDS}
            for raw in state.get('routes', {}).values()]}
        if len(_LISTED) >= 16:
            _LISTED.clear()
        _LISTED[key] = (version, world_map, result)  # 持有地图对象，防止 id 复用
        return deepcopy(result)


def load_active_route(world_map, path=None):
    state = list_routes(world_map, path)
    return next((validate_route(r, world_map) for r in state['routes'] if r['id'] == state['active_route_id']), None)


def save_route(world_map, route, *, activate=True, path=None):
    parsed = validate_route(route, world_map)
    target = Path(path or DEFAULT_PATH)
    with _LOCK:
        data = _read(target)
        state = data['maps'].setdefault(map_identity(world_map), {'active_route_id': None, 'routes': {}})
        existing = state['routes'].get(parsed.route_id)
        if existing is not None and 'input_track' in existing and parsed.input_track != existing['input_track']:
            raise RouteError('原始输入轨不可改写；请保留原轨，通过派生编辑修改执行路径，或另存为新航线。')
        if parsed.route_id not in state['routes'] and len(state['routes']) >= 100:
            raise RouteError('每张地图最多 100 条航线')
        state['routes'][parsed.route_id] = parsed.to_dict()
        if activate:
            state['active_route_id'] = parsed.route_id
        _write(target, data)
    return parsed


def set_active_route(world_map, route_id, path=None):
    target = Path(path or DEFAULT_PATH)
    with _LOCK:
        data = _read(target)
        state = data['maps'].setdefault(map_identity(world_map), {'active_route_id': None, 'routes': {}})
        if route_id is not None:
            if route_id not in state['routes']:
                raise RouteError('未知的航线 ID')
            validate_route(state['routes'][route_id], world_map)
        state['active_route_id'] = route_id
        _write(target, data)


def baseline_path(path=None):
    """Baseline lives beside the store; the viewer builds it, this module reads it."""
    return Path(path or DEFAULT_PATH).with_name('patrol_routes_baseline.json')


def _baseline_routes(path=None):
    baseline = baseline_path(path)
    if not baseline.exists():
        raise RouteError('默认航线基线不存在；无法重置')
    data = json.loads(baseline.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or data.get('schema_version') != 1 or not isinstance(data.get('maps'), dict):
        raise RouteError('不支持的航线基线数据结构')
    return {mid: (state.get('routes') or {}) for mid, state in data['maps'].items()
            if isinstance(state, dict)}


def reset_route(world_map, route_id, path=None):
    """Restore one default route from the baseline; user routes have no baseline."""
    if route_id not in DEFAULT_ROUTE_IDS:
        raise RouteError('只有默认航线（100001-100012 / 101001-101012）可以重置')
    target = Path(path or DEFAULT_PATH)
    raw = _baseline_routes(path).get(map_identity(world_map), {}).get(route_id)
    if not isinstance(raw, dict):
        raise RouteError(f'基线中没有 {map_identity(world_map)} 的 {route_id} 航线')
    parsed = validate_route({**raw, 'id': route_id}, world_map)
    with _LOCK:
        data = _read(target)
        state = data['maps'].setdefault(map_identity(world_map), {'active_route_id': None, 'routes': {}})
        state['routes'][route_id] = parsed.to_dict()
        _write(target, data)
    return parsed


def reset_default_routes(world_map, path=None):
    """Restore every default route of this map from the baseline; customs untouched.

    每张图只要求基线覆盖**本图**的默认 ID（felis=201-212，sprout=101-112），
    不拿另一张图的默认集合来校验。
    """
    mid = map_identity(world_map)
    baseline = _baseline_routes(path).get(mid, {})
    baseline = {rid: raw for rid, raw in baseline.items() if rid in DEFAULT_ROUTE_IDS}
    if not baseline:
        raise RouteError(f'基线中没有 {mid} 的默认航线；无法重置')
    restored = {}
    with _LOCK:
        target = Path(path or DEFAULT_PATH)
        data = _read(target)
        state = data['maps'].setdefault(mid, {'active_route_id': None, 'routes': {}})
        for route_id in sorted(baseline):
            parsed = validate_route({**baseline[route_id], 'id': route_id}, world_map)
            state['routes'][route_id] = parsed.to_dict()
            restored[route_id] = parsed
        _write(target, data)
    return restored


def delete_route(world_map, route_id, path=None):
    """Delete a user route; the factory defaults are protected and never deleted."""
    if route_id in DEFAULT_ROUTE_IDS:
        raise RouteError('默认航线（100001-100012 / 101001-101012）不可删除；如需还原请用“重置为默认”')
    target = Path(path or DEFAULT_PATH)
    with _LOCK:
        data = _read(target)
        state = data['maps'].setdefault(map_identity(world_map), {'active_route_id': None, 'routes': {}})
        if route_id not in state['routes']:
            raise RouteError('未知的航线 ID')
        del state['routes'][route_id]
        if state.get('active_route_id') == route_id:
            state['active_route_id'] = None
        _write(target, data)
