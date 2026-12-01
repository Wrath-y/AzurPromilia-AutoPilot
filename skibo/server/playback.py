"""离线复飞检查：只消费地图、草稿与配置快照，不导入任务、观察器或输入通道。"""
from __future__ import annotations

import sys

from src.autopilot import BACKGROUND_CONFIG_KEY
from src.map.daily_patrol import segment_allowed
from src.map.input_timeline import ReplayDenied, compile_timeline
from src.map.input_track import number
from src.map.patrol_routes import RouteError, is_recorded_path, list_routes, plan_authored_departure, validate_route


RECORDED_FOLLOW_MODE = 'recorded_follow'
RECORDED_FOLLOW_TTL = 30


def saved_recorded_follow_route(world, path, route_id):
    """读取与执行任务相同的航线库；列表展示字段不参与执行指纹。"""
    row = next((route for route in list_routes(world, path)['routes'] if route['id'] == route_id), None)
    if row is None:
        raise ValueError('所选地图没有这条已保存的航线，请先保存后再检查。')
    row.pop('is_default', None)
    return row


def recorded_follow_fingerprint(route):
    from src.tasks.recorded_follow import route_digest
    return route_digest(route)


def check_recorded_follow(route, world, config):
    """使用执行任务同一份编译校验；不发输入、不创建观察器。"""
    from src.tasks.recorded_follow import prepare_route
    prepare_route(route, world, config)
    return recorded_follow_fingerprint(route)


def _speed(value):
    # 地面速度默认 0（未标定）；不把它或非法值代换成空中速度。
    return value if number(value, 1, 9999) else None


def _first_input(plan):
    # 以执行时钟和编译器同刻排序为准；跨相位的连续长按已经合为一个 down。
    first = next((edge for edge in plan.edges if edge.kind == 'down'), None)
    if first is None:
        return None
    overlap = 0.0
    if first.value != 'W':
        overlap = sum(max(0., min(first.until, e.until) - max(first.at, e.at))
                      for e in plan.edges if e.kind == 'down' and e.value == 'W')
    return dict(key=first.value, at=first.at, duration=first.until - first.at, w_overlap=overlap)


def check_playback(raw, world, config):
    rid = raw.get('id')
    mode = ('derived_feedback' if 'recorded_edit' in raw else 'input_track' if 'input_track' in raw else 'recorded_path'
            if is_recorded_path(rid if isinstance(rid, str) else '', raw.get('follow_mode')) else 'waypoint')
    air = _speed((config or {}).get('飞行速度(单位)'))
    ground = _speed((config or {}).get('地面速度(单位)'))
    result = dict(valid=False, mode=mode, issues=[], follow_valid=None, follow_issues=[],
                  air_speed=air, ground_speed=ground,
                  first_input=None, departure=None, ground_space_confirmed=False, duration=None,
                  notice='仅检查本次草稿、地图和配置；几何或时间线通过不代表游戏现场允许执行。')
    try:
        # 包括地面 Space 声明与原始轨、路线 ID 和当前目录点的绑定；绝不自动补签。
        route = validate_route(raw, world)
        if config is None:
            raise ValueError('当前任务配置未就绪，请稍后重新检查。')
        units = config.get('米↔单位换算')
        if not number(units, 0, sys.float_info.max / 500) or units == 0:
            raise ValueError('当前米与地图单位的换算无效。')
        entries, target = plan_authored_departure(route, world, units)
        if target is None:
            raise ValueError('首航点附近没有可安全抵达的本图 TP / Boss 出发点。')
        from src.map.patrol_drafts import landmark_tp_names, _tp_label
        result['departure'] = _tp_label(target, landmark_tp_names(world)) or f"目录点 ({target['x']:g}, {target['y']:g})"
        result['ground_space_confirmed'] = route.departure_input == 'ground_space_confirmed'
        if any(wp.recording_gap_before for wp in route.waypoints):
            raise ValueError('航点之间存在录制缺口，不能确认连续路线。')
        if route.recorded_edit is not None:
            if config.get(BACKGROUND_CONFIG_KEY, False):
                raise ValueError('派生录制仅支持前台位置反馈跟线。')
            from src.map.recorded_route_edit import check_departure_geometry
            from src.autopilot import SCHEME_AA, SCHEME_CONFIG_KEY
            if config.get(SCHEME_CONFIG_KEY, SCHEME_AA) != SCHEME_AA:
                raise ValueError('编辑后跟线需要推荐导航。')
            geometry = check_departure_geometry(route.to_dict(), units=units)
            if geometry and geometry['blocked']:
                raise ValueError(geometry['reason'])
            result.update(execution_mode='derived_feedback', height_source='air_input_seconds',
                          source_duration=route.input_track['duration'])
        elif route.input_track is not None:
            if config.get(BACKGROUND_CONFIG_KEY, False):
                raise ValueError('当前配置启用后台运行，输入轨仅支持前台回放。')
            plan = compile_timeline(route.input_track, entries, air_speed=air, ground_speed=ground,
                                    allowed=lambda a, b: segment_allowed(a, b, world))
            result.update(first_input=_first_input(plan), duration=plan.duration)
            try:
                check_recorded_follow(route, world, config)
                result['follow_valid'] = True
            except RouteError as exc:
                result['follow_valid'] = False
                result['follow_issues'] = [issue['message'] for issue in exc.issues]
            except (ValueError, ReplayDenied) as exc:
                result['follow_valid'] = False
                result['follow_issues'] = [str(exc)]
        # 无原轨的录制路线与普通路线只检查出发点/航点，不从几何虚构按键和秒数。
        result['valid'] = True
    except RouteError as exc:
        result['issues'] = [issue['message'] for issue in exc.issues]
        if mode == 'input_track':
            result['follow_valid'] = False
    except OverflowError:
        result['issues'] = ['航线数值超出可计算范围，请检查坐标和动作时长。']
        if mode == 'input_track':
            result['follow_valid'] = False
    except (ValueError, ReplayDenied) as exc:
        result['issues'] = [str(exc)]
        if mode == 'input_track':
            result['follow_valid'] = False
    return result
