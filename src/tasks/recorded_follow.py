"""一次性录制跟飞：源动作按有序实测进度触发，原鼠标不参与。"""
from bisect import bisect_right
from collections import Counter, deque
from copy import copy
from dataclasses import dataclass, replace
import hashlib
import json
import math
import time

from src.autopilot.geometry import angle_diff, bearing, unit
from src.autopilot.guidance import project, yaw_pixels
from src.autopilot.heading_fusion import HeadingFusion
from src.map.daily_patrol import segment_allowed
from src.map.input_timeline import Edge, ReplayDenied, compile_timeline, require
from src.map.patrol_routes import plan_authored_departure, validate_route
from src.tasks.input_track_guard import ReplayRoom
from src.tasks.input_track_policy import FOLLOW_WORLD_LEASE_SECONDS


FOCUS_WAIT_SECONDS = 10


def identify_game_window(hwnd):
    """只读 PID 与创建时刻，拒绝非游戏窗口和重用的句柄。"""
    import psutil
    import win32gui
    import win32process
    from src.core.game_window import DEFAULT_WINDOW_CONFIG

    try:
        if not (hwnd and win32gui.IsWindow(hwnd) and win32gui.IsWindowVisible(hwnd)
                and win32gui.GetClassName(hwnd) == DEFAULT_WINDOW_CONFIG['hwnd_class']):
            return None
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        process = psutil.Process(pid)
        if process.name().casefold() not in {name.casefold() for name in DEFAULT_WINDOW_CONFIG['exe']}:
            return None
        return hwnd, pid, process.create_time()
    except (OSError, psutil.Error, win32gui.error):
        return None


def wait_for_foreground(*, hwnd, identify, foreground, active, publish, activate=None,
                        revalidate=None, clock=time.monotonic, wait=time.sleep):
    """仅在启动时可请求一次前台，之后只观察已选定窗口。"""
    identity = identify(hwnd) if hwnd else None
    if identity is None:
        raise ReplayDenied('未找到可确认的游戏窗口，请打开游戏后重试。')
    manual_from = clock()
    current = foreground()
    if activate is not None and current != hwnd:
        if current and identify(current) is not None:
            raise ReplayDenied('切到了另一个游戏窗口，请重新开始。')
        publish('正在尝试自动切回游戏；此时不会发送按键。')
        if not active():
            raise ReplayDenied('跟飞前台交接已取消或暂停。')
        if identify(hwnd) != identity:
            raise ReplayDenied('跟飞等待期间游戏窗口已变化，请重新开始。')
        current = foreground()
        if current != hwnd:
            if current and identify(current) is not None:
                raise ReplayDenied('切到了另一个游戏窗口，请重新开始。')
            activate(hwnd)
            manual_from = clock()+.30  # 先让前台请求生效，再提示手切。
    deadline = manual_from+FOCUS_WAIT_SECONDS
    stable_since = None
    shown = None
    while True:
        if not active():
            raise ReplayDenied('跟飞前台交接已取消或暂停。')
        if identify(hwnd) != identity:
            raise ReplayDenied('跟飞等待期间游戏窗口已变化，请重新开始。')
        current = foreground()
        if current != hwnd and current and identify(current) is not None:
            raise ReplayDenied('切到了另一个游戏窗口，请重新开始。')
        now = clock()
        if now >= deadline:
            raise ReplayDenied('跟飞等待超时：10 秒内未确认游戏在前台。')
        if current == hwnd:
            if stable_since is None:
                stable_since = now
            elif now-stable_since >= .20:
                if active() and identify(hwnd) == identity and foreground() == hwnd and clock() < deadline:
                    if revalidate is not None:
                        revalidate()
                    if active() and identify(hwnd) == identity and foreground() == hwnd and clock() < deadline:
                        return identity
                    shown = None
                stable_since = None
        else:
            stable_since = None
        remaining = math.ceil(deadline-now)
        if current != hwnd and now >= manual_from and remaining != shown:
            publish(f'请切回游戏 · 剩余 {remaining} 秒；等待期间不会发送按键')
            shown = remaining
        wait(min(.05, deadline-now))


_EVIDENCE_REASONS = {
    'position': '跟飞定位连续缺失或不可靠，未恢复',
    'heading': '跟飞实测朝向连续缺失或不可靠，未恢复',
    'phase': '跟飞未能重新确认空地阶段',
    'projection': '跟飞未能重新确认当前航段的位置或前进方向',
    'course': '跟飞实测朝向不能确认继续沿当前航段向前',
    'world': '跟飞未能及时重新确认世界界面，已松键',
}


@dataclass(frozen=True)
class FollowPlan:
    timeline: object
    geometry: tuple
    distances: tuple
    walk: Edge
    vertical: tuple
    brake: Edge | None
    world: object
    room: ReplayRoom
    ppd: float
    invert: bool
    yaw_max_pixels: int = 360
    ground_only: bool = False
    dismount_at_end: bool = False

    def distance_at(self, at):
        times = self.timeline.times
        i = min(len(times)-2, max(0, bisect_right(times, at)-1))
        f = min(1., max(0., (at-times[i])/(times[i+1]-times[i])))
        return self.distances[i]+f*(self.distances[i+1]-self.distances[i])


def route_digest(route):
    raw = route.to_dict() if hasattr(route, 'to_dict') else route
    return hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def follow_config_digest(config):
    return route_digest(dict(config))


def validate_plan(plan, units):
    phases = tuple(dict.fromkeys(p['phase'] for p in plan.samples))
    require(bool(phases) and all(p in ('air', 'ground') for p in phases),
            '录制轨迹缺少有效的空地状态')
    # 支持：纯飞行、地面起飞后飞行、纯陆行、以及飞行后末尾落地/按 T 下坐骑。
    ground_only = phases == ('ground',)
    dismount_at_end = (not ground_only) and plan.samples[-1]['phase'] == 'ground'
    require(not plan.required_points, '跟飞暂不支持中途必达/停留动作')
    downs = [e for e in plan.edges if e.kind == 'down']
    # 允许录制中使用 W/A/S/D、Shift 冲刺、T 下坐骑及分次前进；跟飞沿实测 2D 轨迹用镜头+W 平滑跟随。
    primary_moves = [e for e in downs if e.value in ('W', 'A', 'D')]
    all_moves = primary_moves or [e for e in downs if e.value == 'S']
    require(bool(all_moves), '缺少前进或移动操作，无法沿轨迹跟飞')
    move_start = min(e.at for e in all_moves)
    move_end = max(e.until for e in all_moves)
    require(move_end > move_start, '移动时长过短，无法跟飞')
    w = replace(all_moves[0], value='W', at=move_start, until=move_end)
    # 末尾 S 刹车放宽：无论短按或稍长按均裁剪为安全短刹车，中途 S 减速已融入 2D 轨迹。
    trailing_brakes = [e for e in downs if e.value == 'S' and e.at >= w.until - 1e-6]
    brake = None
    if trailing_brakes:
        last_s = trailing_brakes[0]
        brake = replace(last_s, until=min(last_s.until, last_s.at + .30))
    # 垂直动作（Space/Ctrl）：纯陆行不需要升降；飞行路线自动裁剪到前进窗口内并去重。
    raw_vertical = () if ground_only else tuple(e for e in downs if e.value in ('Space', 'Ctrl'))
    vertical = []
    for idx, e in enumerate(raw_vertical):
        start_t = e.at
        end_t = min(e.until, w.until)
        if idx == 0 and e.value == 'Space' and start_t < w.at:
            pass  # 保留起飞前先按空格的动作
        else:
            start_t = max(start_t, w.at)
        if vertical and start_t < vertical[-1].until:
            start_t = vertical[-1].until
        if end_t > start_t + 1e-4:
            vertical.append(replace(e, at=start_t, until=end_t))
    vertical = tuple(vertical)
    if not ground_only and phases[0] == 'ground':
        from src.tasks.input_track_replay import launch_envelope
        envelope = launch_envelope(plan, units)
        if envelope and vertical and envelope[0] is not vertical[0]:
            # 确保首段起飞手势与 launch_envelope 对齐
            vertical = (envelope[0], *(e for e in vertical if e.at >= envelope[0].until))
    require(math.dist(plan.raw_expected(w.at)[0], plan.raw_expected(0.)[0]) <= 8*units,
            '首段前进前位置偏移过大；请从稳定出发点录制')
    return w, vertical, brake


def _vertical_schedule(timeline, raw, overlay, vertical):
    # 同面板速度下唯一时差就是裁掉的静止源前缀。不重编原轨，保留真实起飞 edge 身份。
    by_id = {row['id']:row for row in raw['intervals']}
    result = list(vertical)
    for edit in overlay['overrides']:
        source = by_id[edit['source_id']]
        matches = [i for i,e in enumerate(vertical) if e.value == source['key']
                   and abs(e.at+timeline.source_start-source['start']) < 1e-8
                   and abs(e.until+timeline.source_start-source['end']) < 1e-8]
        require(len(matches) == 1, '无法将升降编辑对应到原始独立按键')
        start = edit['start']-timeline.source_start
        require(start >= 0., '升降编辑不能落在原始起点之前')
        result[matches[0]] = replace(vertical[matches[0]], at=start, until=start+edit['seconds'], source_at=source['start'])
    require(all(a.until <= b.at+1e-8 for a,b in zip(result,result[1:])), '有效升降动作不能重叠或改变顺序')
    return tuple(result)


def prepare_route(route, world, config):
    require(not config.get('后台运行（实验）', False), '录制跟飞只支持前台')
    route = validate_route(route.to_dict() if hasattr(route, 'to_dict') else route, world)
    require(route.input_track is not None, '缺少完整录制；请使用手动录制保存路线')
    require(not any(p.recording_gap_before for p in route.waypoints), '航线含实际录制缺口')
    units = config.get('米↔单位换算')
    speed = config.get('飞行速度(单位)')
    require(type(units) in (int,float) and math.isfinite(units) and units > 0, '无效的地图换算')
    require(type(speed) in (int,float) and speed == route.input_track['reference_speed'], '请使用与录制相同的飞行面板速度')
    entries, tp = plan_authored_departure(route, world, units)
    require(tp is not None and entries, '没有可核对的路线出发点')
    room = ReplayRoom.freeze(world, speed, units)
    plan = compile_timeline(route.input_track, entries, air_speed=speed, ground_speed=config.get('地面速度(单位)'),
                            allowed=lambda a,b:segment_allowed(a,b,world), clearance=room.clearance)
    if route.departure_input:
        plan = replace(plan, ground_space_confirmed=True)  # validate_route 已检查绑定摘要。
    walk, vertical, brake = validate_plan(plan, units)
    if route.recorded_vertical:
        vertical = _vertical_schedule(plan, route.input_track, route.recorded_vertical, vertical)
        require(all(e.until <= walk.until+1e-8 for e in vertical), '升降编辑超出前进段')
    geometry = [(p['x'], p['y']) for p in plan.samples]
    # 保存的节点包含用户选定的平滑或局部编辑；升降仍从独立的源输入轨读。
    first_movement = min(walk.at, *(e.at for e in vertical)) if vertical else walk.at
    # 平滑后的首、次节点可能夹着两秒原地准备；不能插值出尚未按 W 的位移。
    prep = min(len(plan.times)-1, bisect_right(plan.times, first_movement))
    shape = [(prep, geometry[prep]), *((i, xy) for i, _, xy in plan.shape if i > prep)]
    for (i, a), (j, b) in zip(shape, shape[1:]):
        begin, end = plan.times[i], plan.times[j]
        for index in range(i, j+1):
            f = (plan.times[index]-begin)/(end-begin)
            geometry[index] = tuple(x+f*(y-x) for x,y in zip(a,b))
    source_origin = plan.raw_expected(0.)[0]
    require(math.dist(source_origin,geometry[0]) <= 3*units, '起点与原录制位置不符，请恢复起点附近的编辑')
    forward = next((p for p in geometry if math.dist(p,source_origin) >= 2*units), None)
    require(forward is not None and abs(angle_diff(bearing(*(x-o for x,o in zip(forward,source_origin))),
                                                    plan.origin_heading)) <= 85.,
            '跟飞起步方向与原录制不符；请调整起步段或重新录制')
    require(all(segment_allowed(a,b,world) for a,b in zip(geometry,geometry[1:])), '跟飞路线越出地图可用区')
    distances = [0.]
    for a,b in zip(geometry,geometry[1:]):
        distances.append(distances[-1]+math.dist(a,b))
    ppd = config.get('镜头转向灵敏度(像素/度)',15.)
    invert = config.get('镜头转向反向', False)
    require(type(ppd) in (int,float) and .1 <= ppd <= 50. and type(invert) is bool, '无效的镜头灵敏度或方向')
    yaw_max_pixels = config.get('镜头单次转向上限(像素)', 360)
    require(type(yaw_max_pixels) in (int, float) and 5 <= yaw_max_pixels <= 2000, '无效的镜头单次像素上限')
    phases = tuple(dict.fromkeys(p['phase'] for p in plan.samples))
    ground_only = phases == ('ground',)
    dismount_at_end = (not ground_only) and plan.samples[-1]['phase'] == 'ground'
    result = FollowPlan(plan, tuple(geometry), tuple(distances), walk, vertical, brake, world, room, ppd, invert,
                        int(yaw_max_pixels), ground_only=ground_only, dismount_at_end=dismount_at_end)
    # 过滤掉水平进度几乎为零的极短误触升降（保留首段起飞 Space），避免因误触空格/Ctrl 整条拒飞。
    kept_vertical = tuple(
        e for idx, e in enumerate(vertical)
        if (idx == 0 and e.value == 'Space' and phases[0] == 'ground')
        or result.distance_at(e.until) - result.distance_at(e.at) > .25 * units
    )
    if len(kept_vertical) != len(vertical):
        result = replace(result, vertical=kept_vertical)
    return result


class _RequestRejoin(Exception):
    """停车重新取证，不结束本次路线，也不自动重放已经发出的动作。"""


class _TurnDeferred(Exception):
    """An optional turn reached the commit gate too close to key release."""


_FOLLOW_CROSS_TRACK_M = 10.
_POSITION_RECALIBRATION_GRACE = .20
_HEADING_HOLD_SECONDS = 1.15
_HEADING_ANCHOR_SECONDS = .45
_CRUISE_HEADING_ANCHOR = True
_HEADING_REJOIN_HOLD = True
_VERTICAL_HEADING_CONTINUITY = True
_FOLLOW_ORIGIN_WAIT = True
_STOPPED_REJOIN = True
_RESILIENT_FOLLOW = True
_RESILIENT_POSITION_LEASE_SECONDS = 1.15
_RESILIENT_WORLD_LEASE_SECONDS = 2.20
_RESILIENT_STALL_SECONDS = 3.5
_RESILIENT_POSE_MAX_AGE = .65
_RESILIENT_CROSS_TRACK_REJOIN_M = 25.
_RESILIENT_MAX_BEND_CAP_DEG = 22.
_RESILIENT_REJOIN_WINDOW_SECONDS = 30.
_RESILIENT_REJOIN_MAX_IN_WINDOW = 3
_RESILIENT_ENDPOINT_RADIUS_M = 12.
_FAILURE_BRAKE_SECONDS = .12
_OUTSIDE_TRACK = '实测位置超出当前航段纠偏范围'
_RECALIBRATION_START = 'recording_geometry_profile_current_geometry_disagreement'
_VERTICAL_START_ALLOWANCE_M = 6.
_EDGE_RETURN_MARGIN_M = .25
_EDGE_RETURN_SECONDS = .34


@dataclass
class _Recovery:
    first_at: float
    anchor: object = None
    misses: int = 0
    cause: str = ''

    def reject(self, cause, *, keep_anchor):
        self.misses += 1
        self.cause = cause
        if not keep_anchor:
            self.anchor = None


class _OutsideProjection(ReplayDenied):
    def __init__(self, distance, offset):
        super().__init__(_OUTSIDE_TRACK)
        self.distance, self.offset = distance, offset


def _vertical_start_allowed(distance, start, end, units):
    return start <= distance < end and distance-start <= _VERTICAL_START_ALLOWANCE_M*units


class Progress:
    """从当前里程向前的小窗投影，不把最近的交叉支路当作已走过。"""
    def __init__(self, plan, units):
        self.plan, self.units = plan, units
        self.distance = plan.distance_at(plan.walk.at)
        self.previous = None

    def point(self, s):
        distances, xy = self.plan.distances, self.plan.geometry
        i = min(len(distances)-2, max(0, bisect_right(distances,s)-1))
        length = distances[i+1]-distances[i]
        fraction = min(1., max(0., (s-distances[i])/length)) if length else 0.
        return tuple(a+fraction*(b-a) for a,b in zip(xy[i],xy[i+1]))

    def _project_fix(self, fix, *, reanchor, reconcile, verified_limit):
        units, plan = self.units, self.plan
        previous = None if reanchor else self.previous
        moved = math.dist(fix.xy,previous.xy) if previous is not None else 0.
        course = None
        if previous is not None and moved >= .6*units:
            course = bearing(*(c-p for c,p in zip(fix.xy,previous.xy)))
        lo, hi = max(0.,self.distance-2.*units), self.distance+min(moved+1.5*units,6.*units)
        if previous is not None and moved >= .6*units:
            require(moved <= (math.hypot(fix.sigma,previous.sigma)/units+2.5+25*(fix.stamp-previous.stamp))*units,
                    '位移跳变，无法确认有序进度')
        if reanchor or reconcile:
            # 只复核同一路段的短缺帧，不在全路搜索。
            hi = self.distance+6.*units
            if verified_limit is not None:
                hi = max(hi,verified_limit)
        candidates = []
        for i in range(max(0,bisect_right(plan.distances,lo)-1),len(plan.geometry)-1):
            a,b = plan.distances[i:i+2]
            if a > hi:
                break
            if b <= a or b < lo:
                continue
            f,_,length = project(fix.xy,*plan.geometry[i:i+2])
            s = max(a, lo, min(b, hi, a+f*length))
            p = self.point(s)
            heading = bearing(*(y-x for x,y in zip(plan.geometry[i],plan.geometry[i+1])))
            if course is not None and abs(angle_diff(course,heading)) > 95.:
                continue
            candidates.append((math.dist(fix.xy,p),abs(s-self.distance),s))
        require(candidates, '未取得沿当前航段的可信前进方向')
        offset, _, s = min(candidates)
        if offset+fix.sigma > _FOLLOW_CROSS_TRACK_M*units:
            raise _OutsideProjection(s,offset)
        return offset,s,previous,moved

    def observe(self, fix, *, advance=True, reanchor=False, reconcile=False, verified_limit=None):
        offset,s,previous,moved = self._project_fix(fix,reanchor=reanchor,reconcile=reconcile,verified_limit=verified_limit)
        if advance and previous is not None and moved >= .18*self.units:
            self.distance = max(self.distance,s)
        if previous is None or moved >= .18*self.units:
            self.previous = fix
        return offset

    def recovery_preview(self, fix, verified_limit):
        # 第一票只在副本上用候选投影取前视，不对着失读前的旧点判成反向。
        offset,s,_,_ = self._project_fix(fix,reanchor=True,reconcile=False,verified_limit=verified_limit)
        preview = copy(self)
        preview.distance = max(self.distance,s)
        return preview,offset

    def lookahead(self, target, *, bend=0.):
        # 前视始终从当前有序里程向前；只在接近明显转角时提前看弯，不扩大偏航接受范围。
        if bend:
            return (9., 7., 5., 3., 1.5)
        tail = self.point(self.distance)
        near = self.point(min(target,self.distance+3*self.units))
        far = self.point(min(target,self.distance+9*self.units))
        d1 = tuple(b-a for a,b in zip(tail,near))
        d2 = tuple(b-a for a,b in zip(tail,far))
        if math.hypot(*d1) >= self.units and math.hypot(*d2) >= 2*self.units:
            turn = abs(angle_diff(bearing(*d2),bearing(*d1)))
            if turn >= 14.:
                return (9., 7., 5., 3., 1.5)
        return (5., 3., 1.5)

    def straight_course(self, target):
        a, b, c = (self.point(min(target, self.distance+s*self.units)) for s in (0., 3., 9.))
        if math.dist(a,b) < 2.*self.units or math.dist(b,c) < 4.*self.units:
            return None
        near = bearing(b[0]-a[0], b[1]-a[1])
        far = bearing(c[0]-b[0], c[1]-b[1])
        return far if abs(angle_diff(far,near)) <= 12. else None

    def bend(self, target):
        a, b, c, d = (self.point(min(target, self.distance + s * self.units)) for s in (0., 3., 8., 13.))
        if math.dist(a, b) < 1.5 * self.units or math.dist(c, d) < 2. * self.units:
            return 0.
        near = bearing(*(y-x for x,y in zip(a,b)))
        far = bearing(*(y-x for x,y in zip(c,d)))
        turn = angle_diff(far, near)
        return turn if 35. <= abs(turn) <= 130. else 0.

    def aim_heading(self, fix, aim):
        delta = tuple(g-x for g,x in zip(aim,fix.xy))
        if math.hypot(*delta) < .3*self.units:
            return fix.heading
        heading = bearing(*delta)
        require(abs(angle_diff(heading,fix.heading)) <= 100., '前视点不在可控转向范围内，不回头追点')
        return heading

    def return_heading(self, heading, course):
        # 直段向前并线，不把横偏直接换成大角度回头追点。
        if course is None:
            return heading
        correction = angle_diff(heading, course)
        return (course+max(-25., min(25., correction))) % 360.

    def steering(self, fix, heading, cap):
        degree_limit = (max(1, round(6*self.plan.ppd)) if cap <= 6. else math.floor(cap*self.plan.ppd))
        limit = min(self.plan.yaw_max_pixels, degree_limit)
        correction = yaw_pixels(heading, fix.heading, self.plan.ppd, max_pixels=limit, deadband_deg=3.)
        return -correction if self.plan.invert else correction


class _YawResponse:
    """仅对同向急弯增加单包授权；不把软件回执当作游戏响应。"""
    def __init__(self):
        self.last = None
        self.receipt_at = -math.inf
        self.headings = deque(maxlen=12)

    @staticmethod
    def confident(fix):
        return fix.heading_sigma is not None and 0 < fix.heading_sigma <= 4.

    def clear(self):
        self.last = None
        self.headings.clear()

    def remember(self, fix, now):
        if self.confident(fix) and now-fix.stamp <= .14:
            self.headings.append(fix)
        else:
            self.headings.clear()

    def straight_error(self, fix, now, error):
        # 只减去朝目标转动的趋势，不据此反向发包或加大转向量。
        if fix.stamp <= self.receipt_at:
            return 0., None, 'before_receipt'
        if not self.confident(fix) or now-fix.stamp > .14:
            return error, None, None
        previous = next((p for p in self.headings if .09 <= fix.stamp-p.stamp <= .26), None)
        if previous is None:
            return error, None, None
        delta = angle_diff(fix.heading, previous.heading)
        if abs(delta) < math.hypot(fix.heading_sigma, previous.heading_sigma):
            return error, None, None
        rate = delta/(fix.stamp-previous.stamp)
        if rate*error <= 0.:
            return error, rate, None
        lead = min(12., .24*abs(rate))
        remaining = math.copysign(max(0., abs(error)-lead), error)
        return remaining, rate, 'already_turning' if abs(remaining) < 3. <= abs(error) else None

    def cap(self, fix, now, error, bend, *, resilient=False):
        if resilient:
            base_cap = 6.
            if abs(error) >= 12. and (bend or abs(error) >= 18.):
                base_cap = min(_RESILIENT_MAX_BEND_CAP_DEG, max(6., .70 * abs(error)))
            prev = self.last
            if (prev is not None and .025 <= fix.stamp - prev['receipt_at'] <= .34
                    and now - fix.stamp <= .22 and prev['nominal'] * error > 0.):
                delta = angle_diff(fix.heading, prev['heading'])
                same_way = max(0., delta * math.copysign(1., error))
                remaining = max(0., abs(prev['nominal']) - same_way)
                return max(6., min(base_cap, abs(error) - remaining))
            return base_cap
        prev = self.last
        if (prev is None or not self.confident(fix) or not prev['confident']
                or not .025 <= fix.stamp-prev['receipt_at'] <= .34 or now-fix.stamp > .14):
            return 6.
        delta = angle_diff(fix.heading, prev['heading'])
        prev.setdefault('response', dict(captured_at=fix.stamp, heading=fix.heading, delta=delta))
        if (prev['bend'] * bend <= 0 or prev['error'] * error <= 0 or error * bend <= 0
                or prev['nominal'] * error <= 0 or min(abs(error), abs(prev['error'])) < 15.):
            return 6.
        same_way = delta * math.copysign(1., error)
        if not max(2., math.hypot(fix.heading_sigma, prev['heading_sigma'])) <= same_way <= abs(prev['nominal']) + 4.:
            return 6.
        # 有残余转向预算：不把上一包尚未看到的整段转角再发一次。
        remaining = max(0., abs(prev['nominal']) - same_way)
        return max(6., min(15., abs(error) - remaining - 3.))


def follow(plan, owner, observer, first, *, units, report, clock, wait=time.sleep, watch=True, resilient=None):
    """使用原录制起点门及前台所有者；续租仅由独立原生证据产生。"""
    from src.experiment_registry import (
        RECORDED_FOLLOW_OBSERVATION_RECOVERY,
        RECORDED_FOLLOW_RESILIENT_V66,
        RECORDED_FOLLOW_TIMED_VERTICAL,
    )
    from src.map.recording_localizer import FOLLOW_PROFILE_RECHECK_SECONDS
    from src.tasks.input_track_replay import ORIGIN_OBSERVE_SECONDS, launch_envelope
    resilient_enabled = _RESILIENT_FOLLOW if resilient is None else bool(resilient)
    pos_lease = _RESILIENT_POSITION_LEASE_SECONDS if resilient_enabled else .65
    world_lease = _RESILIENT_WORLD_LEASE_SECONDS if resilient_enabled else FOLLOW_WORLD_LEASE_SECONDS
    stall_limit = _RESILIENT_STALL_SECONDS if resilient_enabled else 1.25
    pose_max_age = _RESILIENT_POSE_MAX_AGE if resilient_enabled else .38
    heading_fusion = HeadingFusion() if resilient_enabled else None
    if heading_fusion is not None and first.heading is not None and math.isfinite(first.heading):
        heading_fusion.reset(first.heading, first.heading_sigma or 2., first.stamp, xy=first.xy, xy_sigma=first.sigma)
    source = plan.timeline
    start = clock()
    cutoff = min(owner.deadline, start+max(10., source.duration*1.7+3.))
    report['deadline_s'] = cutoff-start
    w, pending, next_action = plan.walk, None, 0
    progress = Progress(plan, units)
    rows, yaw_rows = [], []
    report.update(mode='recorded_follow', source_duration=source.duration, vertical_actions=rows,
                  corrections=yaw_rows, raw_mouse_replayed=False,
                  vertical_release_version=RECORDED_FOLLOW_TIMED_VERTICAL['version'])
    if resilient_enabled:
        report['resilient_follow_version'] = RECORDED_FOLLOW_RESILIENT_V66['version']
    cruise_anchor_enabled = _CRUISE_HEADING_ANCHOR
    if cruise_anchor_enabled:
        from src.experiment_registry import RECORDED_FOLLOW_CRUISE_RECOVERY
        report['cruise_heading_recovery_version'] = RECORDED_FOLLOW_CRUISE_RECOVERY['version']
    rejoin_hold_enabled = _HEADING_REJOIN_HOLD
    if rejoin_hold_enabled:
        from src.experiment_registry import RECORDED_FOLLOW_REJOIN_HOLD
        report['heading_rejoin_version'] = RECORDED_FOLLOW_REJOIN_HOLD['version']
    vertical_continuity = _VERTICAL_HEADING_CONTINUITY
    if vertical_continuity:
        from src.experiment_registry import RECORDED_FOLLOW_VERTICAL_CONTINUITY
        report['vertical_heading_version'] = RECORDED_FOLLOW_VERTICAL_CONTINUITY['version']
    offer_motion = getattr(observer, 'note_follow_vertical_motion', None)
    ground = first.phase == 'ground' and not plan.ground_only
    launch = launch_envelope(source, units) if ground else None
    require(first.phase in ('air','ground') and (not ground or launch is not None),
            '现场在地面且录制缺少连续 W+Space 起飞依据；请从实际起飞前重新录制')
    if launch:
        require(bool(plan.vertical) and launch[0] is plan.vertical[0], '起飞必须由第一段原始 Space 建立')
    require(plan.ground_only or ground or not getattr(source, 'samples', ()) or source.samples[0]['phase'] == 'air',
            '录制从地面起飞，但现场已经在空中；请从原出发点重试')
    preparing = _FOLLOW_ORIGIN_WAIT
    # 首键可能是录制中的 Space。独立时刻按源顺序，不把一次慢取图变成同帧连发。
    before_walk = (plan.vertical[0] if preparing and plan.vertical and plan.vertical[0].at < w.at else None)
    startup_space = launch[0] if launch else before_walk
    first_at = min(w.at, startup_space.at) if startup_space is not None else w.at
    walk_at = start+w.at
    space_at = start+startup_space.at if startup_space is not None else math.inf
    origin_until = min(cutoff,start+first_at+ORIGIN_OBSERVE_SECONDS)
    origin_fix = first
    origin_anchor = None
    origin_wait = None
    origin_needs_pair = False
    if preparing:
        from src.experiment_registry import RECORDED_FOLLOW_ORIGIN_WAIT
        origin_wait = report['startup_evidence'] = dict(version=RECORDED_FOLLOW_ORIGIN_WAIT['version'],
            state='waiting', until=origin_until, misses=0, recovered=False)
    launch_deadline = max(walk_at,space_at)+1.6 if launch else -math.inf
    if launch and not preparing:
        owner.hold_until = min(owner.hold_until, launch_deadline)
        owner.hold_expiry_reason = '未在原起飞手势范围内确认离地'
    observe_control = getattr(observer, 'observe_control', observer.observe)
    observe_follow = getattr(observer, 'observe_follow', None)
    observe_recovery = getattr(observer, 'observe_follow_recovery', None)
    enable_world_probe = getattr(observer, 'enable_follow_world_probe', None)
    airborne = not ground
    walked = False
    endpoint = []
    last_fix = first
    progress_at = (progress.distance,start)
    last_yaw = -math.inf
    yaw = _YawResponse()
    yaw_holds = deque(maxlen=32)
    recovery = None
    counts = Counter()
    lease_events = deque(maxlen=32)
    observation_report = report['observations'] = dict(skipped=counts, recovered=0,
        recovery_version=RECORDED_FOLLOW_OBSERVATION_RECOVERY['version'], episodes=0)
    position_until = world_until = min(first.expires, cutoff)
    recalibration = False
    heading_hold = None
    heading_anchor = heading_profile_gap = None
    last_control = None
    last_heading_miss = None
    last_outside = None
    edge_turn_from = None
    edge_returns = deque(maxlen=16)
    finished_w = False
    brake_started = False
    target = plan.distance_at(w.until)
    brake_at = plan.distance_at(plan.brake.at) if plan.brake is not None else None
    tail_budget = max(2.5, source.duration-w.until+.65)
    key_deadline = math.nextafter(cutoff, -math.inf)
    stopped_recovery = None
    if _STOPPED_REJOIN and all(callable(getattr(observer,name,None)) for name in
            ('begin_follow_rejoin','observe_rejoin','set_follow_rejoin_owner','end_follow_rejoin')):
        from src.experiment_registry import RECORDED_FOLLOW_STOPPED_REJOIN
        stopped_recovery = report['stopped_recovery'] = dict(version=RECORDED_FOLLOW_STOPPED_REJOIN['version'],
            attempts=[], spent_seconds=0., last_resume_m=None)

    def request_rejoin(reason):
        from src.autopilot.stopped_rejoin import MAX_TOTAL_SECONDS, MIN_RETRY_PROGRESS_M
        if pending is not None and clock() >= pending[2] and pending[0].value not in owner.held:
            settle_vertical()
        if (stopped_recovery is None or preparing or not walked or finished_w
                or (not resilient_enabled and pending is not None)
                or last_control is None or owner.release_error or owner.submitting
                or owner.error not in (None,'输入轨回放：位置心跳或起步证据租期过期')
                or not owner.allowed()):
            return
        if stopped_recovery['spent_seconds'] >= min(MAX_TOTAL_SECONDS,source.duration*.5):
            return
        if resilient_enabled:
            recent = [a for a in stopped_recovery['attempts']
                      if clock() - a.get('started_at', -math.inf) <= _RESILIENT_REJOIN_WINDOW_SECONDS]
            if len(recent) >= _RESILIENT_REJOIN_MAX_IN_WINDOW:
                return  # 滑动窗口限频，防止原地死循环。
        else:
            last = stopped_recovery['last_resume_m']
            if last is not None and progress.distance/units-last < MIN_RETRY_PROGRESS_M:
                return  # 同一位置反复失败不循环启动；必须先有真实沿程进展。
        raise _RequestRejoin(reason)

    def perform_rejoin(reason):
        nonlocal owner, last_fix, last_control, last_heading_miss, recovery, heading_hold, heading_anchor
        nonlocal heading_profile_gap, recalibration, last_outside, edge_turn_from, progress_at, last_yaw
        nonlocal position_until, world_until, enable_world_probe, pending
        from src.tasks.recorded_follow_recovery import rejoin_route
        row = dict(reason=reason)
        stopped_recovery['attempts'].append(row)
        began = clock()
        interrupted_pending = pending
        try:
            result = rejoin_route(plan,progress,owner,observer,last_control,fix,phase='air' if airborne else 'ground',
                next_action=next_action,cutoff=cutoff,units=units,record=row,clock=clock,wait=wait,watch=watch,
                max_cross_track_m=_RESILIENT_CROSS_TRACK_REJOIN_M if resilient_enabled else 15.)
        finally:
            stopped_recovery['spent_seconds'] += clock()-began
            if interrupted_pending is not None:
                action, pressed, _, action_row = interrupted_pending
                rel = row.get('released', {}).get(action.value)
                action_row.update(released=bool(rel and rel.get('state') == 'sent'),
                                  interrupted_by_rejoin=True,
                                  held_seconds=(rel['send_at']-pressed) if rel and 'send_at' in rel else None)
                pending = None
        owner, last_fix = result.owner,result.fix
        last_control = result.fix
        progress.distance,progress.previous = result.distance,result.fix
        stopped_recovery['last_resume_m'] = progress.distance/units
        recovery = heading_hold = heading_anchor = heading_profile_gap = None
        last_heading_miss = last_outside = edge_turn_from = None
        recalibration = False
        yaw.clear()
        last_yaw = -math.inf
        if heading_fusion is not None and result.fix.heading is not None:
            heading_fusion.reset(result.fix.heading, result.fix.heading_sigma or 2., result.fix.stamp,
                                 xy=result.fix.xy, xy_sigma=result.fix.sigma)
        position_until = result.fix.stamp+pos_lease
        world_until = result.fix.world_stamp+world_lease
        owner.valid_until = min(position_until,world_until,cutoff)
        progress_at = progress.distance,clock()
        observer.set_follow_rejoin_owner(owner)
        observer.publish(result.fix,clock()-start)
        enable_world_probe = getattr(observer,'enable_follow_world_probe',None)
        lease_event('stopped_rejoined',result.fix.stamp,result.fix.frame_seq)

    def pose_current(fix, now):
        return (fix.source == 'input_track_sift' and all(math.isfinite(v) for v in fix.xy)
                and 0 <= now-fix.stamp < pose_max_age and 0 <= fix.sigma <= 4*units
                and (fix.world_stamp is None or fix.world_stamp <= now < fix.world_stamp+world_lease))

    def origin_miss(issue):
        nonlocal origin_anchor, origin_needs_pair
        origin_anchor, origin_needs_pair = None, True
        origin_wait.update(misses=origin_wait['misses']+1, last_miss=issue)

    def arm_origin(fix, now):
        nonlocal preparing, origin_fix, origin_anchor, origin_needs_pair, walk_at, space_at, launch_deadline
        nonlocal position_until, world_until
        # 尚未提交任何键。等待不是续租；失读后用两张新的同源完整帧重查原点。
        if (now >= fix.expires or not pose_current(fix,now)
                or fix.world_stamp is not None and fix.world_stamp > fix.stamp
                or fix.phase != first.phase or fix.heading is None or not math.isfinite(fix.heading)
                or abs(angle_diff(fix.heading,source.origin_heading)) > 20.
                or math.dist(fix.xy,progress.point(progress.distance)) > 3*units or not room(fix)):
            origin_miss('origin_pose')
            return False
        if now >= origin_fix.expires:
            origin_needs_pair = True
        origin_fix = fix
        if origin_needs_pair:
            if (origin_anchor is None or now >= origin_anchor.expires
                    or math.dist(fix.xy,origin_anchor.xy) > 3*units):
                origin_anchor = fix
                return False
            origin_needs_pair = False
            origin_wait['recovered'] = True
        if now < start+first_at:
            return False
        idle = getattr(owner.adapter, 'idle', None)
        if callable(idle):
            require(idle(), '已不处于前台空闲状态，不接管按键')
        at = clock()
        require(at < origin_until, '跟飞起步前未重新获得新鲜原点证据；未按键')
        if at >= fix.expires:
            origin_miss('origin_expired_before_arm')
            return False
        # 只在无输入时重定首键；后继原启动边沿保留相对顺序和间隔，总截止不变。
        # 用控制循环的 now 对时，首键在本帧交给带绝对时限的 Owner。
        walk_at = now+(w.at-first_at)
        space_at = now+(startup_space.at-first_at) if startup_space is not None else math.inf
        position_until = fix.stamp+pos_lease
        world_until = (fix.world_stamp if fix.world_stamp is not None else fix.stamp)+world_lease
        owner.valid_until = min(position_until,world_until,cutoff)
        if heading_fusion is not None and fix.heading is not None:
            heading_fusion.reset(fix.heading, fix.heading_sigma or 2., fix.stamp, xy=fix.xy, xy_sigma=fix.sigma)
        if launch:
            launch_deadline = max(walk_at,space_at)+1.6
            owner.hold_until = min(owner.hold_until,launch_deadline)
            owner.hold_expiry_reason = '未在原起飞手势范围内确认离地'
        preparing = False  # 即使首次发键回执不明，也不回到无键准备态。
        origin_wait.update(state='armed', captured_at=fix.stamp, armed_at=at, frame_seq=fix.frame_seq)
        if watch:
            owner.watcher.start()
        return True

    def room(fix, aim=None):
        radius = fix.sigma+.4*units
        if not plan.room.clearance(fix.xy) > radius:
            return False
        if aim is None:
            return True
        if not segment_allowed(fix.xy,aim,plan.world):
            return False
        return all(plan.room.clearance(tuple(a+i/8*(b-a) for a,b in zip(fix.xy,aim))) > radius
                   for i in range(1,9))

    def lease_event(event, stamp=None, seq=None, *, issue=None):
        lease_events.append(dict(event=event, captured_at=stamp, frame_seq=seq, evaluated_at=clock(),
                                 position_until=position_until, world_until=world_until,
                                 valid_until=owner.valid_until, issue=issue))

    def refresh_world(stamp, seq):
        nonlocal world_until
        # 刷新世界证据只保当前 W 的旧位置许可，不消费升降、转向或新动作窗口。
        if not (walked and airborne and not finished_w and owner.allowed()):
            return
        with owner.lock:
            now = clock()
            if (owner.error is not None or now >= min(owner.valid_until, cutoff, owner.hold_until)
                    or owner.suspended or 'W' not in owner.held
                    or not now >= stamp or max(now,world_until) >= stamp+world_lease):
                return
            world_until = stamp+world_lease
            owner.valid_until = min(position_until, world_until, cutoff)
        lease_event('world_refreshed', stamp, seq)
        return True

    def hold_for_recalibration():
        nonlocal position_until, recalibration
        sample = getattr(observer, 'follow_position_miss', None)
        if (not callable(observe_follow) or not walked or not airborne or finished_w or recalibration
                or not isinstance(sample, tuple) or len(sample) != 3 or sample[2] != _RECALIBRATION_START
                or not owner.allowed()):
            return
        stamp, seq, reason = sample
        with owner.lock:
            now = clock()
            if (owner.error is not None or owner.suspended or 'W' not in owner.held
                    or now >= min(owner.valid_until, owner.hold_until, cutoff)
                    or not last_fix.stamp < stamp <= now or now-stamp >= .38):
                return
            # 给重新建档多两百毫秒，只保持原按键。重复拒绝不能滚动延时。
            position_until += _POSITION_RECALIBRATION_GRACE
            owner.valid_until = min(position_until, world_until, cutoff)
            recalibration = True
        lease_event('recalibration_hold', stamp, seq, issue=reason)

    def straight_hold_projection(fix):
        if heading_hold is None:
            return None
        a,b,course,furthest,end_m,action_window = heading_hold
        fraction, on_line, length = project(fix.xy,a,b)
        dx,dy = b[0]-a[0],b[1]-a[1]
        along = ((fix.xy[0]-a[0])*dx+(fix.xy[1]-a[1])*dy)/length
        if (not 0. < along < length or length*(furthest-fraction) > .6*units
                or math.dist(fix.xy,on_line)+fix.sigma > 3.5*units or not room(fix,b)):
            return None
        return fraction,length,course,action_window

    def position_hold_span(fix, a, b, length, fraction, delta, dt, before):
        # 沿程按最大允许位移预留停止缓冲及位置误差；趋势外推只用于否决越出横偏带。
        span = min(.28,(length*(1.-fraction)-2.*units-fix.sigma)/(18.*units),before-fix.stamp)
        if span <= 0.:
            return 0.
        end = tuple(x+d*span/dt for x,d in zip(fix.xy,delta))
        _, projected, _ = project(end,a,b)
        return span if math.dist(end,projected)+fix.sigma <= 3.5*units and room(fix,end) else 0.

    def straight_rejoin_window(fix, previous, base, a, b, course, length, fraction, delta):
        # 不拿移动方向代替箭头；用连续定位验证并线，并检查下一次原心跳窗口的余量。
        if (not rejoin_hold_enabled or previous is None or previous.world_stamp is None
                or not _YawResponse.confident(base) or not base.stamp < previous.stamp < fix.stamp
                or fix.stamp-previous.stamp > .20 or not 0. <= clock()-fix.stamp < .18):
            return 0.
        dt = fix.stamp-base.stamp
        motion = bearing(*delta)
        if (abs(angle_diff(motion,course)) > 25. or abs(angle_diff(motion,base.heading)) > 10.
                or math.hypot(*delta) > 18.*units*dt
                or math.dist(fix.xy,previous.xy) > (.75+18.*(fix.stamp-previous.stamp))*units):
            return 0.
        tx,ty = ((b[0]-a[0])/length,(b[1]-a[1])/length)
        def side(xy):
            return tx*(xy[1]-a[1])-ty*(xy[0]-a[0])
        initial, current, prior_side = (side(p.xy) for p in (base,fix,previous))
        inward = -math.copysign(1.,initial)
        if (abs(initial) < .8*units or inward*(current-initial) < .45*units
                or abs(current) > abs(initial) or inward*(current-prior_side) < -.15*units):
            return 0.
        # 中间帧要支持同一段位移，孤立的单次跳变不增加持键许可。
        f = (previous.stamp-base.stamp)/dt
        if math.dist(previous.xy,tuple(p+f*d for p,d in zip(base.xy,delta))) > .75*units:
            return 0.
        return position_hold_span(fix,a,b,length,fraction,delta,dt,base.stamp+_HEADING_HOLD_SECONDS)

    def vertical_held(at):
        if not vertical_continuity or pending is None:
            return False
        action, _, end, _ = pending
        return (not (launch and action is launch[0]) and owner.held.get(action.value)==end
                and action.value not in owner.releasing and at < end-.04)

    def vertical_hold_span(fix, previous, base, a, b, length, fraction, delta, course, limit):
        if (previous is None or previous.world_stamp is None
                or not 0. <= clock()-min(previous.stamp,previous.world_stamp) < .55
                or base.heading_sigma is None or not 0. < base.heading_sigma <= 10.
                or not pending[1] <= base.stamp < previous.stamp < fix.stamp
                or not 0. <= clock()-fix.stamp < .18 or not 0. < fix.stamp-previous.stamp <= .20):
            return 0.
        previous_projection = straight_hold_projection(previous)
        if previous_projection is None:
            return 0.
        step = fix.stamp-previous.stamp
        dt = fix.stamp-base.stamp
        motion = bearing(*delta)
        ux,uy = unit(course)
        along = delta[0]*ux+delta[1]*uy
        if (along < max(.8*units,math.hypot(fix.sigma,base.sigma)) or math.hypot(*delta) > 18.*units*dt
                or (fraction-previous_projection[0])*length < step*units
                or math.dist(fix.xy,previous.xy) > (.75+18.*step)*units
                or abs(angle_diff(motion,course)) > 18. or abs(angle_diff(motion,base.heading)) > 12.):
            return 0.
        rel = (previous.stamp-base.stamp)/dt
        if math.dist(previous.xy,tuple(p+d*rel for p,d in zip(base.xy,delta))) > .75*units:
            return 0.
        return position_hold_span(fix,a,b,length,fraction,delta,dt,min(limit,pending[2]-.04))

    def next_action_distance():
        return min(target,plan.distance_at(plan.vertical[next_action].at)) if next_action < len(plan.vertical) else target

    def hold_straight_without_arrow(fix, previous):
        nonlocal heading_hold, position_until
        if not (walked and airborne and not finished_w and last_control is not None
                and fix.world_stamp is not None and owner.allowed()):
            return
        base = last_control
        limit = base.stamp + _HEADING_HOLD_SECONDS
        now = clock()
        vertical = pending is not None
        if now >= limit or vertical and not vertical_held(now):
            return
        if heading_hold is None:
            until = progress.distance + 12.*units
            action_window = False
            if vertical:
                # 已开始的升降按剩余时长限制，不把它的源终点当作当前平面航段边界。
                until = min(until,next_action_distance())
            elif next_action < len(plan.vertical):
                action = plan.vertical[next_action]
                due = plan.distance_at(action.at)
                if until >= due:
                    if due <= progress.distance:
                        return
                    until = min(until,plan.distance_at(action.until),due+_VERTICAL_START_ALLOWANCE_M*units)
                    action_window = True
            if until >= target:
                return
            start_xy, end_xy = progress.point(progress.distance), progress.point(until)
            chord = math.dist(start_xy,end_xy)
            if (chord < (5. if action_window or vertical else 11.)*units
                    or vertical and chord < .98*(until-progress.distance) or not room(fix,end_xy)):
                return
            course = bearing(end_xy[0]-start_xy[0],end_xy[1]-start_xy[1])
            if abs(angle_diff(base.heading,course)) > 18.:
                return
            if vertical:
                # 录制采样不一定等距；短折返或局部尖角不能被间隔取点漏掉。
                lo,hi = (bisect_right(plan.distances,s) for s in (progress.distance,until))
                points = plan.geometry[lo:hi]
            else:
                points = (progress.point(progress.distance+(until-progress.distance)*i/6) for i in range(1,6))
            if any(math.dist(point,project(point,start_xy,end_xy)[1]) > .6*units for point in points):
                return
            heading_hold = (start_xy,end_xy,course,0.,until,action_window)
        projected = straight_hold_projection(fix)
        if projected is None:
            return
        a,b,course,furthest,until,action_window = heading_hold
        fraction,length,_,_ = projected
        catchup = (fix.xy[0]-base.xy[0],fix.xy[1]-base.xy[1])
        moved = math.hypot(*catchup)
        if (length*(1.-fraction) < (.5 if action_window else 2.)*units
                or moved < max(.8*units,math.hypot(fix.sigma,base.sigma))):
            return
        rejoining = abs(angle_diff(bearing(*catchup),course)) > 18.
        if vertical:
            span = vertical_hold_span(fix,previous,base,a,b,length,fraction,catchup,course,limit)
        elif rejoining:
            span = 0. if action_window else straight_rejoin_window(fix,previous,base,a,b,course,length,fraction,catchup)
        else:
            span = .28
        if span <= 0.:
            return
        with owner.lock:
            now = clock()
            if (owner.error is not None or owner.suspended or 'W' not in owner.held
                    or now >= min(owner.valid_until, owner.hold_until, cutoff, limit)
                    or (vertical or rejoining) and now >= fix.stamp+span or vertical and not vertical_held(now)):
                return
            heading_hold = (a,b,course,max(fraction,furthest),until,action_window)
            new_until = min(limit, fix.stamp+span)
            extended = new_until > position_until
            if extended:
                position_until = new_until
                owner.valid_until = min(position_until, world_until, cutoff)
        if vertical and callable(offer_motion):
            offer_motion(fix,bearing(*catchup),before=min(fix.stamp+.20,new_until,world_until))
        if extended:
            lease_event('heading_hold',fix.stamp,fix.frame_seq,issue='fresh_vertical_motion_only' if vertical
                        else 'fresh_straight_rejoin_only' if rejoining else 'fresh_straight_motion_only')
        return True

    def verified_straight_limit(fix):
        if heading_hold is None or heading_hold[3] == 0.:
            return None
        projected = straight_hold_projection(fix)
        if projected is None or abs(angle_diff(fix.heading,projected[2])) > 25.:
            return None
        return heading_hold[4]

    def wait_for_heading_profile():
        nonlocal heading_profile_gap
        gap = getattr(observer, 'follow_profile_gap', None)
        if (gap is None or heading_anchor is None or pending is None or not airborne or finished_w
                or owner.suspended or 'W' not in owner.held or pending[0].value not in owner.held):
            return False
        _, previous = heading_anchor
        if (not 0. < gap-previous.stamp <= .18
                or heading_profile_gap not in (None, gap)
                or clock() >= min(owner.valid_until, owner.hold_until, pending[2], cutoff)):
            return False
        heading_profile_gap = gap
        return True  # 等待原尺度被新帧复核；失读本身没有票、没有续期。

    def cruise_anchor_limit():
        limit = progress.distance+9*units
        if (not cruise_anchor_enabled or limit >= target
                or next_action < len(plan.vertical) and limit >= plan.distance_at(plan.vertical[next_action].at)):
            return None  # 不跨未来升降锚点或前进收尾。
        return limit

    def fresh_cruise_heading(fix):
        return (fix.heading is not None and math.isfinite(fix.heading)
                and fix.heading_sigma is not None and 0. < fix.heading_sigma <= 5.
                and 0. <= clock()-fix.stamp < .18)

    def keep_heading_anchor(fix):
        # 连贯的同帧实测位置只保留第一票，不续期、不推进、不发新键。
        if (heading_anchor is None or not walked or not airborne or finished_w or owner.suspended
                or fix.world_stamp is None or 'W' not in owner.held):
            return False
        anchor, previous = heading_anchor
        cruise = pending is None
        if cruise:
            limit = cruise_anchor_limit()
            if limit is None or heading_profile_gap is not None or last_control is None:
                return False  # 纯巡航不跨任何定位缺口。
        elif pending[0].value in owner.held:
            limit = min(next_action_distance(), progress.distance+9*units)
        else:
            return False
        across_profile = heading_profile_gap is not None and previous.stamp < heading_profile_gap
        if across_profile and (fix.profile_rechecked_after != heading_profile_gap or fix.stamp <= heading_profile_gap):
            return False
        dt = fix.stamp-previous.stamp
        if (not 0. < dt <= (FOLLOW_PROFILE_RECHECK_SECONDS if across_profile else .18)
                or not 0. < fix.stamp-anchor.stamp <= _HEADING_ANCHOR_SECONDS):
            return False
        course = progress.straight_course(limit)
        if (course is None or abs(angle_diff(anchor.heading,course)) > 18.
                or fix.heading is not None and abs(angle_diff(fix.heading,anchor.heading)) > 18.):
            return False
        a,b = progress.point(progress.distance), progress.point(limit)
        f,point,length = project(fix.xy,a,b)
        prev_f,_,_ = project(previous.xy,a,b)
        if (not 0. < f < 1. or length*(prev_f-f) > .5*units
                or math.dist(fix.xy,point)+fix.sigma > 5.*units
                or math.dist(fix.xy,previous.xy) > (.75+18.*dt)*units):
            return False
        dx,dy = fix.xy[0]-anchor.xy[0],fix.xy[1]-anchor.xy[1]
        if cruise:
            if (not room(fix,b) or math.hypot(dx,dy) >= max(units,math.hypot(fix.sigma,anchor.sigma))
                    and abs(angle_diff(bearing(dx,dy),anchor.heading)) > 18.):
                return False
            if fix.heading is None:
                return True
            # 第二票须独立读到可靠箭头，且两票均与可分辨的实际移动相符。
            first_f,_,_ = project(anchor.xy,a,b)
            dx,dy = (v-p for v,p in zip(fix.xy,last_control.xy))
            if (not fresh_cruise_heading(fix) or abs(angle_diff(fix.heading,course)) > 18.
                    or not 0. < fix.stamp-last_control.stamp < .65 or length*(f-first_f) < .5*units
                    or math.hypot(dx,dy) < max(units,math.hypot(fix.sigma,last_control.sigma))):
                return False
            motion = bearing(dx,dy)
            return (abs(angle_diff(motion,course)) <= 25.
                    and max(abs(angle_diff(motion,h)) for h in (anchor.heading,fix.heading)) <= 18.)
        if math.hypot(dx,dy) < max(units, math.hypot(fix.sigma,anchor.sigma)):
            return not across_profile  # 隔着尺度失读，位移必须可分辨，不能只靠旧方向。
        return abs(angle_diff(bearing(dx,dy),course)) <= 18.

    def renew(fix):
        nonlocal recovery, position_until, world_until, recalibration, heading_hold, last_control, last_outside
        nonlocal heading_anchor, heading_profile_gap
        world = fix.stamp if fix.world_stamp is None else fix.world_stamp
        with owner.lock:
            require(owner.error is None and clock() < owner.valid_until, owner.error or '跟飞观测租期已过')
            position_until = fix.stamp+pos_lease
            recalibration = False
            heading_hold = None
            heading_anchor = heading_profile_gap = None
            last_control = fix
            last_outside = None
            world_until = max(world_until, world+world_lease)
            owner.valid_until = min(position_until, world_until, cutoff)
        if recovery is not None:
            lease_event('recovered', fix.stamp, fix.frame_seq, issue=recovery.cause)
            observation_report['last_recovery'] = dict(first_at=recovery.first_at, resumed_at=clock(),
                misses=recovery.misses, frame_seq=fix.frame_seq,
                first_vote=recovery.anchor.frame_seq if recovery.anchor is not None else fix.frame_seq)
            recovery = None
            observation_report['recovered'] += 1

    def send_timing(row, ready, publish_ms):
        return dict(pose_ready_at=ready, publish_ms=publish_ms,
                    capture_to_ready_ms=round(1000.*(ready-fix.stamp),2),
                    ready_to_send_ms=round(1000.*(row['send_at']-ready),2),
                    admission_ms=row.get('admission_ms'))

    def down(key, seconds=None, *, timing=None):
        nonlocal walk_at, space_at
        now = clock()
        # W 使用同一个绝对截止，不把另一次取时算出的剩余时长加到 now 上。
        end = key_deadline if key == 'W' else now+seconds
        require(now < end <= key_deadline, '剩余跟飞时间不足完成原动作')
        row = {}
        def still_allowed():
            if key == 'W':
                return before_walk is None or 'Space' in owner.held and 'Space' not in owner.releasing
            return (key == 'S' or key == 'Space' and startup_space is not None and next_action == 0
                    or 'W' in owner.held)
        owner.apply(Edge(0.,'down',key,until=end-now), now, row, phase_ok=still_allowed)
        if origin_wait is not None and startup_space is not None and next_action == 0:
            if key == 'W' and startup_space.at > w.at:
                space_at = row['send_at']+(startup_space.at-w.at)
            elif key == 'Space' and before_walk is not None:
                walk_at = row['send_at']+(w.at-before_walk.at)
        if timing is not None:
            ready, published, diagnostics = timing
            diagnostics.update(captured_at=fix.stamp, send_at=row['send_at'], receipt_at=row['receipt_at'],
                               release_due_at=end, **send_timing(row,ready,published))
        return row['send_at'], end

    def start_original_space(now):
        nonlocal pending, next_action
        action = startup_space
        row = dict(key=action.value, source_at=action.at, seconds=action.until-action.at, launch=bool(launch))
        if origin_wait is not None:
            row['startup'] = True
        sent,end = down(action.value,action.until-action.at,timing=(now,0.,row))
        rows.append(row)
        pending = action,sent,end,row
        next_action += 1

    def release(key, end):
        if key in owner.releasing:
            owner._release(key, end, wait=True)
        row = {}
        owner.release_receipt(key,row,end)
        require(row.get('state') == 'sent', '原动作松键未确认：'+key)
        return row

    def settle_vertical():
        nonlocal pending
        if pending is None or not walked or not airborne:
            return
        action, sent, end, row = pending
        if action.value in owner.held and clock() < end:
            return
        # 先消费到期松键回执，再决定是否仍处于升降。失读帧无权拖到期或阻碍阶段交接。
        owner._release(action.value,end,wait=True)
        receipt = release(action.value,end)
        require(receipt['receipt_at'] <= end+owner.lateness(Edge(0.,'up',action.value)), '按键松开错过绝对截止')
        row.update(released=True, held_seconds=receipt['send_at']-sent,
                   release_at=receipt['send_at'], release_receipt_at=receipt['receipt_at'],
                   post_release_offset_m=(progress.distance-plan.distance_at(action.until))/units)
        pending = None

    def brake_on_rejection(reason):
        seconds = _FAILURE_BRAKE_SECONDS
        if not seconds:
            return
        row = report['failure_brake'] = dict(reason=reason, status='skipped', requested_seconds=seconds,
                                            frame_seq=fix.frame_seq if fix is not None else None)
        # 不在已取消、失焦、定位失效或输入状态未知之后重新取得输入权。
        if (not walked or not airborne or finished_w or fix is None or fix.phase != 'air'
                or fix.world_stamp is None or not room(fix) or 'W' not in owner.held):
            row['skip_reason'] = '未确认正在安全的空中控制状态'
            return
        sent = {}
        stopping = False
        try:
            owner.check()
            now = clock()
            if (not 0. <= now-fix.stamp < .18 or not 0. <= now-fix.world_stamp < .45
                    or now+seconds+.025 >= min(owner.valid_until,owner.hold_until,cutoff)):
                row['skip_reason'] = '新鲜观测不足以完成刹车脉冲'
                return
            row['before_brake'] = {}
            stopping = True
            for key in tuple(owner.held):
                record = owner._release(key,wait=True)
                require(record is not None and record.get('state') == 'sent', '刹车前松键未确认')
                row['before_brake'][key] = record['send_at']
                if pending is not None and pending[0].value == key:
                    _, pressed, _, action_row = pending
                    action_row.update(released=True, interrupted_by_brake=True,
                                      held_seconds=record['send_at']-pressed)
            owner.check()
            wait(0.04)
            at = clock()
            require(at+seconds+.015 < min(owner.valid_until,owner.hold_until,cutoff), '刹车窗口已过')
            owner.apply(Edge(0.,'down','W',until=seconds),at,sent,
                        phase_ok=lambda: not owner.held and not owner.releasing and clock()-fix.stamp < .18
                        and clock()-fix.world_stamp < .45)
            row.update(status='sent', send_at=sent['send_at'])
            end = at+seconds
            wait(max(0.,end-clock()))
            owner.check()
            receipt = release('W',end)
            row.update(status='released', release_at=receipt['send_at'], held_seconds=receipt['send_at']-sent['send_at'])
            return True
        except Exception as exc:
            if 'send_at' in sent and row['status'] != 'sent':
                row.update(status='unconfirmed', send_at=sent['send_at'])
            row['detail'] = str(exc)
            return stopping or owner.error is not None

    def stop_with_brake(reason):
        if reason in _EVIDENCE_REASONS.values():
            request_rejoin(reason)
        brake_on_rejection(reason)
        raise ReplayDenied(reason)

    def brake_before_heading_expiry(fix, previous):
        # 两次有效定位仍显示在移动，但没有方向可用于续飞。只在许可将到期时留出一次刹车窗口。
        base = last_control
        seconds = _FAILURE_BRAKE_SECONDS
        now = clock()
        remaining = owner.valid_until-now
        if (not seconds or base is None or previous is None or now-base.stamp < .40
                or not seconds+.025 < remaining <= seconds+.12
                or pending is not None or finished_w or not .0 < fix.stamp-previous.stamp <= .20):
            return False
        dx,dy = fix.xy[0]-base.xy[0],fix.xy[1]-base.xy[1]
        moved = math.hypot(dx,dy)
        sigma = math.hypot(fix.sigma,base.sigma)
        if (not max(1.5*units,sigma) <= moved <= 18.*units*(fix.stamp-base.stamp)+sigma
                or abs(angle_diff(bearing(dx,dy),base.heading)) > 45.
                or math.dist(fix.xy,previous.xy) > (1.+18.*(fix.stamp-previous.stamp))*units):
            return False
        request_rejoin(_EVIDENCE_REASONS['heading'])
        return brake_on_rejection(_EVIDENCE_REASONS['heading'])

    def defer_turn(now):
        if (now-last_yaw < .12-1e-9 or now-fix.stamp > (.14 if cap > 6. else .38)
                or pending is not None and (pending[0].value not in owner.held or pending[2]-now <= .04)):
            raise _TurnDeferred

    def skip(kind, *, keep_anchor=False):
        nonlocal recovery, last_heading_miss, heading_anchor, heading_profile_gap
        if kind != 'heading':
            last_heading_miss = None
        counts[kind] += 1
        if recovery is None:
            recovery = _Recovery(clock())
            observation_report['episodes'] += 1
        recovery.reject(kind,keep_anchor=keep_anchor)
        if not keep_anchor:
            heading_anchor, heading_profile_gap = None, None
        yaw.clear()
        endpoint.clear()
        native = getattr(observer, 'diagnostics', {}).get('last', {})
        stamp = fix.stamp if fix is not None else native.get('stamp')
        seq = fix.frame_seq if fix is not None else native.get('frame_seq')
        detail = (native.get('soft_miss') if fix is None else native.get('heading_reason') if kind == 'heading' else None)
        lease_event('skipped', stamp, seq, issue=f'{kind}: {detail}' if detail else kind)

    def try_edge_return(exc, previous):
        nonlocal edge_turn_from, last_yaw
        # 只在正常纠偏线外很薄的一圈试一次回正；旧定位许可、里程和动作窗口都不动。
        if (not isinstance(exc, _OutsideProjection) or pending is not None or finished_w or not airborne
                or fix.world_stamp is None or 'W' not in owner.held or not yaw.confident(fix)
                or exc.offset > 9.*units or exc.offset+fix.sigma > (_FOLLOW_CROSS_TRACK_M+_EDGE_RETURN_MARGIN_M)*units
                or exc.distance < progress.distance-.5*units):
            return False
        now = clock()
        dt = fix.stamp-previous.stamp
        if (now-last_control.stamp >= _EDGE_RETURN_SECONDS or now-fix.stamp >= .14
                or not 0. <= now-fix.world_stamp < .45 or owner.valid_until-now <= .15 or dt > .18):
            return False
        limit = exc.distance+9.*units
        if limit >= target or (next_action < len(plan.vertical) and limit >= plan.distance_at(plan.vertical[next_action].at)):
            return False
        course = progress.straight_course(limit)
        if course is None or progress.bend(limit) or abs(angle_diff(fix.heading,course)) > 30.:
            return False
        point = progress.point(exc.distance)
        h = math.radians(course)
        def lateral(xy):
            return math.cos(h)*(xy[1]-point[1])-math.sin(h)*(xy[0]-point[0])
        side, old_side = lateral(fix.xy), lateral(previous.xy)
        if side*old_side <= 0. or abs(old_side) > 9.*units or abs(side) > abs(old_side)+.25*units:
            return False
        aim = progress.point(limit)
        heading = progress.return_heading(bearing(aim[0]-fix.xy[0],aim[1]-fix.xy[1]),course)
        inward = angle_diff(heading,course)
        if inward*side >= 0. or abs(inward) < 10. or not room(fix,aim):
            return False
        rad = math.radians(heading)
        tip = (fix.xy[0]+9.*units*math.cos(rad),fix.xy[1]+9.*units*math.sin(rad))
        if not room(fix,tip):
            return False
        now = clock()
        if now-last_control.stamp >= _EDGE_RETURN_SECONDS or owner.valid_until-now <= .15 or now-fix.stamp >= .14:
            return False
        if edge_turn_from is last_control or now-last_yaw < .12-1e-9:
            return True
        if fix.stamp <= yaw.receipt_at:
            return False
        pixels = progress.steering(fix,heading,6.)
        if not pixels:
            return True  # 已朝内并回，不追加转向；仍只用原截止。
        def defer(at):
            if (not 0. <= at-fix.stamp < .14 or at-last_control.stamp >= _EDGE_RETURN_SECONDS
                    or owner.valid_until-at <= .15 or at-fix.world_stamp >= .45):
                raise _TurnDeferred

        row = {}
        try:
            defer(clock())
            owner.apply(Edge(0.,'turn',(pixels,0)), clock(), row,
                        phase_ok=lambda: 'W' in owner.held and not owner.releasing,
                        defer_near_release=defer)
        except _TurnDeferred:
            if 'send_at' in row:
                raise
            return False
        edge_turn_from = last_control
        last_yaw, yaw.receipt_at = row['send_at'], row['receipt_at']
        edge_returns.append(dict(frame_seq=fix.frame_seq, pixels=pixels, cross_track_m=exc.offset/units,
                                 heading=fix.heading, aim=heading, **row))
        lease_event('edge_return',fix.stamp,fix.frame_seq,issue='turn_only')
        return True

    def reject_projection(exc):
        nonlocal last_outside
        detail = str(exc)
        observation_report['last_projection_issue'] = detail
        previous_outside = last_outside if recovery is not None and recovery.cause == 'projection' else None
        last_outside = fix if detail.endswith(_OUTSIDE_TRACK) else None
        skip('projection')
        if (resilient_enabled and isinstance(exc, _OutsideProjection)
                and exc.offset + fix.sigma <= _RESILIENT_CROSS_TRACK_REJOIN_M * units
                and last_control is not None):
            # 分层横偏纠偏（10–25m）：先尝试边缘回切，否则平滑转入停 W 刹车回线，不直接炸停。
            if previous_outside is not None and (edge_turn_from is last_control or try_edge_return(exc, previous_outside)):
                return
            request_rejoin(_EVIDENCE_REASONS['projection'])
        if (last_outside is None or previous_outside is None or last_control is None
                or not 0. < fix.stamp-previous_outside.stamp < .25
                or math.dist(fix.xy,previous_outside.xy) > (1.+18.*(fix.stamp-previous_outside.stamp))*units):
            return
        # 并回只用原权限下连续有效的位姿；已提交后等反馈，不因下一帧仍在线外就反手刹停。
        # 到期仍未回到当前段会松键。过期、失焦、地图余量不足都不会走到这里。
        if edge_turn_from is last_control or try_edge_return(exc,previous_outside) or fix.stamp-last_control.stamp < .15:
            return
        reason = _EVIDENCE_REASONS['projection']
        request_rejoin(reason)
        if brake_on_rejection(reason):
            raise ReplayDenied(reason) from exc

    def recovery_vote(fix):
        recovery.anchor = fix
        lease_event('anchor_only',fix.stamp,fix.frame_seq,issue=recovery.cause)

    def check_owner():
        if preparing:
            require(owner.allowed(), '输入轨回放：失焦、取消、窗口更换或任务停止')
            require(clock() < origin_until, '跟飞起步前未重新获得新鲜原点证据；未按键')
            return
        try:
            owner.check()
        except ReplayDenied as exc:
            if '位置心跳或起步证据租期过期' in str(exc) and owner.release_error is None:
                if world_until < min(position_until,cutoff):
                    request_rejoin(_EVIDENCE_REASONS['world'])
                    raise ReplayDenied(_EVIDENCE_REASONS['world']) from exc
                if recovery is not None:
                    request_rejoin(_EVIDENCE_REASONS[recovery.cause])
                    raise ReplayDenied(_EVIDENCE_REASONS[recovery.cause]) from exc
                request_rejoin(_EVIDENCE_REASONS['position'])
            raise

    owner.valid_until = min(position_until, world_until, cutoff)
    fix = first
    try:
        if watch and not preparing:
            owner.watcher.start()
        while True:
            try:
                check_owner()
                settle_vertical()
                require(clock() < cutoff, '跟飞超过本次时限')
                fix = None  # 观察抛错时不把上一候选记成本次失败帧。
                if walked and airborne and callable(enable_world_probe):
                    enable_world_probe()
                    enable_world_probe = None
                if (callable(observe_recovery) and walked and airborne and not finished_w
                        and 'W' in owner.held and owner.valid_until == position_until < world_until
                        and recovery is not None and (recovery.anchor is not None
                             or getattr(observer,'follow_pose_priority',False))):
                    fix = observe_recovery(refresh_world, before=position_until)
                else:
                    fix = observe_follow(refresh_world) if callable(observe_follow) else observe_control()
                now = clock()
                if fix is None:
                    if preparing:
                        origin_miss('position')
                    else:
                        native = getattr(observer,'diagnostics',{}).get('last',{})
                        if native.get('soft_miss') in ('world_quality_unknown','world_hud_quality_unknown'):
                            skip('world')
                        else:
                            skip('position', keep_anchor=wait_for_heading_profile())
                            hold_for_recalibration()
                check_owner()
                settle_vertical()
                if fix is None:
                    wait(.005)
                    continue
                require(fix.stamp > last_fix.stamp and fix.token == first.token
                        and (fix.frame_id is None or last_fix.frame_id is None or fix.frame_id > last_fix.frame_id),
                        '录制跟飞定位帧重复或所属运行已变化')
                last_fix = raw_fix = fix
                if preparing:
                    if not arm_origin(fix,now):
                        continue
                elif not pose_current(fix,now):
                    skip('position')
                    continue
                confirming_launch = (not plan.ground_only) and fix.phase == 'air' and not airborne
                if confirming_launch and (next_action == 0 or pending is None or fix.stamp < pending[1]):
                    skip('phase')
                    continue
                if plan.ground_only:
                    if fix.phase != 'ground':
                        skip('phase')
                        continue
                elif fix.phase != 'air' and (fix.phase != 'ground' or (airborne and not plan.dismount_at_end)):
                    skip('phase')
                    continue
                require(room(fix), '实测位置缺少地图边界余量')
                if heading_fusion is not None:
                    heading_fusion.update_position(
                        fix.xy, fix.sigma, fix.stamp, units=units,
                        moving_forward=walked and not finished_w and 'W' in owner.held,
                    )
                if fix.heading is None or not math.isfinite(fix.heading):
                    fused = (heading_fusion.estimate(fix.stamp)
                             if heading_fusion is not None and walked and airborne and not finished_w else None)
                    if fused is not None:
                        fix = replace(fix, heading=fused.heading, heading_sigma=fused.sigma_deg)
                    else:
                        preserve = keep_heading_anchor(fix)
                        skip('heading', keep_anchor=preserve)
                        if preserve:
                            heading_anchor = heading_anchor[0],fix
                            lease_event('anchor_retained',fix.stamp,fix.frame_seq,
                                        issue='cruise_position_only' if pending is None else 'position_only')
                        holding = hold_straight_without_arrow(fix,last_heading_miss)
                        if (holding and pending is None and now-last_control.stamp >= _HEADING_HOLD_SECONDS-.23
                                and owner.valid_until-clock() > .145):
                            stop_with_brake(_EVIDENCE_REASONS['heading'])
                        if not holding and brake_before_heading_expiry(fix,last_heading_miss):
                            raise ReplayDenied(_EVIDENCE_REASONS['heading'])
                        last_heading_miss = fix
                        # 临近未开始的动作只撤掉额外等待资格；等完整位姿确认是否真的错过。
                        continue
                elif heading_fusion is not None:
                    heading_fusion.update_arrow(fix.heading, fix.heading_sigma or 2., fix.stamp)
                last_heading_miss = None
                if (heading_anchor is not None and (heading_profile_gap is not None or heading_anchor[1] is not heading_anchor[0])
                        and not keep_heading_anchor(fix)):
                    recovery.anchor = heading_anchor = heading_profile_gap = None
                verified_limit = verified_straight_limit(fix) if recovery is not None else None
                if (recovery is not None and heading_hold is not None and heading_hold[3] > 0.
                        and heading_hold[5] and verified_limit is None):
                    # 窄直段证明失效，回到原有序投影重新取证；既不补升降也不继续借此续期。
                    heading_hold = None
                    skip('projection')
                    continue
                single_frame_recover = (
                    resilient_enabled and recovery is not None and recovery.anchor is None
                    and walked and airborne and last_control is not None
                    and math.dist(fix.xy, last_control.xy) <= (2.5 + 22. * max(0., fix.stamp - last_control.stamp)) * units
                )
                first_vote = recovery is not None and recovery.anchor is None and not single_frame_recover
                if first_vote and not (walked and airborne):
                    recovery_vote(fix)
                    continue
                if confirming_launch:
                    with owner.lock:
                        require(owner.error is None and clock() < owner.hold_until,
                                owner.error or owner.hold_expiry_reason)
                        owner.hold_until = math.inf
                        airborne = True
                if walked and not finished_w:
                    require('W' in owner.held, '前进已松开，不自动补按')
                if not ground and before_walk is not None and next_action == 0 and now >= space_at:
                    renew(fix)
                    start_original_space(now)
                    continue
                if not walked and now >= walk_at:
                    require(abs(angle_diff(fix.heading,source.origin_heading)) <= 20., '跟飞起步实测朝向已改变')
                    require(math.dist(fix.xy, progress.point(progress.distance)) <= 3*units,
                            '跟飞离开原始起步范围')
                    if not airborne and launch is None:
                        raise ReplayDenied('缺少起飞依据')
                    renew(fix)
                    down('W')
                    walked = True
                    progress_at = (progress.distance,now)
                if ground and (not airborne or next_action == 0):
                    require(math.dist(fix.xy,progress.point(progress.distance)) <= 3*units,
                            '跟飞起飞前离开原始起步范围')
                    renew(fix)
                    observer.accept(fix)
                    if next_action == 0 and (walked or launch[0].at < w.at) and now >= space_at:
                        require(abs(angle_diff(fix.heading,source.origin_heading)) <= 20.
                                and math.dist(fix.xy,progress.point(progress.distance)) <= 3*units,
                                '跟飞起飞前位置或朝向已改变')
                        start_original_space(now)
                    if now >= launch_deadline:
                        raise ReplayDenied('未在原起飞手势范围内确认离地')
                    continue
                if not walked:
                    renew(fix)
                    continue
                if finished_w and fix.stamp <= endpoint_started:
                    continue
                # 未通过整套位姿与航向检查前，试投影不更新已确认航程或定位先验。
                try:
                    if first_vote:
                        proposal,offset = progress.recovery_preview(fix,verified_limit)
                    else:
                        proposal = copy(progress)
                        if recovery is not None:
                            proposal.previous = recovery.anchor
                        offset = proposal.observe(fix,reconcile=recovery is not None,verified_limit=verified_limit)
                except ReplayDenied as exc:
                    reject_projection(exc)
                    continue
                dx, cap = 0, 6.
                at_w_end = proposal.distance >= target-.35*units and math.dist(fix.xy,proposal.point(target)) <= 2*units
                if not finished_w and not at_w_end:
                    bend = proposal.bend(target)
                    course = None if bend else proposal.straight_course(target)
                    lengths = (9., 7., 5., 3., 1.5) if course is not None else proposal.lookahead(target, bend=bend)
                    for length in lengths:
                        aim = proposal.point(min(target,proposal.distance+length*units))
                        if room(fix,aim):
                            if length < 9.:
                                bend = 0.  # 远弦净空不够时，短弦只使用原有力度。
                            if length < 7.:
                                course = None
                            break
                    else:
                        if first_vote:
                            skip('course')
                            continue
                        stop_with_brake('当前纠偏路径缺少地图边界余量')
                    try:
                        aim_heading = proposal.aim_heading(fix, aim)
                    except ReplayDenied:
                        skip('course')
                        continue
                    if not first_vote:
                        heading = proposal.return_heading(aim_heading, course)
                        error = angle_diff(heading, fix.heading)
                        command_error, rate = error, None
                        # 急弯的大误差仍按原力度；接近出口时才按实测转速收力。
                        if course is not None or bend and abs(error) <= 28.:
                            command_error, rate, held_for = yaw.straight_error(fix, now, error)
                            if held_for is not None:
                                yaw_holds.append(dict(frame_seq=fix.frame_seq, captured_at=fix.stamp,
                                                      error=error, rate=rate, reason=held_for))
                        cap = yaw.cap(fix, now, error, bend, resilient=resilient_enabled)
                        dx = proposal.steering(fix, (fix.heading+command_error) % 360., cap)
                        yaw.remember(fix, now)
                if first_vote:
                    if (recovery.cause == 'heading' and not finished_w
                            and (pending is not None or cruise_anchor_limit() is not None and fresh_cruise_heading(fix))):
                        heading_anchor = fix,fix
                    recovery_vote(fix)
                    continue
                settle_vertical()
                recovered_frame = recovery is not None
                renew(fix)
                progress = proposal
                observer.accept(raw_fix)
                publish_started = clock()
                observer.publish(raw_fix,now-start)
                publish_ms = round(1000.*(clock()-publish_started),2)
                if not finished_w:
                    # 航程只触发尚未开始的动作；已按下的升降由原绝对松键时刻结束。
                    # 水平进度比源录制快不是高度证据，不在源升降终点刹停，也不延长按键。
                    if progress.distance >= progress_at[0]+.7*units:
                        progress_at = (progress.distance,now)
                    if now-progress_at[1] > stall_limit:
                        stop_with_brake('输入轨回放：跟飞失去实测前进进度')
                    if next_action < len(plan.vertical) and pending is None:
                        action = plan.vertical[next_action]
                        due = plan.distance_at(action.at)
                        if progress.distance >= due:
                            action_end = plan.distance_at(action.until)
                            report['vertical_start'] = dict(key=action.value, source_at=action.at, frame_seq=fix.frame_seq,
                                start_m=due/units, end_m=action_end/units, observed_m=progress.distance/units,
                                recovered_frame=recovered_frame, allowance_m=_VERTICAL_START_ALLOWANCE_M)
                            if not _vertical_start_allowed(progress.distance,due,action_end,units):
                                stop_with_brake(f'输入轨回放：已越过源 {action.value} 升降开始窗口，不补发')
                            row = dict(key=action.value, source_at=action.at, seconds=action.until-action.at,
                                       press_offset_m=(progress.distance-due)/units, recovered_frame=recovered_frame)
                            sent,end = down(action.value,action.until-action.at,timing=(now,publish_ms,row))
                            if action.source_at is not None:
                                row.update(recorded_vertical_edited=True, original_track_at=action.source_at,
                                           trigger_track_at=action.at+getattr(source, 'source_start', 0.))
                            rows.append(row)
                            pending = action,sent,end,row
                            next_action += 1
                    if at_w_end and pending is None:
                        require(next_action == len(plan.vertical), '末段升降尚未完成，不在终点补做')
                        require(owner._release('W',wait=True) is not None, '末段停止前进未确认')
                        w_receipt = release('W',key_deadline)
                        finished_w = True
                        endpoint_started = w_receipt['receipt_at']
                        terminal_evidence_after = endpoint_started
                        report['tail'] = dict(w_released_at=w_receipt['send_at']-start)
                        continue
                    if pending is not None:
                        require(progress.distance <= target+2*units, '末段升降未松开且超过前进收尾范围')
                    if dx and now-last_yaw >= .12-1e-9:
                        row = {}
                        try:
                            defer_turn(clock())
                            owner.apply(Edge(0.,'turn',(dx,0)), clock(), row, phase_ok=lambda: 'W' in owner.held,
                                        defer_near_release=defer_turn)
                        except _TurnDeferred:
                            if row.get('send_at') is not None:
                                raise
                            report['deferred_turns'] = report.get('deferred_turns',0)+1
                            continue
                        finally:
                            if 'send_at' in row:
                                details = dict(at=now-start, pixels=dx, cross_track_m=offset/units,
                                               captured_at=fix.stamp, frame_seq=fix.frame_seq,
                                               heading=fix.heading, heading_sigma=fix.heading_sigma, aim=heading,
                                               chord_heading=aim_heading, error=error, bend=bend, cap=cap, command_error=command_error,
                                               straight_course=course, heading_rate=rate, lookahead_m=length,
                                               saturated=abs(dx) < round(abs(command_error)*plan.ppd),
                                               nominal=(-1 if not plan.invert else 1)*dx/plan.ppd,
                                               confident=yaw.confident(fix), send_at=row['send_at'],
                                               receipt_at=row.get('receipt_at'), state=row['state'],
                                               **send_timing(row,now,publish_ms))
                                if len(yaw_rows) < 256:
                                    yaw_rows.append(details)
                        last_yaw = row['send_at']
                        yaw.receipt_at = row['receipt_at']
                        yaw.last = details
                        if heading_fusion is not None and row.get('receipt_at') is not None:
                            heading_fusion.predict_yaw(details['nominal'], row['receipt_at'])
                    continue
                require(now-endpoint_started < tail_budget, '终点位置未得到多帧确认')
                if not brake_started and plan.brake is not None:
                    brake_seconds = plan.brake.until-plan.brake.at
                    brake_delay = plan.brake.at-w.until
                    require(now-endpoint_started <= brake_delay+.65, '滑行期间未确认原刹车位置，未派发刹车')
                    require(progress.distance <= brake_at+3*units, '已越过原刹车位置，未派发刹车')
                    if (progress.distance < brake_at-1.25*units
                            or math.dist(fix.xy,progress.point(brake_at)) > 3*units):
                        continue
                    _, brake_end = down('S',brake_seconds)
                    brake_started = True
                    report['tail'].update(brake_started_at=now-start, brake_offset_m=(progress.distance-brake_at)/units)
                    continue
                if brake_started and 'S' in owner.held:
                    continue
                if brake_started and not report.get('brake_confirmed'):
                    terminal_evidence_after = release('S',brake_end)['receipt_at']
                    report['brake_confirmed'] = True
                    continue
                if plan.dismount_at_end and not report.get('dismount_sent') and fix.phase == 'air':
                    _, dismount_end = down('T', .08)
                    report['dismount_sent'] = True
                    continue
                if report.get('dismount_sent') and 'T' in owner.held:
                    continue
                if report.get('dismount_sent') and not report.get('dismount_confirmed'):
                    terminal_evidence_after = release('T', dismount_end)['receipt_at']
                    report['dismount_confirmed'] = True
                    continue
                endpoint_radius = (_RESILIENT_ENDPOINT_RADIUS_M if resilient_enabled else 6.) * units
                if fix.stamp > terminal_evidence_after and math.dist(fix.xy,plan.geometry[-1]) <= endpoint_radius:
                    endpoint.append(fix.stamp)
                    if len(endpoint) >= 3 and endpoint[-1]-endpoint[0] >= .12:
                        report.update(status='complete', progress_m=progress.distance/units,
                                      endpoint_offset_m=math.dist(fix.xy,plan.geometry[-1])/units)
                        return dict(status='complete', pulses=1+len(rows)+len(yaw_rows), waypoints=len(plan.geometry), passed=[])
                else:
                    endpoint.clear()
            except _RequestRejoin as request:
                perform_rejoin(str(request))
    except Exception as exc:
        owner.abort(str(exc))
        reason = str(exc)
        if preparing:
            origin_wait.update(state='stopped_without_input', reason=reason)
        report.update(status='rejected', reason=reason, progress_m=progress.distance/units)
        if owner.error and owner.error != reason:
            report['owner_error'] = owner.error
        if recovery is not None:
            observation_report['last_missing'] = recovery.cause
            observation_report['unrecovered'] = dict(first_at=recovery.first_at, missed=recovery.misses,
                position_until=position_until, world_until=world_until, valid_until=owner.valid_until)
        lease_event('stopped', fix.stamp if fix is not None else None,
                    fix.frame_seq if fix is not None else None, issue=owner.error)
        raise
    finally:
        observation_report['lease_events'] = list(lease_events)
        report['yaw_holds'] = list(yaw_holds)
        if heading_fusion is not None:
            report['heading_fusion'] = heading_fusion.summary()
        if edge_returns:
            report['edge_returns'] = list(edge_returns)
        try:
            owner.close()
        except Exception as exc:
            report['cleanup_error'] = str(exc)
            if report.get('status') != 'rejected':
                raise
        finally:
            if owner.release_error:
                report['release_error'] = owner.release_error
            if report.get('status') == 'rejected':
                with owner.lock:
                    receipts = {key: dict(row) for key, row in owner.releases.items()}
                if receipts:
                    # 异常停止保留未被正常动作消费的软件回执，不标记升降完成。
                    report['stop_release_receipts'] = receipts
            if callable(getattr(observer, 'close_follow_world_probe', None)):
                observer.close_follow_world_probe()
