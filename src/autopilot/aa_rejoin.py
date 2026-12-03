"""普通 AA 对共享停车接回的适配；输入始终属于原 Actuator / FlightController。"""
from dataclasses import dataclass
import math
from types import SimpleNamespace

from src.map.geometry import Point
from src.map.input_timeline import require
from src.map.wasd_navigation import NavigationError
from .geometry import angle_diff
from .guidance import project
from .stopped_rejoin import rejoin_route, MAX_REJOIN_SECONDS, MAX_TOTAL_SECONDS, MIN_RETRY_PROGRESS_M


@dataclass(frozen=True)
class NativeObservation:
    stamp: float
    xy: tuple
    sigma: float
    phase: str
    heading: float | None
    world_stamp: float
    frame_seq: int
    frame_id: int
    token: object
    heading_sigma: float | None
    source: str = 'sift'

    @property
    def expires(self):
        # 普通控制帧 .3s / 世界帧 .6s，不借录制观察者较长的租期。
        return min(self.stamp+.3, self.world_stamp+.6)


def source_token(r):
    return (r._context, id(r.report), r.auto_report['route_id'], r._resumed_at)


def observation(r, fix, seq, arrow, world_stamp, *, token=None):
    if (not fix.accepted or fix.backend != 'sift' or fix.position is None
            or type(seq) is not int or seq <= 0 or world_stamp is None or world_stamp > fix.captured_at):
        return None
    return NativeObservation(fix.captured_at, tuple(fix.position), fix.sigma, 'air',
        arrow.heading if arrow is not None and arrow.accepted else None, world_stamp,
        seq, seq, source_token(r) if token is None else token,
        arrow.sigma_deg if arrow is not None and arrow.accepted else None)


class AAOwner:
    """只适配核心的所有权协议；不创建原生设备、不清除 Flight 取消或故障。"""
    def __init__(self, adapter, allowed, deadline, *, clock, policy=None):
        self.adapter = adapter
        self.r = adapter.r
        self.allowed, self.deadline, self.clock, self.policy = allowed, deadline, clock, policy
        self.lock = self.r.flight._lock
        self.held, self.releasing, self.releases = {}, {}, {}
        self.error = self.release_error = None
        self.submitting = False
        self.forward_epoch = None
        self.forward_end_wall = None
        self.hold_until = math.inf
        self.hold_expiry_reason = '接回原持键截止'
        self._valid_until = -math.inf

    def _wall(self, deadline):
        return self.r.clock.monotonic() + (deadline-self.clock())

    @property
    def valid_until(self):
        return self._valid_until

    @valid_until.setter
    def valid_until(self, until):
        if 'W' in self.held:
            self.check()
            with self.lock:
                require(self.r.act.hold(self.clock(),allow_start=False) and self.r.act.holding,
                        '临时接回 W 心跳续期未确认')
                require(self.r.flight.clear_forward_hold_limit() and self.r.act.holding,
                        '临时接回持键已结束，不补发 W')
                wall = min(self.forward_end_wall, self._wall(min(until,self.deadline,self.hold_until)))
                require(self.r.flight.limit_forward_hold_until(wall),
                        '临时接回截止未确认')
        self._valid_until = until

    def check(self):
        require(self.error is None, self.error or '接回输入失败')
        require(self.allowed() and not self.r.act.cancelled(), '接回期间失焦、暂停或控制器取消')
        now = self.clock()
        lease = min(self.valid_until,self.deadline,self.hold_until)
        if 'W' in self.held and self.held['W'] < lease and now < lease:
            # 两个时钟的换算有舍入误差。看门狗先松键时以同代、同钟的回执确认到期。
            flight = self.r.flight
            with self.lock:
                held = self.r.act.holding
                released = flight._released_at.get(flight.forward_key)
                finished = (not held and released is not None and released >= self.forward_end_wall)
                if finished or held and now >= self.held['W']:
                    self.close()
        if self.held and (now >= lease or not self.r.act.holding):
            self.error = '临时接回证据到期，不补发 W'
            self.close()
            require(False, self.error)

    def _released(self, key):
        physical = self.r.flight.forward_key if key == 'W' else 's'
        with self.lock:
            pressed = self.r.flight._pressed_at.get(physical)
            released = self.r.flight._released_at.get(physical)
            require(physical not in self.r.flight._held_keys and pressed is not None
                    and (self.forward_epoch is None or self.r.flight._direction_epoch == self.forward_epoch + 1)
                    and released is not None and released >= pressed and not self.r.act.cancelled(),
                    '接回松键缺少原执行器确认')
        # 两个时钟仅在此处转换；回执不重打时间戳。
        at = self.clock() + (released-self.r.clock.monotonic())
        return dict(state='sent', send_at=at, receipt_at=at)

    def close(self):
        try:
            self.r.act.release()
            require(self.r.act.keys_released() and not self.r.act.cancelled(), '接回松键未确认')
            for key in tuple(self.held):
                self.releases[key] = self._released(key)
                self.held.pop(key)
            if 'W' not in self.releases:
                # 初次进来可能已由主循环松 W，仍取真实 up 回执，不能用空键集合冒充。
                with self.lock:
                    had_w = self.r.flight.forward_key in self.r.flight._pressed_at
                if had_w:
                    self.releases['W'] = self._released('W')
        except Exception as exc:
            self.release_error = str(exc)
            raise
        finally:
            if self.r.est.heading.holding:
                self.r.est.on_hold(False,self.clock())

    def apply(self, edge, at, row, *, phase_ok):
        self.check()
        require(self.clock() < min(self.valid_until,self.deadline,self.hold_until)
                and phase_ok() and self.r._world_airborne() is not None, '接回派发证据已变化')
        self.submitting = True
        row.update(send_at=self.clock(), state='unconfirmed')
        try:
            if edge.kind == 'turn':
                require(self.r.act.yaw(edge.value[0]), '接回鼠移未确认')
                self.r.est.on_mouse(edge.value[0], self.clock())
            elif edge.kind == 'down' and edge.value == 'W':
                row.update(key='W')
                with self.lock:
                    require(self.r.act.keys_released() and self.r.act.hold(self.clock()), '临时接回 W 未确认')
                    self.held['W'] = at+edge.until
                    self.forward_epoch = self.r.flight._direction_epoch
                    self.forward_end_wall = self._wall(self.held['W'])
                    limit = min(self.held['W'],self.valid_until,self.deadline,self.hold_until)
                    wall = self.forward_end_wall if limit == self.held['W'] else self._wall(limit)
                    require(self.r.flight.limit_forward_hold_until(wall),
                            '临时接回 W 截止未确认')
                self.r.est.on_hold(True,self.clock())
            else:
                require(False, '接回不允许升降或其他按键')
            row.update(receipt_at=self.clock(), state='sent')
        finally:
            self.submitting = False

    def release_receipt(self, key, row, end):
        row.update(self.releases.get(key) or self._released(key))


class _MissingObservation(NavigationError):
    """停车取证期间持续缺少小地图位置或朝向。"""


class AAObserver:
    def __init__(self, r, token, deadline, base):
        self.r, self.token, self.deadline, self.base = r, token, deadline, base
        self.owner = None
        self.missing_since = None
        self.last_missing = None

    def idle(self):
        return self.r.act.keys_released()

    def valid_context(self):
        return (source_token(self.r) == self.token and self.r.task._wasd_context == self.r._context
                and self.r.task._first_report is self.r.report)

    def allowed(self):
        return self.valid_context() and self.r.act.input_allowed(self.r.task) and not self.r.act.cancelled()

    def can_reanchor(self):
        return (self.r.strategy == '大地图+小地图' and self.r._reanchors < self.r.MAX_REANCHORS
                and self.r.clock.perf_counter() < self.deadline and self.idle() and self.allowed())

    def map_position(self, plan, row):
        r = self.r
        clock = r.clock.perf_counter

        def checkpoint(*, transition_key=None):
            r._check_context()
            r._check_experiments()
            r.task._patrol_budget()
            with r.flight._lock:
                other_keys = r.flight._held_keys - ({transition_key} if transition_key else set())
            require(clock() < self.deadline and self.allowed() and not other_keys,
                    '停车重锚已到原截止或运行与按键状态改变')

        checkpoint()
        started = clock()
        r._reanchors += 1
        first, e1, last, e2 = r.task._patrol_position_reanchor_pair(
            f'stopped_rejoin_{r._reanchors}', self.deadline, checkpoint)
        checkpoint()
        require(all(p.verified and p.context == r._context and p.source == 'bigmap_player_marker'
                    for p in (first,last)) and first.frame_id != last.frame_id
                and started <= first.captured_at and last.captured_at-first.captured_at >= .2
                and 0. <= clock()-last.captured_at <= 3.
                and first.position.distance_to(last.position) <= 3.*r.units
                and all(math.isfinite(e) and 0. <= e <= r.ANCHORED_ERROR_M*r.units for e in (e1,e2)),
                '停车重锚缺少同一会话的两张稳定位置测量')
        xy = last.position.as_tuple()
        fraction, closest, length = project(xy, *plan.geometry)
        sigma = max(e1,e2,.5*r.units)
        # 双帧仅补位置；沿用已冻结的进度窗口和原路内停车接回余量。
        require(row['search_from_m'] <= fraction*length/r.units <= row['search_to_m']
                and math.dist(xy,closest)+sigma <= 8.*r.units
                and plan.room.clearance(xy) > sigma+.4*r.units,
                '停车重锚位置超出原航段接回范围')
        checkpoint()
        return xy, sigma, last.captured_at

    def begin_follow_rejoin(self, prior):
        self.prior = prior

    def follow_rejoin_stage(self, text):
        self.r.report['stage'] = text
        self.r.task.info_set('WASD', text)

    def set_follow_rejoin_owner(self, owner):
        self.owner = owner

    def end_follow_rejoin(self):
        pass

    def accept(self, fix):
        self.accepted = fix

    def observe_rejoin(self, *, expanded):
        r = self.r
        r._check_context()
        r._check_experiments()
        r.task._patrol_budget()
        require(self.allowed() and r.clock.perf_counter() < self.deadline, '停车接回超时或运行已改变')
        require(not expanded or r.act.keys_released(), '扩大搜索前必须确认所有按键已松开')
        frame, stamp = r._capture(r.clock.perf_counter())
        if frame is None:
            self.last_missing = None
            return None
        r._control_frame_stamp = stamp
        meta = r.task.metadata_for_frame(frame)
        if meta is None or meta.timestamp != stamp or type(meta.sequence) is not int:
            self.last_missing = None
            return None
        # _halt 已暂停原 worker，复用同一帧判界面/HUD，不能与后台 OCR 并发。
        screen, flight = r.task._diagnostic_screen(frame), r._flight_status(frame)
        r.guard.update(stamp,screen,flight)
        if screen != 'world' or flight != 'airborne':
            self.last_missing = None
            return None
        # 扩搜仍以停车时冻结的位置为中心，不启动整条走廊的无先验搜索。
        require(self.allowed() and r.clock.perf_counter() < self.deadline, '停车接回超时或运行已改变')
        fix = r.localizer.locate(frame,stamp,prior=self.prior,
                                 search_radius=(60. if expanded else 30.)*r.units)
        require(self.allowed() and r.clock.perf_counter() < self.deadline, '停车定位返回时已到原截止或运行已改变')
        r._snapshot_query_mask(stamp)
        read_arrow = getattr(r.reader, 'read_robust_frame', r.reader.read_frame)
        arrow = read_arrow(frame)
        r._event(dict(event='aa_rejoin_observation',at=r.clock.perf_counter(),captured_at=stamp,
                      frame_seq=meta.sequence,expanded=expanded,fix=fix.to_dict(),
                      heading=arrow.heading if arrow.accepted else None))
        # 只在原地的连续新世界帧确实缺少位置/方向时请求重锚。
        missing = not fix.accepted or fix.position is None or not arrow.accepted
        if (missing and self.idle() and self.owner is None
                and 0. <= r.clock.perf_counter() - stamp < .3):
            if (self.last_missing is None or meta.sequence <= self.last_missing[0]
                    or not 0. < stamp - self.last_missing[1] <= .3):
                self.missing_since = stamp
            self.last_missing = (meta.sequence, stamp)
            if stamp - self.missing_since >= 1.5 and self.can_reanchor():
                raise _MissingObservation('停车后小地图持续缺少位置或方向')
        else:
            self.missing_since = self.last_missing = None
        # guard 与位置都使用本帧；耗时后仍必须满足普通 .3s 期限。
        return observation(r,fix,meta.sequence,arrow,stamp,token=self.token)


class FrozenLeg:
    def __init__(self, r, base):
        self.geometry = tuple(tuple(p) for p in r.brain.leg())
        a,b = self.geometry
        length = math.dist(a,b)
        self.distances = (0.,length)
        self.distance = project(base.xy,a,b)[0]*length
        self.walk = SimpleNamespace(until=length)
        self.vertical = ()
        self.room = SimpleNamespace(clearance=lambda xy:r.controller.clearance(Point(*xy)))
        self.safe_leg = lambda a,b:r.controller.safe_leg(Point(*a),Point(*b))
        self.ppd = r.est.state(r.clock.perf_counter()).pixels_per_degree
        require(math.isfinite(self.ppd) and self.ppd > 0., '接回缺少镜头灵敏度')

    def distance_at(self, value):
        return value

    def point(self, distance):
        a,b = self.geometry
        k = distance/max(self.distances[-1],1e-9)
        return tuple(x+(y-x)*k for x,y in zip(a,b))

    def steering(self, fix, aim, degrees):
        delta = max(-degrees,min(degrees,angle_diff(aim,fix.heading)))
        return int(round(-delta*self.ppd))


def perform(r, base, reason, *, started_at=None):
    """游标与当前腿冻结至返回；任何未完成升降都不可进入本流程。"""
    clock = r.clock.perf_counter
    begun = clock() if started_at is None else started_at
    token = source_token(r)
    require(base is not None and base.token == token and 0 <= begun-base.stamp <= r.bcfg.lost_fix_age_s,
            '停车接回缺少同会话近期原生位置')
    require(not (r._vertical or r._vertical_queue or r._deferred_passes or r._vertical_interrupted),
            '未完成升降不能接回或重放')
    plan = FrozenLeg(r,base)
    report = r.auto_report.setdefault('stopped_recovery', dict(attempts=[],spent_seconds=0.,last_resume=None))
    last = report['last_resume']
    require(report['spent_seconds'] < MAX_TOTAL_SECONDS and
            (last is None or last[0] != r.brain.cursor or plan.distance-last[1] >= MIN_RETRY_PROGRESS_M*r.units),
            '原航段尚未取得足够实测进展，不反复停车接回')
    until = min(begun+MAX_REJOIN_SECONDS,begun+MAX_TOTAL_SECONDS-report['spent_seconds'],
                getattr(r.task,'_patrol_deadline',math.inf))
    endpoint = getattr(r.brain,'_endpoint_deadline',None)
    if endpoint is not None:
        until = min(until,endpoint)
    if r.brain._recovery_deadline is not None:
        until = min(until,r.brain._recovery_deadline)
    row = dict(reason=reason,cursor=r.brain.cursor,version='aa-stopped-rejoin-v2')
    report['attempts'].append(row)
    observer = AAObserver(r,token,until,base)
    old = AAOwner(observer,observer.allowed,until,clock=clock)
    cursor, legs = r.brain.cursor, dict(r.brain._leg_start)
    try:
        # 保留原报告/感知暂停屏障；截止从停车请求计起，不从屏障结束后重计。
        r._halt()
        require(clock() < until and observer.allowed(), '停车屏障超时或运行已改变')
        try:
            result = rejoin_route(plan,plan,old,observer,base,base,phase='air',next_action=0,
                cutoff=until,units=r.units,record=row,clock=clock,wait=r.clock.sleep,watch=False,
                owner_factory=AAOwner,source='sift',ready_without_w=True,
                allow_align_resume=True)
            fix = result.fix
            xy, sigma, stamp = fix.xy, max(fix.sigma,2.*r.units), fix.stamp
            source, frame_seq, distance = 'relocalize', fix.frame_seq, result.distance
        except _MissingObservation as exc:
            if not observer.can_reanchor() or row.get('cleanup_error'):
                raise
            xy, sigma, stamp = observer.map_position(plan, row)
            source, frame_seq, distance = 'bigmap_position_only', None, plan.distance
            row.update(state='bigmap_anchored', fallback_reason=str(exc), needs_align=True)
            r.report['calibration_strategy']['bigmap_midroute_fixes'] += 1
            r.auto_report['stats']['anchors'] += 1
        require(clock() < until and observer.allowed(), '停车接回已到原截止或运行已改变')
        require(r.brain.cursor == cursor and r.brain._leg_start == legs and r.act.keys_released(),
                '停车接回改变了原游标或仍有按键')
        r.est.observe_anchor(xy,sigma,stamp,source=source)
        # on_anchor 的 confirm=False 会改写腿起点；恢复的是原几何，不调用该分支。
        r.brain._pending = None
        r.brain._anchor_reason = None
        r.brain._plan = r.brain._steer_leg = r.brain._pivot = None
        r.brain._plan_latched = r.brain._switched = False
        r.brain._closest = math.inf
        r.brain._cursor_at = r.brain._last_t = clock()
        r.brain._reconfirm = r.brain._recovery_deadline = None
        r.brain._alignment_deadline = r.brain._alignment_origin = None
        r.brain._turn_arrows.clear()
        r.brain._yaw_burst = 0.
        r.brain._set('align',clock())
        r._raw_fixes.clear()
        r._blind = None
        r._stage = None
        r._resume()
        r._rejoin_ready = dict(cursor=cursor,until=until,after=r._resumed_at,aim=row.get('aim'),
                               needs_align=bool(row.get('needs_align')))
        report['last_resume'] = (cursor,distance)
        r._event(dict(event='aa_rejoin_ready',at=clock(),cursor=cursor,source_at=stamp,
                      until=until,frame_seq=frame_seq,needs_align=bool(row.get('needs_align'))))
    except Exception as exc:
        row.update(state='failed',reason=str(exc))
        raise NavigationError(f'原航段停车接回失败：{exc}') from exc
    finally:
        report['spent_seconds'] += clock()-begun
        r.act.release()
        r._drain()
