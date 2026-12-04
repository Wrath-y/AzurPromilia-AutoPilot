"""普通 AA 对共享停车接回的适配；输入始终属于原 Actuator / FlightController。"""
from dataclasses import dataclass
import math
from types import SimpleNamespace

from src.map.geometry import Point
from src.map.input_timeline import require
from src.map.wasd_navigation import NavigationError
from .geometry import angle_diff
from .guidance import project
from .obstacle_escape import ObstacleEscapeDenied, clear_once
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
            # 按动作截止时间核对松键完成，避免看门狗提前或准点松键被误判为证据过期。
            flight = self.r.flight
            with self.lock:
                held = self.r.act.holding
                released = flight._released_at.get(flight.forward_key)
                finished = (not held and released is not None and self.forward_end_wall is not None
                            and released >= self.forward_end_wall)
                if finished or (held and now >= self.held['W']):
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
                    and (key != 'W' or self.forward_epoch is None
                         or self.r.flight._direction_epoch == self.forward_epoch + 1)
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
            elif edge.kind == 'down' and edge.value == 'S':
                require(not self.held and self.r.act.keys_released(), '空中刹车前仍有按键')
                require(self.r.act.brake(seconds=edge.until), '空中刹车未确认')
                self.releases['S'] = self._released('S')
                self.r.est.on_brake(at,edge.until+.06)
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


class AAObserver:
    def __init__(self, r, token, deadline, base):
        self.r, self.token, self.deadline, self.base = r, token, deadline, base
        self.owner = None
        self.arrow_miss_since = None
        self.last_good_fix = None

    def idle(self):
        return self.r.act.keys_released()

    def valid_context(self):
        return (source_token(self.r) == self.token and self.r.task._wasd_context == self.r._context
                and self.r.task._first_report is self.r.report)

    def allowed(self):
        return self.valid_context() and self.r.act.input_allowed(self.r.task) and not self.r.act.cancelled()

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

    def observe_rejoin(self, *, expanded, clearance=False):
        r = self.r
        if clearance:
            self.escape_direction = None
        r._check_context()
        r._check_experiments()
        r.task._patrol_budget()
        require(self.allowed() and r.clock.perf_counter() < self.deadline, '停车接回超时或运行已改变')
        require(not expanded or r.act.keys_released(), '扩大搜索前必须确认所有按键已松开')
        frame, stamp = r._capture(r.clock.perf_counter())
        if frame is None:
            return None
        if stamp <= getattr(self, 'after_vertical', -math.inf):
            return None
        r._control_frame_stamp = stamp
        meta = r.task.metadata_for_frame(frame)
        if meta is None or meta.timestamp != stamp or type(meta.sequence) is not int:
            return None
        # _halt 已暂停原 worker，复用同一帧判界面/HUD，不能与后台 OCR 并发。
        screen, flight = r.task._diagnostic_screen(frame), r._flight_status(frame)
        r.guard.update(stamp,screen,flight)
        if screen != 'world' or flight != 'airborne':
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
        # 若小地图定位已稳定锁住但箭头连续 1.5s 受黄底/小路遮挡，立即跳出原地死等，改用前飞 1.1s 脱离遮挡 + 两点位移测向。
        if fix.accepted and fix.position is not None:
            self.last_good_fix = (tuple(map(float, fix.position)), float(fix.sigma), float(stamp))
            if arrow.accepted:
                self.arrow_miss_since = None
            else:
                now_obs = r.clock.perf_counter()
                if self.arrow_miss_since is None:
                    self.arrow_miss_since = now_obs
                elif now_obs - self.arrow_miss_since >= 1.5:
                    raise RuntimeError('arrow_occluded_stationary')
        # guard 与位置都使用本帧；耗时后仍必须满足普通 .3s 期限。
        observed = observation(r,fix,meta.sequence,arrow,stamp,token=self.token)
        if clearance and observed is not None and r.clock.perf_counter() < observed.expires:
            from .canopy_clearance import escape_direction
            self.escape_direction = escape_direction(frame)
        return observed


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
    repeated = last is not None and last[0] == r.brain.cursor and plan.distance-last[1] < MIN_RETRY_PROGRESS_M*r.units
    previous = report['attempts'][-1] if report['attempts'] else {}
    escape = (repeated and reason == 'stuck' and previous.get('state') == 'ready'
              and previous.get('reason') == 'stuck' and previous.get('cursor') == r.brain.cursor
              and previous.get('resumed_at') == r._resumed_at and 'obstacle_escape' not in report
              and getattr(r,'experiment_selection',{}).get('stopped_obstacle_clearance') == 'visual_once'
              and r._ordinary_rejoin_enabled() and r.backend == 'sift')
    require(report['spent_seconds'] < MAX_TOTAL_SECONDS and (not repeated or escape),
            '原航段尚未取得足够实测进展，不反复停车接回')
    until = min(begun+MAX_REJOIN_SECONDS,begun+MAX_TOTAL_SECONDS-report['spent_seconds'],
                getattr(r.task,'_patrol_deadline',math.inf))
    endpoint = getattr(r.brain,'_endpoint_deadline',None)
    if endpoint is not None:
        until = min(until,endpoint)
    if r.brain._recovery_deadline is not None:
        until = min(until,r.brain._recovery_deadline)
    row = dict(reason=reason,cursor=r.brain.cursor,version='shared-stopped-rejoin-v66')
    if escape:
        maneuver = report['obstacle_escape'] = dict(state='checking', cursor=r.brain.cursor,
            direction=None, receipt=None, observations=[], until=until, previous_ready=previous['ready_at'])
    report['attempts'].append(row)
    observer = AAObserver(r,token,until,base)
    old = AAOwner(observer,observer.allowed,until,clock=clock)
    cursor, legs = r.brain.cursor, dict(r.brain._leg_start)
    try:
        # 保留原报告/感知暂停屏障；截止从停车请求计起，不从屏障结束后重计。
        r._halt()
        require(clock() < until and observer.allowed(), '停车屏障超时或运行已改变')
        if escape:
            clear_once(r,plan,observer,maneuver)
        result = rejoin_route(plan,plan,old,observer,base,base,phase='air',next_action=0,
            cutoff=until,units=r.units,record=row,clock=clock,wait=r.clock.sleep,watch=False,
            owner_factory=AAOwner,source='sift',ready_without_w=True,
            allow_align_resume=True, max_cross_track_m=8. if escape else 15.)
        require(r.brain.cursor == cursor and r.brain._leg_start == legs and r.act.keys_released(),
                '停车接回改变了原游标或仍有按键')
        fix = result.fix
        r.est.observe_anchor(fix.xy,max(fix.sigma,2.*r.units),fix.stamp,source='relocalize')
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
        row['resumed_at'] = r._resumed_at
        r._rejoin_ready = dict(cursor=cursor,until=until,after=r._resumed_at,aim=row['aim'],
                               needs_align=bool(row.get('needs_align')))
        if escape:
            r._rejoin_ready['obstacle_escape'] = True
            maneuver.update(state='reconfirmed', reconfirmed_frame=fix.frame_seq)
        else:
            report['last_resume'] = (cursor,result.distance)
        r._event(dict(event='aa_rejoin_ready',at=clock(),cursor=cursor,source_at=fix.stamp,
                      until=until,frame_seq=fix.frame_seq,needs_align=bool(row.get('needs_align'))))
    except Exception as exc:
        if escape:
            maneuver.update(state='failed', reason=str(exc))
            row.update(state='failed', failure_reason=str(exc))
            raise ObstacleEscapeDenied(f'普通导航同航段脱困停止：{exc}') from exc
        # 仅在真正因箭头/朝向读取超时（非持键续期或执行器确认异常）且未处于冷却/同航段重复触发时，
        # 轻挪 0.4s（约 6~8m）脱离遮挡区并用两点位移确认朝向，彻底杜绝反复盲飞乱窜。
        exc_msg = str(exc or '')
        is_non_arrow_io_err = any(k in exc_msg for k in ('执行器确认', '续期', 'aa_renewal_stale', '松键'))
        is_arrow_related = (not is_non_arrow_io_err) and (
            'arrow_occluded_stationary' in exc_msg
            or (getattr(observer, 'arrow_miss_since', None) is not None
                and any(k in exc_msg.lower() for k in ('箭头', '朝向', 'heading', 'arrow', '遮挡', '超时', 'timeout')))
        )
        now_nudge = clock()
        last_nudge_at = float(getattr(r, '_last_rejoin_nudge_at', -math.inf))
        last_nudge_cursor = getattr(r, '_last_rejoin_nudge_cursor', None)
        nudge_allowed = (
            is_arrow_related
            and (now_nudge - last_nudge_at) >= 15.0
            and last_nudge_cursor != cursor
        )
        if not nudge_allowed:
            r.task.log_info(f'停车接回异常（不触发前飞轻挪：{exc_msg[:120]}），尝试大地图重锚')
        if nudge_allowed and observer.allowed() and not r.act.cancelled() and (observer.last_good_fix is not None or base is not None):
            try:
                r._last_rejoin_nudge_at = now_nudge
                r._last_rejoin_nudge_cursor = cursor
                r.act.release()
                p1 = observer.last_good_fix[0] if observer.last_good_fix is not None else tuple(base.xy)
                r.task.log_info('停车接回箭头受遮挡，轻挪前飞 0.4s 脱离遮挡区并用两点位移确认朝向')
                r.flight.hold(r.flight.forward_key, 0.4)
                r.clock.sleep(0.20)
                f2, t2 = r._capture(clock())
                if f2 is None or t2 is None:
                    f2 = r.task.next_frame()
                    t2 = clock()
                if f2 is not None and t2 is not None:
                    fix2 = r.localizer.locate(f2, t2, prior=p1, search_radius=60.0 * r.units)
                    if fix2.accepted and fix2.position is not None:
                        p2 = tuple(map(float, fix2.position))
                        dist_u = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                        if dist_u >= 2.0 * r.units:
                            from .geometry import bearing as _bearing
                            from .arrow import ArrowReading as _ArrowReading
                            disp_hdg = _bearing(p2[0] - p1[0], p2[1] - p1[1])
                            r.est.observe_anchor(p2, max(float(fix2.sigma), 2.5 * r.units), t2,
                                                 heading=disp_hdg, source='rejoin_nudge')
                            r.est.observe_arrow(_ArrowReading(
                                heading=disp_hdg, score=0.95, margin=0.35,
                                source='rejoin_two_point_nudge', sigma_deg=4.0,
                            ), t2)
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
                            r.brain._set('align', clock())
                            r._raw_fixes.clear()
                            r._blind = None
                            r._stage = None
                            r._resume()
                            r._rejoin_ready = None
                            report['last_resume'] = (cursor, plan.distance + dist_u)
                            row.update(state='nudge_recovered', heading=round(disp_hdg, 1),
                                       dist_m=round(dist_u / r.units, 1))
                            r.task.log_info(
                                f'轻挪脱离遮挡成功（位移 {dist_u / r.units:.1f}m，推算朝向 {disp_hdg:.1f}°），免开大地图继续巡航')
                            return
                        else:
                            r.task.log_info(f'轻挪脱离遮挡位移不足（{dist_u / r.units:.1f}m < 2.0m），回退大地图重锚')
                    else:
                        r.task.log_info(f'轻挪脱离遮挡后 P2 小地图定位未命中（{getattr(fix2, "reason", "none")}），回退大地图重锚')
            except Exception as nudge_exc:
                r.task.log_info(f'轻挪脱离遮挡异常（{type(nudge_exc).__name__}: {nudge_exc}），回退大地图重锚')
        # 低纹理水面或局部遮挡导致小地图停车接回超时时，若允许大地图模式且未超重锚上限，回退到大地图全局重锚。
        can_bigmap = (getattr(r, 'strategy', '') != '仅小地图'
                      and getattr(r, '_reanchors', 0) < getattr(r, 'MAX_REANCHORS', 0)
                      and callable(getattr(r, '_anchor', None))
                      and observer.allowed() and not r.act.cancelled())
        if can_bigmap:
            try:
                r.act.release()
                r._anchor('stopped_rejoin_fallback')
                row.update(state='bigmap_anchored', fallback_reason=str(exc))
                r._rejoin_ready = None
                return
            except Exception as anchor_exc:
                row.update(state='failed', reason=f'{exc}；大地图兜底失败：{anchor_exc}')
                raise NavigationError(f'原航段停车接回及大地图重锚均失败：{exc} / {anchor_exc}') from anchor_exc
        row.update(state='failed',reason=str(exc))
        raise NavigationError(f'原航段停车接回失败：{exc}') from exc
    finally:
        report['spent_seconds'] += clock()-begun
        r.act.release()
        r._drain()
