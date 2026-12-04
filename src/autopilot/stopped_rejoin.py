"""共享停车重取证状态机；来源和输入所有者由调用者适配，不改原路线或动作账本。"""
from dataclasses import dataclass
import math

from src.autopilot.geometry import angle_diff, bearing
from src.autopilot.guidance import project
from src.map.daily_patrol import segment_allowed
from src.map.input_timeline import Edge, ReplayDenied, require

# 来自录制 V65 的同一策略；普通/录制均使用本状态机和这些界限。
MAX_REJOIN_SECONDS = 8.
MAX_TOTAL_SECONDS = 24.
MIN_RETRY_PROGRESS_M = 9.


@dataclass(frozen=True)
class RejoinResult:
    owner: object
    fix: object
    distance: float


def _room(plan, xy, margin, aim=None):
    if plan.room.clearance(xy) <= margin:
        return False
    if aim is None:
        return True
    safe = getattr(plan, 'safe_leg', None)
    return ((safe(xy,aim) if callable(safe) else segment_allowed(xy,aim,plan.world))
            and all(plan.room.clearance(tuple(a+(b-a)*i/8 for a,b in zip(xy,aim))) > margin for i in range(1,9)))


def rejoin_route(plan, progress, old_owner, observer, base, latest, *, phase, next_action,
                 cutoff, units, record, clock, wait, watch, owner_factory, source='input_track_sift',
                 ready_without_w=False, max_cross_track_m=15., allow_align_resume=False):
    """旧所有者退出后用新帧签发新许可；绝不清空旧错误或把旧截图变新。"""
    begun = clock()
    limit = min(cutoff,old_owner.hold_until,begun+MAX_REJOIN_SECONDS)
    require(old_owner.error in (None,'输入轨回放：位置心跳或起步证据租期过期'),
            old_owner.error or '输入状态不能接回')
    require(not old_owner.release_error and not old_owner.submitting, '按键状态未确认，不能重新接回')
    require(old_owner.allowed(), '接回前已失焦、暂停或运行改变')
    # 先结束旧所有者：取图再慢也不会让旧 W 留在设备里。
    old_owner.close()
    require(not old_owner.held and not old_owner.releasing and not old_owner.release_error,
            '旧按键未完全释放，不能重新接回')
    releases = {key:dict(row) for key,row in old_owner.releases.items()}
    require(all(row.get('state')=='sent' for row in releases.values()), '松键回执不明，不能重新接回')
    require('W' in releases, '缺少本次 W 松键回执')
    released_at = max(row['receipt_at'] for row in releases.values())
    record.update(state='searching', started_at=begun, until=limit, released=releases, phase=phase,
                  origin_distance_m=progress.distance/units, searches=0, turns=[])
    # 距离窗在松键时冻结；留足松键后刹停滑行余量（+12m），避免高速巡航松键滑出 5m 就误判越窗而开大地图。
    reach = max(18.*units,18.*units*max(0.,released_at-base.stamp)+base.sigma+14.*units)
    lower = max(0.,progress.distance-2.*units)
    target = plan.distance_at(plan.walk.until)
    upper = min(target,progress.distance+reach)
    if next_action < len(plan.vertical):
        edge = plan.vertical[next_action]
        upper = min(upper,plan.distance_at(edge.at)+6.*units,math.nextafter(plan.distance_at(edge.until),-math.inf))
    require(upper > progress.distance, '已经错过下一动作或收尾，不能重新接回')
    record.update(search_from_m=lower/units,search_to_m=upper/units)
    own = None
    last_stamp = latest.stamp if latest is not None else base.stamp
    last_id = latest.frame_id if latest is not None else base.frame_id
    anchor = None
    anchor_distance = None
    after_input = released_at
    braking_done = phase=='ground'
    last_turn = -math.inf
    joining = False
    transferred = False
    previous_motion = None
    current_fix = latest
    sending = False
    position_misses = 0
    observer.begin_follow_rejoin(base.xy)

    def stage(text):
        publish = getattr(observer,'follow_rejoin_stage',None)
        if callable(publish):
            publish(text)

    def trace(fix):
        publish = getattr(observer,'publish_rejoin',None)
        if callable(publish):
            publish(fix)

    stage('已松键，正在重新确认位置和方向')

    def context_ok():
        valid = getattr(observer,'valid_context',None)
        return not callable(valid) or valid()

    def allowed():
        require(clock() < limit, '停车后仍未重新确认同航段位置和方向')
        require(old_owner.allowed(), '接回期间失焦、暂停或运行改变')
        require(context_ok(), '接回期间所属运行已改变')
        if own is not None:
            own.check()

    def fresh(fix, heading=False):
        return (context_ok() and base.token is not None and fix is not None
                and fix.source==source and fix.token==base.token
                and type(fix.frame_id) is int and fix.frame_id>0 and type(fix.frame_seq) is int and fix.frame_seq>0
                and fix.phase==phase and fix.world_stamp is not None
                and all(math.isfinite(v) for v in (*fix.xy,fix.sigma,fix.stamp,fix.world_stamp))
                and 0. <= fix.sigma <= 4.*units and fix.world_stamp <= fix.stamp <= clock() < fix.expires
                and _room(plan,fix.xy,fix.sigma+.4*units)
                and (not heading or fix.heading is not None and math.isfinite(fix.heading)
                     and type(fix.heading_sigma) in (int,float) and 0. < fix.heading_sigma <= 10.))

    def arm(fix):
        nonlocal own
        idle = getattr(old_owner.adapter,'idle',None)
        require(not callable(idle) or idle(), '停车取证时发现其他按键，不重新接管')
        own = owner_factory(old_owner.adapter,lambda:old_owner.allowed() and context_ok(),limit,clock=clock,policy=old_owner.policy)
        own.valid_until = min(limit,fix.expires)
        own.hold_until = old_owner.hold_until
        own.hold_expiry_reason = old_owner.hold_expiry_reason
        observer.set_follow_rejoin_owner(own)
        if watch:
            own.watcher.start()
        return own

    def send(active, edge, at, row, phase_ok):
        nonlocal sending
        sending = True
        try:
            active.apply(edge,at,row,phase_ok=phase_ok)
        except Exception:
            # 已提交但回执不明的 down 仍须尝试松键，不把未知送达当作没按过。
            if edge.kind=='down' and row.get('send_at') is not None and edge.value not in active.releases:
                with active.lock:
                    active.held.setdefault(edge.value,at+edge.until)
            raise
        sending = False

    def disarm():
        nonlocal own
        if own is not None:
            own.close()
            require(not own.release_error and all(r.get('state')=='sent' for r in own.releases.values()),
                    '接回操作的松键回执不明')
            own = None
        observer.set_follow_rejoin_owner(None)

    def brake(fix):
        nonlocal braking_done, after_input
        # 空中 S 必须有刚确认的空中界面与位置；地面完全不走此分支。
        if not fresh(fix) or fix.expires-clock() <= .15 or limit-clock() <= .15:
            return False
        active = arm(fix)
        stage('正在空中刹车')
        row = record['brake'] = dict(state='preparing',captured_at=fix.stamp,frame_seq=fix.frame_seq)
        record.setdefault('brakes',[]).append(row)
        at = clock()
        wait(0.04)
        at = clock()
        send(active,Edge(0.,'down','W',until=.12),at,row,lambda:fresh(fix) and not active.held)
        end = at+.12
        wait(max(0.,end-clock()))
        active.check()
        up = {}
        active.release_receipt('W',up,end)
        require(up.get('state')=='sent', '接回刹车未确认松开')
        row.update(state='released',release_at=up['send_at'],release_receipt_at=up['receipt_at'])
        after_input = up['receipt_at']
        braking_done = True
        disarm()
        return True

    def locate(fix):
        if math.dist(fix.xy,base.xy) > reach+max(10., max_cross_track_m)*units:
            return None
        candidates = []
        for a,b,s0,s1 in zip(plan.geometry,plan.geometry[1:],plan.distances,plan.distances[1:]):
            if s1<=s0 or s1 < lower or s0 > upper:
                continue
            fraction,_,length = project(fix.xy,a,b)
            s = s0+fraction*length
            # 不把已经越窗的点夹回边界冒充还在窗内。
            if not lower <= s <= upper:
                continue
            p = progress.point(s)
            candidates.append((math.dist(fix.xy,p),s,bearing(b[0]-a[0],b[1]-a[1])))
        if not candidates:
            return None
        candidates.sort()
        error,s,course = candidates[0]
        if error+fix.sigma > max_cross_track_m*units:
            return None
        if any(abs(other-s)>6.*units and offset <= error+fix.sigma for offset,other,_ in candidates[1:]):
            return None  # 相邻或交叉支路有竞争解时留在原地重新取证。
        for look in (5.,3.,1.5):
            aim_s = min(upper,s+look*units)
            aim = progress.point(aim_s)
            if aim_s-s >= units and _room(plan,fix.xy,fix.sigma+.4*units,aim):
                angle = bearing(aim[0]-fix.xy[0],aim[1]-fix.xy[1])
                if abs(angle_diff(angle,course)) <= 75.:
                    return s,error,angle
        return None

    def ready(fix, s, error, aim):
        # 普通巡航交回无键许可；主循环恢复后必须再取新帧，不借这里的帧补发 W。
        disarm()
        observer.accept(fix)
        record.update(state='ready', ready_at=clock(), frame_seq=fix.frame_seq,
                      distance_m=max(progress.distance,s)/units, cross_track_m=error/units,
                      heading=fix.heading, aim=aim)
        stage('已确认原航段，等待恢复后的新帧')
        return RejoinResult(None,fix,max(progress.distance,s))

    try:
        if phase=='air' and fresh(latest):
            brake(latest)
        while True:
            allowed()
            if own is None:
                stage('正在扩大搜索范围，保持松键' if position_misses>=3 else '已松键，正在重新确认位置和方向')
            fix = observer.observe_rejoin(expanded=own is None and position_misses>=3)
            record['searches'] += 1
            allowed()
            if fix is None:
                anchor = None
                position_misses += 1
                wait(.01)
                continue
            require(fix.token==base.token and fix.stamp>last_stamp
                    and (fix.frame_id is None or last_id is None or fix.frame_id>last_id),
                    '重新接回收到重复帧或其他运行的观测')
            last_stamp,last_id = fix.stamp,fix.frame_id
            if not fresh(fix) or fix.stamp <= after_input:
                anchor = None
                position_misses += 1
                continue
            current_fix = fix
            if not braking_done:
                if anchor is not None and math.dist(fix.xy,anchor.xy) <= 3.*units:
                    if brake(fix):
                        anchor = None
                        continue
                anchor = fix
                continue
            found = locate(fix)
            if found is None:
                anchor = None
                position_misses += 1
                continue
            position_misses = 0
            if not fresh(fix,heading=True):
                anchor = None
                continue
            s,error,aim = found
            if joining:
                require(previous_motion is not None and 0. < fix.stamp-previous_motion.stamp
                        and math.dist(fix.xy,previous_motion.xy) <= (1.+18.*(fix.stamp-previous_motion.stamp))*units,
                        '接回位移不连续，停止临时航段')
                with own.lock:
                    require(own.error is None and clock() < own.valid_until and 'W' in own.held,
                            own.error or '接回位姿返回过晚，不重发 W')
                    own.valid_until = min(limit,fix.expires)
                if error+fix.sigma <= 8.*units:
                    if ready_without_w:
                        # 临时 W 的实测并回不等于停稳。先结束区间，空中刹车，
                        # 再由原循环取得两张输入之后的新帧，原总截止保持不变。
                        disarm()
                        joining = False
                        previous_motion = anchor = None
                        after_input = clock()
                        braking_done = phase=='ground'
                        if phase=='air':
                            brake(fix)
                        continue
                    own.deadline = cutoff
                    record.update(state='resumed',resumed_at=clock(),frame_seq=fix.frame_seq,
                                  distance_m=max(progress.distance,s)/units,cross_track_m=error/units,
                                  heading=fix.heading,aim=aim)
                    observer.accept(fix)
                    trace(fix)
                    stage('已接回原航段，继续跟飞')
                    transferred = True
                    return RejoinResult(own,fix,max(progress.distance,s))
                previous_motion = fix
                trace(fix)
                if clock()-last_turn >= .12 and abs(angle_diff(aim,fix.heading)) > 3.:
                    pixels = progress.steering(fix,aim,6.)
                    turn = {}
                    send(own,Edge(0.,'turn',(pixels,0)),clock(),turn,
                         lambda:fresh(fix,heading=True) and 'W' in own.held)
                    last_turn = after_input = turn['receipt_at']
                    record['turns'].append(dict(frame_seq=fix.frame_seq,heading=fix.heading,aim=aim,pixels=pixels,**turn))
                continue
            if (anchor is None or not fresh(anchor,heading=True)
                    or math.dist(fix.xy,anchor.xy) > 2.*units
                    or abs(s-anchor_distance) > 2.*units
                    or ready_without_w and abs(angle_diff(fix.heading,anchor.heading)) > 10.):
                anchor,anchor_distance = fix,s
                continue
            difference = angle_diff(aim,fix.heading)
            if abs(difference) > 12.:
                # 空中松开 W 悬停时只转镜头不会带动角色箭头转向；普通巡航在轨道内停稳后交回 ALIGN 闭环转向。
                if allow_align_resume and ready_without_w and phase == 'air' and error+fix.sigma <= 10.*units:
                    record['needs_align'] = True
                    return ready(fix,s,error,aim)
                if clock()-last_turn < .12:
                    continue
                active = arm(fix)
                stage('位置已确认，正在回正方向')
                trace(fix)
                turn = {}
                pixels = progress.steering(fix,aim,6.)
                send(active,Edge(0.,'turn',(pixels,0)),clock(),turn,
                     lambda:fresh(fix,heading=True) and not active.held)
                last_turn = after_input = turn['receipt_at']
                record['turns'].append(dict(frame_seq=fix.frame_seq,heading=fix.heading,aim=aim,pixels=pixels,**turn))
                disarm()
                anchor = None
                continue
            # 只有新鲜同段双帧、刹车及回正均完成，才开启新的 W 区间。
            if ready_without_w and error+fix.sigma <= 8.*units:
                return ready(fix,s,error,aim)
            active = arm(fix)
            active.valid_until = min(limit,fix.expires)
            down = {}
            at = clock()
            send(active,Edge(0.,'down','W',until=math.nextafter(cutoff,-math.inf)-at),at,down,
                 lambda:fresh(fix,heading=True) and not active.held)
            record['walk'] = down
            if error+fix.sigma > 8.*units:
                joining,previous_motion = True,fix
                record['state'] = 'joining'
                stage('正在接回原航段')
                continue
            active.deadline = cutoff
            observer.accept(fix)
            record.update(state='resumed',resumed_at=down['send_at'],frame_seq=fix.frame_seq,
                          distance_m=max(progress.distance,s)/units,cross_track_m=error/units,
                          heading=fix.heading,aim=aim)
            transferred = True
            stage('已接回原航段，继续跟飞')
            return RejoinResult(active,fix,max(progress.distance,s))
    except Exception as exc:
        record.update(state='failed',reason=str(exc))
        stage('未能重新接回，已停止输入')
        if joining and not sending and own is not None and own.error is None and old_owner.allowed():
            disarm()
            if phase=='air' and fresh(current_fix):
                try:
                    brake(current_fix)
                except Exception as cleanup:
                    record['cleanup_error'] = str(cleanup)
        raise
    finally:
        try:
            if not transferred:
                disarm()
        finally:
            observer.end_follow_rejoin()
