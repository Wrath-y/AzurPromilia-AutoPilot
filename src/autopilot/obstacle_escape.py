"""普通空中 AA 同段重复卡住时的一次停车升降，所有计时沿用原停车截止。"""
from dataclasses import asdict
import math

from src.map.input_timeline import ReplayDenied
from .guidance import project
from .stopped_rejoin import _room
from .terrain_altitude import MID_MIN_AGL, vertical_delta_m


HOLD_SECONDS = .8
REJOIN_RESERVE = .65


class ObstacleEscapeDenied(ReplayDenied):
    """输入或证据不足时结束本轮，不能进入传送重试或前飞轻挪。"""


def check(ok, why):
    if not ok:
        raise ObstacleEscapeDenied(why)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _blocked(r):
    pending = getattr(r.brain, '_pending', None)
    return (pending is not None and pending != ('anchor','stuck')) or any(getattr(r, name, None) for name in (
        '_vertical', '_vertical_queue', '_vertical_offer', '_deferred_passes', '_deferred_takeoff_climb',
        '_vertical_interrupted', '_rejoin_ready', '_altitude_resume', '_unstick'))


def _stalled_motion(r, observer, record):
    base = observer.base
    motion = getattr(r, '_rejoin_forward_receipt', None)
    check(motion and motion['token'] == base.token and motion['cursor'] == r.brain.cursor
          and motion['clock'] == 'monotonic' and type(motion.get('epoch')) is int
          and motion['release_confirmed'] is True and not motion['interruption_reason'],
          '缺少本航段本次前飞的已确认松键回执')
    # 物理键回执使用 monotonic，图像使用 perf_counter。保留两者原始时刻。
    now = r.clock.perf_counter()
    delta = now-r.clock.monotonic()
    raw = [motion[k] for k in ('pressed_at', 'ended_at', 'released_at')]
    check(all(_finite(t) for t in raw), '前飞回执时刻不完整')
    press, end, release = (t+delta for t in raw)
    check(r._resumed_at <= press < end <= release <= now+.02 and now-release <= 1.
          and _finite(motion.get('elapsed_after')) and motion['elapsed_after'] >= r.STUCK_HOLD_S
          and end-press >= r.STUCK_HOLD_S and r.flight._direction_epoch == motion['epoch']+1,
          '前飞时长、松键代次或回执新鲜度不足')
    points = [p for p in getattr(r, '_rejoin_observations', ()) if p.token == base.token
              and p.source == 'sift' and p.phase == 'air' and 0. <= p.sigma <= 3.5*r.units
              and press <= p.stamp <= end]
    check(len(points) >= 3 and points[-1].stamp-points[0].stamp >= r.STUCK_MIN_SPAN_S
          and all(0 < b.stamp-a.stamp <= .55 and b.frame_seq > a.frame_seq for a,b in zip(points,points[1:]))
          and all(math.dist(p.xy,q.xy) <= r.STUCK_MOVED_M*r.units for i,p in enumerate(points)
                  for q in points[i+1:]) and all(math.dist(p.xy,base.xy) <= r.STUCK_MOVED_M*r.units for p in points),
          '同次前飞缺少连续静止的原生定位')
    record['motion'] = {k:motion[k] for k in ('epoch','pressed_at','ended_at','released_at','elapsed_after')}
    record['motion'].update(clock='monotonic', first_frame=points[0].frame_seq, last_frame=points[-1].frame_seq,
                            span_s=points[-1].stamp-points[0].stamp, count=len(points))
    return release


def _room_at(r, plan, fix):
    _, nearest, _ = project(fix.xy,*plan.geometry)
    remaining = math.dist(nearest,plan.geometry[-1])
    return (math.dist(fix.xy,nearest)+fix.sigma <= 8.*r.units
            and remaining > r.brain.target.radius+fix.sigma+5.*r.units
            and _room(plan,fix.xy,fix.sigma+.4*r.units,plan.point(plan.distances[-1]-remaining+5.*r.units)))


def _height(r, fix, direction, record):
    terrain = r._terrain_alt
    check(terrain is not None and terrain.enabled and not terrain._active_vertical
          and _finite(terrain.est_z) and isinstance(terrain.field, dict)
          and _finite(terrain.field.get('ceiling_z')) and terrain.field['ceiling_z'] == terrain.ceiling_z,
          '缺少已知高度或独立地形上限')
    # 取当前位置及定位不确定范围的四侧地面。树冠画面只判开口，不提供高度。
    x,y = fix.xy
    extent = max(r.units,fix.sigma)
    bounds = terrain.field.get('bounds')
    check(isinstance(bounds,(tuple,list)) and len(bounds) == 4 and all(_finite(v) for v in bounds)
          and bounds[0] <= x-extent <= x+extent <= bounds[2] and bounds[1] <= y-extent <= y+extent <= bounds[3],
          '定位不确定范围超出地形资产覆盖区')
    grounds = [terrain.ground_z(xy) for xy in ((x,y),(x+extent,y),(x-extent,y),(x,y+extent),(x,y-extent))]
    check(all(_finite(z) for z in grounds), '位置不确定范围缺少地形采样')
    sign = 1 if direction == 'up' else -1
    # 同时为可接受的松键迟差留净空，拒绝依靠高度账本的钳制越过上下限。
    bound = terrain.est_z+vertical_delta_m(sign*(HOLD_SECONDS+.10), 'stop')
    record.update(est_z_before=terrain.est_z, ground_max=max(grounds), ceiling_z=terrain.ceiling_z,
                  projected_z=terrain.est_z+vertical_delta_m(sign*HOLD_SECONDS,'stop'))
    check(min(bound,terrain.est_z) >= max(grounds)+MID_MIN_AGL
          and max(bound,terrain.est_z) <= terrain.ceiling_z, '原地升降不能保留地形净空或飞行高度上限')
    return sign


def clear_once(r, plan, observer, record):
    clock = r.clock.perf_counter
    base = observer.base
    until = observer.deadline
    cursor = r.brain.cursor

    def still_owned():
        return (observer.allowed() and r.brain.cursor == cursor and tuple(map(tuple,r.brain.leg())) == plan.geometry
                and r.brain.phase == 'anchor' and not _blocked(r) and not r.act.holding)

    check(still_owned() and r.act.keys_released(), '停车状态、原航段或待执行动作已改变')
    released = _stalled_motion(r,observer,record)
    observer.begin_follow_rejoin(base.xy)
    first = None
    previous = base
    for sample in range(6):
        check(clock()+HOLD_SECONDS+REJOIN_RESERVE < until and still_owned() and r.act.keys_released(),
              '停车取证或剩余复核时间不足')
        fix = observer.observe_rejoin(expanded=False,clearance=True)
        direction = observer.escape_direction
        check(fix is not None and fix.source == 'sift' and fix.token == base.token and fix.phase == 'air'
              and max(released,previous.stamp) < fix.stamp <= clock() < fix.expires
              and fix.frame_seq > previous.frame_seq
              and fix.heading is not None and _finite(fix.heading_sigma) and 0 < fix.heading_sigma <= 10.
              and 0 <= fix.sigma <= 3.5*r.units and math.dist(fix.xy,base.xy) <= 2.*r.units
              and _room_at(r,plan,fix), '停车后的原生位置、航向或剩余航段空间不足')
        record['observations'].append(dict(frame_seq=fix.frame_seq, captured_at=fix.stamp,
                                           xy=fix.xy, sigma=fix.sigma, direction=direction))
        previous = fix
        if direction is None:
            # 空票不能确认方向；后续必须重新取得两张同向帧，原截止与采样上限不变。
            first = None
        else:
            check(direction in ('up','down') and record['direction'] in (None,direction),
                  '停车新帧的开口方向或位置不一致')
            record['direction'] = direction
            if first is None:
                first = fix
            else:
                check(fix.stamp-first.stamp <= .50 and math.dist(fix.xy,first.xy) <= r.units,
                      '停车新帧的开口方向或位置不一致')
                if fix.stamp-first.stamp >= .20:
                    break
        check(sample < 5 and clock()+.10+HOLD_SECONDS+REJOIN_RESERVE < until,
              '停车后未取得独立稳定的开口证据')
        r.clock.sleep(.10)

    check(r.est.state(clock()).speed <= r.bcfg.stop_speed_m*r.units, '制动后水平速度仍过高')
    sign = _height(r,fix,direction,record)
    key = r.flight._vertical_key('ascend' if sign > 0 else 'descend')
    check(key is not None and still_owned() and r.act.keys_released(), '空中升降键冲突或输入尚未释放')
    last_world = fix.stamp
    last_seq = fix.frame_seq
    first_guard = True

    def guard():
        nonlocal last_world, last_seq, first_guard
        r._check_context()
        r._check_experiments()
        r.task._patrol_budget()
        if not still_owned():
            return False
        if clock()-last_world >= .16:
            frame, stamp = r._capture(clock())
            meta = r.task.metadata_for_frame(frame) if frame is not None else None
            if (meta is None or meta.timestamp != stamp or meta.sequence <= last_seq
                    or not last_world < stamp <= clock() or clock()-stamp >= .3):
                return False
            screen, flight = r.task._diagnostic_screen(frame), r._flight_status(frame)
            r.guard.update(stamp,screen,flight)
            if screen != 'world' or flight != 'airborne':
                return False
            last_world, last_seq = stamp, meta.sequence
        now = clock()
        ok = (now-last_world < .3 and r._world_airborne() is not None and still_owned()
              and now+REJOIN_RESERVE+(HOLD_SECONDS if first_guard else 0.) < until)
        if first_guard:
            ok = ok and now < fix.expires and r.act.keys_released()
            first_guard = False
        return ok

    record.update(state='dispatching', key=key, requested_seconds=HOLD_SECONDS)
    start = r.clock.monotonic()
    previous_receipt = r.flight.hold_snapshot()
    try:
        sent = r.flight.hold(key,HOLD_SECONDS,screen_guard=guard)
    finally:
        receipt = r.flight.hold_snapshot()
        current = (receipt is not None and receipt != previous_receipt and receipt.key == key
                   and receipt.requested == HOLD_SECONDS)
        if current:
            record['receipt'] = asdict(receipt)
        # 若已派发但无法可信确认动作全段完成，停止并使高度未知，绝不补按。
        if current and receipt.pressed_at is not None:
            completed = (_finite(receipt.pressed_at) and receipt.pressed_at >= start
                         and receipt.release_confirmed and _finite(receipt.released_at)
                         and receipt.released_at >= receipt.pressed_at
                         and receipt.reason in ('completed','deadline_expired') and _finite(receipt.held_seconds)
                         and abs(receipt.released_at-receipt.pressed_at-receipt.held_seconds) <= .001
                         and HOLD_SECONDS-.05 <= receipt.held_seconds <= HOLD_SECONDS+.10)
            if completed:
                r._terrain_alt.on_stationary_vertical(sign*receipt.held_seconds,fix.xy)
            else:
                r._terrain_alt.end_vertical(unknown_height=True)
            r.auto_report['terrain_altitude_loop'] = r._terrain_alt.summary()
        else:
            completed = False
            if not current:
                r._terrain_alt.end_vertical(unknown_height=True)
                r.auto_report['terrain_altitude_loop'] = r._terrain_alt.summary()
    check(sent and completed and still_owned() and r.act.keys_released() and clock() < until,
          '升降未完整确认松键或原控制权已失效')
    record.update(state='released', released_at=clock(), est_z_after=r._terrain_alt.est_z)
    observer.after_vertical = clock()
