"""录制宏的默认执行：短波动复核，不用显示平滑或计划方向生成输入。"""
from bisect import bisect_right
from collections import deque
from dataclasses import replace
import math
import threading

from src.map.input_timeline import require
from src.tasks.input_track_monitor import (GateResult, PhaseMonitor, PoseMonitor, control_expiry,
                                           origin_ok, validate_measurement)
from src.tasks.input_track_policy import RECORDED_V32, RECORDED_V34


def _require_lease(owner, until, reason, clock):
    """在 owner 锁内先保留实际派发失败，再检查本帧租期。"""
    from src.map.input_timeline import ReplayDenied
    if owner.error is not None:
        raise ReplayDenied(owner.error)
    require(clock() < until, reason)


def play_recorded(plan, owner, observer, first, *, units, report, clock):
    from src.tasks import input_track_replay as rt
    from src.tasks.input_track_finish import finish_plan, brake_edges
    policy = owner.policy
    finish = finish_plan(plan, policy)
    dispatch_plan = replace(plan, edges=finish.prefix) if finish.enabled else plan
    finish_report = report['terminal_brake'] = finish.report()
    start = clock()
    diagnostics = report['dispatch_diagnostics'] = rt.dispatch_diagnostics()
    report.update(replay_start=start, units_per_meter=units, playback_policy=policy.to_dict())
    endpoint_until = start+plan.duration+policy.endpoint_seconds
    require(endpoint_until < owner.deadline, '剩余巡航预算不足以完成录制与终点复核')
    observe_until = endpoint_until
    terminal_observe_until = min(endpoint_until+policy.terminal_observe_grace, owner.deadline)
    # 定位源时效不扩大必达点的原关联和超时窗口。
    shape_window = min(policy.position_age, RECORDED_V32.position_age)
    origin_ok(plan, first, units, RECORDED_V34 if policy.release_drain_seconds else policy, start)
    pose, phase = PoseMonitor(plan, units, policy, report), PhaseMonitor(policy, report)
    current = [first]
    key_times = sorted({e.at for e in plan.edges if e.kind in ('down', 'up')})
    phase_times = [plan.times[i] for i in range(1, len(plan.samples))
                   if plan.samples[i]['phase'] != plan.samples[i-1]['phase']]

    def epoch(at):
        return bisect_right(key_times, at+1e-8), bisect_right(phase_times, at+1e-8)

    initial_phase = plan.raw_expected(0.)[1]
    space = walk = None
    launch = first.phase != initial_phase
    if launch:
        require(first.phase == 'ground' and initial_phase == 'air', '起步空地状态缺少原始手势支持')
        overlap = rt.launch_envelope(plan, units)
        if overlap:
            space, walk, _ = overlap
        else:
            space = next((e for e in plan.edges if e.kind == 'down'), None)
            require(plan.ground_space_confirmed and space is not None and space.value == 'Space',
                    '现场地面需要原录制首个Space确认，不额外起飞')
        launch_start = min(space.at, walk.at if walk is not None else space.at)
        next_action = min((e.at for e in plan.edges if e.kind == 'down' and e is not space and e is not walk), default=math.inf)
        bridge_end = min(plan.duration, max(space.at, walk.at if walk is not None else space.at)+2., next_action)
        progress_end = min(bridge_end, walk.at+1.6) if walk is not None else math.inf
    else:
        launch_start = bridge_end = progress_end = math.inf
    launch_matches, progress = deque(maxlen=64), deque(maxlen=64)
    progress_origin, progress_ok = first, not launch or walk is None
    source_vector = None
    if launch and walk is not None:
        for elapsed in plan.times:
            if elapsed > progress_end:
                break
            candidate = rt.source_progress_vector(plan, walk.at, elapsed, units)
            if candidate:
                source_vector = candidate
                break
    report['launch_policy'] = 'bounded_recorded_bridge' if launch else 'measured_same_phase'
    report['launch_progress'] = dict(confirmed=progress_ok, bridge_deadline=bridge_end if launch else None,
                                     first_progress_deadline=progress_end if math.isfinite(progress_end) else None)
    origin_turn = next((e.at for e in plan.edges if e.kind == 'turn'), math.inf)
    passed, shape_i = [], 0
    done = threading.Event()
    endpoint = deque(maxlen=64)
    phase_epoch = [epoch(0.)]
    required_until = [math.inf]
    evidence_until = math.inf  # owner锁内保存未被终点时间截断的证据租期。

    def launch_deadline():
        return min(start+bridge_end, start+progress_end if not progress_ok else math.inf) if launch else math.inf

    permission_state = [None]

    def phase_allowed(edge):
        if owner.suspended:
            return False
        if edge.kind == 'up':
            return True
        state = permission_state[0]  # owner锁内原子提交的视图，不读正在计算的monitor可变字段。
        if state is None:
            return False
        bridging, actual, pending, source_epoch = state
        if bridging and clock() < start+bridge_end:
            return edge is space or edge is walk or edge.kind == 'turn' and edge.at >= launch_start
        expected = plan.raw_expected(edge.at)[1]
        if pending is None and actual == expected:
            return True
        return pending is not None and clock() < pending and epoch(edge.at) == source_epoch and edge.kind == 'turn'

    def release_phase_allowed(edge):
        state = permission_state[0]
        if state is None or owner.suspended:
            return False
        bridging, actual, pending, _ = state
        expected = plan.raw_expected(edge.at)[1]
        return not bridging and pending is None and expected in ('ground', 'air') and actual == expected

    prefix_done = threading.Event()
    brake_ready = threading.Event()
    brake_completed = threading.Event()
    brake_view = [None]
    brake_diagnostics = rt.dispatch_diagnostics()

    def dispatch():
        nonlocal observe_until
        try:
            rt.dispatch_edges(dispatch_plan, owner, start, phase_allowed, rt.time.sleep, diagnostics, clock,
                              source_key_times=key_times, source_key_edges=plan.edges,
                              release_phase_allowed=release_phase_allowed)
            if finish.enabled:
                owner.check()
                require(not owner.held, '原输入尚未全部松开，不能启动终点刹车')
                finish_report['prefix_completed_at'] = clock()-start
                prefix_done.set()
                while not brake_ready.wait(.008):
                    owner.check()
                    require(clock() < endpoint_until, '终点刹车未取得有效准入')
                owner.check()
                require(not owner.held, '终点刹车不能覆盖其他持键')
                at = clock()-start
                edges = brake_edges(at, finish.brake_seconds)
                def brake_allowed(edge):
                    state = brake_view[0]
                    return (state is not None and clock() < min(endpoint_until, state['expires'])
                            and state['phase_ok'] and state['endpoint_ok'] and edge.value == 'S')
                brake_plan = replace(plan, edges=edges)
                rt.dispatch_edges(brake_plan, owner, start, brake_allowed, rt.time.sleep, brake_diagnostics, clock)
                brake_completed.set()
                finish_report.update(status='sent', started_at=at, completed_at=clock()-start,
                    consumed_source_events=len(finish.source_brake), diagnostics=brake_diagnostics)
                if finish.source_brake:
                    diagnostics['processed'] += len(finish.source_brake)
            if terminal_observe_until > endpoint_until:
                with owner.lock:
                    _require_lease(owner, min(owner.valid_until, endpoint_until),
                                   '终点派发未在原窗口内完成', clock)
                    require(not owner.held and not owner.releasing and not owner.submitting,
                            '录制结束后按键仍未释放')
                    # 所有派发和松键回执已结束；后续租期只供观测及看门狗校验。
                    owner.suspended = True
                    observe_until = terminal_observe_until
                    owner.valid_until = min(evidence_until, observe_until)
                    report['terminal_observation'] = dict(dispatch_deadline=endpoint_until,
                        observation_deadline=observe_until, dispatch_completed_at=clock()-start)
            prefix_done.set()
        except Exception as exc:
            report.setdefault('dispatch_error', str(exc))
            if finish.enabled:
                finish_report.update(status='interrupted', reason=str(exc), diagnostics=brake_diagnostics)
            owner.abort(str(exc))
        finally:
            done.set()

    def associate(fix, elapsed, strict):
        nonlocal shape_i
        required_until[0] = math.inf
        while shape_i < len(plan.shape):
            index, ident, xy = plan.shape[shape_i]
            at = plan.times[index]
            if at > elapsed+1e-7:
                break
            reached = strict and abs(at-elapsed) <= shape_window and math.dist(fix.xy, xy) <= 6.*units
            if reached:
                passed.append(dict(point_id=ident, kind='input_track_fix', x=fix.xy[0], y=fix.xy[1], captured_at=fix.stamp))
            elif ident in plan.required_points:
                required_until[0] = start+at+shape_window
                require(clock() < required_until[0], '必达点未在多帧复核窗口内确认：'+str(ident))
                break
            shape_i += 1

    phase.update(first, initial_phase, start, bridge=launch)
    pose.update(first, 0., start)
    evidence_until = min(control_expiry(first, policy), launch_deadline())
    owner.valid_until = min(evidence_until, observe_until)
    permission_state[0] = (launch, phase.actual, phase.pending, phase_epoch[0])
    thread = threading.Thread(target=dispatch, name='input-track-clock', daemon=True)
    try:
        owner.check()
        owner.watcher.start()
        thread.start()
        associate(first, 0., True)
        while True:
            owner.check()
            require(clock() < observe_until, '终点多帧位置复核超时')
            # 原点三帧资格已确认；无输入准备段不逐帧重做静态朝向门。
            fix = observer.observe()
            if fix is None:
                report['missed_fixes'] = report.get('missed_fixes', 0)+1
                world = getattr(observer, 'world_stamp', None)
                lease = control_expiry(current[0], policy, world_stamp=world if world is not None else current[0].world_stamp)
                with owner.lock:
                    _require_lease(owner, owner.valid_until, '连续视觉缺口超过控制许可', clock)
                    evidence_until = min(lease, pose.pending or math.inf, phase.pending or math.inf,
                                         launch_deadline(), required_until[0])
                    owner.valid_until = min(evidence_until, observe_until)
                continue
            elapsed, now = max(0., fix.stamp-start), clock()
            owner.check()
            validate_measurement(fix, policy, now)
            require(fix.stamp > current[0].stamp, '重复或倒序的原生位置')
            if first.token is not None:
                require(fix.token == first.token, '定位所属运行、路线或暂停代改变')
            if current[0].frame_id is not None and fix.frame_id is not None:
                require(fix.frame_id > current[0].frame_id, '重复的原生采集帧')
            if callable(getattr(type(observer), 'valid_context', None)):
                require(observer.valid_context(), '原生定位上下文已改变')
            terminal = elapsed >= plan.duration
            finishing = finish.enabled and prefix_done.is_set()
            endpoint_distance = math.dist(fix.xy, plan.raw_expected(plan.duration)[0])/units
            if terminal or finishing:
                pose.pending = None
                pose.rows.clear()  # 终点独立复核，不能被此前巡航警告重新截断。
                require(endpoint_distance <= policy.pose_hard_meters, '终点实测位置明显远离录制终点')
                position_gate = GateResult(strict_eligible=endpoint_distance <= policy.endpoint_meters)
            else:
                position_gate = pose.update(fix, elapsed, now)
            expected = plan.raw_expected(min(elapsed, plan.duration))[1]
            if launch:
                if walk is not None and elapsed <= walk.at:
                    progress_origin = fix
                if fix.phase == expected and position_gate.strict_eligible:
                    launch_matches.append(fix.stamp)
                else:
                    launch_matches.clear()
                if len(launch_matches) >= 2 and launch_matches[-1]-launch_matches[0] >= .08:
                    launch = False
                elif walk is not None and elapsed >= walk.at:
                    if source_vector is not None and position_gate.strict_eligible:
                        dx, dy, length = source_vector
                        observed = ((fix.xy[0]-progress_origin.xy[0])*dx+(fix.xy[1]-progress_origin.xy[1])*dy)/length
                        if observed > units:
                            progress.append(fix.stamp)
                    progress_ok = len(progress) >= 2 and progress[-1]-progress[0] >= .08
                    report['launch_progress'].update(confirmed=progress_ok, elapsed=elapsed)
                    require(elapsed < progress_end or progress_ok, '起步持续没有实测顺轨进展')
                require(not launch or elapsed < bridge_end, '录制起步空地标签在绝对期限内未恢复')
            old_pending = phase.pending
            old_expected = phase.expected
            phase_gate = phase.update(fix, expected, now, bridge=launch)
            if phase.pending is not None and (old_pending != phase.pending or old_expected != expected):
                phase_epoch[0] = epoch(min(elapsed, plan.duration))
            if elapsed < min(origin_turn, plan.edges[0].at):
                require(math.dist(fix.xy, plan.raw_expected(0.)[0]) <= policy.origin_meters*units,
                        '起步前实测位置持续离开原点')
            strict = position_gate.strict_eligible and phase_gate.strict_eligible and not launch
            associate(fix, elapsed, strict)
            next_evidence = min(control_expiry(fix, policy), position_gate.deadline, phase_gate.deadline,
                                launch_deadline(), required_until[0])
            with owner.lock:
                lease = min(next_evidence, observe_until)
                _require_lease(owner, min(owner.valid_until, owner.deadline, lease),
                               '提交原生位置时控制许可已过期', clock)
                current[0] = fix
                permission_state[0] = (launch, phase.actual, phase.pending, phase_epoch[0])
                evidence_until = next_evidence
                owner.valid_until = lease
                if finishing and not owner.suspended:
                    brake_view[0] = dict(expires=lease, phase_ok=phase.pending is None and fix.phase == expected,
                                         endpoint_ok=position_gate.strict_eligible)
                    # 先进入终点位置范围、且用前缀up后的新帧确认，才放一次刹车。
                    if (not brake_ready.is_set() and position_gate.strict_eligible and phase_gate.strict_eligible
                            and fix.stamp >= start+finish_report['prefix_completed_at']):
                        brake_ready.set()
                        finish_report.update(status='admitted', admitted_at=elapsed, endpoint_distance_m=endpoint_distance,
                                             admitted_frame_seq=fix.frame_seq)
            if strict and callable(getattr(type(observer), 'accept', None)):
                observer.accept(fix)
            observer.publish(fix, elapsed)
            if terminal and done.is_set():
                owner.check()
                require(not owner.held, '录制结束后按键仍未释放')
                if strict:
                    endpoint.append(fix.stamp)
                else:
                    endpoint.clear()
                report['endpoint_check'] = dict(distance_m=endpoint_distance, frames=len(endpoint), deadline=observe_until)
                if len(endpoint) >= 3 and endpoint[-1]-endpoint[0] >= .15:
                    require(clock() < observe_until, '终点多帧位置复核超时')
                    if callable(getattr(type(observer), 'valid_context', None)):
                        require(observer.valid_context(), '原生定位上下文已改变')
                    missing = set(plan.required_points)-{p['point_id'] for p in passed}
                    require(not missing, '必达形状点尚未确认：'+','.join(map(str, missing)))
                    report.update(status='complete', observed_endpoint=list(fix.xy), passed=passed)
                    return dict(status='complete', pulses=diagnostics['processed'], waypoints=len(plan.shape), passed=passed)
    except Exception as exc:
        owner.abort(str(exc))
        report['first_control_error'] = owner.error or str(exc)
        raise
    finally:
        if not done.is_set():
            owner.abort('录制回放已中断，不跨上下文补发')
            done.set()
        if thread.ident is not None:
            thread.join(.6)
        report.update(dispatched=diagnostics['processed'], observed_shape_points=len(passed))
        try:
            owner.close()
            require(not thread.is_alive(), '输入调度线程未退出')
        except Exception as exc:
            report['cleanup_error'] = str(exc)
            if 'first_control_error' not in report:
                raise
        finally:
            if owner.release_error is not None:
                report['release_error'] = owner.release_error
