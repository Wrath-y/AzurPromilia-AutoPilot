"""单轮响应采样；只有注入端口，默认替身，不接巡航、不推算位置或自动标定。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import math
import statistics

STABLE_FRAMES, STABLE_SPAN, STABLE_SPREAD = 3, .35, 5.
# 仅预留采样/发送的最低窗口，不假定角色响应速率，也不保证足以完成跟随。
MIN_POST_YAW_WINDOW = .8
MAX_SAMPLE_AGE = .75

MAX_FRAMES, MAX_FRAME_BYTES, MAX_BUFFER_BYTES = 16, 8 * 1024**2, 96 * 1024**2


@dataclass(frozen=True)
class ProbeConfig:
    case: str
    w_seconds: float = 1.6
    observe_seconds: float = 6.
    yaw_degrees: float = 45.
    pixels_per_degree: float = 15.
    wall_seconds: float = 12.
    simulation: bool = True

    def __post_init__(self):
        if type(self.simulation) is not bool:
            raise ValueError('simulation 必须为 bool')
        if self.case not in ('coast', 'brake', 'yaw'):
            raise ValueError('case 必须显式选择 coast/brake/yaw')
        for name, low, high in (('w_seconds', 0., 2.), ('observe_seconds', 0., 6.),
                                ('wall_seconds', 0., 12.), ('pixels_per_degree', 0., 50.)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not low < value <= high:
                raise ValueError(f'{name} 必须大于 {low} 且不超过 {high}')
        if (type(self.yaw_degrees) not in (int, float) or not math.isfinite(self.yaw_degrees)
                or not 0 < abs(self.yaw_degrees * self.pixels_per_degree) <= 900
                or not 0 < abs(self.mouse_dx) <= 900):
            raise ValueError('yaw 必须换算为非零且不超过 900px；不自动截断')

    @property
    def mouse_dx(self):
        return -round(self.yaw_degrees * self.pixels_per_degree)


def plain(value):
    return asdict(value) if is_dataclass(value) else dict(value) if value is not None else None


class ProbeStopped(RuntimeError):
    pass


def wrapped(angle):
    return (angle+180.) % 360.-180.


def stable_tail(rows):
    """连续尾窗的圆周观测稳定；不是镜头真值、速度稳定或游戏已消费输入证明。"""
    if len(rows) < STABLE_FRAMES:
        return None
    end = rows[-1]['captured_at']
    anchor = rows[-1]['role']['heading']
    values = []
    for index in range(len(rows)-1, -1, -1):
        row = rows[index]
        if index+1 < len(rows) and rows[index+1]['captured_at']-row['captured_at'] > MAX_SAMPLE_AGE:
            break
        values.append(wrapped(row['role']['heading']-anchor))
        if max(values)-min(values) > STABLE_SPREAD+1e-8:
            break
        if len(values) >= STABLE_FRAMES and end-row['captured_at'] >= STABLE_SPAN-1e-8:
            window = rows[index:]
            return dict(frame_sequences=[r['sequence'] for r in window],
                        start=row['captured_at'], end=end, span=end-row['captured_at'],
                        heading=(anchor+statistics.mean(values)) % 360.,
                        spread_deg=max(values)-min(values),
                        uncertainty_deg=max(r['role']['uncertainty_deg'] for r in window))
    return None


def analyze_response(report):
    """只读按原capture和实际W包络复评；W-off尾帧不参与响应终值。"""
    execution = 'completed' if report.get('stop_reason') == 'completed' else 'interrupted'
    result = dict(execution_status=execution, measurement_status='not_applicable',
                  baseline=None, tail=None, apparent_gain=None, apparent_pixels_per_degree=None,
                  criteria=dict(min_frames=STABLE_FRAMES, min_span_seconds=STABLE_SPAN,
                                max_spread_deg=STABLE_SPREAD, max_frame_age_seconds=MAX_SAMPLE_AGE),
                  scope='role_observation_not_camera_calibration', automatic_calibration=False)
    if report.get('case') != 'yaw':
        return result
    result['measurement_status'] = 'invalid_evidence'
    try:
        offset = report['clock_domains']['monotonic_minus_perf_counter']
        receipt = next(r for r in reversed(report['forward_receipts']) if r is not None)
        pressed, released = receipt['pressed_at']-offset, receipt['released_at']-offset
        if (not all(type(v) in (int, float) and math.isfinite(v) for v in (offset, pressed, released))
                or released < pressed or receipt.get('release_confirmed') is not True
                or receipt.get('forward_owned') is not False):
            return result
        rows, seq, stamp = [], -1, -math.inf
        for row in report['observations']:
            captured, processed = row['captured_at'], row['processed_at']
            role = row['role']
            observed = row.get('observed_at', processed)
            if (type(row['sequence']) is not int or row['sequence'] <= seq
                    or not all(type(v) in (int, float) and math.isfinite(v)
                               for v in (captured, processed, observed, role['heading'], role['uncertainty_deg']))
                    or not stamp < captured <= processed <= observed
                    or observed-captured > MAX_SAMPLE_AGE or not 0 <= role['heading'] < 360
                    or not 0 <= role['uncertainty_deg'] <= 45
                    or role.get('source') not in ('minimap_arrow', 'mock:minimap_arrow')
                    or (not report.get('simulation') and role.get('source', '').startswith('mock:'))
                    or any(row.get(gate) is not True for gate in ('foreground', 'world', 'airborne'))
                    or row.get('cancelled')):
                return result
            seq, stamp = row['sequence'], captured
            rows.append(row)
        dispatches = [e for e in report['events'] if e['event'] == 'yaw_dispatch']
        result.update(w_pressed_at=pressed, w_released_at=released, w_seconds=released-pressed)
        if not dispatches:
            result['baseline'] = stable_tail([r for r in rows if pressed <= r['captured_at'] < released])
            result['measurement_status'] = report.get('yaw_skip_reason') or 'yaw_not_dispatched'
            return result
        if len(dispatches) != 1:
            return result
        dispatch = dispatches[0]
        start, end = dispatch['dispatch']['at'], dispatch['at']
        pixels = dispatch['dispatch']['mouse_dx']
        if (not all(type(v) in (int, float) and math.isfinite(v) for v in (start, end))
                or not pressed <= start <= end or start >= released
                or type(pixels) is not int or not 0 < abs(pixels) <= 900
                or dispatch.get('accepted') is not True or dispatch['dispatch'].get('status') != 'dispatched'):
            return result
        pre = [r for r in rows if pressed <= r['captured_at'] < start]
        post = [r for r in rows if end < r['captured_at'] < released]
        baseline = stable_tail(pre)
        tail = stable_tail(post)
        result.update(baseline=baseline, tail=tail, mouse_dx=pixels, yaw_started_at=start,
                      yaw_completed_at=end, yaw_elapsed_seconds=end-start,
                      W_after_yaw_seconds=max(0., released-end), post_yaw_W_frames=len(post))
        if execution != 'completed' or any(report.get('cleanup', {}).get(k) is not True for k in ('release_all', 'close')):
            result['measurement_status'] = 'execution_incomplete'
            return result
        if not baseline or start-baseline['end'] > MAX_SAMPLE_AGE:
            result['measurement_status'] = 'baseline_unstable'
            return result
        deltas = [wrapped(r['role']['heading']-baseline['heading']) for r in post]
        threshold = max(STABLE_SPREAD, baseline['uncertainty_deg'],
                        max((r['role']['uncertainty_deg'] for r in post), default=0.))
        changed = [r for r, delta in zip(post, deltas) if abs(delta) > threshold]
        result.update(resolvable_response_deg=threshold,
                      first_resolvable_capture_at=changed[0]['captured_at'] if changed else None,
                      last_W_heading=post[-1]['role']['heading'] if post else None)
        if not changed:
            result['measurement_status'] = 'no_resolvable_response'
            return result
        if not tail or released-tail['end'] > MAX_SAMPLE_AGE or tail['start'] < changed[0]['captured_at']:
            result['measurement_status'] = 'not_converged'
            return result
        delta = wrapped(tail['heading']-baseline['heading'])
        error = baseline['uncertainty_deg']+tail['uncertainty_deg']
        requested = report['config']['yaw_degrees']
        if type(requested) not in (int, float) or not math.isfinite(requested) or not 0 < abs(requested) < 180:
            return result
        result.update(role_delta_deg=delta, delta_uncertainty_deg=error,
                      delta_interval_deg=[delta-error, delta+error], requested_degrees=requested)
        if delta*requested <= 0 or abs(delta) <= error:
            result['measurement_status'] = 'direction_or_magnitude_uncertain'
            return result
        result.update(measurement_status='usable_role_response', apparent_gain=delta/requested,
                      apparent_pixels_per_degree=abs(pixels/delta))
        return result
    except (KeyError, TypeError, ValueError, StopIteration):
        return result


def summarize_responses(reports):
    """多幅度只提供候选模型区间；四个条件不足以确证游戏的输入传递模型。"""
    rows = [dict(path=path, simulation=report.get('simulation'),
                 protocol=dict(version=report.get('probe_version'),
                               ppd=report.get('config', {}).get('pixels_per_degree'),
                               w_seconds=report.get('config', {}).get('w_seconds'),
                               dispatch=report.get('dispatch_protocol')),
                 **analyze_response(report)) for path, report in reports]
    result = dict(results=rows, automatic_calibration=False, conclusion='insufficient_valid_conditions',
                  model_comparison=[])
    usable = [r for r in rows if r['measurement_status'] == 'usable_role_response' and r['simulation'] is False]
    protocols = [r['protocol'] for r in usable]
    if protocols and (any(p != protocols[0] for p in protocols)
                      or protocols[0]['version'] != 'response-stability-v2'
                      or any(protocols[0][k] is None for k in ('ppd', 'w_seconds', 'dispatch'))):
        result['conclusion'] = 'incompatible_or_unknown_protocol'
        return result
    for sign, direction in ((1, 'left'), (-1, 'right')):
        selected = [r for r in usable if r['requested_degrees']*sign > 0]
        by_angle = {}
        for row in selected:
            by_angle.setdefault(abs(row['requested_degrees']), []).append(row)
        if len(by_angle) < 2:
            continue
        low, high = min(by_angle), max(by_angle)
        a, b = by_angle[low], by_angle[high]
        interval = lambda items: (min(abs(r['role_delta_deg'])-r['delta_uncertainty_deg'] for r in items),
                                  max(abs(r['role_delta_deg'])+r['delta_uncertainty_deg'] for r in items))
        al, ah = interval(a)
        bl, bh = interval(b)
        gain_interval = [(bl-ah)/(high-low), (bh-al)/(high-low)]
        intercept_interval = [(high*al-low*bh)/(high-low), (high*ah-low*bl)/(high-low)]
        proportional = max(al/low, bl/high) <= min(ah/low, bh/high)
        fixed_loss = max(low-ah, high-bh, 0.) <= min(low-al, high-bl)
        result['model_comparison'].append(dict(direction=direction, amplitudes=[low, high],
            apparent_slope_interval=gain_interval, apparent_intercept_interval_deg=intercept_interval,
            proportional_model_compatible=proportional, unit_gain_fixed_loss_compatible=fixed_loss,
            conclusion='cannot_identify_from_two_amplitudes'))
    if len(result['model_comparison']) == 2:
        result['conclusion'] = 'four_conditions_available_but_model_not_identified'
    return result


def run_probe(config, flight, observe, clock, *, sleep, storage=None):
    """observe() 返回原始观测字典及可选 image；storage(report, frames) 只在收尾后调用。

    clock 提供 perf_counter/monotonic；flight 使用现有公开 API。帧缓存保留首帧和
    最新帧，最多16张/96MiB；单帧不超过8MiB，给当前帧与复制临时量留足余量。
    wall 是取消预算，OS/观察端口阻塞不是硬实时保证；独立 W 授权不依赖观察返回。
    """
    started = clock.perf_counter()
    report = dict(simulation=config.simulation, case=config.case, config=asdict(config),
                  probe_version='response-stability-v2',
                  dispatch_protocol='mock' if config.simulation else 'flight_relative_4_steps_20ms_pointer_restore',
                  automatic_calibration=False, observed_stop=False, position={'status': 'unavailable'},
                  clock_domains=dict(events='perf_counter', captures='perf_counter', pulses='monotonic',
                      monotonic_minus_perf_counter=clock.monotonic()-clock.perf_counter()),
                  events=[], observations=[], forward_receipts=[], pulses=[], cleanup={},
                  stop_reason='not_started', note='采样实验；S不是停稳证据；不代表206完成')
    frames, frame_bytes, last_image_at = [], 0, float('-inf')
    last_sequence, last_capture, failure, phase = 0, float('-inf'), None, 'before_W'

    def event(name, **fields):
        report['events'].append(dict(event=name, at=clock.perf_counter(), **fields))

    def stop(reason):
        nonlocal failure
        failure = failure or reason
        raise ProbeStopped(failure)

    def budget():
        if failure:
            stop(failure)
        if clock.perf_counter()-started >= config.wall_seconds:
            stop('wall_deadline')

    def sample():
        nonlocal last_sequence, last_capture, frame_bytes, last_image_at
        budget()
        row = dict(observe())
        image = row.pop('image', None)
        row.update(phase=phase, observed_at=clock.perf_counter())
        report['observations'].append(row)
        budget()
        interval = 1. if phase == 'after_W' else .25
        if image is not None and (phase == 'before_W' or clock.perf_counter()-last_image_at >= interval):
            size = int(image.nbytes)
            if not 0 < size <= MAX_FRAME_BYTES:
                stop('frame_size_limit')
            while len(frames) >= MAX_FRAMES or frame_bytes+size > MAX_BUFFER_BYTES:
                _, removed = frames.pop(1)  # 保留第一张 before-W 基线。
                frame_bytes -= int(removed.nbytes)
            frames.append((len(report['observations'])-1, image.copy()))
            frame_bytes += size
            last_image_at = clock.perf_counter()
        if row.get('cancelled'):
            stop('cancelled')
        for gate in ('foreground', 'world', 'airborne'):
            if row.get(gate) is not True:
                stop(gate+'_denied')
        seq, captured, processed = (row.get(key) for key in ('sequence', 'captured_at', 'processed_at'))
        if (type(seq) is not int or seq <= last_sequence
                or any(type(t) not in (int, float) or not math.isfinite(t) for t in (captured, processed))
                or not last_capture < captured <= processed <= clock.perf_counter()
                or clock.perf_counter()-captured > .75):
            stop('stale_or_invalid_capture')
        role = row.get('role') or {}
        if (role.get('source') not in ('minimap_arrow', 'mock:minimap_arrow')
                or any(type(role.get(k)) not in (int, float) or not math.isfinite(role[k])
                       for k in ('heading', 'uncertainty_deg'))
                or not 0 <= role['heading'] < 360 or not 0 <= role['uncertainty_deg'] <= 45
                or (not config.simulation and role['source'].startswith('mock:'))):
            stop('role_unavailable')
        last_sequence, last_capture = seq, captured
        budget()
        return row

    def guard():
        nonlocal failure
        try:
            # 同一轮只采样一次；复核同一原始帧年龄，绝不伪造新帧/重置时间。
            budget()
            if not 0 <= clock.perf_counter()-last_capture <= .75:
                stop('stale_or_invalid_capture')
            return True
        except (Exception, KeyboardInterrupt) as exc:
            failure = failure or f'{type(exc).__name__}: {exc}'
            flight.release_all()
            return False

    def receipt():
        item = plain(flight.forward_authorization_snapshot(1))
        if item is not None:
            report['forward_receipts'].append(item)
        return item

    try:
        baseline = sample()
        report['before_W'] = {k: baseline[k] for k in ('sequence', 'captured_at', 'role')}
        deadline = clock.monotonic()+config.w_seconds  # guard/yaw 耗时绝不重基。
        event('W_authorization', deadline=deadline, authorization_id=1, deadline_time_domain='monotonic')
        phase = 'W_guard'
        if not flight.authorize_forward_until(deadline, 1, guard):
            stop(failure or 'W_authorization_denied')
        current = receipt()
        if current is None or current.get('pressed_at') is None:
            stop('W_receipt_missing')
        pressed = current['pressed_at']-report['clock_domains']['monotonic_minus_perf_counter']
        yaw_done, yaw_skipped = False, False
        phase = 'during_W'
        while clock.monotonic() < deadline:
            sample()
            if not flight.refresh_direction(screen_guard=guard):
                stop(failure or 'input_gate_denied')
            current = receipt()
            if not current or not current.get('forward_owned'):
                break
            if config.case == 'yaw' and not yaw_done and not yaw_skipped:
                baseline = stable_tail([r for r in report['observations'] if r['captured_at'] >= pressed])
                if deadline-clock.monotonic() < MIN_POST_YAW_WINDOW:
                    report['yaw_skip_reason'] = 'insufficient_window' if baseline else 'baseline_unstable'
                    yaw_skipped = True
                    flight.stop_forward()
                    break
                if baseline is None:
                    sleep(min(.1, max(0., deadline-clock.monotonic())))
                    continue
                report['yaw_baseline'] = baseline
                yaw_done = True
                accepted = False
                try:
                    accepted = flight.camera_yaw_moving(config.mouse_dx, screen_guard=guard)
                finally:
                    event('yaw_dispatch', accepted=accepted, dispatch=plain(getattr(flight, 'last_yaw_dispatch', None)))
                if accepted:  # 正常 W 截止不能抹掉已经确认的鼠标派发。
                    event('yaw_committed', mouse_dx=config.mouse_dx, requested_degrees=config.yaw_degrees)
                else:
                    stop(failure or 'yaw_denied')
            sleep(min(.1, max(0., deadline-clock.monotonic())))
        flight.stop_forward()
        current = receipt()
        if (not current or current.get('pressed_at') is None or not current.get('release_confirmed')
                or current.get('released_at') is None or current.get('forward_owned')):
            stop('W_release_unconfirmed')
        if getattr(flight, 'interruption_reason', None):
            stop('input_gate_denied: '+flight.interruption_reason)
        event('W_up_confirmed', released_at=current['released_at'])
        budget()
        if config.case == 'yaw' and not yaw_done:
            report.setdefault('yaw_skip_reason', 'insufficient_window')
        observe_until = current['released_at']+config.observe_seconds
        phase = 'after_W'
        last_image_at = float('-inf')
        if config.case == 'brake':
            sample()
            pulse = None
            try:
                pulse = flight.cardinal_pulse('S', .12, max_wall_seconds=.5, screen_guard=guard)
            finally:
                report['pulses'].append(dict(key='S', time_domain='monotonic',
                    receipt=plain(pulse or getattr(flight, 'last_pulse', None))))
            if pulse is None or not plain(pulse).get('release_confirmed'):
                stop(failure or 'S_failed')
            event('S_completed_not_stop_evidence')
        while clock.monotonic() < observe_until:
            sample()
            sleep(min(.1, max(0., observe_until-clock.monotonic())))
        report['stop_reason'] = 'completed'
    except (Exception, KeyboardInterrupt) as exc:
        report['stop_reason'] = failure or ('cancelled' if isinstance(exc, KeyboardInterrupt)
                                             else f'{type(exc).__name__}: {exc}')
    finally:
        for name in ('release_all', 'close'):
            try:
                report['cleanup'][name] = getattr(flight, name)() is True
            except (Exception, KeyboardInterrupt) as exc:
                report['cleanup'][name] = False
                report['cleanup'][name+'_error'] = str(exc)
        try:
            receipt()
            report['pulses'] += [dict(key=p['key'], time_domain='monotonic', receipt=p)
                                for p in map(plain, flight.drain_direction_motion())]
        except Exception as exc:
            report['cleanup']['receipt_error'] = str(exc)
        if not all(report['cleanup'].get(k) for k in ('release_all', 'close')):
            report['stop_reason'] += '; release_unconfirmed'
        report.update(elapsed_seconds=clock.perf_counter()-started,
                      buffer=dict(frames=len(frames), bytes=frame_bytes, max_frames=MAX_FRAMES,
                                  max_bytes=MAX_BUFFER_BYTES))
        event('finished', stop_reason=report['stop_reason'])
        report['measurement'] = analyze_response(report)
        report['execution_status'] = report['measurement']['execution_status']
        report['measurement_status'] = report['measurement']['measurement_status']
        if storage is not None:
            storage(report, frames)
    return report


class MockClock:
    def __init__(self):
        self.now = 100.
        self.timers = []

    def perf_counter(self):
        return self.now

    def monotonic(self):
        return self.now+7.

    def sleep(self, seconds):
        target = self.now+max(seconds, 1e-6)
        while self.timers and self.timers[0][0] <= target:
            stamp, callback = self.timers.pop(0)
            self.now = stamp
            callback()
        self.now = target


class MockFlight:
    """仅合同替身；没有真实键盘/鼠标/截图，不能当实机证据。"""
    def __init__(self, clock):
        self.clock, self.record, self.last_pulse = clock, None, None
        self.interruption_reason = None
        self.last_yaw_dispatch = None
        self.yaws, self.closed = 0, False

    def authorize_forward_until(self, deadline, authorization_id, screen_guard):
        self.record = dict(authorization_id=authorization_id, deadline=deadline, pressed_at=None,
                           released_at=None, release_confirmed=False, forward_owned=False, status='checking')
        if not screen_guard() or self.clock.monotonic() >= deadline:
            return False
        self.record.update(pressed_at=self.clock.monotonic(), forward_owned=True, status='active')
        self.clock.timers.append((deadline-7., self.stop_forward))
        self.clock.timers.sort(key=lambda item: item[0])
        return True

    def forward_authorization_snapshot(self, authorization_id=1):
        if self.record and self.clock.monotonic() >= self.record['deadline']:
            self.stop_forward()
        return dict(self.record, sampled_at=self.clock.monotonic()) if self.record else None

    def stop_forward(self):
        if self.record and self.record['forward_owned']:
            self.record.update(forward_owned=False, release_confirmed=True,
                               released_at=self.clock.monotonic(), status='stopped')

    def refresh_direction(self, *, screen_guard):
        self.forward_authorization_snapshot()
        return screen_guard()

    def camera_yaw_moving(self, pixels, *, screen_guard):
        if not screen_guard() or not self.forward_authorization_snapshot()['forward_owned']:
            return False
        self.yaws += 1
        self.last_yaw_dispatch = dict(at=self.clock.perf_counter(), mouse_dx=pixels, status='dispatched')
        return True

    def cardinal_pulse(self, key, duration, *, max_wall_seconds, screen_guard):
        if not screen_guard():
            return None
        start = self.clock.monotonic()
        self.clock.sleep(duration)
        self.last_pulse = dict(pressed_at=start, released_at=self.clock.monotonic(),
                              held_seconds=duration, requested_seconds=duration, release_confirmed=True)
        return self.last_pulse

    def release_all(self):
        self.stop_forward()
        return True

    def close(self):
        self.closed = True
        return self.release_all()

    def drain_direction_motion(self):
        return [dict(key='W', **self.record)] if self.record else []


def simulate(config, storage=None):
    clock = MockClock()
    sequence = 0

    def observe():
        nonlocal sequence
        captured = clock.perf_counter()
        clock.sleep(.01)
        sequence += 1
        return dict(sequence=sequence, captured_at=captured, processed_at=clock.perf_counter(),
                    foreground=True, world=True, airborne=True, cancelled=False,
                    role=dict(heading=90., source='mock:minimap_arrow', uncertainty_deg=12.),
                    position=dict(status='unavailable', reason='模拟不生成位置或实机图像'))

    if not config.simulation:
        raise ValueError('模拟报告必须标注 simulation:true')
    return run_probe(config, MockFlight(clock), observe, clock, sleep=clock.sleep, storage=storage)
