"""从镜头实测 summary.json 只读回归速度换算、松键滑行和转向像素系数。

不发输入、不截图、不写入被读取的目录。输出给人工核对用，不自动改配置：
  python tools/camera_live_calibration.py out/<实测目录> [...] [--json report.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

STRAIGHT_START_EVENTS = ('forward_start',)
SEGMENT_CUTS = ('forward_start', 'yaw_committed', 'corner_brake', 'camera_stop', 'reanchor_requested',
                'turn_stop_settled', 'turn_stop_wait_exhausted', 'bigmap_anchor_accepted', 'stop_brake_tap')
STOP_MARKS = ('turn_stop_settled', 'turn_stop_wait_exhausted', 'reanchor_requested', 'bigmap_anchor_accepted')
DIRECT_SOURCES = ('minimap_arrow+W_follow', 'bigmap_arrow+preceding_W_follow')
FALLBACK_UNITS = 3.275


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def warn(warnings, message):
    if message not in warnings:
        warnings.append(message)


def timing_evidence(summary):
    """保留原顺序；只按已有字段声明的时钟关联，不用本机时钟或数值接近猜偏移。"""
    steering = summary.get('camera_steering') or {}
    clocks = steering.get('clock_domains') or {}
    domain = clocks.get('events', steering.get('time_domain', 'perf_counter'))
    warnings, events, positions, pulses = [], [], [], []
    controls_valid = domain in ('perf_counter', 'monotonic')
    watermark, capture_ids, starts, releases = None, set(), {}, {}
    for index, original in enumerate(steering.get('events') or []):
        event = dict(original)
        kind, at = event.get('event'), event.get('at')
        event_domain = event.get('time_domain', domain)
        if not finite_number(at) or event_domain != domain or not controls_valid:
            warn(warnings, 'invalid_or_unaligned_event_time')
            if kind in SEGMENT_CUTS:
                controls_valid = False
            continue
        event['_source'] = f'camera_steering.events[{index}]'
        events.append(event)
        if kind != 'position_accepted':
            continue
        # 现有 position_accepted.at 就是 fix.captured_at（perf_counter）。
        # 若导出记录另有采集/接收时间，不能拿接收时间给缓存帧重新计时。
        stamp = event.get('captured_at', at)
        receipts = [event[name] for name in ('observed_at', 'received_at') if name in event]
        if 'captured_at' in event:
            receipts.append(at)
        if (not all(finite_number(v) for v in (stamp, event.get('x'), event.get('y'), *receipts))
                or any(stamp > received for received in receipts)):
            warn(warnings, 'invalid_or_future_capture')
            continue
        if not receipts:
            warn(warnings, 'capture_receipt_time_unknown')
        if watermark is not None and stamp <= watermark:
            warn(warnings, 'duplicate_or_reversed_capture_time')
            continue
        watermark = stamp
        identities = [(name, str(event[name])) for name in ('frame_id', 'capture_id')
                      if event.get(name) is not None]
        if any(identity in capture_ids for identity in identities):
            warn(warnings, 'duplicate_capture_id')
            continue
        capture_ids.update(identities)
        if not identities:
            warn(warnings, 'capture_independence_by_timestamp_only')
        positions.append(dict(event, at=stamp))

    for index, original in enumerate(summary.get('pulses') or []):
        # camera_steering 只保存当前/最后一条路线；不能混入其它路线的 pulses。
        if (steering.get('route_id') is not None and original.get('route_id') != steering['route_id']
                and (original.get('route_id') is not None or len(summary.get('camera_steering_routes') or []) > 1)):
            warn(warnings, 'other_or_unknown_route_pulse_excluded')
            continue
        pulse = dict(original)
        key = pulse.get('key', 'W')
        if key not in ('W', 'S'):
            continue
        if 'key' not in pulse:
            warn(warnings, 'legacy_pulse_has_implicit_W_key')
        # flight.DirectionMotion 的时间来自 monotonic；camera_patrol._consume
        # 仅给 nav.consume_motion 传 offset，报告里的 asdict(sample) 没有转换。
        pulse_domain = pulse.get('time_domain', summary.get('pulses_time_domain', clocks.get('pulses', 'monotonic')))
        source = (f'pulses[{index}].time_domain' if 'time_domain' in pulse else
                  'pulses_time_domain' if 'pulses_time_domain' in summary else
                  'camera_steering.clock_domains.pulses' if 'pulses' in clocks else
                  'flight.DirectionMotion / camera_patrol._consume: raw monotonic')
        raw_domain = pulse_domain
        offset = clocks.get('monotonic_minus_perf_counter')
        if (pulse_domain == 'monotonic' and domain == 'perf_counter' and
                clocks.get('events') == domain and clocks.get('pulses') == pulse_domain and finite_number(offset)):
            # 仅接受该 run 显式保存的同一偏移；不在离线主机重新取时钟。
            for field in ('pressed_at', 'released_at'):
                if finite_number(pulse.get(field)):
                    pulse[field] -= offset
            pulse_domain = domain
            source += ' - camera_steering.clock_domains.monotonic_minus_perf_counter'
        pressed, released = pulse.get('pressed_at'), pulse.get('released_at')
        valid = (finite_number(pressed) and
                 (released is None or finite_number(released) and released >= pressed))
        if pulse_domain not in ('perf_counter', 'monotonic') or pulse_domain != domain:
            warn(warnings, 'pulse_event_time_alignment_unknown')
        if not valid:
            warn(warnings, 'invalid_pulse_interval')
            controls_valid = False
        identity = (pulse_domain, key, pressed) if finite_number(pressed) else None
        if identity is not None:
            previous = starts.get((pulse_domain, key))
            if previous is not None and pressed < previous:
                warn(warnings, 'reversed_pulse_start')
                controls_valid = False
            starts[(pulse_domain, key)] = max(pressed, previous) if previous is not None else pressed
        if pulse.get('event_type') == 'direction_end' and released is not None and identity is not None:
            if identity in releases:
                if releases[identity] == released:
                    warn(warnings, 'duplicate_pulse_release')
                    continue
                warn(warnings, 'conflicting_pulse_release')
                controls_valid = False
            releases[identity] = released
        pulses.append(dict(pulse, key=key, _valid=valid, _domain=pulse_domain, _raw_domain=raw_domain, _source=source))
    return dict(events=events, positions=positions, pulses=pulses, domain=domain,
                controls_valid=controls_valid, warnings=warnings)


def aligned(evidence):
    return (evidence['controls_valid'] and
            all(p['_valid'] and p['_domain'] == evidence['domain'] for p in evidence['pulses']))


def wrapped(angle):
    return (angle+180.) % 360.-180.


def fit_speed(points):
    if (len(points) < 2 or not all(all(finite_number(v) for v in p) for p in points)
            or any(b[0] <= a[0] for a, b in zip(points, points[1:]))):
        return None
    times = [p[0] for p in points]
    mean = statistics.mean(times)
    denom = sum((t-mean)**2 for t in times)
    if denom <= 1e-9:
        return None
    vx = sum((t-mean)*p[1] for t, p in zip(times, points))/denom
    vy = sum((t-mean)*p[2] for t, p in zip(times, points))/denom
    return math.hypot(vx, vy)


def panel_value(summary):
    hud = [s['speed'] for s in summary.get('hud_samples', []) if isinstance(s.get('speed'), (int, float))]
    if hud:
        return float(statistics.median(hud))
    value = (summary.get('speed_source') or {}).get('value')
    return float(value) if isinstance(value, (int, float)) else None


def steady_speed_windows(summary, *, settle=1.2, min_span=2., min_points=6):
    """同域实际 W 窗内的可信独立采集点；不排序修复坏时序。"""
    evidence = timing_evidence(summary)
    if not aligned(evidence):
        return []
    events, pulses = evidence['events'], evidence['pulses']
    forward = [e for e in events if e.get('event') in STRAIGHT_START_EVENTS]
    owners = {}
    for p in pulses:
        if p['key'] == 'W':
            owner = owners.setdefault(p['pressed_at'], dict(start=p['pressed_at'], end=None, epoch=p.get('epoch')))
            if p.get('released_at') is not None:
                owner['end'] = p['released_at']
    starts, used = [], set()
    for event in forward:
        # 先找实际覆盖该启动事件的 W；正向派发偏差只接受明确相同 epoch。
        matches = [owner for owner in owners.values()
                   if owner['start'] <= event['at'] and (owner['end'] is None or event['at'] < owner['end'])]
        if not matches and event.get('epoch') is not None:
            matches = [owner for owner in owners.values() if owner['epoch'] == event['epoch']]
        if len(matches) == 1 and matches[0]['start'] not in used:
            start = matches[0]['start']
            starts.append((start, event))
            used.add(start)
        elif not owners:
            starts.append((event['at'], event))
        else:
            warn(evidence['warnings'], 'forward_start_owner_unknown_or_repeated')
    starts += [(e['at'], None) for e in events if e.get('event') == 'yaw_committed' and e.get('moving')]
    pulse_cuts = [p['released_at'] for p in pulses if p.get('released_at') is not None]
    pulse_cuts += [p['pressed_at'] for p in pulses]
    rows = []
    for start, own_forward in starts:
        cuts = pulse_cuts + [e['at'] for e in events if e is not own_forward and e.get('event') in SEGMENT_CUTS]
        end = min((c for c in cuts if c > start), default=None)
        if end is None:
            continue
        window = [(p['at'], p['x'], p['y']) for p in evidence['positions']
                  if p.get('tier') == 'trusted' and start+settle <= p['at'] <= end-.05]
        if len(window) < max(2, min_points) or window[-1][0]-window[0][0] < min_span:
            continue
        speed = fit_speed(window)
        if speed is not None:
            rows.append(dict(start=start, span=window[-1][0]-window[0][0], points=len(window), speed_world=speed,
                             scope='trusted_capture_speed', time_domain=evidence['domain'],
                             warnings=list(evidence['warnings'])))
    return rows


def measured_interval(positions, start, end, *, threshold):
    """只统计闭区间内的独立采集；不跨边界插值或借用窗外点。"""
    window = [p for p in positions if start <= p['at'] <= end]
    distance, moving_until = None, None
    if len(window) >= 2:
        distance = 0.
        for a, b in zip(window, window[1:]):
            step = math.hypot(b['x']-a['x'], b['y']-a['y'])
            distance += step
            if step/(b['at']-a['at']) > threshold:
                moving_until = b['at']
    return dict(start=start, end=end, points=len(window), distance_world=distance,
                moving_until=moving_until,
                observed_span_seconds=window[-1]['at']-window[0]['at'] if len(window) >= 2 else None)


def coast_after_release(summary, *, horizon=7., moving_world_per_second=8.):
    """自然滑行与实际 S 持键分列；截断/最后一次移动均不等于观察到停稳。"""
    evidence = timing_evidence(summary)
    events, pulses = evidence['events'], evidence['pulses']
    rows = []
    for pulse in pulses:
        if pulse.get('event_type') != 'direction_end' or pulse['key'] != 'W' or pulse.get('released_at') is None:
            continue
        pressed, released = pulse.get('pressed_at'), pulse['released_at']
        warnings = list(evidence['warnings'])
        row = dict(hold_seconds=released-pressed if pulse['_valid'] else None,
                   coast_seconds=None, coast_world=None, braked=False, ended_by=None,
                   scope='natural_coast_capture_window', time_domain=evidence['domain'],
                   pulse_time_domain=pulse['_domain'], raw_pulse_time_domain=pulse['_raw_domain'],
                   time_source=pulse['_source'],
                   alignment=('explicit_clock_bridge' if pulse['_raw_domain'] != pulse['_domain'] else
                              'explicit_same_domain') if aligned(evidence) else 'unknown',
                   observed_stop=False, settle_seconds=None, censored=True,
                   censoring=['time_alignment_unknown'], warnings=warnings, brake_intervals=[], brake_requests=[])
        rows.append(row)
        if not aligned(evidence) or pulse.get('release_confirmed') is False:
            if pulse.get('release_confirmed') is False:
                row['censoring'] = ['release_unconfirmed']
            continue
        # min 仅选截止边界，不对原始 capture/pulse 序列排序制造证据。
        boundaries = [(released+horizon, 'horizon')]
        boundaries += [(e['at'], e['event']) for e in events
                       if e.get('event') in (*STOP_MARKS, 'forward_start') and e['at'] >= released]
        boundaries += [(p['pressed_at'], 'next_W_start') for p in pulses
                       if p['key'] == 'W' and p['pressed_at'] >= released and p is not pulse
                       and p['pressed_at'] != pressed]
        overall_end, _ = min(boundaries)
        requests = [dict(at=e['at'], source=e['_source'], interval='unknown') for e in events
                    if e.get('event') == 'stop_brake_tap' and released <= e['at'] <= overall_end]
        brakes = [p for p in pulses if p['key'] == 'S' and p['pressed_at'] <= overall_end
                  and (p.get('released_at') is None or p['released_at'] >= released)]
        boundaries += [(max(released, p['pressed_at']), 'S_start') for p in brakes]
        boundaries += [(r['at'], 'stop_brake_tap') for r in requests]
        cut, reason = min(boundaries)
        measured = measured_interval(evidence['positions'], released, cut, threshold=moving_world_per_second)
        enough = measured['points'] >= 2
        observed_stop = reason == 'turn_stop_settled' and enough
        censoring = [] if observed_stop else [reason, 'stop_not_observed']
        if not enough:
            censoring.append('insufficient_independent_captures')
        if requests:
            warn(warnings, 'brake_request_time_is_not_actual_S_start_or_stop')
        for brake in brakes:
            end = min(brake['released_at'], overall_end) if brake.get('released_at') is not None else overall_end
            segment = measured_interval(evidence['positions'], max(released, brake['pressed_at']), end,
                                        threshold=moving_world_per_second)
            segment.update(scope='S_held_capture_window', time_source=brake['_source'],
                           censored=True, censoring=['S_input_is_not_observed_stop'],
                           release_confirmed=brake.get('release_confirmed', 'unknown'))
            row['brake_intervals'].append(segment)
        row.update(coast_seconds=(measured['moving_until']-released if measured['moving_until'] is not None
                                  else 0. if enough else None),
                   coast_world=measured['distance_world'], braked=bool(brakes or requests),
                   ended_by=None if reason == 'horizon' else reason, start=released, end=cut,
                   points=measured['points'], moving_until=measured['moving_until'],
                   observed_span_seconds=measured['observed_span_seconds'], observed_stop=observed_stop,
                   settle_seconds=cut-released if observed_stop else None,
                   censored=bool(censoring), censoring=censoring, brake_requests=requests)
    return rows


def yaw_turn_samples(summary, *, min_turn=40.):
    """相邻两次直接角色航向之间的累计鼠标像素与实测转角；只作诊断，不自动标定。"""
    steering = summary.get('camera_steering') or {}
    ppd = (summary.get('control_settings') or {}).get('pixels_per_degree')
    base, base_source, pixels, rows = steering.get('initial_heading'), 'tp', 0, []
    for e in steering.get('events') or []:
        kind = e.get('event')
        if kind == 'yaw_committed':
            pixels += e['mouse_dx']
            continue
        if kind == 'heading_confirmed' and e.get('source') in DIRECT_SOURCES:
            heading, source = e.get('measured_heading'), e['source']
        elif kind == 'bigmap_anchor_accepted' and e.get('character_heading') is not None:
            heading, source = e['character_heading'], 'bigmap_arrow'
        else:
            continue
        if not isinstance(heading, (int, float)):
            continue
        if pixels and base is not None and ppd:
            turn = wrapped(heading-base)
            if abs(turn) >= min_turn and abs(pixels/ppd) >= min_turn:
                rows.append(dict(start_source=base_source, end_source=source, pixels=pixels,
                                 measured_turn=turn, predicted_turn=-pixels/ppd, pixels_per_degree=abs(pixels/turn)))
        base, base_source, pixels = heading, source, 0
    return rows


def summaries(paths):
    for root in paths:
        root = Path(root)
        files = [root] if root.is_file() else sorted(root.rglob('short_full_patrol/*/summary.json'))
        for path in files:
            try:
                yield path, json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue


def run_units(summary, override=None):
    """只认报告里的显式字段；缺失才使用声明的旧工具 fallback。"""
    candidates = [('override', override)] if override is not None else []
    steering = summary.get('camera_steering') or {}
    for source, config in (
            ('camera_steering.navigation.effective_config', (steering.get('navigation') or {}).get('effective_config')),
            ('navigation.effective_config', (summary.get('navigation') or {}).get('effective_config')),
            ('calibration_strategy', summary.get('calibration_strategy')),
            ('config', summary.get('config')),
            ('summary', summary)):
        for key in ('units', 'units_per_meter', '米↔单位换算'):
            if isinstance(config, dict) and key in config:
                candidates.append((f'{source}.{key}', config[key]))
    source, value = candidates[0] if candidates else ('fallback:legacy_tool_default', FALLBACK_UNITS)
    if not finite_number(value) or value <= 0:
        raise ValueError(f'{source}: units 必须是有限正数')
    return float(value), source


def report(paths, *, units=None):
    if units is not None:
        run_units({}, units)
    runs = []
    for path, summary in summaries(paths):
        if not (summary.get('camera_steering') or {}).get('events'):
            continue
        effective_units, units_source = run_units(summary, units)
        warnings = timing_evidence(summary)['warnings']
        if units_source.startswith('fallback:'):
            warn(warnings, 'run_units_missing_using_declared_fallback')
        panel = panel_value(summary)
        speeds = steady_speed_windows(summary)
        for row in speeds:
            row['mps_per_panel'] = row['speed_world']/effective_units/panel if panel else None
        runs.append(dict(summary=str(path), status=summary.get('status'), panel=panel, speeds=speeds,
                         coast=coast_after_release(summary), yaw=yaw_turn_samples(summary),
                         units=effective_units, units_source=units_source,
                         scope='camera_steering_only_readonly_diagnostics', warnings=warnings))
    ratios = [r['mps_per_panel'] for run in runs for r in run['speeds'] if r['mps_per_panel']]
    direct = [y['pixels_per_degree'] for run in runs for y in run['yaw']
              if y['start_source'] == y['end_source'] == 'minimap_arrow+W_follow']
    return dict(runs=runs, aggregate=dict(
        speed_windows=len(ratios), mps_per_panel_median=statistics.median(ratios) if ratios else None,
        mps_per_panel_range=[min(ratios), max(ratios)] if ratios else None,
        same_channel_ppd_samples=len(direct), same_channel_ppd_median=statistics.median(direct) if direct else None,
        note='只读诊断，不是安全认证；coast_seconds 为窗内最后观测移动的相对时间，不是 settle_seconds；'
             'braked 仅表示 S 记录/请求；未知值为 null；常数/配置修改需另写回归并由人确认'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('paths', nargs='+')
    parser.add_argument('--units', type=float, default=None, help='显式覆盖每个 run 的单位换算（有限正数）')
    parser.add_argument('--json', type=Path, help='新建完整报告（不能覆盖文件或写入被读取目录）')
    args = parser.parse_args(argv)
    target = None
    if args.json is not None:
        target = args.json.resolve()
        roots = [Path(p).resolve() for p in args.paths]
        if any((p.parent if p.is_file() else p) in (target, *target.parents) for p in roots):
            parser.error('报告不能写进被读取的实测目录')
        if args.json.exists() or args.json.is_symlink() or target.exists():
            parser.error('报告目标已存在，不能覆盖')
    try:
        result = report(args.paths, units=args.units)
        if target is not None:
            # 独占创建也阻止检查之后出现的文件被覆盖。
            payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
            with target.open('x', encoding='utf-8') as stream:
                stream.write(payload)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    json.dump(result['aggregate'], sys.stdout, ensure_ascii=False, indent=2)
    print()
    for run in result['runs']:
        coast = [f"{c['hold_seconds']}s→{c['coast_seconds']}s"
                 f"{'(S记录)' if c['braked'] else ''}{'(censored)' if c['censored'] else ''}"
                 for c in run['coast']]
        print(f"{run['summary']}: units={run['units']} ({run['units_source']}) "
              f"speeds={[round(r['speed_world'], 1) for r in run['speeds']]} coast={coast}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
