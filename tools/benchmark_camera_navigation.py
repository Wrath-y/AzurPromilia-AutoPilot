"""冻结 route206 的离线、真值有序段基准。绝不发送游戏输入或写用户数据。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'tests/fixtures/camera_navigation/route_206.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_fixture():
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


# 小型 pairwise，不做全笛卡尔。holdout 参数不来自控制器运行结果。
PROFILES = {
    'clean27': dict(seed=206, turn_rate=27.5, response='continuous_rate', cadence=.1,
                    frame_age=.08, processing=.04, noise_m=0., drop=0., send=.02, effect=.06,
                    follow_delay=.15, vector_lag=0., truth_offset_m=(0., 0.), truth_heading=340.),
    'slow25_noise': dict(seed=207, turn_rate=25., response='continuous_rate', cadence=.15,
                    frame_age=.18, processing=.10, noise_m=.7, drop=.12, send=.04, effect=.12,
                    follow_delay=.25, vector_lag=.15, truth_offset_m=(1., -1.), truth_heading=332.),
    'restart32': dict(seed=208, turn_rate=32., response='restart_lag', cadence=.1,
                    frame_age=.12, processing=.08, noise_m=.35, drop=.06, send=.03, effect=.08,
                    follow_delay=.20, vector_lag=0., truth_offset_m=(0., 0.), truth_heading=340.),
    'holdout25': dict(seed=1207, turn_rate=25., response='continuous_rate', cadence=.12,
                    frame_age=.20, processing=.12, noise_m=.7, drop=.15, send=.05, effect=.14,
                    follow_delay=.3, vector_lag=.2, truth_offset_m=(-2., 1.), truth_heading=350.),
    'holdout275': dict(seed=1208, turn_rate=27.5, response='restart_lag', cadence=.16,
                    frame_age=.1, processing=.12, noise_m=.7, drop=.08, send=.04, effect=.10,
                    follow_delay=.18, vector_lag=.1, truth_offset_m=(1., 2.), truth_heading=335.),
    'slow_capture500': dict(seed=209, turn_rate=25., response='continuous_rate', cadence=.15,
                    frame_age=.08, processing=.5, noise_m=.7, drop=.12, send=.04, effect=.12,
                    follow_delay=.25, vector_lag=.15, truth_offset_m=(1., -1.), truth_heading=332.),
    'latency700': dict(seed=1210, turn_rate=25., response='continuous_rate', cadence=.15,
                    frame_age=.08, processing=.7, noise_m=.7, drop=.12, send=.04, effect=.12,
                    follow_delay=.25, vector_lag=.15, truth_offset_m=(-1., 1.), truth_heading=348.),
    'stale_safe_stop': dict(seed=1209, turn_rate=32., response='continuous_rate', cadence=.18,
                    frame_age=.82, processing=.08, noise_m=.7, drop=.1, send=.04, effect=.1,
                    follow_delay=.2, vector_lag=.1, truth_offset_m=(0., 0.), truth_heading=340.),
}
SUITES = {'quick': ['clean27'], 'dev': ['clean27', 'slow25_noise', 'restart32', 'slow_capture500'],
          'holdout': ['holdout25', 'holdout275', 'stale_safe_stop', 'latency700']}


def segment_metric(p, a, b, units):
    dx, dy = b['x']-a['x'], b['y']-a['y']
    length = math.hypot(dx, dy)
    if length == 0.:raise ValueError('基准航段不可为零长')
    along = ((p['x']-a['x'])*dx+(p['y']-a['y'])*dy)/length
    cross = ((p['x']-a['x'])*-dy+(p['y']-a['y'])*dx)/length
    outside = max(0., -along, along-length)
    return dict(cross_m=cross/units, along_m=along/units,
                distance_m=math.hypot(cross, outside)/units,
                overshoot_m=max(0., along-length)/units)


def percentile(values, fraction):
    if not values:return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction*len(ordered))-1)]


def evaluate(truth, points, origin, units, passed, events, status, acceptance):
    """仅按独立真实半径顺序推进，绝不在整条航线找最近段掩盖相邻线。"""
    failures = []
    if not truth or any(not math.isfinite(float(row[k])) for row in truth
                        for k in ('t', 'x', 'y', 'vx', 'vy', 'camera', 'role')):
        return dict(pass_normal=False, failures=['nonfinite_or_empty_truth'])
    cursor = 1
    reached = {0: dict(min_range_m=math.dist((truth[0]['x'], truth[0]['y']),
                    (points[0]['x'], points[0]['y']))/units, role='tp_departure_not_arrival')}
    minima = {i: float('inf') for i in range(1, len(points))}
    straight, corners, overshoots = [], [], []
    crossings = {}; previous_side = {}; matched = []
    length = sum(math.dist((a['x'], a['y']), (b['x'], b['y']))/units
                 for a, b in zip(truth, truth[1:]))
    # 参考在run前固定：vertex前后沿程12m为stop corner，只查当前相邻两段；其余为straight。
    for row in truth:
        if cursor >= len(points):
            metric = segment_metric(row, points[-2], points[-1], units)
            overshoots.append(metric['overshoot_m'])
            if metric['distance_m'] > acceptance['corner_stop_radius_m']:
                straight.append(metric['distance_m'])
            else:corners.append(metric['distance_m'])
            matched.append(dict(t=row['t'], cursor=len(points)-1, **metric))
            continue
        goal = points[cursor]
        distance = math.dist((row['x'], row['y']), (goal['x'], goal['y']))/units
        minima[cursor] = min(minima[cursor], distance)
        if distance <= goal.get('radius_m', 12.):
            reached[cursor] = dict(t=row['t'], min_range_m=minima[cursor], radius_m=goal.get('radius_m', 12.))
            cursor += 1
            if cursor >= len(points):continue
            goal = points[cursor]
        a = origin if cursor == 1 else points[cursor-1]
        metric = segment_metric(row, a, goal, units)
        # 固定沿程corner窗，而非以轨迹是否在12m圆内决定类别（那会令corner门恒真）。
        leg_length=math.dist((a['x'],a['y']),(goal['x'],goal['y']))/units
        near_start = abs(metric['along_m']) <= acceptance['corner_stop_radius_m']
        near_end = abs(metric['along_m']-leg_length) <= acceptance['corner_stop_radius_m']
        if near_start or near_end:
            # 只允许相邻已声明原始段；绝不查询路线上的其他平行线。
            distances = [metric['distance_m']]
            if near_start and cursor > 1:
                prior = origin if cursor == 2 else points[cursor-2]
                distances.append(segment_metric(row, prior, a, units)['distance_m'])
            if near_end and cursor+1 < len(points):
                distances.append(segment_metric(row, goal, points[cursor+1], units)['distance_m'])
            corners.append(min(distances))
        else:straight.append(metric['distance_m'])
        overshoots.append(metric['overshoot_m'])
        side = 1 if metric['cross_m'] > .5 else -1 if metric['cross_m'] < -.5 else 0
        if side:
            if previous_side.get(cursor, side) != side:crossings[cursor] = crossings.get(cursor, 0)+1
            previous_side[cursor] = side
        matched.append(dict(t=row['t'], cursor=cursor, **metric))
    # 到点总最小范围仅为诊断；验收使用上面的顺序时间窗，不能以未来回头弥补跳点。
    ranges = [dict(point_id=p['point_id'], cursor=i, ui_1based=i+1,
               global_min_range_m=min(math.dist((r['x'], r['y']), (p['x'], p['y']))/units for r in truth),
               radius_m=p.get('radius_m', 12.), ordered_reach=reached.get(i)) for i, p in enumerate(points)]
    reversals = {}; last_yaw = {}; index = 0
    for event in events:
        if event.get('event') != 'yaw' or abs(event.get('pixels', 0)) < 15.:continue
        while index+1 < len(truth) and truth[index+1]['t'] <= event['at']:index += 1
        # 计划换段按真实记录的runner cursor切分，不因独立到点门卡在漏点而误记换向。
        leg = truth[index].get('cursor', 1)
        sign = 1 if event['pixels'] > 0 else -1
        # 换航段后的第一个yaw重置，不将计划路线换向计为反转。
        if last_yaw.get(leg, sign) != sign:reversals[leg] = reversals.get(leg, 0)+1
        last_yaw[leg] = sign
    route_length = sum(math.dist((a['x'], a['y']), (b['x'], b['y']))/units
                       for a, b in zip([origin, *points[1:-1]], points[1:]))
    duration = truth[-1]['t']-truth[0]['t']
    skipped = [p for p in passed if any(word in p.get('kind', '').lower() for word in ('skip', 'unreachable'))]
    ids = [p['point_id'] for p in passed]
    expected = [p['point_id'] for p in points]
    gates = dict(completed=status == 'complete', ordered_true_arrivals=len(reached) == len(points),
                 zero_skipped=not skipped and ids == expected,
                 straight_p95=bool(straight) and percentile(straight, .95) <= acceptance['straight_p95_m'],
                 straight_max=bool(straight) and max(straight) <= acceptance['straight_max_m'],
                 corner_corridor=not corners or max(corners) <= acceptance['corner_corridor_max_m'],
                 finite_duration=0. < duration <= acceptance['max_duration_seconds'],
                 finite_length=0. < length <= route_length*acceptance['max_length_ratio'],
                 overshoot=not overshoots or max(overshoots) <= acceptance['max_overshoot_m'],
                 crossings=max(crossings.values(), default=0) <= acceptance['max_crossings_per_leg'],
                 yaw_reversals=max(reversals.values(), default=0) <= acceptance['max_unplanned_yaw_reversals_per_leg'])
    failures.extend(k for k, v in gates.items() if not v)
    return dict(pass_normal=all(gates.values()), gates=gates, failures=failures, duration_s=duration,
                length_m=length, reference_length_m=route_length, length_ratio=length/route_length,
                straight_samples=len(straight), straight_p95_m=percentile(straight, .95),
                straight_max_m=max(straight, default=None), corner_max_m=max(corners, default=None),
                overshoot_max_m=max(overshoots, default=None), crossings_by_leg=crossings,
                unplanned_yaw_reversals_by_leg=reversals, point_ranges=ranges,
                matched_reference='independent ordered true-radius progress; no global nearest-route matching')


def active_tracking(truth, points, origin, units):
    """runner真实cursor的跟踪诊断；漏点不能令此指标替代独立到点门。"""
    distances = []; by_leg = {}
    for row in truth:
        cursor = max(1, min(len(points)-1, int(row.get('cursor', 1))))
        a = origin if cursor == 1 else points[cursor-1]
        metric = segment_metric(row, a, points[cursor], units)
        distances.append(metric['distance_m'])
        by_leg.setdefault(cursor, []).append(metric['distance_m'])
    return dict(p95_m=percentile(distances, .95), max_m=max(distances, default=None),
                by_leg={k:dict(p95_m=percentile(v,.95),max_m=max(v)) for k,v in by_leg.items()},
                acceptance_role='diagnostic only; runner may advance before true arrival')


def freeze_references(origin, points, units, speed):
    """仿真前由几何构造统一参考；旧新实现使用同一参考，不读truth。"""
    from dataclasses import asdict
    from src.map.camera_path_control import build_references
    from src.map.geometry import Point
    references = build_references(Point(origin['x'], origin['y']), points, units=units,
        speed_upper=speed*1.15, allow_fillet=True, clearance=lambda p:10000.,
        safe_leg=lambda a,b:True, margin_units=2.*units, role_rate_deg=25., latency_seconds=.35)
    rows = [asdict(reference) for reference in references]
    raw = json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return dict(sha256=hashlib.sha256(raw.encode()).hexdigest(), references=rows,
                generation='before simulation; route + speed_upper=1.15*panel/100 + rate25 + latency.35 + margin2m',
                module_sha256=digest(ROOT/'src/map/camera_path_control.py'))


def reference_tracking(truth, frozen, units):
    """只搜索对应cursor参考内局部进度窗；arc/straight分别报告，不扩大stop门。"""
    distances = {'straight': [], 'corner': []}; progress = {}; prior_time = {}
    references = frozen['references']
    for row in truth:
        cursor = max(1,min(len(references)-1,int(row.get('cursor',1))))
        ref = references[cursor]; samples = ref['samples']
        previous = progress.get(cursor,0.)
        dt = max(0.,row['t']-prior_time.get(cursor,row['t']))
        lower = max(0., previous-2.*units)
        upper = previous+max(25.*units, math.hypot(row['vx'],row['vy'])*dt*2.)
        candidates = []
        for a,b in zip(samples,samples[1:]):
            if b['s']<lower or a['s']>upper:continue
            p,q = a['position'],b['position']; dx,dy=q['x']-p['x'],q['y']-p['y']
            l2=dx*dx+dy*dy
            t=max(0.,min(1.,((row['x']-p['x'])*dx+(row['y']-p['y'])*dy)/max(l2,1e-12)))
            t=max(t,(lower-a['s'])/max(b['s']-a['s'],1e-12),0.)
            t=min(t,(upper-a['s'])/max(b['s']-a['s'],1e-12),1.)
            distance=math.hypot(row['x']-p['x']-t*dx,row['y']-p['y']-t*dy)/units
            candidates.append((distance,a['s']+t*(b['s']-a['s']),
                               'corner' if max(abs(a['curvature']),abs(b['curvature']))>1e-8 else 'straight'))
        if not candidates:continue
        distance,s,kind=min(candidates)
        progress[cursor]=max(previous,s);prior_time[cursor]=row['t'];distances[kind].append(distance)
    return dict(reference_sha256=frozen['sha256'], acceptance_role='predeclared geometric arc diagnostic; stop policy remains independent',
                **{k:dict(samples=len(v),p95_m=percentile(v,.95),max_m=max(v,default=None)) for k,v in distances.items()})


def isolated_legacy(directory):
    """仅在worker新进程内注入旧纯模块；仿真物理始终使用当前同一个实现。"""
    for name in ('camera_navigation', 'camera_patrol'):
        full = 'src.map.'+name
        spec = importlib.util.spec_from_file_location(full, Path(directory)/(name+'.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)


def run_case(profile_name, implementation='current', legacy_dir=None, candidate_dir=None):
    if str(ROOT) not in sys.path:sys.path.insert(0, str(ROOT))
    source_dir=(Path(candidate_dir) if implementation=='candidate' else
                Path(legacy_dir) if implementation=='legacy' else ROOT/'src/map')
    watched={'fixture':FIXTURE,'sim':ROOT/'tools/camera_navigation_benchmark_sim.py',
             'benchmark':Path(__file__).resolve(),'reference':ROOT/'src/map/camera_path_control.py',
             **{name:source_dir/(name+'.py') for name in ('camera_navigation','camera_patrol')}}
    hashes_before={name:digest(path) for name,path in watched.items()}
    if implementation in ('legacy','candidate'):isolated_legacy(source_dir)
    from src.map.camera_patrol import CameraPatrolRunner
    from src.map.geometry import Point
    from src.map.wasd_navigation import Context, Measurement
    from tools.camera_navigation_benchmark_sim import SimClock, SimPhysics, SimTask, SimReader, SimMatcher, HistorySensor
    data = load_fixture(); profile = PROFILES[profile_name]; units = data['units_per_meter']
    points = data['waypoints']; cached = data['initial']['cached_pose']
    frozen = freeze_references(dict(x=cached[0], y=cached[1]), points, units, data['speed_mps']*units)
    clock = SimClock()
    physics = SimPhysics(clock, speed=data['speed_mps']*units, lag=profile['follow_delay'])
    physics.position = Point(cached[0]+profile['truth_offset_m'][0]*units,
                             cached[1]+profile['truth_offset_m'][1]*units)
    physics.camera = physics.character = profile['truth_heading']
    physics.response_model = profile['response']; physics.turn_rate = profile['turn_rate']
    physics.yaw_effect_delay = profile['effect']; physics.vector_lag = profile['vector_lag']
    physics.coast_seconds = 4.8
    task = SimTask(clock, physics, points, budget=data['acceptance']['max_duration_seconds'])
    task._patrol_units = units; task._patrol_active_route_id = '206'
    task._patrol_control_settings = dict(data['control_settings'])
    task.config.update({'镜头弧线过点': True, '停键点按S刹车': True, '终点允许小地图确认': True})
    task._first_report['speed_source'] = dict(source='frozen_panel', value=data['speed_panel'])
    task._camera_speed_prior = lambda panel:panel/100.*units
    task.hud_panel = data['speed_panel']; task.frame_age = profile['frame_age']
    task._flight.yaw_latency = profile['send']
    task._minimap_matcher = SimMatcher(visible=lambda f:not f.dropped, latency=profile['processing'], clock=clock)
    reader = SimReader(visible=lambda f:not f.dropped, clock=clock)
    origin = Measurement(Point(*cached), clock.now, 'cached_origin', task._wasd_context, False,
                         source='tp_observation_cache')
    controller = SimpleNamespace(heading=340., speed=data['speed_mps']*units,
                                 safe_leg=lambda a,b:True, clearance=lambda p:10000.)
    runner = CameraPatrolRunner(task, controller, points, origin, 2.*units,
                                start_counter=0, clock=clock, heading_reader=reader)
    sensor = HistorySensor(task, cadence=profile['cadence'], noise_m=profile['noise_m'],
                           drop_probability=profile['drop'], seed=profile['seed'])
    sensor.cursor = lambda:runner.cursor
    status = 'unknown'; error = None
    try:status = runner.run().get('status', 'unknown')
    except Exception as exc:
        status = 'safe_stop' if exc.__class__.__name__ == 'NavigationError' else 'error'
        error = str(exc)
    finally:task._flight.release_all()
    # 停机尾部也采样：不让最终残速/越界消失；角色与速度不能瞬间抹零。
    clock.sleep(physics.coast_seconds+.1)
    metrics = evaluate(sensor.truth, points, dict(x=cached[0], y=cached[1]), units,
                       runner.passed, task._flight.events, status, data['acceptance'])
    ages=[call['evidence_age'] for call in task._minimap_matcher.calls if 'evidence_age' in call]
    metrics['timing']=dict(observed_evidence_age_p95_s=percentile(ages,.95),
        observed_evidence_age_max_s=max(ages,default=None),
        configured_evidence_age_upper_s=profile['cadence']+profile['frame_age']+profile['processing'],
        configured_capture_to_effect_upper_s=profile['cadence']+profile['frame_age']+profile['processing']+profile['send']+profile['effect'],
        note='evidence age excludes future mouse send/effect; end-to-end latency includes both')
    if (profile['frame_age']+profile['processing'] > data['acceptance']['fresh_evidence_seconds']
            or max(ages,default=0.) > data['acceptance']['fresh_evidence_seconds']+1e-8):
        metrics['pass_normal'] = False
        metrics['failures'].append('outside_normal_evidence_age')
    hashes_after={name:digest(path) for name,path in watched.items()}
    metrics['active_cursor_tracking'] = active_tracking(sensor.truth, points, dict(x=cached[0],y=cached[1]), units)
    metrics['predeclared_reference_tracking'] = reference_tracking(sensor.truth, frozen, units)
    metrics['strict_order_note'] = 'missing one original true-radius arrival keeps independent reference on that leg; subsequent large errors are not ordinary tracking errors'
    return dict(profile=profile_name, parameters=profile, implementation=implementation,
                frozen_reference=frozen, status=status, error=error, metrics=metrics, truth=sensor.truth,
                events=task._flight.events, passed=runner.passed,
                camera_events=runner.camera_report['events'],
                input_hashes=hashes_before, input_hashes_after=hashes_after,
                source_stable_during_worker=hashes_before==hashes_after,
                truth_initial_assumption=dict(x=sensor.truth[0]['x'], y=sensor.truth[0]['y'],
                    heading=profile['truth_heading'], note='explicit simulated assumption; cache is not source ground truth'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=SUITES, default='quick')
    parser.add_argument('--profile', choices=PROFILES)
    parser.add_argument('--implementation', choices=('current', 'legacy', 'candidate', 'both'), default='both')
    parser.add_argument('--legacy-dir', type=Path)
    parser.add_argument('--candidate-dir', type=Path, help='显式候选目录，包含camera_navigation.py/camera_patrol.py；不回写生产模块')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(run_case(args.profile, args.implementation, args.legacy_dir, args.candidate_dir), ensure_ascii=True, allow_nan=False))
        return 0
    if args.implementation in ('legacy','both') and not args.legacy_dir:
        parser.error('legacy/both 必须显式传 --legacy-dir，不从git或用户数据覆盖源文件')
    if args.implementation=='candidate' and not args.candidate_dir:
        parser.error('candidate 必须显式传 --candidate-dir，不能把候选误称当前生产实现')
    output = Path(tempfile.mkdtemp(prefix='skibo-camera-benchmark-'))
    fixture_data = load_fixture()
    (output/'frozen_fixture.json').write_text(json.dumps(fixture_data, ensure_ascii=False, indent=2), encoding='utf-8')
    results = []
    for profile in ([args.profile] if args.profile else SUITES[args.suite]):
        for implementation in (['legacy', 'current'] if args.implementation == 'both' else [args.implementation]):
            command = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', '--profile', profile,
                       '--implementation', implementation]
            if args.legacy_dir:command += ['--legacy-dir', str(args.legacy_dir.resolve())]
            if args.candidate_dir:command += ['--candidate-dir', str(args.candidate_dir.resolve())]
            try:
                process = subprocess.run(command, cwd=output, capture_output=True, text=True, timeout=90)
                if process.returncode:raise RuntimeError(process.stderr[-6000:])
                result = json.loads(process.stdout)
            except (subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
                result = dict(profile=profile, implementation=implementation, status='unknown', error=str(exc),
                              metrics=dict(pass_normal=False, failures=['worker_unknown_or_timeout']))
            filename = profile+'-'+implementation+'.json'
            (output/filename).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            results.append({k:v for k,v in result.items() if k not in ('truth', 'events', 'camera_events', 'frozen_reference')})
            print(json.dumps(dict(profile=profile, implementation=implementation, status=result['status'],
                metrics=result['metrics']), ensure_ascii=True), flush=True)
    summary = dict(suite=args.suite, acceptance=fixture_data['acceptance'], results=results,
                   all_normal_pass=all(r['metrics']['pass_normal'] for r in results),
                   caveat='offline physics engineering evidence only; no live accuracy or flight proof')
    (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (output/'README.txt').write_text('离线仿真，非实机证明。缓存起始位姿非真值。每个worker隔离加载旧/新纯模块，同一当前物理。\n'
        '固定50ms truth t/x/y/vx/vy/camera/role/W_held/cursor；100~180ms历史采集加独立frame age/processing。\n'
        '顺序真实半径推进，起始TP仅列范围不算飞到。预声明stop corner半径12m；straight p95<=5/max<=10。\n'
        '完成并非通过，safe stop/未知/超.75s证据年龄不算正常通过；无轨迹反推宽度。\n'
        '停机后额外采4.9s惯性；yaw反转换段重置，crossing采用0.5m死区。\n', encoding='utf-8')
    hashes = {p.name:digest(p) for p in output.iterdir() if p.is_file()}
    (output/'sha256.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    print('OUTPUT='+str(output), flush=True)
    return 0 if summary['all_normal_pass'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
