"""两阶段转身新旧离线对照；物理是假设，不是实机验收。"""

import argparse
import hashlib
import json
import math
import sys
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.autopilot import sim  # noqa: E402
from src.autopilot.two_stage_candidate import TwoStageBrain, TwoStageConfig  # noqa: E402
from tools.check_pivot_recovery import FIXTURE, STRESS, deviations, routes, stress_functions  # noqa: E402


def command_recorder(brain_type, records):
    class RecordedBrain(brain_type):
        def tick(self, t, st, fixes):
            before_phase, before_cursor = self.phase, self.cursor
            cmd = super().tick(t, st, fixes)
            records.append(dict(t=t, cursor=before_cursor, next_cursor=self.cursor,
                                phase=before_phase, next_phase=self.phase, hold=cmd.hold,
                                brake=cmd.brake, yaw=cmd.yaw_pixels, request=cmd.request,
                                x=st.position[0], y=st.position[1], camera=st.camera_yaw,
                                arrow=st.arrow_heading, stamp=st.arrow_captured_at))
            return cmd
    return RecordedBrain


def leg_metrics(result, route, units):
    maximum = deviations(result, route, units)
    outgoing = {}
    points = [(p['x'], p['y']) for p in route]
    for _, x, y, cursor, _, _, _ in result.trajectory:
        i = max(1, min(cursor, len(points)-1))
        error = sim.cross_track((x, y), points[i-1], points[i]) / units
        outgoing[str(i)] = max(outgoing.get(str(i), 0.), error)
    return dict(adjacent_max_m=maximum,
                outgoing_max_m={k: round(v, 3) for k, v in outgoing.items()})


def phase_metrics(result, route, units, events, fine_seconds):
    """按进入时 cursor 划分真值阶段，不把相邻折线较近误写为出段已贴线。"""
    points = [(p['x'], p['y']) for p in route]
    phases = []
    entries = [e for e in events if e['event'] == 'two_stage_enter']
    for entry in entries:
        cursor = entry['cursor']
        start = next((e for e in events if e['event'] == 'two_stage_hold_start'
                      and e['cursor'] == cursor and e['at'] >= entry['at']), None)
        end = next((e for e in events if e['event'] == 'two_stage_end'
                    and e['cursor'] == cursor and e['at'] >= entry['at']), None)
        row = dict(cursor=cursor, entered_at=entry['at'], hold=None, fine=None, after=None)
        if start is None or end is None:
            row['reason'] = 'hold_not_started' if start is None else 'missing_end_event'
            phases.append(row)
            continue
        a, b = points[cursor-1], points[cursor]
        relevant = [(r[0], r[1], r[2]) for r in result.trajectory if r[3] == cursor]
        neighboring = [(points[j-1], points[j]) for j in (cursor-1, cursor, cursor+1)
                       if 1 <= j < len(points)]

        def summary(samples):
            if not samples:
                return None
            return dict(samples=len(samples), start_at=samples[0][0], end_at=samples[-1][0],
                        outgoing_max_m=max(sim.cross_track((x, y), a, b) / units for _, x, y in samples),
                        adjacent_max_m=max(min(sim.cross_track((x, y), u, v) for u, v in neighboring) / units
                                           for _, x, y in samples))

        row.update(reason=end['reason'], reached=bool(end['reached']),
                   hold=summary([r for r in relevant if start['at'] <= r[0] <= end['at']]))
        if end['reached']:
            row['fine'] = summary([r for r in relevant if end['at'] < r[0] < end['at'] + fine_seconds])
            row['after'] = summary([r for r in relevant if r[0] >= end['at'] + fine_seconds and r[0] > end['at']])
        else:
            row['after'] = summary([r for r in relevant if r[0] > end['at']])
        phases.append(row)
    return phases


def non_regression(before, after, legs_before, legs_after, target_cursors, *, epsilon=.01):
    """质量差分与绝对门分开；耗时不抵消逐段偏差、跳点或重锚退化。"""
    failures = []
    if before['status'] == 'complete' and after['status'] != 'complete':
        failures.append('completion_regressed')
    for key in ('skipped', 'anchors'):
        if after[key] > before[key]:
            failures.append(key + '_increased')
    if before['ordered'] and not after['ordered']:
        failures.append('order_regressed')
    if after['passed'] < before['passed']:
        failures.append('fewer_passed_records')
    for key in ('straight_p95_m', 'straight_max_m', 'corner_max_m'):
        if after[key] > before[key] + epsilon:
            failures.append(key + '_increased')
    increased = {}
    missing = {}
    for metric in ('adjacent_max_m', 'outgoing_max_m'):
        old, new = legs_before[metric], legs_after[metric]
        increased[metric] = {key: round(value-old[key], 6) for key, value in new.items()
                             if key in old and value > old[key] + epsilon}
        missing[metric] = sorted(set(old)-set(new), key=int)
        if increased[metric]:
            failures.append(metric + '_increased')
        if missing[metric]:
            failures.append(metric + '_missing_legs')
    targets = sorted(set(target_cursors))
    split = None
    if targets:
        first = min(targets)
        split = {metric: dict(target={k: v for k, v in rows.items() if int(k) in targets},
                              following={k: v for k, v in rows.items() if int(k) > first and int(k) not in targets},
                              preceding={k: v for k, v in rows.items() if int(k) < first})
                 for metric, rows in increased.items()}
    return dict(passed=not failures, failures=failures, increased_legs_m=increased,
                missing_legs=missing, target_cursors=targets, split=split,
                intervention='entered' if targets else 'not_triggered',
                elapsed_delta_s=round(after['elapsed_s']-before['elapsed_s'], 3),
                time_is_quality_gate=False, epsilon_m=epsilon)


def config_overrides(args):
    values = {key: getattr(args, key) for key in
              ('fine_seconds', 'fine_yaw_rate_deg_s', 'pivot_hold_min_s', 'pivot_hold_max_s',
               'pivot_hold_travel_m') if getattr(args, key, None) is not None}
    if any(not math.isfinite(v) or v < 0 for v in values.values()):
        raise ValueError('消融参数必须是非负有限数')
    cfg = TwoStageConfig(**values)
    if (cfg.pivot_hold_max_s <= 0 or cfg.pivot_hold_travel_m <= 0
            or cfg.pivot_hold_min_s > cfg.pivot_hold_max_s):
        raise ValueError('保持窗口必须为正且最短时间不能超过最长时间')
    return values


def add_config_arguments(parser):
    parser.add_argument('--fine-seconds', type=float)
    parser.add_argument('--fine-yaw-rate-deg-s', type=float)
    parser.add_argument('--pivot-hold-min-s', type=float)
    parser.add_argument('--pivot-hold-max-s', type=float)
    parser.add_argument('--pivot-hold-travel-m', type=float)


def compare(route, units, profile, stress, gates, *, overrides=None):
    commands = [[], []]
    cfg = TwoStageConfig(units=units, cruise_speed=profile.speed_mps * units, two_stage_enabled=True,
                         **(overrides or {}))
    with ExitStack() as stack:
        if stress:
            turn, release = stress_functions(stress)
            stack.enter_context(patch.object(sim, '_turn_character', turn))
            stack.enter_context(patch.object(sim, '_release_character', release))
        with patch.object(sim, 'Brain', command_recorder(sim.Brain, commands[0])):
            before = sim.run_sim(route, profile, units=units)
        with patch.object(sim, 'Brain', command_recorder(TwoStageBrain, commands[1])):
            after = sim.run_sim(route, profile, units=units, brain_cfg=cfg)
    events = [e for e in after.events if e.get('event', '').startswith('two_stage_')]
    entries = [e for e in events if e['event'] == 'two_stage_enter']
    ends = [e for e in events if e['event'] == 'two_stage_end']
    windows = []
    for entry in entries:
        end = next((e for e in ends if e['cursor'] == entry['cursor'] and e['at'] >= entry['at']), None)
        samples = [r for r in commands[1] if end and entry['at'] < r['t'] <= end['at']]
        fine = [r for r in commands[1] if end and end['reached'] and end['at'] < r['t'] < end['at'] + cfg.fine_seconds
                and r['cursor'] == entry['cursor'] and r['hold']]
        windows.append(dict(cursor=entry['cursor'], hold_ticks=sum(r['hold'] for r in samples),
                            brakes=sum(r['brake'] for r in samples), yaw_during_hold=[r['yaw'] for r in samples if r['hold']],
                            fine_yaw_max_px=max((abs(r['yaw']) for r in fine), default=0)))
    blegs, alegs = leg_metrics(before, route, units), leg_metrics(after, route, units)
    increased = {k: round(v-blegs['adjacent_max_m'].get(k, 0.), 2)
                 for k, v in alegs['adjacent_max_m'].items() if v > blegs['adjacent_max_m'].get(k, 0.) + .01}
    entry_at = entries[0]['at'] if entries else float('inf')
    prefix_equal = ([r for r in commands[0] if r['t'] <= entry_at]
                    == [r for r in commands[1] if r['t'] <= entry_at])
    phases = phase_metrics(after, route, units, events, cfg.fine_seconds)
    quality = non_regression(before.metrics, after.metrics, blegs, alegs, [e['cursor'] for e in entries])
    if any(row['hold'] is None for row in phases):
        quality['failures'].append('intervention_evidence_incomplete')
        quality['passed'] = False
    return dict(before=before.metrics, after=after.metrics, legs_before=blegs, legs_after=alegs,
                identical=before.trajectory == after.trajectory and before.passed == after.passed,
                commands_identical=commands[0] == commands[1], prefix_identical=prefix_equal,
                events=events, windows=windows, increased_legs_m=increased,
                phases=phases, quality=quality,
                config=asdict(cfg),
                gates_before=sim.acceptance(before.metrics, gates, len(route)),
                gates_after=sim.acceptance(after.metrics, gates, len(route)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--suite', choices=('standard', 'stress'), default='standard')
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--json', type=Path, required=True)
    add_config_arguments(parser)
    args = parser.parse_args()
    if args.seeds < 1 or args.json.exists():
        parser.error('seeds 必须为正，输出文件必须不存在')
    try:
        overrides = config_overrides(args)
    except ValueError as exc:
        parser.error(str(exc))
    gates = json.loads(FIXTURE.read_text(encoding='utf-8'))['acceptance']
    sources = ['src/autopilot/brain.py', 'src/autopilot/runner.py', 'src/autopilot/estimator.py',
               'src/autopilot/sim.py', 'src/autopilot/guidance.py', 'src/autopilot/geometry.py',
               'src/autopilot/pivot.py', 'src/autopilot/two_stage_candidate.py',
               'tools/check_pivot_recovery.py', 'tools/check_two_stage_turns.py',
               'tools/check_two_stage_clean.py']
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources}
    rows = []
    profiles = STRESS if args.suite == 'stress' else sim.PROFILES
    for route_id, route, units, path in routes(args.trace):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for name in profiles:
            stress = STRESS[name] if args.suite == 'stress' else None
            for seed in range(1, args.seeds + 1):
                profile = replace(sim.PROFILES['nominal' if stress else name], seed=seed)
                if stress:
                    profile = replace(profile, action_start_delay_s=stress[1])
                row = dict(route=route_id, profile=name, seed=seed,
                           **compare(route, units, profile, stress, gates, overrides=overrides))
                rows.append(row)
                print(route_id, name, seed, 'identical', row['identical'], 'ends',
                      [(e['cursor'], e['reason']) for e in row['events'] if e['event'] == 'two_stage_end'],
                      'regressed_legs', row['increased_legs_m'], flush=True)
    assert all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in hashes.items())
    report = dict(suite=args.suite, seeds=args.seeds, source_sha256=hashes, rows=rows,
                  config=asdict(TwoStageConfig(two_stage_enabled=True, **overrides)), stress=STRESS,
                  quality_passed=all(row['quality']['passed'] for row in rows),
                  quality_failures=sum(not row['quality']['passed'] for row in rows),
                  scope='只读航线、离线模拟；同种子但控制时序改变会影响后续噪声，不是实机验收')
    with args.json.open('x', encoding='utf-8') as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
