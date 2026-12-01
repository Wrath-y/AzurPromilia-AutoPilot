"""折返恢复候选的新旧离线对照；动作参数为压力假设，不发游戏输入。"""

import argparse
import hashlib
import json
import math
import sys
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.autopilot import sim  # noqa: E402
from src.autopilot.geometry import angle_diff  # noqa: E402
from src.autopilot.pivot_recovery_candidate import PivotRecoveryBrain, PivotRecoveryConfig  # noqa: E402

FIXTURE = ROOT / 'tests/fixtures/camera_navigation/route_206.json'
STRESS = {'lagged_fast': (.3, .08, .12), 'lagged_medium': (.4, .1, .15),
          'lagged_slow': (.6, .15, .18)}


def stress_functions(tau):
    def turn(truth, profile, now, dt, target):
        if now - truth.hold_since < profile.action_start_delay_s:
            return
        step = angle_diff(target, truth.heading) * (1 - math.exp(-dt / tau[0]))
        truth.heading = (truth.heading + step) % 360
        truth.turn_since_hold += step

    def release(truth, profile):
        if truth.holding:
            truth.heading = (truth.heading + tau[2] * angle_diff(truth.camera + 180, truth.heading)) % 360
            truth.turn_since_hold = 0.
    return turn, release


def deviations(result, route, units):
    points = [(p['x'], p['y']) for p in route]
    values = {}
    for t, x, y, cursor, phase, ex, ey in result.trajectory:
        i = max(1, min(cursor, len(points) - 1))
        legs = [(points[j-1], points[j]) for j in (i-1, i, i+1) if 1 <= j < len(points)]
        d = min(sim.cross_track((x, y), a, b) for a, b in legs) / units
        values[str(i)] = round(max(values.get(str(i), 0.), d), 2)
    return values


def compare(route, units, profile, stress):
    with ExitStack() as stack:
        if stress:
            turn, release = stress_functions(stress)
            stack.enter_context(patch.object(sim, '_turn_character', turn))
            stack.enter_context(patch.object(sim, '_release_character', release))
        before = sim.run_sim(route, profile, units=units)
        with patch.object(sim, 'Brain', PivotRecoveryBrain):
            after = sim.run_sim(route, profile, units=units, brain_cfg=PivotRecoveryConfig(
                units=units, cruise_speed=profile.speed_mps * units, pivot_recovery_enabled=True))
    return dict(before=before.metrics, after=after.metrics,
                identical=before.trajectory == after.trajectory and before.passed == after.passed,
                legs_before=deviations(before, route, units), legs_after=deviations(after, route, units),
                holds=[e for e in after.events if e.get('event') == 'pivot_hold_start'],
                ends=[e for e in after.events if e.get('mode') == 'hold_recovery'])


def routes(trace):
    fixture = json.loads(FIXTURE.read_text(encoding='utf-8'))
    out = [('206', fixture['waypoints'], fixture['units_per_meter'], FIXTURE)]
    if trace:
        with trace.open(encoding='utf-8') as stream:
            meta = json.loads(next(stream))
        entries = [dict(x=p['x'], y=p['y'], radius_m=p['radius']/meta['units'],
                        must_reach=p['must_reach'], altitude_seconds=1 if p['has_action'] else 0,
                        point_id=p['point_id']) for p in meta['waypoints']]
        out.append((str(meta['route_id']), entries, meta['units'], trace))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, help='只读提取 trace 首行航线；不回放其输入')
    parser.add_argument('--suite', choices=('standard', 'stress'), default='standard')
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--json', type=Path, required=True, help='须指定一个不存在的新输出文件')
    args = parser.parse_args()
    if args.seeds < 1 or args.json.exists():
        parser.error('seeds 必须为正数，且输出文件必须不存在')
    rows = []
    sources = ['src/autopilot/brain.py', 'src/autopilot/estimator.py', 'src/autopilot/sim.py',
               'src/autopilot/guidance.py', 'src/autopilot/geometry.py', 'src/autopilot/pivot.py',
               'src/autopilot/pivot_recovery_candidate.py', 'tools/check_pivot_recovery.py']
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources}
    profiles = sim.PROFILES if args.suite == 'standard' else STRESS
    for route_id, route, units, path in routes(args.trace):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for name in profiles:
            stress = STRESS[name] if args.suite == 'stress' else None
            for seed in range(1, args.seeds + 1):
                profile = replace(sim.PROFILES['nominal' if stress else name], seed=seed)
                if stress:
                    profile = replace(profile, action_start_delay_s=stress[1])
                row = dict(route=route_id, profile=name, seed=seed, stress=stress,
                           **compare(route, units, profile, stress))
                rows.append(row)
                print(route_id, name, seed, 'identical', row['identical'],
                      'recoveries', len(row['holds']), 'status', row['after']['status'], flush=True)
    report = dict(suite=args.suite, seeds=args.seeds, source_sha256=hashes, rows=rows,
                  scope='纯离线压力对照；退出码仅表示运行完成，不表示无退化或实机通过')
    with args.json.open('x', encoding='utf-8') as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
