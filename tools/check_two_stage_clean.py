"""两阶段转身的去噪对照；只隔离传感器噪声，不改变运动物理或候选参数。"""
import argparse
import hashlib
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.autopilot import sim  # noqa: E402
from tools.check_two_stage_turns import (FIXTURE, STRESS, compare, routes, add_config_arguments,
                                         config_overrides)  # noqa: E402


class NoMeasurementNoise(random.Random):
    def gauss(self, mu, sigma):
        return mu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--json', type=Path, required=True)
    add_config_arguments(parser)
    args = parser.parse_args()
    if args.json.exists():
        parser.error('输出文件必须不存在')
    try:
        overrides = config_overrides(args)
    except ValueError as exc:
        parser.error(str(exc))
    route_id, route, units, path = routes(args.trace)[1]
    gates = json.loads(FIXTURE.read_text(encoding='utf-8'))['acceptance']
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in (
        'src/autopilot/brain.py', 'src/autopilot/sim.py', 'src/autopilot/estimator.py',
        'src/autopilot/geometry.py', 'src/autopilot/guidance.py', 'src/autopilot/pivot.py',
        'src/autopilot/two_stage_candidate.py', 'tools/check_two_stage_turns.py',
        'tools/check_pivot_recovery.py', 'tools/check_two_stage_clean.py')}
    hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = []
    cases = [('fast', sim.PROFILES['fast'], None), ('nominal', sim.PROFILES['nominal'], None)]
    cases += [(name, sim.PROFILES['nominal'], stress) for name, stress in STRESS.items()]
    for name, profile, stress in cases:
        profile = replace(profile, arrow_sigma=0., arrow_bias=0., arrow_dropout=0., arrow_flip=0.,
                          fix_sigma_m=0., fix_white_m=0., fix_dropout=0., fix_outlier=0.,
                          vo_sigma_mps=0., vo_dropout=0., action_start_delay_s=stress[1] if stress else 0.)
        with patch.object(sim.random, 'Random', NoMeasurementNoise):
            row = dict(route=route_id, profile=name, **compare(route, units, profile, stress, gates,
                                                              overrides=overrides))
        rows.append(row)
        print(name, 'target', row['legs_before']['adjacent_max_m']['2'],
              row['legs_after']['adjacent_max_m']['2'], 'ends',
              [e['reason'] for e in row['events'] if e['event'] == 'two_stage_end'], flush=True)
    assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
               for name, digest in hashes.items())
    with args.json.open('x', encoding='utf-8') as output:
        json.dump(dict(rows=rows, source_sha256=hashes, overrides=overrides,
                       quality_passed=all(row['quality']['passed'] for row in rows),
                       quality_failures=sum(not row['quality']['passed'] for row in rows),
                       scope='传感器及锚定噪声归零；仍是离线物理假设，不是实机真值'),
                  output, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
