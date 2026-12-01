"""方案 B 闭环仿真：用 206 航线夹具跑多组物理/噪声假设，按夹具验收门打分。

用法：
    .venv\\Scripts\\python.exe -B tools\\autopilot_sim.py                 # 全部档
    .venv\\Scripts\\python.exe -B tools\\autopilot_sim.py --profile slow --seed 3 --json out.json

物理参数是可调假设，不是实机标定；仿真通过不等于实机通过。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.autopilot.sim import PROFILES, acceptance, run_sim  # noqa: E402

FIXTURE = ROOT / "tests/fixtures/camera_navigation/route_206.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", action="append", choices=sorted(PROFILES), help="可多次指定；默认全部")
    parser.add_argument("--seed", type=int, default=None, help="覆盖各档随机种子")
    parser.add_argument("--seeds", type=int, default=1, help="每档连续跑几个种子")
    parser.add_argument("--json", type=Path, default=None, help="把指标写到 JSON 文件")
    args = parser.parse_args(argv)
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    gates = fixture["acceptance"]
    units = float(fixture["units_per_meter"])
    route = fixture["waypoints"]
    rows, failures = [], 0
    for name in args.profile or list(PROFILES):
        for k in range(args.seeds):
            profile = PROFILES[name]
            seed = (args.seed if args.seed is not None else profile.seed) + k
            profile = replace(profile, seed=seed)
            result = run_sim(route, profile, units=units)
            bad = acceptance(result.metrics, gates, len(route))
            failures += bool(bad)
            m = result.metrics
            rows.append(dict(profile=name, seed=seed, ok=not bad, problems=bad, **m))
            print(f"{name:10s} seed={seed:<3d} {'PASS' if not bad else 'FAIL'}  t={m['elapsed_s']:6.1f}s  "
                  f"直段p95={m['straight_p95_m']:5.2f}m  直段max={m['straight_max_m']:5.2f}m  "
                  f"转角max={m['corner_max_m']:5.2f}m  过点={m['passed']:2d}  跳过={m['skipped']}  "
                  f"锚定={m['anchors']}  停={m['stops']:2d}  弧={m['arcs']:2d}  长度比={m['length_ratio']:.2f}"
                  + ("" if not bad else "  ← " + "; ".join(bad)))
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
