"""读取本机 v35 航线快照，打印飞行速度模型证据；不写盘。"""
import argparse
import json
import math
from pathlib import Path
import re
import sys
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / 'out/recorded-tolerant-35-local-20261123/selected-routes.json'


def inventory(store, route, map_id, route_id):
    rows = []
    for current, item in store['maps'].items():
        for key, row in item['routes'].items():
            track = row.get('input_track')
            if not isinstance(track, dict):
                continue
            if current == map_id and key == route_id and track == route['input_track']:
                kind = 'original_recording'
            elif current == map_id and track == route['input_track']:
                kind = 'duplicate_source_not_independent'
            else:
                kind = 'unmatched_recording'
            rows.append(dict(map_id=current, route_id=key, kind=kind, reference_speed=track.get('reference_speed')))
    return rows


def spans(chunks, begin, end):
    return sum(max(0., min(c[-1].t,end)-max(c[0].t,begin)) for c in chunks if c and c[0].phase == 'air')


def arrow_spans(source, begin, end):
    return sum(max(0., min(b['t'], end)-max(a['t'], begin)) for a, b in zip(source, source[1:])
               if a['phase'] == b['phase'] == 'air' and a['segment'] == b['segment']
               and 0 < b['t']-a['t'] <= .30
               and all(type(p.get('heading')) in (int, float) and math.isfinite(p['heading']) for p in (a,b)))


def build_report(*, extra_replay_ids=()):
    """只盘点既定本机证据，不将缺失观测替换为模型结果。"""
    from src.map.flight_chain import compile_chain
    from src.map.flight_motion_evidence import MAX_OFFSET_M, STEP, WINDOW, measure, source_chunks, summarize
    from src.map.flight_nodes import compile_nodes
    from src.map.flight_speed_profile import SpeedLimits, assess_speed
    from tools.check_flight_nodes import DATA, MAP_ID, ROUTE_ID, ROUTES, local_match, node_chunks, observed, read_fixture

    route = json.loads(SEED.read_bytes())['maps'][MAP_ID]['routes'][ROUTE_ID]
    recordings = inventory(read_fixture(ROUTES), route, MAP_ID, ROUTE_ID)
    folder = DATA / 'checkpoints/short_full_patrol'
    if any(not re.fullmatch(r'[0-9a-f]{32}', run) for run in extra_replay_ids):
        raise ValueError('补充回放 ID 格式无效。')
    runs = {p.name for p in folder.iterdir() if re.fullmatch(r'[0-9a-f]{32}', p.name)
            and (p/'summary.json').is_file()} if folder.is_dir() else set()
    runs.update(extra_replay_ids)
    plan = compile_nodes(route['input_track'], route['waypoints'], until=20.)
    chain = compile_chain(plan, speed=6., delay=.15, rate=65.)
    limits = SpeedLimits()
    report = assess_speed(chain, limits)
    ranges = {a.source_id: (a.start_t, a.end_t) for a in plan.actions}
    ranges.update(bend_before=(3.1, 4.05), bend_middle=(4.05, 5.66), bend_after=(5.66, 7.2))
    anchors = sorted({t for a in plan.actions for t in (a.start_t, a.end_t)})
    source = source_chunks(route['input_track']['samples'])
    source_rows, _ = measure(source, chain.units, start=plan.forward_start, end=plan.until)
    ref = node_chunks(plan.nodes, plan.gaps)
    history, rows_by_run, rejected_runs = [], [], []
    for run in sorted(runs):
        try:
            chunks, gaps, stop, units, _ = observed(run, route, plan.until)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            rejected_runs.append(dict(run_id=run, kind='unusable_replay', reason=type(exc).__name__))
            continue
        def accept(p):
            match = local_match(p, ref, units)
            return match is not None and match['distance_m'] <= MAX_OFFSET_M
        all_rows, _ = measure(chunks, units, start=plan.forward_start, end=plan.until, max_gap=.25)
        rows, rejected = measure(chunks, units, start=plan.forward_start, end=plan.until, accept=accept, max_gap=.25)
        rows_by_run.append(rows)
        history.append(dict(run_id=run, kind='same_source_same_speed_replay', last_fix_s=stop['last_fix_s'], gaps=len(gaps),
                            raw_xy_coverage_s={k:spans(chunks,*v) for k,v in ranges.items()},
                            visual_heading_coverage_s=None,
                            rejected_local_offset_windows=rejected,
                            windows={k:summarize(rows,*v) for k,v in ranges.items()},
                            raw_windows={k:summarize(all_rows,*v) for k,v in ranges.items()}))
    evidence = []
    for t in anchors:
        source_values = [r['speed'] for r in source_rows if abs(r['t']-t) <= .50]
        historical = [[r['speed'] for r in rows if abs(r['t']-t) <= .50] for rows in rows_by_run]
        medians = [median(values) for values in historical if len(values) >= 2]
        common_lo = max(min(source_values), min(medians)) if source_values and medians else None
        common_hi = min(max(source_values), max(medians)) if source_values and medians else None
        shared = (len(source_values) >= 2 and len(medians) >= 2 and common_lo <= common_hi)
        evidence.append(dict(t=t, source_windows=len(source_values), history_window_counts=list(map(len,historical)),
                             history_run_medians_m_s=medians, shared_range_m_s=[common_lo,common_hi] if shared else None))
    chosen = {a['t']:sum(a['shared_range_m_s'])/2 for a in evidence if a['shared_range_m_s'] is not None}
    candidates = []
    for geometric_speed in (6., 6.25, 6.5):
        try:
            geometry = compile_chain(plan, speed=geometric_speed, delay=.15, rate=65.)
        except ValueError as exc:
            candidates.append(dict(geometry_design_speed_m_s=geometric_speed, status='geometry_rejected', reason=str(exc)))
            continue
        trial = assess_speed(geometry, limits, anchor_speeds=chosen)
        status = ('evidence_insufficient' if len(chosen) != len(anchors) else
                  'model_certificate' if trial['continuous_certificate'] else 'candidate_rejected')
        candidates.append(dict(geometry_design_speed_m_s=geometric_speed, status=status,
                               nominated_shared_anchor_speeds=chosen, fallback_end_speed_m_s=6.,
                               evidence_complete=len(chosen) == len(anchors), result=trial))
    # 仅改变后段指定弯的半径，不把前段短相邻弯推大。
    last_action = plan.actions[-1]
    late_turns = [n.t for n in plan.nodes if 17.5 <= n.t <= last_action.end_t]
    local_trials = []
    for factor in (1.15, 1.4, 1.6):
        radii = dict.fromkeys(late_turns, 6./math.radians(65.)*factor)
        row = dict(radius_scale=factor, radii_m=radii)
        try:
            geometry = compile_chain(plan, speed=6., delay=.15, rate=65., radii_m=radii)
        except ValueError as exc:
            local_trials.append(dict(row, status='geometry_rejected', reason=str(exc)))
            continue
        trial = assess_speed(geometry, limits)
        actions = [{k:v for k,v in a.items() if k != 'profile'} for a in trial['actions']]
        local_trials.append(dict(row, status='diagnostic_only', actions=actions, kinks=trial['kinks'],
                                 continuous_certificate=trial['continuous_certificate'],
                                 mode='fixed_boundary_to_isolate_geometry', evidence_complete=False))
    capture = [dict(source_id=a.source_id, start_s=max(plan.forward_start,a.start_t-.6),
                    end_s=min(plan.until+.6,a.end_t+.6), press_s=a.start_t, release_s=a.end_t,
                    press_xy=next(n.xy for n in plan.nodes if n.t == a.start_t),
                    release_xy=next(n.xy for n in plan.nodes if n.t == a.end_t)) for a in plan.actions]
    report.update(route_id=ROUTE_ID, source_seconds=plan.until, baseline_kind='ideal_constant_speed_from_press_anchor',
                  inventory=dict(recordings=recordings, rejected_replays=rejected_runs,
                                 scope='only_v35_saved_store_and_checkpoint_summaries'),
                  radius_trials=local_trials,
                  passive_capture=dict(panel_speed=route['input_track']['reference_speed'],
                                       same_mount=True, windows=capture,
                                       required=['native_xy', 'independent_minimap_arrow', 'monotonic_frame_time',
                                                 'actual_w_space_edges', 'map_route_and_phase'],
                                       semantics='independent_manual_observation_not_same_source_replay'),
                  scope='offline_evidence_and_model_comparison', altitude_verified=False, game_io=False,
                  motion_evidence=dict(window_s=WINDOW, step_s=STEP, max_local_offset_m=MAX_OFFSET_M,
                                       source={k:summarize(source_rows,*v) for k,v in ranges.items()},
                                       source_xy_coverage_s={k:spans(source,*v) for k,v in ranges.items()},
                                       source_arrow_coverage_s={k:arrow_spans(route['input_track']['samples'],*v)
                                                                for k,v in ranges.items()}, history=history,
                                       anchors=evidence, course_rate_kind='xy_displacement_proxy', actual_camera_yaw=None),
                  candidates=candidates)
    return report


def main():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-id', action='append', default=[], help='补查 v35 checkpoint 内的指定回放 ID')
    args = parser.parse_args()
    print(json.dumps(build_report(extra_replay_ids=args.replay_id), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
