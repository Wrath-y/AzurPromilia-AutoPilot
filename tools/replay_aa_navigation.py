"""只读AA trace的pivot预算/稳定门回放；不导入输入通道，不改写原始证据。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.autopilot.aa_brain import AABrain
from src.autopilot.brain import BrainConfig, Command, PIVOT, Waypoint
from src.autopilot.camera_course import CameraCourseObserver
from src.autopilot.estimator import NavState
from src.autopilot.guidance import GuidanceConfig


def _state(row):
    now, stamp = row['t'], row['stamp']
    arrow = row.get('arrow')
    heading = arrow.get('heading') if arrow and not arrow.get('reason') else None
    return NavState(now, (row['x'], row['y']), (row['vx'], row['vy']), row['sigma'], row['speed'],
        row['camera'], row['camera_sigma'], row['character'], row['character_sigma'],
        row['turn_rate'], row['gain'], row['ppd'], row['holding'], now, False,
        arrow_heading=heading, arrow_captured_at=stamp if heading is not None else None,
        arrow_sigma=arrow.get('sigma_deg') if arrow else None)


def _reconfirm_replay(rows, meta, rejected):
    """只审计原停键窗口；未记录原始位置滤波历史，不伪造重定位成功。"""
    units, speed = meta['units'], meta['speed']
    result = []
    for start in (r for r in rows if r.get('event') == 'aa_pivot_reconfirm_start'):
        end = next((r for r in rows if r.get('event') in ('aa_pivot_reconfirmed', 'aa_pivot_recovery_failed')
                    and r['at'] >= start['at'] and r.get('cursor') == start['cursor']), None)
        if end is None:
            continue
        ticks = [r for r in rows if r.get('type') == 'tick' and start['at'] <= r['t'] <= end['at']]
        if not ticks:
            continue
        brain = AABrain([Waypoint(**w) for w in meta['waypoints']],
            BrainConfig(units=units, cruise_speed=speed), GuidanceConfig(units=units),
            start_cursor=start['cursor'], departure=meta['departure'], now=start['at'])
        brain.phase = PIVOT
        brain._alignment_deadline = start['at']
        brain._alignment_origin = (ticks[0]['x'], ticks[0]['y'])
        brain._alignment_budget(start['at'], _state(ticks[0]), Command())
        fixes, seen, reasons = [], set(), {}
        prior_samples = []
        for row in ticks[1:]:
            fix = row.get('fix')
            if fix and fix['captured_at'] not in seen:
                seen.add(fix['captured_at'])
                key = fix.get('reason') or ('accepted' if fix['accepted'] else 'rejected')
                reasons[key] = reasons.get(key, 0)+1
                if fix['accepted'] and fix['backend'] == 'sift' and fix['captured_at'] not in rejected:
                    fixes.append(dict(source='sift', captured_at=fix['captured_at'],
                                      position=fix['position'], sigma=max(units, fix['sigma'])))
            recovery = brain._reconfirm
            if recovery is not None:
                prior_samples.append(dict(at=row['t'], frozen_origin=recovery['origin'],
                    moving_estimate=[row['x'], row['y']]))
            brain._recovery_tick(row['t'], _state(row), fixes)
            if brain._reconfirm is None or brain.phase == 'failed':
                break
        failure = next((e for e in reversed(brain.events) if e['event'] == 'aa_pivot_recovery_failed'), None)
        success = next((e for e in brain.events if e['event'] == 'aa_pivot_reconfirmed'), None)
        result.append(dict(cursor=start['cursor'], start=start['at'], end=end['at'],
            original_outcome=end['event'], elapsed_s=end['at']-start['at'],
            replay_outcome='reconfirmed' if success else 'failed' if failure else 'pending',
            failure=failure, evidence=success['evidence'] if success else None,
            gate_events=[e for e in brain.events if e['event'] == 'aa_pivot_reconfirm_gate'],
            recorded_fix_reasons=reasons, frozen_prior_samples=prior_samples[-3:],
            boundary='仅原trace测量/门审计；冻结prior未重跑SIFT，不能恢复缺失定位或证明新策略实机成功'))
    return result


def replay(path):
    path = Path(path)
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError('trace超过32MiB只读预算')
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]
    meta = next(r for r in rows if r.get('type') == 'meta')
    starts = [r for r in rows if r.get('event') == 'pivot_start']
    rejected = {r['at'] for r in rows if r.get('event') == 'fix_rejected'}
    yaws = [r for r in rows if r.get('event') == 'yaw_dispatched']
    units, speed = meta['units'], meta['speed']
    pivots = []
    for start in starts:
        end = next((r for r in rows if r.get('event') in ('pivot_end', 'aa_pivot_unconfirmed')
                    and r['at'] >= start['at'] and r.get('cursor') == start['cursor']), None)
        if end is None:
            continue
        ticks = [r for r in rows if r.get('type') == 'tick' and start['at'] <= r['t'] <= end['at']]
        if not ticks:
            continue
        observer = CameraCourseObserver(units, speed)
        observer.reset(start['at'], holding=True)
        opportunities = []
        brain = AABrain([Waypoint(**w) for w in meta['waypoints']],
                        BrainConfig(units=units, cruise_speed=speed), GuidanceConfig(units=units),
                        start_cursor=start['cursor'], departure=meta['departure'], now=start['at'])
        brain.phase = PIVOT
        release = None
        for row in ticks:
            now, stamp = row['t'], row['stamp']
            arrow, fix = row.get('arrow'), row.get('fix')
            heading = arrow.get('heading') if arrow and not arrow.get('reason') else None
            if heading is not None:
                observer.arrow(stamp, heading, arrow['sigma_deg'])
            if (fix and fix.get('accepted') and fix.get('backend') == 'sift'
                    and fix['captured_at'] not in rejected):
                observer.fix(fix['captured_at'], fix['position'], max(units, fix['sigma']))
            # trace仅含已执行yaw；记录完成事件才能精确还原采样前/后关系。
            for event in yaws:
                if observer.last_mouse < event['at'] <= now and event['at'] >= start['at']:
                    observer.on_mouse(event['pixels'], row['ppd'], event['at'])
            candidate = observer.candidate(now, row['camera'])
            if candidate is not None:
                opportunities.append(dict(at=now, evidence=candidate))
            st = NavState(now, (row['x'], row['y']), (row['vx'], row['vy']), row['sigma'], row['speed'],
                row['camera'], row['camera_sigma'], row['character'], row['character_sigma'],
                row['turn_rate'], row['gain'], row['ppd'], row['holding'], now, False,
                max(0., now-start['at']), arrow_heading=heading,
                arrow_captured_at=stamp if heading is not None else None,
                arrow_sigma=arrow.get('sigma_deg') if arrow else None)
            cmd = brain.tick(now, st, [])
            if brain._reconfirm is not None:
                release = dict(at=now, hold=cmd.hold, yaw=cmd.yaw_pixels, brake=cmd.brake,
                               request=cmd.request, recovery_deadline=brain._recovery_deadline,
                               reconfirm_deadline=brain._reconfirm['deadline'])
                break
        pivots.append(dict(start=start['at'], end=end['at'], seconds=end['at']-start['at'],
            cursor=start['cursor'], original_outcome=end['event'], original_distance_m=end.get('distance_m'),
            original_gap=end.get('gap'), independent_gate_opportunities=len(opportunities),
            first_opportunity=opportunities[0] if opportunities else None, new_budget_command=release,
            post_release_recovery='not_observed_in_original_trace' if release else 'not_triggered'))
    return dict(trace=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(), pivots=pivots,
        reconfirms=_reconfirm_replay(rows, meta, rejected),
        scope='只读记录值的策略回放；未运行游戏、未重放输入、未证明镜头真值或新策略实机成功',
        observer_scope='按原始accepted SIFT排除已记录fusion拒绝；trace缺完整fusion/hold历史，候选仅为门资格审计',
        source_unchanged=hashlib.sha256(path.read_bytes()).hexdigest() == hashlib.sha256(raw).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.trace), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
