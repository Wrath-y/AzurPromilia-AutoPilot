"""离线复核 v35 飞行节点：只读指定夹具，不启动应用、不执行回放。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from html import escape
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'out/recorded-tolerant-35-local-20261123/ready/data'
OUT = ROOT / 'out/flight-nodes-pilot-20261123-review'
ROUTES = 'special_kibo_outputs/patrol_routes.json'
MAP_ID, ROUTE_ID = 'sprout_valley', 'r-efed79f5'
RUN_IDS = ('aed11f8f8b4e47b3a5be6371d7ba765a', '36a43a3f73034a308e38d6b5aecd322a',
           'cbf275135f1848aaa9091d623a93f017')
COLORS = ('#136c7f', '#8e493f', '#66509c')
UNTIL, WINDOW = 20., 3.
OBS_GAP, LEAD_TAG, CROSS_TAG_M = .25, .5, 8.


@dataclass(frozen=True)
class Fix:
    t: float
    xy: tuple[float, float]
    phase: str
    segment: int
    pause_epoch: float
    seq: int


def read_fixture(relative):
    path = DATA / relative
    if not path.resolve().is_relative_to(DATA.resolve()):
        raise ValueError(f'夹具路径越界：{relative}')
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def finite(*values):
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


def same_context(a, b):
    return a.phase == b.phase and a.segment == b.segment


def observed(run_id, route, until):
    relative = f'checkpoints/short_full_patrol/{run_id}/summary.json'
    payload = read_fixture(relative)
    planned, = (row for row in payload['planned_routes'] if row['id'] == ROUTE_ID)
    replay, = (row for row in payload['input_track_runs'] if row['route_id'] == ROUTE_ID)
    start, units = replay['replay_start'], replay['units_per_meter']
    if (payload['map_id'] != MAP_ID or planned['input_track'] != route['input_track']
            or not finite(start, units) or units <= 0 or replay['source_start'] != 0
            or replay['scaled_source_seconds'] != 0
            or replay['current_air_speed'] != route['input_track']['reference_speed']):
        raise ValueError(f'{run_id}: 不是可直接对齐的同源、同速回放')

    chunks, gaps, previous = [], [], None
    for row in payload['trajectory']:
        stamp, x, y = (row.get(k) for k in ('capture_timestamp', 'x', 'y'))
        if (row.get('kind') != 'input_track_fix' or row.get('source') != 'input_track_sift'
                or row.get('capture_role') != 'native_frame' or row.get('observation_version') != 1
                or row.get('capture_clock') != 'perf_counter' or row.get('frame_clock') != 'perf_counter'
                or stamp != row.get('frame_timestamp') or row.get('run_id') != run_id
                or row.get('route_id') != ROUTE_ID or row.get('map_id') != MAP_ID
                or row.get('phase') not in ('air', 'ground') or type(row.get('segment_id')) is not int
                or type(row.get('seq')) is not int or not finite(stamp, x, y, row.get('pause_epoch'))):
            previous = None
            continue
        t = stamp - start
        if not 0 <= t <= until:
            previous = None
            continue
        fix = Fix(t, (x, y), row['phase'], row['segment_id'], row['pause_epoch'], row['seq'])
        reasons = []
        if previous is not None:
            if fix.t <= previous.t or fix.t - previous.t > OBS_GAP:
                reasons.append('capture_time')
            if fix.seq != previous.seq + 1:
                reasons.append('trace_sequence')
            if fix.pause_epoch != previous.pause_epoch or not same_context(fix, previous):
                reasons.append('context')
        elif chunks:
            reasons.append('excluded_trace_row')
        if reasons:
            gaps.append(dict(after_s=round(chunks[-1][-1].t, 3), before_s=round(t, 3), reasons=reasons))
        if previous is None or reasons:
            chunks.append([])
        chunks[-1].append(fix)
        previous = fix
    if not chunks:
        raise ValueError(f'{run_id}: 没有保留的原生观测')

    # 事件时刻与最后观测分开；不为停止事件插补坐标。
    diag = replay['dispatch_diagnostics']
    first_failure = diag.get('first_failure') or {}
    event_t = first_failure.get('finished_at')
    if diag.get('clock') != 'seconds_from_replay_start' or not finite(event_t) or not 0 <= event_t <= until:
        event_t = None
    stop = dict(tag='stop', last_fix_s=round(chunks[-1][-1].t, 3),
                rejection_s=None if event_t is None else round(event_t, 3),
                status=replay['status'], reason=replay.get('reason'))
    return chunks, gaps, stop, units, relative


def node_chunks(nodes, gaps):
    chunks = []
    for node in nodes:
        if not chunks or not same_context(chunks[-1][-1], node) or any(
                lo < node.t and chunks[-1][-1].t < hi for lo, hi in gaps):
            chunks.append([])
        chunks[-1].append(node)
    return chunks


def local_match(fix, chunks, units):
    """仅在覆盖该时刻的同相位连续分段上做有界线段投影。"""
    best = None
    for chunk in chunks:
        if not same_context(fix, chunk[0]) or not chunk[0].t <= fix.t <= chunk[-1].t:
            continue
        for a, b in zip(chunk, chunk[1:]):
            lo, hi = max(a.t, fix.t - WINDOW), min(b.t, fix.t + WINDOW)
            if lo > hi or b.t <= a.t:
                continue
            vx, vy = b.xy[0] - a.xy[0], b.xy[1] - a.xy[1]
            dx, dy = fix.xy[0] - a.xy[0], fix.xy[1] - a.xy[1]
            length = math.hypot(vx, vy)
            dt = b.t - a.t
            u = (dx * vx + dy * vy) / length**2 if length else (fix.t - a.t) / dt
            u = min(max(u, (lo - a.t) / dt), (hi - a.t) / dt)
            ref_t = a.t + dt * u
            lead = ref_t - fix.t
            distance = math.hypot(dx - vx * u, dy - vy * u) / units
            lateral = abs(vx * dy - vy * dx) / (length * units) if length else None
            # 近停驶段的最邻近时刻不适合作为领先证据。
            moving = length / (dt * units) >= 1.
            match = dict(t=fix.t, ref_t=ref_t, distance_m=distance, cross_track_m=lateral,
                         lead_s=lead if moving else None)
            order = (distance, abs(lead), ref_t)
            if best is None or order < best[0]:
                best = order, match
    return best[1] if best else None


def tags(match):
    return [tag for tag, value, threshold in (
        ('lead', match['lead_s'], LEAD_TAG), ('cross-track', match['cross_track_m'], CROSS_TAG_M))
        if value is not None and value >= threshold]


def brief(match):
    return {key: None if value is None else round(value, 3) for key, value in match.items()}


def summarize(chunks, reference, units):
    matches = [(fix, local_match(fix, reference, units)) for chunk in chunks for fix in chunk]
    valid = [(fix, match) for fix, match in matches if match is not None]
    counts = Counter(tag for _, match in valid for tag in tags(match))
    peaks, markers = {}, []
    for tag, field in (('lead', 'lead_s'), ('cross-track', 'cross_track_m')):
        peak = max(((fix, match) for fix, match in valid if tag in tags(match)),
                   key=lambda pair: pair[1][field], default=None)
        peaks[tag] = None if peak is None else brief(peak[1])
        if peak:
            markers.append((tag, *peak))
    distances = [match['distance_m'] for _, match in valid]
    return dict(observed_fixes=len(matches), matched_fixes=len(valid), unmatched_fixes=len(matches)-len(valid),
                median_local_distance_m=round(median(distances), 3) if distances else None,
                max_local_distance_m=round(max(distances), 3) if distances else None,
                tag_counts={key: counts[key] for key in ('lead', 'cross-track')}, tagged_peaks=peaks), markers


def horizontal_forward(track, until):
    return [dict(start_t=row['start'], end_t=min(row['end'], until), phase=row['phase'])
            for row in track['intervals'] if row['key'] == 'W' and row['start'] < until]


def render(report, original, reference, histories, markers):
    def point(xy):
        # X/Y 按同一比例；地图坐标 Y 向下，不引用底图。
        x, y = xy
        return (32 + (444 - (x_max - x_min) * scale) / 2 + (x - x_min) * scale,
                88 + (224 - (y_max - y_min) * scale) / 2 + (y - y_min) * scale)

    def pathline(chunk, color, width, dash=''):
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x, y in (point(p.xy) for p in chunk))
        if len(chunk) == 1:
            x, y = point(chunk[0].xy)
            return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="{color}"/>'
        return (f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" '
                f'stroke-dasharray="{dash}" stroke-linecap="round" stroke-linejoin="round"/>')

    def plot(runs):
        svg = ['<svg viewBox="0 0 510 335" role="img" aria-label="等比例 XY 与同源时间轴">',
               '<rect x="24" y="84" width="462" height="232" rx="6" fill="#f4f6fb"/>']
        for chunk in original:
            svg.append(pathline(chunk, '#8794a9', 1.6))
        for chunk in reference:
            svg.append(pathline(chunk, '#273142', 2.4, '6 4'))
            for node in chunk:
                x, y = point(node.xy)
                size = 4 if node.required else 2.3
                svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{size}" fill="#273142">'
                           f'<title>节点 {node.t:.2f}s{" · 必达" if node.required else ""}</title></circle>')
        for chunk in histories[runs]:
            svg.append(pathline(chunk, COLORS[runs], 2.1))
        for marker, fix, match in markers[runs]:
            x, y = point(fix.xy)
            label = {'stop': 'S', 'lead': 'L', 'cross-track': 'X'}[marker]
            detail = f'{marker}: {fix.t:.3f}s'
            if match is not None:
                detail += (f' · {match["lead_s"]:.3f}s' if marker == 'lead'
                           else f' · {match["cross_track_m"]:.3f}m')
            label_y = {'stop': 12, 'lead': -10, 'cross-track': 21}[marker]
            svg.append(f'<g><title>{detail}</title><circle cx="{x:.2f}" cy="{y:.2f}" r="4" '
                       f'fill="white" stroke="{COLORS[runs]}" stroke-width="2"/>'
                       f'<text x="{x+6:.2f}" y="{y+label_y:.2f}" class="tag">{label}</text></g>')
        svg.append('<text x="30" y="329">等比例 XY · 地图坐标 Y 向下 · 各图同范围</text>')
        tick_x = lambda t: 32 + 444 * t / report['until_s']
        for t in (0, 5, 10, 15, 20):
            x = tick_x(t)
            svg.append(f'<text x="{x:.2f}" y="15" text-anchor="middle">{t}s</text>')
        for y, line in ((25, report['forward_w']), (40, report['actions'])):
            for action in line:
                x, end = tick_x(action['start_t']), tick_x(min(report['until_s'], action['end_t']))
                ready = y == 25 or action['status'] == 'ready'
                color = '#8ba1b9' if y == 25 else '#3c8161' if ready else '#b97730'
                text = 'W' if y == 25 else f"{action['key']} {action['status']}"
                svg.append(f'<rect x="{x:.2f}" y="{y}" width="{end-x:.2f}" height="8" '
                           f'rx="2" fill="{color}"><title>{escape(text)}</title></rect>')
        for lo, hi in report['source_gaps_s']:
            svg.append(f'<rect x="{tick_x(lo):.2f}" y="22" width="{tick_x(hi)-tick_x(lo):.2f}" height="28" '
                       'fill="#f3c179" opacity=".35"><title>源采样缺口</title></rect>')
        for chunk in histories[runs]:
            x, end = tick_x(chunk[0].t), tick_x(chunk[-1].t)
            svg.append(f'<path d="M{x:.2f} 63 H{end:.2f}" stroke="{COLORS[runs]}" stroke-width="3"/>')
        event_t = report['runs'][runs]['stop']['rejection_s']
        if event_t is not None:
            x = tick_x(event_t)
            svg.append(f'<path d="M{x:.2f} 54 V73" stroke="#273142"><title>历史拒绝 {event_t:.3f}s</title></path>')
        return ''.join(svg) + '</svg>'

    all_points = [p.xy for group in [original, reference, *histories] for chunk in group for p in chunk]
    x_min, y_min = map(min, zip(*all_points))
    x_max, y_max = map(max, zip(*all_points))
    scale = min(444 / max(1., x_max - x_min), 224 / max(1., y_max - y_min))
    cards = []
    for index, row in enumerate(report['runs']):
        stop, counts, peaks = row['stop'], row['tag_counts'], row['tagged_peaks']
        rejected_at = f'{stop["rejection_s"]:.3f}s' if stop['rejection_s'] is not None else '未知'
        lead = f'（峰值 {peaks["lead"]["lead_s"]:.3f}s）' if peaks['lead'] else ''
        cross = f'（峰值 {peaks["cross-track"]["cross_track_m"]:.3f}m）' if peaks['cross-track'] else ''
        cards.append(f'<section><h2 style="color:{COLORS[index]}">{row["run_id"][:6]}</h2>'
                     f'<p>{escape(stop["reason"] or stop["status"])}</p>{plot(index)}'
                     f'<p>历史观测匹配 {row["matched_fixes"]}/{row["observed_fixes"]}，'
                     f'观测断点 {len(row["observation_gaps"])} 处。'
                     f'最后观测 {stop["last_fix_s"]:.3f}s；历史拒绝 {rejected_at}。'
                     f'领先 {counts["lead"]} 点{lead}，横偏 {counts["cross-track"]} 点{cross}。</p></section>')
    actions = ''.join(f'<tr><td>{escape(str(row["source_id"]))}</td><td>{escape(row["key"])}</td>'
                      f'<td>{row["start_t"]:.3f}–{row["end_t"]:.3f}s</td><td>{row["seconds"]:.3f}s</td>'
                      f'<td>{escape(row["status"])}</td></tr>' for row in report['actions'])
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>飞行节点离线复核 · {ROUTE_ID}</title><style>
body{{font:15px/1.5 system-ui,sans-serif;color:#1d2939;background:#edf2f8;margin:0;padding:clamp(16px,4vw,44px)}}
main{{max-width:1550px;margin:auto}} h1{{margin:.1em 0}} h2,p{{margin:.3em 0 .6em}} .cards{{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));margin:18px 0}}
section{{padding:14px;border-radius:10px;background:white}} svg{{display:block;width:100%}} svg text{{font-size:11px;fill:#344054}} svg text.tag{{font-size:13px;font-weight:bold;paint-order:stroke;stroke:white;stroke-width:3px}}
th,td{{text-align:left;padding:.2em .7em .2em 0}} small{{color:#344054}}
</style><main><h1>飞行节点离线复核 · {ROUTE_ID}</h1>
<p><strong>历史重分析，不是 Mock 预测。</strong> 对齐前 {report['until_s']:g}s 回放源时钟；没有另行估计实际起飞时刻。保留的原生小地图定位并不等于真实坐标。</p>
<p>细灰线＝原录制采样；黑色虚线/点＝编译节点线；彩线＝历史观测，观测间隔 &gt; {OBS_GAP:g}s 或身份中断时断开。时间轴自上而下：W、升降输入（绿：ready，橙：不可用）、观测（黑竖线：历史拒绝）。淡橙带＝源采样缺口。</p>
<p>S＝停止前最后定位（不是停止时插值位置）；L＝领先峰值；X＝横偏峰值。只投影到同相位、同分段、覆盖观测时刻的连续参考段，候选时差 ≤ {WINDOW:g}s。源缺口不比较；领先阈值 {LEAD_TAG:g}s，横偏阈值 {CROSS_TAG_M:g}m，均为描述性标签，不是控制结论。</p>
<div class="cards">{''.join(cards)}</div><section><h2>编译的升降输入</h2>
<p>秒数是原始按键时长，不代表高度；图中与 W 的重叠是原时间轴信息，不代表历史上实际收到的按键。</p>
<table><thead><tr><th>来源</th><th>按键</th><th>时间</th><th>时长</th><th>编译状态</th></tr></thead><tbody>{actions}</tbody></table>
<h2>Mock 预测</h2><p>未运行；本报告没有控制器预测、通过判定或实机验证。</p>
<small>详细指标及夹具引用见同目录 report.json。没有复制原始日志或报告。</small></section></main></html>'''


def build():
    # 只导入仓库中的纯编译器，不使用夹具目录作为导入路径。
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    from src.map.flight_nodes import FlightNode, compile_nodes

    route = read_fixture(ROUTES)['maps'][MAP_ID]['routes'][ROUTE_ID]
    plan = compile_nodes(route['input_track'], route['waypoints'], until=UNTIL)
    reference = node_chunks(plan.nodes, plan.gaps)
    original = node_chunks((FlightNode(r['t'], (r['x'], r['y']), r['phase'], r['segment'])
                            for r in route['input_track']['samples'] if r['t'] <= plan.until), plan.gaps)
    report = dict(schema_version=1, analysis_kind='historical_reanalysis', map_id=MAP_ID, route_id=ROUTE_ID,
                  fixture_root=DATA.relative_to(ROOT).as_posix(), route_source=ROUTES, until_s=plan.until,
                  alignment='capture_timestamp (perf_counter) - input_track_runs.replay_start; same-speed source_start=0',
                  matching=dict(window_s=WINDOW, same_phase_segment=True, across_source_gaps=False,
                                observation_gap_s=OBS_GAP, lead_tag_s=LEAD_TAG, cross_track_tag_m=CROSS_TAG_M,
                                lead_definition='projected_source_time - observed_time; omitted below 1 m/s reference speed',
                                lateral_definition='absolute perpendicular distance to matched edge direction; local distance also includes longitudinal residual'),
                  node_count=len(plan.nodes), required_node_count=sum(node.required for node in plan.nodes),
                  forward_start_s=plan.forward_start, source_issues=list(plan.source_issues),
                  source_gaps_s=[[round(lo, 3), round(hi, 3)] for lo, hi in plan.gaps],
                  actions=[asdict(action) for action in plan.actions],
                  forward_w=horizontal_forward(route['input_track'], plan.until), runs=[],
                  mock_predictions=dict(status='not_run', reason='Reporting phase only; no controller executed.'))
    histories, markers = [], []
    for run_id in RUN_IDS:
        chunks, gaps, stop, units, source = observed(run_id, route, plan.until)
        stats, peaks = summarize(chunks, reference, units)
        report['runs'].append(dict(run_id=run_id, source=f'{source}#trajectory', units_per_meter=units,
                                   observation_gaps=gaps, stop=stop, **stats))
        histories.append(chunks)
        # 停止标记只锚定已有定位，事件精确时刻只画在时间轴。
        markers.append([('stop', chunks[-1][-1], None), *peaks])
    return report, render(report, original, reference, histories, markers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if OUT.exists():
        parser.exit(1, f'输出目录已存在；拒绝复用或覆盖：{OUT}\n')
    report, html = build()
    payload = json.dumps(report, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n'
    OUT.mkdir(exist_ok=False)
    for filename, text in (('report.json', payload), ('index.html', html)):
        with (OUT / filename).open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(text)
    print(OUT)


if __name__ == '__main__':
    main()
