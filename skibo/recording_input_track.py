"""将已确认世界帧间的各路原时钟投影到同一零点，不用形状航点重建动作。"""
from bisect import bisect_right
from collections import defaultdict

from src.map.input_origin import POLICY
from src.map.input_track import MAX_INTERVALS, input_track_replay_issues


def build_track(trace, selected, actions):
    base = selected[0][1]['t']
    segments = {p['segment'] for _, p in selected}
    samples = []
    seg_bounds = {}
    for _, p in selected:
        phase = trace.phase(p['segment'], p['t'])
        rt = p['t'] - base
        seg = p['segment']
        seg_bounds[seg] = (seg_bounds.get(seg, (rt, rt))[0], rt)
        samples.append(dict(t=rt, x=p['x'], y=p['y'], segment=seg,
                            phase={'airborne':'air', 'ground':'ground'}.get(phase, 'unknown'),
                            **({'heading':p['heading']} if p.get('heading') is not None else {})))
    problems = dict.fromkeys(sorted(trace.track_issues))
    for seg in sorted(segments):
        problems.update(dict.fromkeys(sorted(trace.segment_issues.get(seg, ()))))
    # 键状态在组合变化时切片；先合并同一物理键的邻接片，再只按视觉阶段/起飞证据切开。
    spans = defaultdict(list)
    gestures = defaultdict(list)
    for seg in segments:
        for a in actions[seg]:
            if not a['confirmed']:
                problems['部分按键的含义、起点或松开时刻未确认。'] = None
            if a['confirmed'] and a['kind'] in ('takeoff', 'takeoff_tap', 'landing'):
                key = a['keys'][0] if a['kind'] == 'landing' and a.get('keys') else ('Ctrl' if a['kind']=='landing' else 'Space')
                gestures[seg, key].append((a['start'], a['end']))
    for seg, keys, start, end, complete in trace.intervals:
        if seg not in segments:
            continue
        if keys == ('F',):
            # 采集动作挂在航点 gather_seconds 上，不进入飞行输入轨。
            continue
        if not complete:
            problems['按键在有效采样结束时仍按住，不能推测松开时刻。'] = None
        # 冲刺组合内的其他键已有独立观测，不能再生成重复键。
        for key in (('Shift',) if 'Shift' in keys else keys):
            spans[seg, key].append((start, end))
    intervals = []
    for (seg, key), items in sorted(spans.items()):
        merged = []
        for a, b in sorted(items):
            if merged and merged[-1][1] == a:
                merged[-1] = merged[-1][0], b
            else:
                merged.append((a, b))
        phases = trace.phases.get(seg, ())
        flights = gestures.get((seg, key), ())
        cuts = sorted(set([t for t, _ in phases] + [t for span in flights for t in span]))
        starts = [a for a, _ in flights]
        for a, b in merged:
            breaks = [a, *cuts[bisect_right(cuts, a):bisect_right(cuts, b)], b]
            lo_b, hi_b = seg_bounds.get(seg, (0.0, 0.0))
            for left, right in zip(breaks, breaks[1:]):
                if right <= left:
                    continue
                s_rel = max(lo_b, min(hi_b, left - base))
                e_rel = max(lo_b, min(hi_b, right - base))
                if e_rel <= s_rel:
                    continue
                phase = {'airborne':'air', 'ground':'ground'}.get(trace.phase(seg, left), 'unknown')
                j = bisect_right(starts, left)-1
                if j >= 0 and left < flights[j][1]:
                    phase = 'takeoff' if key=='Space' else 'landing'
                if (intervals and intervals[-1]['segment']==seg and intervals[-1]['key']==key and
                        intervals[-1]['phase']==phase and intervals[-1]['end']==s_rel):
                    intervals[-1]['end']=e_rel
                    continue
                if len(intervals) >= MAX_INTERVALS:
                    raise ValueError('输入轨按阶段拆分后超出区间上限，不能截断，请按分段预览。')
                intervals.append(dict(key=key, start=s_rel, end=e_rel, phase=phase, segment=seg))
    intervals.sort(key=lambda a:(a['start'], a['key']))
    for i, a in enumerate(intervals):
        a['id'] = f'k{i+1}'
    turns = []
    for t, dx, dy, seg in trace.raw_turns:
        if seg not in seg_bounds:
            continue
        lo_b, hi_b = seg_bounds[seg]
        rt = t - base
        if lo_b <= rt <= hi_b:
            turns.append(dict(t=rt, dx=dx, dy=dy, segment=seg))
    track = dict(version=1, origin_policy=POLICY, reference_speed=trace.reference_speed, ground_reference_speed=trace.ground_reference_speed,
                 duration=samples[-1]['t'], samples=samples, intervals=intervals, turns=turns,
                 turn_source='raw_relative' if segments & trace.raw_seen else 'unavailable', issues=list(problems))
    track['issues'] = input_track_replay_issues(track)
    return track
