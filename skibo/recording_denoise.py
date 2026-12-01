"""录制形状用的局部估计。结果不是定位证据，不能写回 input_track 或送入回放。"""
from bisect import bisect_left, bisect_right
from math import atan2, degrees, dist, hypot
from statistics import median


def _angle(a, b):
    return abs((a-b+180) % 360-180)


def denoise_shape(samples, input_track, *, protected_times=()):
    """同一输入轨时钟的 t/x/y/segment/phase/heading 样本 → 等长、同时间的形状副本。

    只修稳定前进走廊内的一两帧反跳。鼠标不用于推算世界坐标；相反操作、持续
    急转、无航向支撑、跳变或没有多数观测支持局部趋势时保留原形状。
    """
    shape = [dict(p) for p in samples]
    if len(samples) < 9 or input_track.get('turn_source') != 'raw_relative':
        return shape
    # 任一方向键边沿均是屏障；W+侧移/倒退/悬停不能套用前进模型。
    moves = [e for e in input_track['intervals'] if e['key'] in ('W', 'A', 'S', 'D')]
    forward = [e for e in moves if e['key']=='W']
    starts = [e['start'] for e in forward]
    blocked = sorted([*protected_times, *(t for e in moves for t in (e['start'], e['end']))])
    turns = input_track['turns']
    stamps = [e['t'] for e in turns]
    pos, neg = [0], [0]
    for e in turns:
        pos.append(pos[-1]+max(e['dx'], 0)); neg.append(neg[-1]+max(-e['dx'], 0))
    lateral = [e for e in moves if e['key'] != 'W']
    # 同方向物理键的区间已校验为有序且不重叠。
    side = {key: [e for e in lateral if e['key']==key] for key in ('A','S','D')}
    side_starts = {key: [e['start'] for e in rows] for key, rows in side.items()}
    for i in range(4,len(samples)-4):
        rows = samples[i-4:i+5]
        p = rows[4]; a, b = rows[0]['t'], rows[-1]['t']
        k = bisect_right(starts, a)-1
        if (b-a > 2.2 or k < 0 or forward[k]['end'] < b or forward[k]['segment'] != p['segment']
                or p['phase'] not in ('air','ground') or forward[k]['phase'] != p['phase']
                or bisect_left(blocked,a) != bisect_right(blocked,b)
                or any(q['segment']!=p['segment'] or q['phase']!=p['phase'] for q in rows)
                or any(not 0 < v['t']-u['t'] <= .45 for u,v in zip(rows,rows[1:]))):
            continue
        if any(j >= 0 and side[key][j]['end'] >= a for key in side
               for j in [bisect_right(side_starts[key], b)-1]):
            continue
        l, r = bisect_left(stamps,a), bisect_right(stamps,b)
        right, left = pos[r]-pos[l], neg[r]-neg[l]
        if min(right,left) >= 16 or max(right,left) > 340:
            continue
        headings = [q['heading'] for q in rows if q.get('heading') is not None]
        if len(headings) < 3 or any(_angle(h, headings[0]) > 21 for h in headings):
            continue
        # 长基线割线的中位速度比相邻差分更耐一两帧的假反跳；每个候选中心仍
        # 必须由左右实测点支撑，不能用输入或端点直线替代长弯。
        times = [q['t']-p['t'] for q in rows]
        xy = [(q['x'],q['y']) for q in rows]
        pairs = [(j,k) for j in range(6) for k in range(j+3,9)]
        vx,vy = (median((xy[k][d]-xy[j][d])/(times[k]-times[j]) for j,k in pairs) for d in (0,1))
        speed = hypot(vx,vy)
        if speed*(b-a) < 10 or any(_angle(h,degrees(atan2(vy,vx)))>32 for h in headings):
            continue
        offsets = [(x-vx*t,y-vy*t) for t,(x,y) in zip(times,xy)]
        center = tuple(median(v[d] for v in offsets) for d in (0,1))
        residual = [dist(v,center) for v in offsets]
        if max(residual)>19:
            continue
        if median(residual)>5 or min(residual[:4])>3.5 or min(residual[5:])>3.5:
            # 两簇交替，不能把一簇当真值。只有实测轨迹多次越过局部趋势线、
            # 两端仍在同向前进时，才用两侧观测的截尾均值表示形状（不是定位）。
            cross = [(vx*(y-center[1])-vy*(x-center[0]))/speed for x,y in offsets]
            signs = [1 if v>2 else -1 for v in cross if abs(v)>2]
            if (sum(a!=b for a,b in zip(signs,signs[1:]))<2 or max(cross)-min(cross)>22
                    or median(residual)>9):
                continue
            center = tuple(sum(sorted(v[d] for v in offsets)[1:-1])/7 for d in (0,1))
            residual[4] = dist(offsets[4], center)
        # 反跳必须显著超过采样噪声，邻帧必须表现出错位后的恢复。
        if residual[4] < 2.8 or max(residual[2:7]) < 5:
            continue
        before = (p['x']-rows[3]['x']-vx*(-times[3]), p['y']-rows[3]['y']-vy*(-times[3]))
        after = (rows[5]['x']-p['x']-vx*times[5], rows[5]['y']-p['y']-vy*times[5])
        if (before[0]*after[0]+before[1]*after[1] >= -2 and residual[4] < 5):
            continue
        shape[i]['x'],shape[i]['y'] = center
    return shape
