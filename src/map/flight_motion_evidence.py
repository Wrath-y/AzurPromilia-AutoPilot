"""历史二维位移的描述性窗口；不是镜头、速度指令或高度证据。"""
from bisect import bisect_left
from dataclasses import dataclass
import math
from statistics import median

from src.autopilot.geometry import angle_diff, bearing

WINDOW = .60
STEP = .20
MAX_OFFSET_M = 3.


@dataclass(frozen=True)
class Point:
    t: float
    xy: tuple[float, float]
    segment: int
    phase: str


def source_chunks(samples, max_gap=.30):
    chunks = []
    for row in samples:
        p = Point(row['t'], (row['x'], row['y']), row['segment'], row['phase'])
        if (not chunks or (p.segment, p.phase) != (chunks[-1][-1].segment, chunks[-1][-1].phase)
                or not 0 < p.t-chunks[-1][-1].t <= max_gap):
            chunks.append([])
        chunks[-1].append(p)
    return chunks


def _interpolate(chunk, times, t):
    i = bisect_left(times, t)
    if i < len(times) and abs(times[i]-t) <= 1e-9:
        return chunk[i].xy
    if i and abs(times[i-1]-t) <= 1e-9:
        return chunk[i-1].xy
    if not 0 < i < len(times):
        return None
    a, b = chunk[i-1], chunk[i]
    f = (t-a.t)/(b.t-a.t)
    return tuple(x+f*(y-x) for x,y in zip(a.xy,b.xy))


def measure(chunks, units, *, start, end, accept=None, max_gap=.30):
    """同一空中连续块内的固定时窗；半窗位移给出航迹方向变化代理。"""
    if not math.isfinite(units) or units <= 0:
        raise ValueError('地图换算单位无效。')
    rows, rejected = [], 0
    for chunk in chunks:
        if len(chunk) < 3 or chunk[0].phase != 'air':
            continue
        times = [p.t for p in chunk]
        if (any(not all(math.isfinite(v) for v in (p.t, *p.xy)) for p in chunk)
                or any(not 0 < b.t-a.t <= max_gap+1e-9 or (a.phase,a.segment) != (b.phase,b.segment)
                       for a,b in zip(chunk, chunk[1:]))):
            continue
        first = math.ceil((max(start,times[0])+WINDOW/2-1e-9)/STEP)
        last = math.floor((min(end,times[-1])-WINDOW/2+1e-9)/STEP)
        for tick in range(first, last+1):
            t = tick*STEP
            a, b = t-WINDOW/2, t+WINDOW/2
            inside = [p for p in chunk if a <= p.t <= b]
            if len(inside) < 3:
                continue
            # 插值的两个侧点也须通过身份/局部偏移审查。
            left, right = bisect_left(times, a), bisect_left(times, b)
            support = chunk[left if left < len(times) and abs(times[left]-a) <= 1e-9 else max(0,left-1):right+1]
            if accept is not None and not all(accept(p) for p in support):
                rejected += 1
                continue
            x, y, z = (_interpolate(chunk, times, s) for s in (a,t,b))
            if None in (x,y,z):
                continue
            before = tuple(v-u for u,v in zip(x,y))
            after = tuple(v-u for u,v in zip(y,z))
            speed = math.dist(x,z)/(WINDOW*units)
            course_rate = None
            if min(math.hypot(*before),math.hypot(*after)) >= .5*units:
                course_rate = abs(angle_diff(bearing(*after),bearing(*before)))/(WINDOW/2)
            rows.append(dict(t=t, start=a, end=b, speed=speed, course_rate=course_rate))
    return rows, rejected


def summarize(rows, start, end):
    selected = [r for r in rows if start <= r['t'] < end]
    coverage = []
    for row in sorted(selected, key=lambda r:r['start']):
        a, b = max(start,row['start']), min(end,row['end'])
        if coverage and a <= coverage[-1][1]:
            coverage[-1][1] = max(b,coverage[-1][1])
        elif a < b:
            coverage.append([a,b])
    speed = [r['speed'] for r in selected]
    course = [r['course_rate'] for r in selected if r['course_rate'] is not None]
    covered = sum(b-a for a,b in coverage)
    return dict(status='supported' if len(speed) >= 3 and covered >= .70*(end-start) else 'insufficient',
                windows=len(speed), course_windows=len(course), covered_s=covered,
                speed_range_m_s=[min(speed),max(speed)] if speed else None, median_m_s=median(speed) if speed else None,
                course_rate_range_deg_s=[min(course),max(course)] if len(course) >= 3 else None)
