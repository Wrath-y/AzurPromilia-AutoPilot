"""已保存录制的只读工作台投影。只返回形状，不构造、修复或确认任何输入轨。"""
from bisect import bisect_left, bisect_right
from heapq import heappop, heappush
from math import dist

from skibo.recording_denoise import denoise_shape
from skibo.recording_trace import _geometry
from src.map.input_origin import track_origin
from src.map.patrol_routes import validate_route


def _xy(p):
    return p['x'], p['y']


def _default_positions(samples):
    """重现默认 50% 形状用于归属判断；不猜测其他参数下保存的坐标。"""
    result = {}
    lo = 0
    while lo < len(samples):
        hi = lo+1
        while hi<len(samples) and samples[hi]['segment']==samples[lo]['segment']:
            hi += 1
        chunk = samples[lo:hi]
        pins = {0,len(chunk)-1, *(j for j in range(1,len(chunk)) if chunk[j]['phase']!=chunk[j-1]['phase'])}
        try:
            _, xy = _geometry(list(map(_xy,chunk)), pins, 50)
            result.update((p['t'],v) for p,v in zip(chunk,xy))
        except ValueError:
            pass  # 不能重现的点不解锁。
        lo = hi
    return result


def saved_shape_preview(route, low, high, wanted, tolerance):
    checked = validate_route(route)
    if not checked.recorded_path or not checked.input_track:
        raise ValueError('仅支持有原始采样的录制路线。')
    pts, track = route['waypoints'], checked.input_track
    if not (type(low) is type(high) is type(wanted) is int and 0<=low<high<len(pts) and 2<=wanted<=2048
            and type(tolerance) in (float,int) and 0<=tolerance<=8):
        raise ValueError('区间、目标点数或最大抽稀偏差无效。')
    samples = track['samples']; times = [p['t'] for p in samples]
    index = {t:i for i,t in enumerate(times)}
    points = [p.copy() for p in pts]
    locks = {}
    def pin(i,reason):
        if low<=i<=high:
            locks.setdefault(i,reason)
    pin(low,'区间起点'); pin(high,'区间终点')
    legacy = _default_positions(samples)
    authored = set()
    # 先按不依赖草稿状态的几何辨认自动值；不把不明来源的坐标拉回旧样本。
    origin = track_origin(track)
    cut = origin.source_start if origin is not None else None
    start = origin.index if origin is not None else 0
    canonical = [*samples[:start], *denoise_shape(samples[start:],track)]
    current = _default_positions(canonical[start:]) if 'origin_policy' in track else {}
    for i,p in enumerate(pts):
        t = p.get('track_t')
        if t not in index or p.get('departure_ref') or p.get('name') or p.get('must_reach') or any(
                p.get(k) for k in ('landing_seconds','altitude_seconds','altitude_mode','sprint_intervals')):
            authored.add(i);pin(i,'目录、命名、动作或保护点')
        elif all(v is None or dist(_xy(p),v)>1e-7 for v in (
                _xy(samples[index[t]]),_xy(canonical[index[t]]),legacy.get(t),current.get(t))):
            authored.add(i);pin(i,'已编辑或未知来源坐标')
        if i and (p.get('recording_gap_before') or p.get('ground_arrival',False)!=pts[i-1].get('ground_arrival',False)):
            authored.update((i-1,i));pin(i-1,'阶段边界');pin(i,'阶段边界')
    # 只在包含飞行首点的区间内处理抖动准备帧；目录仍原样保留，不算飞行线段。
    timed = [(p['track_t'],i) for i,p in enumerate(pts) if p.get('track_t') in index]
    if timed and cut is not None and low<=timed[0][1]<=high and any(t>=cut and i<=high for t,i in timed):
        pre = [(t,i) for t,i in timed if t<cut]
        if pre and all(i not in authored and (i not in locks or i==low) for _,i in pre):
            # 复用最后的准备点身份，引用稳定簇真实首帧；不把时间整体减去 cut。
            _, last = pre[-1]
            for _,i in pre[:-1]: points[i]=None
            if any(t==cut for t,_ in timed): points[last]=None
            else:
                points[last].update(x=origin.x,y=origin.y,track_t=cut)
                pin(last,'稳定实测起点')
    slots = [(p['track_t'],i) for i,p in enumerate(points) if p and low<=i<=high and p.get('track_t') in index]
    sts = [t for t,_ in slots]
    def bracket(t,reason):
        if sts and sts[0]<=t<=sts[-1]:
            k=bisect_left(sts,t);pin(slots[k][1],reason)
            if k and sts[k]!=t: pin(slots[k-1][1],reason)
    if slots:
        pin(slots[0][1],'区间首个实测点');pin(slots[-1][1],'区间末个实测点')
    for a,b in zip(samples,samples[1:]):
        if a['segment']!=b['segment'] or a['phase']!=b['phase'] or b['t']-a['t']>1.25:
            bracket(a['t'],'实测边界');bracket(b['t'],'实测边界')
    moves = [e for e in track['intervals'] if e['key'] in ('W','A','S','D')]
    # 同时按键的升降不插无意义形状点；悬停、起落及方向键切换不能换段。
    move_index = {}
    for e in moves:
        starts,ends=move_index.setdefault((e['segment'],e['key']),([],[]))
        starts.append(e['start']);ends.append(e['end'])
    def during_move(e):
        for key in ('W','A','S','D'):
            starts,ends=move_index.get((e['segment'],key),((),()))
            k=bisect_right(starts,e['start'])-1
            if k>=0 and ends[k]>=e['end']: return True
        return False
    for e in track['intervals']:
        if e['key']=='Shift': continue
        if e['key'] in ('Space','Ctrl') and e['phase']=='air' and during_move(e): continue
        for k in ('start','end'): bracket(e[k],'悬停、起降或方向切换')
    protected = [p['track_t'] for i,p in enumerate(points) if i in locks and p and 'track_t' in p]
    shape = denoise_shape(samples,track,protected_times=protected)
    for (ta,a),(tb,b) in zip(slots,slots[1:]):
        # 强噪声、紧凑真弯、转向来回或方向不明：不把不可信的反跳简单删成直线。
        # 给定持续前进模型已经修复的小毛刺无需再锁；留下的大幅反向残差两端都保留。
        u,v = _xy(points[a]),_xy(points[b]); dx,dy=v[0]-u[0],v[1]-u[1]; length=dist(u,v)
        coords = [_xy(p) for p in shape[index[ta]:index[tb]+1]]
        if any(((y[0]-x[0])*dx+(y[1]-x[1])*dy < -12*length or (length<2 and dist(x,y)>12))
               for x,y in zip(coords,coords[1:])):
            pin(a,'大幅反跳待复核');pin(b,'大幅反跳待复核')
    moved = set()
    for t,i in slots:
        j=index[t]
        # 仅处理确实检测到反跳的邻域；相邻旧平滑点可能沾有该齿，不能全线重置。
        if i not in locks and any(_xy(shape[k])!=_xy(samples[k]) for k in range(max(0,j-1),min(len(times),j+2))):
            points[i].update(x=shape[j]['x'],y=shape[j]['y'])
        if points[i]!=pts[i]: moved.add(i)
    for (_,a),(_,b),(_,c) in zip(slots,slots[1:],slots[2:]):
        u,v,w=map(lambda i:_xy(points[i]),(a,b,c))
        if sum((v[k]-u[k])*(w[k]-v[k]) for k in (0,1)) < .75*dist(u,v)*dist(v,w):
            pin(b,'保留转角或折返')
    # 在固定点之间以同时间实测形状限制抽稀误差，不让远端弯折因目标点数而拉直。
    keep = {i for i in locks if points[i] is not None}; queue=[]
    def enqueue(a,b):
        if b<=a+1: return
        candidates=[i for i in range(a+1,b) if points[i] is not None]
        if not candidates: return
        p,q=points[a],points[b]; t0,t1=p.get('track_t'),q.get('track_t')
        if t0 is None or t1 is None: keep.update(candidates);return
        def error(t,xy):
            f=(t-t0)/(t1-t0)
            return dist(xy,(p['x']+f*(q['x']-p['x']),p['y']+f*(q['y']-p['y'])))
        err,t=max([(error(points[i]['track_t'],_xy(points[i])),points[i]['track_t']) for i in candidates]+
                  [(error(times[k],_xy(shape[k])),times[k]) for k in range(index[t0]+1,index[t1])])
        split=min(candidates,key=lambda i:abs(points[i]['track_t']-t)) if err>1e-8 else candidates[len(candidates)//2]
        heappush(queue,(-err,a,b,split))
    bounds=sorted(keep)
    for a,b in zip(bounds,bounds[1:]): enqueue(a,b)
    while queue:
        neg,a,b,i=heappop(queue)
        if len(keep)>=wanted and -neg<=tolerance: break
        keep.add(i);enqueue(a,i);enqueue(i,b)
    result=[p for i,p in enumerate(points) if p and (i<low or i>high or i in keep)]
    from src.map.recorded_route_edit import FeedbackLeg, departure_geometry
    timed_result = [p for p in result if p.get('track_t') is not None]
    # 几何预览未生成动作投影，只提供首段提示；应用后服务端会用完整派生投影复核。
    preview_legs = (FeedbackLeg(p['track_t'], q['track_t'], _xy(p), _xy(q),
                    samples[index[p['track_t']]]['phase'], samples[index[p['track_t']]]['segment'], False, (),
                    gap=q.get('recording_gap_before', False)) for p, q in zip(timed_result, timed_result[1:]))
    return dict(points=result,locks=sorted(set(locks.values())),removed=len(pts)-len(result),
                moved=len(moved & keep),source_start=cut,departure=departure_geometry(track, preview_legs))
