import type { InputTrack, RecordedEdit, RecordedEditSpan, RecordedVertical, Route, RouteDocument, TrackInterval, TrackSample, Waypoint, WorldPoint } from './types'

const distance = (a: WorldPoint, b: WorldPoint) => Math.hypot(a.x-b.x, a.y-b.y)
const mix = (a: WorldPoint, b: WorldPoint, k: number) => ({ x: a.x+(b.x-a.x)*k, y: a.y+(b.y-a.y)*k })
export const vertical = (e: TrackInterval) => e.key === 'Space' || e.key === 'Ctrl'
const horizontal = (e: TrackInterval) => ['W','A','S','D'].includes(e.key)
const timeAt = (p: Waypoint) => p.track_t ?? NaN

export function recordedVerticalLocks(track: InputTrack) {
  const firstSpace = track.intervals.find(e => e.key === 'Space')?.id
  const actions = track.intervals.filter(vertical)
  const boundaries = (key: TrackInterval['key'], t: number) => `${key}/${t}`
  const starts = new Set(actions.map(e => boundaries(e.key, e.start)))
  const ends = new Set(actions.map(e => boundaries(e.key, e.end)))
  const locks = new Map<string, string>()
  for (const e of actions) {
    if (e.id === firstSpace) locks.set(e.id, '首个 Space 可能用于起飞，保持原样。')
    else if (ends.has(boundaries(e.key, e.start)) || starts.has(boundaries(e.key, e.end)))
      locks.set(e.id, '与相邻同键段属于同一次长按，不能单独编辑。')
    else if (e.phase !== 'air') locks.set(e.id, '只可编辑独立的空中升降。')
    else if (track.issues.length) locks.set(e.id, '原录制存在证据缺口，不能编辑升降。')
  }
  return locks
}

export const routeDocumentVersion = (route: Route): RouteDocument['schema_version'] =>
  route.recorded_vertical ? 3 : route.actions_version || route.recorded_edit ? 2 : 1

export function sameRecordedVertical(a?: RecordedVertical, b?: RecordedVertical) {
  if (!a || !b) return a === b
  return a.version === b.version && a.source_digest === b.source_digest && a.overrides.length === b.overrides.length &&
    a.overrides.every((row, index) => {
      const other = b.overrides[index]
      return row.source_id === other.source_id && row.start === other.start && row.seconds === other.seconds
    })
}

/** 只积分源区间与当前跨度的交集；净值表达 Space−Ctrl 秒数，不是海拔。 */
export function netVerticalSeconds(track: InputTrack, start: number, end: number) {
  const net = track.intervals.reduce((sum, interval) => {
    if (!vertical(interval) || interval.phase !== 'air') return sum
    const overlap = Math.max(0, Math.min(end, interval.end) - Math.max(start, interval.start))
    return sum + (interval.key === 'Space' ? overlap : -overlap)
  }, 0)
  return Number(net.toFixed(9))
}

const measuredPoints = (points: Waypoint[]) => points.filter(p => !p.departure_ref && Number.isFinite(p.track_t))

/**
 * 删除连续中间点后，把被删除的源时间并入前后连线；拖点会替换两侧跨度。
 * digest 只接收服务端给出的值；空值仅供请求规范化，不能直接发布或保存。
 */
export function deriveRecordedEdit(before: Route, points: Waypoint[], sourceDigest = before.recorded_edit?.source_digest ?? ''): RecordedEdit {
  if (!before.input_track) throw new Error('此路线没有完整录制源。')
  const source = measuredPoints(before.waypoints), kept = measuredPoints(points)
  if (kept.length < 2) throw new Error('录制跟线至少保留两个实测点。')
  const previous = new Map(source.map((p, i) => [p.id, { point: p, index: i }]))
  const existing = before.recorded_edit?.source_digest === sourceDigest ? before.recorded_edit.spans : []
  const spans: RecordedEditSpan[] = []
  for (let i = 1; i < kept.length; i++) {
    const a = kept[i - 1], b = kept[i], pa = previous.get(a.id), pb = previous.get(b.id)
    if (!pa || !pb || a.track_t! >= b.track_t!) throw new Error('录制点的源时间或身份无效。')
    const inherited = existing.filter(s => s.start_t < b.track_t! && s.end_t > a.track_t!)
    const moved = a.x !== pa.point.x || a.y !== pa.point.y || b.x !== pb.point.x || b.y !== pb.point.y
    if (!moved && pb.index === pa.index + 1 && !inherited.length) continue
    if (source.slice(pa.index + 1, pb.index + 1).some(p => p.recording_gap_before))
      throw new Error('不能把定位缺口改成连续跟线。')
    const old = inherited.find(s => s.start_id === a.id && s.end_id === b.id && s.start_t === a.track_t && s.end_t === b.track_t)
    spans.push({
      id: old?.id ?? `span-${crypto.randomUUID()}`,
      start_t: a.track_t!, end_t: b.track_t!, start_id: a.id, end_id: b.id,
      net_vertical_seconds: netVerticalSeconds(before.input_track, a.track_t!, b.track_t!),
    })
  }
  return { version: 1, source_digest: sourceDigest, spans }
}

export function deleteRecordedPoints(route: Route, ids: readonly string[], sourceDigest: string): Route {
  const measured = measuredPoints(route.waypoints), deleting = new Set(ids)
  if ((measured[0] && deleting.has(measured[0].id)) || (measured.at(-1) && deleting.has(measured.at(-1)!.id)))
    throw new Error('保留录制的首尾实测点，才能保留完整出发与收尾。')
  if (route.waypoints.some(p => p.departure_ref && deleting.has(p.id)))
    throw new Error('出发点不能单独删除，如需更换请在上方修改出发点。')
  const points = route.waypoints.filter(p => !deleting.has(p.id) || p.departure_ref)
  if (points.length === route.waypoints.length)
    throw new Error('未选中可删除的中间录制点。')
  const recorded_edit = deriveRecordedEdit(route, points, sourceDigest)
  return { ...route, waypoints: points, recorded_edit }
}

export function moveRecordedPoint(route: Route, id: string, position: WorldPoint, sourceDigest: string): Route {
  if (![position.x, position.y].every(Number.isFinite)) throw new Error('请输入有效世界坐标。')
  const points = route.waypoints.map(p => p.id === id && !p.departure_ref ? { ...p, ...position } : p)
  const recorded_edit = deriveRecordedEdit(route, points, sourceDigest)
  return { ...route, waypoints: points, recorded_edit }
}

export function sampleAt(samples: TrackSample[], t: number) {
  let a = 0, b = samples.length
  while (a < b) { const m = (a+b) >>> 1; if (samples[m].t < t) a=m+1; else b=m }
  return a
}

// 时间轴的符号积分，仅表达输入秒数，不把输入当成实测高度；原位升降保留两个时间端点。
export function heightProfile(track: InputTrack, departureId?: string) {
  const changes = new Map<number, number>([[0,0],[track.duration,0]])
  for (const e of track.intervals) if (e.id !== departureId && vertical(e) && e.phase==='air') {
    const sign = e.key==='Space' ? 1 : -1
    changes.set(e.start, (changes.get(e.start) ?? 0)+sign)
    changes.set(e.end, (changes.get(e.end) ?? 0)-sign)
  }
  let h = 0, prev = 0, slope = 0
  return [...changes].sort((a,b) => a[0]-b[0]).map(([t, delta]) => {
    h += (t-prev)*slope; prev=t; slope+=delta
    return {t,h}
  })
}

function deviation(p: WorldPoint, a: WorldPoint, b: WorldPoint) {
  const dx=b.x-a.x, dy=b.y-a.y, n=dx*dx+dy*dy
  return distance(p, mix(a,b,n ? Math.max(0,Math.min(1,((p.x-a.x)*dx+(p.y-a.y)*dy)/n)) : 0))
}
export function shapePreview(route: Route, low: number, high: number, wanted: number, tolerance: number) {
  const pts=route.waypoints, track=route.input_track
  const keep=new Set<number>(), locks=new Map<number,string>()
  const pin=(i:number,reason:string) => { if (i>=low && i<=high) { keep.add(i);locks.set(i,reason) } }
  if (!(Number.isInteger(low) && Number.isInteger(high) && low>=0 && low<high && high<pts.length && Number.isFinite(tolerance) && tolerance>=0))
    return {points:pts, locks, removed:0}
  pin(low,'区间起点');pin(high,'区间终点')
  for (let i=low;i<=high;i++) {
    const p=pts[i], prev=pts[i-1], next=pts[i+1]
    if (p.departure_ref || p.must_reach || p.name || p.landing_seconds) pin(i,'已锁定或命名的点')
    if (p.recording_gap_before || (prev && prev.ground_arrival!==p.ground_arrival)) { pin(i-1,'阶段边界');pin(i,'阶段边界') }
    if (!track && (p.altitude_seconds || p.sprint_intervals?.length)) pin(i,'旧格式动作只能保存在原点')
    if (track && !Number.isFinite(timeAt(p))) pin(i,'非实测点')
    if (prev && next && i>low && i<high) {
      const n=distance(prev,p)*distance(p,next)
      if (n && ((p.x-prev.x)*(next.x-p.x)+(p.y-prev.y)*(next.y-p.y))/n < .75) pin(i,'急弯或折返')
    }
  }
  if (track) {
    const times=pts.map(timeAt)
    const bracket=(t:number, why:string) => {
      if (t<times[low] || t>times[high]) return
      let a=low,b=high
      while(a<b){const m=(a+b)>>>1;if (!Number.isFinite(times[m]) || times[m]<t) a=m+1;else b=m}
      pin(a,why);if(times[a]!==t) pin(a-1,why)
    }
    const moves=track.intervals.filter(horizontal)
    for (const e of track.intervals) if (vertical(e)) {
      // 悬停与起降的时空边界不能被分配到另一个运动阶段。
      if(e.phase!=='air' || !moves.some(m=>m.segment===e.segment && m.start<=e.start && m.end>=e.end)) {
        bracket(e.start,'悬停或起降');bracket(e.end,'悬停或起降')
      }
    }
    for(let j=1;j<track.samples.length;j++) {
      const a=track.samples[j-1], b=track.samples[j]
      if(a.segment!==b.segment || a.phase!==b.phase || b.t-a.t>1.25){bracket(a.t,'实测边界');bracket(b.t,'实测边界')}
    }
  }
  function worst(a: number, b: number) {
    let split=-1, error=-1
    const t0=timeAt(pts[a]), t1=timeAt(pts[b])
    for(let i=a+1;i<b;i++) {
      const v=deviation(pts[i],pts[a],pts[b]); if (v>error) { error=v;split=i }
    }
    if(track && split>=0 && t1>t0) {
      // 检查每个原采样在同一时刻的位移，而非只测到直线的最近距离；折返和速度变化不能消失。
      for(let j=sampleAt(track.samples,t0);j<track.samples.length && track.samples[j].t<=t1;j++) {
        const p=track.samples[j],d=distance(p,mix(pts[a],pts[b],(p.t-t0)/(t1-t0)))
        if (d>error) {
          error=d;let lo=a+1,hi=b-1
          while(lo<hi){const m=(lo+hi)>>>1;if(timeAt(pts[m])<p.t) lo=m+1;else hi=m}
          split=lo>a+1 && p.t-timeAt(pts[lo-1])<timeAt(pts[lo])-p.t ? lo-1 : lo
        }
      }
    }
    return {a,b,split,error}
  }
  const bounds=[...keep].sort((a,b)=>a-b)
  const queue=bounds.slice(1).map((v,j)=>worst(bounds[j],v)).filter(r=>r.split>=0)
  const target=Math.max(2,Math.min(high-low+1,Math.round(wanted)||2))
  while(queue.length) {
    let k=0
    for(let j=1;j<queue.length;j++) if(queue[j].error>queue[k].error || (queue[j].error===queue[k].error && queue[j].b-queue[j].a>queue[k].b-queue[k].a)) k=j
    const [r]=queue.splice(k,1);if(keep.size>=target && r.error<=tolerance) break
    const s=r.error<1e-8 ? (r.a+r.b)>>>1 : r.split
    keep.add(s);if(r.error>tolerance) locks.set(s,'超过偏差上限')
    for(const n of [worst(r.a,s),worst(s,r.b)]) if(n.split>=0) queue.push(n)
  }
  const points=pts.filter((_,i)=>i<low || i>high || keep.has(i))
  return {points, locks, removed:pts.length-points.length}
}

export function actionLeg(points: Waypoint[], t:number) {
  let from=-1
  for(let i=0;i<points.length;i++) {
    const stamp=timeAt(points[i]);if(!Number.isFinite(stamp)) continue
    if(stamp>t) return from<0 ? '起点前' : `#${from+1} → #${i+1}`
    from=i
  }
  return from<0 ? '无对应段' : `#${from+1}`
}
