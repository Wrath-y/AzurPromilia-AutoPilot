import type { InputTrack, PlannedWaypoint, Route, TrackSample } from './types'
import { isRecordedRoute } from './route-departure'

const MAX_GAP = 1.25
const validPose = (p: TrackSample) => p.phase !== 'unknown' && Number.isFinite(p.heading) && [p.x, p.y, p.t].every(Number.isFinite)
const near = (a: TrackSample, b: TrackSample) => a.segment === b.segment && a.phase === b.phase &&
  Math.hypot(a.x - b.x, a.y - b.y) <= 1 && Math.abs(((a.heading! - b.heading! + 540) % 360) - 180) <= 4

// 与 input_origin.py 同一证据口径：取首次输入前最后一个稳定簇的首帧，不平移源时钟。
// 没有合格原点时不推测落点或起飞时刻，按已保存形状显示。
function displayStart(track: InputTrack) {
  const first = Math.min(Infinity, ...track.intervals.map(e => e.start), ...track.turns.map(e => e.t))
  const window: TrackSample[] = []
  let origin: TrackSample | undefined, last: number | undefined
  for (const p of track.samples) {
    if (p.t >= first) break
    if (!validPose(p) || (last !== undefined && (p.t <= last || p.t - last > MAX_GAP)) || (origin && !near(origin, p))) {
      window.length = 0
      origin = undefined
    }
    last = p.t
    if (!validPose(p)) continue
    while (window.some(q => !near(q, p))) { window.shift(); origin = undefined }
    window.push(p)
    if (window.length > 3) window.shift()
    if (!origin && window.length === 3) origin = window[0]
  }
  if (last !== undefined && Number.isFinite(first) && first - last > MAX_GAP) return 0
  // 旧格式的零时快照和未确认原点均没有可裁掉的已确认准备段。
  return origin?.t ?? 0
}

// 输入时间线只决定哪些点属于同段，不提供线的坐标：作者编辑过的航点必须原样显示。
const tracks = new WeakMap<InputTrack, { start: number; segments: Map<number, number> }>()
export function trackDisplay(track: InputTrack) {
  const cached = tracks.get(track)
  if (cached) return cached
  const segments = new Map<number, number>()
  let segment = 0
  track.samples.forEach((p, i, samples) => {
    if (i && (p.segment !== samples[i - 1].segment || p.t - samples[i - 1].t > MAX_GAP)) segment++
    segments.set(p.t, segment)
  })
  const value = { start: displayStart(track), segments }
  tracks.set(track, value)
  return value
}

/** 巡航、编辑、计划带与工作台共用的形状投影。普通航点的首段/陆行语义不变。 */
export function routePaths<T extends PlannedWaypoint>(
  route: Pick<Route, 'id' | 'input_track' | 'follow_mode'> & { waypoints: T[] }, points = route.waypoints,
): T[][] {
  if (!isRecordedRoute(route) && !route.input_track) return points.length ? [points] : []
  const clock = route.input_track && trackDisplay(route.input_track)
  const paths: T[][] = []
  let path: T[] | undefined
  for (const p of points) {
    const segment = p.track_t == null ? undefined : clock?.segments.get(p.track_t)
    if (p.departure_ref || (clock && (p.track_t == null || p.track_t < clock.start || segment === undefined))) {
      path = undefined
      continue
    }
    if (!path) { path = []; paths.push(path) }
    path.push(p)
  }
  return paths
}

export function recordedMarkers<T extends PlannedWaypoint>(route: { waypoints: T[] }, paths: T[][]) {
  const markers = new Map<T, string>()
  for (const p of route.waypoints) if (p.departure_ref) markers.set(p, '目录传送出发点（不连线）')
  paths.forEach((path, n) => path.forEach((p, i) => {
    const label = [!n && !i && '录制形状起点',
      ((n > 0 && !i) || p.recording_gap_before) && '定位缺口后首点',
      i > 0 && p.ground_arrival && !path[i - 1].ground_arrival && '转为陆行',
      p.landing_seconds ? `落地等待 ${p.landing_seconds} 秒` : '',
      (p.gather_seconds ?? 0) > 0 ? `采集${p.gather_item ? `·${p.gather_item}` : ''} ${p.gather_seconds}s` : ''].filter(Boolean).join(' · ')
    if (label) markers.set(p, label)
  }))
  return markers
}
