import type {
  ActivePatrolPlan,
  Discovery,
  MapGeometry,
  MapPointDetails,
  ObservationView,
  PatrolIdentity,
  RouteStore,
  WorldPoint,
  Snapshot,
  TrajectoryPoint,
} from '@/lib/types'

import { cycleStart } from '@/lib/refresh-cycle'
export { cycleStart }
export const isFresh = (d: Discovery, cycle = cycleStart()) =>
  typeof d.cycle_start === 'number' && d.cycle_start === cycle
export const located = (d: Discovery): d is Discovery & { position: [number, number] } =>
  d.position_allowed && Array.isArray(d.position) && d.position.length === 2 && d.position.every(Number.isFinite)

/** 连接资格只认同源短时间窗；几何拒帧跳号与按键换代不等于移动中断。 */
function nativeDisplayConnection(a: TrajectoryPoint, b: TrajectoryPoint) {
  const identity = ['run_id', 'map_id', 'route_id', 'source', 'phase', 'capture_clock', 'frame_clock'] as const
  return a.kind === 'input_track_fix' && b.kind === a.kind && b.source === 'input_track_sift' &&
    b.capture_clock === 'perf_counter' && b.frame_clock === 'perf_counter' &&
    identity.every(key => typeof b[key] === 'string' && b[key] !== '' && b[key] === a[key]) &&
    Number.isFinite(b.capture_timestamp) && Number.isFinite(a.capture_timestamp) &&
    b.capture_timestamp! > a.capture_timestamp! && b.capture_timestamp! - a.capture_timestamp! < .45 &&
    Number.isSafeInteger(a.frame_seq) && Number.isSafeInteger(b.frame_seq) && b.frame_seq! > a.frame_seq!
}

/** 仅连接连续观察；显式断口、TP、暂停、源身份与真正长缺口始终分离。 */
export function trajectorySegments(points: TrajectoryPoint[]) {
  const groups: TrajectoryPoint[][] = []
  let current: TrajectoryPoint[] | null = null
  for (const point of points) {
    if (!point || !Number.isFinite(point.x) || !Number.isFinite(point.y)) {
      current = null
      continue
    }
    const previous = current?.at(-1)
    const native = point.kind === 'input_track_fix'
    const nativeConnection = previous && nativeDisplayConnection(previous, point)
    const stamp = point.capture_timestamp, oldStamp = previous?.capture_timestamp
    const clockGap = previous && native && (!Number.isFinite(stamp) || !Number.isFinite(oldStamp) ||
      stamp! <= oldStamp! || stamp! - oldStamp! >= .45)
    const sequenceGap = previous && native && (['seq', 'frame_seq'] as const).some(key =>
      (point[key] !== undefined || previous[key] !== undefined) &&
      (!Number.isSafeInteger(point[key]) || !Number.isSafeInteger(previous[key]) ||
        (key === 'frame_seq' && nativeConnection ? point[key]! <= previous[key]! : point[key] !== previous[key]! + 1)))
    if (
      !current || point.break_before || clockGap || sequenceGap ||
      point.kind === 'verified' ||
      current[0].kind !== point.kind ||
      current[0].segment_id !== point.segment_id ||
      current[0].run_id !== point.run_id || current[0].map_id !== point.map_id ||
      current[0].route_id !== point.route_id || current[0].source !== point.source ||
      current[0].phase !== point.phase || current[0].pause_epoch !== point.pause_epoch ||
      current[0].anchor_epoch !== point.anchor_epoch || current[0].resume_epoch !== point.resume_epoch ||
      previous && previous.action_epoch !== point.action_epoch && !nativeConnection ||
      native && (current[0].capture_clock !== point.capture_clock || current[0].frame_clock !== point.frame_clock)
    ) {
      current = []
      groups.push(current)
    }
    current.push(point)
  }
  return groups
}

type DisplayTrajectoryPoint = TrajectoryPoint & {
  /** 显示形状时刻与源帧时刻分开；不把合成节点冒充新的定位帧。 */
  display_timestamp: number
  display_source_count: number
  display_source_seq?: [number, number]
  /** 去齿支持不足的孤箱不得被动作段拼接重新接成横刺。 */
  display_isolated?: boolean
}
type ShapeSample = { x: number; y: number; stamp: number; weight?: number }

const TRAJECTORY_BIN = .12
const TRAJECTORY_RADIUS = .18
const CORNER_RADIUS = .15
const TRAJECTORY_OFFSET = 7
const TIME_EPSILON = 1e-8
const median = (values: number[]) => {
  const sorted = values.slice().sort((a, b) => a - b)
  return (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.ceil((sorted.length - 1) / 2)]) / 2
}

function shapeFit(points: ShapeSample[], stamp: number) {
  if (points.length && points.every(point => point.x === points[0].x && point.y === points[0].y))
    return { x: points[0].x, y: points[0].y, vx: 0, vy: 0, residual: 0 }
  let n = 0, t = 0, tt = 0, x = 0, y = 0, tx = 0, ty = 0
  for (const point of points) {
    const dt = point.stamp - stamp, weight = point.weight ?? 1
    n += weight; t += weight * dt; tt += weight * dt * dt
    x += weight * point.x; y += weight * point.y
    tx += weight * dt * point.x; ty += weight * dt * point.y
  }
  const determinant = n * tt - t * t
  if (determinant <= 1e-12) return null
  const px = (x * tt - tx * t) / determinant, py = (y * tt - ty * t) / determinant
  const vx = (n * tx - t * x) / determinant, vy = (n * ty - t * y) / determinant
  const residual = Math.sqrt(points.reduce((sum, point) => sum +
    (point.x - px - vx * (point.stamp - stamp)) ** 2 +
    (point.y - py - vy * (point.stamp - stamp)) ** 2, 0) / points.length)
  return { x: px, y: py, vx, vy, residual }
}

/** 原生拐角只认多帧低残差的两侧运动；双簇反跳不能靠瞬时差分锁住。 */
function nativeShapePins(raw: TrajectoryPoint[]) {
  const pins: number[] = []
  for (let i = 1; i + 1 < raw.length; i++) {
    const point = raw[i], stamp = point.capture_timestamp!
    // 固定支持时长届满后再判定，后续前缀不能靠新增右样本重写成熟拐角。
    if (stamp + CORNER_RADIUS > raw.at(-1)!.capture_timestamp! + TIME_EPSILON) continue
    const left: ShapeSample[] = [], right: ShapeSample[] = []
    for (let j = i - 1; j >= Math.max(0, i - 32) && stamp - raw[j].capture_timestamp! <= CORNER_RADIUS + TIME_EPSILON; j--)
      left.unshift({ ...raw[j], stamp: raw[j].capture_timestamp! })
    for (let j = i + 1; j < Math.min(raw.length, i + 33) && raw[j].capture_timestamp! - stamp <= CORNER_RADIUS + TIME_EPSILON; j++)
      right.push({ ...raw[j], stamp: raw[j].capture_timestamp! })
    if (left.length < 3 || right.length < 3) continue
    const leftSpan = left.at(-1)!.stamp - left[0].stamp, rightSpan = right.at(-1)!.stamp - right[0].stamp
    if (Math.min(leftSpan, rightSpan) < .06) continue
    const a = shapeFit(left, stamp), b = shapeFit(right, stamp)
    const noise = Math.max(.15, Math.min(1.2, (point.uncertainty_world ?? 2) * .2))
    if (!a || !b || a.residual > noise || b.residual > noise ||
        Math.hypot(a.x - point.x, a.y - point.y) > noise * 1.5 ||
        Math.hypot(b.x - point.x, b.y - point.y) > noise * 1.5) continue
    const an = Math.hypot(a.vx, a.vy), bn = Math.hypot(b.vx, b.vy)
    const movement = Math.max(1, Math.min(3, (point.uncertainty_world ?? 2) * .5))
    if (Math.min(an * leftSpan, bn * rightSpan) > movement &&
        (a.vx * b.vx + a.vy * b.vy) / (an * bn) < .65) pins.push(i)
  }
  return pins
}

/** 原生显示以源时间固定分箱；只消费当前前缀，成熟节点之后保留180~300ms短尾。 */
function nativeTrajectoryShape(raw: TrajectoryPoint[], closed = false): TrajectoryPoint[][] {
  if (raw.length === 1) return [raw]
  const latest = raw.at(-1)!.capture_timestamp!
  const pins = nativeShapePins(raw)
  const pinTimes = pins.map(index => raw[index].capture_timestamp!)
  const buckets = new Map<number, TrajectoryPoint[]>()
  for (const point of raw) {
    const key = Math.floor((point.capture_timestamp! + TIME_EPSILON) / TRAJECTORY_BIN)
    const rows = buckets.get(key) ?? []
    rows.push(point); buckets.set(key, rows)
  }
  const firstKey = buckets.keys().next().value!, lastKey = [...buckets.keys()].at(-1)!
  const bins = Array.from({ length: lastKey - firstKey + 1 }, (_, index) => {
    const key = firstKey + index, rows = buckets.get(key) ?? [], center = (key + .5) * TRAJECTORY_BIN
    if (!rows.length) return { key, rows, kept: rows, x: NaN, y: NaN, stamp: center, center, ambiguous: false }
    const x = median(rows.map(point => point.x)), y = median(rows.map(point => point.y))
    const sigma = median(rows.map(point => point.uncertainty_world ?? 2))
    const gate = Math.max(4, sigma * 3)
    const kept = rows.filter(point => Math.hypot(point.x - x, point.y - y) <= gate)
    const cluster = kept.length ? kept : [rows[0]]
    const count = cluster.length
    return { key, rows, kept: cluster, x: cluster.reduce((sum, point) => sum + point.x, 0) / count,
      y: cluster.reduce((sum, point) => sum + point.y, 0) / count,
      stamp: cluster.reduce((sum, point) => sum + point.capture_timestamp!, 0) / count,
      center: (key + .5) * TRAJECTORY_BIN, ambiguous: !kept.length }
  })
  const firstStamp = raw[0].capture_timestamp!
  const output: TrajectoryPoint[][] = []
  let path: TrajectoryPoint[] = []
  const append = (point: DisplayTrajectoryPoint, disconnected = false) => {
    if (disconnected && path.length) { output.push(path); path = [] }
    path.push(point)
  }
  let pinCursor = 0
  for (let index = 0; index < bins.length; index++) {
    const bin = bins[index], stamp = Math.min(latest, Math.max(firstStamp, bin.center))
    if (!closed && stamp > latest - TRAJECTORY_RADIUS + TIME_EPSILON) break
    while (pinCursor < pins.length && pinTimes[pinCursor] <= stamp) {
      const point = raw[pins[pinCursor++]]
      append({ ...point, display_timestamp: point.capture_timestamp!, display_source_count: 1,
        display_source_seq: point.seq === undefined ? undefined : [point.seq, point.seq] })
    }
    const low = pinCursor ? pinTimes[pinCursor - 1] : -Infinity
    const high = pinCursor < pins.length ? pinTimes[pinCursor] : Infinity
    if (Math.min(Math.abs(stamp - low), Math.abs(stamp - high)) < .015) continue
    // 分箱中心的±180ms限窗；边缘箱只取已到达支持，不跨真拐角拟合。
    const samples = bins.slice(Math.max(0, index - 2), index + 3).flatMap(neighbor => {
      const rows = neighbor.kept.filter(point => point.capture_timestamp! >= Math.max(low, stamp - TRAJECTORY_RADIUS) - TIME_EPSILON &&
        point.capture_timestamp! <= Math.min(high, stamp + TRAJECTORY_RADIUS) + TIME_EPSILON)
      if (!rows.length) return []
      return [{ x: rows.reduce((sum, point) => sum + point.x, 0) / rows.length,
        y: rows.reduce((sum, point) => sum + point.y, 0) / rows.length,
        stamp: rows.reduce((sum, point) => sum + point.capture_timestamp!, 0) / rows.length }]
    })
    const fit = shapeFit(samples, stamp)
    const position = fit ?? (samples.length ? samples[0] : bin)
    const candidates = bin.kept.length ? bin.kept : raw.filter(point =>
      Math.abs(point.capture_timestamp! - stamp) <= TRAJECTORY_RADIUS + TIME_EPSILON)
    if (!candidates.length || !Number.isFinite(position.x) || !Number.isFinite(position.y)) continue
    // 表示帧取实际最近源点，显示偏移最多7世界单位；离群孤箱独立显示，不接成横刺。
    const source = candidates.reduce((best, point) =>
      Math.hypot(point.x - position.x, point.y - position.y) < Math.hypot(best.x - position.x, best.y - position.y) ? point : best, candidates[0])
    const dx = position.x - source.x, dy = position.y - source.y, offset = Math.hypot(dx, dy)
    const ratio = offset > TRAJECTORY_OFFSET ? TRAJECTORY_OFFSET / offset : 1
    const point: DisplayTrajectoryPoint = { ...source, x: source.x + dx * ratio, y: source.y + dy * ratio,
      display_timestamp: stamp, display_source_count: bin.rows.length,
      display_isolated: offset > TRAJECTORY_OFFSET || bin.ambiguous,
      display_source_seq: bin.rows[0]?.seq === undefined || bin.rows.at(-1)?.seq === undefined
        ? undefined : [bin.rows[0].seq!, bin.rows.at(-1)!.seq!] }
    append(point, offset > TRAJECTORY_OFFSET || bin.ambiguous)
    if (offset > TRAJECTORY_OFFSET || bin.ambiguous) { output.push(path); path = [] }
  }
  while (pinCursor < pins.length && pinTimes[pinCursor] <= latest - TRAJECTORY_RADIUS + TIME_EPSILON) {
    const point = raw[pins[pinCursor++]]
    append({ ...point, display_timestamp: point.capture_timestamp!, display_source_count: 1,
      display_source_seq: point.seq === undefined ? undefined : [point.seq, point.seq] })
  }
  if (path.length) output.push(path)
  if (output.length) return output
  // 启动/短动作段尚无成熟箱，只给一个稳健独立点，不用最后raw点补线。
  const bin = bins[0], source = bin.kept.reduce((best, point) =>
    Math.hypot(point.x - bin.x, point.y - bin.y) < Math.hypot(best.x - bin.x, best.y - bin.y) ? point : best, bin.kept[0])
  const dx = bin.x - source.x, dy = bin.y - source.y, offset = Math.hypot(dx, dy)
  const ratio = offset > TRAJECTORY_OFFSET ? TRAJECTORY_OFFSET / offset : 1
  return [[{ ...source, x: source.x + dx * ratio, y: source.y + dy * ratio,
    display_timestamp: bin.stamp, display_source_count: bin.rows.length } as DisplayTrajectoryPoint]]
}

/** 动作换代仍分开拟合；已结束动作补齐自身尾箱，再与相邻短窗连接，不跨动作取支持点。 */
function nativeActionShape(raw: TrajectoryPoint[]) {
  const actions: TrajectoryPoint[][] = []
  for (const point of raw) {
    const last = actions.at(-1)
    if (!last || last.at(-1)!.action_epoch !== point.action_epoch) actions.push([point])
    else last.push(point)
  }
  const output: TrajectoryPoint[][] = []
  for (let index = 0; index < actions.length; index++) {
    const paths = nativeTrajectoryShape(actions[index], index + 1 < actions.length)
    for (let part = 0; part < paths.length; part++) {
      const path = paths[part], previous = output.at(-1), tail = previous?.at(-1) as DisplayTrajectoryPoint | undefined
      const head = path[0] as DisplayTrajectoryPoint
      if (part === 0 && index > 0 && tail && !tail.display_isolated && !head.display_isolated &&
          nativeDisplayConnection(actions[index - 1].at(-1)!, actions[index][0]) &&
          (head.display_timestamp ?? head.capture_timestamp!) - (tail.display_timestamp ?? tail.capture_timestamp!) < .45) previous!.push(...path)
      else output.push(path)
    }
  }
  return output
}

/** 只读显示形状；原生流固定时箱去齿，普通AA仍用原算法。线和扫掠共用返回值。 */
export function trajectoryShape(points: TrajectoryPoint[]) {
  return trajectorySegments(points).flatMap(raw => raw[0].kind === 'input_track_fix'
    ? nativeActionShape(raw) : [estimatedTrajectoryShape(raw)])
}

function estimatedTrajectoryShape(raw: TrajectoryPoint[]) {
    if (raw.length < 3 || raw[0].kind === 'verified') return raw
    const window = .8
    const time = (i: number) => raw[i].capture_timestamp ?? NaN
    const distance = (a: number, b: number) => Math.hypot(raw[a].x - raw[b].x, raw[a].y - raw[b].y)
    const pins = new Set([0, raw.length - 1])
    const trend = (from: number, to: number) => {
      if (to <= from) return null
      const origin = time(from)
      let n = 0, t = 0, tt = 0, x = 0, y = 0, tx = 0, ty = 0
      for (let j = from; j <= to; j++) {
        const dt = time(j) - origin
        if (!Number.isFinite(dt)) return null
        n++; t += dt; tt += dt * dt; x += raw[j].x; y += raw[j].y
        tx += dt * raw[j].x; ty += dt * raw[j].y
      }
      const determinant = n * tt - t * t, span = time(to) - origin
      if (determinant <= 1e-12 || span <= 0) return null
      return { x: (n * tx - t * x) / determinant * span, y: (n * ty - t * y) / determinant * span }
    }
    let left = 0, right = 0
    for (let i = 1; i < raw.length - 1; i++) {
      const p = raw[i]
      if (!Number.isFinite(time(i)) || p.holding === false || p.speed_world !== undefined && p.speed_world < .8 ||
          distance(i - 1, i) < 1e-6 || distance(i, i + 1) < 1e-6) pins.add(i)
      while (left < i - 1 && time(i) - time(left + 1) >= window) left++
      right = Math.max(right, i + 1)
      while (right + 1 < raw.length && time(right) - time(i) < window) right++
      const a = trend(Math.max(left, i - 16), i - 1), b = trend(i + 1, Math.min(right, i + 16))
      const floor = Math.max(1, Math.min(5, p.uncertainty_world ?? 2))
      if (a && b) {
        const an = Math.hypot(a.x, a.y), bn = Math.hypot(b.x, b.y)
        if (an > floor && bn > floor && (a.x * b.x + a.y * b.y) / (an * bn) < .65) pins.add(i)
      }
    }
    const boundaries = [...pins].sort((a, b) => a - b)
    const output = raw.slice()
    for (let span = 1; span < boundaries.length; span++) {
      const low = boundaries[span - 1], high = boundaries[span]
      let begin = low, end = low
      for (let i = low + 1; i < high; i++) {
        const p = raw[i], stamp = time(i)
        while (begin < i && stamp - time(begin) > window) begin++
        end = Math.max(end, i)
        while (end + 1 <= high && time(end + 1) - stamp <= window) end++
        const from = Math.max(begin, i - 16), to = Math.min(end, i + 16)
        let n = 0, t = 0, tt = 0, x = 0, y = 0, tx = 0, ty = 0
        for (let j = from; j <= to; j++) {
          const dt = time(j) - stamp, weight = Math.max(.05, 1 - Math.abs(dt) / window)
          if (!Number.isFinite(dt)) continue
          n += weight; t += weight * dt; tt += weight * dt * dt
          x += weight * raw[j].x; y += weight * raw[j].y
          tx += weight * dt * raw[j].x; ty += weight * dt * raw[j].y
        }
        const determinant = n * tt - t * t
        if (determinant <= 1e-12) continue
        let dx = (x * tt - tx * t) / determinant - p.x,
          dy = (y * tt - ty * t) / determinant - p.y
        const bound = Math.max(.25, Math.min(4, (p.uncertainty_world ?? 2) * .6)), offset = Math.hypot(dx, dy)
        if (offset > bound) { dx *= bound / offset; dy *= bound / offset }
        output[i] = { ...p, x: p.x + dx, y: p.y + dy }
      }
    }
    return output
}

export function activePatrolPlan(snapshot: Snapshot, mapId: string) {
  const plan = snapshot.patrol?.active_plan
  return (snapshot.running || snapshot.paused) && !snapshot.recording_active && plan?.map_id === mapId &&
    plan.run_id && typeof plan.route_id === 'string' && plan.route_id === snapshot.info['当前航线'] ? plan : null
}

export function samePatrol(plan: ActivePatrolPlan, value?: Partial<PatrolIdentity> | null) {
  return value?.run_id === plan.run_id && value.map_id === plan.map_id && value.route_id === plan.route_id
}

/** 增量查询缓存可能还留着上轮或同轮上一条路线，不能把它当当前路段。 */
export function currentPatrolObservations(view: ObservationView | null, plan: ActivePatrolPlan | null): ObservationView | null {
  if (!plan || !view || view.run_id !== plan.run_id || view.map_id !== plan.map_id || view.state === 'unavailable') return null
  const points: TrajectoryPoint[] = []
  let gap = false, native = false, estimated = false
  for (const point of view.points) {
    if (!samePatrol(plan, point)) { gap = true; continue }
    points.push(gap && !point.break_before ? { ...point, break_before: true } : point)
    gap = false
    native ||= point.kind === 'input_track_fix'
    estimated ||= point.kind === 'estimated'
  }
  const sweep = view.sweep && (native || estimated) ? {
    ...view.sweep,
    mode: native && estimated ? 'mixed' as const : native ? 'observation' as const : 'estimated' as const,
    note: native && estimated ? '融合估计与输入轨观测分别扫掠；输入轨不计实际覆盖或今日访问'
      : native ? '输入轨观测扫掠示意；不计实际覆盖或今日访问' : '融合估计轨迹的扫掠示意；显示去齿不改变覆盖记录',
  } : null
  return { ...view, points: points.length === view.points.length ? view.points : points, sweep }
}

/** 使用已冻结航点；明确缺口不接线，也不重读航线库的时间轴。 */
export function activePatrolPaths(plan: ActivePatrolPlan) {
  const paths: ActivePatrolPlan['waypoints'][] = []
  for (const point of plan.waypoints) {
    if (!paths.length || point.recording_gap_before) paths.push([])
    paths[paths.length - 1].push(point)
  }
  return paths
}

/** 引擎角度东=0、北=90；CSS 向上的三角形采用顺时针旋转。 */
export const headingRotation = (heading: number) => (((90 - heading) % 360) + 360) % 360

/** 引擎确实以中文 info 字符串发布此估计值；不是绝对可信定位，不从历史点猜玩家位置。 */
export function playerPose(snapshot: Snapshot, context: { mapId: string; mapName: string; taskMap: unknown }) {
  if (context.taskMap !== context.mapId && context.taskMap !== context.mapName) return null
  if ('input_track_pose' in snapshot) {
    const fix = snapshot.input_track_pose
    if (!snapshot.running || snapshot.paused || !snapshot.enabled || snapshot.recording_active || !fix ||
        fix.source !== 'input_track_sift' || fix.map_id !== context.mapId || !fix.route_id ||
        fix.route_id !== snapshot.info['当前航线'] ||
        ![fix.x, fix.y, fix.captured_at, fix.uncertainty_world, fix.expires_at_ms].every(Number.isFinite) ||
        fix.uncertainty_world < 0 || fix.expires_at_ms <= Date.now() ||
        (fix.heading !== null && !Number.isFinite(fix.heading))) return null
    return { x: fix.x, y: fix.y, heading: fix.heading, headingConfirmed: fix.heading !== null }
  }
  if (!snapshot.running && !snapshot.paused) return null
  const match = /^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$/.exec(String(snapshot.info['当前坐标'] ?? ''))
  if (!match) return null
  // 镜头巡航起飞对齐期间角色朝向“未确认”：位置仍可显示/跟随，箭头退回镜头先验，都没有就不画方向。
  const confirmed = /^(-?\d+(?:\.\d+)?)°$/.exec(String(snapshot.info['当前朝向'] ?? '').trim())
  const prior = /^(-?\d+(?:\.\d+)?)°/.exec(String(snapshot.info['镜头先验'] ?? '').trim())
  const heading = confirmed ?? prior
  const pose = {
    x: Number(match[1]),
    y: Number(match[2]),
    heading: heading ? Number(heading[1]) : null,
    headingConfirmed: Boolean(confirmed),
  }
  return Number.isFinite(pose.x) && Number.isFinite(pose.y) && (pose.heading === null || Number.isFinite(pose.heading))
    ? pose
    : null
}

/** 地图预览遵循实际执行范围：空选全部，录制只参考激活航线。 */
export function plannedRouteIds(mode: unknown, scan: unknown, selected: unknown, store?: RouteStore) {
  if (String(scan).includes('奇波')) return new Set<string>()
  if (mode === '录制模式') return new Set(store?.active_route_id ? [store.active_route_id] : [])
  if (mode !== '全地图巡航') return new Set<string>()
  const ids = Array.isArray(selected) ? selected.filter((id): id is string => typeof id === 'string') : []
  return new Set(ids.length ? ids : store?.routes.map((route) => route.id))
}

/** 静态目录搜索不从未经门控的发现原始坐标生成位置。 */
export function searchableMapPoints(geometry: MapGeometry): MapPointDetails[] {
  return [
    ...geometry.spawns.map((point) => ({
      id: point.point_id,
      mapId: geometry.id,
      name: point.name,
      category: point.category,
      kind: 'spawn' as const,
      x: point.x,
      y: point.y,
      habitat: point.habitat,
    })),
    ...geometry.teleports.map((point, index) => ({
      ...point,
      id: `teleport:${index}`,
      mapId: geometry.id,
      kind: 'teleport' as const,
    })),
    ...geometry.bosses.map((point, index) => ({
      ...point,
      id: `boss:${index}`,
      mapId: geometry.id,
      kind: 'boss' as const,
    })),
    ...(geometry.minor_bosses ?? []).map((point, index) => ({
      ...point,
      id: `minor-boss:${index}`,
      mapId: geometry.id,
      category: 'Boss',
      kind: 'boss' as const,
    })),
  ].filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y))
}
export function filterMapPoints(points: MapPointDetails[], query: string) {
  const words = query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean)
  return words.length
    ? points.filter((point) =>
        words.every((word) => `${point.name} ${point.id} ${point.category ?? ''} ${point.habitat?.species.map((species) => species.name).join(' ') ?? ''}`.toLocaleLowerCase().includes(word)),
      )
    : []
}

/** 到达航点的 ground_arrival 决定前一航段；连续同类型合并减少图层开销。 */
export function routeLegs<T extends WorldPoint & { ground_arrival?: boolean }>(points: T[]) {
  const legs: { points: T[]; ground: boolean }[] = []
  for (let index = 1; index < points.length; index++) {
    const ground = points[index].ground_arrival === true
    const last = legs.at(-1)
    if (last && last.ground === ground) last.points.push(points[index])
    else legs.push({ points: [points[index - 1], points[index]], ground })
  }
  return legs
}

/** 仅在航段内部投影，不生成重复端点；阈值由视口像素换算为世界单位。 */
export function nearestRouteSegment(points: WorldPoint[], position: WorldPoint, maxDistance: number) {
  if (!Number.isFinite(maxDistance) || maxDistance < 0) return null
  let best: { index: number; point: WorldPoint; distance: number } | null = null
  for (let index = 0; index < points.length - 1; index++) {
    const a = points[index],
      b = points[index + 1]
    const dx = b.x - a.x,
      dy = b.y - a.y,
      length = dx * dx + dy * dy
    if (!Number.isFinite(length) || length <= 0) continue
    const t = ((position.x - a.x) * dx + (position.y - a.y) * dy) / length
    if (t <= 1e-6 || t >= 1 - 1e-6) continue
    const point = { x: a.x + t * dx, y: a.y + t * dy }
    const distance = Math.hypot(point.x - position.x, point.y - position.y)
    if (distance <= maxDistance && (!best || distance < best.distance)) best = { index, point, distance }
  }
  return best
}

const object = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : {}
const pair = (value: unknown): WorldPoint | null =>
  Array.isArray(value) &&
  value.length === 2 &&
  value.every((number) => typeof number === 'number' && Number.isFinite(number) && Math.abs(number) <= 1e12)
    ? { x: value[0], y: value[1] }
    : null
const finite = (value: unknown): number | null => (typeof value === 'number' && Number.isFinite(value) ? value : null)

/** 目录TP与缓存观测分开；不把复用、其他地图或未确认来源当作新的实测。 */
export function tpDiagnostics(data: unknown, geometry: MapGeometry) {
  const map = object(object(object(data).maps)[geometry.id])
  const mapIdentity = map.map_id
  if (mapIdentity !== undefined && mapIdentity !== geometry.id && mapIdentity !== geometry.name) return []
  return Object.entries(object(map.teleporters))
    .slice(0, 200)
    .flatMap(([id, raw]) => {
      const profile = object(raw),
        catalog = pair(profile.tp_xy)
      if (
        !catalog ||
        ![...geometry.teleports, ...geometry.bosses].some(
          (point) => Math.hypot(point.x - catalog.x, point.y - catalog.y) < 1e-6,
        )
      )
        return []
      const samples = (Array.isArray(profile.samples) ? profile.samples : [])
        .slice(-32)
        .map(object)
        .filter((sample) => {
          const context = object(sample.context)
          return (
            (context.map_id === geometry.id || context.map_id === geometry.name || context.map_id == null) &&
            typeof sample.session_id === 'string' &&
            Boolean(sample.session_id.trim()) &&
            context.actual_teleport === true &&
            pair(sample.actual_player_xy) &&
            (finite(sample.timestamp) ?? 0) > 0
          )
        })
      const sample = [...samples].sort((a, b) => Number(b.timestamp) - Number(a.timestamp))[0]
      if (!sample) return []
      const point = pair(sample.actual_player_xy)!,
        quality = object(sample.heading_quality),
        context = object(sample.context)
      const rawHeading = finite(sample.heading_deg)
      const heading = quality.accepted === true && rawHeading !== null && rawHeading >= 0 && rawHeading < 360 ? rawHeading : null
      const sameArrivalHeading = heading !== null && quality.source === 'same_arrival_snapshot_actual_arrow'
      const headingSource = typeof quality.source === 'string' ? quality.source : '未提供'
      const source = typeof sample.source === 'string' ? sample.source : typeof profile.source === 'string' ? profile.source : 'TP观测缓存'
      const dispersion = object(profile.dispersion)
      return [
        {
          id,
          point,
          catalog,
          heading,
          sameArrivalHeading,
          headingSource,
          source,
          capturedAt: finite(sample.captured_at),
          sessions: new Set(samples.map((item) => item.session_id).filter((item) => typeof item === 'string' && item))
            .size,
          timestamp: Number(sample.timestamp),
          qualityAccepted: quality.accepted === true,
          uncertainty: finite(context.uncertainty_world),
          positionSpread: finite(dispersion.position_max_distance),
          headingSpread: finite(dispersion.heading_max_deviation_deg),
          sourceConsistent: profile.consistent === true,
          cameraId: typeof context.camera_id === 'string' ? context.camera_id : null,
          qualityScore: finite(quality.score),
        },
      ]
    })
}

/** 只画已通过独立实测端点门控的误差；被拒绝的记录仍可在诊断JSON查看。 */
export function motionDiagnostics(data: unknown, mapId: string) {
  return (Array.isArray(data) ? data : []).slice(-200).flatMap((raw, index) => {
    const item = object(raw)
    if (item.accepted !== true || object(item.context).map_id !== mapId) return []
    const predicted = pair(item.predicted_xy),
      measured = pair(item.measured_xy)
    if (!predicted || !measured) return []
    return [
      {
        id: String(index),
        predicted,
        measured,
        dx: measured.x - predicted.x,
        dy: measured.y - predicted.y,
        distance: Math.hypot(measured.x - predicted.x, measured.y - predicted.y),
      },
    ]
  })
}
