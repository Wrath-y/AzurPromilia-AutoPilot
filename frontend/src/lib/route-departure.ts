import type { AltitudeMode, PlannedWaypoint, Route, WaypointAction } from './types'

export const actionNames: Record<WaypointAction['kind'], string> = { takeoff: '起飞', land: '落地', ascend: '上升', descend: '下降', dismount: '退出骑乘', mount: '骑乘' }

/** 首次修改动作时整条原子升级，消除新旧动作同时执行的可能。 */
export function upgradeRouteActions(route: Route): Route {
  if (route.actions_version === 1 || route.input_track) return route
  let airborne = false
  const waypoints = route.waypoints.map((point, index, points) => {
    const next = points[index + 1], actions: WaypointAction[] = []
    const add = (kind: WaypointAction['kind'], seconds?: number, mode?: AltitudeMode) => actions.push({
      id: `legacy-${index}-${kind}`, kind, ...(seconds !== undefined ? { seconds } : {}), ...(mode ? { mode } : {}),
    })
    if (next && !next.ground_arrival && (index === 0 || point.ground_arrival)) { add('takeoff'); airborne = true }
    if (point.altitude_seconds) add(point.altitude_seconds > 0 ? 'ascend' : 'descend', Math.abs(point.altitude_seconds), point.altitude_mode ?? (Math.abs(point.altitude_seconds) <= 3 ? 'smooth' : 'stop'))
    if (airborne && next?.ground_arrival) { add('land', next.landing_seconds ?? 0); airborne = false }
    const copy = { ...point, actions, altitude_seconds: 0, landing_seconds: 0 }
    delete copy.altitude_mode
    return copy
  })
  return { ...route, actions_version: 1, waypoints }
}

export function actionDescription(action: WaypointAction) {
  const sec = action.seconds
  const secText = sec === undefined ? '' : `${Number.isInteger(sec) ? sec.toFixed(1) : sec}秒`
  if (action.kind === 'ascend' || action.kind === 'descend') {
    const modeLabel = (action.mode ?? ((sec ?? 0) <= 3 ? 'smooth' : 'stop')) === 'smooth' ? '边飞边调' : '悬停调整'
    return `${actionNames[action.kind]}(${modeLabel})${secText ? ` ${secText}` : ''}`
  }
  if (action.kind === 'land') {
    return sec && sec > 0 ? `${actionNames.land} ${secText}` : actionNames.land
  }
  return actionNames[action.kind]
}

export function routeKind(route: Pick<Route, 'id' | 'follow_mode' | 'input_track' | 'recorded_edit'>) {
  if (route.recorded_edit) return 'derived_feedback'
  if (route.input_track) return 'input_track'
  return isRecordedRoute(route) ? 'recorded_path' : 'waypoint'
}

export const routeKindLabel = { input_track: '录制', derived_feedback: '录制', recorded_path: '录制', waypoint: '普通' }

export function isGatherRoute(route?: Pick<Route, 'waypoints'> | null): boolean {
  return Boolean(route?.waypoints?.some((w) => typeof w.gather_seconds === 'number' && w.gather_seconds > 0))
}

export function isFarmRoute(route?: Pick<Route, 'waypoints'> | null): boolean {
  return Boolean(route?.waypoints?.some((w) => typeof w.farm_seconds === 'number' && w.farm_seconds > 0))
}

export function isRecordedRoute(route: Pick<Route, 'id' | 'follow_mode' | 'input_track' | 'macro_track'>) {
  return !!route.input_track || !!route.macro_track || route.follow_mode === 'recorded_path' || /^rec-[0-9a-f]{12}-(all|[1-9][0-9]*)$/.test(route.id)
}

/** 界面展示用的紧凑线路编号：短编号原样显示，长录制/哈希编号自动缩略，完整编号保留在悬停提示。 */
export function shortRouteId(id: string): string {
  const rec = /^rec-([0-9a-f]{4})[0-9a-f]{8}-(all|[1-9][0-9]*)$/.exec(id)
  if (rec) return `#${rec[1]}-${rec[2] === 'all' ? '全' : rec[2]}`
  const hex = /^r-([0-9a-f]{6})[0-9a-f]+$/.exec(id)
  if (hex) return `#${hex[1]}`
  if (id.length <= 10) return id
  return `${id.slice(0, 6)}…${id.slice(-3)}`
}

/** 仅描述计划动作；自动值只用于显示，不写回航点。 */
export function altitudeAction(point: Pick<PlannedWaypoint, 'altitude_seconds' | 'altitude_mode'>) {
  const seconds = point.altitude_seconds
  if (!seconds || !Number.isFinite(seconds)) return null
  const duration = Math.abs(seconds)
  const mode: AltitudeMode = point.altitude_mode ?? (duration <= 3 ? 'smooth' : 'stop')
  const direction = seconds > 0 ? '上升' : '下降'
  const modeLabel = mode === 'smooth' ? '边飞边调' : '悬停调整'
  const movement = `${point.altitude_mode ? '手动' : '按时长'}：${modeLabel}`
  // 整秒标出十分位；旧航线更精细的时长原样显示，不能把 3.01 秒标成 3.0 秒。
  const numText = `${Number.isInteger(duration) ? duration.toFixed(1) : duration}秒`
  const secondsLabel = `${direction}${numText}`
  const tagLabel = `${direction}(${modeLabel}) ${numText}`
  return { direction, duration, mode, modeLabel, movement, secondsLabel, tagLabel, description: `${tagLabel}（${point.altitude_mode ? '手动' : '按时长'}）` }
}

/** TP 落地只起飞不爬升，爬升高度由起飞点的升降秒数决定。 */
interface DeparturePoint {
  must_reach?: boolean
  recording_gap_before?: boolean
  id: string
  altitude_seconds: number
  actions?: WaypointAction[]
  ground_arrival: boolean
}

export interface DepartureWarning {
  index: number
  pointId: string
  message: string
}

/**
 * 找出“下一段要飞、但本点升降没填正数”的起飞点：
 * - 航点 1（TP 出发点）后面直接飞行；
 * - 陆行结束的点（本点为陆行到达）后面接飞行段。
 * 这类点升降为 0 时角色起飞后贴地悬停，首段很容易撞地形。不阻止保存。
 */
export function departureAltitudeWarnings(points: readonly DeparturePoint[], route?: Pick<Route, 'id' | 'follow_mode' | 'actions_version'>): DepartureWarning[] {
  const warnings: DepartureWarning[] = []
  if (route?.actions_version === 1) return warnings
  for (let index = 0; index + 1 < points.length; index++) {
    const point = points[index]
    const takesOff = !points[index + 1].ground_arrival && (index === 0 || point.ground_arrival)
    if (!takesOff || point.altitude_seconds > 0) continue
    // 录制 w1 自有起飞动作；是否属于落点由运行时独立实测，不提示再填一遍爬升。
    const next = points[index + 1]
    if (index === 0 && route && isRecordedRoute(route) && next.id === 'w1' &&
        !next.must_reach && !next.recording_gap_before && next.altitude_seconds > 0 && !point.altitude_seconds) continue
    warnings.push({
      index,
      pointId: point.id,
      message:
        index === 0
          ? `航点 1 是 TP 出发点，后面直接飞行，但升降为 ${point.altitude_seconds} 秒：TP 落地后只起飞不爬升，请填写起飞爬升秒数（默认航线为 7 秒）。`
          : `航点 ${index + 1} 是陆行结束点，下一段要飞行，但升降为 ${point.altitude_seconds} 秒：请填写起飞后的爬升秒数。`,
    })
  }
  return warnings
}
