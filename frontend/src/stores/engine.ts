import { create } from 'zustand'
import type { ActivePatrolPlan, Snapshot } from '@/lib/types'

type TrackFix = NonNullable<Snapshot['input_track_pose']>
/** 仅供地图显示的因果投影；snapshot 始终保留源帧坐标，不向控制/定位回写。 */
interface TrackDisplay extends TrackFix {
  token: string
}

/** 引擎实时状态：只由 WebSocket（useEngineStream）写入，组件只读。 */
interface EngineState {
  connected: boolean
  snapshot: Snapshot
  trackDisplay: TrackDisplay | null
  /** 任务起止/elapsed回零的显示代次；输入轨另用源 run_id/pose_token 身份。 */
  runGeneration: number
  lastRun: Snapshot | null
  bootStage: string
  bootError: string
  /** 收到 snapshot 时的本地时间，用于在两次推送之间本地推算 elapsed */
  receivedAt: number
  setConnected: (v: boolean) => void
  setSnapshot: (s: Snapshot) => void
  setBoot: (stage: string, error: string) => void
}

const EMPTY: Snapshot = {
  phase: '连接中',
  running: false,
  paused: false,
  enabled: false,
  info: {},
  elapsed: 0,
  boot_error: '',
}
const poseInfoKeys = ['当前坐标', '当前朝向', '镜头先验', '位置来源', '定位误差']

function withoutTrackFix(snapshot: Snapshot): Snapshot {
  if (!('input_track_pose' in snapshot)) return snapshot
  const info = { ...snapshot.info }
  for (const key of poseInfoKeys) delete info[key]
  return { ...snapshot, input_track_pose: null, info }
}

const active = (s: Snapshot) => s.enabled || s.running || s.paused
const matchesPlan = (plan: ActivePatrolPlan | null | undefined, fix: TrackFix) =>
  plan === undefined || (plan?.run_id === fix.run_id && plan.map_id === fix.map_id && plan.route_id === fix.route_id)
const samePlan = (a: ActivePatrolPlan, b?: ActivePatrolPlan) => b && a.run_id === b.run_id && a.map_id === b.map_id &&
  a.route_id === b.route_id && a.name === b.name && a.coverage_radius_units === b.coverage_radius_units &&
  (a.scan_pulses?.length ?? 0) === (b.scan_pulses?.length ?? 0) &&
  a.waypoints.length === b.waypoints.length && a.waypoints.every((p, i) => p.x === b.waypoints[i].x && p.y === b.waypoints[i].y &&
    p.ground_arrival === b.waypoints[i].ground_arrival && p.recording_gap_before === b.waypoints[i].recording_gap_before)

export const useEngine = create<EngineState>((set, get) => {
  let expiry: ReturnType<typeof setTimeout> | undefined
  // 水位与短窗分开：撤点、暂停、切图/路线和重连不能让已消费的源帧重新入窗。
  let capturedWatermark = -Infinity
  let sequenceWatermark = 0
  let acceptedScope = ''
  let acceptedRun = ''
  const retiredScopes = new Set<string>()
  const retiredRuns = new Set<string>()
  let scope = ''
  let samples: TrackFix[] = []
  const resetDisplay = () => {
    clearTimeout(expiry)
    expiry = undefined
    samples = []
    scope = ''
  }
  const expire = (token: string, deadline: number) => {
    expiry = setTimeout(() => {
      if (get().trackDisplay?.token !== token) return
      if (Date.now() < deadline) { expire(token, deadline); return }
      resetDisplay()
      set((state) => ({ snapshot: withoutTrackFix(state.snapshot), trackDisplay: null }))
    }, Math.max(0, deadline - Date.now()))
  }
  return {
    connected: false,
    snapshot: EMPTY,
    trackDisplay: null,
    runGeneration: 0,
    lastRun: null,
    bootStage: '',
    bootError: '',
    receivedAt: 0,
    setConnected: (connected) => {
      if (!connected) resetDisplay()
      set((state) => ({
        connected,
        // 重连后必须等待新快照；不能用上一条 WebSocket 连接提供的恢复令牌或位姿。
        ...(!connected ? { snapshot: { ...withoutTrackFix(state.snapshot), patrol: null, recovery: undefined, recovery_reason: undefined }, trackDisplay: null } : {}),
      }))
    },
    setSnapshot: (incoming) => {
      const previous = get()
      let snapshot = incoming
      const plan = incoming.patrol?.active_plan
      const previousPlan = previous.snapshot.patrol?.active_plan
      // WS 重复携带同一冻结路线；保留引用，定位更新时不重建计划图层。
      if (plan && previousPlan && samePlan(plan, previousPlan)) {
        snapshot = { ...incoming, patrol: { ...incoming.patrol!, active_plan: previousPlan } }
      }
      const scopePlan = 'patrol' in incoming ? plan ?? null : undefined
      let trackDisplay = previous.trackDisplay
      if (trackDisplay && trackDisplay.expires_at_ms <= Date.now()) {
        resetDisplay()
        trackDisplay = null
      }
      const sourceFix = snapshot.input_track_pose
      const sourceScope = sourceFix ? JSON.stringify([sourceFix.source, sourceFix.run_id, sourceFix.map_id, sourceFix.route_id, sourceFix.pose_token]) : ''
      const identified = sourceFix && sourceFix.source === 'input_track_sift' && typeof sourceFix.run_id === 'string' && sourceFix.run_id.length > 0 &&
        typeof sourceFix.pose_token === 'string' && sourceFix.pose_token.length > 0 && Number.isSafeInteger(sourceFix.frame_seq) && sourceFix.frame_seq > 0 &&
        matchesPlan(scopePlan, sourceFix)
      const freshSource = identified && sourceFix.captured_at > capturedWatermark && !retiredScopes.has(sourceScope) && !retiredRuns.has(sourceFix.run_id) &&
        (sourceScope !== acceptedScope || sourceFix.frame_seq > sequenceWatermark)
      const newRun = active(snapshot) && (!active(previous.snapshot) ||
        (plan && previousPlan && plan.run_id !== previousPlan.run_id) ||
        (freshSource && acceptedRun !== '' && sourceFix.run_id !== acceptedRun) ||
        ((!('input_track_pose' in snapshot) || freshSource) && Number.isFinite(snapshot.elapsed) && snapshot.elapsed < previous.snapshot.elapsed))
      const runGeneration = previous.runGeneration + Number(newRun)
      if (newRun) { resetDisplay(); trackDisplay = null }
      if ('input_track_pose' in snapshot) {
        const fix = snapshot.input_track_pose
        const running = snapshot.running && !snapshot.paused && snapshot.enabled && !snapshot.recording_active
        const remaining = (fix?.expires_at_ms ?? 0) - Date.now()
        const valid = fix && fix.source === 'input_track_sift' && typeof fix.run_id === 'string' && fix.run_id.length > 0 &&
          typeof fix.pose_token === 'string' && fix.pose_token.length > 0 && typeof fix.map_id === 'string' && fix.map_id.length > 0 &&
          typeof fix.route_id === 'string' && fix.route_id.length > 0 && Number.isSafeInteger(fix.frame_seq) && fix.frame_seq > 0 &&
          fix.route_id === snapshot.info['当前航线'] && matchesPlan(scopePlan, fix) &&
          [fix.x, fix.y, fix.captured_at, fix.uncertainty_world, fix.expires_at_ms].every(Number.isFinite) &&
          fix.uncertainty_world >= 0 && (fix.heading === null || Number.isFinite(fix.heading))
        if (!running || !valid) {
          resetDisplay()
          trackDisplay = null
          snapshot = withoutTrackFix(snapshot)
        } else if (retiredRuns.has(fix.run_id) || retiredScopes.has(sourceScope) || fix.captured_at <= capturedWatermark ||
            (sourceScope === acceptedScope && fix.frame_seq <= sequenceWatermark)) {
          // 同帧重复/倒序不更新坐标、方向、短窗或绝对 TTL；已撤下的 token 也不复活。
          const accepted = previous.snapshot.input_track_pose
          if (trackDisplay && accepted && matchesPlan(scopePlan, accepted) && accepted.expires_at_ms > Date.now()) {
            const info: Snapshot['info'] = { ...snapshot.info, 当前航线: accepted.route_id }
            for (const key of poseInfoKeys) {
              delete info[key]
              if (key in previous.snapshot.info) info[key] = previous.snapshot.info[key]
            }
            snapshot = { ...snapshot, input_track_pose: accepted, info }
          } else {
            resetDisplay()
            trackDisplay = null
            snapshot = withoutTrackFix(snapshot)
          }
        } else if (remaining <= 0 || remaining > 450) {
          resetDisplay()
          trackDisplay = null
          snapshot = withoutTrackFix(snapshot)
        } else {
          capturedWatermark = fix.captured_at
          if (acceptedScope && acceptedScope !== sourceScope) retiredScopes.add(acceptedScope)
          if (acceptedRun && acceptedRun !== fix.run_id) retiredRuns.add(acceptedRun)
          acceptedScope = sourceScope
          acceptedRun = fix.run_id
          sequenceWatermark = fix.frame_seq
          const nextScope = JSON.stringify([runGeneration, sourceScope])
          if (scope !== nextScope) { resetDisplay(); scope = nextScope }
          // 只用最近 240ms 的至多四个已接受原始点；凸组合不外推，也不读取/投影计划线。
          samples = [...samples.filter(p => fix.captured_at - p.captured_at <= .24), fix].slice(-4)
          let x = 0, y = 0, weight = 0
          for (const point of samples) {
            const w = Math.exp((point.captured_at - fix.captured_at) / .08)
            x += point.x * w; y += point.y * w; weight += w
          }
          let dx = x / weight - fix.x, dy = y / weight - fix.y
          const distance = Math.hypot(dx, dy), bound = Math.min(4, fix.uncertainty_world * .6)
          if (distance > bound) { dx *= bound / distance; dy *= bound / distance }
          const token = JSON.stringify([nextScope, fix.frame_seq, fix.captured_at])
          trackDisplay = { ...fix, x: fix.x + dx, y: fix.y + dy, token }
          clearTimeout(expiry)
          expire(token, fix.expires_at_ms)
        }
      } else {
        // 普通 AA 保留原有 info 估计/镜头先验语义，不进入输入轨显示窗。
        resetDisplay()
        trackDisplay = null
      }
      set({
        snapshot, trackDisplay, runGeneration,
        receivedAt: performance.now(),
        lastRun: active(snapshot) ? withoutTrackFix(snapshot) : previous.lastRun,
      })
    },
    setBoot: (bootStage, bootError) => set({ bootStage, bootError }),
  }
})
