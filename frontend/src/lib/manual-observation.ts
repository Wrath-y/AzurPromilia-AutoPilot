import type { ManualObservationResponse, ManualPose } from './types'

export const MANUAL_POLL_MS = 180
export const MANUAL_TTL_MS = 3_600_000

/** 常驻坐标门控：切图/关闭/任务接管时清空，切后台编辑路线期间保留最近一次已确认坐标。 */
export class ManualPoseGate {
  current: ManualPose | null = null
  private scope = ''
  private captured = -Infinity
  private sequence = 0
  private observation = ''
  private retired = new Set<string>()
  private deadline = 0

  reset(scope: string, _now = Date.now()) {
    this.scope = scope
    this.current = null
    this.deadline = 0
  }

  read(scope: string, now = Date.now(), monotonic = performance.now()) {
    if (scope !== this.scope || !this.current || now >= this.current.expires_at_ms || monotonic >= this.deadline)
      return null
    return this.current
  }

  receive(response: ManualObservationResponse | undefined, mapId: string, scope: string,
    now = Date.now(), monotonic = performance.now()) {
    if (scope !== this.scope) this.reset(scope, now)
    const state = response?.observation, fix = state?.current
    const remaining = (fix?.expires_at_ms ?? 0) - now
    if (!response?.enabled || state?.status !== 'observing' || state.map_id !== mapId ||
        !fix || fix.map_id !== mapId || fix.observation_id !== state.observation_id ||
        !fix.observation_id || !['manual_sift', 'manual_bigmap'].includes(fix.source) ||
        !Number.isSafeInteger(fix.frame_seq) || fix.frame_seq < 1 ||
        ![fix.x, fix.y, fix.captured_at, fix.expires, fix.expires_at_ms].every(Number.isFinite) ||
        (fix.heading !== null && !Number.isFinite(fix.heading)) ||
        remaining <= 0 || remaining > MANUAL_TTL_MS + 60_000) {
      this.current = null
      return null
    }
    if (this.retired.has(fix.observation_id)) {
      this.current = null
      return null
    }
    if (fix.captured_at <= this.captured || (fix.observation_id === this.observation && fix.frame_seq <= this.sequence)) {
      return this.current?.observation_id === fix.observation_id ? this.read(scope, now, monotonic) : null
    }
    if (this.observation && this.observation !== fix.observation_id) {
      this.retired.add(this.observation)
      if (this.retired.size > 128) this.retired.delete(this.retired.values().next().value!)
    }
    this.captured = fix.captured_at
    this.sequence = fix.frame_seq
    this.observation = fix.observation_id
    this.deadline = monotonic + remaining
    this.current = { ...fix }
    return this.current
  }
}
