/** 北京时间04:00对应UTC前一日20:00；计算不依赖浏览器所在时区。 */
export const cycleStart = (seconds = Date.now() / 1000) => Math.floor((seconds + 4 * 3600) / 86400) * 86400 - 4 * 3600

interface CycleClock {
  now: () => number
  schedule: (callback: () => void, delay: number) => unknown
  cancel: (timer: unknown) => void
}
/** 同周期不触发UI更新；最多每分钟校时一次，支持休眠恢复、时钟前跳/回拨。 */
export function watchRefreshCycle(onChange: (cycle: number) => void, clock: CycleClock) {
  let current = cycleStart(clock.now() / 1000)
  let timer: unknown
  let disposed = false
  const check = () => {
    if (disposed) return
    if (timer !== undefined) clock.cancel(timer)
    const now = clock.now()
    const next = cycleStart(now / 1000)
    if (next !== current) {
      current = next
      onChange(current)
    }
    const boundary = (next + 86400) * 1000
    timer = clock.schedule(check, Math.max(5, Math.min(60000, boundary - now + 5)))
  }
  check()
  return {
    check,
    dispose() {
      disposed = true
      if (timer !== undefined) clock.cancel(timer)
    },
  }
}
