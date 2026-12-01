const SPEED = 24
const END_PAUSE = 1500

/** 结果条溢出时往返滚动；暂停保留位置与端点停留时间，不触发 React 渲染。 */
export function watchPatrolResultScroll(area: HTMLElement, reducedMotion: boolean) {
  const doc = area.ownerDocument
  const view = doc.defaultView
  if (!view) return () => {}
  const motion = view.matchMedia('(prefers-reduced-motion: reduce)')
  let frame: number | null = null
  let previous: number | null = null
  let remainingPause = END_PAUSE
  let direction = 1
  let position = 0
  let limit = 0
  let running = false
  let disposed = false

  const stop = () => {
    running = false
    if (frame !== null) view.cancelAnimationFrame(frame)
    frame = null
    previous = null
  }
  const tick = (time: number) => {
    if (!running) return
    const elapsed = previous === null ? 0 : time - previous
    previous = time
    const moving = Math.max(0, elapsed - remainingPause)
    remainingPause = Math.max(0, remainingPause - elapsed)
    if (moving > 0) {
      // 保留小数位移，避免宿主将每帧不足 1px 的 scrollLeft 舍入后停滞。
      position = Math.max(0, Math.min(limit, position + (direction * SPEED * moving) / 1000))
      area.scrollLeft = position
      if ((direction === 1 && position >= limit) || (direction === -1 && position <= 0)) {
        direction *= -1
        remainingPause = END_PAUSE
      }
    }
    frame = view.requestAnimationFrame(tick)
  }
  const sync = () => {
    stop()
    if (disposed || limit <= 0 || reducedMotion || motion.matches || doc.hidden || area.matches(':hover, :focus-within'))
      return
    position = Math.max(0, Math.min(limit, area.scrollLeft))
    running = true
    frame = view.requestAnimationFrame(tick)
  }
  const reset = () => {
    if (disposed) return
    limit = area.clientWidth > 0 ? Math.max(0, area.scrollWidth - area.clientWidth) : 0
    area.scrollLeft = 0
    direction = 1
    remainingPause = END_PAUSE
    sync()
  }
  const interactions = ['mouseenter', 'mouseleave', 'focus', 'blur'] as const
  for (const event of interactions) area.addEventListener(event, sync)
  doc.addEventListener('visibilitychange', sync)
  motion.addEventListener('change', sync)
  const resize = new view.ResizeObserver(reset)
  resize.observe(area)
  reset()

  return () => {
    disposed = true
    stop()
    resize.disconnect()
    for (const event of interactions) area.removeEventListener(event, sync)
    doc.removeEventListener('visibilitychange', sync)
    motion.removeEventListener('change', sync)
  }
}
