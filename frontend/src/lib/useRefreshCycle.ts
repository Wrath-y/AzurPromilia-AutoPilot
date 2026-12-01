import { useSyncExternalStore } from 'react'
import { cycleStart, watchRefreshCycle } from './refresh-cycle'

function subscribe(onChange: () => void) {
  const watcher = watchRefreshCycle(onChange, {
    now: () => Date.now(),
    schedule: (callback, delay) => window.setTimeout(callback, delay),
    cancel: (timer) => window.clearTimeout(timer as number),
  })
  // 后台页计时可能被节流；恢复可见/焦点后立即校准，不等待下一次HTTP响应。
  document.addEventListener('visibilitychange', watcher.check)
  window.addEventListener('focus', watcher.check)
  return () => {
    document.removeEventListener('visibilitychange', watcher.check)
    window.removeEventListener('focus', watcher.check)
    watcher.dispose()
  }
}

export function useRefreshCycle() {
  return useSyncExternalStore(subscribe, cycleStart, cycleStart)
}
