import { useEffect } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { isTaskActive } from './patrol-state'
import { refreshConfigSchema, refreshLiveData } from './queries'
import { wsUrl } from './api'
import type { ServerEvent } from './types'
import { useEngine } from '@/stores/engine'

/** 连接 /api/ws，把引擎事件写进 useEngine；断线指数退避重连（最长 5s）。 */
export function useEngineStream() {
  const qc = useQueryClient()
  useEffect(() => {
    let socket: WebSocket | null = null
    let retry = 0
    let timer: number | undefined
    let disposed = false
    const { setConnected, setSnapshot, setBoot } = useEngine.getState()

    const connect = () => {
      const active = new WebSocket(wsUrl())
      let realTaskSeen = false
      socket = active
      active.onopen = () => {
        if (disposed || socket !== active) return
        retry = 0
        setConnected(true)
        refreshLiveData(qc)
      }
      active.onmessage = (ev) => {
        if (disposed || socket !== active) return
        let msg: ServerEvent
        try {
          msg = JSON.parse(ev.data)
        } catch {
          return
        }
        if (msg.type === 'state') {
          const wasActive = isTaskActive(useEngine.getState().snapshot)
          setSnapshot(msg.data)
          if (wasActive !== isTaskActive(msg.data)) refreshLiveData(qc)
          // 初始化快照没有 recording_active；首个真实任务快照也补偿错过的就绪事件。
          if (!realTaskSeen && typeof msg.data.recording_active === 'boolean') {
            realTaskSeen = true
            void refreshConfigSchema(qc)
          }
        } else if (msg.type === 'boot') {
          setBoot(msg.stage, msg.error)
        } else if (msg.type === 'config_changed') {
          void refreshConfigSchema(qc)
        }
      }
      active.onclose = () => {
        if (disposed || socket !== active) return
        socket = null
        setConnected(false)
        timer = window.setTimeout(connect, Math.min(5000, 300 * 2 ** retry++))
      }
    }
    connect()
    return () => {
      disposed = true
      window.clearTimeout(timer)
      socket?.close()
      setConnected(false)
    }
  }, [qc])
}
