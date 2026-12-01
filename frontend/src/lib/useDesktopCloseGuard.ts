import { useEffect } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { useRouteDraft } from '@/stores/routeDraft'
import { useEngine } from '@/stores/engine'
import { isTaskActive } from './patrol-state'
import { recordingKey } from './queries'
import type { ManualRecording } from './types'
import { createDesktopCloseBridge, createClosePoller } from './desktop-close-state'
import { confirmAction, showMessage } from './dialogs'

declare global {
  interface Window {
    __kiboDesktopCloseCheck?: () => boolean | 'pending'
    __kiboDesktopCloseCommit?: () => boolean
    __kiboDesktopCloseCancel?: () => void
  }
}
/** 原生关窗桥接，不发送引擎命令；停止仍由受信任的宿主退出流程完成。 */
export function useDesktopCloseGuard() {
  const qc = useQueryClient()
  useEffect(() => {
    const core = createDesktopCloseBridge({
      readState: () => {
        const draft = useRouteDraft.getState()
        const engine = useEngine.getState()
        const cached = qc.getQueryData<ManualRecording>(recordingKey)?.status
        return {
          recording: engine.snapshot.recording_active || cached === 'recording' ? 'recording' : cached === 'stopped' ? 'stopped' : undefined,
          // 关闭按钮自己的宿主POST不属于草稿/配置写入，不能阻止自己的关窗握手。
          busy:
            draft.saving ||
            qc.isMutating({ predicate: (mutation) => mutation.options.mutationKey?.[0] !== 'desktop-window' }) > 0,
          dirty: draft.anyDirty(),
          active: isTaskActive(engine.snapshot),
          connected: engine.connected,
        }
      },
      getDraft: useRouteDraft.getState,
      clearDraft: () => useRouteDraft.getState().clearAll(),
      restoreDraft: (draft) => useRouteDraft.setState(draft),
      page: document.body,
      dialogs: { confirm: confirmAction, alert: showMessage },
    })
    const bridge = createClosePoller({
      ...core,
      check: () => {
        // 原生Alt+F4不先触发表单失焦；先提交有效本地输入/保留无效文本，再取关闭快照。
        const active = document.activeElement
        if (active instanceof HTMLInputElement || active instanceof HTMLTextAreaElement) active.blur()
        return core.check()
      },
    })
    // inert不屏蔽window监听器；捕获阶段拦住快捷键，防止停机握手期间改写草稿。
    const blockKeys = (event: KeyboardEvent) => {
      if (!document.body.inert) return
      event.preventDefault()
      event.stopImmediatePropagation()
    }
    // 即使切走录制面板，刷新/关闭浏览器也不能静默丢掉会话。原生已确认时不重复询问。
    const beforeUnload = (event: BeforeUnloadEvent) => {
      const status = qc.getQueryData<ManualRecording>(recordingKey)?.status
      if (!document.body.inert && (useRouteDraft.getState().anyDirty() || useRouteDraft.getState().saving || status === 'recording' || status === 'stopped' || useEngine.getState().snapshot.recording_active || qc.isMutating({ mutationKey: ['recording-command'] }))) {
        event.preventDefault()
        event.returnValue = ''
      }
    }
    window.addEventListener('beforeunload', beforeUnload)
    window.addEventListener('keydown', blockKeys, true)
    window.__kiboDesktopCloseCheck = bridge.check
    window.__kiboDesktopCloseCommit = bridge.commit
    window.__kiboDesktopCloseCancel = bridge.cancel
    return () => {
      if (window.__kiboDesktopCloseCheck === bridge.check) {
        delete window.__kiboDesktopCloseCheck
        delete window.__kiboDesktopCloseCommit
        delete window.__kiboDesktopCloseCancel
      }
      window.removeEventListener('beforeunload', beforeUnload)
      window.removeEventListener('keydown', blockKeys, true)
      bridge.cancel()
    }
  }, [qc])
}
