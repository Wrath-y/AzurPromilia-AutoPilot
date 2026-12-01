export interface DesktopCloseState {
  busy: boolean
  dirty: boolean
  active: boolean
  recording?: 'recording' | 'stopped'
  connected: boolean
}
interface CloseDialogs {
  confirm: (message: string) => boolean | Promise<boolean>
  alert: (message: string) => void | Promise<unknown>
}
/** 确认阶段不清草稿；全部同意后才交给原生宿主停止与退出。 */
export async function confirmDesktopClose(state: DesktopCloseState, dialogs: CloseDialogs) {
  if (state.busy) {
    await dialogs.alert('操作正在提交，请完成后再关闭窗口。')
    return false
  }
  if (state.dirty && !(await dialogs.confirm('当前航线有未保存修改，关闭将丢弃。确认退出？'))) return false
  if (state.recording && !(await dialogs.confirm(state.recording === 'recording'
    ? '手飞录制仍在进行。关闭将停止录制，未保存的轨迹和按键记录将丢失。确认退出？'
    : '手飞录制已停止，退出后将无法再从本次录制生成草稿。确认退出？'))) return false
  if (
    (state.active || !state.connected) &&
    !(await dialogs.confirm(
      state.active
        ? '任务仍在运行或暂停，关闭将停止任务并退出。确认？'
        : '状态连接尚未就绪，无法确认任务状态。关闭将请求停止并退出，确认？',
    ))
  )
    return false
  return true
}

interface CloseBridgeOptions<TDraft> {
  readState: () => DesktopCloseState
  getDraft: () => TDraft
  clearDraft: () => void
  restoreDraft: (draft: TDraft) => void
  page: { inert: boolean }
  dialogs: CloseDialogs
}
/** 两阶段关窗：停止失败时恢复交互，原生销毁失败时连同草稿与撤销历史一起恢复。 */
export function createDesktopCloseBridge<TDraft>(options: CloseBridgeOptions<TDraft>) {
  let generation = 0
  let approved = false
  let committed = false
  let wasInert = false
  let backup: { draft: TDraft } | null = null
  return {
    async check() {
      if (approved) return true
      const token = generation
      const initial = options.readState()
      const originalDraft = options.getDraft()
      if (!(await confirmDesktopClose(initial, options.dialogs)) || token !== generation) return false
      const latest = options.readState()
      // 弹窗等待期间状态变动必须重新确认，不能用旧确认关闭新草稿/新启动的任务。
      if (
        latest.busy ||
        latest.dirty !== initial.dirty ||
        latest.active !== initial.active ||
        latest.recording !== initial.recording ||
        latest.connected !== initial.connected ||
        options.getDraft() !== originalDraft
      )
        return false
      backup = { draft: options.getDraft() }
      wasInert = options.page.inert
      options.page.inert = true
      approved = true
      return true
    },
    commit() {
      if (!approved || options.readState().busy) return false
      if (!committed) options.clearDraft()
      committed = true
      return true
    },
    cancel() {
      generation++
      if (!approved) return
      if (committed && backup) options.restoreDraft(backup.draft)
      options.page.inert = wasInert
      approved = false
      committed = false
      backup = null
    },
  }
}

/** 原生evaluate_js不能把Promise当布尔值；显式pending轮询仅在完成确认后返回true。 */
export function createClosePoller(bridge: {
  check: () => Promise<boolean>
  commit: () => boolean
  cancel: () => void
}) {
  let result: boolean | 'pending' | null = null
  let generation = 0
  return {
    check(): boolean | 'pending' {
      if (result === null) {
        result = 'pending'
        const token = generation
        void bridge.check().then(
          (accepted) => {
            if (token === generation) result = accepted
          },
          () => {
            if (token === generation) {
              bridge.cancel()
              result = false
            }
          },
        )
      }
      const decision = result
      if (decision === false) result = null
      return decision
    },
    commit: bridge.commit,
    cancel() {
      generation++
      result = null
      bridge.cancel()
    },
  }
}
