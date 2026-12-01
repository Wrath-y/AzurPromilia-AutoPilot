export interface DialogRequest {
  id: number
  title: string
  message: string
  kind: 'confirm' | 'alert'
  confirmText: string
  cancelText: string
}
interface PendingDialog {
  request: DialogRequest
  resolve: (accepted: boolean) => void
}
let sequence = 0
let current: PendingDialog | null = null
const queue: PendingDialog[] = []
const listeners = new Set<() => void>()
const notify = () => listeners.forEach((listener) => listener())
export const getDialog = () => current?.request ?? null
export const hasDialog = () => current !== null
export const subscribeDialogs = (listener: () => void) => {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}
/** 业务确认使用同一主题弹窗，串行排队；取消从不触发调用者的写操作。 */
export function confirmAction(message: string, options: Partial<Omit<DialogRequest, 'id' | 'message'>> = {}) {
  return new Promise<boolean>((resolve) => {
    const pending = {
      request: {
        id: ++sequence,
        title: '确认操作',
        message,
        kind: 'confirm' as const,
        confirmText: '确认',
        cancelText: '取消',
        ...options,
      },
      resolve,
    }
    if (current) queue.push(pending)
    else {
      current = pending
      notify()
    }
  })
}
export const showMessage = (message: string) =>
  confirmAction(message, { kind: 'alert', title: '提示', confirmText: '知道了' })
export function finishDialog(id: number, accepted: boolean) {
  if (!current || current.request.id !== id) return
  const completed = current
  current = queue.shift() ?? null
  notify()
  completed.resolve(accepted)
}
