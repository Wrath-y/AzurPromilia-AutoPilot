import { useRef, useSyncExternalStore } from 'react'
import { AlertDialog } from 'radix-ui'
import { Button } from './button'
import { finishDialog, getDialog, subscribeDialogs } from '@/lib/dialogs'

/** Portal与所有页面共享语义主题；默认焦点在取消，外部点击不会误确认。 */
export function DialogHost() {
  const request = useSyncExternalStore(subscribeDialogs, getDialog, () => null)
  const restoreFocus = useRef<HTMLElement | null>(null)
  const lastId = useRef<number | null>(null)
  if (request && lastId.current !== request.id) {
    if (!lastId.current) restoreFocus.current = document.activeElement as HTMLElement | null
    lastId.current = request.id
  }
  return (
    <AlertDialog.Root
      open={!!request}
      onOpenChange={(open) => {
        if (!open && request) finishDialog(request.id, false)
      }}
    >
      {request && (
        <AlertDialog.Portal>
          <AlertDialog.Overlay className="fixed inset-0 z-[2200] bg-foreground/25 dark:bg-background/75" />
          <AlertDialog.Content
            key={request.id}
            data-themed-dialog
            className="fixed top-1/2 left-1/2 z-[2201] w-[min(420px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 rounded-2xl border bg-card p-6 text-card-foreground shadow-2xl outline-none"
            onCloseAutoFocus={(event) => {
              event.preventDefault()
              if (getDialog()) return
              lastId.current = null
              if (restoreFocus.current?.isConnected) restoreFocus.current.focus({ preventScroll: true })
            }}
          >
            <AlertDialog.Title className="text-base font-semibold">{request.title}</AlertDialog.Title>
            <AlertDialog.Description className="mt-3 text-sm leading-relaxed whitespace-pre-line text-muted-foreground">
              {request.message}
            </AlertDialog.Description>
            <div className="mt-6 flex justify-end gap-2">
              {request.kind === 'confirm' && (
                <AlertDialog.Cancel asChild>
                  <Button variant="outline" data-dialog-cancel onClick={() => finishDialog(request.id, false)}>
                    {request.cancelText}
                  </Button>
                </AlertDialog.Cancel>
              )}
              <AlertDialog.Action asChild>
                <Button data-dialog-confirm onClick={() => finishDialog(request.id, true)}>
                  {request.confirmText}
                </Button>
              </AlertDialog.Action>
            </div>
          </AlertDialog.Content>
        </AlertDialog.Portal>
      )}
    </AlertDialog.Root>
  )
}
