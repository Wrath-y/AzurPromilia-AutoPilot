import { Minus, Square, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { api } from '@/lib/api'
import { useHealth, useWindowCommand } from '@/lib/queries'

/** 仅原生宿主显示；使用 Win32 原生 WM_NCLBUTTONDOWN 拖动，避免 pywebview JS 拖动状态久用后卡死。 */
export function DesktopTitleBar() {
  const health = useHealth()
  const command = useWindowCommand()
  if (!health.data?.native_window) return null
  return (
    <header className="flex h-8 shrink-0 items-center bg-chrome text-xs" data-desktop-titlebar>
      <div
        className="h-full min-w-0 flex-1 select-none"
        aria-hidden="true"
        onMouseDown={(e) => {
          if (e.button === 0 && e.detail === 1) {
            e.preventDefault()
            void api.windowCommand('drag').catch(() => {})
          }
        }}
        onDoubleClick={() => command.mutate('maximize')}
      />
      <div className="flex h-full items-center">
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label="最小化窗口"
          disabled={command.isPending}
          onClick={() => command.mutate('minimize')}
        >
          <Minus className="size-3.5" />
        </Button>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label="最大化或还原窗口"
          disabled={command.isPending}
          onClick={() => command.mutate('maximize')}
        >
          <Square className="size-3" />
        </Button>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label="关闭窗口"
          className="hover:bg-destructive/15 hover:text-destructive"
          disabled={command.isPending}
          onClick={() => command.mutate('close')}
        >
          <X className="size-3.5" />
        </Button>
      </div>
      {command.error && (
        <span role="alert" className="px-2 text-destructive">
          {command.error.message}
        </span>
      )}
    </header>
  )
}
