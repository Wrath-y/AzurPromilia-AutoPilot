import { Minus, Square, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useHealth, useWindowCommand } from '@/lib/queries'

/** 仅原生宿主显示；只允许标题空白区拖动，地图与表单不会拖动整个窗口。 */
export function DesktopTitleBar() {
  const health = useHealth()
  const command = useWindowCommand()
  if (!health.data?.native_window) return null
  return (
    <header className="flex h-8 shrink-0 items-center bg-chrome text-xs" data-desktop-titlebar>
      <div className="pywebview-drag-region h-full min-w-0 flex-1 select-none" aria-hidden="true" />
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
