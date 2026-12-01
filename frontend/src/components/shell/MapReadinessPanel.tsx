import { ArrowRight, Download, Map, RefreshCw } from 'lucide-react'
import type { ReactNode } from 'react'
import { Panel } from './Panel'
import { Button } from '@/components/ui/button'
import type { useMapReadiness } from '@/lib/queries'
import { mapReadinessText } from '@/lib/map-readiness'
import { useUi } from '@/stores/ui'

/** 只替换页面内容，页面自身的草稿/离开保护hook仍保持挂载。 */
export function MapReadinessPanel({
  title,
  context,
  children,
}: {
  title: string
  context: ReturnType<typeof useMapReadiness>
  children?: ReactNode
}) {
  return (
    <Panel title={title}>
      <div className="rounded-2xl border border-primary/25 bg-gradient-to-b from-primary/[0.07] to-card p-5 text-center shadow-xs">
        <div className="mx-auto mb-3 grid size-11 place-items-center rounded-2xl bg-primary/15 text-primary">
          <Map className="size-5" />
        </div>
        <h2 className="text-sm font-semibold text-foreground">
          {context.status === 'error' ? '地图加载失败' : '请先下载地图'}
        </h2>
        <p
          role={context.status === 'error' ? 'alert' : 'status'}
          aria-label="地图目录状态"
          className="mt-1.5 text-xs leading-relaxed text-muted-foreground"
        >
          {mapReadinessText(context.status)}
          {context.error && <span className="mt-2 block text-destructive">{context.error.message}</span>}
        </p>
        <div className="mt-4 flex flex-col gap-2">
          <Button
            size="sm"
            className="w-full justify-center gap-1.5"
            onClick={async () => {
              await useUi.getState().setPage('settings')
              if (useUi.getState().page === 'settings') useUi.getState().setSettingsSection('resources')
            }}
          >
            <Download className="size-3.5" />
            <span>前往下载地图</span>
            <ArrowRight className="size-3.5" />
          </Button>
          {context.status === 'error' && (
            <Button variant="outline" size="sm" className="w-full justify-center gap-1.5" onClick={() => void context.retry()}>
              <RefreshCw className="size-3.5" />
              <span>重试加载</span>
            </Button>
          )}
        </div>
      </div>
      {children}
    </Panel>
  )
}
