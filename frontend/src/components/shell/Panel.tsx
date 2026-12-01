import { PanelRightClose } from 'lucide-react'
import type { ReactNode } from 'react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { useUi } from '@/stores/ui'

/** 地图页右侧的任务面板外框：标题区 + 可滚动正文 + 可选的吸底操作区（DESIGN.md §3）。 */
export function Panel({
  title,
  subtitle,
  actions,
  footer,
  children,
  scrollBody = true,
  headerClassName,
  footerClassName,
}: {
  title: string
  subtitle?: ReactNode
  actions?: ReactNode
  footer?: ReactNode
  children: ReactNode
  scrollBody?: boolean
  headerClassName?: string
  footerClassName?: string
}) {
  const setPanelOpen = useUi((s) => s.setPanelOpen)
  return (
    <div className="flex h-full flex-col">
      <header className={cn('flex shrink-0 items-start gap-2 px-5 pt-6 pb-4', headerClassName)}>
        <div className="min-w-0 flex-1">
          <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
          {subtitle && <div className="mt-0.5 text-[13px] text-muted-foreground">{subtitle}</div>}
        </div>
        {actions}
        <Button variant="ghost" size="icon-sm" aria-label="收起面板" onClick={() => setPanelOpen(false)}>
          <PanelRightClose />
        </Button>
      </header>
      <div className={cn('min-h-0 flex-1', scrollBody ? 'overflow-y-auto px-5 pb-5' : 'flex flex-col overflow-hidden')}>
        {children}
      </div>
      {footer && <footer className={cn('shrink-0 border-t px-5 py-4', footerClassName)}>{footer}</footer>}
    </div>
  )
}

/** 面板里的分节：小标题 + 右侧附加操作。分节之间用间距区分，不再层层套卡片。 */
export function Section({
  title,
  aside,
  className,
  children,
}: {
  title: ReactNode
  aside?: ReactNode
  className?: string
  children: ReactNode
}) {
  return (
    <section className={cn('mt-6 first:mt-0', className)}>
      <div className="mb-2.5 flex min-h-7 items-center gap-2">
        <h2 className="flex-1 text-[13px] font-medium text-muted-foreground">{title}</h2>
        {aside}
      </div>
      {children}
    </section>
  )
}
