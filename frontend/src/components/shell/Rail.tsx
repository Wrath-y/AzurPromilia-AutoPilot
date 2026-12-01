import { Compass, Globe, History, Mountain, Palette, PanelLeftClose, PanelLeftOpen, Route, Settings, Sparkles, Sprout } from 'lucide-react'
import type { ComponentType } from 'react'
import { Tip } from '@/components/ui/tooltip'
import { cn } from '@/lib/utils'
import { useHealth } from '@/lib/queries'
import { runtimePresentation } from '@/lib/patrol-state'
import { PRODUCT_NAME } from '@/lib/product'
import { useEngine } from '@/stores/engine'
import { RuntimeTools } from '@/features/patrol/RuntimeTools'
import { type Page, useUi } from '@/stores/ui'
import { BrandMark } from './BrandMark'
import { BrandWordmark } from './BrandWordmark'

type Icon = ComponentType<{ className?: string; strokeWidth?: number }>
const GROUPS: { title: string; items: { page: Page; label: string; icon: Icon }[] }[] = [
  {
    title: '工作台',
    items: [
      { page: 'patrol', label: '巡航', icon: Compass },
      { page: 'routes', label: '线路', icon: Route },
      { page: 'routehub', label: '线路库', icon: Globe },
      { page: 'terrain3d', label: '地形', icon: Mountain },
      { page: 'discoveries', label: '发现', icon: Sparkles },
      { page: 'gathering', label: '采集', icon: Sprout },
      { page: 'history', label: '记录', icon: History },
    ],
  },
  {
    title: '偏好',
    items: [
      { page: 'appearance', label: '外观', icon: Palette },
      { page: 'settings', label: '设置', icon: Settings },
    ],
  },
]

/** 导航：展开 220px（分组 + 文字），收起 64px（图标轨 + 悬停提示）。底部常驻运行状态卡。 */
export function Rail() {
  const { page, setPage, navCollapsed: mini, toggleNav, showTerrain3D } = useUi()

  const item = (p: Page, label: string, Icon: Icon) => {
    const active = page === p
    const button = (
      <button
        key={p}
        onClick={() => setPage(p)}
        aria-current={active ? 'page' : undefined}
        aria-label={mini ? label : undefined}
        className={cn(
          'flex h-9 w-full items-center gap-3 rounded-xl border px-3 text-sm transition-colors outline-none',
          'focus-visible:ring-[3px] focus-visible:ring-ring',
          mini && 'justify-center px-0',
          active
            ? 'border-border/70 bg-card font-medium text-foreground shadow-xs'
            : 'border-transparent text-muted-foreground hover:bg-accent/70 hover:text-foreground',
        )}
      >
        <Icon className={cn('size-[18px] shrink-0', active && 'text-primary')} strokeWidth={active ? 2.2 : 1.8} />
        {!mini && <span className="truncate">{label}</span>}
      </button>
    )
    return mini ? (
      <Tip key={p} content={label} side="right">
        {button}
      </Tip>
    ) : (
      button
    )
  }

  return (
    <nav
      aria-label="主导航"
      className={cn(
        'flex h-full shrink-0 flex-col bg-chrome pt-1 pb-3 transition-[width] duration-200 motion-reduce:transition-none',
        mini ? 'w-16 px-2' : 'w-[220px] px-3',
      )}
    >
      <div className={cn('mb-4 flex h-12 shrink-0 items-center gap-2', mini ? 'justify-center' : 'px-0.5')}>
        {mini ? (
          <Tip content="展开侧栏" side="right">
            <button
              type="button"
              onClick={toggleNav}
              aria-label="展开侧栏"
              aria-expanded={false}
              className="group relative grid size-12 shrink-0 place-items-center rounded-lg outline-none hover:bg-accent focus-visible:ring-[3px] focus-visible:ring-ring"
            >
              <span
                aria-hidden="true"
                className="transition-opacity duration-150 group-hover:opacity-0 group-focus-visible:opacity-0 motion-reduce:transition-none"
              >
                <BrandMark size={44} />
              </span>
              <PanelLeftOpen
                aria-hidden="true"
                strokeWidth={1.8}
                className="absolute size-[18px] text-foreground opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-visible:opacity-100 motion-reduce:transition-none"
              />
            </button>
          </Tip>
        ) : (
          <>
            <BrandMark size={46} className="shrink-0" />
            <div className="min-w-0 flex-1" title={PRODUCT_NAME}>
              <BrandWordmark className="max-w-[120px]" />
            </div>
            <CollapseButton icon={PanelLeftClose} onClick={toggleNav} label="收起侧栏" />
          </>
        )}
      </div>

      <div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto">
        {GROUPS.map((g) => (
          <div key={g.title} className="flex flex-col gap-0.5">
            {!mini && <div className="px-3 pb-1.5 text-xs text-muted-foreground">{g.title}</div>}
            {mini && g !== GROUPS[0] && <div className="mx-3 mb-2 h-px bg-border" />}
            {g.items
              .filter((n) => n.page !== 'terrain3d' || showTerrain3D)
              .map((n) => item(n.page, n.label, n.icon))}
          </div>
        ))}
      </div>

      <StatusCard mini={mini} />
    </nav>
  )
}

function CollapseButton({ icon: Icon, onClick, label }: { icon: Icon; onClick: () => void; label: string }) {
  return (
    <Tip content={label} side="right">
      <button
        onClick={onClick}
        aria-label={label}
        className="grid size-8 shrink-0 place-items-center rounded-lg text-muted-foreground transition-colors outline-none hover:bg-accent hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring"
      >
        <Icon className="size-[18px]" strokeWidth={1.8} />
      </button>
    </Tip>
  )
}

/** 底部状态卡：展开时是「状态点 + 文案 + 工具按钮」，收起时只剩竖排图标。 */
function StatusCard({ mini }: { mini: boolean }) {
  return (
    <div
      className={cn('flex shrink-0 border-t pt-3', mini ? 'flex-col items-center gap-2' : 'items-center gap-1 px-1')}
    >
      <EngineDot mini={mini} />
      <div className={cn('flex', mini ? 'flex-col items-center gap-1' : 'items-center gap-0.5')}>
        <RuntimeTools />
      </div>
    </div>
  )
}

function EngineDot({ mini }: { mini: boolean }) {
  const { connected, snapshot, bootError } = useEngine()
  const mode = runtimePresentation(useHealth().data?.simulate)
  const error = snapshot.boot_error || bootError
  const [cls, text, short] = !connected
    ? ['bg-muted-foreground/50', '未连接后端', '未连接']
    : error
      ? ['bg-destructive', `引擎异常：${error}`, '引擎异常']
      : mode.kind === 'demo'
        ? [
            'bg-warning',
            snapshot.running
              ? '界面演示运行中（未连接游戏）'
              : snapshot.paused
                ? '界面演示已暂停（未连接游戏）'
                : '界面演示待机（未连接游戏）',
            snapshot.running ? '演示运行中' : snapshot.paused ? '演示已暂停' : '界面演示',
          ]
        : mode.kind === 'unknown'
          ? ['bg-warning', '尚未确认运行模式', '模式未知']
          : snapshot.running
            ? ['bg-primary animate-pulse', '巡航中', '巡航中']
            : snapshot.paused
              ? ['bg-warning', '已暂停', '已暂停']
              : ['bg-primary/40', `引擎${snapshot.phase}`, `引擎${snapshot.phase}`]
  return (
    <Tip content={text} side="right">
      <span
        className={cn(
          'flex items-center gap-2.5 rounded-lg outline-none focus-visible:ring-[3px] focus-visible:ring-ring',
          mini ? 'size-8 justify-center' : 'h-8 min-w-0 flex-1 px-2',
        )}
        role="status"
        aria-label={text}
        tabIndex={0}
      >
        <span className={cn('size-2.5 shrink-0 rounded-full', cls)} />
        {!mini && (
          <span aria-hidden className="truncate text-[13px] font-medium">
            {short}
          </span>
        )}
      </span>
    </Tip>
  )
}
