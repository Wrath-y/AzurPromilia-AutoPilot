import { useLayoutEffect, useRef, type ReactNode } from 'react'
import { ArrowDown, ArrowUp, Footprints, GripVertical, Plane, Plus } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Segmented } from '@/components/ui/segmented'
import type { Route, Waypoint } from '@/lib/types'
import { actionDescription, altitudeAction } from '@/lib/route-departure'
import { numericValue } from '@/lib/numeric-edit'
import { WaypointNumber } from './WaypointNumber'
import { cn } from '@/lib/utils'

/** 连接线代表到达下一点的航段；方式存于终点，和地图/引擎保持同一语义。 */
export function WaypointTimeline({
  route,
  selected,
  selectionRevision,
  select,
  reorder,
  insert,
  mode,
  properties,
}: {
  route: Route
  selected: string | null
  selectionRevision: number
  select: (point: Waypoint) => void
  reorder: (from: number, to: number) => void
  insert: (before: number) => void
  mode: (id: string, ground: boolean) => void
  properties: (point: Waypoint, index: number) => ReactNode
}) {
  const list = useRef<HTMLOListElement>(null)
  const selectedIndex = route.waypoints.findIndex((point) => point.id === selected)
  useLayoutEffect(() => {
    const root = list.current
    const body = root?.children[selectedIndex]?.querySelector('[data-waypoint-body]')
    if (!root || !body) return
    const view = root.getBoundingClientRect(),
      target = body.getBoundingClientRect()
    // 只滚动此列表，不用scrollIntoView拉动整页或地图；输入属性时不重复执行。
    if (target.top < view.top + 8) root.scrollTop -= view.top + 8 - target.top
    else if (target.bottom > view.bottom - 8) root.scrollTop += target.bottom - view.bottom + 8
  }, [route.id, selected, selectedIndex, selectionRevision])
  return (
    <ol
      ref={list}
      aria-label="航点时间线"
      className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4 pb-3 [overflow-anchor:none] [scrollbar-gutter:stable]"
    >
      {route.waypoints.map((point, index) => {
        const next = route.waypoints[index + 1]
        const action = route.actions_version !== 1 && selected !== point.id ? altitudeAction(point) : null
        return (
          <li key={point.id} data-waypoint-id={point.id}>
            <div data-waypoint-body className={cn('relative rounded-xl border transition-colors', selected === point.id ? 'border-primary/25 bg-accent/40' : 'border-transparent')}>
              <div
                draggable
                onDragStart={(event) => event.dataTransfer.setData('text/plain', String(index))}
                onDragOver={(event) => event.preventDefault()}
                onDrop={(event) => {
                  event.preventDefault()
                  const from = Number(event.dataTransfer.getData('text/plain'))
                  if (Number.isInteger(from) && from >= 0 && from < route.waypoints.length) reorder(from, index)
                }}
                className="group flex items-center gap-1 rounded-xl px-1.5 py-1"
              >
                <button
                  type="button"
                  aria-label={`选择航点 ${index + 1}`}
                  aria-description={action?.description}
                  aria-pressed={selected === point.id}
                  onClick={() => select(point)}
                  className="flex min-w-0 flex-1 items-center gap-2.5 rounded-md py-1 text-left focus-visible:ring-[3px] focus-visible:ring-ring"
                >
                  <span
                    className={cn(
                      'relative z-10 grid size-6 shrink-0 place-items-center rounded-full border font-mono text-[10px] tabular-nums',
                      selected === point.id
                        ? 'border-primary bg-primary text-primary-foreground'
                        : 'border-border bg-card text-muted-foreground',
                    )}
                  >
                    {index + 1}
                  </span>
                  <span className="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-2">
                    <span className="max-w-full truncate text-sm">{point.name || '未命名航点'}</span>
                    <span className="mt-0.5 block truncate font-mono text-[10px] text-muted-foreground">
                      {point.x.toFixed(1)}, {point.y.toFixed(1)}
                      {point.must_reach ? ' · 必达' : ''}
                    </span>
                    {(point.gather_seconds ?? 0) > 0 && (
                      <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-1.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-400">
                        采集{point.gather_item ? `·${point.gather_item}` : ''} {point.gather_seconds}s
                      </span>
                    )}
                    {!!point.sprint_intervals?.length && <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-1.5 text-[10px] font-medium text-sky-700 dark:text-sky-400" title="长直线中段自动触发 Shift 冲刺（时长与冷却在设置页统一配置）">Shift 冲刺</span>}
                    {selected !== point.id && !!point.actions?.length && <span className="mt-1 flex flex-wrap gap-1 text-[10px]">{point.actions.map(item => <span key={item.id} className="rounded-full bg-accent px-1.5 text-accent-foreground">{actionDescription(item)}</span>)}</span>}
                    {action && (
                      <span className="mt-1 flex flex-wrap gap-1 text-[10px]" data-altitude-badges>
                        <span
                          className={cn(
                            'rounded-full px-1.5 font-medium',
                            action.mode === 'smooth'
                              ? 'border border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300'
                              : 'bg-accent text-accent-foreground',
                          )}
                          title={action.description}
                        >
                          {action.tagLabel}
                        </span>
                      </span>
                    )}
                  </span>
                </button>
                <GripVertical aria-hidden className="size-3.5 shrink-0 text-muted-foreground/40" />
                <Button
                  variant="ghost"
                  size="icon-sm"
                  aria-label={`上移航点 ${index + 1}`}
                  disabled={index === 0}
                  onClick={() => reorder(index, index - 1)}
                >
                  <ArrowUp className="size-3.5" />
                </Button>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  aria-label={`下移航点 ${index + 1}`}
                  disabled={!next}
                  onClick={() => reorder(index, index + 1)}
                >
                  <ArrowDown className="size-3.5" />
                </Button>
              </div>
              {selected === point.id && next && (
                <span
                  aria-hidden
                  className={cn(
                    'pointer-events-none absolute top-7 bottom-0 left-[17px] border-l-2',
                    next.ground_arrival ? 'border-dashed border-muted-foreground/60' : 'border-solid border-primary/60',
                  )}
                />
              )}
              {selected === point.id && properties(point, index)}
            </div>
            {next && (
              <div
                className="relative flex min-h-8 items-center gap-2.5 py-0.5 pl-[7px]"
                data-route-leg={index + 1}
                data-travel={next.ground_arrival ? 'ground' : 'flight'}
              >
                <div className="relative flex w-6 shrink-0 self-stretch items-center justify-center">
                  <span
                    aria-hidden
                    className={cn(
                      'absolute inset-y-[-14px] left-1/2 -translate-x-1/2 border-l-2',
                      next.ground_arrival
                        ? 'border-dashed border-muted-foreground/60'
                        : 'border-solid border-primary/60',
                    )}
                  />
                  <Button
                    variant="outline"
                    size="icon-sm"
                    className="z-10 size-4 rounded-full bg-background [&_svg]:size-2.5"
                    aria-label={`在航点 ${index + 1} 和 ${index + 2} 之间插入航点`}
                    onClick={() => insert(index + 1)}
                  >
                    <Plus className="size-3" />
                  </Button>
                </div>
                <Segmented
                  aria-label={`航段 ${index + 1} 到 ${index + 2} 的移动方式`}
                  className="w-fit gap-0.5 rounded-full bg-muted/70 p-0.5 [&_button]:h-6 [&_button]:rounded-full [&_button]:px-2.5 [&_button]:text-[11px]"
                  value={next.ground_arrival ? 'ground' : 'flight'}
                  onValueChange={(value) => mode(next.id, value === 'ground')}
                  options={[
                    { value: 'flight', label: <span className="inline-flex items-center gap-1"><Plane className="size-3 text-primary" />飞行</span> },
                    { value: 'ground', label: <span className="inline-flex items-center gap-1"><Footprints className="size-3 text-warning" />陆行</span> },
                  ]}
                />
                {/* 引擎在陆行段开始前若仍在飞行，会按 T 退出飞行骑乘再等这么久落地；飞行段不读此值，故只在陆行段显示。 */}
                {route.actions_version !== 1 && next.ground_arrival && (
                  <label
                    className="flex items-center gap-1 text-[10px] text-muted-foreground"
                    title="开始陆行前检测到飞行时按 T 退出飞行，再等待这么多秒落地（0～10，默认 0）。"
                  >
                    落地等待
                    <WaypointNumber
                      pointId={next.id}
                      field="landing_seconds"
                      value={numericValue(next, 'landing_seconds')}
                      className="mt-0 h-5 w-11 px-1 text-[10px]"
                      label={`航段 ${index + 1} 到 ${index + 2} 的落地等待秒数`}
                    />
                    秒
                  </label>
                )}
              </div>
            )}
          </li>
        )
      })}
    </ol>
  )
}
