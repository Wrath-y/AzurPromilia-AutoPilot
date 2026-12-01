import { Badge } from '@/components/ui/badge'
import { isGatherRoute, isRecordedRoute, routeKind, routeKindLabel, shortRouteId } from '@/lib/route-departure'
import type { Route } from '@/lib/types'

export { isGatherRoute, isRecordedRoute, shortRouteId }

const kindStyle: Record<ReturnType<typeof routeKind>, { tone: 'neutral' | 'warning'; className: string }> = {
  waypoint: { tone: 'neutral', className: 'border border-border/70 bg-muted/60 text-muted-foreground' },
  input_track: { tone: 'warning', className: 'border border-amber-500/35 bg-amber-500/12 text-amber-700 dark:text-amber-300' },
  derived_feedback: { tone: 'warning', className: 'border border-amber-500/35 bg-amber-500/12 text-amber-700 dark:text-amber-300' },
  recorded_path: { tone: 'warning', className: 'border border-amber-500/35 bg-amber-500/12 text-amber-700 dark:text-amber-300' },
}

export function RecordedRouteBadge({ route }: { route?: Route | null }) {
  if (!route) return null
  if (route.macro_track) {
    return (
      <Badge
        tone="neutral"
        className="h-4.5 shrink-0 rounded-full border border-violet-500/35 bg-violet-500/12 px-2 text-[10px] font-medium text-violet-700 dark:text-violet-300"
      >
        按键宏
      </Badge>
    )
  }
  const kind = routeKind(route)
  const style = kindStyle[kind]
  const text = kind === 'input_track' || kind === 'derived_feedback' || kind === 'recorded_path' ? '录制跟飞' : routeKindLabel[kind]
  return (
    <Badge tone={style.tone} className={`h-4.5 shrink-0 rounded-full px-2 text-[10px] font-medium ${style.className}`}>
      {text}
    </Badge>
  )
}

export function RoutePurposeBadge({ route }: { route?: Route | null }) {
  if (!route) return null
  const gather = isGatherRoute(route)
  return (
    <Badge
      tone="neutral"
      className={
        gather
          ? 'h-4.5 shrink-0 rounded-full border border-emerald-500/35 bg-emerald-500/12 px-2 text-[10px] font-medium text-emerald-700 dark:text-emerald-400'
          : 'h-4.5 shrink-0 rounded-full border border-primary/30 bg-primary/10 px-2 text-[10px] font-medium text-primary'
      }
    >
      {gather ? '采集' : '巡航'}
    </Badge>
  )
}

export function routeLibraryOption(route: Route, draft = false) {
  const name = route.name || route.id
  const purpose = isGatherRoute(route) ? '采集' : '巡航'
  const kindText = route.macro_track ? '按键宏' : isRecordedRoute(route) ? '录制跟飞' : routeKindLabel[routeKind(route)]
  return {
    value: route.id,
    label: `${name}${draft ? '（草稿）' : ''} · ${kindText} · ${purpose}`,
    content: (
      <span className="inline-flex min-w-0 items-center gap-1.5">
        <RecordedRouteBadge route={route} />
        <RoutePurposeBadge route={route} />
        <span className="truncate">
          {name}
          {draft ? '（草稿）' : ''}
        </span>
      </span>
    ),
  }
}
