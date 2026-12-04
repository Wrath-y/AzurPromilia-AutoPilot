import { useMemo, useState } from 'react'
import { ArrowDown, ArrowUp, Eye, EyeOff } from 'lucide-react'
import { Checkbox } from '@/components/ui/checkbox'
import { Button } from '@/components/ui/button'
import { isFarmRoute, isGatherRoute, isRecordedRoute, RecordedRouteBadge, RoutePurposeBadge, shortRouteId } from '@/features/routes/RecordedRouteBadge'
import { useConfigItem, useConfigSchema, useConfigSet, useRoutes } from '@/lib/queries'
import { cn } from '@/lib/utils'
import { useUi } from '@/stores/ui'

export const ROUTE_KEY = '巡航航线'
const PREFS_STORAGE_KEY = 'apap_route_prefs_v1'

type RoutePurposeTab = 'patrol' | 'gather' | 'farm'
type RouteFilter = 'all' | 'ordinary' | 'recorded'

interface MapRoutePrefs {
  order: string[]
  hidden: string[]
}

type AllRoutePrefs = Record<string, MapRoutePrefs>

function loadRoutePrefs(): AllRoutePrefs {
  try {
    const raw = window.localStorage.getItem(PREFS_STORAGE_KEY)
    if (!raw) return {}
    const parsed = JSON.parse(raw)
    return parsed && typeof parsed === 'object' ? (parsed as AllRoutePrefs) : {}
  } catch {
    return {}
  }
}

function saveRoutePrefs(prefs: AllRoutePrefs) {
  try {
    window.localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(prefs))
  } catch {
    // ignore quota / private mode errors
  }
}

const isQuickScanId = (id: string) => id.startsWith('qs-')
const isClassicStandardId = (id: string) => /^\d+$/.test(id)

/** 航线勾选：快扫78m / 标准45m 自动分流，支持全选/全不选、已勾选计数、排序与隐藏。 */
export function RouteList({ locked, following = false }: { locked: boolean; following?: boolean }) {
  const item = useConfigItem(ROUTE_KEY)
  const quickScanItem = useConfigItem('快速扫描刷新')
  const quickScanOn = quickScanItem?.value === true
  const schema = useConfigSchema()
  const set = useConfigSet()
  const { mapId, setHoverRoute } = useUi()
  const activeMapId = schema.data?.map_id ?? mapId
  const library = useRoutes(activeMapId)
  const [purpose, setPurpose] = useState<RoutePurposeTab>('patrol')
  const [filter, setFilter] = useState<RouteFilter>('all')
  const [showHidden, setShowHidden] = useState(false)
  const [allPrefs, setAllPrefs] = useState<AllRoutePrefs>(() => loadRoutePrefs())

  const mapPrefs: MapRoutePrefs = allPrefs[activeMapId] ?? { order: [], hidden: [] }
  const hiddenSet = useMemo(() => new Set(mapPrefs.hidden), [mapPrefs.hidden])

  const updateMapPrefs = (updater: (prev: MapRoutePrefs) => MapRoutePrefs) => {
    setAllPrefs((prev) => {
      const cur = prev[activeMapId] ?? { order: [], hidden: [] }
      const next = { ...prev, [activeMapId]: updater(cur) }
      saveRoutePrefs(next)
      return next
    })
  }

  if (!item) return null

  const byId = new Map((library.data?.route_store?.routes ?? []).map((r) => [r.id, r]))
  const selectedList = Array.isArray(item.value) ? (item.value as string[]) : []
  const selected = new Set(selectedList)

  // Apply user custom ordering to options
  const orderIndex = new Map(mapPrefs.order.map((id, idx) => [id, idx]))
  const orderedOptions = [...item.options].sort((a, b) => {
    const ia = orderIndex.get(a)
    const ib = orderIndex.get(b)
    if (ia !== undefined && ib !== undefined) return ia - ib
    if (ia !== undefined) return -1
    if (ib !== undefined) return 1
    return item.options.indexOf(a) - item.options.indexOf(b)
  })

  const save = (next: Set<string>, customOrder?: string[]) => {
    const baseOrder = customOrder ?? orderedOptions
    const nextList = baseOrder.filter((o) => next.has(o))
    set.mutate({ key: item.key, value: nextList })
  }

  const toggle = (id: string, on: boolean) => {
    set.mutate({
      key: item.key,
      value: (current: unknown) => {
        const next = new Set(Array.isArray(current) ? (current as string[]) : [])
        if (on) next.add(id)
        else next.delete(id)
        return orderedOptions.filter((option) => next.has(option))
      },
    })
  }

  // Split patrol vs gather vs farm, and for patrol auto-filter between 78m QuickScan vs 45m Classic
  const farmOptions = orderedOptions.filter((id) => isFarmRoute(byId.get(id)))
  const gatherOptions = orderedOptions.filter((id) => !isFarmRoute(byId.get(id)) && isGatherRoute(byId.get(id)))
  const allPatrolOptions = orderedOptions.filter((id) => !isFarmRoute(byId.get(id)) && !isGatherRoute(byId.get(id)))
  const hasQuickScan = allPatrolOptions.some(isQuickScanId)
  const patrolOptions = hasQuickScan
    ? allPatrolOptions.filter((id) => {
        if (quickScanOn) return !isClassicStandardId(id)
        return !isQuickScanId(id)
      })
    : allPatrolOptions
  const tabOptions = purpose === 'farm' ? farmOptions : purpose === 'gather' ? gatherOptions : patrolOptions

  const activeTabOptions = tabOptions.filter((id) => !hiddenSet.has(id))
  const hiddenTabOptions = tabOptions.filter((id) => hiddenSet.has(id))

  let ordinaryCount = 0
  let recordedCount = 0
  for (const id of activeTabOptions) {
    const r = byId.get(id)
    if (r && isRecordedRoute(r)) recordedCount += 1
    else ordinaryCount += 1
  }

  const visibleOptions = filter !== 'all'
    ? activeTabOptions.filter((id) => {
        const r = byId.get(id)
        const rec = Boolean(r && isRecordedRoute(r))
        return filter === 'recorded' ? rec : !rec
      })
    : activeTabOptions

  const visibleSet = new Set(visibleOptions)
  const validSelected = selectedList.filter((id) => item.options.includes(id))
  const hiddenOrOtherSelected = validSelected.filter((id) => !visibleSet.has(id))

  const moveRoute = (id: string, dir: -1 | 1) => {
    const visIdx = visibleOptions.indexOf(id)
    const targetIdx = visIdx + dir
    if (visIdx < 0 || targetIdx < 0 || targetIdx >= visibleOptions.length) return
    const swapId = visibleOptions[targetIdx]
    const nextOrder = [...orderedOptions]
    const posA = nextOrder.indexOf(id)
    const posB = nextOrder.indexOf(swapId)
    if (posA < 0 || posB < 0) return
    nextOrder[posA] = swapId
    nextOrder[posB] = id
    updateMapPrefs((prev) => ({ ...prev, order: nextOrder }))
    // Also re-save selected order if either route is selected
    if (selected.has(id) || selected.has(swapId)) {
      save(selected, nextOrder)
    }
  }

  const hideRoute = (id: string) => {
    updateMapPrefs((prev) => ({
      ...prev,
      hidden: prev.hidden.includes(id) ? prev.hidden : [...prev.hidden, id],
    }))
    if (selected.has(id)) {
      const next = new Set(selected)
      next.delete(id)
      save(next)
    }
  }

  const unhideRoute = (id: string) => {
    updateMapPrefs((prev) => ({
      ...prev,
      hidden: prev.hidden.filter((x) => x !== id),
    }))
  }

  const unhideAllInTab = () => {
    const toRestore = new Set(hiddenTabOptions)
    updateMapPrefs((prev) => ({
      ...prev,
      hidden: prev.hidden.filter((x) => !toRestore.has(x)),
    }))
    setShowHidden(false)
  }

  return (
    <section className="mt-5 first:mt-0">
      <div className="mb-2 flex items-center justify-between gap-2">
        <div className="inline-flex items-center gap-0.5 rounded-lg bg-muted/70 p-0.5 text-xs" role="tablist" aria-label="线路用途切换">
          {([
            ['patrol', `巡航 ${activeTabOptions.length === patrolOptions.length && purpose === 'patrol' ? patrolOptions.length : patrolOptions.filter((id) => !hiddenSet.has(id)).length}`],
            ['gather', `采集 ${gatherOptions.filter((id) => !hiddenSet.has(id)).length}`],
            ['farm', `刷怪 ${farmOptions.filter((id) => !hiddenSet.has(id)).length}`],
          ] as const).map(([key, label]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={purpose === key}
              onClick={() => setPurpose(key)}
              className={cn(
                'rounded-md px-2.5 py-1 text-[11px] font-semibold transition-all outline-none focus-visible:ring-[3px] focus-visible:ring-ring',
                purpose === key ? 'bg-card text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground',
              )}
            >
              {label}
            </button>
          ))}
        </div>
        <span
          className={cn(
            'rounded-full px-2 py-0.5 text-[11px] font-medium tabular-nums',
            validSelected.length > 0
              ? 'bg-primary/15 text-primary'
              : 'bg-muted/70 text-muted-foreground',
          )}
        >
          已勾选 {validSelected.length} 条
        </span>
      </div>

      {!locked && !following && (
        <div className="mb-2 flex items-center justify-between gap-2">
          <span className="text-[11px] text-muted-foreground">
            {purpose === 'patrol'
              ? (quickScanOn ? '当前显示：78m 快扫航线（旧 50m 已隐藏）' : '当前显示：50m 标准航线（78m 快扫已隐藏）')
              : purpose === 'farm'
                ? '当前显示：自动刷怪航线（左键 / E / R 可循环）'
                : '当前显示：采集航线'}
          </span>
          <div className="flex items-center gap-1">
            <Button
              size="sm"
              variant="ghost"
              className="h-6 px-2 text-[11px]"
              disabled={!visibleOptions.length}
              onClick={() => save(new Set([...selected, ...visibleOptions]))}
            >
              全选
            </Button>
            <Button
              size="sm"
              variant="ghost"
              className="h-6 px-2 text-[11px]"
              disabled={!selected.size}
              onClick={() => save(new Set())}
            >
              全不选
            </Button>
          </div>
        </div>
      )}

      <div className="mb-2.5 flex items-center gap-1 rounded-xl bg-muted/60 p-1 text-xs" role="group" aria-label="按类型筛选航线">
        {([
          ['all', `全部 ${activeTabOptions.length}`],
          ['ordinary', `普通 ${ordinaryCount}`],
          ['recorded', `录制 ${recordedCount}`],
        ] as const).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setFilter(key)}
            className={cn(
              'flex-1 rounded-lg py-1 text-center text-[11px] font-medium transition-all outline-none focus-visible:ring-[3px] focus-visible:ring-ring',
              filter === key ? 'bg-card text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground',
            )}
          >
            {label}
          </button>
        ))}
      </div>

      {(() => {
        const allMapSel = schema.data?.map_route_selections ?? {}
        const otherMapTotal = Object.entries(allMapSel).reduce(
          (acc, [mid, rids]) => (mid !== activeMapId && Array.isArray(rids) ? acc + rids.length : acc),
          0,
        )
        if (otherMapTotal <= 0) return null
        return (
          <div
            role="status"
            className="mb-2 flex items-center justify-between gap-2 rounded-lg border border-primary/35 bg-primary/10 px-2.5 py-1.5 text-xs text-primary"
          >
            <span>另有 {otherMapTotal} 条非当前地图线路处于勾选状态</span>
            {!locked && (
              <button
                type="button"
                onClick={() => set.mutate({ key: '_多图巡航航线', value: validSelected.length ? { [activeMapId]: validSelected } : {} })}
                className="shrink-0 rounded bg-primary/20 px-1.5 py-0.5 text-[11px] font-medium hover:bg-primary/30"
              >
                仅保留当前
              </button>
            )}
          </div>
        )
      })()}

      {hiddenOrOtherSelected.length > 0 && (
        <div
          role="status"
          className="mb-2 flex items-center justify-between gap-2 rounded-lg border border-warning/35 bg-warning/10 px-2.5 py-1.5 text-xs text-warning"
        >
          <span>另有 {hiddenOrOtherSelected.length} 条非当前列表线路处于勾选状态</span>
          {!locked && (
            <button
              type="button"
              onClick={() => save(new Set(validSelected.filter((id) => visibleSet.has(id))))}
              className="shrink-0 rounded bg-warning/20 px-1.5 py-0.5 text-[11px] font-medium hover:bg-warning/30"
            >
              仅保留当前
            </button>
          )}
        </div>
      )}

      {schema.data?.route_options_error && (
        <p role="alert" className="mb-2 rounded-lg border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-xs text-destructive">
          航线选项读取失败：{schema.data.route_options_error}
        </p>
      )}
      {[...selected].some((id) => !item.options.includes(id)) && (
        <p role="alert" className="mb-2 rounded-lg border border-warning/30 bg-warning/10 px-2.5 py-1.5 text-xs text-warning">
          已选航线不在当前库中，请重新选择。
        </p>
      )}
      {set.error && (
        <p role="alert" className="mb-2 rounded-lg border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-xs text-destructive">
          航线选择保存失败：{set.error.message}
        </p>
      )}

      {!visibleOptions.length ? (
        <p className="rounded-xl border border-dashed border-border/60 bg-muted/20 px-3 py-4 text-center text-xs text-muted-foreground">
          {purpose === 'gather' ? '暂无采集线路' : '暂无符合筛选条件的线路'}
        </p>
      ) : (
        <div className="flex flex-col gap-1.5" onMouseLeave={() => setHoverRoute(null)}>
          {visibleOptions.map((id, idx) => {
            const route = byId.get(id)
            const on = selected.has(id)
            const name = route?.name.replace(/^\d+\s*·\s*/, '') ?? '未保存的航线'
            const shortId = shortRouteId(id)
            const duration = route?.input_track?.duration
            return (
              <div
                key={id}
                onMouseEnter={() => setHoverRoute(id)}
                className={cn(
                  'group flex flex-col gap-1 rounded-xl border px-3 py-2 transition-all',
                  on
                    ? 'border-primary/35 bg-primary/[0.06] shadow-[0_1px_2px_rgba(0,0,0,0.03)]'
                    : 'border-border/50 bg-card/40 hover:border-border hover:bg-muted/50',
                )}
              >
                <div className="flex min-w-0 items-center gap-1.5">
                  <label className={cn('flex min-w-0 flex-1 items-center gap-1.5', locked ? 'cursor-default' : 'cursor-pointer')}>
                    <Checkbox checked={on} disabled={locked} onCheckedChange={(v) => toggle(id, v === true)} />
                    <span className={cn('min-w-0 flex-1 truncate text-[13px] font-medium', !route && 'text-muted-foreground')}>{name}</span>
                  </label>
                  <RoutePurposeBadge route={route} />
                  <RecordedRouteBadge route={route} />
                  {!locked && (
                    <div className="flex shrink-0 items-center gap-0.5 opacity-60 transition-opacity group-hover:opacity-100">
                      <button
                        type="button"
                        title="上移"
                        disabled={idx === 0}
                        onClick={() => moveRoute(id, -1)}
                        className="rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-foreground disabled:opacity-25"
                      >
                        <ArrowUp className="size-3" />
                      </button>
                      <button
                        type="button"
                        title="下移"
                        disabled={idx === visibleOptions.length - 1}
                        onClick={() => moveRoute(id, 1)}
                        className="rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-foreground disabled:opacity-25"
                      >
                        <ArrowDown className="size-3" />
                      </button>
                      <button
                        type="button"
                        title="隐藏此航线"
                        onClick={() => hideRoute(id)}
                        className="rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-foreground"
                      >
                        <EyeOff className="size-3" />
                      </button>
                    </div>
                  )}
                </div>
                <div className="flex items-center gap-1.5 pl-6 text-[11px] text-muted-foreground tabular-nums">
                  <span title={`完整编号：${id}`} className="rounded bg-muted/80 px-1.5 py-px font-mono text-[10px] text-muted-foreground">
                    {shortId}
                  </span>
                  {route?.fingerprint && (
                    <span
                      title={`路线内容指纹：#${route.fingerprint}（与 APAP线路库一致即表示同一版本）`}
                      className="rounded bg-primary/10 px-1.5 py-px font-mono text-[10px] font-medium text-primary"
                    >
                      #{route.fingerprint}
                    </span>
                  )}
                  <span>·</span>
                  <span>{route ? `${route.waypoints.length} 点` : '—'}</span>
                  {typeof duration === 'number' && duration > 0 && (
                    <>
                      <span>·</span>
                      <span>{duration >= 60 ? `${Math.floor(duration / 60)}分${Math.round(duration % 60)}秒` : `${Math.round(duration)}秒`}</span>
                    </>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      )}

      {hiddenTabOptions.length > 0 && (
        <div className="mt-2.5 rounded-xl border border-border/50 bg-muted/20 px-2.5 py-2 text-xs">
          <div className="flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setShowHidden((v) => !v)}
              className="flex items-center gap-1.5 text-[11px] font-medium text-muted-foreground hover:text-foreground"
            >
              <Eye className="size-3" />
              <span>已隐藏 {hiddenTabOptions.length} 条航线（{showHidden ? '收起' : '展开'}）</span>
            </button>
            {!locked && (
              <button
                type="button"
                onClick={unhideAllInTab}
                className="text-[11px] text-primary hover:underline"
              >
                全部恢复
              </button>
            )}
          </div>
          {showHidden && (
            <div className="mt-2 flex flex-col gap-1">
              {hiddenTabOptions.map((id) => {
                const route = byId.get(id)
                const name = route?.name.replace(/^\d+\s*·\s*/, '') ?? id
                return (
                  <div key={id} className="flex items-center justify-between gap-2 rounded-lg bg-card/50 px-2 py-1 text-[11px]">
                    <span className="truncate text-muted-foreground">{name}</span>
                    {!locked && (
                      <button
                        type="button"
                        onClick={() => unhideRoute(id)}
                        className="shrink-0 rounded px-1.5 py-0.5 text-primary hover:bg-primary/10"
                      >
                        恢复
                      </button>
                    )}
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}
    </section>
  )
}
