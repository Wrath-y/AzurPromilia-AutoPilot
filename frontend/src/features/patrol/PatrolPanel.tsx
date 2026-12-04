import { useQueryClient } from '@tanstack/react-query'
import { ChevronDown, Crosshair, MapPin, Pause, Play, RotateCcw, Square, Zap } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Panel } from '@/components/shell/Panel'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Tip } from '@/components/ui/tooltip'
import { mapController } from '@/features/map/controller'
import {
  useConfigItem,
  useConfigPending,
  useMapPending,
  useConfigSchema,
  useConfigSet,
  useEngineCommand,
  useGates,
  useHealth,
  useMaps,
  usePerceptionModels,
  useRecordedFollow,
  useRecordedFollowPending,
  useRoutes,
  useUiPreferencesSet,
} from '@/lib/queries'
import { useEngine } from '@/stores/engine'
import { useUi } from '@/stores/ui'
import { confirmAllRouteLeave } from '@/stores/routeDraft'
import {
  isTaskActive,
  patrolRecoveryState,
  patrolStartState,
  PATROL_CALIBRATION_KEY,
  resolvePatrolFlightMode,
  runtimePresentation,
  selectedRecordedFollowRoute,
  summarizeRoutes,
  type PatrolFlightMode,
  type PatrolStartContext,
  type PatrolStartWrite,
} from '@/lib/patrol-state'
import { LiveStatus } from './LiveStatus'
import { LastResult } from './LastResult'
import { MissingResourcesNotice } from '@/features/setup/MissingResourcesNotice'
import { GateSummary, ModeSection, type ModeConversion } from './Preflight'
import { ROUTE_KEY, RouteList } from './RouteList'

/* 巡航页任务面板（DESIGN.md §5.1）。
 * 自上而下就是一次巡航的流程：检查环境 → 选方式 → 选航线 → 开始；
 * 运行中顶部换成实时状态，配置区锁定，底部操作换成暂停/停止。 */
export function PatrolPanel() {
  const schema = useConfigSchema()
  const health = useHealth()
  const mode = runtimePresentation(health.data?.simulate)
  const snapshot = useEngine((s) => s.snapshot)
  const { mapId } = useUi()
  const maps = useMaps()
  const mapName = maps.data?.find((m) => m.id === mapId)?.name ?? mapId
  const hud = useConfigItem('游戏内巡航HUD')
  const quickScan = useConfigItem('快速扫描刷新')
  const quickScanOn = quickScan?.value === true
  const routeItem = useConfigItem(ROUTE_KEY)
  const storedRoutes = useRoutes(schema.data?.map_id ?? mapId).data?.route_store?.routes ?? []
  const hudWrite = useConfigSet(), configPending = useConfigPending()
  const readonly = health.data?.readonly !== false || schema.data?.readonly !== false
  const active = isTaskActive(snapshot) || snapshot.recording_active === true
  // 覆盖两次配置写入的间隔与乐观值；失败后仍需显式重试，不提前开放新启动。
  const [conversion, setConversion] = useState<ModeConversion | null>(null)
  const [preparing, setPreparing] = useState(false)
  const followPending = useRecordedFollowPending()
  const flightMode: PatrolFlightMode = resolvePatrolFlightMode(routeItem?.value, storedRoutes)
  const following = flightMode === 'recorded_follow'
  const locked = active || preparing || followPending
  const conversionProblem = conversion?.converting ? '正在切换为航线巡航，请稍候' : (conversion?.error ?? '')
  // 点开始巡航后自动把面板滑到顶部，露出实时状态卡片（LiveStatus 在最上方）。
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const wasActive = useRef(false)
  useEffect(() => {
    if (active && !wasActive.current) {
      // 找到滚动容器（Panel 的内容区），滚到最顶。
      scrollRef.current?.scrollTo({ top: 0, behavior: 'smooth' })
      // Panel 内部滚动容器不是本组件直接持有，兜底向上找最近可滚动祖先。
      requestAnimationFrame(() => {
        const el = scrollRef.current
        let node = el?.parentElement
        while (node) {
          if (node.scrollHeight > node.clientHeight + 8) {
            node.scrollTo({ top: 0, behavior: 'smooth' })
            break
          }
          node = node.parentElement
        }
      })
    }
    wasActive.current = active
  }, [active])

  return (
    <Panel
      title="巡航"
      subtitle={mapName}
      actions={
        <div className="flex items-center gap-1.5">
          <Tip content={quickScanOn ? '快速扫描已开启：水平巡航 1/2/3 轮切刷新，地图按 78m 宽走廊显示（点击切回 50m）' : '点击开启快速扫描（78m 宽走廊 + 1/2/3 轮切刷新）'}>
            <button
              type="button"
              disabled={locked || readonly || configPending || !quickScan}
              onClick={() => hudWrite.mutate({ key: '快速扫描刷新', value: !quickScanOn })}
              className={`inline-flex h-6 items-center gap-1 rounded-full border px-2 text-[11px] font-medium transition-colors disabled:opacity-50 ${
                quickScanOn
                  ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-300 hover:bg-cyan-500/25'
                  : 'border-border/70 bg-muted/40 text-muted-foreground hover:bg-muted/70'
              }`}
            >
              <Zap className="size-3" />
              {quickScanOn ? '快扫 78m' : '标准 50m'}
            </button>
          </Tip>
          <FocusRoutes following={following} />
        </div>
      }
      footer={
        <ActionBar conversionProblem={conversionProblem} preparing={preparing} followPending={followPending}
          flightMode={flightMode} onPreparingChange={setPreparing} />
      }
    >
      <div ref={scrollRef} className="min-w-0 max-w-full" data-patrol-panel-content>
        <LastResult />
        {!active && mode.kind === 'real' && typeof snapshot.info?.['跟飞前台交接'] === 'string' &&
          !snapshot.info['跟飞前台交接'].startsWith('已确认') &&
          <p role="status" className="mb-3 rounded-lg border border-warning/25 px-3 py-2 text-xs">{snapshot.info['跟飞前台交接']}</p>}
        {mode.kind !== 'real' && (
          <div role="note" className="mb-5 rounded-xl border border-warning/25 bg-warning/[0.06] px-3.5 py-2.5 text-xs">
            <p className="font-medium text-warning">{mode.title}</p>
            <p className="mt-0.5 leading-relaxed text-muted-foreground">{mode.hint}</p>
          </div>
        )}
        <MissingResourcesNotice />
        {!schema.data?.ready ? (
          <p className="py-8 text-center text-sm text-muted-foreground">
            {schema.error?.message ?? schema.data?.hint ?? '加载任务配置…'}
          </p>
        ) : (
          <>
            {active ? <LiveStatus /> : <GateSummary />}
            <ModeSection locked={locked} conversion={conversion} onConversionChange={setConversion} />
            <RouteList locked={locked || conversion?.converting === true} />
            <PatrolMapDropdown locked={locked || readonly} />
            <label className="mt-3 flex cursor-pointer items-center justify-between gap-3 rounded-xl border border-border/60 bg-muted/25 px-3 py-2.5 text-xs transition-colors hover:bg-muted/45">
              <span>
                <span className="block font-medium text-foreground">游戏内巡航 HUD</span>
                <span className="text-[11px] text-muted-foreground">运行时在游戏画面叠加状态提示</span>
              </span>
              <Checkbox aria-label="巡航HUD" checked={hud?.value !== false} disabled={locked || readonly || configPending || !hud} onCheckedChange={value => hudWrite.mutate({ key: '游戏内巡航HUD', value: value === true })} />
            </label>
            {hudWrite.error && <p role="alert" className="mt-1 text-xs text-destructive">{hudWrite.error.message}</p>}
          </>
        )}
      </div>
    </Panel>
  )
}

function PatrolMapDropdown({ locked }: { locked: boolean }) {
  const { mapId } = useUi()
  const maps = useMaps()
  const schema = useConfigSchema()
  const write = useConfigSet()
  const preferences = useUiPreferencesSet()
  const health = useHealth()
  const configPending = useConfigPending()
  const mapPending = useMapPending()
  const [open, setOpen] = useState(false)
  const boxRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    window.addEventListener('mousedown', onDown)
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('mousedown', onDown)
      window.removeEventListener('keydown', onKey)
    }
  }, [open])

  const activeMapId = schema.data?.map_id ?? mapId
  const selections = schema.data?.map_route_selections ?? {}
  const mapOrder = ['sprout_valley', 'felis']
  const sortedMaps = [...(maps.data ?? [])].sort((a, b) => {
    const ai = mapOrder.indexOf(a.id)
    const bi = mapOrder.indexOf(b.id)
    if (ai !== -1 || bi !== -1) return (ai === -1 ? 99 : ai) - (bi === -1 ? 99 : bi)
    return a.name.localeCompare(b.name, 'zh-CN')
  })
  const currentMap = sortedMaps.find((m) => m.id === activeMapId)
  const curCount = selections[activeMapId]?.length ?? 0
  const totalSelected = Object.values(selections).reduce((acc, rids) => acc + (Array.isArray(rids) ? rids.length : 0), 0)
  const disabled = locked || configPending || mapPending || preferences.isPending || sortedMaps.length === 0

  const selectMap = async (mid: string) => {
    setOpen(false)
    if (mid === activeMapId || disabled) return
    const target = sortedMaps.find((m) => m.id === mid)
    if (!target || !(await confirmAllRouteLeave(false))) return
    useUi.setState({ mapTouched: true })
    try {
      await write.mutateAsync({ key: '地图', value: target.name })
      if (health.data) await preferences.mutateAsync({ last_map_id: mid })
    } catch {
      /* 错误由下方提示呈现 */
    }
  }

  return (
    <div ref={boxRef} className="relative mt-4">
      <button
        type="button"
        disabled={disabled}
        aria-expanded={open}
        aria-haspopup="listbox"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-xl border border-border/60 bg-muted/25 px-3 py-2 text-xs transition-colors hover:bg-muted/45 disabled:cursor-not-allowed disabled:opacity-50"
      >
        <span className="flex min-w-0 items-center gap-2">
          <MapPin className="size-3.5 shrink-0 text-muted-foreground" />
          <span className="truncate font-medium text-foreground">
            {currentMap?.name ?? activeMapId}
          </span>
        </span>
        <span className="flex shrink-0 items-center gap-1.5">
          <span
            className={`rounded-full px-2 py-0.5 text-[10px] font-medium tabular-nums ${
              curCount > 0 ? 'bg-primary/15 text-primary' : 'bg-muted text-muted-foreground'
            }`}
          >
            已选 {curCount} 条{totalSelected > curCount ? ` · 共 ${totalSelected} 条` : ''}
          </span>
          <ChevronDown className={`size-3.5 text-muted-foreground transition-transform ${open ? 'rotate-180' : ''}`} />
        </span>
      </button>
      {open && (
        <div
          role="listbox"
          aria-label="切换巡航地图"
          className="absolute right-0 bottom-full left-0 z-30 mb-1.5 max-h-56 overflow-y-auto rounded-xl border border-border/80 bg-card/98 p-1 shadow-lg backdrop-blur-md"
        >
          {sortedMaps.map((m) => {
            const cnt = selections[m.id]?.length ?? 0
            const isCur = m.id === activeMapId
            return (
              <button
                key={m.id}
                type="button"
                role="option"
                aria-selected={isCur}
                onClick={() => void selectMap(m.id)}
                className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-xs transition-colors ${
                  isCur ? 'bg-primary/10 font-medium text-foreground' : 'text-foreground/90 hover:bg-muted'
                }`}
              >
                <span className="truncate">{m.name}</span>
                <span
                  className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-medium tabular-nums ${
                    cnt > 0 ? 'bg-primary/15 text-primary' : 'bg-muted/80 text-muted-foreground'
                  }`}
                >
                  已选 {cnt} 条
                </span>
              </button>
            )
          })}
        </div>
      )}
      {(write.error || preferences.error) && (
        <p role="alert" className="mt-1 text-xs text-destructive">
          切图失败：{write.error?.message ?? preferences.error?.message}
        </p>
      )}
    </div>
  )
}

function FocusRoutes({ following }: { following: boolean }) {
  const item = useConfigItem(ROUTE_KEY)
  const mode = useConfigItem('运行模式')
  const scan = useConfigItem('扫描方式')
  const { mapId } = useUi()
  const stored = useRoutes(mapId).data?.route_store?.routes ?? []
  const target = following ? selectedRecordedFollowRoute(item?.value, stored).route : undefined
  const routes = following ? (target ? [target] : []) : summarizeRoutes(mode?.value, scan?.value, item?.value, stored).routes
  const pts = routes.flatMap((r) => r.waypoints.map((w) => [w.x, w.y] as [number, number]))
  return (
    <Tip content="地图聚焦到已选线路">
      <Button
        variant="ghost"
        size="icon-sm"
        aria-label="聚焦线路"
        disabled={!pts.length}
        onClick={() => mapController.fitPoints(pts)}
      >
        <Crosshair />
      </Button>
    </Tip>
  )
}

const RECOVERY_FOCUS_HINT = '3 秒后自动切回游戏；倒计时内可停止。系统拒绝切窗时不会传送。'

function startNoticeScope(token: string, recovery?: ReturnType<typeof patrolRecoveryState>) {
  return recovery ? JSON.stringify([token, recovery.key, recovery.problem]) : token
}

function ActionBar({
  conversionProblem,
  preparing,
  followPending,
  flightMode,
  onPreparingChange,
}: {
  conversionProblem: string
  preparing: boolean
  followPending: boolean
  flightMode: PatrolFlightMode
  onPreparingChange: (value: boolean) => void
}) {
  const { snapshot, connected } = useEngine()
  const qc = useQueryClient()
  const cmd = useEngineCommand()
  const launchFollow = useRecordedFollow()
  const set = useConfigSet()
  const health = useHealth()
  const schema = useConfigSchema()
  const configPending = useConfigPending()
  const mapPending = useMapPending()
  const gates = useGates()
  const perceptionModels = usePerceptionModels()
  const { mapId } = useUi()
  const maps = useMaps()
  const routes = useRoutes(mapId)
  const following = flightMode === 'recorded_follow'
  const inFlight = useRef(false)
  const mounted = useRef(true)
  const [startNotice, setStartNotice] = useState<{
    scope: string; recovery: boolean; kind: 'failure' | 'cancelled'; message: string
  } | null>(null)
  const [sessionOnly, setSessionOnly] = useState(false)
  const context: PatrolStartContext = {
    snapshot,
    connected,
    mapId,
    page: useUi.getState().page,
    flightMode,
    schema,
    health,
    maps,
    routes,
    gates,
    perceptionModels,
    configPending,
    mapPending,
    commandPending: cmd.isPending || followPending,
    conversionProblem,
  }
  const latest = useRef(context)
  latest.current = context
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])
  const state = patrolStartState(context)
  const recoveryState = patrolRecoveryState(context, state.mode.kind)
  const recovery = recoveryState.recovery
  const recoveryRoute = recovery && routes.data?.route_store?.routes.find((route) => route.id === recovery.route_id)
  const busy = cmd.isPending || !connected

  // QueryClient/store 同步读取可覆盖通知尚未触发 React 重渲染的窗口；不另发 REST。
  const readCurrent = useCallback((): PatrolStartContext => {
    const current = latest.current
    const query = <T,>(key: readonly unknown[], fallback: { data?: T; isPending?: boolean; error?: Error | null }) => {
      const cached = qc.getQueryState<T>(key)
      return cached ? { data: cached.data, isPending: cached.status === 'pending', error: cached.error } : fallback
    }
    const engine = useEngine.getState()
    const currentMapId = useUi.getState().mapId
    const currentSchema = query(['config'], current.schema)
    const currentRoutes = query(['routes', currentMapId], currentMapId === current.mapId ? current.routes : { isPending: true })
    const selectedIds = currentSchema.data?.categories?.flatMap((c) => c.items).find((it) => it.key === ROUTE_KEY)?.value
    const resolvedMode = resolvePatrolFlightMode(selectedIds, currentRoutes.data?.route_store?.routes ?? [])
    return {
      ...current,
      snapshot: engine.snapshot,
      connected: engine.connected,
      mapId: currentMapId,
      page: useUi.getState().page,
      flightMode: resolvedMode,
      schema: currentSchema,
      health: query(['health'], current.health),
      maps: query(['maps'], current.maps),
      routes: currentRoutes,
      gates: query(['gates'], current.gates),
      perceptionModels: query(['perception-models'], current.perceptionModels ?? { isPending: true }),
      configPending: qc.isMutating({ mutationKey: ['config-write'] }) > 0,
      mapPending: qc.isMutating({ mutationKey: ['map-management'] }) > 0,
      commandPending: qc.isMutating({ mutationKey: ['engine-command'] }) > 0 || current.commandPending,
    }
  }, [qc])
  const noticeMatches = startNotice !== null &&
    startNotice.scope === startNoticeScope(state.token, startNotice.recovery ? recoveryState : undefined)
  // 即使用户切走又切回（或通知批处理合并了两次变化），也不要恢复旧尝试的失败。
  if (startNotice && !noticeMatches) setStartNotice(null)
  useEffect(() => {
    if (!startNotice) return
    const invalidate = () => {
      const current = readCurrent()
      const next = patrolStartState(current)
      const retry = startNotice.recovery ? patrolRecoveryState(current, next.mode.kind) : undefined
      if (startNotice.scope !== startNoticeScope(next.token, retry))
        setStartNotice((notice) => notice === startNotice ? null : notice)
    }
    const unsubscribe = [useEngine.subscribe(invalidate), useUi.subscribe(invalidate), qc.getQueryCache().subscribe((event) => {
      if (event.type === 'updated' && ['config', 'health', 'maps', 'routes', 'gates', 'perception-models'].includes(String(event.query.queryKey[0]))) invalidate()
    })]
    return () => unsubscribe.forEach((stop) => stop())
  }, [qc, readCurrent, startNotice])
  const start = async (recoveryKey?: string) => {
    if (inFlight.current || preparing) return
    const initialContext = readCurrent()
    if (initialContext.flightMode !== flightMode || (following && recoveryKey !== undefined)) return
    const initial = patrolStartState(initialContext)
    // 未提交的门控由下方常规提示说明，不作为请求失败。过时的点击不能启动另一条航线。
    if (initial.problem || initial.token !== state.token) return
    const retry = recoveryKey === undefined ? undefined : patrolRecoveryState(initialContext, initial.mode.kind)
    if (retry && (retry.problem || retry.key !== recoveryKey)) {
      setStartNotice({ scope: startNoticeScope(initial.token, retry), recovery: true, kind: 'cancelled',
        message: '失败航线的恢复状态已变化，请重新检查后再试' })
      return
    }
    inFlight.current = true
    onPreparingChange(true)
    setStartNotice(null)
    setSessionOnly(false)
    // 初始token永不重置。只允许本次明确请求的字段从before变到after；其他变化永久作废。
    let changed = false
    let ownOperation: unknown = null
    const ownWrites: Record<string, PatrolStartWrite> = {}
    const confirmedTransitions = new Set<string>()
    const initialItems = initialContext.schema.data?.categories?.flatMap((category) => category.items) ?? []
    const initialValue = (key: string) => initialItems.find((item) => item.key === key)?.value
    const allowWrite = (key: string, after: unknown) => { ownWrites[key] = { before: initialValue(key), after } }
    const observe = () => {
      const current = readCurrent()
      const next = patrolStartState(current, ownWrites)
      const nextRecovery = retry && patrolRecoveryState(current, next.mode.kind)
      const observedItems = current.schema.data?.categories?.flatMap((category) => category.items) ?? []
      for (const [key, write] of Object.entries(ownWrites)) {
        const matches = JSON.stringify(observedItems.find((item) => item.key === key)?.value) === JSON.stringify(write.after)
        if (matches) confirmedTransitions.add(key)
        else if (confirmedTransitions.has(key)) changed = true
      }
      if (
        changed ||
        next.token !== initial.token ||
        (nextRecovery && (nextRecovery.problem || nextRecovery.key !== recoveryKey)) ||
        !current.schema.data?.ready ||
        current.schema.error ||
        current.health.error ||
        current.maps.error ||
        current.routes.error ||
        current.gates.error ||
        next.perceptionProblem ||
        current.mapPending ||
        (current.configPending && ownOperation === null) ||
        current.conversionProblem
      ) {
        changed = true
      }
    }
    const unsubscribe = [
      qc.getQueryCache().subscribe(observe), useEngine.subscribe(observe), useUi.subscribe(observe),
      qc.getMutationCache().subscribe((event) => {
        if (event.type === 'updated' && event.action.type === 'pending' &&
            event.mutation.options.mutationKey?.[0] === 'config-write' &&
            event.mutation.state.variables !== ownOperation) {
          changed = true
        }
      }),
    ]
    const ensureCurrent = () => {
      observe()
      if (!mounted.current || changed) throw new Error(retry
        ? '恢复条件已变化，请重新检查后再试' : '启动条件已变化，请重新检查后开始')
    }
    let phase = '校准策略设置失败'
    try {
      if (initial.calibration?.value !== initial.requiredCalibration) {
        ensureCurrent()
        allowWrite(PATROL_CALIBRATION_KEY, initial.requiredCalibration)
        const operation = { key: PATROL_CALIBRATION_KEY, value: initial.requiredCalibration }
        ownOperation = operation
        const result = await set.mutateAsync(operation)
        ownOperation = null
        if (!result.ok) throw new Error(result.error ?? '后端未确认混合定位')
        const confirmed = result.schema?.categories
          ?.flatMap((category) => category.items)
          .find((item) => item.key === PATROL_CALIBRATION_KEY)
        if (result.schema && (!result.schema.ready || confirmed?.value !== initial.requiredCalibration))
          throw new Error('后端未确认混合定位')
        if (mounted.current) setSessionOnly((value) => value || result.readonly === true || readCurrent().health.data?.readonly === true)
      }
      ensureCurrent()
      const currentContext = readCurrent()
      const current = patrolStartState(currentContext, ownWrites)
      const currentItems = currentContext.schema.data?.categories?.flatMap((category) => category.items) ?? []
      const confirmedWrites = Object.entries(ownWrites).every(([key, write]) =>
        JSON.stringify(currentItems.find((item) => item.key === key)?.value) === JSON.stringify(write.after))
      if (current.problem || current.calibration?.value !== initial.requiredCalibration || !confirmedWrites)
        throw new Error(current.problem || '后端尚未确认启动配置，请重新开始')
      if (following) {
        phase = '跟飞未开始'
        const route = current.followRoute
        if (!route) throw new Error('请明确勾选一条已保存的录制航线')
        await launchFollow.mutateAsync({ mid: currentContext.mapId, route, stillSelected: () => {
          observe()
          return mounted.current && !changed
        } })
        return
      }
      phase = retry ? '恢复失败' : '启动失败'
      const recoveryToken = retry?.recovery?.token
      await cmd.mutateAsync(recoveryToken || current.perceptionFingerprint ? {
        action: 'start',
        ...(current.perceptionFingerprint ? { expected_perception: current.perceptionFingerprint } : {}),
        ...(recoveryToken ? { recovery_token: recoveryToken } : {}),
      } : 'start')
    } catch (error) {
      observe()
      const current = readCurrent()
      const currentState = patrolStartState(current, ownWrites)
      const currentRetry = retry && patrolRecoveryState(current, currentState.mode.kind)
      const sameScope = startNoticeScope(currentState.token, currentRetry) === startNoticeScope(initial.token, retry)
      if (mounted.current && (sameScope || (changed && !following))) {
        // 自己已确认的配置写入会改变实际 token，用写入后的快照显示本次结果。
        const scope = startNoticeScope(patrolStartState(current).token, currentRetry)
        setStartNotice({ scope, recovery: Boolean(retry), kind: changed ? 'cancelled' : 'failure', message: changed
          ? retry ? '恢复已取消：恢复条件已变化，请重新检查后再试' : '启动已取消：启动条件已变化，请重新检查后开始'
          : `${phase}：${error instanceof Error ? error.message : '请重试'}` })
      }
    } finally {
      unsubscribe.forEach((stop) => stop())
      inFlight.current = false
      if (mounted.current) onPreparingChange(false)
    }
  }

  if (isTaskActive(snapshot)) {
    return (
      <div className="grid grid-cols-2 gap-2">
        {snapshot.paused ? (
          <Button size="lg" disabled={busy} onClick={() => cmd.mutate('resume')}>
            <Play /> 继续
          </Button>
        ) : snapshot.running ? (
          <Button size="lg" variant="secondary" disabled={busy} onClick={() => cmd.mutate('pause')}>
            <Pause /> 暂停
          </Button>
        ) : (
          <p className="text-xs text-muted-foreground">{snapshot.preparing ? '正在校验并准备任务，可随时停止…' : '任务已启用，等待引擎执行…'}</p>
        )}
        <Button
          size="lg"
          variant="outline"
          className="text-destructive hover:text-destructive"
          disabled={busy}
          onClick={() => cmd.mutate('stop')}
        >
          <Square /> 停止
        </Button>
        {cmd.error && <p className="col-span-2 text-xs text-destructive">{cmd.error.message}</p>}
      </div>
    )
  }
  const problem = preparing
    ? (following ? '正在准备跟飞，请稍候' : '正在准备巡航，请稍候')
    : state.problem
  const recoveryProblem = recoveryState.problem
  const canRecover = !following && Boolean(recovery && !recoveryProblem && recoveryState.key)
  const description = state.mode.kind === 'demo' ? '演示模式：仅用于界面预览，不会执行线路。'
    : following ? `按录制轨迹跟飞「${state.followRoute?.name || state.followRoute?.id || '未选择'}」` : state.selection.description
  return (
    <div className="flex flex-col gap-2">
      {canRecover && recovery && (
        <div id="patrol-recovery-help" className="space-y-1 break-words rounded-xl border border-warning/25 bg-warning/[0.06] px-3 py-2 text-xs leading-relaxed">
          <p className="font-medium">「{recoveryRoute?.name || recovery.route_id}」第 {recovery.waypoint} 航点失败 · {recovery.pending} 条待恢复</p>
          <p>失败处理：{recovery.label}。{recovery.policy === 'rejoin' && '近场接回尚未启用，改用传送（TP）。'}</p>
          <p>从起点传送重跑此线路；已下发或已完成的升降动作不会重发（跳过 {recovery.skipped_altitudes} 个）。</p>
          <p className="font-medium">{RECOVERY_FOCUS_HINT}</p>
        </div>
      )}
      <div className={canRecover ? 'grid grid-cols-2 gap-2' : 'grid'}>
        <Button size="lg" className="min-w-0 px-2" disabled={busy || Boolean(problem)} onClick={() => void start()}>
          <Play /> {state.mode.startLabel}
        </Button>
        {canRecover && <Button
          size="lg"
          variant="secondary"
          className="min-w-0 px-2"
          aria-describedby="patrol-recovery-help"
          disabled={busy || Boolean(problem)}
          onClick={() => { if (recoveryState.key) void start(recoveryState.key) }}
        >
          <RotateCcw /> 失败后继续
        </Button>}
      </div>
      <p className="text-center text-xs text-muted-foreground">{problem || description}</p>
      {sessionOnly && (
        <p role="status" className="text-center text-xs text-muted-foreground">
          只读模式：已确认配置仅对当前会话生效，未写盘。
        </p>
      )}
      {noticeMatches && (startNotice.kind === 'failure' ? !problem && (
        <p role="alert" className="text-center text-xs text-destructive">{startNotice.message}</p>
      ) : (
        <p role="status" className="text-center text-xs text-muted-foreground">{startNotice.message}</p>
      ))}
    </div>
  )
}
