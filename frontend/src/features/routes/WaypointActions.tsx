import { ArrowDown, ArrowUp, Plus, Sprout, Swords, Trash2, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { Segmented } from '@/components/ui/segmented'
import { WaypointNumber } from './WaypointNumber'
import {
  BASELINE_PANEL_SPEED,
  convertVerticalModeSeconds,
  formatSecondsCompact,
  localSmoothToBaseline900,
  normalizePanelSpeed,
} from '@/lib/altitude-speed'
import { useConfigSchema } from '@/lib/queries'
import { actionNames, upgradeRouteActions } from '@/lib/route-departure'
import type { Route, Waypoint, WaypointAction } from '@/lib/types'
import { newId, useRouteDraft } from '@/stores/routeDraft'
import { useState } from 'react'

type AddKind = WaypointAction['kind'] | 'gather' | 'combat'
type ActionPatch = Partial<Pick<Waypoint, 'gather_seconds' | 'gather_item' | 'farm_seconds' | 'farm_mode' | 'farm_actions' | 'farm_target'>>

const DEFAULT_COMBAT_ACTIONS = ['e', 'r', 'lmb', 'lmb', 'lmb']
const COMBAT_ACTION_LABELS: Record<string, string> = {
  lmb: '左键',
  e: 'E',
  r: 'R',
  f: 'F拾取',
  '1': '切1',
  '2': '切2',
  '3': '切3',
}
const COMBAT_ACTION_PALETTE = ['lmb', 'e', 'r', 'f', '1', '2', '3'] as const

/** 统一动作列表：起飞、落地、上升、下降、采集与战斗均作为航点动作管理。 */
export function WaypointActions({ route, point, change }: {
  route: Route
  point: Waypoint
  change: (patch: ActionPatch, groupKey?: string) => void
}) {
  const draft = useRouteDraft()
  const config = useConfigSchema()
  const panelSpeed = normalizePanelSpeed(
    config.data?.categories?.flatMap(c => c.items).find(i => i.key === '飞行速度(单位)')?.value,
  )
  const panelRounded = Math.round(panelSpeed)
  const pointId = point.id
  const departure = route.waypoints[0]?.id === pointId
  const displayed = upgradeRouteActions(route).waypoints.find(p => p.id === pointId)?.actions ?? []
  const gathering = !point.departure_ref && (point.gather_seconds ?? 0) > 0
  const farming = !point.departure_ref && (point.farm_seconds ?? 0) > 0
  const canFarm = !point.departure_ref && Boolean(point.ground_arrival)
  const combatActions = point.farm_actions?.length ? point.farm_actions : DEFAULT_COMBAT_ACTIONS
  const [kind, setKind] = useState<AddKind>('ascend')
  const edit = (fn: (actions: WaypointAction[]) => void) => draft.editActions(pointId, fn)

  const addOptions: { value: AddKind; label: string; disabled?: boolean }[] = [
    { value: 'ascend', label: actionNames.ascend },
    { value: 'descend', label: actionNames.descend },
    { value: 'takeoff', label: actionNames.takeoff },
    { value: 'land', label: actionNames.land },
    { value: 'dismount', label: actionNames.dismount },
    { value: 'mount', label: actionNames.mount },
    ...(!point.departure_ref ? [
      { value: 'gather' as const, label: gathering ? '采集（已添加）' : '采集（按 F）', disabled: gathering },
      {
        value: 'combat' as const,
        label: farming ? '战斗刷怪（已添加）' : (canFarm ? '战斗刷怪（可循环）' : '战斗刷怪（需开启陆行到达）'),
        disabled: farming || !canFarm,
      },
    ] : []),
  ]

  const onAdd = () => {
    if (kind === 'gather') {
      if (!gathering) change({ gather_seconds: 2 })
      return
    }
    if (kind === 'combat') {
      if (!farming && canFarm) change({ farm_seconds: 16, farm_mode: 'orbit', farm_actions: [...DEFAULT_COMBAT_ACTIONS] })
      return
    }
    edit(actions => actions.push({
      id: newId('action'),
      kind,
      ...(kind === 'land'
        ? { seconds: 0 }
        : kind === 'ascend' || kind === 'descend'
          ? { seconds: localSmoothToBaseline900(1, panelSpeed), mode: 'smooth' as const }
          : {}),
    }))
  }

  return (
    <section aria-label="航点动作" className="space-y-1.5 border-t border-border/60 pt-1.5">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-[11px] font-medium text-foreground">{departure ? '出发动作' : '到达后动作'}</h3>
        <span className="text-[10px] text-muted-foreground">依次执行后前往下一点</span>
      </div>
      {(displayed.length > 0 || gathering || farming) ? (
        <ol className="space-y-1" aria-label="航点动作顺序">
          {displayed.map((action, index) => {
            const vertical = action.kind === 'ascend' || action.kind === 'descend'
            const resolvedMode: 'smooth' | 'stop' = action.mode ?? ((action.seconds ?? 0) <= 3 ? 'smooth' : 'stop')
            const group = `action:${pointId}:${action.id}`
            return (
              <li key={action.id} data-waypoint-action={action.kind} className="rounded-lg border border-border/70 bg-background/70 px-2 py-1">
                <div className="flex items-center gap-1">
                  <span className="font-mono text-[10px] text-muted-foreground">{index + 1}</span>
                  <b className="min-w-0 flex-1 text-[11px]">{actionNames[action.kind]}</b>
                  {(vertical || action.kind === 'land') && (
                    <label className="flex items-center gap-1 text-[10px] text-muted-foreground">
                      {action.kind === 'land' ? '等' : ''}
                      <WaypointNumber
                        pointId={pointId}
                        field={`action:${action.id}:seconds`}
                        value={action.seconds ?? 0}
                        panelSpeed={vertical && resolvedMode === 'smooth' ? panelSpeed : undefined}
                        className="mt-0 h-5.5 w-14 px-1 text-[11px]"
                        label={`${actionNames[action.kind]}秒数`}
                      />秒
                    </label>
                  )}
                  <Button size="icon-sm" variant="ghost" className="size-5.5" aria-label={`上移动作 ${index + 1}`} disabled={!index} onClick={() => edit(actions => { const [item] = actions.splice(index, 1); actions.splice(index - 1, 0, item) })}><ArrowUp className="size-3" /></Button>
                  <Button size="icon-sm" variant="ghost" className="size-5.5" aria-label={`下移动作 ${index + 1}`} disabled={index === displayed.length - 1} onClick={() => edit(actions => { const [item] = actions.splice(index, 1); actions.splice(index + 1, 0, item) })}><ArrowDown className="size-3" /></Button>
                  <Button size="icon-sm" variant="ghost" className="size-5.5 text-destructive" aria-label={`删除动作 ${index + 1}`} onClick={() => edit(actions => { actions.splice(index, 1) })}><Trash2 className="size-3" /></Button>
                </div>
                {vertical && (
                  <div className="mt-1 space-y-0.5">
                    <Segmented
                      aria-label={`动作 ${index + 1} 升降方式`}
                      className="w-fit p-0.5 [&_button]:h-4.5 [&_button]:px-1.5 [&_button]:text-[10px]"
                      value={resolvedMode}
                      options={[{ value: 'smooth', label: '边飞边调' }, { value: 'stop', label: '悬停调整' }]}
                      onValueChange={mode => draft.editActions(pointId, actions => {
                        const target = actions.find(a => a.id === action.id)
                        if (!target || (target.kind !== 'ascend' && target.kind !== 'descend')) return
                        const oldMode: 'smooth' | 'stop' = target.mode ?? ((target.seconds ?? 0) <= 3 ? 'smooth' : 'stop')
                        const nextMode: 'smooth' | 'stop' = mode === 'smooth' ? 'smooth' : 'stop'
                        if (oldMode !== nextMode && (target.seconds ?? 0) > 0) {
                          target.seconds = convertVerticalModeSeconds(target.seconds ?? 0, target.kind, oldMode, nextMode)
                        }
                        target.mode = nextMode
                      }, group)}
                    />
                    <div className="text-[10px] leading-tight text-muted-foreground/85 tabular-nums">
                      {resolvedMode === 'smooth'
                        ? (panelRounded !== BASELINE_PANEL_SPEED
                          ? `当前面板速 ${panelRounded} · 存盘 900速基准 ${formatSecondsCompact(action.seconds ?? 0, 2)}s`
                          : '当前面板速 900（基准）· 跨坐骑自动适配')
                        : '悬停原地升降 · 不随飞行速度缩放'}
                    </div>
                  </div>
                )}
              </li>
            )
          })}
          {gathering && (
            <li data-waypoint-action="gather" className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 px-2 py-1">
              <div className="flex items-center gap-1">
                <Sprout className="size-3 shrink-0 text-emerald-600" />
                <b className="shrink-0 text-[11px] text-emerald-700 dark:text-emerald-400">采集(F)</b>
                <Input
                  type="number"
                  min={0.5}
                  max={30}
                  step={0.5}
                  aria-label="采集时长(秒)"
                  className="h-5.5 w-13 px-1 text-[11px]"
                  value={point.gather_seconds ?? 2}
                  onChange={event => {
                    const n = Number(event.target.value)
                    if (Number.isFinite(n) && n >= 0 && n <= 30) change({ gather_seconds: n }, `gather:${point.id}`)
                  }}
                />
                <span className="text-[10px] text-muted-foreground">秒</span>
                <Input
                  aria-label="采集物名称"
                  className="h-5.5 min-w-0 flex-1 px-1.5 text-[11px]"
                  maxLength={80}
                  placeholder="物品名(选填)"
                  value={point.gather_item ?? ''}
                  onChange={event => change({ gather_item: event.target.value }, `gather-item:${point.id}`)}
                />
                <Button
                  size="icon-sm"
                  variant="ghost"
                  className="size-5.5 text-destructive"
                  aria-label="删除采集动作"
                  onClick={() => change({ gather_seconds: 0, gather_item: '' })}
                >
                  <Trash2 className="size-3" />
                </Button>
              </div>
            </li>
          )}
          {farming && (
            <li data-waypoint-action="combat" className="space-y-1.5 rounded-lg border border-orange-500/35 bg-orange-500/5 px-2 py-1.5">
              <div className="flex items-center gap-1">
                <Swords className="size-3 shrink-0 text-orange-600 dark:text-orange-400" />
                <b className="shrink-0 text-[11px] text-orange-700 dark:text-orange-400">战斗刷怪</b>
                {!canFarm && <span className="text-[10px] text-amber-600 dark:text-amber-400">（需开启陆行到达才生效）</span>}
                <Input
                  type="number"
                  min={1}
                  max={180}
                  step={1}
                  aria-label="刷怪时长(秒)"
                  className="h-5.5 w-14 px-1 text-[11px]"
                  value={point.farm_seconds ?? 16}
                  onChange={event => {
                    const n = Number(event.target.value)
                    if (Number.isFinite(n) && n >= 0 && n <= 180) change({ farm_seconds: n }, `farm:${point.id}`)
                  }}
                />
                <span className="text-[10px] text-muted-foreground">秒</span>
                <Input
                  aria-label="刷怪目标名称"
                  className="h-5.5 min-w-0 flex-1 px-1.5 text-[11px]"
                  maxLength={80}
                  placeholder="目标(如浮蝶/幻蝶)"
                  value={point.farm_target ?? ''}
                  onChange={event => change({ farm_target: event.target.value }, `farm-target:${point.id}`)}
                />
                <Button
                  size="icon-sm"
                  variant="ghost"
                  className="size-5.5 text-destructive"
                  aria-label="删除战斗刷怪动作"
                  onClick={() => change({ farm_seconds: 0, farm_mode: undefined, farm_actions: undefined, farm_target: '' })}
                >
                  <Trash2 className="size-3" />
                </Button>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <Segmented
                  aria-label="刷怪走位模式"
                  className="w-fit p-0.5 [&_button]:h-4.5 [&_button]:px-1.5 [&_button]:text-[10px]"
                  value={point.farm_mode ?? 'orbit'}
                  options={[{ value: 'orbit', label: '转圈刷怪' }, { value: 'spot', label: '定点刷怪' }]}
                  onValueChange={mode => change({ farm_mode: mode === 'spot' ? 'spot' : 'orbit' })}
                />
                <span className="text-[10px] text-muted-foreground">循环动作（点击可删）</span>
              </div>
              <div className="flex flex-wrap items-center gap-1">
                {combatActions.map((act, idx) => (
                  <button
                    key={`${act}-${idx}`}
                    type="button"
                    title="点击移除此步动作"
                    className="inline-flex items-center gap-0.5 rounded-md border border-orange-500/30 bg-background/85 px-1.5 py-0.5 text-[10px] font-medium text-foreground hover:border-destructive/50 hover:text-destructive"
                    onClick={() => {
                      const next = combatActions.filter((_, i) => i !== idx)
                      change({ farm_actions: next.length ? next : [...DEFAULT_COMBAT_ACTIONS] })
                    }}
                  >
                    <span>{COMBAT_ACTION_LABELS[act] ?? act}</span>
                    <X className="size-2.5 opacity-60" />
                  </button>
                ))}
              </div>
              <div className="flex flex-wrap items-center gap-1 pt-0.5">
                {COMBAT_ACTION_PALETTE.map(tok => (
                  <Button
                    key={tok}
                    type="button"
                    size="sm"
                    variant="outline"
                    disabled={combatActions.length >= 24}
                    className="h-5 px-1.5 text-[10px]"
                    onClick={() => change({ farm_actions: [...combatActions, tok] })}
                  >
                    +{COMBAT_ACTION_LABELS[tok]}
                  </Button>
                ))}
                <button
                  type="button"
                  className="ml-auto text-[10px] text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
                  onClick={() => change({ farm_actions: [...DEFAULT_COMBAT_ACTIONS] })}
                >
                  重置默认
                </button>
              </div>
            </li>
          )}
        </ol>
      ) : (
        <p className="text-[11px] text-muted-foreground">无动作</p>
      )}
      <div className="flex items-center gap-1.5">
        <Select aria-label="新增动作类型" className="h-6.5 min-w-0 flex-1 text-[11px]" value={kind} onValueChange={value => setKind(value as AddKind)} options={addOptions} />
        <Button size="sm" variant="outline" className="h-6.5 px-2 text-[11px]" disabled={displayed.length >= 64 || (kind === 'gather' && gathering) || (kind === 'combat' && (farming || !canFarm))} onClick={onAdd}>
          <Plus className="size-3" />添加
        </Button>
      </div>
    </section>
  )
}
