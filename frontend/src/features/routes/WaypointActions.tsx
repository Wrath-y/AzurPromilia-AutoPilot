import { ArrowDown, ArrowUp, Plus, Sprout, Trash2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { Segmented } from '@/components/ui/segmented'
import { WaypointNumber } from './WaypointNumber'
import { actionNames, upgradeRouteActions } from '@/lib/route-departure'
import type { Route, Waypoint, WaypointAction } from '@/lib/types'
import { newId, useRouteDraft } from '@/stores/routeDraft'
import { useState } from 'react'

type AddKind = WaypointAction['kind'] | 'gather' | 'combat'
type GatherPatch = Partial<Pick<Waypoint, 'gather_seconds' | 'gather_item'>>

/** 统一动作列表：起飞、落地、上升、下降、采集与战斗均作为航点动作管理。 */
export function WaypointActions({ route, point, change }: {
  route: Route
  point: Waypoint
  change: (patch: GatherPatch, groupKey?: string) => void
}) {
  const draft = useRouteDraft()
  const pointId = point.id
  const departure = route.waypoints[0]?.id === pointId
  const displayed = upgradeRouteActions(route).waypoints.find(p => p.id === pointId)?.actions ?? []
  const gathering = !point.departure_ref && (point.gather_seconds ?? 0) > 0
  const [kind, setKind] = useState<AddKind>('ascend')
  const edit = (fn: (actions: WaypointAction[]) => void) => draft.editActions(pointId, fn)

  const addOptions: { value: AddKind; label: string; disabled?: boolean }[] = [
    { value: 'ascend', label: actionNames.ascend },
    { value: 'descend', label: actionNames.descend },
    { value: 'takeoff', label: actionNames.takeoff },
    { value: 'land', label: actionNames.land },
    ...(!point.departure_ref ? [
      { value: 'gather' as const, label: gathering ? '采集（已添加）' : '采集（按 F）', disabled: gathering },
      { value: 'combat' as const, label: '战斗（敬请期待）', disabled: true },
    ] : []),
  ]

  const onAdd = () => {
    if (kind === 'gather') {
      if (!gathering) change({ gather_seconds: 2 })
      return
    }
    if (kind === 'combat') return
    edit(actions => actions.push({
      id: newId('action'),
      kind,
      ...(kind === 'land' ? { seconds: 0 } : kind === 'ascend' || kind === 'descend' ? { seconds: 1, mode: 'smooth' as const } : {}),
    }))
  }

  return (
    <section aria-label="航点动作" className="space-y-1.5 border-t border-border/60 pt-1.5">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-[11px] font-medium text-foreground">{departure ? '出发动作' : '到达后动作'}</h3>
        <span className="text-[10px] text-muted-foreground">依次执行后前往下一点</span>
      </div>
      {(displayed.length > 0 || gathering) ? (
        <ol className="space-y-1" aria-label="航点动作顺序">
          {displayed.map((action, index) => {
            const vertical = action.kind === 'ascend' || action.kind === 'descend'
            const group = `action:${pointId}:${action.id}`
            return (
              <li key={action.id} data-waypoint-action={action.kind} className="rounded-lg border border-border/70 bg-background/70 px-2 py-1">
                <div className="flex items-center gap-1">
                  <span className="font-mono text-[10px] text-muted-foreground">{index + 1}</span>
                  <b className="min-w-0 flex-1 text-[11px]">{actionNames[action.kind]}</b>
                  {(vertical || action.kind === 'land') && (
                    <label className="flex items-center gap-1 text-[10px] text-muted-foreground">
                      {action.kind === 'land' ? '等' : ''}
                      <WaypointNumber pointId={pointId} field={`action:${action.id}:seconds`} value={action.seconds ?? 0} className="mt-0 h-5.5 w-14 px-1 text-[11px]" label={`${actionNames[action.kind]}秒数`} />秒
                    </label>
                  )}
                  <Button size="icon-sm" variant="ghost" className="size-5.5" aria-label={`上移动作 ${index + 1}`} disabled={!index} onClick={() => edit(actions => { const [item] = actions.splice(index, 1); actions.splice(index - 1, 0, item) })}><ArrowUp className="size-3" /></Button>
                  <Button size="icon-sm" variant="ghost" className="size-5.5" aria-label={`下移动作 ${index + 1}`} disabled={index === displayed.length - 1} onClick={() => edit(actions => { const [item] = actions.splice(index, 1); actions.splice(index + 1, 0, item) })}><ArrowDown className="size-3" /></Button>
                  <Button size="icon-sm" variant="ghost" className="size-5.5 text-destructive" aria-label={`删除动作 ${index + 1}`} onClick={() => edit(actions => { actions.splice(index, 1) })}><Trash2 className="size-3" /></Button>
                </div>
                {vertical && (
                  <Segmented
                    aria-label={`动作 ${index + 1} 升降方式`}
                    className="mt-1 w-fit p-0.5 [&_button]:h-4.5 [&_button]:px-1.5 [&_button]:text-[10px]"
                    value={action.mode ?? ((action.seconds ?? 0) <= 3 ? 'smooth' : 'stop')}
                    options={[{ value: 'smooth', label: '边飞边调' }, { value: 'stop', label: '悬停调整' }]}
                    onValueChange={mode => draft.editActions(pointId, actions => { const target = actions.find(a => a.id === action.id); if (target) target.mode = mode === 'smooth' ? 'smooth' : 'stop' }, group)}
                  />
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
        </ol>
      ) : (
        <p className="text-[11px] text-muted-foreground">无动作</p>
      )}
      <div className="flex items-center gap-1.5">
        <Select aria-label="新增动作类型" className="h-6.5 min-w-0 flex-1 text-[11px]" value={kind} onValueChange={value => setKind(value as AddKind)} options={addOptions} />
        <Button size="sm" variant="outline" className="h-6.5 px-2 text-[11px]" disabled={displayed.length >= 64 || (kind === 'gather' && gathering) || kind === 'combat'} onClick={onAdd}>
          <Plus className="size-3" />添加
        </Button>
      </div>
    </section>
  )
}
