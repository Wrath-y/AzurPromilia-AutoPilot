import { useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import { isTaskActive } from '@/lib/patrol-state'
import { useConfigPending, useConfigSchema, useSinglePatrolRoute } from '@/lib/queries'
import type { Route } from '@/lib/types'
import { useEngine } from '@/stores/engine'
import { useRouteDraft } from '@/stores/routeDraft'
import { useUi } from '@/stores/ui'

export function SinglePatrolRoute({ mid, route, saved, readonly }: { mid: string; route: Route; saved: boolean; readonly: boolean }) {
  const config = useConfigSchema(), select = useSinglePatrolRoute(), pending = useConfigPending()
  const available = useEngine(s => s.connected && !isTaskActive(s.snapshot) && !s.snapshot.recording_active)
  const lock = useRef(false)
  const [problem, setProblem] = useState<{ route: Route; text: string }>()
  if (!saved) return null
  const schema = config.data, item = schema?.categories?.flatMap(c => c.items).find(i => i.key === '巡航航线')
  const reason = readonly || schema?.readonly ? '只读模式不能更改巡航选择' : !available ? '请连接引擎并停止任务或录制' :
    pending ? '正在核对配置' : schema?.map_id && schema.map_id !== mid ? '浏览地图与巡航任务地图不同；请先核对任务地图' : !schema?.ready || schema.map_id !== mid || schema.route_options_error || config.isError || !item?.options.includes(route.id) ? '等待当前地图与已保存航线同步' : ''
  const choose = async () => {
    const draft = useRouteDraft.getState()
    if (reason || lock.current || draft.dirty || draft.saving || draft.route !== route) return
    lock.current = true; draft.setSaving(true); setProblem(undefined)
    let verified = false
    try { await select.mutateAsync({ mid, route }); verified = true }
    catch (e) { setProblem({ route, text: e instanceof Error ? e.message : '未确认选择。' }) }
    finally { draft.setSaving(false); lock.current = false }
    const ui = useUi.getState()
    if (verified && ui.page === 'routes' && ui.routeMode === 'edit' && ui.mapId === mid && useRouteDraft.getState().route === route && !useRouteDraft.getState().dirty)
      await ui.setPage('patrol')
  }
  return <><Button size="sm" variant="outline" disabled={!!reason} title={reason || '替换巡航勾选并前往巡航页；不会启动，也不改航线库'} onClick={()=>void choose()}>仅选这条去巡航</Button>
    {reason && <span className="basis-full text-[11px] text-muted-foreground">{reason}</span>}
    {problem?.route === route && <p role="alert" className="basis-full text-xs text-destructive">{problem.text}</p>}</>
}
