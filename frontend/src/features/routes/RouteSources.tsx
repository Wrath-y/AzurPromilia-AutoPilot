import { useState } from 'react'
import { Section } from '@/components/shell/Panel'
import { Button } from '@/components/ui/button'
import { Select } from '@/components/ui/select'
import { useMaps, useRouteDraftSource, useViewer } from '@/lib/queries'
import type { Route, RoutePreviewResponse } from '@/lib/types'
import { isTaskActive } from '@/lib/patrol-state'
import { isRecordedRoute } from '@/lib/route-departure'
import { useEngine } from '@/stores/engine'
import { useRouteDraft, confirmRouteLeave, copyRoute } from '@/stores/routeDraft'
import { useUi } from '@/stores/ui'

/** 来源先预览，再明确载入未保存草稿；每次载入使用新ID，绝不覆盖原库。 */
export function RouteSources({ mid, onAdopt }: { mid: string; onAdopt?: () => void }) {
  const [scope, setScope] = useState<'pending' | 'all'>('pending')
  const [run, setRun] = useState('')
  const [rid, setRid] = useState('')
  const [preview, setPreview] = useState<RoutePreviewResponse | null>(null)
  const [message, setMessage] = useState('')
  const maps = useMaps()
  const source = useRouteDraftSource(mid)
  const viewer = useViewer(mid, run || null)
  const active = useEngine(state => isTaskActive(state.snapshot) || state.snapshot.recording_active === true)
  const plans = viewer.data?.planned_routes.filter((route) => route.geometry_source === 'report_snapshot') ?? []
  const adopt = async (route: Route, note: string, revision: string) => {
    if (maps.data?.find((map) => map.id === mid)?.revision !== revision) {
      setPreview(null)
      setMessage('目录已变化，请重新创建候选。')
      return
    }
    if (useUi.getState().mapId !== mid || active) return
    const mode = isRecordedRoute(route) ? 'record' : 'edit'
    if (useUi.getState().routeMode !== mode) useUi.getState().setRouteMode(mode)
    if (!(await confirmRouteLeave(false))) return
    useRouteDraft
      .getState()
      .install(
        copyRoute(route),
        true,
      )
    setMessage(`${note} 已载入未保存草稿，请核对后保存。`)
    onAdopt?.()
  }
  const request = async (report: boolean) => {
    useRouteDraft.getState().setSaving(true)
    setMessage('')
    try {
      const result = await source.mutateAsync(
        report ? { action: 'report', run, route: rid } : { action: 'generate', scope },
      )
      useRouteDraft.getState().setSaving(false)
      if (report && result.route) await adopt(result.route, result.note, result.map_revision)
      else {
        setPreview(result)
        setMessage(
          result.routes?.length
            ? '候选已生成，尚未改动当前草稿或航线库。'
            : '当前范围没有可用候选，请检查点位、TP或延后原因。',
        )
      }
    } catch {
      /* 原草稿与源报告保留，错误由mutation展示。 */
    } finally {
      useRouteDraft.getState().setSaving(false)
    }
  }
  return (
    <Section title="草稿来源" className="border-t pt-5">
      <details>
        <summary className="cursor-pointer text-xs text-muted-foreground">生成底稿 / 从运行记录载入</summary>
        <fieldset disabled={active || source.isPending} className="mt-3 space-y-3">
          <p className="text-xs text-muted-foreground">
            仅生成候选或复制计划快照，不执行任务、不记录访问、不自动保存。
          </p>
          <Select
            aria-label="生成范围"
            value={scope}
            onValueChange={(value) => setScope(value as 'pending' | 'all')}
            options={[
              { value: 'pending', label: '今日待访问刷新点' },
              { value: 'all', label: '全部刷新点' },
            ]}
          />
          <Button size="sm" variant="outline" onClick={() => void request(false)}>
            生成草稿候选
          </Button>
          {preview && (
            <div className="text-xs">
              <p className="mb-2">换算比例：{preview.units_per_meter ?? '未提供'}单位/米（仅用于几何规划）</p>
              <p>
                几何可覆盖{preview.covered_count ?? 0} / 请求{preview.requested_count ?? 0}点 · 延后
                {preview.deferred_ids?.length ?? 0}点
              </p>
              <p className="mt-2 text-muted-foreground">{preview.note}</p>
              <div className="mt-2 max-h-40 space-y-1 overflow-y-auto">
                {preview.routes?.map((route, index) => (
                  <Button
                    key={route.id}
                    size="sm"
                    variant="ghost"
                    className="h-auto w-full justify-start px-2 py-2 text-left whitespace-normal"
                    onClick={() => adopt(route, `生成候选${index + 1}；${preview.note}`, preview.map_revision)}
                  >
                    载入候选{index + 1} · {route.name} · {route.waypoints.length}点
                  </Button>
                ))}
              </div>
              {!!preview.deferred_ids?.length && (
                <details className="mt-2">
                  <summary>延后点位ID（前100条）</summary>
                  <pre className="mt-2 max-h-32 overflow-auto whitespace-pre-wrap">
                    {preview.deferred_ids.slice(0, 100).join('\n')}
                  </pre>
                </details>
              )}
            </div>
          )}
          <div className="space-y-2 border-t pt-3">
            <Select
              aria-label="来源运行记录"
              value={run}
              placeholder="选择本图记录"
              onValueChange={(value) => {
                setRun(value)
                setRid('')
              }}
              options={(viewer.data?.runs ?? []).map((item) => ({
                value: item.id,
                label: `${item.id.slice(0, 12)} · ${item.status}`,
              }))}
            />
            <Select
              aria-label="报告计划航线"
              value={rid}
              placeholder="选择计划快照"
              onValueChange={setRid}
              options={plans.map((route) => ({ value: route.route_id, label: `${route.route_id} · ${route.name}` }))}
            />
            <Button size="sm" variant="outline" disabled={!run || !rid} onClick={() => void request(true)}>
              载入报告计划
            </Button>
            {run && !plans.length && !viewer.isPending && (
              <p className="text-xs text-warning">此记录没有可载入的计划快照；不以当前库或观测连线代替。</p>
            )}
          </div>
        </fieldset>
        {active && <p className="mt-2 text-xs text-warning">请停止任务后创建来源草稿。</p>}
        {(source.error || viewer.error) && (
          <p role="alert" className="mt-2 text-xs text-destructive">
            {source.error?.message ?? viewer.error?.message}
          </p>
        )}
        {message && (
          <p role="status" className="mt-2 text-xs text-primary">
            {message}
          </p>
        )}
      </details>
    </Section>
  )
}
