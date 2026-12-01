import { useState } from 'react'
import { Button } from '@/components/ui/button'
import { api } from '@/lib/api'
import { confirmAction } from '@/lib/dialogs'
import type { Route } from '@/lib/types'
import { useRouteDraft } from '@/stores/routeDraft'
import { useUi } from '@/stores/ui'

/** 人工解释已经存在的首个空格，不新增动作；服务器复核此轨、目录出发点和证据。 */
export function TrackDeparturePolicy({ route, mid }: { route: Route; mid: string }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const track = route.input_track
  const first = track?.intervals[0]
  const confirmed = route.departure_input === 'ground_space_confirmed'
  if (!confirmed && (!track || first?.key !== 'Space' || first.phase !== 'air' || track.samples[0]?.phase !== 'air')) return null
  const current = () => useUi.getState().mapId === mid && useRouteDraft.getState().route === route && !useRouteDraft.getState().saving
  const change = async () => {
    if (busy || !current()) return
    setError(''); setBusy(true)
    try {
      if (confirmed) {
        useRouteDraft.getState().edit(r => { delete r.departure_input; delete r.departure_input_digest })
        return
      }
      if (!(await confirmAction('请只在你确定当时从地面长按空格起飞时确认。如果本来就悬停在空中，请取消。复飞不会额外补一次起飞；修改输入或 TP 后须重新确认。', { confirmText: '确认首空格是地面起飞' })) || !current()) return
      const result = await api.confirmGroundSpace(mid, route)
      if (!current()) return
      useRouteDraft.getState().edit(r => { r.departure_input = 'ground_space_confirmed'; r.departure_input_digest = result.digest })
    } catch (e) { if (current()) setError(e instanceof Error ? e.message : '无法核实此轨的起飞声明。') }
    finally { setBusy(false) }
  }
  return <details className="py-1.5 text-xs">
    <summary className="cursor-pointer font-medium">{confirmed ? '起点状态：已确认首个空格是地面起飞' : '起点状态：首个空格被录为空中升高'}</summary>
    <p className="my-1.5 text-muted-foreground">若当时确实从地面长按空格起飞，可为这一条路线确认。只修改草稿，保存后生效。</p>
    <Button size="sm" variant="outline" disabled={busy || (!confirmed && !route.waypoints[0]?.departure_ref)} onClick={()=>void change()}>{confirmed ? '清除起飞确认' : '确认地面起飞…'}</Button>
    {!confirmed && !route.waypoints[0]?.departure_ref && <span> 请先指定目录 TP 起点。</span>}
    {error && <p role="alert" className="text-destructive">{error}</p>}
  </details>
}
