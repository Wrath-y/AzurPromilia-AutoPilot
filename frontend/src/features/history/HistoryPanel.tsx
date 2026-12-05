import { MapReadinessPanel } from '@/components/shell/MapReadinessPanel'
import { useGeometry, useMapReadiness } from '@/lib/queries'
import { useEffect, useRef, useState } from 'react'
import { Download, Upload } from 'lucide-react'
import { confirmAction } from '@/lib/dialogs'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { api } from '@/lib/api'
import { useArchiveRuns, useReports, useHealth } from '@/lib/queries'
import { useEngine } from '@/stores/engine'
import { isTaskActive } from '@/lib/patrol-state'
import { formatDuration, formatPatrolError } from '@/lib/patrol-error'
import { mapController } from '@/features/map/controller'
import { Panel } from '@/components/shell/Panel'
import { Badge } from '@/components/ui/badge'
import { useViewer } from '@/lib/queries'
import { cn } from '@/lib/utils'
import { useUi } from '@/stores/ui'
import type { PlannedRouteInfo, PlannedWaypoint, RecordedFollowHistory, RecordedPlayback } from '@/lib/types'

function FollowCloseout({ data, experimental }: { data: RecordedFollowHistory; experimental: boolean }) {
  return (
    <section className="mt-2.5 rounded-xl border border-border/60 bg-muted/20 p-2.5 text-xs">
      <div className="flex items-center justify-between gap-2">
        <span className="font-medium text-foreground">录制跟飞</span>
        {data.progress_m != null && (
          <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
            已飞 {data.progress_m.toFixed(1)} 米
          </span>
        )}
      </div>
      {data.stop_reason && <p className="mt-1 text-muted-foreground">结束原因：{data.stop_reason}</p>}
      {(data.release_error || data.cleanup_error) && (
        <p className="mt-1 text-warning">{data.release_error || data.cleanup_error}</p>
      )}
      {experimental && data.raw && <details className="mt-2 border-t pt-2">
        <summary className="cursor-pointer font-medium text-muted-foreground">原始诊断</summary>
        <pre className="mt-2 max-h-48 overflow-auto rounded-md bg-muted p-3 select-text">{JSON.stringify(data.raw, null, 2)}</pre>
      </details>}
    </section>
  )
}

function TrackDispatch({ data }: { data: NonNullable<PlannedRouteInfo['dispatch_summary']> }) {
  const failure = data.failure
  return <details className="mt-2 border-t pt-2 text-xs text-muted-foreground">
    <summary className="cursor-pointer font-medium">输入轨回放{data.processed != null && ` · 已处理 ${data.processed} 个事件`}</summary>
    {data.reason && <p className="mt-1">停止原因：{data.reason}</p>}
    {failure ? <p>第 {failure.seq} 个事件（同刻第 {failure.same_time_seq} 个）：{({ turn: '镜头转向', down: '按下', up: '松开' })[failure.kind]}，{({ sent: '已派发', not_sent: '未派发', unconfirmed: '未获确认' })[failure.state]}{failure.late_ms != null && `；距计划时刻 ${failure.late_ms.toFixed(1)} ms`}。</p> : data.reason && <p>本记录没有该事件的单独回执或耗时。</p>}
  </details>
}

function PlaybackDiagnostic({ data }: { data: RecordedPlayback }) {
  const speed = (value: number | null) => value === null ? '未记录' : `${value.toFixed(1)} m/s`
  const sources = { prior: '配置值', prior_or_vo: '配置或视觉运动估计', native_sift: '小地图实测参与规划' }
  return (
    <details className="mt-2 border-t pt-2 text-xs text-muted-foreground">
      <summary className="cursor-pointer font-medium">录制航线复飞诊断</summary>
      <div className="mt-1.5 space-y-1 tabular-nums">
        <p>坐骑配置速度：{speed(data.prior_m_s)} · 最近实测：{speed(data.observed_m_s)}</p>
        <p>最后规划速度：{speed(data.planning_m_s)}（{data.source ? sources[data.source] : '来源未确认'}）</p>
        {data.speed_note && <p>最后未采用实测的原因：{data.speed_note}</p>}
        <p>实际派发：{data.counts ? `停车 ${data.counts.stopped} 次 · 不停 ${data.counts.smooth} 次` : '未记录'}</p>
        {data.w_overlap && <p>全程同持回执：W＋空格 {data.w_overlap.ascend} 次 · W＋Ctrl {data.w_overlap.descend} 次
          {data.w_overlap.unproven > 0 && `；另有 ${data.w_overlap.unproven} 次缺少完整配对`}</p>}
        {data.stop_reason && <p>停车升降原因：{data.stop_reason}</p>}
        {data.interruption && <p>最近一次航中升降中断{data.interruption.waypoint !== null && `（第 ${data.interruption.waypoint} 点）`}：{data.interruption.reason}</p>}
        <p>{data.arrow_wait ? '本次升降后曾等待可信方向箭头；这不是另一次停车升降。' : '等待方向箭头属于保护措施，不计入停车升降次数。'}</p>
      </div>
    </details>
  )
}

interface WaypointRange {
  label: string
  waypoints: PlannedWaypoint[]
  isSingle: boolean
}

function compressWaypointRanges(unreached: PlannedWaypoint[], allWaypoints: PlannedWaypoint[]): WaypointRange[] {
  if (unreached.length === 0) return []
  const indexed = unreached
    .map((wp) => ({
      index: allWaypoints.indexOf(wp) + 1,
      wp,
    }))
    .filter((it) => it.index > 0)
    .sort((a, b) => a.index - b.index)

  if (indexed.length === 0) return []

  const ranges: WaypointRange[] = []
  let startIdx = indexed[0].index
  let endIdx = indexed[0].index
  let groupWps = [indexed[0].wp]

  for (let i = 1; i < indexed.length; i++) {
    const cur = indexed[i]
    if (cur.index === endIdx + 1) {
      endIdx = cur.index
      groupWps.push(cur.wp)
    } else {
      ranges.push({
        label: startIdx === endIdx ? `${startIdx}` : `${startIdx}-${endIdx}`,
        waypoints: groupWps,
        isSingle: startIdx === endIdx,
      })
      startIdx = cur.index
      endIdx = cur.index
      groupWps = [cur.wp]
    }
  }

  ranges.push({
    label: startIdx === endIdx ? `${startIdx}` : `${startIdx}-${endIdx}`,
    waypoints: groupWps,
    isSingle: startIdx === endIdx,
  })

  return ranges
}

/* 运行记录（DESIGN.md §5.4）。旧版把「记录」下拉塞在地图顶栏里，和实时巡航混在一起；
 * 这里单独成页：选中一条记录，地图显示那次的计划航线与实际轨迹（轨迹图层见 TASKS.md F2）。 */
export function HistoryPanel() {
  const { mapId, runId, setRunId, experimentalUnlocked } = useUi()
  const mapContext = useMapReadiness(mapId)
  const geometry = useGeometry(mapId)
  const viewer = useViewer(mapId, runId)
  const reports = useReports(mapId)
  const archive = useArchiveRuns(mapId)
  const health = useHealth()
  const busy = useEngine((state) => !state.connected || isTaskActive(state.snapshot))
  const [message, setMessage] = useState('')
  const [confirming, setConfirming] = useState(false)
  const [exportMode, setExportMode] = useState(false)
  const [selectedRunIds, setSelectedRunIds] = useState<string[]>([])
  const [exportingState, setExportingState] = useState<'local' | 'hub' | null>(null)
  const [showArchive, setShowArchive] = useState(false)

  const runs = viewer.data?.runs ?? []
  const archivedRuns = reports.data?.archived_runs ?? viewer.data?.archived_runs ?? []
  const selectableRunIds = runs.map((r) => r.id)
  const allRunsSelected = selectableRunIds.length > 0 && selectableRunIds.every((id) => selectedRunIds.includes(id))

  const toggleRunSelect = (id: string) => {
    setSelectedRunIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
  }

  const exportBundle = async (targetIds?: string[]) => {
    if (exportingState) return
    const ids = (targetIds ?? selectedRunIds).filter((id) => Boolean(id && id.trim()))
    setExportingState('local')
    setMessage('')
    try {
      const res = await api.exportDiagnostics(
        ids.length > 0
          ? { run_ids: ids, open_folder: true }
          : { run_id: viewer.data?.run_id ?? runId ?? null, open_folder: true },
      )
      const sizeMb = (res.size_bytes / (1024 * 1024)).toFixed(2)
      if (!res.opened_folder) {
        const blob = await api.downloadExportBlob(res.filename)
        const url = URL.createObjectURL(blob)
        const a = document.createElement('a')
        a.href = url
        a.download = res.filename
        a.click()
        setTimeout(() => URL.revokeObjectURL(url), 1000)
      }
      const countLabel = (res.run_count ?? ids.length) > 1 ? `，含 ${res.run_count ?? ids.length} 条记录` : ''
      setMessage(
        `已导出诊断包 ${res.filename}（${sizeMb} MiB${countLabel}，共 ${res.file_count} 个文件${res.truncated ? '，超出体积上限部分已跳过' : ''}）${res.opened_folder ? '，已在文件夹中选中，可直接发给开发者排查。' : '。'}`,
      )
      setExportMode(false)
      setSelectedRunIds([])
    } catch (error) {
      setMessage(error instanceof Error ? error.message : '导出诊断包失败。')
    } finally {
      setExportingState(null)
    }
  }

  const uploadBundleToHub = async () => {
    if (exportingState) return
    const picked = runs.filter((r) => selectedRunIds.includes(r.id))
    if (!picked.length) {
      setMessage('请先勾选至少一条运行记录。')
      return
    }
    setExportingState('hub')
    setMessage('')
    try {
      const ids = picked.map((r) => r.id)
      const res = await api.exportDiagnostics({ run_ids: ids, open_folder: false })
      const blob = await api.downloadExportBlob(res.filename)
      const bytes = await blob.arrayBuffer()
      const mapLabel = geometry.data?.name || mapId
      const title = `运行诊断包 · ${mapLabel} · ${picked.length}条记录`
      const summaryLines = picked.slice(0, 8).map((r) => {
        const ts = new Date(r.modified * 1000).toLocaleString('zh-CN', { hour12: false })
        return `- ${ts} [${r.id.slice(0, 6)}] ${r.route_summary || '巡航'} · ${r.status || '—'}`
      })
      const description = [
        `从记录页勾选上传 ${picked.length} 条运行记录的诊断包（内含运行日志、报告与现场截图）：`,
        ...summaryLines,
        ...(picked.length > 8 ? [`… 另有 ${picked.length - 8} 条记录已随包附上`] : []),
      ].join('\n')
      useUi.getState().setRouteHubIntent({
        action: 'upload_diag',
        filename: res.filename,
        bytes,
        title,
        description,
        category: 'bug_report',
      })
      setExportMode(false)
      setSelectedRunIds([])
      await useUi.getState().setPage('routehub')
    } catch (error) {
      setMessage(`打包上传失败：${error instanceof Error ? error.message : '请稍后重试'}`)
    } finally {
      setExportingState(null)
    }
  }

  const context = useRef({ mapId, runId })
  if (context.current.mapId !== mapId || context.current.runId !== runId) context.current = { mapId, runId }
  useEffect(() => {
    setMessage('')
    setShowArchive(false)
    setExportMode(false)
    setSelectedRunIds([])
  }, [mapId])
  const locked = busy || health.data?.readonly !== false || archive.isPending || confirming
  const manage = async (action: 'archive' | 'restore', requestedIds?: string[]) => {
    if (locked) return
    setConfirming(true)
    const origin = context.current
    try {
      // 每次打开确认都从后端枚举全图报告，不用可能截断或陈旧的列表推断全部。
      const preview = await reports.refetch()
      if (preview.error || !preview.data) throw preview.error ?? new Error('报告预览失败')
      const source = action === 'archive' ? preview.data.runs : preview.data.archived_runs
      const ids = requestedIds ?? source.map((r) => r.id)
      if (!ids.length) {
        setMessage('没有待操作的记录。')
        return
      }
      if (ids.some((id) => !source.some((r) => r.id === id))) throw new Error('记录已变化，请重新选择')
      if (
        !(await confirmAction(
          `确认${action === 'archive' ? '清空当前地图记录列表（可恢复）' : '恢复归档记录'}，共 ${ids.length} 份报告？只修改归档索引，不删除或搬移原报告、截图，不影响发现、每日访问、配置或航线。确认期间新生成的报告不在本次集合内。`,
        ))
      )
        return
      if (useUi.getState().mapId !== mapId || context.current !== origin) {
        setMessage('地图或所选记录已变化，请重新确认。')
        return
      }
      const result = await archive.mutateAsync({ action, ids })
      if (useUi.getState().mapId === mapId)
        setMessage(`已${action === 'archive' ? '归档' : '恢复'} ${result.changed} 份报告，原始文件保留。`)
    } catch (error) {
      if (useUi.getState().mapId === mapId)
        setMessage(error instanceof Error ? error.message : '操作失败，列表未确认修改。')
    } finally {
      setConfirming(false)
    }
  }
  const history = Object.entries(viewer.data?.history ?? {}).sort(([a], [b]) => b.localeCompare(a))

  const totalPlannedWps =
    viewer.data?.total_planned_waypoints ??
    viewer.data?.planned_routes.reduce((acc, r) => acc + (r.waypoints?.length ?? 0), 0) ??
    0
  const totalUnreachedWps =
    viewer.data?.total_unreached_waypoints ??
    viewer.data?.planned_routes.reduce(
      (acc, r) => acc + (r.unreached_count ?? r.waypoints.filter((w) => w.reached !== true && w.status !== 'unconfirmed').length),
      0,
    ) ??
    0
  const totalUnconfirmedWps = viewer.data?.total_unconfirmed_waypoints ??
    viewer.data?.planned_routes.reduce((acc, r) => acc + r.waypoints.filter((w) => w.status === 'unconfirmed').length, 0) ?? 0
  const totalReachedWps = viewer.data?.total_reached_waypoints ??
    Math.max(0, totalPlannedWps - totalUnreachedWps - totalUnconfirmedWps)

  useEffect(() => {
    if (!viewer.data?.run_id) return
    const points = [...viewer.data.planned_routes.flatMap((r) => r.waypoints), ...viewer.data.trajectory]
      .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
      .map((p) => [p.x, p.y] as [number, number])
    return mapController.onReady(() => mapController.fitPoints(points))
    // 仅切记录 / 地图时自动聚焦，不在后台刷新时抢占用户视口。
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [viewer.data?.run_id, mapId])

  if (!mapContext.ready) return <MapReadinessPanel title="记录" context={mapContext} />

  return (
    <Panel title="记录" subtitle={`${runs.length} 次运行${archivedRuns.length ? ` · ${archivedRuns.length} 份归档` : ''}`}>
      <div className="mb-4 flex flex-wrap items-center gap-2 border-b pb-3">
        <Button
          size="sm"
          variant={exportMode ? 'secondary' : 'outline'}
          className="h-7 gap-1.5 text-xs"
          disabled={Boolean(exportingState)}
          title="勾选一条或多条运行记录，可导出诊断包到本地或直接上传到线路库反馈排查"
          onClick={() => {
            if (!runs.length) {
              void exportBundle([])
              return
            }
            setExportMode((v) => {
              const next = !v
              if (next) {
                const activeId = viewer.data?.run_id ?? runId ?? runs[0]?.id
                setSelectedRunIds(activeId && selectableRunIds.includes(activeId) ? [activeId] : selectableRunIds.slice(0, 1))
              } else {
                setSelectedRunIds([])
              }
              return next
            })
          }}
        >
          <Download />
          {exportingState ? '正在打包…' : !runs.length ? '导出日志包' : exportMode ? '退出选择' : '导出/上传'}
        </Button>
        <Button size="sm" variant="outline" className="h-7 text-xs" disabled={locked || !runs.length} onClick={() => void manage('archive')}>
          清空记录
        </Button>
        <Button size="sm" variant="ghost" className="h-7 text-xs" onClick={() => setShowArchive(!showArchive)} aria-expanded={showArchive}>
          归档 · {archivedRuns.length}
        </Button>
        {viewer.data?.run_archived && <Badge tone="warning" className="ml-auto text-[10px]">归档记录</Badge>}
      </div>
      {exportMode && (
        <div className="mb-3 flex flex-wrap items-center gap-2 rounded-xl border border-primary/35 bg-primary/[0.06] px-3 py-2 text-xs">
          <label className="flex cursor-pointer items-center gap-1.5 font-medium text-foreground">
            <Checkbox
              checked={allRunsSelected}
              onCheckedChange={(checked) => setSelectedRunIds(checked === true ? selectableRunIds : [])}
              aria-label="全选导出记录"
            />
            全选
          </label>
          <span className="text-[11px] text-muted-foreground tabular-nums">
            已选 {selectedRunIds.length} 条记录
          </span>
          <div className="ml-auto flex flex-wrap items-center gap-1.5">
            <Button
              size="sm"
              variant="ghost"
              className="h-7 px-2 text-[11px]"
              disabled={Boolean(exportingState)}
              onClick={() => {
                setExportMode(false)
                setSelectedRunIds([])
              }}
            >
              取消
            </Button>
            <Button
              size="sm"
              variant="outline"
              className="h-7 gap-1 px-2.5 text-[11px]"
              disabled={!selectedRunIds.length || Boolean(exportingState)}
              onClick={() => void exportBundle(selectedRunIds)}
            >
              <Download className="size-3" />
              {exportingState === 'local' ? '打包中…' : `导出本地 (${selectedRunIds.length})`}
            </Button>
            <Button
              size="sm"
              variant="default"
              className="h-7 gap-1 px-2.5 text-[11px]"
              disabled={!selectedRunIds.length || Boolean(exportingState)}
              title="将勾选的运行记录诊断包一键上传到线路库反馈排查"
              onClick={() => void uploadBundleToHub()}
            >
              <Upload className="size-3" />
              {exportingState === 'hub' ? '打包中…' : `上传线路库 (${selectedRunIds.length})`}
            </Button>
          </div>
        </div>
      )}
      {(health.data?.readonly || busy || message || archive.error || reports.error || viewer.error) && (
        <div className="mb-3 space-y-1.5 text-xs">
          {health.data?.readonly && <p className="rounded-lg border border-warning/30 bg-warning/10 px-2.5 py-1.5 text-warning">只读模式 · 列表不可修改</p>}
          {busy && <p className="rounded-lg border border-border/60 bg-muted/40 px-2.5 py-1.5 text-muted-foreground">任务运行中，暂不可管理记录。</p>}
          {message && <p role="status" className="rounded-lg border border-primary/20 bg-primary/5 px-2.5 py-1.5 text-primary">{message}</p>}
          {archive.error && <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-destructive">{archive.error.message}</p>}
          {reports.error && <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-destructive">{reports.error.message}</p>}
          {viewer.error && <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-destructive">{viewer.error.message}</p>}
        </div>
      )}
      {showArchive && (
        <div className="mb-4 space-y-2 rounded-xl border border-border/60 bg-muted/20 p-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-muted-foreground">已归档记录</span>
            <Button
              size="sm"
              variant="outline"
              className="h-7 text-xs"
              disabled={locked || !archivedRuns.length}
              onClick={() => void manage('restore')}
            >
              恢复全部
            </Button>
          </div>
          {!archivedRuns.length && <p className="py-1 text-xs text-muted-foreground">暂无归档记录。</p>}
          {archivedRuns.map((r) => (
            <div key={r.id} className="flex items-center gap-2 border-t border-border/50 pt-2">
              <Button
                size="sm"
                variant="ghost"
                className="h-7 min-w-0 flex-1 justify-start truncate text-xs"
                onClick={() => setRunId(r.id)}
                title={r.id}
              >
                {r.id.slice(0, 10)}
              </Button>
              <Button size="sm" variant="ghost" className="h-7 px-2 text-xs" disabled={locked} onClick={() => void manage('restore', [r.id])}>
                恢复
              </Button>
            </div>
          ))}
        </div>
      )}
      {viewer.data?.run_id && (() => {
        const statusFailed = /error|fail|失败|denied|skipped|deferred|abort|cancel|中断|中止|取消|异常|超时|未完成/i.test(viewer.data.status || '')
        const runSucceeded = viewer.data.run_ok !== undefined
          ? viewer.data.run_ok
          : (Boolean(viewer.data.run_passed) && totalUnreachedWps === 0 && !statusFailed)
        const parsed = formatPatrolError(viewer.data.status)
        const elapsed = typeof viewer.data.elapsed_seconds === 'number' ? formatDuration(viewer.data.elapsed_seconds) : ''
        const shortId = viewer.data.run_id ? `#${viewer.data.run_id.slice(0, 8)}` : ''
        const metaLine = [elapsed, shortId].filter(Boolean).join(' · ')
        return (
        <div className="mb-4 rounded-xl border border-border/60 bg-card p-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex min-w-0 items-center gap-1.5">
              {(viewer.data.run_ok !== undefined || (viewer.data.run_passed !== undefined && viewer.data.run_passed !== null)) && (
                <Badge tone={runSucceeded ? 'success' : 'danger'} className="shrink-0 text-[10px]">
                  {runSucceeded ? '已完成' : '未完成'}
                </Badge>
              )}
              <span className={`font-medium break-words ${runSucceeded ? 'text-foreground' : 'text-destructive'}`}>
                {runSucceeded ? '巡航已完成' : parsed.title}
              </span>
            </div>
            {metaLine && (
              <span className="shrink-0 font-mono text-[10px] text-muted-foreground tabular-nums">
                {metaLine}
              </span>
            )}
          </div>
          {!runSucceeded && parsed.cause && (
            <p className="mt-1.5 text-[11px] leading-relaxed text-foreground/90 break-words">
              <span className="text-muted-foreground">原因：</span>
              {parsed.cause}
            </p>
          )}
          {!runSucceeded && parsed.tip && (
            <p className="mt-0.5 text-[11px] leading-relaxed text-muted-foreground break-words">
              <span className="text-foreground/75">建议：</span>
              {parsed.tip}
            </p>
          )}
          {viewer.data.recorded_follow && <FollowCloseout data={viewer.data.recorded_follow} experimental={experimentalUnlocked} />}
          {totalPlannedWps > 0 && (
            <div className="mt-2.5 flex items-center justify-between rounded-lg bg-muted/40 px-2.5 py-2">
              <span className="font-medium tabular-nums">
                已到达 {totalReachedWps} / {totalPlannedWps} 点
              </span>
              <div className="flex flex-wrap justify-end gap-1">
                {totalUnreachedWps > 0 && <Badge tone="danger" dot>未到 {totalUnreachedWps}</Badge>}
                {totalUnreachedWps === 0 && totalUnconfirmedWps === 0 && <Badge tone="success" dot>全部到达</Badge>}
              </div>
            </div>
          )}
        </div>
        )
      })()}
      {viewer.data?.run_id && viewer.data.planned_routes && viewer.data.planned_routes.length > 0 && (
        <div className="mb-4 border-b pb-4 text-xs">
          <div className="mb-2 flex items-center justify-between font-medium text-muted-foreground">
            <span>线路执行明细</span>
            {totalUnreachedWps > 0 && (
              <span className="text-[11px] font-semibold text-destructive">{totalUnreachedWps} 点未到达</span>
            )}
          </div>
          <div className="flex flex-col gap-1.5">
            {viewer.data.planned_routes.map((r, rIdx) => {
              const unreached = r.waypoints.filter((w) => w.reached !== true && w.status !== 'unconfirmed')
              const unconfirmedCount = r.unconfirmed_count ?? r.waypoints.filter((w) => w.status === 'unconfirmed').length
              const reachedCount = r.reached_count ?? r.waypoints.length - unreached.length - unconfirmedCount
              const isExecuted = viewer.data?.recorded_follow?.route_id === r.route_id || r.attempted === true ||
                (viewer.data?.routes_completed?.some((c) => c.route_id === r.route_id) ?? false) ||
                (viewer.data?.current_route as { route_id?: string } | undefined)?.route_id === r.route_id ||
                Boolean(r.recorded_playback || r.dispatch_summary) ||
                r.waypoints.some((w) => w.reached || w.status === 'target' || w.status === 'skipped')
              const isNotRun = reachedCount === 0 && !isExecuted

              if (isNotRun) {
                return (
                  <div
                    key={r.route_id || rIdx}
                    className="flex items-center justify-between rounded-xl border border-border/40 bg-muted/20 px-3 py-2 text-xs text-muted-foreground"
                  >
                    <span className="truncate pr-2 font-medium">{r.name || `线路 ${r.route_id}`}</span>
                    <span className="shrink-0 rounded bg-muted/60 px-1.5 py-0.5 text-[11px] text-muted-foreground">
                      未运行 · {r.waypoints.length} 点
                    </span>
                  </div>
                )
              }

              const ranges = compressWaypointRanges(unreached, r.waypoints)

              return (
                <div
                  key={r.route_id || rIdx}
                  className={cn(
                    'rounded-xl border p-2.5 text-xs transition-colors',
                    unreached.length > 0 ? 'border-destructive/40 bg-destructive/5' : 'border-border/60 bg-card',
                  )}
                >
                  <div className="flex items-center justify-between font-medium">
                    <span className="truncate pr-2 font-semibold text-foreground">
                      {r.name || `线路 ${r.route_id}`}
                    </span>
                    <span
                      className={cn(
                        'shrink-0 tabular-nums font-medium',
                        unreached.length > 0 ? 'text-destructive font-semibold' : unconfirmedCount > 0 ? 'text-muted-foreground' : 'text-primary',
                      )}
                    >
                      {unconfirmedCount > 0 ? `${r.waypoints.length} 点` : `${reachedCount}/${r.waypoints.length} 到达`}
                    </span>
                  </div>
                  {experimentalUnlocked && r.dispatch_summary && <TrackDispatch data={r.dispatch_summary} />}
                  {experimentalUnlocked && r.recorded_playback && <PlaybackDiagnostic data={r.recorded_playback} />}
                  {unreached.length > 0 && (
                    <div className="mt-2 flex flex-col gap-1.5 border-t border-destructive/20 pt-2">
                      <div className="text-[11px] font-medium text-destructive">未到达点位（点击聚焦）</div>
                      <div className="flex flex-wrap gap-1.5">
                        {ranges.map((rg) => (
                          <button
                            key={rg.label}
                            type="button"
                            onClick={() => {
                              if (rg.isSingle) {
                                mapController.flyTo(rg.waypoints[0].x, rg.waypoints[0].y)
                              } else {
                                mapController.fitPoints(rg.waypoints.map((w) => [w.x, w.y] as [number, number]))
                              }
                            }}
                            title={
                              rg.isSingle
                                ? `点 #${rg.label}${rg.waypoints[0].skip_reason ? ` (${rg.waypoints[0].skip_reason})` : ''} · 点击聚焦`
                                : `点 #${rg.label}（共 ${rg.waypoints.length} 点）· 点击聚焦`
                            }
                            className="flex items-center justify-center rounded-md border border-destructive/30 bg-destructive/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-destructive transition-colors hover:bg-destructive hover:text-white"
                          >
                            {rg.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}
      {experimentalUnlocked && viewer.data?.run_id && (
        <details className="mb-4 rounded-xl border border-border/60 bg-muted/15 px-3 py-2 text-xs">
          <summary className="cursor-pointer font-medium text-muted-foreground">开发者诊断数据</summary>
          {Array.isArray(viewer.data.missing_route_ids) && viewer.data.missing_route_ids.length > 0 && (
            <p className="mt-2 text-warning">
              缺失线路快照：{viewer.data.missing_route_ids.map(String).join('、')}
            </p>
          )}
          <h3 className="mt-3 font-medium">TP 观测</h3>
          <pre className="mt-1.5 max-h-40 overflow-auto rounded-md bg-muted p-2.5 select-text">
            {JSON.stringify(viewer.data.tp_observations ?? [], null, 2)}
          </pre>
          <h3 className="mt-3 font-medium">估计与实测误差</h3>
          <pre className="mt-1.5 max-h-40 overflow-auto rounded-md bg-muted p-2.5 select-text">
            {JSON.stringify(viewer.data.estimation_errors ?? [], null, 2)}
          </pre>
        </details>
      )}
      <div className="flex flex-col gap-1.5">
        {runs.map((r, i) => {
          const active = viewer.data?.run_id === r.id
          const checked = selectedRunIds.includes(r.id)
          const failed = r.ok === false || /error|fail|失败|denied|skipped|deferred|abort|cancel|中断|中止|取消|异常|超时|未完成/i.test(r.status)
          return (
            <button
              key={r.id}
              aria-pressed={exportMode ? checked : active}
              data-run-id={r.id}
              title={exportMode ? '勾选/取消勾选以打包导出或上传' : undefined}
              onClick={() => {
                if (exportMode) {
                  toggleRunSelect(r.id)
                  return
                }
                setRunId(i === 0 ? null : r.id)
              }}
              className={cn(
                'flex flex-col gap-1 rounded-xl border px-3 py-2.5 text-left transition-all',
                exportMode && checked
                  ? 'border-primary/50 bg-primary/[0.08] shadow-xs'
                  : active
                    ? 'border-primary/40 bg-primary/[0.06] shadow-xs'
                    : 'border-border/50 bg-card/40 hover:border-border hover:bg-muted/50',
              )}
            >
              <span className="flex items-center gap-2 text-[13px] font-medium">
                {exportMode && (
                  <Checkbox
                    checked={checked}
                    onClick={(e) => e.stopPropagation()}
                    onCheckedChange={() => toggleRunSelect(r.id)}
                    aria-label={`选择记录 ${r.id.slice(0, 6)}`}
                  />
                )}
                <span className={cn('size-1.5 shrink-0 rounded-full', failed ? 'bg-destructive' : 'bg-primary')} />
                <span className="flex-1 tabular-nums">
                  {new Date(r.modified * 1000).toLocaleString('zh-CN', { hour12: false })}
                </span>
                <span className="font-mono text-[10px] text-muted-foreground">{r.id.slice(0, 6)}</span>
              </span>
              <span className="line-clamp-2 pl-3.5 text-xs text-muted-foreground" title={r.status}>
                {r.route_summary || r.id.slice(0, 8)} · {r.status || '—'}
              </span>
            </button>
          )
        })}
        {runs.length === 0 && (
          <div className="rounded-xl border border-dashed border-border/70 bg-muted/20 px-4 py-8 text-center text-sm text-muted-foreground">
            暂无运行记录
          </div>
        )}
      </div>
      {history.length > 0 && (
        <div className="mt-6">
          <div className="mb-2 text-xs font-medium text-muted-foreground">每日访问点位</div>
          <div className="flex flex-col gap-1">
            {history.map(([day, n]) => (
              <div key={day} className="flex items-center gap-3 text-xs">
                <span className="w-20 text-muted-foreground tabular-nums">{day.slice(5)}</span>
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                  <div
                    className="h-full rounded-full bg-primary/70"
                    style={{ width: `${Math.min(100, (n / Math.max(...history.map(([, v]) => v))) * 100)}%` }}
                  />
                </div>
                <span className="w-10 text-right tabular-nums">{n}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </Panel>
  )
}
