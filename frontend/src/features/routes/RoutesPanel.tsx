import { useEffect, useMemo, useRef, useState } from 'react'
import { CloudUpload, Copy, Download, Ellipsis, Eraser, Footprints, ListChecks, LocateFixed, Plane, Plus, RotateCcw, Save, Trash2, Upload, Video } from 'lucide-react'
import { ApiError } from '@/lib/api'
import { hasDialog, confirmAction } from '@/lib/dialogs'
import { departureAltitudeWarnings, isRecordedRoute, shortRouteId } from '@/lib/route-departure'
import { isTaskActive } from '@/lib/patrol-state'
import { numericKey, type NumericField } from '@/lib/numeric-edit'
import { checkPlayback, useConfigItem, useGeometry, useHealth, useMapReadiness, useRecordedEdit, useRecordedFollowPending, useRecordedVerticalPending, useRouteImport, useRoutes, useRouteWrite, useRouteCheck } from '@/lib/queries'
import type { RouteDocument, Route } from '@/lib/types'
import { confirmRouteLeave, copyRoute, newId, numericProblems, useRouteDraft, type MapTool } from '@/stores/routeDraft'
import { deleteRecordedPoints, routeDocumentVersion, sameRecordedVertical } from '@/lib/recorded-edit'
import { useUi } from '@/stores/ui'
import { useEngine } from '@/stores/engine'
import { MapReadinessPanel } from '@/components/shell/MapReadinessPanel'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Segmented } from '@/components/ui/segmented'
import { WaypointTimeline } from './WaypointTimeline'
import { WaypointProperties } from './WaypointProperties'
import { WaypointTools } from './WaypointTools'
import { RouteProblems } from './RouteProblems'
import { RecordingPanel } from './RecordingPanel'
import { RecordedTrackEditor } from './RecordedTrackEditor'
import { combinePlaybackIssues, isPlaybackRunnable } from './PlaybackStatus'
import { routeLibraryOption } from './RecordedRouteBadge'
import { RouteElevationProfile } from './RouteElevationProfile'
import { mapController } from '@/features/map/controller'

/** 两个编辑工作台共享地图；采集引导只由＋打开，不占用普通线路草稿。 */
export function RoutesPanel() {
  const mid = useUi(s => s.mapId), routeMode = useUi(s => s.routeMode), guide = useUi(s => s.recordingGuide)
  const preferencesReady = useUi(s => s.preferencesReady), modeTouched = useUi(s => s.routeModeTouched)
  const lastRoute = useUi(s => s.lastRoutes[mid]?.route_id)
  const mapContext = useMapReadiness(mid), routes = useRoutes(mid), health = useHealth(), geometry = useGeometry(mid)
  const write = useRouteWrite(mid), importer = useRouteImport(mid), inspection = useRouteCheck(mid), recordedEdit = useRecordedEdit(mid)
  const draft = useRouteDraft(), route = draft.route
  const taskLocked = useEngine(s => isTaskActive(s.snapshot) || s.snapshot.recording_active === true)
  const file = useRef<HTMLInputElement>(null)
  const [message, setMessage] = useState(''), [messageTone, setMessageTone] = useState<'info' | 'error'>('info')
  const [moreOpen, setMoreOpen] = useState(false), [newOpen, setNewOpen] = useState(false)
  const [legacyPointEditor, setLegacyPointEditor] = useState(false)
  const quickScanItem = useConfigItem('快速扫描刷新')
  const quickScanOn = quickScanItem?.value === true
  const allLibrary = useMemo(() => routes.data?.route_store?.routes ?? [], [routes.data])
  const library = useMemo(() => {
    const byMode = allLibrary.filter(r => isRecordedRoute(r) === (routeMode === 'record'))
    if (routeMode === 'edit' && quickScanOn) {
      const filtered = byMode.filter(r => !/^10[01]0\d\d$/.test(r.id))
      if (filtered.length > 0) return filtered
    }
    return byMode
  }, [allLibrary, routeMode, quickScanOn])
  const readonly = health.data?.readonly !== false || routes.data?.readonly !== false
  const followPending = useRecordedFollowPending()
  const verticalPending = useRecordedVerticalPending()
  const pending = write.isPending || importer.isPending || inspection.isPending || recordedEdit.isPending || draft.saving
  const busy = pending || taskLocked || followPending || verticalPending
  const inputProblems = numericProblems(draft.numericEdits, route)
  const recorded = !!route && isRecordedRoute(route), point = route?.waypoints.find(p => p.id === draft.selected)
  const isMacro = !!route?.macro_track
  const departureWarnings = useMemo(() => (route?.input_track || route?.macro_track) ? [] : departureAltitudeWarnings(route?.waypoints ?? [], route ?? undefined), [route])
  const fingerprint = JSON.stringify(route)
  const validation = draft.validation?.mapId === mid && draft.validation.revision === geometry.data?.revision ? draft.validation : null
  const error = (write.variables?.action === 'save' && JSON.stringify(write.variables.route) !== fingerprint ? null : write.error) ?? importer.error ?? recordedEdit.error ?? routes.error

  useEffect(() => {
    const current = useRouteDraft.getState()
    if (!preferencesReady || current.saving || taskLocked || useUi.getState().recordingGuide) return
    // 最近实际执行可能在录制库；仅首次恢复，用户手动选过工作台或有脏草稿时不抢占。
    const recent = allLibrary.find(r => r.id === lastRoute)
    const recentMode = recent && (isRecordedRoute(recent) ? 'record' : 'edit')
    if (recent && !modeTouched && !current.anyDirty()) {
      if (routeMode !== recentMode) { useUi.getState().setRouteMode(recentMode!, true); return }
      if (current.route?.id !== recent.id) { current.install(recent); return }
    }
    if (current.route || current.workspace !== routeMode) return
    const initial = library.find(r => r.id === lastRoute) ?? library.find(r => r.id === routes.data?.route_store?.active_route_id) ?? library[0]
    if (initial) current.install(initial)
  }, [library, allLibrary, lastRoute, routes.data, routeMode, draft.saving, preferencesReady, modeTouched, taskLocked])
  useEffect(() => {
    if (route && !guide) return mapController.onReady(() => mapController.fitPoints(route.waypoints.map(p => [p.x, p.y])))
    // 拖点和数字编辑不抢走视口。
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [route?.id, routeMode, guide])
  useEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      const state = useRouteDraft.getState(), ui = useUi.getState(), snapshot = useEngine.getState().snapshot
      if (ui.page !== 'routes' || ui.recordingGuide || event.defaultPrevented || hasDialog() || state.saving || isTaskActive(snapshot) || snapshot.recording_active) return
      const target = event.target as HTMLElement
      if (target?.isContentEditable || target?.closest('input, textarea, select')) return
      if (event.key === 'Delete' && state.mapEditing && !state.route?.input_track) { event.preventDefault(); state.removeSelected() }
      if ((event.ctrlKey || event.metaKey) && !event.altKey && !event.isComposing) {
        const key = event.key.toLowerCase()
        if (key === 'z' || (key === 'y' && !event.shiftKey)) { event.preventDefault(); if (event.shiftKey || key === 'y') state.redo(); else state.undo() }
      }
    }
    window.addEventListener('keydown', keydown)
    return () => window.removeEventListener('keydown', keydown)
  }, [])

  const validate = async (current: Route) => {
    draft.clearValidation()
    const result = await inspection.mutateAsync(current)
    if (!draft.setValidation({ mapId: mid, revision: result.map_revision, fingerprint: JSON.stringify(current), issues: result.issues })) throw new Error('草稿已变化，请重新检查。')
    return result.valid
  }
  const inspect = async () => {
    if (busy || !draft.commitNumeric()) return
    const current = useRouteDraft.getState().route
    if (!current) return
    draft.setSaving(true); setMessage(''); setMessageTone('info')
    try {
      if (await validate(current) && current.input_track) {
        const result = await checkPlayback(mid, current, new AbortController().signal)
        const issues = combinePlaybackIssues(result)
        if (isPlaybackRunnable(result)) {
          setMessageTone('info')
          setMessage('检查通过，可直接保存并在巡航页运行。')
        } else {
          setMessageTone('error')
          setMessage(`检查未通过：${issues.join('；') || '暂不满足巡航条件。'}`)
        }
      }
    } catch (error) { setMessageTone('error'); setMessage(error instanceof Error ? error.message : '检查未完成。') }
    finally { draft.setSaving(false) }
  }
  const locateProblem = (id: string, field?: string) => {
    const current = useRouteDraft.getState().route?.waypoints.find(p => p.id === id)
    if (!current) return
    draft.select(id); mapController.flyTo(current.x, current.y)
    window.requestAnimationFrame(() => document.querySelector<HTMLInputElement>(`input[data-waypoint-input='${numericKey(id, field && ['x', 'y', 'altitude_seconds', 'landing_seconds'].includes(field) ? field as NumericField : 'x')}']`)?.focus({ preventScroll: true }))
  }
  const choose = async (id: string) => {
    if (busy) return
    const target = library.find(r => r.id === id)
    if (target && await confirmRouteLeave()) { useUi.setState({ routeModeTouched: true }); draft.install(target); setMessage(''); setLegacyPointEditor(false) }
  }
  const create = async (kind: 'flight' | 'ground' | 'copy') => {
    if (busy) return
    const original = useRouteDraft.getState().route
    if (kind !== 'copy' && useUi.getState().routeMode !== 'edit') useUi.getState().setRouteMode('edit')
    if (!(await confirmRouteLeave())) return
    const next = kind === 'copy' && original ? { ...copyRoute(original), name: `${original.name} · 副本` } : { id: newId('custom'), name: kind === 'ground' ? '新建路线' : '新建航线', actions_version: 1 as const, waypoints: [] }
    if (kind === 'copy' && !original) return
    draft.install(next, true)
    if (kind !== 'copy') { draft.setNewLegMode(kind === 'ground'); draft.setMapTool('edit') }
    setNewOpen(false); setMessage(kind === 'copy' ? '副本尚未保存。' : '点击空白追加点，点击线段插点，直接拖动点调整。')
  }
  const run = async (operation: Parameters<typeof write.mutateAsync>[0]) => {
    if (busy || readonly) return
    if (operation.action === 'save') {
      if (!draft.commitNumeric()) return
      const current = useRouteDraft.getState().route
      if (!current) return
      operation = { ...operation, route: current }
    }
    if ((operation.action === 'reset' || operation.action === 'delete') && !(await confirmAction('确认执行？当前工作台草稿将被替换，原始运行记录保留。'))) return
    const currentId = useRouteDraft.getState().route?.id, knownIds = new Set(allLibrary.map(r => r.id))
    draft.setSaving(true); setMessage(''); setMessageTone('info')
    try {
      if (operation.action === 'save') {
        if (!(await validate(operation.route))) return
        if (operation.route.input_track) {
          const check = await checkPlayback(mid, operation.route, new AbortController().signal)
          const issues = combinePlaybackIssues(check)
          if (!isPlaybackRunnable(check)) {
            setMessageTone('error')
            setMessage(`无法保存，该录制线路暂不能巡航：${issues.join('；') || '预检未通过。'}`)
            return
          }
        }
      }
      const result = await write.mutateAsync(operation)
      if (result.readonly) { setMessage('只读会话：未保存，草稿仍保留。'); return }
      const saved = operation.action === 'save'
        ? result.route_store?.routes.find(r => r.id === operation.route.id)
        : result.route_store?.routes.find(r => r.id === result.route_id) ?? result.route_store?.routes.find(r => r.id === currentId) ?? result.route_store?.routes.find(r => !knownIds.has(r.id)) ?? result.route_store?.routes.find(r => isRecordedRoute(r) === (routeMode === 'record'))
      if (operation.action === 'save' && (result.ok !== true || !saved || (operation.route.input_track && !saved.input_track) ||
          !sameRecordedVertical(operation.route.recorded_vertical, saved.recorded_vertical))) {
        setMessage('后端未确认保存当前线路，草稿仍保留。'); return
      }
      if (saved) {
        const selected = useRouteDraft.getState().selected
        draft.install(saved)
        if (operation.action === 'save' && saved.waypoints.some(p => p.id === selected)) draft.select(selected)
      } else draft.clear()
      setMessage(operation.action === 'save' ? (saved?.input_track ? '录制线路已保存，可在巡航页勾选直接运行。' : '线路已保存。') : '线路库已更新。'); setMoreOpen(false)
    } catch (error) {
      if (error instanceof ApiError && error.issues.length && operation.action === 'save') draft.setValidation({ mapId: mid, revision: geometry.data?.revision ?? '', fingerprint: JSON.stringify(operation.route), issues: error.issues })
      else setMessage(error instanceof Error ? error.message : '操作失败，草稿已保留。')
    } finally { draft.setSaving(false) }
  }
  const importFile = async (selected?: File) => {
    if (!selected || busy) return
    draft.setSaving(true); setMessage('')
    try {
      if (selected.size > 4 * 1024 * 1024) throw new Error('线路 JSON 不能超过 4 MiB。')
      const result = await importer.mutateAsync(JSON.parse(await selected.text()))
      draft.setSaving(false)
      const mode = isRecordedRoute(result.route) ? 'record' : 'edit'
      if (mode !== useUi.getState().routeMode) useUi.getState().setRouteMode(mode)
      if (!(await confirmRouteLeave(false))) return
      draft.install(result.route, true); setMessage('已导入草稿，尚未保存。'); setMoreOpen(false)
    } catch (error) { setMessage(`导入失败，草稿已保留：${error instanceof Error ? error.message : '未知错误'}`) }
    finally { draft.setSaving(false); if (file.current) file.current.value = '' }
  }
  const exportFile = async () => {
    if (busy || !draft.commitNumeric()) return
    const current = useRouteDraft.getState().route
    if (!current) return
    draft.setSaving(true)
    const isDraft = useRouteDraft.getState().dirty
    try {
      const version = routeDocumentVersion(current)
      const checked = await importer.mutateAsync({ schema_version: version, map_id: mid, route: current })
      if (!sameRecordedVertical(current.recorded_vertical, checked.route.recorded_vertical)) throw new Error('后端未确认升降编辑，未导出。')
      const doc: RouteDocument = { schema_version: version, map_id: mid, route: checked.route }
      const url = URL.createObjectURL(new Blob([JSON.stringify(doc, null, current.input_track ? undefined : 2)], { type: 'application/json' }))
      const anchor = document.createElement('a'); anchor.href = url; anchor.download = `patrol-route-${current.id}.json`; anchor.click()
      setTimeout(() => URL.revokeObjectURL(url), 1000); setMessage(isDraft ? '当前草稿已校验并导出，未写入航线库。' : '已保存线路已校验并导出。')
      return true
    } catch (error) { setMessage(`导出失败：${error instanceof Error ? error.message : '未知错误'}`); return false }
    finally { draft.setSaving(false) }
  }
  const uploadToRouteHub = async () => {
    if (busy || !draft.commitNumeric()) return
    const current = useRouteDraft.getState().route
    if (!current) return
    draft.setSaving(true)
    setMessageTone('info')
    setMessage('正在校验线路并跳转线路库…')
    let checkedRoute: Route | null = null
    let doc: RouteDocument | null = null
    try {
      const version = routeDocumentVersion(current)
      const checked = await importer.mutateAsync({ schema_version: version, map_id: mid, route: current })
      if (!sameRecordedVertical(current.recorded_vertical, checked.route.recorded_vertical)) {
        throw new Error('后端未确认升降编辑，暂不能上传。')
      }
      checkedRoute = checked.route
      doc = { schema_version: version, map_id: mid, route: checked.route }
    } catch (error) {
      setMessageTone('error')
      setMessage(`准备上传失败：${error instanceof Error ? error.message : '未知错误'}`)
      draft.setSaving(false)
      return
    }
    // 必须先解除 saving 锁，否则 setPage 会被 saving 守卫拦截
    draft.setSaving(false)
    setMoreOpen(false)
    useUi.getState().setRouteHubIntent({
      action: 'upload',
      mapId: mid,
      route: checkedRoute,
      document: doc,
      filename: `patrol-route-${current.id}.json`,
    })
    await useUi.getState().setPage('routehub')
  }
  const remove = async () => {
    if (busy || !route || !point) return
    if (!route.input_track) { draft.removeSelected(); return }
    try { await recordedEdit.mutateAsync({ route, candidate: deleteRecordedPoints(route, [point.id], route.recorded_edit?.source_digest ?? '') }); setMessage('已删除选中点并派生跟线，可撤销。') }
    catch (error) { setMessage(error instanceof Error ? error.message : '删点失败，原草稿已保留。') }
  }
  const reorder = (from: number, to: number) => draft.edit(r => {
    if (to < 0 || to >= r.waypoints.length || from === to) return
    const [p] = r.waypoints.splice(from, 1); r.waypoints.splice(to, 0, p)
  })
  const tool: MapTool = draft.mapEditing ? 'edit' : 'browse'
  const selectedIndex = route?.waypoints.findIndex(p => p.id === draft.selected) ?? -1
  const switches = <div className="flex shrink-0 items-center justify-between gap-2 border-b bg-muted/20 px-4 py-2" data-route-workspace-tabs>
    <Segmented aria-label="线路工作台" className="w-full" value={routeMode} onValueChange={value => { setMoreOpen(false); setNewOpen(false); useUi.getState().setRouteMode(value === 'record' ? 'record' : 'edit') }} options={[{ value: 'edit', label: '普通线路', disabled: busy }, { value: 'record', label: '手动录制', disabled: busy }]} />
  </div>
  if (guide) return <div className="flex h-full flex-col">{switches}<div className="min-h-0 flex-1"><RecordingPanel key={mid} mid={mid} ready={mapContext.ready} modeSwitch={<Button size="sm" variant="ghost" disabled={pending} onClick={() => useUi.getState().setRecordingGuide(false)}>返回编辑</Button>} adopt={(recordedRoute, issues) => {
    if (useRouteDraft.getState().workspace !== 'record') useUi.getState().setRouteMode('record')
    draft.install(recordedRoute, true); setMessage(['已载入本次录制，尚未保存。', ...issues].join(' ')); useUi.getState().setRecordingGuide(false)
  }} /></div></div>
  if (!mapContext.ready) return <div className="flex h-full flex-col">{switches}<MapReadinessPanel title="线路" context={mapContext}>{draft.anyDirty() && <p className="mt-3 text-xs text-warning">两份编辑草稿保留，地图就绪后可继续。</p>}</MapReadinessPanel></div>
  return <div data-route-workbench data-route-workspace={routeMode} className="flex h-full flex-col">
    {switches}
    <div className="flex shrink-0 items-center justify-end gap-1.5 border-b px-3 py-1.5">
      {route && <span className={draft.dirty ? 'mr-auto inline-flex items-center gap-1 text-[11px] font-medium text-warning' : 'mr-auto text-[11px] text-muted-foreground'}>{draft.dirty && <span className="size-1.5 rounded-full bg-warning" />}{draft.dirty ? '草稿 · 未保存' : '已保存'}</span>}
      <Button size="sm" className="h-7 px-2 text-xs" disabled={busy || readonly || !route || route.waypoints.length < 2 || !draft.dirty || !!inputProblems.length} title={readonly ? '只读会话不写入线路库' : undefined} onClick={() => route && void run({ action: 'save', route })}><Save className="size-3.5" />保存</Button>
      <Button size="icon-sm" variant="ghost" className="size-7 text-destructive hover:bg-destructive/10 hover:text-destructive" aria-label="删除当前线路" title={!route || route.is_default ? '内置默认线路不可删除' : !allLibrary.some(r => r.id === route.id) ? '未保存草稿无需删除' : '删除当前线路'} disabled={busy || readonly || !route || route.is_default || !allLibrary.some(r => r.id === route.id)} onClick={() => route && void run({ action: 'delete', rid: route.id })}><Trash2 className="size-3.5" /></Button>
      <Popover open={newOpen} onOpenChange={setNewOpen}><PopoverTrigger asChild><Button size="icon-sm" variant="outline" className="size-7" aria-label="新建线路" title="新建线路或录制" disabled={busy}><Plus className="size-3.5" /></Button></PopoverTrigger><PopoverContent aria-label="新建线路菜单" className="w-56 space-y-1 p-2">
        <Button size="sm" variant="ghost" className="w-full justify-start" onClick={() => void create('flight')}><Plane />新建飞行线路</Button>
        <Button size="sm" variant="ghost" className="w-full justify-start" onClick={() => void create('ground')}><Footprints />新建陆行线路</Button>
        <Button size="sm" variant="ghost" className="w-full justify-start" onClick={() => { useUi.getState().setRouteMode('record'); useUi.getState().setRecordingGuide(true); setNewOpen(false) }}><Video />新建手动录制</Button>
        <Button size="sm" variant="ghost" className="w-full justify-start" disabled={!route} onClick={() => void create('copy')}><Copy />复制当前线路</Button>
      </PopoverContent></Popover>
      <Popover open={moreOpen} onOpenChange={setMoreOpen}><PopoverTrigger asChild><Button size="icon-sm" variant="ghost" className="size-7" aria-label="线路更多操作" title="线路管理、导入导出与分享" disabled={busy}><Ellipsis className="size-3.5" /></Button></PopoverTrigger><PopoverContent align="end" aria-label="线路管理" onInteractOutside={event => { if (hasDialog()) event.preventDefault() }} className="w-64 p-2">
        <fieldset disabled={busy} className="space-y-2">
          <div className="px-2 pt-1 pb-0.5 text-[11px] font-medium text-muted-foreground">分享到社区</div>
          <Button
            size="sm"
            className="h-8 w-full justify-start gap-2 text-xs"
            disabled={!route || route.waypoints.length < 2 || !!inputProblems.length}
            onClick={() => void uploadToRouteHub()}
          >
            <CloudUpload className="size-3.5" />
            上传到线路库
          </Button>
          <p className="px-2 text-[11px] leading-snug text-muted-foreground">
            免导出文件，直接将当前线路带入线路库发布。
          </p>

          <div className="border-t pt-2">
            <div className="mb-1.5 px-2 text-[11px] font-medium text-muted-foreground">本地文件</div>
            <div className="grid grid-cols-2 gap-1.5 px-1">
              <Button size="sm" variant="outline" className="h-8 gap-1.5 text-xs" onClick={() => file.current?.click()}>
                <Upload className="size-3.5" />
                导入
              </Button>
              <Button size="sm" variant="outline" className="h-8 gap-1.5 text-xs" disabled={!route || route.waypoints.length < 2 || !!inputProblems.length} onClick={() => void exportFile()}>
                <Download className="size-3.5" />
                导出
              </Button>
              <input ref={file} type="file" accept=".json,application/json" aria-label="导入线路 JSON" className="hidden" onChange={event => void importFile(event.target.files?.[0])} />
            </div>
          </div>

          <div className="border-t pt-2">
            <div className="mb-1 px-2 text-[11px] font-medium text-muted-foreground">维护与重置</div>
            <div className="flex flex-col gap-0.5">
              <Button size="sm" variant="ghost" className="h-8 w-full justify-start gap-2 px-2 text-xs" disabled={recorded || !route?.waypoints.length} onClick={async () => { if (await confirmAction('清空当前草稿航点？可撤销，保存前不影响线路库。')) { draft.clearPoints(); setMoreOpen(false) } }}>
                <Eraser className="size-3.5 text-muted-foreground" />
                清空当前航点
              </Button>
              <Button size="sm" variant="ghost" className="h-8 w-full justify-start gap-2 px-2 text-xs" disabled={readonly || !route?.is_default} onClick={() => route && void run({ action: 'reset', rid: route.id })}>
                <RotateCcw className="size-3.5 text-muted-foreground" />
                重置本条为默认
              </Button>
              <Button size="sm" variant="ghost" className="h-8 w-full justify-start gap-2 px-2 text-xs text-destructive hover:bg-destructive/10 hover:text-destructive" disabled={readonly} onClick={() => void run({ action: 'reset', rid: null })}>
                <RotateCcw className="size-3.5" />
                恢复全部出厂线路
              </Button>
            </div>
          </div>
        </fieldset>
      </PopoverContent></Popover>
    </div>
    <div className="flex min-h-0 flex-1 flex-col">
      {(error || message || validation || departureWarnings.length > 0 || taskLocked) && <div className="max-h-20 shrink-0 space-y-1 overflow-y-auto px-3 pt-1.5 pb-1 text-xs">
        {taskLocked && <p role="status" className="rounded-lg border border-warning/30 bg-warning/10 px-2.5 py-1 text-warning">任务运行或录制采集中，编辑已锁定；停止后继续。</p>}
        {error && <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/10 px-2.5 py-1 text-destructive">{error.message}</p>}
        {!!departureWarnings.length && <p className="rounded-lg border border-destructive/30 bg-destructive/10 px-2.5 py-1 text-destructive">{departureWarnings.length} 个旧起飞点未设爬升，请在到达后动作中添加上升。</p>}
        {(message || validation) && <p role={messageTone === 'error' || validation?.issues.length ? 'alert' : 'status'} className={messageTone === 'error' || (!message && validation?.issues.length) ? 'rounded-lg border border-destructive/30 bg-destructive/10 px-2.5 py-1 text-destructive' : 'rounded-lg border border-primary/20 bg-primary/5 px-2.5 py-1 text-primary'}>{message || (validation?.issues.length ? '检查发现问题，请修改后再保存。' : '线路校验通过。')}</p>}
      </div>}
      <fieldset disabled={busy} className="flex min-h-0 min-w-0 flex-1 flex-col">
        <div className="shrink-0 space-y-1.5 px-3 py-1.5">
          <Select aria-label={routeMode === 'record' ? '录制线路库' : '普通线路库'} className="h-8 w-full text-xs" value={route?.id ?? ''} onValueChange={id => void choose(id)} options={[...library.map(r => routeLibraryOption(r)), ...(route && !library.some(r => r.id === route.id) ? [routeLibraryOption(route, true)] : [])]} placeholder="选择线路" />
          {route && (
            <div className="flex items-center gap-1.5">
              <span className="shrink-0 rounded-md border bg-muted/60 px-2 py-1 font-mono text-[11px] text-muted-foreground" title={`完整编号：${route.id}`}>{shortRouteId(route.id)}</span>
              <Input aria-label="线路名称" className="h-8 min-w-0 flex-1 text-xs" maxLength={160} placeholder="输入线路名称" value={route.name} onFocus={() => draft.beginEdit('route:name')} onBlur={() => draft.endEdit('route:name')} onChange={event => draft.edit(r => { r.name = event.target.value }, 'route:name')} />
            </div>
          )}
        </div>
        <div className="flex shrink-0 items-center justify-between gap-1 border-y bg-muted/20 px-3 py-1">
          <div className="flex min-w-0 items-center gap-1.5">
            <h2 className="shrink-0 text-xs font-medium text-foreground">{recorded ? '录制点' : '航点'} <span className="rounded bg-muted px-1 py-px font-mono text-[10px] text-muted-foreground">{route?.waypoints.length ?? 0}</span></h2>
            <RouteProblems route={route} issues={validation?.issues ?? []} locate={locateProblem} />
            {route && <WaypointTools key={`${mid}/${route.id}`} geometry={geometry.data} disabled={busy} />}
          </div>
          <div className="flex shrink-0 items-center gap-0.5">
            <Button size="sm" variant="ghost" className="h-6 gap-1 px-1.5 text-[11px]" aria-label="检查线路" title="检查几何和动作" disabled={!route || !!inputProblems.length} onClick={() => void inspect()}><ListChecks className="size-3" />检查</Button>
            <Button size="sm" variant="ghost" className="h-6 px-1.5 text-[11px]" disabled={!draft.history.length && !Object.keys(draft.numericEdits).length} onClick={draft.undo}>撤销</Button>
            <Button size="sm" variant="ghost" className="h-6 px-1.5 text-[11px]" disabled={!draft.future.length || !!Object.keys(draft.numericEdits).length} onClick={draft.redo}>重做</Button>
          </div>
        </div>
        <RouteElevationProfile route={route} elevation={geometry.data?.elevation} editable={!recorded} disabled={busy} selectedWpIndex={selectedIndex >= 0 ? selectedIndex : null} />
        {route && recorded && !route.input_track && !isMacro && <div className="shrink-0 px-3 pt-1.5"><Button size="sm" variant="outline" className="w-full" onClick={() => setLegacyPointEditor(value => !value)}>{legacyPointEditor ? '返回录制编辑' : '编辑旧格式动作'}</Button></div>}
        {route && recorded && (route.input_track || isMacro || !legacyPointEditor) ? <RecordedTrackEditor key={route.id} route={route} mid={mid} validate={async candidate => (await inspection.mutateAsync(candidate)).valid} /> : route ? <WaypointTimeline route={route} selected={draft.selected} selectionRevision={draft.selectionRevision} select={selected => { draft.select(selected.id); mapController.flyTo(selected.x, selected.y) }} reorder={reorder} insert={before => { draft.insertBetween(before) }} mode={draft.setLegMode} properties={(selected, index) => <WaypointProperties route={route} point={selected} index={index} change={(patch, groupKey) => draft.edit(current => { const target = current.waypoints.find(p => p.id === selected.id); if (target) Object.assign(target, patch) }, groupKey)} />} /> : <p className="px-4 py-8 text-center text-sm text-muted-foreground">{routeMode === 'record' ? '点击右上角 ＋ 新建手动录制，完成采集后在此编辑。' : '点击右上角 ＋ 新建飞机航线或脚印路线。'}</p>}
        {route?.waypoints.length === 0 && <p className="shrink-0 px-4 py-3 text-xs text-muted-foreground">编辑已开启，点击地图开始绘制；也可先设置 TP 出发点。</p>}
      </fieldset>
      <fieldset disabled={busy} data-route-edit-dock data-map-tool={tool} className="shrink-0 space-y-1.5 border-t bg-muted/15 px-3 py-2">
        <div className="flex items-center gap-2"><Segmented aria-label="地图状态" className="w-fit [&_button]:h-6 [&_button]:px-3 [&_button]:text-xs" value={tool} options={[{ value: 'browse', label: '浏览', disabled: !route }, { value: 'edit', label: '编辑', disabled: !route }]} onValueChange={value => draft.setMapTool(value as MapTool)} />
          {!recorded && <Segmented aria-label="新绘制默认移动方式" className="ml-auto w-fit rounded-full p-0.5 [&_button]:h-6 [&_button]:rounded-full [&_button]:px-2 [&_button]:text-xs" value={draft.newLegGround ? 'ground' : 'flight'} options={[
            { value: 'flight', label: <span aria-label="飞机航线" className="inline-flex items-center gap-1"><Plane className="size-3 text-primary" /><span>飞行</span></span> },
            { value: 'ground', label: <span aria-label="脚印路线" className="inline-flex items-center gap-1"><Footprints className="size-3 text-warning" /><span>陆行</span></span> },
          ]} onValueChange={value => draft.setNewLegMode(value === 'ground')} />}
        </div>
        <div role="group" aria-label="当前航点操作" data-selected-waypoint={point?.id ?? ''} data-selected-index={selectedIndex + 1} className="flex min-w-0 items-center gap-1 rounded-lg bg-muted/50 px-2 py-1"><span className="min-w-0 flex-1 truncate text-xs text-muted-foreground">{point ? `已选 #${selectedIndex + 1} · ${point.name || '未命名点'}` : draft.mapEditing ? (recorded ? '拖动点微调，可撤销' : '点空白加点 · 点线段插点 · 拖点调整') : '点击地图或列表选择航点'}</span><Button size="icon-sm" variant="ghost" className="size-6" aria-label="定位选中航点" title="定位到选中航点" disabled={!point} onClick={() => { if (point) { draft.select(point.id); mapController.flyTo(point.x, point.y) } }}><LocateFixed className="size-3.5" /></Button><Button size="sm" variant="ghost" className="h-6 px-1.5 text-xs text-destructive" aria-label="删除选中航点" title={recorded && point?.departure_ref ? '出发点不能单独删除' : '删除选中航点'} disabled={!point || (recorded && !!point.departure_ref)} onClick={() => void remove()}><Trash2 className="size-3.5" />删点</Button></div>
      </fieldset>
    </div>
  </div>
}
