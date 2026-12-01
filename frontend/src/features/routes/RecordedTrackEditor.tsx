import { useEffect, useMemo, useRef, useState } from 'react'
import { useTrackPreview } from '@/stores/trackPreview'
import { useUi } from '@/stores/ui'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Segmented } from '@/components/ui/segmented'
import { actionLeg, deriveRecordedEdit, heightProfile, recordedVerticalLocks, shapePreview, vertical } from '@/lib/recorded-edit'
import type { InputTrack, RecordedVerticalChange, RecordedVerticalOverride, Route, SavedShapePreview, TrackInterval, WorldPoint } from '@/lib/types'
import { routePaths, trackDisplay } from '@/lib/route-geometry'
import { previewSavedShape, useRecordedEdit, useRecordedVertical } from '@/lib/queries'
import { useRouteDraft } from '@/stores/routeDraft'
import { TrackDeparturePolicy } from './TrackDeparturePolicy'
import { mapController } from '@/features/map/controller'

const phaseName = { air:'飞行', ground:'陆行', unknown:'未确认', takeoff:'起飞', landing:'落地' }
const fmt = (n:number) => Number(n.toFixed(3)).toString()

function projection(ref: WorldPoint[]): (point:WorldPoint)=>number[] {
  if (!ref.length) return () => [0,0]
  const xs=ref.map(p=>p.x), ys=ref.map(p=>p.y), x=Math.min(...xs), y=Math.min(...ys)
  const w=Math.max(1,Math.max(...xs)-x), h=Math.max(1,Math.max(...ys)-y), scale=Math.min(228/w,64/h)
  return (p: WorldPoint) => [120+(p.x-x-w/2)*scale,36-(p.y-y-h/2)*scale]
}

async function calculate(route:Route, a:number, b:number, target:number, tol:number, signal?:AbortSignal):Promise<SavedShapePreview> {
  if (route.input_track) return previewSavedShape(route,a,b,target,tol,signal)
  const old=shapePreview(route,a,b,target,tol)
  return {...old,locks:[...new Set(old.locks.values())],moved:0,source_start:null}
}

function Profile({track,departureId}:{track:InputTrack;departureId?:string}) {
  const series=useMemo(()=>heightProfile(track,departureId),[track,departureId])
  const vals=series.map(p=>p.h),lo=Math.min(0,...vals),hi=Math.max(0,...vals)
  const y=(h:number)=>54-48*(h-lo)/Math.max(.01,hi-lo)
  return <figure className="space-y-1 rounded-xl border bg-card/60 p-2.5">
    <figcaption className="flex justify-between"><strong>升降曲线</strong><span className="font-mono text-muted-foreground">{fmt(lo)} ~ {fmt(hi)} s</span></figcaption>
    <svg role="img" aria-label="空中升降输入剖面，横轴为录制进度时间，纵轴为上升减下降的按键秒数" viewBox="0 0 240 60" className="h-16 w-full">
      <line x1="0" x2="240" y1={y(0)} y2={y(0)} stroke="currentColor" opacity=".25"/>
      <polyline points={series.map(p=>`${240*p.t/(track.duration || 1)},${y(p.h)}`).join(' ')} fill="none" stroke="currentColor" className="text-primary" strokeWidth="2"/>
    </svg>
  </figure>
}

type VerticalNotice = { route: Route; sourceId: string; text: string; error?: boolean }
const timing = (n: number) => Number(n.toFixed(9)).toString()

function ActionRow({e,route,departure,lock,override,duration,submit,notice,history}: {
  e: TrackInterval; departure: boolean; route: Route; lock?: string;
  override?: RecordedVerticalOverride; duration: number; submit: (change: RecordedVerticalChange) => Promise<boolean>;
  notice?: VerticalNotice; history: Route[];
}) {
  const [editingDraft, setEditingDraft] = useState<{route: Route; history: Route[]} | null>(null)
  const editing = editingDraft?.route === route && editingDraft.history === history
  const points = route.waypoints
  const sourceSeconds = Number(timing(e.end - e.start))
  const currentStart = override?.start ?? e.start, currentSeconds = override?.seconds ?? sourceSeconds
  const [start, setStart] = useState(String(currentStart)), [seconds, setSeconds] = useState(String(currentSeconds))
  const open = () => { setStart(String(currentStart)); setSeconds(String(currentSeconds)); setEditingDraft({ route, history }) }
  const startNumber = Number(start), secondsNumber = Number(seconds)
  const validStart = !!start.trim() && Number.isFinite(startNumber) && startNumber >= 0 && startNumber <= duration
  const validSeconds = !!seconds.trim() && Number.isFinite(secondsNumber) && secondsNumber >= .05 && secondsNumber <= 15
  const apply = async (change: RecordedVerticalChange) => { if (await submit(change)) setEditingDraft(null) }
  return <li className="space-y-1 rounded border px-2 py-1.5">
    <div className="flex justify-between gap-1">
      <b>{departure ? '地面起飞 · 首个 Space（已确认）' : `${phaseName[e.phase]} · ${e.key==='Space' && e.phase==='air'?'上升': e.key==='Ctrl' && e.phase==='air'?'下降': e.key}`}</b>
      {!vertical(e) && <span>{actionLeg(points,e.start)}</span>}
    </div>
    <p>原始 · {timing(e.start)}–{timing(e.end)} 秒 · 持续 {timing(sourceSeconds)} 秒{vertical(e) && ` · ${actionLeg(points,e.start)}`}</p>
    {vertical(e) && <p className={override ? 'font-medium text-primary' : 'text-muted-foreground'}>
      当前 · {timing(currentStart)}–{timing(override ? currentStart + currentSeconds : e.end)} 秒 · 持续 {timing(currentSeconds)} 秒 · {actionLeg(points,currentStart)}{override ? '（已调整）' : '（同原始）'}
    </p>}
    {lock && <p className="text-muted-foreground">{lock}</p>}
    {vertical(e) && !lock && <>
      {editing && <div className="grid grid-cols-2 gap-2">
        <label>起始位置（秒）<Input autoFocus type="number" min={0} max={duration} step="any" value={start} aria-invalid={!validStart} onChange={event=>setStart(event.target.value)} /></label>
        <label>持续时间（秒）<Input type="number" min={.05} max={15} step="any" value={seconds} aria-invalid={!validSeconds} onChange={event=>setSeconds(event.target.value)} /></label>
      </div>}
      <div className="flex flex-wrap gap-1">
        {editing ? <><Button size="sm" disabled={!validStart || !validSeconds} onClick={()=>void apply({ source_id: e.id, start: startNumber, seconds: secondsNumber })}>应用到草稿</Button>
          <Button size="sm" variant="ghost" onClick={()=>setEditingDraft(null)}>取消编辑</Button></> : <Button size="sm" variant="outline" onClick={open}>编辑升降</Button>}
        {override && <Button size="sm" variant="ghost" onClick={()=>void apply({ source_id: e.id, start: null, seconds: null })}>恢复原值</Button>}
      </div>
      {editing && (!validStart || !validSeconds) && <p className="text-muted-foreground">起始位置须在录制时间内，持续时间为 0.05–15 秒。</p>}
    </>}
    {notice && <p role={notice.error ? 'alert' : 'status'} className={notice.error ? 'text-destructive' : 'text-primary'}>{notice.text}</p>}
  </li>
}

export function RecordedTrackEditor({route,mid,validate}:{route:Route;mid:string;validate:(candidate:Route)=>Promise<boolean>}) {
  const track=route.input_track, draft=useRouteDraft(), pts=route.waypoints
  const derivedEdit = useRecordedEdit(mid)
  const verticalEdit = useRecordedVertical(mid)
  const verticalRequest = useRef<AbortController | null>(null)
  const [verticalNotice, setVerticalNotice] = useState<VerticalNotice | null>(null)
  useEffect(() => () => verticalRequest.current?.abort(), [mid])
  const submitVertical = async (change: RecordedVerticalChange) => {
    if (verticalRequest.current) return false
    const controller = new AbortController()
    verticalRequest.current = controller
    setVerticalNotice(null)
    try {
      await verticalEdit.mutateAsync({ route, change, signal: controller.signal })
      const current = useRouteDraft.getState().route
      if (!controller.signal.aborted && current?.id === route.id) setVerticalNotice({ route: current, sourceId: change.source_id,
        text: current === route ? '计时未变化。' : '已更新草稿，可撤销。请保存后再按路线跟飞。' })
      return true
    } catch (error) {
      if (!controller.signal.aborted) setVerticalNotice({ route, sourceId: change.source_id, error: true,
        text: error instanceof Error ? error.message : '无法校验升降计时，原草稿已保留。' })
      return false
    } finally { verticalRequest.current = null }
  }
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [applying, setApplying] = useState(false)
  const selection = selectedIds.filter(id => pts.some(p => p.id === id))
  const selectedRange = (index: number, shift: boolean, toggle: boolean) => {
    const first = pts.findIndex(p => p.id === draft.selected)
    if (shift && first >= 0) setSelectedIds(pts.slice(Math.min(first, index), Math.max(first, index) + 1).filter(p => !p.departure_ref).map(p => p.id))
    else if (toggle) setSelectedIds(ids => ids.includes(pts[index].id) ? ids.filter(id => id !== pts[index].id) : [...ids, pts[index].id])
    else setSelectedIds([pts[index].id])
    draft.select(pts[index].id)
  }
  const departureId=route.departure_input==='ground_space_confirmed' && track?.intervals[0]?.key==='Space' ? track.intervals[0].id : undefined
  const [fromId,setFromId]=useState(pts[0]?.id),[toId,setToId]=useState(pts.at(-1)?.id)
  const from=Math.max(1,pts.findIndex(p=>p.id===fromId)+1), to=pts.some(p=>p.id===toId)?pts.findIndex(p=>p.id===toId)+1:pts.length
  const setFrom=(i:number)=>setFromId(pts[Math.min(pts.length,i)-1]?.id),setTo=(i:number)=>setToId(pts[Math.min(pts.length,i)-1]?.id)
  const [target,setTarget]=useState(4),[tol,setTol]=useState(3)
  const [notice,notifyResult]=useState<{route:Route|null;text:string}|null>(null),[page,setPage]=useState(0),[onlyZ,setOnlyZ]=useState(true)
  const setNote=(text:string)=>notifyResult({route:useRouteDraft.getState().route,text})
  const a=Math.max(0,Math.min(from-1,pts.length-1)),b=Math.min(to,pts.length)-1
  const panelOpen=useUi(s=>s.panelOpen)
  const request=useMemo(()=>({route,a,b,target,tol,panelOpen}),[route,a,b,target,tol,panelOpen])
  const [reply,setReply]=useState<{request:typeof request;data?:SavedShapePreview;error?:boolean}|null>(null)
  useEffect(()=>{
    if(a>=b || !request.panelOpen) return
    const ctl=new AbortController()
    const timer=setTimeout(()=>{void calculate(route,a,b,target,tol,ctl.signal).then(data=>{
      if(!ctl.signal.aborted) setReply({request,data})
    }).catch(()=>{if(!ctl.signal.aborted) setReply({request,error:true})})},80)
    return ()=>{clearTimeout(timer);ctl.abort()}
  },[request,route,a,b,target,tol])
  const preview=reply?.request===request ? reply.data : undefined
  const section=useMemo(()=>pts.slice(a,b+1),[pts,a,b])
  const next=useMemo(()=>{const ids=new Set(section.map(p=>p.id));return preview?.points.filter(p=>ids.has(p.id)) ?? []},[section,preview])
  const raw=useMemo(()=>{
    if(!track) return routePaths(route,section).flat()
    const ts=section.flatMap(p=>p.track_t==null?[]:[p.track_t])
    const start=Math.max(ts[0] ?? Infinity,trackDisplay(track).start)
    return track.samples.filter(p=>p.t>=start && p.t<=ts[ts.length-1])
  },[route,track,section])
  const paths=useMemo(()=>routePaths(route,next),[route,next])
  const project=useMemo(()=>projection([...raw,...paths.flat()]),[raw,paths])
  // 显式授权只属于这一版候选；换路线、范围、撤销或应用都不能重新打开旧对比。
  const [compared,setCompared]=useState<typeof request | null>(null)
  const comparing=compared===request && !!preview
  useEffect(()=>{
    if(!comparing) return
    const overlay={route,before:raw,after:paths}
    const store=useTrackPreview.getState()
    store.set(overlay)
    return ()=>{if(useTrackPreview.getState().preview===overlay) store.set(null)}
  },[route,raw,paths,comparing])
  const selected=pts.findIndex(p=>p.id===draft.selected)
  const verticalLocks = useMemo(() => track && recordedVerticalLocks(track), [track])
  const verticalOverrides = useMemo(() => new Map(route.recorded_vertical?.overrides.map(row => [row.source_id, row])), [route.recorded_vertical])
  const rows=useMemo(()=>track?.intervals.filter(e=>!onlyZ||vertical(e)) ?? [],[track,onlyZ]);const pages=Math.max(1,Math.ceil(rows.length/12)),at=Math.min(page,pages-1)
  const apply=async (low:number,high:number,wanted:number)=>{
    if(draft.saving || applying || Object.keys(draft.numericEdits).length) return
    setApplying(true)
    try {
      const result=(low===a && high===b && wanted===target && preview) || await calculate(route,low,high,wanted,tol)
      if(!result.removed && !result.moved){setNote('该区间没有可应用的变化。');return}
      const candidate={...route,waypoints:result.points}
      if (track) {
        candidate.recorded_edit = deriveRecordedEdit(route, result.points)
        const applied = await derivedEdit.mutateAsync({ route, candidate })
        const departure = applied.execution.departure
        if (departure?.blocked && departure.reason) {
          setNote(`${departure.reason} 已生成可撤销的草稿，尚未保存。`)
          return
        }
      } else {
        if(!await validate(candidate)){setNote('新连线或动作未通过校验，未修改草稿。');return}
        if(useRouteDraft.getState().route!==route){setNote('草稿已变化，请重新预览。');return}
        draft.edit(r=>{r.waypoints=structuredClone(result.points)})
      }
      setNote(`已减少 ${result.removed} 点、调整 ${result.moved} 点。${track ? '已派生编辑后跟线，净升降由源区间计算。' : ''}可一次撤销，尚未保存。`)
    } catch(error) { setNote(error instanceof Error ? error.message : '无法校验预览，未修改草稿。') } finally { setApplying(false) }
  }
  const removeSelection = async () => {
    if (applying || draft.saving || !track) return
    const ids = selection.length ? selection : draft.selected ? [draft.selected] : []
    const measured = pts.filter(p => p.track_t !== undefined && !p.departure_ref)
    if (!ids.length || (measured[0] && ids.includes(measured[0].id)) || (measured.at(-1) && ids.includes(measured.at(-1)!.id))) { setNote('请保留首尾实测点，仅删除中间点。'); return }
    setApplying(true)
    try {
      const points = pts.filter(p => !ids.includes(p.id) || p.departure_ref)
      await derivedEdit.mutateAsync({ route, candidate: { ...route, waypoints: points, recorded_edit: deriveRecordedEdit(route, points) } })
      setSelectedIds([]); setNote(`已删除 ${pts.length - points.length} 点，前后连线保留源区间净 Space−Ctrl，可撤销。`)
    } catch (error) { setNote(error instanceof Error ? error.message : '删除失败，原草稿已保留。') }
    finally { setApplying(false) }
  }
  const [subTab, setSubTab] = useState<'overview' | 'actions' | 'simplify'>('overview')
  const verticalCount = useMemo(() => track?.intervals.filter(vertical).length ?? 0, [track])
  const tabOptions = track
    ? [
        { value: 'overview', label: '概览与点位' },
        { value: 'actions', label: `升降 (${verticalCount})` },
        { value: 'simplify', label: '形状精简' },
      ]
    : [
        { value: 'overview', label: '概览与点位' },
        { value: 'simplify', label: '形状精简' },
      ]
  const activeTab = !track && subTab === 'actions' ? 'overview' : subTab
  return <div className="flex min-h-0 flex-1 flex-col text-xs">
    <div className="shrink-0 px-4 pt-2.5 pb-1.5">
      <Segmented aria-label="录制编辑视图" className="w-full [&_button]:flex-1 [&_button]:px-2 [&_button]:text-xs" value={activeTab} onValueChange={value => setSubTab(value as 'overview' | 'actions' | 'simplify')} options={tabOptions} />
    </div>
    <div className="min-h-0 flex-1 overflow-auto px-4 pb-3"><fieldset disabled={applying || draft.saving} className="space-y-3 pt-1">
    {activeTab === 'overview' && <>
      <section aria-label="出发" className="space-y-2 rounded-xl border bg-card/60 p-3">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-xs font-semibold text-foreground">录制概况</h2>
          <span role="status" className="rounded-full bg-accent px-2 py-0.5 text-[10px] font-medium text-primary">{route.recorded_edit ? `已精简 · ${route.recorded_edit.spans.length} 段` : '录制线路'}</span>
        </div>
        {track ? <>
          <div className="grid grid-cols-3 gap-1.5 rounded-lg bg-muted/40 p-2 text-center">
            <div><div className="text-[10px] text-muted-foreground">总时长</div><div className="font-mono font-medium">{fmt(track.duration)}s</div></div>
            <div><div className="text-[10px] text-muted-foreground">定位采样</div><div className="font-mono font-medium">{track.samples.length}</div></div>
            <div><div className="text-[10px] text-muted-foreground">参考速度</div><div className="font-mono font-medium">{track.reference_speed ?? '未知'}</div></div>
          </div>
          <TrackDeparturePolicy route={route} mid={mid}/>
          {track.turn_source!=='raw_relative' && <p className="rounded-md bg-warning/10 px-2 py-1 text-warning">未记录到有效的视角转向数据。</p>}
          {track.issues.length>0 && <p role="alert" className="rounded-md bg-warning/10 px-2 py-1 text-warning">运行限制：{track.issues.join('；')}</p>}
        </> : <p className="text-muted-foreground">按路径点跟随，可在「形状精简」中优化轨迹。</p>}
      </section>
      <section className="space-y-2 rounded-xl border bg-card/60 p-3" aria-label="录制删点">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-xs font-semibold">录制点列表 <span className="font-mono text-muted-foreground">({pts.length})</span></h3>
          <div className="flex items-center gap-1">
            {selected>=0 && <Button size="sm" variant="ghost" className="h-6 px-2 text-[11px]" disabled={!!pts[selected].departure_ref} onClick={()=>draft.edit(r=>{r.waypoints[selected].must_reach=!r.waypoints[selected].must_reach})}>{pts[selected].must_reach?'解除保护':'保护此点'}</Button>}
            {track && <Button size="sm" variant="ghost" className="h-6 px-2 text-[11px] text-destructive" disabled={!selection.length && !draft.selected} onClick={() => void removeSelection()}>删除{selection.length > 1 ? ` ${selection.length} 点` : '选中'}</Button>}
          </div>
        </div>
        {track && <p className="text-[11px] text-muted-foreground">单击定位，Shift / Ctrl 多选可批量删除中间点。</p>}
        {notice?.route===route && notice.text && <p role="status" className="rounded-md bg-primary/5 px-2 py-1 text-primary">{notice.text}</p>}
        <div className="max-h-72 space-y-0.5 overflow-auto pr-1">{pts.map((p,i)=><button key={p.id} type="button" aria-pressed={selection.includes(p.id) || p.id === draft.selected} className="flex w-full items-center justify-between rounded-lg px-2 py-1.5 text-left transition-colors hover:bg-muted/60 aria-pressed:bg-accent aria-pressed:font-medium aria-pressed:text-primary" onClick={event=>{selectedRange(i,event.shiftKey,event.ctrlKey || event.metaKey);mapController.flyTo(p.x,p.y)}}>
          <span className="truncate"><span className="mr-1.5 font-mono text-[10px] text-muted-foreground">#{i+1}</span>{p.name || (p.track_t==null?'航点':`${fmt(p.track_t)} s`)}</span>
          <span className="flex shrink-0 items-center gap-1 text-[10px] text-muted-foreground">{p.must_reach && <span className="rounded bg-primary/10 px-1 text-primary">保护</span>}{!track && p.altitude_seconds ? `${p.altitude_seconds>0?'升':'降'} ${Math.abs(p.altitude_seconds)}s`:''}</span>
        </button>)}</div>
      </section>
    </>}
    {activeTab === 'actions' && track && <section className="space-y-2.5">
      <Profile track={track} departureId={departureId}/>
      <div className="flex items-center justify-between rounded-lg bg-muted/40 px-2.5 py-1.5">
        <span className="font-medium">按键记录 · {rows.length} 条</span>
        <label className="flex cursor-pointer items-center gap-1.5 text-[11px]"><input type="checkbox" checked={onlyZ} onChange={e=>{setOnlyZ(e.target.checked);setPage(0)}}/>只看升降</label>
      </div>
      {verticalEdit.isPending && <p role="status" className="text-primary">正在校验升降计时…</p>}
      <ul className="space-y-1.5">{rows.slice(at*12,at*12+12).map(e=><ActionRow key={e.id} e={e} departure={e.id===departureId} route={route} history={draft.history}
        lock={verticalLocks?.get(e.id)} override={verticalOverrides.get(e.id)} duration={track.duration} submit={submitVertical}
        notice={verticalNotice?.route === route && verticalNotice.sourceId === e.id ? verticalNotice : undefined}/>)}</ul>
      {pages > 1 && <div className="flex items-center justify-between pt-1"><Button size="sm" variant="ghost" disabled={!at} onClick={()=>setPage(at-1)}>上一页</Button><span className="font-mono text-muted-foreground">{at+1} / {pages}</span><Button size="sm" variant="ghost" disabled={at+1>=pages} onClick={()=>setPage(at+1)}>下一页</Button></div>}
    </section>}
    {activeTab === 'simplify' && <section aria-label={track ? '区间精简工具' : '旧航线精简工具'} className="space-y-2.5 rounded-xl border bg-card/60 p-3">
      <div className="flex items-center justify-between"><h3 className="text-xs font-semibold">轨迹精简</h3><span className="text-[10px] text-muted-foreground">{draft.dirty ? '当前草稿' : '已保存'}</span></div>
      <div className="grid grid-cols-3 gap-1.5">{([['起点',from,setFrom],['终点',to,setTo],['目标点数',target,setTarget]] as const).map(([name,value,set])=><label key={name} className="space-y-1 text-[11px] text-muted-foreground">{name}<Input aria-label={name} className="h-7 text-xs" type="number" min={name==='目标点数'?2:1} max={pts.length} value={value} onChange={e=>set(Math.max(1,Math.trunc(Number(e.target.value))))}/></label>)}</div>
      <label className="flex items-center gap-2 text-[11px]"><span className="shrink-0 text-muted-foreground">最大偏差</span><input aria-label="区间平滑偏差" className="min-w-0 flex-1 accent-primary" type="range" min="0" max="8" step="0.25" value={tol} onChange={e=>setTol(+e.target.value)}/><span className="w-16 shrink-0 text-right font-mono">{tol} 单位</span></label>
      {preview && <div className="space-y-2 rounded-lg border bg-background/80 p-2"><svg className="h-20 w-full" viewBox="0 0 240 72" role="img" aria-label="原始点与候选形状实线">
        {raw.map((p,i)=>{const [cx,cy]=project(p);return <circle key={i} cx={cx} cy={cy} r="1.2" fill="currentColor" opacity=".55"/>})}
        {paths.map((path,i)=><polyline key={i} points={path.map(p=>project(p).join(',')).join(' ')} stroke="currentColor" className="text-primary" fill="none" strokeWidth="1.5"/>)}</svg>
        <p className="text-[11px]">预览：{section.length} → <b>{next.length}</b> 点（调整 {preview.moved} 点）</p>
        {preview.departure?.blocked && <p role="alert" className="text-warning">{preview.departure.reason}</p>}
        <label className="flex cursor-pointer items-center gap-1.5 text-[11px]"><input type="checkbox" checked={comparing} onChange={e=>setCompared(e.target.checked ? request : null)}/>在地图上叠加对比</label>
        {!!preview.locks.length && <p className="text-[10px] text-muted-foreground">已锁定：{preview.locks.join('、')}</p>}</div>}
      {!preview && <p role="status" className="text-muted-foreground">{a>=b?'请选择至少两个点的区间。':reply?.request===request && reply.error?'无法生成预览。':'正在计算预览…'}</p>}
      <div className="flex flex-wrap gap-1.5"><Button size="sm" disabled={(!preview?.removed && !preview?.moved) || draft.saving || !!Object.keys(draft.numericEdits).length} onClick={()=>void apply(a,b,target)}>应用精简</Button>
        <Button size="sm" variant="outline" disabled={selected<=0 || selected>=pts.length-1 || draft.saving} onClick={()=>void apply(selected-1,selected+1,2)}>只精简选中点</Button></div>
      {notice?.route===route && notice.text && <p role="status" className="rounded-md bg-primary/5 px-2 py-1 text-primary">{notice.text}</p>}
    </section>}
    </fieldset></div>
  </div>
}
