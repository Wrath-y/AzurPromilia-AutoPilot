// 全合成常驻坐标夹具：使用真实查询、MapView、编辑草稿和偏好控件，不连接引擎。
import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import L from 'leaflet'
import { MapView } from '@/features/map/MapView'
import { CoordinatesPreference } from '@/features/map/MapOverlay'
import { useUiPreferencesSync } from '@/lib/useAppearance'
import { useUi } from '@/stores/ui'
import { useEngine } from '@/stores/engine'
import { useRouteDraft } from '@/stores/routeDraft'
import 'leaflet/dist/leaflet.css'
import '@/index.css'

const mid = 'manual-fixture', other = 'manual-other'
const geometry = id => ({ id, name: id, revision: 'manual-synthetic-v1', world_size: [8192, 8192], spawns: [], teleports: [], bosses: [], holes: [], boundary: [] })
const route = { id: 'draft', name: '尚未保存的编辑草稿', waypoints: [{ id: 'a', x: -500, y: -300, ground_arrival: false }, { id: 'b', x: 500, y: -300, ground_arrival: false }] }
const store = { active_route_id: 'draft', routes: [route] }
const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
const idle = { phase: '空闲', running: false, enabled: false, paused: false, elapsed: 0, info: {}, boot_error: '' }
let preferences = { last_map_id: mid, last_routes: {}, persistent_coordinates: true }
let sequence = 0, current = null, moving = true, heading = 70, stopped = false, poseId = 'manual-session-a'
let simulatedMs = 0
const emit = () => {
  if (!moving || stopped || !preferences.persistent_coordinates) return
  const captured = performance.now() / 1000
  current = { source: 'manual_sift', map_id: mid, observation_id: poseId, frame_seq: ++sequence,
    captured_at: captured, expires: captured + .45, expires_at_ms: Date.now() + 450,
    x: Math.round(Math.sin(sequence / 14) * 180), y: Math.round(Math.cos(sequence / 14) * 100), heading }
}
setInterval(emit, 100)
window.fetch = async (url, options) => {
  const path = new URL(url, location.href).pathname
  const map = path.split('/')[3]
  if (path === '/api/ui-preferences' && options?.method === 'POST') {
    preferences = { ...preferences, ...JSON.parse(options.body) }
    if (!preferences.persistent_coordinates) current = null
    else { stopped = false; poseId = 'manual-session-' + Date.now(); sequence = 0; emit() }
    return Response.json({ ok: true, readonly: true, preferences })
  }
  if (options?.method && options.method !== 'GET') throw Error('隔离夹具没有产品写接口')
  const data = {
    '/api/health': { ok: true, readonly: true, simulate: false },
    '/api/ui-preferences': { ok: true, readonly: true, preferences },
    '/api/manual-observation': { ok: true, readonly: true, enabled: preferences.persistent_coordinates,
      observation: { status: stopped ? 'idle' : 'observing', map_id: mid, observation_id: poseId,
        stage: stopped ? '坐标观察已停止，重新开启常驻坐标可恢复' : '只读坐标观察', current: stopped ? null : current } },
    '/api/maps': { maps: [geometry(mid), geometry(other)] },
    '/api/config/schema': { ready: true, readonly: true, categories: [{ items: [
      { key: '地图', value: mid }, { key: '运行模式', value: '全地图巡航' }, { key: '扫描方式', value: '航点位巡航' }, { key: '巡航航线', value: ['draft'] }] }] },
    '/api/layers': { layers: [{ key: 'planned', default: true, color: '#63b6ff' }, { key: 'player', default: true, color: '#f59e0b' }], rainbow: [] },
    [`/api/maps/${map}/geometry`]: { map: geometry(map) },
    [`/api/maps/${map}/tiles`]: { available: false, state: 'unavailable' },
    [`/api/maps/${map}/routes`]: { readonly: true, route_store: store },
    [`/api/maps/${map}/viewer`]: { state: { planned_routes: [], trajectory: [], coverage: { radius_units: 0 }, route_store: store } },
    [`/api/maps/${map}/sightings`]: { data: { groups: [] } }, [`/api/maps/${map}/eggs`]: { data: { groups: [] } },
    [`/api/maps/${map}/observations`]: { delta: { contract: 'patrol-observation-v1', projection_version: 'trajectory-shape-v1',
      stream_id: null, run_id: null, map_id: map, state: 'unavailable', points: [], reset: true, first_seq: 1, next_seq: 0,
      last_seq: 0, sweep: null, more: false } },
  }
  if (!(path in data)) throw Error('夹具没有接口 ' + path)
  simulatedMs += 1
  return Response.json(data[path])
}
useEngine.getState().setConnected(true)
useEngine.getState().setSnapshot(idle)
useUi.setState({ page: 'routes', mapId: mid, preferencesReady: true, persistentCoordinates: true, runId: null,
  recordingGuide: false, followPlayer: false, layers: { planned: true, player: true } })
useRouteDraft.getState().install(route)
useRouteDraft.getState().edit(draft => { draft.name = '未保存草稿：保留此名称' })

function Fixture() {
  useUiPreferencesSync()
  const page = useUi(s => s.page), mapId = useUi(s => s.mapId)
  const draft = useRouteDraft(s => s.route), dirty = useRouteDraft(s => s.dirty)
  const [summary, setSummary] = useState('准备真实地图组件')
  const [mode, setMode] = useState('移动与同帧朝向')
  useEffect(() => {
    const timer = setInterval(() => {
      const players = Object.values(window.__kiboMap?._layers ?? {}).filter(layer => layer instanceof L.Marker && layer.getElement()?.querySelector('.map-player'))
      const visibleGlyphs = [...document.querySelectorAll('.map-player')].filter(node => node.getClientRects().length)
      const player = players[0], glyph = visibleGlyphs[0]
      const p = player?.getLatLng()
      const live = qc.getQueryState(['manual-observation', useUi.getState().mapId])
      const text = `图元 ${visibleGlyphs.length} · ${p ? `X ${p.lng.toFixed(1)} Y ${p.lat.toFixed(1)}` : visibleGlyphs.length ? '已显示（无地图调试句柄）' : '已撤点'} · ${glyph?.querySelector('path') ? '朝向箭头 ' + glyph.style.transform : glyph ? '无朝向圆点' : '无箭头'} · 草稿${useRouteDraft.getState().dirty ? '未保存' : '已保存'} · 只读会话 · 已连接 ${useEngine.getState().connected} · 地图就绪 ${!!window.__kiboMap} · 源帧 ${current?.frame_seq ?? 0} 剩余 ${Math.max(0, (current?.expires_at_ms ?? 0) - Date.now())}ms · 查询 ${live?.status ?? '未创建'} 帧 ${live?.data?.observation?.current?.frame_seq ?? 0} · 合成请求 ${simulatedMs}`
      setSummary(text)
      document.getElementById('result').textContent = text
    }, 80)
    return () => clearInterval(timer)
  }, [])
  const run = (label, action) => { action(); setMode(label) }
  return <main style={{ display: 'flex', flexDirection: 'column', height: '100vh', overflow: 'hidden' }} className="bg-background text-foreground">
    <h1 className="px-4 pt-3 text-lg font-semibold">常驻坐标隔离夹具 · 真实地图与偏好控件</h1>
    <p className="px-4 py-2 text-sm">当前：{mode} · 页面 {page} · 地图 {mapId}。所有位置来自内存替身，无游戏连接。</p>
    <div style={{ display: 'flex', flexWrap: 'wrap', flexShrink: 0, gap: 8 }} className="px-4 pb-2 [&_button]:rounded [&_button]:border [&_button]:px-3 [&_button]:py-1">
      <button onClick={() => run('移动与同帧朝向', () => { stopped = false; moving = true; heading = 70; emit() })}>移动与朝向</button>
      <button onClick={() => run('无同帧朝向', () => { stopped = false; moving = true; heading = null; emit() })}>无朝向</button>
      <button onClick={() => run('源帧冻结，450ms内应撤点', () => { moving = false })}>冻结并到期</button>
      <button onClick={() => run('切换地图，旧图位置必须撤下', () => useUi.setState({ mapId: mapId === mid ? other : mid }))}>切换地图</button>
      <button onClick={() => run('切换巡航或编辑，草稿应保留', () => useUi.setState({ page: page === 'routes' ? 'patrol' : 'routes' }))}>切换巡航/编辑</button>
      <button onClick={() => run('连接已断开', () => useEngine.getState().setConnected(false))}>断开连接</button>
      <button onClick={() => run('连接恢复，等待新帧', () => useEngine.getState().setConnected(true))}>恢复连接</button>
      <button onClick={() => run('停止撤点', () => { stopped = true; current = null })}>停止观察</button>
      <button onClick={() => run('模拟巡航运行门，应撤下手动位置', () => useEngine.getState().setSnapshot({ ...idle, running: true, enabled: true }))}>任务运行门</button>
      <button onClick={() => run('恢复空闲', () => useEngine.getState().setSnapshot(idle))}>恢复空闲</button>
    </div>
    <label className="flex items-center gap-2 px-4 pb-2">编辑草稿名称
      <input aria-label="编辑草稿名称" className="w-80 rounded border px-2 py-1" value={draft?.name ?? ''} onChange={event => useRouteDraft.getState().edit(value => { value.name = event.target.value })} />
      <span>{dirty ? '未保存；操作观察不会修改草稿' : '已保存'}</span>
    </label>
    <output aria-label="夹具结果" style={{ flexShrink: 0, height: 44, overflow: 'hidden' }} className="px-4 pb-2 text-sm">{summary}</output>
    <div style={{ position: 'relative', flex: 1, minHeight: 320 }}><MapView /></div>
    <CoordinatesPreference />
  </main>
}
createRoot(document.getElementById('root')).render(<QueryClientProvider client={qc}><Fixture /></QueryClientProvider>)
