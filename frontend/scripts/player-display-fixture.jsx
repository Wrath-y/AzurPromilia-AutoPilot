// 全合成 v25 动态专项。实际 React/Leaflet、useEngineStream 与回环 WS；无游戏/用户数据。
import { createRoot } from 'react-dom/client'
import { flushSync } from 'react-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import L from 'leaflet'
import { MapView } from '@/features/map/MapView'
import { useEngineStream } from '@/lib/useEngineStream'
import { useEngine } from '@/stores/engine'
import { useUi } from '@/stores/ui'
import 'leaflet/dist/leaflet.css'
import '@/index.css'

const mid = 'v25-map', other = 'v25-other'
const geometry = id => ({ id, name: id, revision: 'synthetic-v25', world_size: [4096, 4096],
  spawns: [], teleports: [], bosses: [], holes: [], boundary: [] })
const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
const nativeFetch = window.fetch.bind(window)
const store = { active_route_id: 'route-a', routes: [{ id: 'route-a', name: '合成计划线',
  waypoints: [{ x: -500, y: -300 }, { x: 500, y: -300 }] }] }
let taskMap = mid
const config = () => ({ ready: true, categories: [{ items: [{ key: '地图', value: taskMap },
  { key: '运行模式', value: '全地图巡航' }, { key: '扫描方式', value: '航点位巡航' }, { key: '巡航航线', value: ['route-a'] }] }] })
window.fetch = async (url, options) => {
  const path = new URL(url, location.href).pathname
  if (!path.startsWith('/api/')) return nativeFetch(url, options)
  if (options?.method && options.method !== 'GET') throw Error('夹具禁止产品写入')
  const map = path.split('/')[3]
  const data = {
    '/api/maps': { maps: [geometry(mid), geometry(other)] }, '/api/config/schema': config(),
    '/api/layers': { layers: [{ key: 'planned', default: true, color: '#63b6ff' }, { key: 'player', default: true, color: '#f59e0b' }], rainbow: [] },
    [`/api/maps/${map}/geometry`]: { map: geometry(map) }, [`/api/maps/${map}/tiles`]: { available: false, state: 'unavailable' },
    [`/api/maps/${map}/routes`]: { route_store: store },
    [`/api/maps/${map}/viewer`]: { state: { planned_routes: [], trajectory: [], coverage: { radius_units: 0 }, route_store: store } },
    [`/api/maps/${map}/sightings`]: { data: { groups: [] } }, [`/api/maps/${map}/eggs`]: { data: { groups: [] } },
    [`/api/maps/${map}/observations`]: { contract: 'patrol-observation-v1', projection_version: 'trajectory-shape-v1',
      stream_id: null, run_id: null, map_id: map, state: 'unavailable', points: [], reset: true, first_seq: 1, next_seq: 0, sweep: null },
  }
  if (!(path in data)) throw Error('未声明只读请求 ' + path)
  return Response.json(data[path])
}
useUi.setState({ page: 'patrol', mapId: mid, runId: null, followPlayer: false, layers: { planned: true, player: true } })
let socket
const NativeSocket = window.WebSocket
window.WebSocket = class extends NativeSocket { constructor(...args) { super(...args); socket = this } }
function Fixture() { useEngineStream(); return <div style={{ height: '72vh', minHeight: 400 }}><MapView /></div> }
createRoot(document.getElementById('root')).render(<QueryClientProvider client={qc}><Fixture /></QueryClientProvider>)
const result = document.getElementById('result'), evidence = []
window.__displayEvidence = evidence
const state = () => useEngine.getState()
const map = () => window.__kiboMap
const players = () => Object.values(map()?._layers ?? {}).filter(l => l instanceof L.Marker && l.getElement()?.querySelector('.map-player'))
const player = () => players()[0]
// 后台 WebView 暂停 rAF；只刷新真实 React 提交队列，不替换地图或 store。
const settle = async () => { flushSync(() => {}); await Promise.resolve(); flushSync(() => {}) }
// 等待只由隔离回环服务计时，后台WebView的1000ms定时节流不会伪造源帧TTL失败。
const sleep = async ms => { const response = await nativeFetch(`/fixture/wait?ms=${ms}`, { headers: { 'X-Kibo-Token': 'display-v25' } }); check(response.ok, '夹具计时失败') }
const wait = async (fn, why) => { const end = performance.now() + 4500; while (!fn()) { if (performance.now() > end) throw Error(why); await sleep(8) } }
const check = (yes, why) => { if (!yes) throw Error(why) }
const record = (name, details = {}) => { evidence.push({ name, ...details }); result.textContent = `验证中 ${evidence.length}：${name}` }
let seq = 0, captured = 1000, elapsed = 100, sourceRun = 'run-a', poseId = 'pose-a', frameSeq = 0
const make = (x, y, heading = 70, extra = {}) => ({ source: 'input_track_sift', run_id: sourceRun, pose_token: poseId, frame_seq: ++frameSeq, map_id: taskMap, route_id: 'route-a',
  x, y, heading, captured_at: captured += .12, uncertainty_world: 2, expires_at_ms: Date.now() + 420, ...extra })
const send = async (fix, extra = {}) => {
  const tag = ++seq
  const routeId = fix?.route_id ?? 'route-a'
  const info = fix === undefined ? { 当前航线: routeId, ...extra.info, 夹具序号: tag }
    : { 当前航线: routeId, 当前坐标: '999, 999', 当前朝向: '99°', 镜头先验: '99°', 夹具序号: tag, ...extra.info }
  const activePlan = { run_id: sourceRun, map_id: taskMap, route_id: routeId, name: '夹具路线',
    waypoints: [{ x: 0, y: -300 }, { x: 500, y: -300 }], coverage_radius_units: 45 }
  const snapshot = { phase: '运行中', running: true, paused: false, enabled: true, boot_error: '', elapsed,
    input_track_pose: fix, patrol: { active_plan: activePlan, current_target: null }, ...extra, info }
  const response = await nativeFetch('/fixture/state', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Kibo-Token': 'display-v25' }, body: JSON.stringify(snapshot) })
  check(response.ok, '合成快照发布失败')
  await wait(() => state().snapshot.info.夹具序号 === tag, '真实 WS 未送达快照 ' + tag)
  await settle()
  return snapshot
}
const checkLocation = (x, y) => {
  const p = player()?.getLatLng()
  check(p && Math.abs(p.lng - x) < 1e-8 && Math.abs(p.lat - y) < 1e-8 && players().length === 1, `图元坐标不符 ${x},${y}`)
}
const checkRaw = fix => check(state().snapshot.input_track_pose?.x === fix.x && state().snapshot.input_track_pose?.y === fix.y, '显示坐标污染 raw snapshot')
const checkBound = fix => {
  const p = player().getLatLng(), offset = Math.hypot(p.lng - fix.x, p.lat - fix.y)
  check(offset <= Math.min(4, fix.uncertainty_world * .6) + 1e-8, '显示偏移越界')
  return offset
}
async function run() {
  await wait(() => map() && state().connected, '实际地图/WS 未就绪')
  const a = make(14, 20)
  await send(a); await wait(() => player(), '第一帧没有 Marker')
  checkLocation(14, 20); checkRaw(a)
  const marker = player(), element = marker.getElement(), glyph = element.querySelector('.map-player')
  const group = Object.values(map()._layers).find(l => l instanceof L.LayerGroup && l.hasLayer(marker))
  let moves = 0, clears = 0, pans = [], views = []
  const setLatLng = marker.setLatLng.bind(marker), clearLayers = group.clearLayers.bind(group)
  marker.setLatLng = (...args) => { moves++; return setLatLng(...args) }
  group.clearLayers = (...args) => { clears++; return clearLayers(...args) }
  const panTo = map().panTo.bind(map()), setView = map().setView.bind(map())
  map().panTo = (...args) => { pans.push({ at: performance.now(), animate: args[1]?.animate }); return panTo(...args) }
  map().setView = (...args) => { views.push(args[1]); return setView(...args) }
  check(glyph.querySelector('svg path') && glyph.style.transform.includes('20deg'), '同帧朝向未画箭头')
  map().setZoom(2.25); await settle(); const zoom = map().getZoom()
  const b = make(31, 44, null)
  await send(b); checkRaw(b)
  check(player() === marker && marker.getElement() === element && element.querySelector('.map-player') === glyph, '第二帧重建 Marker 或图标 DOM')
  check(glyph.querySelector('svg circle') && !glyph.querySelector('svg path') && glyph.style.transform === '', 'heading null 未画点/仍沿用方向')
  const offset = checkBound(b), p = marker.getLatLng()
  check(offset > 0 && p.lng >= a.x && p.lng <= b.x && p.lat >= a.y && p.lat <= b.y && p.lat !== -300, '非因果外推或向计划线吸附')
  record('两帧复用同一 Marker/DOM、限幅短窗和无方向点', { raw: [b.x, b.y], displayed: [p.lng, p.lat], offset })
  const before = { moves, pans: pans.length, views: views.length, display: state().trackDisplay, ttl: state().trackDisplay.expires_at_ms }
  await send({ ...b, x: 999, y: 888, heading: 90, expires_at_ms: Date.now() + 440 })
  await send({ ...a, x: -888, expires_at_ms: Date.now() + 440 }, { elapsed: elapsed - 1 })
  check(state().trackDisplay === before.display && state().trackDisplay.expires_at_ms === before.ttl && moves === before.moves && pans.length === before.pans && views.length === before.views, '重复/倒序仍驱动图元、跟随或 TTL')
  checkRaw(b)
  record('同帧冲突/倒序不入窗、不移动、不延长期限')
  await wait(() => !player() && state().snapshot.input_track_pose === null, '无新帧 TTL 未撤点')
  await send({ ...b, expires_at_ms: Date.now() + 420 }); check(!player(), 'TTL 后重复帧复活')
  const c = make(34, 46); await send(c); checkLocation(c.x, c.y)
  check(player() === marker && map().getZoom() === zoom, 'TTL 恢复丢失 Marker 或用户 zoom')
  await send(null); check(!player() && !state().trackDisplay, '短丢点未清空')
  await send({ ...c, expires_at_ms: Date.now() + 420 }); check(!player(), 'null 之后旧帧复活')
  const d = make(40, 48); await send(d); checkLocation(d.x, d.y)
  check(map().getZoom() === zoom && player() === marker, '短丢点恢复改动用户 zoom/Marker')
  record('短丢点/TTL 撤点、旧 token 不复活，恢复保留缩放')
  await send(null); check(!player(), '失焦 null 未撤点')
  const f = make(44, 50, null); await send(f); checkLocation(f.x, f.y)
  await send(f, { paused: true, running: false }); check(!player(), '暂停未撤点')
  const resumed = make(50, 54); await send(resumed); checkLocation(resumed.x, resumed.y)
  check(map().getZoom() === zoom && player() === marker, '暂停恢复重定级/重建 Marker')
  record('失焦/暂停清窗，恢复保持同 Marker 与用户 zoom')
  const route = make(80, 65, 80, { route_id: 'route-b' }); await send(route); checkLocation(route.x, route.y)
  const generation = state().runGeneration
  elapsed = .1; sourceRun = 'run-b'; poseId = 'pose-b'; frameSeq = 0
  const next = make(100, 75); await send(next); checkLocation(next.x, next.y)
  check(state().runGeneration === generation + 1 && player() === marker, '新 run 未隔离或重建 Marker')
  await send({ ...next, run_id: 'run-a', pose_token: 'pose-a', frame_seq: 999, captured_at: next.captured_at + .06, expires_at_ms: Date.now() + 420 })
  check(!state().trackDisplay && !player(), '非当前 run 的实测不能进入当前箭头')
  poseId = 'pose-c'; frameSeq = 0
  const takeover = make(105, 77); await send(takeover); checkLocation(takeover.x, takeover.y)
  await send({ ...next, captured_at: takeover.captured_at + .06, frame_seq: 999, expires_at_ms: Date.now() + 420 })
  checkLocation(takeover.x, takeover.y)
  record('切 route/新 run/pose token 不跨短窗，旧身份不能回切')
  await send(null)
  taskMap = other; qc.setQueryData(['config'], config()); useUi.setState({ mapId: other })
  const oldMap = map(); await wait(() => map() && map() !== oldMap, '切地图没有更换视口')
  check(!player(), '切图残留旧图玩家')
  poseId = 'pose-other'; frameSeq = 0
  const onOther = make(200, 85); await send(onOther); checkLocation(onOther.x, onOther.y)
  taskMap = mid; qc.setQueryData(['config'], config()); useUi.setState({ mapId: mid })
  await wait(() => map() && map() !== oldMap && !player(), '切回地图混入旧位姿')
  poseId = 'pose-return'; frameSeq = 0
  const returned = make(220, 90); await send(returned); checkLocation(returned.x, returned.y)
  record('切 map/切回无旧图位姿或跨图短窗')
  const onReturn = player()
  const initialSocket = socket
  initialSocket.close(1000)
  await wait(() => !state().connected && !player(), '真实 WS 断线未撤点')
  await wait(() => state().connected && socket !== initialSocket, '真实 WS 未重连')
  check(!player(), '重连重播旧 token 复活')
  const reconnect = make(230, 92); await send(reconnect); checkLocation(reconnect.x, reconnect.y)
  check(player() === onReturn, '断线恢复重建 Marker')
  record('实际 WS 断开/重连，重播不续命')
  const normal = { 当前坐标: '7, 8', 当前朝向: '未确认', 镜头先验: '217.9°（镜头先验）' }
  await send(undefined, { info: normal }); checkLocation(7, 8)
  const prior = player().getElement().querySelector('.map-player')
  check(prior.querySelector('svg path') && Math.abs(parseFloat(prior.style.transform.slice(7)) - 232.1) < 1e-6 && prior.style.opacity === '0.65', '普通估计/镜头先验语义退化')
  await send(undefined, { info: { 当前坐标: '9, 10', 当前朝向: '未确认' } }); checkLocation(9, 10)
  check(player().getElement().querySelector('svg circle'), '普通无方向位置未保留')
  record('普通 AA 原有估计/镜头先验/无方向点保留')
  await send(null)
  const start = make(0, 0, 0); await send(start)
  const followMap = map(), followMarker = player(), followElement = followMarker.getElement()
  followMap.setView([0, 0], 4, { animate: false }); await settle()
  const followZoom = followMap.getZoom()
  let followPans = [], followMoves = 0, followClears = 0
  const nativePan = followMap.panTo.bind(followMap), nativeMove = followMarker.setLatLng.bind(followMarker)
  const followGroup = Object.values(followMap._layers).find(l => l instanceof L.LayerGroup && l.hasLayer(followMarker))
  const nativeClear = followGroup.clearLayers.bind(followGroup)
  followMap.panTo = (...args) => { followPans.push({ at: performance.now(), animate: args[1]?.animate }); return nativePan(...args) }
  followMarker.setLatLng = (...args) => { followMoves++; return nativeMove(...args) }
  followGroup.clearLayers = (...args) => { followClears++; return nativeClear(...args) }
  for (let i = 1; i <= 9; i++) {
    const frame = make(i * 120, i * 5, i % 2 ? null : 0)
    await send(frame); await sleep(120)
    check(player() === followMarker && player().getElement() === followElement, '120ms连续帧重建 Marker')
  }
  check(followPans.length > 0 && followPans.length <= 4 && followPans.every(p => p.animate === false), '跟随 pan 过多或仍使用动画')
  check(followPans.every((p, i) => !i || p.at - followPans[i - 1].at >= 399), '跟随限频失败')
  check(followMoves === 9 && followClears === 0 && clears === 0 && followMap.getZoom() === followZoom, '逐 snapshot clear/rebuild 或重新缩放')
  record('120ms 连续帧跟随限频、不争抢动画、不重建/重定级', { frames: 9, moves: followMoves, pans: followPans.length, clears: followClears })
  useUi.setState({ followPlayer: false })
  await settle()
  const off = make(1200, 50); await send(off)
  const offPans = followPans.length
  await sleep(420)
  useUi.setState({ followPlayer: true }); await settle()
  const back = make(1300, 60); await send(back)
  check(followMap.getZoom() === followZoom && followPans.length <= offPans + 1, '手动重新跟随重置用户 zoom 或过度 pan')
  record('手动重新跟随保留用户 zoom')
  await send(null)
  result.textContent = `通过：${evidence.length} 项；` + evidence.map(e => e.name).join('；')
  window.__displayPassed = true
}
run().catch(error => { window.__displayError = error.stack; result.textContent = '失败：' + error.message + '；已通过：' + evidence.map(e => e.name).join('；'); console.error(error) })
