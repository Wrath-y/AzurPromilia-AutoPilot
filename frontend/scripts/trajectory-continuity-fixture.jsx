// 生产queries/MapView/Leaflet显示验收；REST目录替身，数据仅来自指定run只读投影。
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import L from 'leaflet'
import { MapView } from '@/features/map/MapView'
import { trajectoryShape } from '@/features/map/data'
import { useUi } from '@/stores/ui'
import { useEngine } from '@/stores/engine'
import 'leaflet/dist/leaflet.css'
import '@/index.css'

const source = await (await fetch('/continuity-source')).json()
const mid = source.map_id, route = source.projected[1].route_id, result = document.getElementById('result')
const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
const rawFetch = window.fetch.bind(window), checks = [], details = []
const geometry = { id: mid, name: '新芽山谷', revision: 'continuity-v29-fixture', world_size: [4096, 4096],
  spawns: [], teleports: [], bosses: [], holes: [], boundary: [] }
const sweep = source.bulk_pages[0].sweep
const backend = { stream: 'actual-start', count: 0, points: source.projected, state: 'running' }
const archive = { map_id: mid, run_id: source.run_id, trajectory: source.projected, planned_route: [], planned_routes: [],
  trajectory_sweep: sweep, route_store: { routes: [], active_route_id: null }, coverage: { radius_units: 0 }, visited: {} }
let requestCount = 0, markerReplay = false
window.fetch = async (url, options) => {
  const address = new URL(url, location.href), name = address.pathname
  if (!name.startsWith('/api/')) return rawFetch(url, options)
  if (options?.method && options.method !== 'GET') throw Error('夹具禁止生产写入')
  if (name === `/api/maps/${mid}/observations`) {
    requestCount++
    const after = Number(address.searchParams.get('after') ?? 0)
    const reset = address.searchParams.get('stream') !== backend.stream || after > backend.count
    const start = reset ? 0 : after, end = Math.min(start + 512, backend.count)
    const points = backend.points.slice(start, end).map(p => ({ ...p }))
    if (reset && points.length) points[0] = { ...points[0], break_before: true,
      break_reasons: [...new Set([...(points[0].break_reasons ?? []), 'identity'])] }
    return Response.json({ delta: { ...source.bulk_pages[0], points, stream_id: backend.stream, reset, state: backend.state,
      first_seq: backend.count ? 1 : 0, last_seq: backend.count, next_seq: end, more: end < backend.count,
      discontinuity: reset ? { reason: 'identity', from_seq: after + 1, to_seq: 0 } : null } })
  }
  const values = {
    '/api/maps': { maps: [geometry] },
    '/api/config/schema': { ready: true, categories: [{ items: [{ key: '地图', value: mid }] }] },
    '/api/layers': { layers: [{ key: 'estimated', default: true, color: '#ff5964' },
      { key: 'trajectoryRaw', default: false, color: '#c084fc' }, { key: 'estCoverage', default: true, color: '#ff5964' }], rainbow: [] },
    [`/api/maps/${mid}/geometry`]: { map: geometry }, [`/api/maps/${mid}/tiles`]: { available: false, state: 'unavailable' },
    [`/api/maps/${mid}/routes`]: { route_store: archive.route_store }, [`/api/maps/${mid}/sightings`]: { data: { groups: [] } },
    [`/api/maps/${mid}/eggs`]: { data: { groups: [] } }, [`/api/maps/${mid}/viewer`]: { state: archive },
  }
  if (!(name in values)) throw Error('未声明读取 ' + name)
  return Response.json(values[name])
}
const activePlan = { run_id: source.run_id, map_id: mid, route_id: route, name: '夹具路线',
  waypoints: backend.points.slice(0, 2).map(({ x, y }) => ({ x, y })), coverage_radius_units: sweep.radius_units }
const snapshot = (fix = null, extra = {}) => ({ ...useEngine.getState().snapshot, running: true, paused: false, enabled: true,
  elapsed: 1, info: { 地图: mid, 当前航线: route }, input_track_pose: fix,
  patrol: { active_plan: activePlan, current_target: null }, ...extra })
useEngine.getState().setSnapshot(snapshot())
useEngine.getState().setConnected(true)
useUi.setState({ page: 'patrol', mapId: mid, runId: null, followPlayer: false,
  layers: { estimated: true, trajectoryRaw: false, estCoverage: true, coverage: false, planned: false, otherRoutes: false } })
createRoot(document.getElementById('root')).render(<QueryClientProvider client={qc}><MapView /></QueryClientProvider>)
const wait = async (fn, reason) => { const end = performance.now() + 15000; while (!fn()) {
  if (performance.now() > end) throw Error(reason); await new Promise(resolve => setTimeout(resolve, 16))
} }
const frame = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))
const check = (ok, reason) => { if (!ok) throw Error(reason) }
const record = (name, data = {}) => { checks.push(name); details.push({ name, ...data }); result.textContent = '验证中 ' + checks.length + '：' + name }
const allLayers = () => Object.values(window.__kiboMap?._layers ?? {})
const lines = () => allLayers().filter(layer => layer instanceof L.Polyline && layer.options.color === '#ff5964')
const coverage = () => allLayers().find(layer => layer.canvas?.classList.contains('map-coverage-canvas'))
const marker = () => allLayers().find(layer => layer instanceof L.Marker && layer.getElement()?.querySelector('.map-player'))
const rawDots = () => allLayers().filter(layer => layer instanceof L.CircleMarker && layer.options.fillColor === '#c084fc')
const coords = () => lines().map(line => line.getLatLngs().map(p => [p.lng, p.lat]))
const expected = points => trajectoryShape(points).filter(path => path.length > 1 && path[0].kind !== 'verified').map(path => path.map(p => [p.x, p.y]))
const shared = () => check(JSON.stringify(coverage()?.trajectorySpecs.flatMap(spec => spec.paths.filter(path => path.length > 1).map(path => path.map(p => [p.x, p.y])))) === JSON.stringify(coords()), 'line/sweep坐标不同')
const alphaPixels = canvas => { if (!canvas) return 0; const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
  let n = 0; for (let i = 3; i < pixels.length; i += 4) n += pixels[i] > 0; return n }
const refresh = async () => { await qc.invalidateQueries({ queryKey: ['observations', mid] }); await frame() }
const fit = () => window.__kiboMap.fitBounds(L.latLngBounds(source.raw.map(p => [p.y, p.x])), { padding: [30, 30], animate: false })
let poseIndex = 1
function fixFor(index, ttl = 420) {
  const point = source.raw[index]
  return { x: point.x, y: point.y, source: point.source, run_id: point.run_id, map_id: point.map_id, route_id: point.route_id,
    frame_seq: point.frame_seq, pose_token: 'fixture-native-v29', captured_at: point.capture_timestamp,
    uncertainty_world: point.uncertainty_world, heading: 73, expires_at_ms: Date.now() + ttl }
}
async function sendFresh(index = ++poseIndex) {
  poseIndex = index
  const fix = fixFor(index)
  useEngine.getState().setSnapshot(snapshot(fix))
  useUi.setState({ followPlayer: false })
  await wait(() => marker(), '真实Marker未挂载')
  return fix
}
async function run() {
  document.getElementById('run').disabled = true
  await wait(() => window.__kiboMap && coverage() && qc.getQueryData(['observations', mid]), '生产MapView未就绪')
  const map = window.__kiboMap
  fit()
  await frame()
  backend.count = 1730
  const published = [], subscription = qc.getQueryCache().subscribe(event => {
    if (event.query.queryKey[0] === 'observations' && event.query.state.data?.points.length) published.push(event.query.state.data.points.length)
  })
  const beforeRequests = requestCount
  await refresh()
  subscription()
  await wait(() => JSON.stringify(coords()) === JSON.stringify(expected(source.projected)), '完整实际线未渲染')
  check(published.every(count => count === 1730), '查询发布了半条分页线')
  check(lines().length === 1, '真实原生轨迹仍断段')
  check(window.__kiboMap === map, '重建地图')
  shared()
  check(alphaPixels(coverage().canvas) > 0, '实际扫掠Canvas为空')
  check(allLayers().filter(layer => layer instanceof L.Canvas).some(layer => alphaPixels(layer._container) > 0), '实际Leaflet线Canvas为空')
  record('生产queries原子补齐1730点：一条实际原生线＋独立TP点', { published_lengths: published, api_requests: requestCount - beforeRequests,
    line_paths: lines().length, sweep_pixels: alphaPixels(coverage().canvas) })
  const stableLine = lines()[0], initialCoords = coords()
  let removed = 0
  stableLine.on('remove', () => removed++)
  for (const state of ['running', 'paused', 'stopped', 'finalized']) {
    backend.state = state
    await refresh()
    check(lines()[0] === stableLine && removed === 0, '空轮询/停止拆装线')
    check(JSON.stringify(coords()) === JSON.stringify(initialCoords), '停止改变已提交线')
    shared()
  }
  record('空轮询/暂停/停止/收尾复用Leaflet线对象，保留扫掠', { line_remove_events: removed })
  const replacement = [], stopSubscription = qc.getQueryCache().subscribe(event => {
    if (event.query.queryKey[0] === 'observations' && event.query.state.data) replacement.push(event.query.state.data.points.length)
  })
  backend.stream = 'same-run-replaced-list'
  await refresh()
  stopSubscription()
  check(replacement.every(count => count === 1730), 'reset暂时退回512点')
  check(lines()[0] === stableLine && removed === 0, 'reset拆装完整线')
  record('同run换snapshot不出现512点中间画面', { published_lengths: replacement, line_remove_events: removed })
  backend.count = 0; backend.stream = 'prefix-replay'; backend.state = 'running'
  await refresh()
  let sameCount = 0, comparedCount = 0
  for (const page of source.prefix_pages) {
    const previous = lines()[0]
    backend.count = page.next_seq
    await refresh()
    check(JSON.stringify(coords()) === JSON.stringify(expected(source.projected.slice(0, backend.count))), '增量实际线偏离纯投影')
    if (previous && lines().length === 1) { comparedCount++; sameCount += previous === lines()[0] }
    shared()
  }
  check(sameCount === comparedCount, '成熟线对象在增量重建')
  record('92次750ms真实源时间前缀：React线与扫掠逐次一致', { updates: source.prefix_pages.length, stable_line_updates: sameCount })
  useUi.setState({ layers: { ...useUi.getState().layers, trajectoryRaw: true } })
  await wait(() => rawDots().length === 1730, '原始散点数不完整')
  check(JSON.stringify(rawDots().map(dot => [dot.getLatLng().lng, dot.getLatLng().lat])) === JSON.stringify(source.raw.map(p => [p.x, p.y])), 'raw散点被显示平滑改写')
  useUi.setState({ layers: { ...useUi.getState().layers, trajectoryRaw: false } })
  record('1730原始Canvas散点逐项不变，计划线关闭')
  const liveCoords = coords(), liveLine = lines()[0]
  useUi.setState({ page: 'history', runId: source.run_id })
  await wait(() => JSON.stringify(coords()) === JSON.stringify(liveCoords), '历史形状不同')
  shared()
  check(window.__kiboMap === map && lines()[0] === liveLine, '历史切换拆装地图/轨迹')
  useUi.setState({ page: 'patrol', runId: null })
  await frame()
  record('归档/实时线与扫掠一致且地图常驻')
  const base = source.projected.slice(0, 181)
  for (const [label, transform] of [
    ['长缺口', (p, i) => i >= 90 ? { ...p, capture_timestamp: p.capture_timestamp + 1.5 } : p],
    ['暂停', (p, i) => ({ ...p, pause_epoch: i >= 90 ? 1 : 0 })],
    ['相位', (p, i) => ({ ...p, phase: i >= 90 ? 'ground' : 'air' })],
  ]) {
    backend.points = base.map(transform); backend.count = base.length; backend.stream = 'counterexample-' + label
    await refresh()
    const split = base[90].seq
    check(coverage().trajectorySpecs.flatMap(spec => spec.paths).every(path => path.every(p => p.seq < split) || path.every(p => p.seq >= split)), label + '连接了真正断口')
    check(lines().length >= 2, label + '实际线未分开')
    shared()
    record('合成' + label + '反例：实际线与扫掠分离')
  }
  backend.points = source.projected; backend.count = 1730; backend.stream = 'actual-restored'
  await refresh(); fit(); await frame()
  const savedLine = lines()[0]
  let markerRemoved = 0
  const firstFix = await sendFresh(5), nativeMarker = marker(), markerElement = nativeMarker.getElement()
  nativeMarker.on('remove', () => markerRemoved++)
  for (let i = 6; i <= 10; i++) {
    await sleep(35)
    await sendFresh(i)
    check(marker() === nativeMarker && marker().getElement() === markerElement, 'Marker更新重建DOM')
    check(nativeMarker.getLatLng().lng === useEngine.getState().trackDisplay.x && nativeMarker.getLatLng().lat === useEngine.getState().trackDisplay.y, 'Marker未消费真实显示坐标')
  }
  const retainedFix = useEngine.getState().snapshot.input_track_pose, deadline = retainedFix.expires_at_ms
  for (let i = 0; i < 3; i++) {
    await sleep(35)
    useEngine.getState().setSnapshot(snapshot(retainedFix))
    check(marker() === nativeMarker && markerRemoved === 0, '短缺帧撤下仍在原TTL的点')
    check(useEngine.getState().snapshot.input_track_pose.expires_at_ms === deadline, '短缺帧延长了TTL')
  }
  await wait(() => !marker(), '原TTL到期仍显示Marker')
  check(Date.now() >= deadline, 'Marker早于原TTL撤下')
  useEngine.getState().setSnapshot(snapshot(retainedFix)); await frame()
  check(!marker(), '旧帧在过期后复活')
  record('Marker沿用源坐标/DOM；短缺帧保原deadline，过期撤下且旧帧不复活', { replay_first_frame: firstFix.frame_seq,
    retained_frame: retainedFix.frame_seq, original_deadline_ms: deadline, expire_observed_ms: Date.now(), ttl_extended: false })
  for (const [label, patch] of [['hard空值', {}], ['暂停', { paused: true }], ['停止', { running: false, enabled: false }]]) {
    await sendFresh()
    useEngine.getState().setSnapshot(snapshot(null, patch))
    await wait(() => !marker(), label + '未立即撤点')
    check(lines()[0] === savedLine, label + '误删已提交线')
    record('Marker' + label + '立即撤下，轨迹保留')
  }
  await sendFresh()
  shared()
  const evidence = { run: source.run_id, source_sha256: source.summary_sha256, passed: checks.length, checks, details,
    actual_raw_count: 1730, line_paths: coords().length, line_nodes: coords().flat().length,
    line_sweep_exact: true, sweep_pixels: alphaPixels(coverage().canvas), marker_visible: Boolean(marker()),
    raw_unchanged: true, backend: 'in-page REST fixture with production queries/React/Leaflet', game_connected: false }
  window.__continuityEvidence = evidence
  await rawFetch('/continuity-evidence', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(evidence) })
  result.textContent = '通过 ' + checks.length + ' 项。1730原始点；1条原生显示线＋独立TP点；线/扫掠一致；Marker原TTL有效。'
  window.__continuityPassed = true
}
document.getElementById('run').addEventListener('click', () => run().catch(error => {
  result.textContent = '失败：' + error.message; window.__continuityError = error.stack; console.error(error)
}))
document.getElementById('marker').addEventListener('click', async () => {
  if (markerReplay) return
  markerReplay = true
  const button = document.getElementById('marker'); button.disabled = true
  fit()
  const end = performance.now() + 20_000
  while (performance.now() < end && poseIndex + 1 < source.raw.length) { await sendFresh(); await sleep(100) }
  markerReplay = false; button.disabled = false
})
