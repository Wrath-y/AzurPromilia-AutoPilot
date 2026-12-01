// 唯一真实run的React/Leaflet显示线验收；纯前端替身，不启动游戏或控制后端。
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import L from 'leaflet'
import { MapView } from '@/features/map/MapView'
import { trajectoryShape } from '@/features/map/data'
import { mergeObservations } from '@/lib/observations'
import { useUi } from '@/stores/ui'
import { useEngine } from '@/stores/engine'
import 'leaflet/dist/leaflet.css'
import '@/index.css'

const source = await (await fetch('/trajectory-shape-source')).json()
const mid = source.map_id, qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
const realFetch = window.fetch.bind(window), result = document.getElementById('result'), checks = []
const geometry = { id: mid, name: '新芽山谷', revision: 'trajectory-shape-fixture', world_size: [4096, 4096],
  spawns: [], teleports: [], bosses: [], holes: [], boundary: [] }
const sweep = source.bulk_pages[0].sweep
let currentView
let fixtureDelta = { ...source.bulk_pages[0], points: [], first_seq: 1, last_seq: 0, next_seq: 0, more: false }
const archive = { map_id: mid, run_id: source.run_id, trajectory: source.projected,
  planned_route: [], planned_routes: [], trajectory_sweep: sweep, route_store: { routes: [], active_route_id: null }, coverage: { radius_units: 0 }, visited: {} }
window.fetch = async (url, options) => {
  const name = new URL(url, location.href).pathname
  if (!name.startsWith('/api/')) return realFetch(url, options)
  if (options?.method && options.method !== 'GET') throw Error('夹具禁止生产写入')
  const values = {
    '/api/maps': { maps: [geometry] },
    '/api/config/schema': { ready: true, categories: [{ items: [{ key: '地图', value: mid }] }] },
    '/api/layers': { layers: [{ key: 'estimated', default: true, color: '#ff5964' },
      { key: 'trajectoryRaw', default: false, color: '#c084fc' }, { key: 'estCoverage', default: true, color: '#ff5964' }], rainbow: [] },
    [`/api/maps/${mid}/geometry`]: { map: geometry }, [`/api/maps/${mid}/tiles`]: { available: false, state: 'unavailable' },
    [`/api/maps/${mid}/routes`]: { route_store: archive.route_store }, [`/api/maps/${mid}/sightings`]: { data: { groups: [] } },
    [`/api/maps/${mid}/eggs`]: { data: { groups: [] } }, [`/api/maps/${mid}/viewer`]: { state: archive },
    [`/api/maps/${mid}/observations`]: { delta: { ...fixtureDelta, reset: true } },
  }
  if (!(name in values)) throw Error('未声明读取 ' + name)
  return Response.json(values[name])
}
useUi.setState({ page: 'patrol', mapId: mid, runId: null, followPlayer: false,
  layers: { estimated: true, trajectoryRaw: false, estCoverage: true, coverage: false, planned: false } })
const routeId = source.projected.find(p => p.route_id)?.route_id
const activePlan = { run_id: source.run_id, map_id: mid, route_id: routeId, name: '夹具路线',
  waypoints: source.projected.slice(0, 2).map(({ x, y }) => ({ x, y })), coverage_radius_units: sweep.radius_units }
useEngine.setState({ snapshot: { ...useEngine.getState().snapshot, enabled: true, running: true, paused: false,
  info: { 当前航线: routeId }, patrol: { active_plan: activePlan, current_target: null } } })
qc.setQueryData(['observations', mid], mergeObservations(undefined, source.bulk_pages[0], 0))
qc.setQueryDefaults(['observations', mid], { enabled: false, refetchOnMount: false, refetchInterval: false })
createRoot(document.getElementById('root')).render(<QueryClientProvider client={qc}><MapView /></QueryClientProvider>)
const wait = async (fn, reason) => { const deadline = performance.now() + 15000; while (!fn()) {
  if (performance.now() > deadline) throw Error(reason); await new Promise(resolve => setTimeout(resolve, 16))
} }
const record = name => { checks.push(name); result.textContent = '验证中 ' + checks.length + '：' + name }
const check = (yes, reason) => { if (!yes) throw Error(reason) }
const layers = () => Object.values(window.__kiboMap?._layers ?? {})
const lines = () => layers().filter(layer => layer instanceof L.Polyline && layer.options.color === '#ff5964')
const coverage = () => layers().find(layer => layer.canvas?.classList.contains('map-coverage-canvas'))
const coords = () => lines().map(line => line.getLatLngs().map(point => [point.lng, point.lat]))
const expected = points => trajectoryShape(points).filter(path => path.length > 1 && path[0].kind !== 'verified').map(path => path.map(point => [point.x, point.y]))
const pixels = () => { const canvas = coverage()?.canvas; if (!canvas) return 0;
  const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
  let count = 0; for (let i = 3; i < data.length; i += 4) count += data[i] > 0; return count }
const shared = () => {
  const paths = coverage()?.trajectorySpecs.flatMap(spec => spec.paths.filter(path => path.length > 1).map(path => path.map(point => [point.x, point.y])))
  check(JSON.stringify(paths) === JSON.stringify(coords()), 'line/sweep坐标不同')
}
async function setPoints(points, nextSeq = points.at(-1)?.seq ?? 0) {
  currentView = { ...source.bulk_pages[0], stream_id: 'fixture-live', points, next_seq: nextSeq, more: false, state: 'running', received_at_ms: Date.now() }
  fixtureDelta = currentView
  qc.setQueryData(['observations', mid], currentView)
  await wait(() => JSON.stringify(coords()) === JSON.stringify(expected(points)), 'React未消费新显示形状')
  shared()
}
async function run() {
  await wait(() => window.__kiboMap && coverage(), '生产MapView未挂载')
  window.__kiboMap.setView([590, 1455], 5, { animate: false })
  // 每页使用生产merge；每个前缀各自投影，绝不预先传入后续位置。
  let view
  for (const page of source.prefix_pages) {
    view = mergeObservations(view, page, 0)
    await setPoints(view.points, view.next_seq)
    check(JSON.stringify(view.points.map(p => [p.seq, p.x, p.y])) === JSON.stringify(source.projected.slice(0, view.next_seq).map(p => [p.seq, p.x, p.y])), 'raw被改写')
  }
  record('36次真实增量前缀：React线与扫掠共用shape，raw不变')
  await wait(() => pixels() > 0, '扫掠Canvas为空')
  const finalCoords = coords(), finalSweep = coverage().trajectorySpecs.map(spec => spec.paths.map(path => path.map(p => [p.x, p.y])))
  window.__shapeFinalSweep = finalSweep
  const shown = trajectoryShape(source.projected).flat().filter(p => p.kind === 'input_track_fix')
  const tail = source.projected.at(-1).capture_timestamp - shown.at(-1).display_timestamp
  check(tail <= .35, '真实短尾超过350ms')
  record('真实短尾' + (tail * 1000).toFixed(2) + 'ms；不连接末raw')
  useUi.setState({ layers: { ...useUi.getState().layers, trajectoryRaw: true } })
  await wait(() => layers().filter(layer => layer instanceof L.CircleMarker && layer.options.fillColor === '#c084fc').length === source.projected.length, 'raw对照散点不完整')
  const dots = layers().filter(layer => layer instanceof L.CircleMarker && layer.options.fillColor === '#c084fc')
  check(JSON.stringify(dots.map(layer => [layer.getLatLng().lng, layer.getLatLng().lat])) === JSON.stringify(source.projected.map(p => [p.x, p.y])), 'raw散点位置被平滑')
  record('848原始对照散点逐项不变')
  useUi.setState({ page: 'history', runId: source.run_id, layers: { ...useUi.getState().layers, trajectoryRaw: false } })
  await wait(() => JSON.stringify(coords()) === JSON.stringify(finalCoords), '归档线与实时不同')
  await wait(() => JSON.stringify(coverage().trajectorySpecs.map(spec => spec.paths.map(path => path.map(p => [p.x, p.y])))) === JSON.stringify(finalSweep), '归档扫掠不同')
  shared()
  record('归档/增量统一形状；历史无action字段不伪造')
  useUi.setState({ page: 'patrol', runId: null })
  const base = source.projected.slice(1, 81)
  for (const [label, transform] of [
    ['action', (p, i) => ({ ...p, action_epoch: i < 40 ? 0 : 1, action_keys: i < 40 ? ['W'] : ['W', 'Space'] })],
    ['phase', (p, i) => ({ ...p, phase: i < 40 ? 'air' : 'ground' })],
    ['gap', (p, i) => ({ ...p, ...(i === 40 ? { break_before: true } : {}) })],
  ]) {
    const points = base.map(transform); await setPoints(points)
    const groups = trajectoryShape(points)
    check(groups.length >= 2, label + '未断段')
    check(groups.every(path => path.every(p => p.seq < base[40].seq) || path.every(p => p.seq >= base[40].seq)), label + '跨边界连接')
    record(label + '边界React/Leaflet隔离')
  }
  await setPoints([base[0]])
  check(lines().length === 0, '单点伪造线'); shared(); record('单点没有虚假连线')
  await setPoints([])
  await wait(() => coverage().trajectorySpecs.length === 0 && pixels() === 0, '空流残留画布')
  record('空流清空线与扫掠Canvas')
  await setPoints(source.projected)
  window.__trajectoryShapeEvidence = { passed: checks, raw_count: source.projected.length, display_count: shown.length,
    tail_ms: tail * 1000, action_metadata_present: false, line_sweep_exact: true, raw_unchanged: true,
    line_paths: coords(), coverage_pixels: pixels() }
  result.textContent = '通过：' + checks.join('；')
  window.__trajectoryShapePassed = true
}
window.__shapeCompare = async mode => {
  const group = window.__shapeBefore ??= L.layerGroup().addTo(window.__kiboMap)
  group.clearLayers()
  for (const line of lines()) line.setStyle({ opacity: mode === 'after' ? .9 : 0 })
  if (mode !== 'after') {
    const paths = mode === 'v25' ? source.v25 : [source.projected.slice(1)]
    for (const path of paths) if (path[0]?.kind !== 'verified') L.polyline(path.map(p => [p.y, p.x]), { color: '#ff5963', weight: 2.5, opacity: .9, smoothFactor: 0, interactive: false }).addTo(group)
  }
  result.textContent = mode === 'after' ? '新显示线 · 唯一真实run · 历史无action元数据' : mode === 'v25' ? 'v25原显示线 · 同一缩放与线宽' : 'raw原始线 · 同一缩放与线宽'
}
window.__shapeSaveComparison = async () => {
  const map = window.__kiboMap, cssWidth = map.getSize().x, cssHeight = map.getSize().y
  const captures = []
  for (const mode of ['raw', 'v25', 'after']) {
    await window.__shapeCompare(mode)
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
    const image = document.createElement('canvas'); image.width = cssWidth; image.height = cssHeight
    const context = image.getContext('2d'); context.fillStyle = '#f8fafc'; context.fillRect(0, 0, cssWidth, cssHeight)
    const grid = (x, y) => map.latLngToContainerPoint([y, x])
    context.strokeStyle = '#e5eaf0'; context.lineWidth = 1
    for (let x = 1250; x <= 1650; x += 5) { const a = grid(x, 450), b = grid(x, 750); context.beginPath(); context.moveTo(a.x, a.y); context.lineTo(b.x, b.y); context.stroke() }
    for (let y = 450; y <= 750; y += 5) { const a = grid(1250, y), b = grid(1650, y); context.beginPath(); context.moveTo(a.x, a.y); context.lineTo(b.x, b.y); context.stroke() }
    const containerRect = map.getContainer().getBoundingClientRect()
    for (const canvas of map.getPane('overlayPane').querySelectorAll('canvas')) {
      const rect = canvas.getBoundingClientRect()
      context.drawImage(canvas, rect.x - containerRect.x, rect.y - containerRect.y, rect.width, rect.height)
    }
    captures.push(image)
  }
  const output = document.createElement('canvas'); output.width = 1320; output.height = 720
  const context = output.getContext('2d'); context.fillStyle = '#f3f5f8'; context.fillRect(0, 0, output.width, output.height)
  context.fillStyle = '#17222f'; context.font = 'bold 22px Microsoft YaHei, sans-serif'
  context.fillText('唯一实测 run · 生产 React MapView / Leaflet Canvas 实际红线', 20, 32)
  context.font = '13px Microsoft YaHei, sans-serif'
  context.fillText('同一视口/zoom5/红线2.5px · XY等比例4px/世界单位 · 历史未记录action元数据', 20, 58)
  captures.forEach((image, index) => {
    const x = 20 + index * 438, width = 414, height = 600
    context.font = 'bold 16px Microsoft YaHei, sans-serif'; context.fillStyle = '#17222f'
    context.fillText(['raw实测连接', 'v25显示线', '修复后显示线'][index], x, 90)
    context.drawImage(image, (cssWidth - width) / 2, (cssHeight - height) / 2, width, height, x, 106, width, height)
  })
  const blob = await new Promise(resolve => output.toBlob(resolve, 'image/png'))
  const saved = await (await realFetch('/trajectory-shape-image', { method: 'POST', headers: { 'Content-Type': 'image/png' }, body: blob })).json()
  result.textContent = '已保存生产Leaflet Canvas对照：' + saved.path
  return saved
}
run().catch(error => { result.textContent = '失败：' + error.message; window.__trajectoryShapeError = error.stack; console.error(error) })
