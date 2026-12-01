// v25：真实 store 的确定性时钟专项；--serve 另启全合成 React/Leaflet/WS 夹具。
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const root = fileURLToPath(new URL('../', import.meta.url))
const source = await readFile(new URL('../src/stores/engine.ts', import.meta.url), 'utf8')
const cache = new URL('../node_modules/.cache/kibo-display-v25.mjs', import.meta.url)
await mkdir(new URL('.', cache), { recursive: true })
await writeFile(cache, ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText)
const timers = new Map()
let now = 100000, timerId = 0
const native = { now: Date.now, setTimeout: globalThis.setTimeout, clearTimeout: globalThis.clearTimeout }
Date.now = () => now
globalThis.setTimeout = (fn, delay) => { const id = ++timerId; timers.set(id, { fn, at: now + delay }); return id }
globalThis.clearTimeout = id => timers.delete(id)
const tick = ms => {
  now += ms
  for (const [id, timer] of [...timers]) if (timer.at <= now) { timers.delete(id); timer.fn() }
}
const { useEngine } = await import(cache.href)
const state = () => useEngine.getState()
const base = { phase: '运行中', running: true, paused: false, enabled: true, elapsed: 10, boot_error: '', info: { 当前航线: 'route' } }
let runId = 'run-a', poseId = 'pose-a'
const fix = (t, x = 0, extra = {}) => ({ source: 'input_track_sift', run_id: runId, pose_token: poseId, frame_seq: Math.round(t * 100), captured_at: t, x, y: x / 2,
  map_id: 'map', route_id: 'route', heading: 70, uncertainty_world: 2, expires_at_ms: now + 400, ...extra })
const send = (p, extra = {}) => state().setSnapshot({ ...base, input_track_pose: p, ...extra })
let assertions = 0
const check = (value, message) => { assert.ok(value, message); assertions++ }
try {
  state().setConnected(true)
  const a = fix(1, 10); send(a)
  check(state().snapshot.input_track_pose === a && state().trackDisplay.x === 10, '第一帧保 raw，显示窗从该点开始')
  const b = fix(1.12, 20, { heading: null }); send(b)
  check(state().snapshot.input_track_pose === b && state().trackDisplay.x > 18.8 && state().trackDisplay.x < 20, '第二帧因果限幅且不回写 raw')
  check(state().trackDisplay.heading === null, '无方向帧不借旧方向')
  const display = state().trackDisplay, generation = state().runGeneration
  send(fix(1.12, 999, { expires_at_ms: now + 440, heading: 80 }))
  check(state().trackDisplay === display && state().snapshot.input_track_pose === b, '同 token 不改坐标/方向/期限/短窗')
  send(fix(1.11, -999), { elapsed: 9 })
  check(state().trackDisplay === display && state().runGeneration === generation, '倒序不误切运行代次')
  tick(400)
  check(state().trackDisplay === null && state().snapshot.input_track_pose === null, '源帧绝对 TTL 不因重复而延长')
  send(fix(1.12, 20))
  check(state().trackDisplay === null, 'TTL 后旧 token 不复活')
  send(fix(1.24, 30))
  check(state().trackDisplay.x === 30, '过期清窗后第一帧不连接旧坐标')
  send(null); send(fix(1.24, 30))
  check(state().trackDisplay === null, '显式撤点（含失焦）后旧帧不复活')
  send(fix(1.36, 40))
  check(state().trackDisplay.x === 40, '短丢点恢复重置短窗')
  send(fix(1.48, 50), { paused: true, running: false })
  check(state().trackDisplay === null, '暂停即撤点')
  send(fix(1.48, 50))
  check(state().trackDisplay.x === 50 && state().runGeneration === generation, '恢复新帧不误认新运行')
  send(fix(1.6, 60, { route_id: 'next' }), { info: { 当前航线: 'next' } })
  check(state().trackDisplay.x === 60, '切路线不跨窗')
  send(fix(1.72, 70, { map_id: 'other', route_id: 'next' }), { info: { 当前航线: 'next' } })
  check(state().trackDisplay.x === 70, '切地图不跨窗')
  send(fix(1.71, 999), { elapsed: 9 })
  check(state().trackDisplay.x === 70 && state().snapshot.input_track_pose.map_id === 'other', '迟到旧地图/路线帧不回切')
  runId = 'run-b'; poseId = 'pose-b'
  send(fix(1.84, 80), { elapsed: .1 })
  check(state().trackDisplay.x === 80 && state().runGeneration === generation + 1, '源 run_id/elapsed 回零隔离新运行')
  const current = state().trackDisplay
  send(fix(2., 999, { run_id: 'run-a', pose_token: 'pose-a' }))
  check(state().trackDisplay === current, '旧 run 即使伪新 timestamp 也不能回切')
  const currentGeneration = state().runGeneration
  send(fix(1.96, 90, { frame_seq: current.frame_seq }), { elapsed: .01 })
  check(state().trackDisplay === current && state().runGeneration === currentGeneration, '同序号伪新 timestamp 不能驱动显示或重置run')
  poseId = 'pose-c'
  send(fix(2.08, 92, { frame_seq: 1 }))
  check(state().trackDisplay.x === 92, '新 pose_token 的原生序号从头开始，显示窗隔离')
  send(fix(2.14, 999, { pose_token: 'pose-b', frame_seq: 999 }))
  check(state().trackDisplay.x === 92, '退役 pose_token 不能重播')
  send(fix(2.4, 100))
  check(state().trackDisplay.x === 100, '超短窗间隔不连旧点')
  send(fix(2.52, 110, { uncertainty_world: 0 }))
  check(state().trackDisplay.x === 110, '零不确定度不施加显示偏移')
  send(fix(2.64, 120)); state().setConnected(false); state().setConnected(true); send(fix(2.64, 120))
  check(state().trackDisplay === null, '重连不能复活已接受 token')
  send(fix(2.76, 130)); check(state().trackDisplay.x === 130, '重连后新帧从 raw 开始')
  send(fix(2.88, 140, { source: 'prior' }))
  check(state().trackDisplay === null, '非原生来源不能入窗')
  send(fix(3., 150, { expires_at_ms: now - 1 }))
  check(state().trackDisplay === null, '已到期帧不能入窗')
  send(fix(3.12, 160, { expires_at_ms: now + 451 }))
  check(state().trackDisplay === null, '不扩大450ms期限')
  for (const missing of ['run_id', 'pose_token', 'frame_seq']) {
    send(fix(3.24, 170, { [missing]: undefined }))
    check(state().trackDisplay === null, '缺必需源身份不能入窗：' + missing)
  }
  state().setSnapshot({ ...base, info: { 当前坐标: '7, 8', 当前朝向: '未确认', 镜头先验: '217.9°' } })
  check(state().snapshot.info.当前坐标 === '7, 8' && state().trackDisplay === null, '普通估计不进入显示窗，保留原语义')
  check(state().lastRun.info.镜头先验 === '217.9°', '普通历史保留镜头先验')
  const plan = { run_id: runId, map_id: 'map', route_id: 'route', name: '冻结路线', waypoints: [{ x: 1, y: 2 }], coverage_radius_units: 45 }
  const patrol = { active_plan: plan, current_target: null }
  send(fix(3.4, 20, { run_id: 'old-unseen-run' }), { patrol })
  check(state().trackDisplay === null, '缺当前run身份的定位不能进入短窗')
  send(fix(3.41, 21), { patrol })
  check(state().trackDisplay?.x === 21, '当前计划同身份的原生实测进入短窗')
  send(fix(3.41, 999), { patrol: { ...patrol, active_plan: structuredClone(plan) } })
  check(state().snapshot.patrol.active_plan === plan && state().trackDisplay?.x === 21, '重复快照保留冻结几何引用和原生TTL')
  send(fix(3.42, 22), { patrol: null })
  check(state().trackDisplay === null, '计划撤回即撤点，不借旧箭头')
  send(fix(3.43, 23), { patrol })
  state().setConnected(false); state().setConnected(true)
  check(state().snapshot.patrol === null && state().trackDisplay === null, '重连不能使用旧计划和旧位置')
  const metrics = []
  const scenarios = ['stationary_jitter', 'uniform', 'turn', 'reverse', 'spike', 'irregular_sampling']
  const rms = rows => Math.sqrt(rows.reduce((sum, value) => sum + value * value, 0) / Math.max(1, rows.length))
  for (const [scenarioIndex, name] of scenarios.entries()) {
    runId = 'metric-run-' + name; poseId = 'metric-pose-' + name
    let seconds = 0
    const rows = [], intervals = [], causalPoints = []
    for (let index = 0; index < 60; index++) {
      const interval = name === 'irregular_sampling' ? [60, 180, 90, 210, 120, 75][index % 6] : 120
      seconds += interval / 1000; tick(interval); intervals.push(interval)
      const truth = name === 'stationary_jitter' || name === 'spike' ? { x: 0, y: 0 }
        : name === 'turn' ? { x: Math.min(seconds, 3.6) * 10, y: Math.max(0, seconds - 3.6) * 10 }
          : name === 'reverse' ? { x: (seconds <= 3.6 ? seconds : 7.2 - seconds) * 10, y: 0 }
            : { x: seconds * 10, y: seconds * 4 }
      const raw = name === 'spike' ? { x: index === 30 ? 12 : 0, y: index === 30 ? -9 : 0 }
        : { x: truth.x + .9 * (index % 2 ? 1 : -1) + .25 * Math.sin(index * 1.7),
          y: truth.y + .65 * (index % 3 - 1) + .2 * Math.cos(index * 2.1) }
      const capturedAt = 100 + scenarioIndex * 20 + seconds
      const point = fix(capturedAt, raw.x, { y: raw.y, frame_seq: index + 1 })
      send(point)
      const displayed = state().trackDisplay
      assert.ok(displayed, name + '缺少显示点')
      causalPoints.push({ ...raw, time: capturedAt })
      const recent = causalPoints.filter(p => capturedAt - p.time <= .24)
      const envelope = ['x', 'y'].every(axis => displayed[axis] >= Math.min(...recent.map(p => p[axis])) - 1e-8 &&
        displayed[axis] <= Math.max(...recent.map(p => p[axis])) + 1e-8)
      rows.push({ truth, raw, display: { x: displayed.x, y: displayed.y }, envelope,
        rawUnchanged: state().snapshot.input_track_pose.x === raw.x && state().snapshot.input_track_pose.y === raw.y })
    }
    const error = (p, truth) => Math.hypot(p.x - truth.x, p.y - truth.y)
    const errors = kind => rows.map(row => error(row[kind], row.truth))
    const deltas = kind => rows.slice(1).map((row, index) => error(
      { x: row[kind].x - rows[index][kind].x, y: row[kind].y - rows[index][kind].y },
      { x: row.truth.x - rows[index].truth.x, y: row.truth.y - rows[index].truth.y }))
    const lag = rows.slice(1).map((row, index) => {
      const dx = row.truth.x - rows[index].truth.x, dy = row.truth.y - rows[index].truth.y, travel = Math.hypot(dx, dy)
      return travel <= 1e-8 ? 0 : Math.max(0, ((row.raw.x - row.display.x) * dx + (row.raw.y - row.display.y) * dy) / travel)
    })
    const corner = rows.slice(28, 33).map(row => error(row.display, row.truth))
    const summary = { scenario: name, samples: rows.length, interval_ms: [Math.min(...intervals), Math.max(...intervals)],
      raw_truth_rmse_world: rms(errors('raw')), display_truth_rmse_world: rms(errors('display')),
      raw_delta_rmse_world: rms(deltas('raw')), display_delta_rmse_world: rms(deltas('display')),
      raw_peak_error_world: Math.max(...errors('raw')), display_peak_error_world: Math.max(...errors('display')),
      max_display_offset_world: Math.max(...rows.map(row => error(row.raw, row.display))), offset_limit_world: 1.2,
      mean_added_lag_world: lag.reduce((sum, value) => sum + value, 0) / lag.length, max_added_lag_world: Math.max(...lag),
      corner_or_reverse_peak_error_world: name === 'turn' || name === 'reverse' ? Math.max(...corner) : null,
      spike_next_frame_error_world: name === 'spike' ? error(rows[31].display, rows[31].truth) : null,
      spike_third_frame_error_world: name === 'spike' ? error(rows[33].display, rows[33].truth) : null,
      causal_envelope_violations: rows.filter(row => !row.envelope).length, raw_unchanged: rows.every(row => row.rawUnchanged) }
    check(summary.max_display_offset_world <= 1.2 + 1e-8 && summary.causal_envelope_violations === 0 && summary.raw_unchanged, name + '限幅/因果/raw隔离')
    metrics.push(summary)
  }
  const evidenceIndex = process.argv.indexOf('--evidence-dir')
  if (evidenceIndex >= 0) {
    const directory = resolve(process.argv[evidenceIndex + 1])
    await mkdir(directory, { recursive: true })
    await writeFile(resolve(directory, 'metrics.json'), JSON.stringify({ contract: 'v25-display-metrics',
      synthetic: true, source: 'actual-zustand-store', clock: 'deterministic-offline', window_ms: 240, max_samples: 4,
      weight_time_constant_ms: 80, uncertainty_world: 2, metrics }, null, 2) + '\n')
  }
  console.log('v25 合成显示指标：' + JSON.stringify(metrics))
  console.log(`v25 显示 store：${assertions} 项通过`)
} finally {
  Date.now = native.now
  globalThis.setTimeout = native.setTimeout
  globalThis.clearTimeout = native.clearTimeout
  state().setConnected(false)
}

if (process.argv.includes('--serve')) {
  const { build } = await import('vite')
  const { createServer } = await import('node:http')
  const { default: react } = await import('@vitejs/plugin-react')
  const { default: tailwindcss } = await import('@tailwindcss/vite')
  const bundle = await build({ root, configFile: false, resolve: { alias: { '@': resolve(root, 'src') } },
    plugins: [react(), tailwindcss()], define: { 'import.meta.env.DEV': 'true' },
    build: { write: false, minify: false, cssCodeSplit: false, rollupOptions: {
      input: resolve(root, 'scripts/player-display-fixture.jsx'),
      output: { inlineDynamicImports: true, entryFileNames: 'fixture.js', assetFileNames: '[name][extname]' },
    } } })
  const assets = new Map(bundle.output.map(item => [item.fileName, item.type === 'chunk' ? item.code : item.source]))
  const styles = [...assets.keys()].filter(name => name.endsWith('.css')).map(name => `<link rel="stylesheet" href="/${name}">`).join('')
  let snapshot = { ...base, running: false, enabled: false, info: {}, elapsed: 0 }
  const sockets = new Set()
  // 仅向浏览器发布测试快照；无引擎、输入或用户数据消费者，不新增依赖。
  const publish = (socket) => {
    const body = Buffer.from(JSON.stringify({ type: 'state', data: snapshot }))
    const header = body.length < 126 ? Buffer.from([0x81, body.length]) : Buffer.from([0x81, 126, body.length >> 8, body.length & 255])
    socket.write(Buffer.concat([header, body]))
  }
  const server = createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1:41877')
    res.setHeader('Cache-Control', 'no-store')
    if (req.method === 'GET' && url.pathname === '/') {
      res.setHeader('Content-Type', 'text/html; charset=utf-8')
      res.end(`<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>v25 玩家显示动态回归</title>${styles}</head><body><h1>v25 玩家显示动态回归</h1><output id="result" role="status">准备中</output><div id="root"></div><script>addEventListener('error',e=>document.getElementById('result').textContent='加载错误：'+e.message);addEventListener('unhandledrejection',e=>document.getElementById('result').textContent='加载错误：'+e.reason);</script><script type="module" src="/fixture.js"></script></body></html>`)
      return
    }
    const asset = assets.get(url.pathname.slice(1))
    if (req.method === 'GET' && asset) {
      res.setHeader('Content-Type', url.pathname.endsWith('.css') ? 'text/css' : 'text/javascript')
      res.end(asset); return
    }
    if (req.method === 'GET' && url.pathname === '/fixture/wait' && req.headers['x-kibo-token'] === 'display-v25') {
      const milliseconds = Number(url.searchParams.get('ms'))
      if (!Number.isInteger(milliseconds) || milliseconds < 0 || milliseconds > 500) { res.statusCode = 400; res.end(); return }
      setTimeout(() => res.end('ok'), milliseconds); return
    }
    if (req.method === 'POST' && req.url === '/fixture/state' && req.headers['x-kibo-token'] === 'display-v25') {
      let text = ''
      req.on('data', data => { text += data; if (text.length > 16384) req.destroy() })
      req.on('end', () => {
        try {
          const update = JSON.parse(text)
          assert.equal(typeof update.running, 'boolean'); assert.equal(typeof update.info, 'object')
          snapshot = update
          for (const socket of sockets) publish(socket)
          res.setHeader('Content-Type', 'application/json'); res.end('{"ok":true}')
        } catch { res.statusCode = 400; res.end('无效的测试快照') }
      })
      return
    }
    res.statusCode = 404; res.end('隔离夹具没有产品接口')
  })
  server.on('upgrade', (req, socket) => {
    if (req.url !== '/api/ws?t=display-v25' || !req.headers['sec-websocket-key']) { socket.destroy(); return }
    const accept = createHash('sha1').update(req.headers['sec-websocket-key'] + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64')
    socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`)
    sockets.add(socket)
    socket.on('error', () => sockets.delete(socket)); socket.on('close', () => sockets.delete(socket))
    socket.on('data', data => { if ((data[0] & 15) === 8) { sockets.delete(socket); socket.end(Buffer.from([0x88, 0])) } })
    publish(socket)
  })
  server.listen(41877, '127.0.0.1', () => console.log('v25 动态夹具 http://127.0.0.1:41877/?t=display-v25'))
  const stop = () => { for (const socket of sockets) socket.destroy(); server.close(() => process.exit(0)) }
  process.once('SIGINT', stop); process.once('SIGTERM', stop)
}
