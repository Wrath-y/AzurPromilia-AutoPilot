// 真实1730点增量专项；只读明确给定的离线投影，不扫描其他run。
import assert from 'node:assert/strict'
import { readFile, writeFile } from 'node:fs/promises'
import { pathToFileURL } from 'node:url'
import ts from 'typescript'
const url = text => `data:text/javascript;base64,${Buffer.from(text).toString('base64')}`
const tx = text => ts.transpileModule(text, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText
const clock = url(tx(await readFile(new URL('../src/lib/refresh-cycle.ts', import.meta.url), 'utf8')))
const { trajectoryShape, trajectorySegments } = await import(url(tx(await readFile(new URL('../src/features/map/data.ts', import.meta.url), 'utf8'))
  .replace(/['"]@\/lib\/refresh-cycle['"]/g, JSON.stringify(clock))))
const { mergeObservations, readObservationWindow } = await import(url(tx(await readFile(new URL('../src/lib/observations.ts', import.meta.url), 'utf8'))))
const source = JSON.parse(await readFile(pathToFileURL(process.argv[2]), 'utf8'))
assert.equal(source.run_id, 'b79f4e1ecd7a43fda1a032cddfc7da86')
assert.equal(source.projected.length, 1730)
const before = JSON.stringify(source), tests = []
const check = async (name, fn) => { await fn(); tests.push(name) }
const xy = paths => paths.map(path => path.map(p => [p.x, p.y]))
const time = p => p.display_timestamp ?? p.capture_timestamp
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y)
const metrics = paths => {
  const heights = paths.flatMap(path => path.slice(1, -1).flatMap((b, i) => {
    const a = path[i], c = path[i + 2], length = dist(a, c)
    return length > 1e-8 ? [Math.abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)) / length] : []
  })).sort((a, b) => a - b)
  return { paths: paths.length, lines: paths.filter(p => p.length > 1).length, singletons: paths.filter(p => p.length === 1).length,
    nodes: paths.flat().length, length: paths.reduce((sum, path) => sum + path.slice(1).reduce((n, p, i) => n + dist(p, path[i]), 0), 0),
    over1m: heights.filter(v => v > source.units_per_meter).length, max_tooth: heights.at(-1), p95_tooth: heights[Math.floor(heights.length * .95)] }
}
const p = (index, extra = {}) => ({ kind: 'input_track_fix', source: 'input_track_sift', run_id: 'synthetic', map_id: 'm', route_id: 'route',
  seq: index + 1, frame_seq: index + 1, x: index * .8, y: 0, capture_timestamp: 100 + index * .025, uncertainty_world: 5, segment_id: 1,
  phase: 'air', capture_clock: 'perf_counter', frame_clock: 'perf_counter', action_epoch: 0, ...extra })
const delta = (points, extra = {}) => ({ contract: 'patrol-observation-v1', projection_version: 'trajectory-shape-v1', stream_id: 's',
  run_id: 'synthetic', map_id: 'm', state: 'running', points, reset: false, first_seq: 1, last_seq: points.at(-1)?.seq ?? 0,
  next_seq: points.at(-1)?.seq ?? 0, more: false, truncated: false, truncated_before_seq: 0, discontinuity: null, poll_after_ms: 750,
  sweep: { radius_units: 147, mode: 'observation', actual_coverage_eligible: false, daily_visits_eligible: false, note: '示意' }, ...extra })
const shape = trajectoryShape(source.projected)
await check('真实1730点仅TP独立，1729原生点投影一条线', () => {
  assert.equal(trajectorySegments(source.projected).length, 2)
  assert.equal(shape.length, 2)
  assert.equal(shape.filter(path => path.length === 1 && path[0].kind === 'verified').length, 1)
  assert.equal(shape.filter(path => path.length > 1 && path[0].kind === 'input_track_fix').length, 1)
  const originals = new Map(source.raw.map(p => [p.seq, p]))
  for (const point of shape.flat()) assert(dist(point, originals.get(point.seq)) <= 7.000001)
})
await check('512/25/750ms不等采样增量和全量形状一致', () => {
  for (const pages of [source.bulk_pages, source.small_pages, source.prefix_pages]) {
    let view
    for (const page of pages) view = mergeObservations(view, page, 0)
    assert.equal(view.points.length, 1730)
    assert.deepEqual(xy(trajectoryShape(view.points)), xy(shape))
  }
})
let prefixEvidence
await check('真实每个前缀不读未来、短尾有界且成熟形状不重写', () => {
  let previous = [], maxTail = 0, maxRewriteAge = 0
  const native = source.projected.slice(1)
  for (let end = 1; end <= native.length; end++) {
    const raw = native.slice(0, end), latest = raw.at(-1).capture_timestamp, shown = trajectoryShape(raw).flat()
    assert(shown.every(point => Number.isFinite(point.x) && Number.isFinite(point.y) && time(point) <= latest + 1e-7))
    const tail = latest - time(shown.at(-1))
    maxTail = Math.max(maxTail, tail)
    assert(tail < .450001, '尾部超过源短缺口门 ' + tail)
    const key = point => `${point.action_epoch}:${time(point).toFixed(7)}`
    const byTime = new Map(shown.map(point => [key(point), point]))
    for (const old of previous) {
      const next = byTime.get(key(old))
      if (!next || next.x !== old.x || next.y !== old.y) {
        const age = latest - time(old)
        maxRewriteAge = Math.max(maxRewriteAge, age)
        assert(age <= .450001, '成熟历史被新前缀重写 ' + age)
      }
    }
    previous = shown
  }
  prefixEvidence = { prefixes: native.length, max_tail_ms: maxTail * 1000, max_rewrite_age_ms: maxRewriteAge * 1000 }
})
await check('按键换代只连接显示，各自支持窗保持原方向', () => {
  const raw = Array.from({ length: 80 }, (_, i) => p(i, { action_epoch: i < 40 ? 0 : 1,
    x: i < 40 ? i * .8 : 31.2, y: i < 40 ? 0 : (i - 39) * .8, uncertainty_world: .5 }))
  const paths = trajectoryShape(raw)
  assert.equal(paths.length, 1)
  assert(paths.flat().filter(p => p.action_epoch === 0).every(p => Math.abs(p.y) < 1e-8), '跨动作切角')
  assert(paths.flat().filter(p => p.action_epoch === 1).every(p => Math.abs(p.x - 31.2) < 1e-8), '跨动作拟合')
})
await check('短跳帧可连接；停止悬停不生成位移', () => {
  const raw = Array.from({ length: 50 }, (_, i) => p(i, { frame_seq: i + 1 + (i >= 25 ? 4 : 0), action_epoch: Math.floor(i / 10), x: 7, y: 9 }))
  assert.equal(trajectorySegments(raw).length, 1)
  assert.equal(trajectoryShape(raw).length, 1)
  assert(trajectoryShape(raw).flat().every(p => p.x === 7 && p.y === 9))
})
await check('真实长缺口/暂停/TP/身份/倒序/漏页/显式断口不相连', () => {
  const raw = Array.from({ length: 80 }, (_, i) => p(i))
  for (const extra of [{ capture_timestamp: 102 }, { phase: 'ground' }, { run_id: 'other' }, { map_id: 'other' },
    { route_id: 'other' }, { source: 'other' }, { pause_epoch: 1 }, { anchor_epoch: 1 }, { resume_epoch: 1 },
    { segment_id: 2 }, { capture_clock: 'other' }, { frame_clock: 'other' }, { frame_seq: 1 }, { seq: 200 }, { break_before: true }]) {
    const rows = raw.map((point, i) => i >= 40 ? { ...point, ...extra } : point)
    assert(trajectoryShape(rows).every(path => path.every(p => p.seq <= 40) || path.every(p => p.seq > 40)), JSON.stringify(extra))
  }
  assert.equal(trajectorySegments([raw[0], null, raw[2]]).length, 2)
  assert(trajectoryShape([raw[0], { ...raw[1], kind: 'verified' }, raw[2]]).every(p => p.length === 1))
  const unknown = raw.map((point, i) => ({ ...point, run_id: undefined, action_epoch: i < 40 ? 0 : 1 }))
  assert.equal(trajectorySegments(unknown).length, 2, '缺身份被当作同源短缺口')
})
await check('空轮询和停止状态只换元数据，不更换点数组', () => {
  const view = mergeObservations(undefined, delta([p(0), p(1)], { reset: true }))
  for (const state of ['running', 'paused', 'stopped', 'finalized']) {
    const next = mergeObservations(view, delta([], { state, next_seq: 2, last_seq: 2 }))
    assert.equal(next.points, view.points)
    assert.equal(next.state, state)
  }
})
await check('同run reset四页原子返回1730点，无512点中间快照', async () => {
  let previous
  for (const page of source.bulk_pages) previous = mergeObservations(previous, page, 0)
  const pages = source.bulk_pages.map((page, i) => ({ ...page, stream_id: 'replacement', reset: i === 0, state: 'finalized' }))
  let calls = 0
  const result = await readObservationWindow(previous, async (stream, after) => {
    assert.equal(previous.points.length, 1730)
    const page = pages[calls++]
    if (calls > 1) { assert.equal(stream, 'replacement'); assert.equal(after, pages[calls - 2].next_seq) }
    return page
  }, new AbortController().signal)
  assert.equal(calls, 4)
  assert.equal(result.points.length, 1730)
  assert.equal(result.state, 'finalized')
  assert.deepEqual(xy(trajectoryShape(result.points)), xy(shape))
})
await check('补页中断或换身份不混源，增长中的尾部留给下轮', async () => {
  const first = source.bulk_pages[0]
  const controller = new AbortController()
  let count = 0
  await assert.rejects(readObservationWindow(undefined, async () => {
    if (++count > 1) controller.abort()
    return first
  }, controller.signal))
  count = 0
  const swapped = source.bulk_pages.map((page, i) => ({ ...page, stream_id: 'new', reset: i === 0 }))
  const result = await readObservationWindow(undefined, async () => ++count === 1 ? first : swapped[count - 2], new AbortController().signal)
  assert.equal(result.points.length, 1730)
  assert.equal(result.stream_id, 'new')
  const growing = delta([p(0)], { reset: true, last_seq: 2, more: true })
  count = 0
  const prefix = await readObservationWindow(undefined, async () => ++count === 1 ? growing : delta([p(1)], { last_seq: 3, more: true }), new AbortController().signal)
  assert.equal(count, 2)
  assert.equal(prefix.next_seq, 2)
})
assert.equal(JSON.stringify(source), before, '只读源投影被修改')
const evidence = { run: source.run_id, source_sha256: source.summary_sha256, raw_points: 1730,
  display: metrics(shape), prefix: prefixEvidence, tests, passed: tests.length }
if (process.argv[3]) await writeFile(process.argv[3], JSON.stringify(evidence, null, 2))
console.log(JSON.stringify(evidence, null, 2))
