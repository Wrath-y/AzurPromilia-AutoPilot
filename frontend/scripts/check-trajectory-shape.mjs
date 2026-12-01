// 原生显示形状专项；历史JSON仅由-I离线投影提供，不读取旧run或启动后端。
import assert from 'node:assert/strict'
import { readFile, writeFile } from 'node:fs/promises'
import { pathToFileURL } from 'node:url'
import ts from 'typescript'
const url = source => `data:text/javascript;base64,${Buffer.from(source).toString('base64')}`
const transpile = source => ts.transpileModule(source, { compilerOptions: {
  module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022,
} }).outputText
const clock = url(transpile(await readFile(new URL('../src/lib/refresh-cycle.ts', import.meta.url), 'utf8')))
const load = source => import(url(transpile(source).replace(/['"]@\/lib\/refresh-cycle['"]/g, JSON.stringify(clock))))
const { trajectoryShape, trajectorySegments } = await load(await readFile(new URL('../src/features/map/data.ts', import.meta.url), 'utf8'))
const { mergeObservations } = await load(await readFile(new URL('../src/lib/observations.ts', import.meta.url), 'utf8'))
const p = (i, x, y, extras = {}) => ({ x, y, kind: 'input_track_fix', source: 'input_track_sift',
  run_id: 'r', map_id: 'm', route_id: 'route', phase: 'air', segment_id: 1, seq: i + 1,
  frame_seq: i + 1, capture_timestamp: 100 + i * .025, uncertainty_world: 5, ...extras })
const xy = paths => paths.map(path => path.map(p => [p.x, p.y]))
const time = p => p.display_timestamp ?? p.capture_timestamp
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y)
const measure = (paths, units = 3.2768) => {
  let length = 0
  const heights = []
  for (const path of paths) {
    for (let i = 1; i < path.length; i++) length += dist(path[i], path[i - 1])
    for (let i = 1; i + 1 < path.length; i++) {
      const a = path[i - 1], b = path[i], c = path[i + 1], den = dist(a, c)
      if (den > 1e-9) heights.push(Math.abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)) / den)
    }
  }
  heights.sort((a, b) => a - b)
  return { points: paths.flat().length, paths: paths.length, length,
    rms: Math.sqrt(heights.reduce((s, x) => s + x * x, 0) / heights.length),
    p95: heights[Math.floor((heights.length - 1) * .95)], max: heights.at(-1),
    over1m: heights.filter(x => x > units).length, over2m: heights.filter(x => x > 2 * units).length }
}
const tests = []
function check(name, run) { run(); tests.push(name) }
function prefixChecks(raw) {
  const before = JSON.stringify(raw)
  let previous = []
  let maxTail = 0, maxRewriteAge = 0
  for (let end = 1; end <= raw.length; end++) {
    const prefix = raw.slice(0, end), latest = prefix.at(-1).capture_timestamp
    const paths = trajectoryShape(prefix), flat = paths.flat()
    assert(flat.every(point => Number.isFinite(point.x) && Number.isFinite(point.y) && time(point) <= latest + 1e-7), '非法坐标/未来显示时刻')
    assert.deepEqual(trajectoryShape(structuredClone(prefix)), paths, '独立前缀不一致')
    const native = flat.filter(point => point.kind === 'input_track_fix')
    if (native.length && latest - raw[0].capture_timestamp > .3) {
      const tail = latest - time(native.at(-1)); maxTail = Math.max(maxTail, tail)
      assert(tail <= .3500001, '短尾超过350ms: ' + tail)
    }
    const byTime = new Map(flat.map(point => [time(point).toFixed(8), point]))
    for (const old of previous) {
      if (old.display_timestamp === undefined) continue // 单帧仅临时独立点，尚不是成熟显示节点。
      const replacement = byTime.get(time(old).toFixed(8))
      if (!replacement || old.x !== replacement.x || old.y !== replacement.y) {
        const age = latest - time(old)
        maxRewriteAge = Math.max(maxRewriteAge, age)
        assert(age <= .3500001, '历史形状在有界尾外改写: ' + age)
      }
    }
    previous = flat
  }
  assert.equal(JSON.stringify(raw), before, 'source被修改')
  return { prefixes: raw.length, maxTail, maxRewriteAge }
}
const zig = Array.from({ length: 100 }, (_, i) => p(i, i * .8, i % 2 ? 7 : -7))
check('双簇去齿且每显示节点偏移不超过7', () => {
  const raw = JSON.stringify(zig), shape = trajectoryShape(zig), source = new Map(zig.map(p => [p.seq, p]))
  assert(shape.flat().length < zig.length / 2)
  assert(measure(shape).max < 3.2768, '双簇仍有米级横齿')
  for (const point of shape.flat()) assert(dist(point, source.get(point.seq)) <= 7.000001)
  assert.equal(JSON.stringify(zig), raw)
})
let prefixEvidence
check('不读未来/真实短尾/前缀独立重建', () => { prefixEvidence = prefixChecks(zig) })
for (const mode of ['corner', 'reverse', 'cusp']) check('真实' + mode, () => {
  const raw = Array.from({ length: 65 }, (_, i) => {
    const t = (i - 24) * .025
    return p(i, t <= 0 ? 40 * t : mode === 'corner' ? 0 : -40 * t,
      t <= 0 || mode === 'reverse' ? 0 : mode === 'corner' ? 40 * t : 10 * t,
      { uncertainty_world: .5 })
  })
  const shape = trajectoryShape(raw)
  prefixChecks(raw)
  assert(shape.flat().some(point => point.seq === 25 && point.x === 0 && point.y === 0), '真尖点消失')
  assert(shape.flat().filter(point => time(point) < raw[24].capture_timestamp).every(point => Math.abs(point.y) < 1e-6), '跨尖点切角')
})
check('悬停不移位', () => {
  const raw = Array.from({ length: 40 }, (_, i) => p(i, 12, 8, { holding: false, speed_world: 0 }))
  assert(trajectoryShape(raw).flat().every(point => point.x === 12 && point.y === 8))
})
check('单帧离群不生成长刺', () => {
  const raw = Array.from({ length: 80 }, (_, i) => p(i, i * .4, i === 40 ? 100 : 0))
  assert(trajectoryShape(raw).flat().every(point => Math.abs(point.y) < 1e-7))
})
check('启动未成熟多簇点也保7单位偏移', () => {
  const raw = [[0, 0], [0, 15], [15, 0]].map(([x, y], i) => p(i, x, y))
  const source = new Map(raw.map(point => [point.seq, point]))
  for (const point of trajectoryShape(raw).flat()) assert(dist(point, source.get(point.seq)) <= 7.000001)
})
check('两个远隔点无NaN且不强接末raw', () => {
  const shape = trajectoryShape([p(0, 0, 0, { uncertainty_world: 1 }), p(1, 0, 100, { uncertainty_world: 1 })])
  assert(shape.flat().every(point => [point.x, point.y].every(Number.isFinite)))
  assert(shape.every(path => path.length === 1))
})
check('不规则采样仍有限尾', () => {
  let t = 100
  const raw = Array.from({ length: 70 }, (_, i) => { t += [.016, .031, .08, .15, .022][i % 5]; return p(i, (t - 100) * 20, i % 2 ? 3 : -3, { capture_timestamp: t }) })
  prefixChecks(raw)
})
check('稀疏但未到缺口门的采样不制造大滞后', () => {
  const raw = Array.from({ length: 8 }, (_, i) => p(i, i * 8, 0, { capture_timestamp: 100 + i * .4 }))
  prefixChecks(raw)
})
check('phase/source/identity/action/时间/序号/空值缺口', () => {
  const base = Array.from({ length: 20 }, (_, i) => p(i, i, 0))
  for (const extras of [{ phase: 'ground' }, { source: 'another' }, { run_id: 'next' }, { map_id: 'next' },
    { route_id: 'next' }, { pause_epoch: 1 }, { anchor_epoch: 1 }, { resume_epoch: 1 }, { segment_id: 2 },
    { action_epoch: 1 }, { capture_clock: 'other' }, { frame_seq: 50 }, { seq: 50 },
    { capture_timestamp: base[9].capture_timestamp + .45 }]) {
    const raw = base.map((point, i) => i >= 10 ? { ...point, ...extras } : point)
    const segments = trajectorySegments(raw)
    assert(segments.length >= 2, JSON.stringify(extras))
    assert(trajectoryShape(raw).every(path => path.every(point => point.seq <= 10) || path.every(point => point.seq > 10)), '跨缺口')
  }
  assert.equal(trajectorySegments([base[0], null, base[2]]).length, 2)
  assert.equal(trajectorySegments([base[0], { ...base[1], x: NaN }, base[2]]).length, 2)
  assert.equal(trajectorySegments([base[0], base[1], { ...base[2], break_before: true }]).length, 2)
  assert.equal(trajectorySegments(base).length, 1, '缺action旧历史被虚造断段')
})
let actual
if (process.argv[2]) {
  actual = JSON.parse(await readFile(pathToFileURL(process.argv[2]), 'utf8'))
  assert.equal(actual.run_id, '6e5102c01d344f9781b4852ed841011a')
  check('唯一实测run不改raw/节点数与线改善', () => {
    const before = JSON.stringify(actual.projected), shape = trajectoryShape(actual.projected)
    assert.equal(JSON.stringify(actual.projected), before)
    const native = shape.flat().filter(point => point.kind === 'input_track_fix')
    assert(native.length < 300)
    const metrics = measure(shape)
    assert(metrics.over1m <= 10, '真实run仍有过多米级横齿')
    assert(metrics.p95 < 3.2768, '真实run95分位横齿超过1米')
  })
  let prefix
  check('唯一run每原生前缀短尾/有界改写', () => { prefix = prefixChecks(actual.projected.slice(1)) })
  const shape = trajectoryShape(actual.projected)
  check('512/25/750ms页面合并和全量相同', () => {
    for (const pages of [actual.bulk_pages, actual.small_pages, actual.prefix_pages]) {
      let view
      for (const page of pages) view = mergeObservations(view, page, 0)
      assert.deepEqual(xy(trajectoryShape(view.points)), xy(shape))
    }
  })
  const result = { run: actual.run_id, raw: measure(trajectorySegments(actual.projected)), display: measure(shape), prefix,
    action_metadata_present: actual.projected.some(point => 'action_epoch' in point), tests, shape }
  if (process.argv[3]) await writeFile(process.argv[3], JSON.stringify(result, null, 2))
  console.log(JSON.stringify({ ...result, shape: undefined }, null, 2))
}
console.log(JSON.stringify({ passed: tests.length, tests, synthetic_prefix: prefixEvidence }))
