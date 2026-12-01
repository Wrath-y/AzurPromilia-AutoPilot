import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from '../frontend/node_modules/typescript/lib/typescript.js'
const asUrl = (text) => `data:text/javascript;base64,${Buffer.from(text).toString('base64')}`
const compile = (text) => ts.transpileModule(text, { compilerOptions: {
  module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX,
} }).outputText
const lib = async (name) => compile(await readFile(new URL(`../frontend/src/lib/${name}.ts`, import.meta.url), 'utf8'))
const replace = (text, mappings) => mappings.reduce((s, [from, to]) =>
  s.replaceAll(JSON.stringify(from), JSON.stringify(to)).replaceAll(`'${from}'`, JSON.stringify(to)), text)
const probe = globalThis.__resultProbe = {
  maps: { data: [{ id: 'alpha', name: '合成地图' }], isPending: false },
  snapshot: { enabled: false, running: false, paused: false },
  calls: [], invalidations: [],
}
probe.qc = { invalidateQueries: (options) => { probe.invalidations.push(options); return Promise.resolve() } }
const queries = await import(asUrl(replace(await lib('queries'), [
  ['@tanstack/react-query', asUrl(`export const useQuery=o=>o.queryKey[0]==='maps'?globalThis.__resultProbe.maps:o;
    export const useQueryClient=()=>globalThis.__resultProbe.qc;export const useIsMutating=()=>0;export const useMutation=o=>o;`)],
  ['./api', asUrl(`export const api={lastResult:mid=>{globalThis.__resultProbe.calls.push(mid);return {result:null}}}`)],
  ['./map-readiness', asUrl(await lib('map-readiness'))],
  ['./patrol-state', asUrl(await lib('patrol-state'))],
  ['./live-state', asUrl(await lib('live-state'))],
  ['./config-writes', asUrl(await lib('config-writes'))],
  ['@/stores/engine', asUrl(`export const useEngine=f=>f({snapshot:globalThis.__resultProbe.snapshot});`)],
  ['@/stores/ui', asUrl('export const useUi=()=>({});')],
  ['@/stores/routeDraft', asUrl('export const useRouteDraft=()=>({});')],
])))
let now = 1_000
const originalNow = Date.now
Date.now = () => now
try {
  let q = queries.useLastPatrolResult('alpha')
  assert.equal(q.refetchInterval(), false)
  assert.deepEqual(q.queryKey, ['last-result', 'alpha'])
  assert.deepEqual(await q.queryFn(), { result: null })
  queries.refreshLiveData(probe.qc)
  assert.equal(q.refetchInterval(), 750)
  assert.deepEqual(probe.invalidations[0].queryKey, ['last-result'])
  const predicate = probe.invalidations[1].predicate
  assert.equal(predicate({ queryKey: ['viewer', 'alpha', 'historic'] }), false)
  assert.equal(predicate({ queryKey: ['reports', 'alpha'] }), false)
  assert.equal(predicate({ queryKey: ['viewer', 'alpha', null] }), true)
  now += 21_000
  assert.equal(q.refetchInterval(), false)
  probe.snapshot = { enabled: true, running: false, paused: true }
  q = queries.useLastPatrolResult('alpha')
  assert.equal(q.refetchInterval(), 3000)
  probe.maps = { isPending: false, data: [] }
  q = queries.useLastPatrolResult('alpha')
  assert.equal(q.enabled, false)
  assert.equal(q.refetchInterval(), false)
  assert.throws(() => q.queryFn())
} finally { Date.now = originalNow }

// 编译真正结果组件，用轻量 JSX 边界检查长文本/Mock/可达性，不冒充浏览器布局验收。
probe.query = { data: { result: null }, isPending: false }
probe.health = { data: { simulate: true } }
probe.ui = { mapId: 'alpha', reducedMotion: false }
probe.ref = { current: null }
const scrollModule = asUrl(await lib('patrol-result-scroll'))
const { watchPatrolResultScroll } = await import(scrollModule)
const component = compile(await readFile(new URL('../frontend/src/features/patrol/LastResult.tsx', import.meta.url), 'utf8'))
const { LastResult } = await import(asUrl(replace(component, [
  ['react', asUrl(`export const useRef=()=>globalThis.__resultProbe.ref;
    export const useEffect=(effect,deps)=>{const p=globalThis.__resultProbe;
      if(!p.deps||deps.some((value,index)=>!Object.is(value,p.deps[index]))) {
        p.effect=effect;p.deps=deps;
      }};`)],
  ['@/lib/patrol-result-scroll', scrollModule],
  ['react/jsx-runtime', asUrl('export const jsx=(type,props)=>({type,props});export const jsxs=jsx;')],
  ['@/components/ui/tooltip', asUrl('export const Tip=()=>{}')],
  ['@/lib/queries', asUrl('export const useLastPatrolResult=()=>globalThis.__resultProbe.query;export const useHealth=()=>globalThis.__resultProbe.health;')],
  ['@/stores/ui', asUrl('export const useUi=f=>f(globalThis.__resultProbe.ui)')],
])))
let tree = LastResult()
assert.match(tree.props.children.props.children, /演示控制不生成巡航结果/)
const longReason = '合成长失败原因'.repeat(500)
for (const outcome of ['success', 'failure', 'stopped', 'bounded', 'unknown']) {
  probe.query.data.result = { outcome, reason: longReason, map_name: '合成地图', route_ids: ['201', '206'],
    run_id: 'synthetic', elapsed_seconds: 42, finished_at: '2026-11-04T12:00:00+00:00' }
  tree = LastResult()
  const row = tree.props.children
  assert.equal(row.props.tabIndex, 0)
  assert.equal(row.props.role, 'region')
  const area = { clientWidth: 350, scrollWidth: 4200, scrollLeft: 0 }
  let prevented = 0
  const key = (value) => row.props.onKeyDown({ key: value, currentTarget: area, preventDefault: () => prevented++ })
  key('ArrowRight')
  assert.ok(Math.abs(area.scrollLeft - 245) < 1e-8)
  key('ArrowLeft')
  assert.equal(area.scrollLeft, 0)
  key('End')
  assert.equal(area.scrollLeft, 4200)
  key('Home')
  assert.equal(area.scrollLeft, 0)
  key('Enter')
  assert.equal(prevented, 4)
  assert.match(row.props.className, /overflow-x-auto/)
  assert.match(row.props.className, /whitespace-nowrap/)
  assert.match(row.props.className, /min-w-0/)
  assert.match(row.props.className, /patrol-result-scroll/)
  const expected = {
    success: ['成功', 'text-primary'], failure: ['失败', 'text-destructive'],
    stopped: ['停止', 'text-muted-foreground'], bounded: ['受限结束（未完成）', 'text-warning'],
    unknown: ['未确认', 'text-warning'],
  }[outcome]
  assert.ok(row.props.children.includes(`上一轮已结束 · ${expected[0]} · 合成地图 · 航线 201、206`))
  assert.ok(row.props.className.includes(expected[1]))
  assert.match(row.props.children, /用时 42秒 · 结束 .+ · 历史报告（当前演示） · 运行 synthetic$/)
  assert.ok(tree.props.content.includes(longReason))
  assert.ok(row.props.children.includes(longReason))
  assert.match(row.props.children, /历史报告（当前演示）/)
  if (outcome !== 'success') assert.doesNotMatch(row.props.className, /text-primary/)
}
// 仅替换 DOM 尺寸/事件与帧时钟；执行真实 helper 和组件 effect，不模拟浏览器排版。
function scrollFixture(contentWidth = 4200) {
  const signal = (values) => {
    const listeners = new Map()
    return { ...values, listeners,
      addEventListener: (name, fn) => { assert.ok(!listeners.has(name)); listeners.set(name, fn) },
      removeEventListener: (name, fn) => { assert.equal(listeners.get(name), fn); listeners.delete(name) },
      emit: (name) => listeners.get(name)?.(),
    }
  }
  const frames = new Map()
  let clock = 0, serial = 0, resize, disconnected = false
  const motion = signal({ matches: false })
  const doc = signal({ hidden: false, defaultView: {
    matchMedia: (query) => { assert.equal(query, '(prefers-reduced-motion: reduce)'); return motion },
    requestAnimationFrame: (fn) => { frames.set(++serial, fn); return serial },
    cancelAnimationFrame: (id) => frames.delete(id),
    ResizeObserver: class {
      constructor(callback) { resize = callback }
      observe(target) { assert.equal(target, area) }
      disconnect() { disconnected = true }
    },
  } })
  const area = signal({ clientWidth: 350, scrollWidth: contentWidth, scrollLeft: 0,
    ownerDocument: doc, hovered: false, focused: false,
    matches() { return this.hovered || this.focused },
  })
  return { area, doc, motion, frames, resize: () => resize(),
    frame(ms) { clock += ms; const pending = [...frames.values()]; frames.clear(); pending.forEach((fn) => fn(clock)) },
    cleaned() {
      assert.equal(frames.size, 0)
      assert.ok(disconnected)
      for (const target of [area, doc, motion]) assert.equal(target.listeners.size, 0)
    },
  }
}
{
  const f = scrollFixture(200)
  const dispose = watchPatrolResultScroll(f.area, false)
  f.frame(10_000)
  assert.equal(f.area.scrollLeft, 0)
  assert.equal(f.frames.size, 0)
  dispose(); f.cleaned()
}
{
  const f = scrollFixture(398) // 溢出48px，每程2秒；首尾都停1.5秒。
  const dispose = watchPatrolResultScroll(f.area, false)
  for (const [ms, expected] of [[0, 0], [1499, 0], [1, 0], [1000, 24], [1000, 48],
    [1499, 48], [1, 48], [1000, 24], [1000, 0], [1500, 0], [1000, 24]]) {
    f.frame(ms)
    assert.equal(f.area.scrollLeft, expected)
  }
  dispose(); f.cleaned()
}
for (const [owner, flag, pause, resume] of [
  ['area', 'hovered', 'mouseenter', 'mouseleave'], ['area', 'focused', 'focus', 'blur'],
  ['doc', 'hidden', 'visibilitychange', 'visibilitychange'], ['motion', 'matches', 'change', 'change'],
]) {
  const f = scrollFixture()
  const target = f[owner]
  target[flag] = true
  const dispose = watchPatrolResultScroll(f.area, false)
  assert.equal(f.frames.size, 0) // 初始已悬停/聚焦/隐藏/减少动画也不启动。
  target[flag] = false; target.emit(resume)
  f.frame(0); f.frame(2500)
  assert.equal(f.area.scrollLeft, 24)
  target[flag] = true; target.emit(pause)
  assert.equal(f.frames.size, 0)
  f.frame(10_000)
  assert.equal(f.area.scrollLeft, 24)
  target[flag] = false; target.emit(resume)
  f.frame(0); f.frame(1000)
  assert.equal(f.area.scrollLeft, 48) // 暂停时间不计入进度。
  dispose(); f.cleaned()
}
{
  const f = scrollFixture()
  // 某些宿主按整数存 scrollLeft，仍须累计每帧小数位移。
  let rounded = 0
  Object.defineProperty(f.area, 'scrollLeft', { get: () => rounded, set: (value) => { rounded = Math.round(value) } })
  const dispose = watchPatrolResultScroll(f.area, false)
  f.frame(0); f.frame(1500)
  for (let i = 0; i < 60; i++) f.frame(1000 / 60)
  assert.equal(rounded, 24)
  dispose(); f.cleaned()
}
{
  const f = scrollFixture()
  let cleanup
  probe.deps = null
  const render = () => {
    const rendered = LastResult()
    rendered.props.children.props.ref.current = f.area
    if (probe.effect) { cleanup?.(); cleanup = probe.effect(); probe.effect = null }
    return rendered.props.children
  }
  let row = render()
  f.frame(0); f.frame(2500)
  assert.equal(f.area.scrollLeft, 24)
  render()
  assert.equal(f.area.scrollLeft, 24) // 相同报告重渲染不重启。
  probe.query.data.result = { ...probe.query.data.result, reason: '新的失败原因' }
  row = render()
  assert.equal(f.area.scrollLeft, 0)
  f.frame(0); f.frame(2500)
  f.area.clientWidth = 400
  f.resize()
  assert.equal(f.area.scrollLeft, 0)
  f.frame(0); f.frame(1500)
  assert.equal(f.area.scrollLeft, 0)
  f.frame(1000)
  assert.equal(f.area.scrollLeft, 24)
  f.area.focused = true; f.area.emit('focus')
  f.area.hovered = true; f.area.emit('mouseenter')
  f.area.hovered = false; f.area.emit('mouseleave')
  assert.equal(f.frames.size, 0) // 离开鼠标但仍聚焦时继续暂停。
  const key = (value) => row.props.onKeyDown({ key: value, currentTarget: f.area, preventDefault() {} })
  key('Home'); key('ArrowRight')
  assert.equal(f.area.scrollLeft, 280)
  f.frame(10_000)
  assert.equal(f.area.scrollLeft, 280)
  f.area.focused = false; f.area.emit('blur')
  f.frame(0); f.frame(1000)
  assert.equal(f.area.scrollLeft, 304)
  probe.ui.reducedMotion = true
  row = render()
  assert.equal(f.frames.size, 0)
  key('ArrowRight'); f.frame(10_000)
  assert.equal(f.area.scrollLeft, 280) // 软件减少动画仍保留键盘。
  probe.ui.reducedMotion = false
  render()
  assert.equal(f.frames.size, 1)
  f.area.scrollWidth = 200; f.resize()
  assert.equal(f.area.scrollLeft, 0)
  assert.equal(f.frames.size, 0)
  f.area.scrollWidth = 4200; f.resize()
  const lateFrame = [...f.frames.values()][0]
  cleanup(); f.cleaned()
  lateFrame(100_000); f.resize(); f.frame(1000)
  assert.equal(f.area.scrollLeft, 0)
  f.cleaned()
}
const css = await readFile(new URL('../frontend/src/index.css', import.meta.url), 'utf8')
assert.match(css, /\.patrol-result-scroll\s*\{\s*scrollbar-width:\s*none;/)
assert.match(css, /\.patrol-result-scroll::-webkit-scrollbar\s*\{\s*display:\s*none;/)
const panel = await readFile(new URL('../frontend/src/features/patrol/PatrolPanel.tsx', import.meta.url), 'utf8')
assert.doesNotMatch(panel, /Section title="起飞前检查"/)
assert.match(panel, /<GateSummary \/>/)
assert.ok(panel.indexOf('<LastResult />') < panel.indexOf("mode.kind !== 'real'"))
delete globalThis.__resultProbe
console.log('巡航结果：query收尾/历史隔离、完整终态标签/颜色/tooltip/键盘、自动往返/暂停/减少动画/重置/清理与隐藏滚动条契约通过（非GUI布局验收）')
