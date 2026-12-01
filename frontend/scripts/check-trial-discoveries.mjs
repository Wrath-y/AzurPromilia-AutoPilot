import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import vm from 'node:vm'
import ts from 'typescript'

// 装载实际模块，仅替换React/网络边界；不运行浏览器、构建或后端服务。
async function load(file, modules = {}, globals = {}) {
  const source = await readFile(new URL(file, import.meta.url), 'utf8')
  const output = ts.transpileModule(source, {
    fileName: file,
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
  }).outputText
  const exports = {}
  vm.runInNewContext(output, {
    exports, ...globals,
    require(name) {
      assert.ok(Object.hasOwn(modules, name), `未替换依赖：${name}`)
      return modules[name]
    },
  })
  return exports
}
const plain = (value) => JSON.parse(JSON.stringify(value))
const jsx = (type, props) => ({ type, props: props ?? {} })
const jsxModule = { jsx, jsxs: jsx, Fragment: 'fragment' }
const nodes = (node) => !node || typeof node !== 'object' ? [] : Array.isArray(node)
  ? node.flatMap(nodes) : [node, ...nodes(node.props?.children)]
const text = (node) => node == null || typeof node === 'boolean' ? '' : Array.isArray(node)
  ? node.map(text).join('') : typeof node === 'object' ? text(node.props?.children) : String(node)

const calls = []
let fetchedBlob = new Blob(['synthetic'], { type: 'image/png' })
const { api } = await load('../src/lib/api.ts', {}, {
  URL, Blob,
  window: { location: { href: 'http://127.0.0.1/?t=test-token' }, history: { replaceState() {} } },
  sessionStorage: { setItem() {}, getItem: () => null },
  fetch: async (path, init) => {
    calls.push({ path, init })
    return { ok: true, status: 200, blob: async () => fetchedBlob, json: async () => ({ data: { runs: [] } }) }
  },
})
const abort = new AbortController()
await api.discoveryImage('island', 'run-a', 'trial', '0-digest', abort.signal)
assert.equal(calls[0].init.headers['X-Kibo-Token'], 'test-token')
assert.equal(calls[0].init.cache, 'no-store')
assert.equal(calls[0].init.signal, abort.signal)
assert.equal(calls[0].path, '/api/maps/island/discovery-images/run-a/trial/0-digest')
assert.ok(!calls[0].path.includes('test-token'))
fetchedBlob = new Blob(['<svg/>'], { type: 'image/svg+xml' })
await assert.rejects(api.discoveryImage('island', 'run-a', 'egg', '0-digest'), /格式或大小/)
await api.trialDiscoveries('island')
assert.equal(calls.at(-1).init.cache, 'no-store')
assert.equal(calls.at(-1).init.headers['X-Kibo-Token'], 'test-token')

const readiness = await load('../src/lib/map-readiness.ts')
let mapQuery = { data: [{ id: 'island', revision: 'one' }], isPending: false, error: null }
const queried = []
const hooks = await load('../src/lib/queries.ts', {
  '@tanstack/react-query': {
    useQuery: (options) => options.queryKey[0] === 'maps' ? mapQuery : options,
    useMutation: (options) => options, useQueryClient: () => ({}), useIsMutating: () => 0,
  },
  './api': { api: new Proxy({}, { get: (_, name) => (...args) => { queried.push([name, ...args]); return Promise.resolve({}) } }) },
  './map-readiness': readiness,
  './patrol-state': { isTaskActive: () => false },
  './live-state': { isLiveViewer: () => false, viewerRefreshInterval: () => false },
  './config-writes': { ConfigWriteQueue: class {} },
  '@/stores/engine': { useEngine: () => false }, '@/stores/ui': { useUi: {} }, '@/stores/routeDraft': { useRouteDraft: {} },
})
const closed = hooks.useTrialDiscoveries('island', false)
assert.equal(closed.enabled, false)
assert.throws(() => closed.queryFn(), /展开/)
const opened = hooks.useTrialDiscoveries('island', true)
assert.equal(opened.enabled, true)
assert.deepEqual(plain(opened.queryKey), ['trial-discoveries', 'island', 'one'])
assert.equal(opened.refetchInterval, false)
assert.equal(opened.refetchOnWindowFocus, false)
assert.equal(opened.refetchOnReconnect, false)
assert.equal(opened.staleTime, Infinity)
await opened.queryFn()
assert.equal(queried.length, 1)
const imageQuery = hooks.useDiscoveryImage('island', 'run-a', 'trial', '0-digest')
assert.equal(imageQuery.gcTime, 0)
await imageQuery.queryFn({ signal: abort.signal })
assert.equal(queried[1][5], abort.signal)
assert.equal(hooks.useDiscoveryImage('island', 'run-a', 'trial', null).enabled, false)
mapQuery = { data: [], isPending: false, error: null }
assert.equal(hooks.useTrialDiscoveries('island', true).enabled, false)
assert.throws(() => hooks.useTrialDiscoveries('island', true).queryFn())
assert.equal(hooks.useDiscoveryImage('island', 'run-a', 'trial', '0-digest').enabled, false)

function renderer() {
  let states = [], effects = [], stateIndex = 0, effectIndex = 0, queue = []
  const react = {
    useState(initial) {
      const index = stateIndex++
      if (!(index in states)) states[index] = initial
      return [states[index], (value) => { states[index] = value }]
    },
    useEffect(fn, deps) {
      const index = effectIndex++
      const old = effects[index]
      if (!old || deps.some((value, i) => value !== old.deps[i])) queue.push(() => {
        old?.cleanup?.()
        effects[index] = { deps, cleanup: fn() }
      })
    },
  }
  return {
    react,
    render(fn, props) {
      stateIndex = effectIndex = 0
      const result = fn(props)
      queue.splice(0).forEach((run) => run())
      return result
    },
    reset() { effects.forEach((effect) => effect.cleanup?.()); effects = []; states = [] },
  }
}
const r = renderer()
const evidence = await load('../src/features/discoveries/evidence.ts')
const track = {
  run_id: 'run-a', map_id: 'island', route_id: '202', epoch: 31, track_id: 1,
  confirmed_count: 1, observation_count: 2, position: null,
  observations: [
    { event_index: 101, frame_id: 'run:388', confirmed: true, score: .91, image: { status: 'missing', id: null } },
    { event_index: 100, frame_id: 'run:385', confirmed: false, score: .96, image: { status: 'available', id: '100-exact' } },
  ],
}
const run = { run_id: 'run-a', map_id: 'island', mode: 'shadow', tracks: [track], policy_version: 'egg-trial-v1' }
const gates = []
const visits = []
const { TrialDiscoverySection } = await load('../src/features/discoveries/TrialDiscoverySection.tsx', {
  react: r.react, 'react/jsx-runtime': jsxModule,
  '@/components/shell/Panel': { Section: 'Section' }, '@/components/ui/button': { Button: 'Button' },
  '@/components/ui/select': { Select: 'Select' }, './evidence': evidence, './EvidenceImage': { EvidenceImage: 'EvidenceImage' },
  '@/lib/queries': { useTrialDiscoveries: (mid, enabled) => {
    gates.push([mid, enabled])
    return { data: { runs: [run] }, isPending: false, refetch() {} }
  } },
})
const props = { mid: 'island', runs: [{ id: 'run-a' }], onVisit: (id) => visits.push(id) }
let tree = r.render(TrialDiscoverySection, props)
assert.equal(gates.at(-1)[1], false)
assert.ok(!text(tree).includes('轨迹'))
nodes(tree).find((node) => node.type === 'details').props.onToggle({ currentTarget: { open: true } })
tree = r.render(TrialDiscoverySection, props)
assert.equal(gates.at(-1)[1], true)
assert.ok(text(tree).includes('未经人工确认'))
assert.ok(text(tree).includes('分数未校准'))
assert.ok(text(tree).includes('策略 egg-trial-v1'))
const jump = nodes(tree).find((node) => node.type === 'Button' && text(node) === '查看会话记录')
assert.equal(jump.props.disabled, false)
jump.props.onClick()
assert.deepEqual(visits, ['run-a'])
const unavailableJump = nodes(r.render(TrialDiscoverySection, { ...props, runs: [{ id: 'other' }] }))
  .find((node) => node.type === 'Button' && text(node) === '查看会话记录')
assert.equal(unavailableJump.props.disabled, true)
const trackRow = nodes(tree).find((node) => typeof node.type === 'function')
r.reset()
let row = r.render(trackRow.type, trackRow.props)
assert.ok(!nodes(row).some((node) => node.type === 'EvidenceImage'))
row.props.onToggle({ currentTarget: { open: true } })
row = r.render(trackRow.type, trackRow.props)
const detail = nodes(row).find((node) => typeof node.type === 'function')
r.reset()
let detailTree = r.render(detail.type, detail.props)
assert.equal(nodes(detailTree).find((node) => node.type === 'EvidenceImage').props.image.id, null)
nodes(detailTree).find((node) => node.type === 'Select').props.onValueChange('100')
detailTree = r.render(detail.type, detail.props)
assert.equal(nodes(detailTree).find((node) => node.type === 'EvidenceImage').props.image.id, '100-exact')
r.reset()

let blob = new Blob(['first'], { type: 'image/png' })
const urls = [], revoked = []
const { EvidenceImage } = await load('../src/features/discoveries/EvidenceImage.tsx', {
  react: r.react, 'react/jsx-runtime': jsxModule,
  '@/lib/queries': { useDiscoveryImage: () => ({ data: blob, error: null }) },
}, { URL: {
  createObjectURL(value) { const url = `blob:${urls.length}`; urls.push([url, value]); return url },
  revokeObjectURL(url) { revoked.push(url) },
} })
const imageProps = { mid: 'island', runId: 'run-a', kind: 'trial', image: { status: 'available', id: 'first' }, caption: '同帧' }
r.render(EvidenceImage, imageProps)
let imageTree = r.render(EvidenceImage, imageProps)
assert.equal(nodes(imageTree).find((node) => node.type === 'img').props.src, 'blob:0')
blob = new Blob(['second'], { type: 'image/png' })
const nextProps = { ...imageProps, image: { status: 'available', id: 'second' } }
imageTree = r.render(EvidenceImage, nextProps)
assert.ok(!nodes(imageTree).some((node) => node.type === 'img'), '换帧不能暂借旧图')
assert.deepEqual(revoked, ['blob:0'])
imageTree = r.render(EvidenceImage, nextProps)
assert.equal(nodes(imageTree).find((node) => node.type === 'img').props.src, 'blob:1')
nodes(imageTree).find((node) => node.type === 'img').props.onError()
assert.ok(text(r.render(EvidenceImage, nextProps)).includes('无法读取'))
r.reset()
assert.deepEqual(revoked, ['blob:0', 'blob:1'])
assert.ok(text(r.render(EvidenceImage, { ...imageProps, image: { status: 'missing', id: null } })).includes('未保存图片'))
r.reset()

const panel = await readFile(new URL('../src/features/discoveries/DiscoveriesPanel.tsx', import.meta.url), 'utf8')
assert.ok(panel.includes('未定位感知批次 ·'))
assert.ok(panel.includes('<TrialDiscoverySection key={mid}'))
assert.ok(!panel.slice(panel.indexOf('const entries'), panel.indexOf('const excluded')).includes('trial'))
console.log('试验发现：查询门控、令牌图片、来源跳转、独立区与objectURL清理断言通过')
