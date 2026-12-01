import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { setImmediate } from 'node:timers/promises'
import vm from 'node:vm'
import { MutationObserver, QueryClient } from '@tanstack/react-query'
import ts from 'typescript'

// 实际 API 序列化、跟飞 mutation 与 TanStack 缓存；仅替换网络、确认和 UI store。不启动服务。
async function compile(file) {
  const fileName = `../src/lib/${file}.ts`
  return new vm.Script(ts.transpileModule(await readFile(new URL(fileName, import.meta.url), 'utf8'), {
    fileName, compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  }).outputText)
}
const [apiCode, queryCode, patrolCode] = await Promise.all(['api', 'queries', 'patrol-state'].map(compile))
function load(code, modules = {}, globals = {}) {
  const exports = {}
  code.runInNewContext({ exports, Error, URL, AbortController, AbortSignal, ...globals, require: name => {
    assert.ok(Object.hasOwn(modules, name), `意外依赖：${name}`)
    return modules[name]
  } })
  return exports
}
const patrol = load(patrolCode)
const mid = 'map with spaces', routeId = 'recorded-1'
const preflight = '/api/maps/map%20with%20spaces/routes/recorded-follow-preflight'
const start = '/api/engine/start'
const vertical = '/api/maps/map%20with%20spaces/routes/recorded-vertical-preview'
const receipt = { ok: true, mode: 'recorded_follow', map_id: mid, route_id: routeId,
  route_fingerprint: 'server-fingerprint', launch_token: 'single-use', expires_in_seconds: 10 }
const deferred = () => {
  let resolve
  const promise = new Promise(yes => { resolve = yes })
  return { resolve, promise }
}
function fixture({ edited = true, perceive = false, status = 200, preflightResult = receipt,
  startResult = { ok: true }, confirm = true, held = false, real = true, verticalResult } = {}) {
  const qc = new QueryClient({ defaultOptions: { mutations: { gcTime: Infinity } } })
  const route = { id: routeId, name: '录制路线', waypoints: [], input_track: {}, ...(edited ? { recorded_edit: { spans: [] } } : {}) }
  const config = { ready: true, map_id: mid, categories: [{ items: [
    { key: '巡航航线', value: [routeId] },
    { key: patrol.PATROL_SCHEME_KEY, value: patrol.PATROL_SCHEME_AA },
    ...(perceive ? [{ key: patrol.PERCEPTION_MODE_KEY, value: 'shadow' }, { key: patrol.PERCEPTION_MODEL_KEY, value: 'egg' }] : []),
  ] }] }
  qc.setQueryData(['config'], config)
  qc.setQueryData(['maps'], [{ id: mid, revision: 'a' }])
  qc.setQueryData(['health'], { simulate: !real })
  qc.setQueryData(['routes', mid], { ok: true, route_store: { routes: [route] } })
  if (perceive) qc.setQueryData(['perception-models'], { selected: { mode: 'shadow', model_ref: 'egg', ready: true, fingerprint: 'sample' }, models: [{ id: 'egg', usable: true }] })
  const makeStore = initial => {
    const listeners = new Set(), state = { ...initial }
    return { getState: () => state, subscribe: fn => { listeners.add(fn); return () => listeners.delete(fn) },
      update: patch => { Object.assign(state, patch); listeners.forEach(fn => fn()) } }
  }
  const ui = makeStore({ page: 'patrol', mapId: mid, routeMode: 'record', panelOpen: true, following: true })
  const draft = makeStore({ route, numericEdits: {}, applyRecordedVertical(source, canonical) {
    assert.equal(source, this.route)
    assert.equal(canonical.id, source.id)
    draft.update({ route: canonical, dirty: true })
    return true
  } })
  const engine = makeStore({ connected: true, snapshot: {} })
  const requests = [], ready = deferred(), reply = deferred()
  let now = 0, prompts = 0
  const api = load(apiCode, {}, { window: { location: { href: 'http://fixture/' } }, sessionStorage: { getItem: () => '' },
    fetch: async (path, { method, body, signal }) => {
      requests.push({ path, method, body: JSON.parse(body), signal })
      if (path === preflight) {
        ready.resolve()
        if (held) await reply.promise // 故意无视 AbortSignal 模拟迟到响应。
        return { ok: status === 200, status, json: async () => preflightResult }
      }
      if (path === vertical) {
        ready.resolve()
        if (held) await reply.promise
        return { ok: true, status: 200, json: async () => verticalResult ?? { ok: true, route } }
      }
      assert.equal(path, start)
      return { ok: true, status: 200, json: async () => startResult }
    },
  })
  const { useRecordedFollow, useRecordedVertical } = load(queryCode, { './api': api, './dialogs': { confirmAction: async () => { prompts++; return confirm } },
    './recording': {}, './observations': {}, './patrol-state': patrol, './map-readiness': {}, './live-state': {}, './config-writes': {}, zustand: { create: () => () => ({}) },
    '@tanstack/react-query': { useQueryClient: () => qc, useMutation: options => new MutationObserver(qc, options) },
    '@/stores/ui': { useUi: ui }, '@/stores/engine': { useEngine: engine }, '@/stores/routeDraft': { useRouteDraft: draft },
  }, { performance: { now: () => now } })
  return { qc, requests, ui, draft, engine, ready, reply, route, expire: () => { now = 10001 }, get prompts() { return prompts },
    launch: () => useRecordedFollow().mutate({ mid, route, stillSelected: () => ui.getState().following }),
    select: value => qc.setQueryData(['config'], current => ({ ...current, categories: [{ items: current.categories[0].items.map(item =>
      item.key === '巡航航线' ? { ...item, value } : item) }] })),
    vertical: (change, signal = new AbortController().signal) => {
      ui.update({ page: 'routes' })
      return useRecordedVertical(mid).mutate({ route, change, signal })
    },
    paths: () => requests.map(request => request.path) }
}

for (const edited of [false, true]) {
  const f = fixture({ edited, perceive: edited })
  assert.equal(await f.launch(), true)
  assert.equal(f.prompts, 1)
  assert.deepEqual(f.requests.map(({ path, method, body }) => ({ path, method, body })), [
    { path: preflight, method: 'POST', body: { route_id: routeId, use_patrol_selection: true } },
    { path: start, method: 'POST', body: { mode: 'recorded_follow', map_id: mid, route_id: routeId, launch_token: 'single-use', ...(edited ? { expected_perception: 'sample' } : {}) } },
  ])
  assert.deepEqual(f.qc.getQueryData(['config']).categories[0].items[0].value, [routeId])
}
for (const value of [[], [routeId, 'other'], [routeId, routeId], ['other'], null]) {
  const f = fixture()
  f.select(value)
  await assert.rejects(f.launch(), /明确勾选|不在当前已保存/)
  assert.deepEqual(f.paths(), [])
}
for (const [options, expected] of [
  [{ status: 404, preflightResult: { detail: 'Not Found' } }, /后端不支持/],
  [{ preflightResult: { ok: false, error: '录制时飞行速度不一致' } }, /录制时飞行速度不一致/],
  [{ preflightResult: { ...receipt, route_id: 'other' } }, /回执与当前路线不符/],
  [{ preflightResult: { ...receipt, map_id: 'other' } }, /回执与当前路线不符/],
  [{ preflightResult: { ...receipt, mode: 'other' } }, /回执与当前路线不符/],
  [{ preflightResult: { ...receipt, route_fingerprint: '' } }, /缺少有效/],
  [{ preflightResult: { ...receipt, launch_token: '' } }, /缺少有效/],
  [{ preflightResult: { ...receipt, expires_in_seconds: 0 } }, /缺少有效/],
  [{ startResult: { ok: false, error: '票据不再有效' } }, /跟飞启动未通过：票据不再有效/],
]) {
  const f = fixture(options)
  await assert.rejects(f.launch(), expected)
  assert.deepEqual(f.paths(), options.startResult ? [preflight, start] : [preflight])
}
for (const [change, expected] of [
  [f => { f.ui.update({ mapId: 'other' }); f.ui.update({ mapId: mid }) }, /飞行模式已变化/],
  [f => f.ui.update({ page: 'routes' }), /飞行模式已变化/],
  [f => f.ui.update({ following: false }), /飞行模式已变化/],
  [f => { f.select([]); f.select([routeId]) }, /明确勾选/],
  [f => f.engine.update({ snapshot: { recording_active: true } }), /先停止巡航或录制/],
  [f => f.qc.setQueryData(['maps'], [{ id: mid, revision: 'b' }]), /运行条件已变化/],
  [f => f.qc.setQueryData(['config'], current => ({ ...current, categories: [{ items: [...current.categories[0].items, { key: '飞行速度(单位)', value: 700 }] }] })), /运行条件已变化/],
  [f => f.qc.setQueryData(['routes', mid], { ok: true, route_store: { routes: [] } }), /已更新/],
  [f => f.expire(), /启动票据已过期/],
]) {
  const f = fixture({ held: true })
  const task = f.launch()
  await f.ready.promise
  change(f)
  f.reply.resolve()
  await assert.rejects(task, expected)
  assert.deepEqual(f.paths(), [preflight])
}
{
  const f = fixture({ held: true })
  const first = f.launch()
  await f.ready.promise
  await assert.rejects(f.launch(), /其他任务操作/)
  f.reply.resolve()
  await first
  assert.deepEqual(f.paths(), [preflight, start])
  await setImmediate()
}
{
  const f = fixture({ confirm: false })
  assert.equal(await f.launch(), false)
  assert.deepEqual(f.paths(), [])
  const demo = fixture({ real: false })
  assert.equal(await demo.launch(), true)
  assert.deepEqual(demo.paths(), [preflight, start])
  const readonly = fixture()
  readonly.qc.setQueryData(['health'], { simulate: false, readonly: true })
  await assert.rejects(readonly.launch(), /只读模式/)
  assert.deepEqual(readonly.paths(), [])
  const unknown = fixture()
  unknown.qc.setQueryData(['health'], { ok: true })
  await assert.rejects(unknown.launch(), /尚未确认运行模式/)
  assert.deepEqual(unknown.paths(), [])
}
const change = { source_id: 'ctrl-2', start: 2.25, seconds: .75 }
for (const values of [change, { source_id: 'ctrl-2', start: null, seconds: null }]) {
  const f = fixture()
  await f.vertical(values)
  assert.equal(f.draft.getState().dirty, true)
  await assert.rejects(f.launch(), /飞行模式已变化/)
  assert.deepEqual(f.requests.map(({ path, method, body }) => ({ path, method, body })), [
    { path: vertical, method: 'POST', body: { route: f.route, ...values } },
  ])
  // 巡航页只读取已保存库，不使用编辑草稿作为启动内容。
  f.ui.update({ page: 'patrol' })
  assert.equal(await f.launch(), true)
  assert.deepEqual(f.paths(), [vertical, preflight, start])
}
{
  const f = fixture({ verticalResult: { ok: false, error: '升降动作不能重叠' } })
  await assert.rejects(f.vertical(change), /升降动作不能重叠/)
  assert.equal(f.draft.getState().dirty, undefined)
}
for (const changeContext of [
  f => { f.ui.update({ mapId: 'other' }); f.ui.update({ mapId: mid }) },
  f => f.ui.update({ panelOpen: false }),
  f => { f.draft.update({ route: {} }); f.draft.update({ route: f.route }) },
  f => f.draft.update({ saving: true }),
  f => f.engine.update({ snapshot: { recording_active: true } }),
]) {
  const f = fixture({ held: true })
  const task = f.vertical(change)
  await f.ready.promise
  changeContext(f)
  assert.equal(f.requests[0].signal.aborted, true)
  f.reply.resolve()
  await assert.rejects(task, /草稿或任务状态已变化/)
  assert.equal(f.draft.getState().dirty, undefined)
}
console.log('按路线跟飞与升降编辑：准确请求、保存门、拒绝/过期/竞态、单次启动与不回退通过。')
