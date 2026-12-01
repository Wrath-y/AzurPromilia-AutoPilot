import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { setImmediate } from 'node:timers/promises'
import vm from 'node:vm'
import ts from 'typescript'
import { QueryClient, QueryObserver, MutationObserver } from '@tanstack/react-query'

// 实际 ActionBar、queries.ts、ConfigWriteQueue 与 TanStack 缓存/Mutation 时序；仅渲染和网络为合成边界。
async function load(file, modules = {}, globals = {}) {
  const baseline = process.env.APAP_TAKEOFF_BASELINE
  const sourcePath = baseline && ['../src/lib/queries.ts', '../src/features/patrol/PatrolPanel.tsx'].includes(file)
    ? new URL(file.endsWith('queries.ts') ? 'queries.ts' : 'PatrolPanel.tsx', baseline)
    : new URL(file, import.meta.url)
  const source = await readFile(sourcePath, 'utf8')
  const exports = {}
  vm.runInNewContext(ts.transpileModule(source, { fileName: file, compilerOptions: {
    module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX,
  } }).outputText, { exports, Error, requestAnimationFrame: (fn) => fn(), ...globals, require: (name) => {
    assert.ok(Object.hasOwn(modules, name), `未替换的依赖：${name}`)
    return modules[name]
  } })
  return exports
}
const patrol = await load('../src/lib/patrol-state.ts')
const config = await load('../src/lib/config-writes.ts')
const deferred = () => {
  let resolve, reject
  const promise = new Promise((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
let hooks
const react = {
  useCallback: (callback) => callback,
  useRef: (value) => hooks.slots[hooks.cursor++] ??= { current: value },
  useState(value) {
    const state = hooks, index = state.cursor++
    if (!(index in state.slots)) state.slots[index] = typeof value === 'function' ? value() : value
    return [state.slots[index], (next) => { state.slots[index] = typeof next === 'function' ? next(state.slots[index]) : next }]
  },
  useEffect(effect, deps) {
    const state = hooks, index = state.cursor++, before = state.slots[index]
    if (!before || deps.some((value, i) => value !== before.deps[i])) {
      before?.cleanup?.()
      state.slots[index] = { deps, cleanup: effect() }
    }
  },
}
function instance() {
  const state = { slots: [], cursor: 0 }
  const render = (component, props) => {
    const before = hooks
    hooks = state; state.cursor = 0
    try { return component(props) } finally { hooks = before }
  }
  render.close = () => state.slots.forEach((slot) => slot?.cleanup?.())
  return render
}
const jsx = (type, props) => ({ type, props })
const nodes = (value) => !value || typeof value !== 'object' ? [] : Array.isArray(value)
  ? value.flatMap(nodes) : [value, ...nodes(value.props?.children)]
const text = (value) => value == null || typeof value === 'boolean' ? '' : typeof value !== 'object'
  ? String(value) : Array.isArray(value) ? value.map(text).join('') : text(value.props?.children)
const button = (tree, label) => nodes(tree).find((node) => node.type === 'button' && text(node).includes(label))
const tick = async () => { for (let i = 0; i < 4; i++) await setImmediate() }
const candidate = Object.freeze({
  token: 'a'.repeat(64), map_id: 'test', route_id: 'failed', waypoint: 4, pending: 2,
  policy: 'rejoin', label: '尝试从失败点前一段接回', execution: 'teleport', skipped_altitudes: 1,
})

async function fixture({ confirmed = false, calibration = patrol.PATROL_HYBRID, readonly = false,
  legacyProbe = false, recovery, simulate = false, selected = recovery ? ['other'] : [], beforePreflight } = {}) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity, gcTime: Infinity },
    mutations: { retry: false, gcTime: Infinity } } })
  const subscribers = new Set()
  const notify = () => subscribers.forEach((fn) => fn())
  const engine = { snapshot: { enabled: false, running: false, paused: false, recovery }, connected: true }
  const ui = { mapId: 'test', page: 'patrol' }
  const store = (data) => Object.assign((select) => select ? select(data) : data,
    { getState: () => data, subscribe: (fn) => { subscribers.add(fn); return () => subscribers.delete(fn) } })
  const useEngine = store(engine), useUi = store(ui)
  const item = (key, value, options = []) => ({ key, value, default: value, options })
  let server = { ready: true, readonly, map_id: 'test', categories: [{ key: 'task', items: [
    item('地图', 'test'), item('运行模式', '全地图巡航'), item('扫描方式', '航点位巡航'),
    item('巡航航线', selected),
    item(patrol.PATROL_FAILURE_POLICY_KEY, recovery?.policy ?? 'teleport', ['rejoin', 'teleport', 'defer']),
    item(patrol.PATROL_STEER_KEY, patrol.PATROL_CAMERA, [patrol.PATROL_CAMERA]),
    item(patrol.PATROL_SCHEME_KEY, patrol.PATROL_SCHEME_B, [patrol.PATROL_SCHEME_B]),
    item(patrol.PATROL_CALIBRATION_KEY, calibration, [patrol.PATROL_HYBRID, '仅大地图']),
    item(patrol.MAP_EXPLORATION_KEY, legacyProbe ? { test: { choice: 'high', mask: false } } : {}),
    item(patrol.MINIMAP_MASK_KEY, false),
    item(patrol.TAKEOFF_MODE_KEY, '双击空格', ['双击空格', '长按空格']), item(patrol.TAKEOFF_CONFIRMED_KEY, confirmed),
  ] }] }
  const update = (schema, patch) => ({ ...schema, categories: schema.categories.map((category) => ({ ...category,
    items: category.items.map((item) => Object.hasOwn(patch, item.key) ? { ...item, value: patch[item.key] } : item) })) })
  const writes = [], starts = [], commands = [], reads = [], heldReads = [], configErrors = [], explorationRequests = [], preflights = []
  const unexpectedExploration = (method) => async () => {
    explorationRequests.push(method)
    throw new Error(`起飞不应发送探索度 ${method}`)
  }
  qc.getQueryCache().subscribe((event) => {
    if (event.query.queryKey[0] === 'config' && event.query.state.error)
      configErrors.push(event.query.state.error.constructor.name)
  })
  let holdReads = false
  const { api: engineApi, ApiError } = await load('../src/lib/api.ts', {}, {
    URL,
    window: { location: { href: 'http://localhost/' } },
    sessionStorage: { getItem: () => '' },
    fetch: async (path, request) => {
      commands.push({ path, method: request.method, body: JSON.parse(request.body) })
      return { ok: true, json: async () => ({ ok: true }) }
    },
  })
  const api = {
    configSchema: async () => {
      const captured = structuredClone(server)
      reads.push(captured)
      if (holdReads) { const hold = deferred(); heldReads.push(hold); await hold.promise }
      return captured
    },
    configSet: async (key, value) => {
      const hold = deferred(); writes.push({ kind: 'set', key, value, ...hold })
      const result = await hold.promise
      if (result.ok) server = update(server, { [key]: value })
      return result
    },
    takeoffConfirm: async (mode) => {
      const hold = deferred(); writes.push({ kind: 'takeoff', mode, ...hold })
      const result = await hold.promise
      if (!result.ok) return result
      server = update(server, { [patrol.TAKEOFF_MODE_KEY]: mode, [patrol.TAKEOFF_CONFIRMED_KEY]: true })
      return { ok: true, readonly, mode, confirmed: true, schema: structuredClone(server), ...result }
    },
    // 仅旧实现的回归对照越过其探索度步骤，以观察原本的慢查询取消竞态。
    mapExploration: legacyProbe
      ? async () => ({ ok: true, map_id: 'test', preference: { choice: 'high', mask: false } })
      : unexpectedExploration('GET'),
    mapExplorationSet: unexpectedExploration('POST'),
    command: (action) => { starts.push(action); return engineApi.command(action) },
    recordedFollowPreflight: async (mapId, routeId) => {
      preflights.push([mapId, routeId])
      await beforePreflight?.(routeId)
      return { ok: true, mode: 'recorded_follow', map_id: mapId, route_id: routeId,
        route_fingerprint: 'saved-version', launch_token: 'one-use', expires_in_seconds: 10 }
    },
  }
  const observers = new Map(), mutationObservers = []
  const queryTools = {
    useQueryClient: () => qc,
    useIsMutating: (filter) => qc.isMutating(filter),
    useMutation: (options) => {
      const observer = new MutationObserver(qc, options)
      mutationObservers.push(observer)
      return { mutateAsync: (value) => observer.mutate(value), mutate: (value) => void observer.mutate(value),
        get isPending() { return observer.getCurrentResult().isPending } }
    },
    useQuery: (options) => {
      const key = JSON.stringify(options.queryKey)
      if (!observers.has(key)) {
        const observer = new QueryObserver(qc, { ...options, enabled: false, refetchInterval: false })
        observers.set(key, observer)
      }
      const state = qc.getQueryState(options.queryKey)
      return { data: state?.data, error: state?.error, isPending: !state || state.status === 'pending' }
    },
  }
  const queries = await load('../src/lib/queries.ts', {
    '@tanstack/react-query': queryTools, './api': { api, ApiError }, './patrol-state': patrol,
    zustand: { create: () => () => ({}) }, './recording': {}, './observations': {}, './dialogs': { confirmAction: async () => true },
    './map-readiness': await load('../src/lib/map-readiness.ts'), './live-state': {}, './config-writes': config,
    '@/stores/engine': { useEngine }, '@/stores/ui': { useUi }, '@/stores/routeDraft': { useRouteDraft: {} },
  }, { AbortController, performance })
  qc.setQueryData(['config'], structuredClone(server))
  qc.setQueryData(['health'], { simulate, readonly })
  qc.setQueryData(['maps'], [{ id: 'test', name: '测试地图', revision: '1' }])
  qc.setQueryData(['routes', 'test'], { ok: true, route_store: { routes: [
    ...(recovery ? [{ id: 'failed', name: '待重跑测试航线', waypoints: [] }] : []),
    { id: 'other', name: '另一条测试航线', waypoints: [] },
    { id: 'tracked', name: '保存的录制航线', waypoints: [], input_track: {} },
    { id: 'tracked-b', name: '另一条录制航线', waypoints: [], input_track: {} },
  ] } })
  qc.setQueryData(['gates'], { rows: [{ name: '合成门控', ok: true, text: '通过' }] })
  const { PatrolPanel } = await load('../src/features/patrol/PatrolPanel.tsx', {
    react, 'react/jsx-runtime': { jsx, jsxs: jsx }, '@tanstack/react-query': queryTools,
    'lucide-react': { Crosshair: 'icon', Pause: 'icon', Play: 'icon', Square: 'icon' },
    'radix-ui': { AlertDialog: Object.fromEntries(['Root', 'Portal', 'Overlay', 'Content', 'Title', 'Description', 'Cancel', 'Action'].map((name) => [name, name])) },
    '@/components/shell/Panel': { Panel: 'panel' }, '@/components/ui/button': { Button: 'button' },
    '@/components/ui/segmented': { Segmented: 'segmented' }, '@/components/ui/switch': { Switch: 'switch' },
    '@/components/ui/checkbox': { Checkbox: 'checkbox' },
    '@/components/ui/tooltip': { Tip: 'tip' }, '@/features/map/controller': { mapController: {} },
    '@/components/ui/select': { Select: 'select' }, '@/features/routes/RecordedFollowAction': {}, '@/features/routes/RecordedRouteBadge': {},
    '@/lib/queries': queries, '@/lib/patrol-state': patrol, '@/stores/engine': { useEngine }, '@/stores/ui': { useUi },
    './LiveStatus': { LiveStatus: 'live' }, './LastResult': { LastResult: 'last' }, './Preflight': { GateSummary: 'gate', ModeSection: 'mode' },
    './RouteList': { ROUTE_KEY: '巡航航线', RouteList: 'routes' },
    '@/features/setup/MissingResourcesNotice': { MissingResourcesNotice: 'resources' },
  })
  const panel = instance(), actions = instance(), dialog = instance()
  const render = () => {
    const panelTree = panel(PatrolPanel)
    const footer = panelTree.props.footer
    const tree = actions(footer.type, footer.props)
    const prompt = nodes(tree).find((node) => node.type?.name === 'TakeoffDialog')
    const flightMode = nodes(panelTree).find((node) => node.props['aria-label'] === '飞行模式')
    return { tree, prompt, flightMode, dialog: prompt ? dialog(prompt.type, prompt.props) : null }
  }
  render()
  // 订阅实际 config query，允许 invalidateQueries 真正触发慢 refetch。
  const configObserver = observers.get('["config"]')
  configObserver.setOptions({ ...configObserver.options, enabled: true })
  const stopConfig = configObserver.subscribe(() => {})
  return { qc, writes, starts, commands, reads, heldReads, configErrors, explorationRequests, preflights, ui, engine, notify, render, queries,
    value: (key) => qc.getQueryData(['config']).categories[0].items.find((item) => item.key === key).value,
    change: (patch) => qc.setQueryData(['config'], (schema) => update(schema, patch)),
    slowReads: () => { holdReads = true },
    start: () => button(render().tree, '开始巡航').props.onClick(),
    choose: (mode = '长按空格') => {
      let view = render()
      nodes(view.dialog).find((node) => node.type === 'segmented').props.onValueChange(mode)
      view = render()
      // 模拟React重渲染前对同一个按钮双击；ref门应只解析一次。
      const confirm = nodes(view.dialog).find((node) => node.type === 'button' && Object.hasOwn(node.props, 'data-dialog-confirm'))
      confirm.props.onClick()
      confirm.props.onClick()
    },
    close: () => { panel.close(); actions.close(); dialog.close(); stopConfig(); qc.clear() },
  }
}

if (process.argv.includes('--legacy-probe')) {
  const f = await fixture({ legacyProbe: true })
  f.start(); await tick(); f.choose(); await tick()
  f.slowReads()
  f.writes[0].resolve({ ok: true }); await tick()
  console.log('旧流程第一次写后', { writes: f.writes.map(({ key }) => key), starts: f.starts, message: text(f.render().tree) })
  if (f.writes[1]) { f.writes[1].resolve({ ok: true }); await tick() }
  console.log('旧流程两次写后', { writes: f.writes.map(({ key }) => key), starts: f.starts,
    observedConfigErrors: f.configErrors, message: text(f.render().tree) })
  assert.ok(f.configErrors.includes('CancelledError'), '原始revert:false取消查询产生瞬态error并锁存取消')
  assert.equal(f.starts.length, 0, '原始代码慢refetch时首次确认没有start')
  assert.match(text(f.render().tree), /启动已取消/)
  f.heldReads.forEach((read) => read.resolve()); await tick()
  f.close()
  process.exit(0)
}
for (const mode of ['双击空格', '长按空格']) {
  const f = await fixture()
  f.slowReads()
  void f.qc.invalidateQueries({ queryKey: ['config'] })
  await tick()
  f.start(); f.start()
  await tick()
  assert.match(text(f.render().dialog), /起飞方式：游戏内怎么召唤坐骑/)
  f.choose(mode)
  await tick()
  assert.equal(f.writes.length, 1, '一次确认只发送一次原子写入')
  assert.equal(f.writes[0].kind, 'takeoff')
  assert.equal(f.starts.length, 0)
  assert.equal(f.value(patrol.TAKEOFF_CONFIRMED_KEY), false, '确认响应前不乐观标记成功')
  f.writes[0].resolve({ ok: true })
  await tick()
  assert.deepEqual(f.starts, ['start'], `首次确认后一次 start，不受慢 refetch 或双击影响：${text(f.render().tree)}`)
  assert.deepEqual(structuredClone(f.value(patrol.MAP_EXPLORATION_KEY)), {})
  assert.deepEqual(f.explorationRequests, [], '首次真实启动不读取或写入探索偏好')
  assert.equal(f.value(patrol.TAKEOFF_MODE_KEY), mode)
  assert.equal(f.value(patrol.TAKEOFF_CONFIRMED_KEY), true)
  f.heldReads.forEach((read) => read.resolve())
  await tick()
  assert.equal(f.value(patrol.TAKEOFF_CONFIRMED_KEY), true, '取消的旧 refetch 不得覆盖确认')
  f.close()
}
{
  const f = await fixture({ calibration: '仅大地图' })
  f.slowReads(); f.start(); await tick()
  assert.equal(f.writes[0].key, patrol.PATROL_CALIBRATION_KEY)
  f.writes[0].resolve({ ok: true }); await tick()
  assert.ok(f.heldReads.length, '实际队列 idle 已触发 config refetch')
  f.choose(); await tick(); f.writes[1].resolve({ ok: true }); await tick()
  assert.deepEqual(f.starts, ['start'])
  f.heldReads.forEach((read) => read.resolve()); await tick(); f.close()
}
{
  const f = await fixture()
  f.start(); await tick(); button(f.render().dialog, '取消').props.onClick(); await tick()
  assert.equal(f.writes.length, 0); assert.equal(f.starts.length, 0)
  assert.equal(f.value(patrol.TAKEOFF_CONFIRMED_KEY), false); f.close()
}
{
  const f = await fixture({ readonly: true })
  f.start(); await tick(); f.choose(); await tick(); f.writes[0].resolve({ ok: true }); await tick()
  assert.deepEqual(f.starts, ['start'])
  assert.match(text(f.render().tree), /当前会话生效，未写盘/)
  f.close()
}
{
  const f = await fixture({ confirmed: true })
  f.start(); await tick()
  assert.deepEqual(f.starts, ['start'])
  assert.equal(f.writes.length, 0, '已有起飞确认不重复询问或保存')
  assert.deepEqual(f.explorationRequests, [], '起飞已确认时也不访问探索偏好')
  f.close()
}
{
  const f = await fixture({ selected: ['tracked'] })
  assert.equal(f.render().flightMode.props.value, 'legacy')
  f.render().flightMode.props.onValueChange('recorded_follow')
  assert.equal(f.render().flightMode.props.value, 'recorded_follow')
  assert.equal(nodes(f.render().tree).filter(node => node.type === 'button').length, 1, '同一主按钮启动，无第二个跟飞区域')
  f.start(); f.start(); await tick()
  assert.equal(f.preflights.length, 0, '起飞确认前不能取票')
  f.choose(); await tick()
  assert.equal(f.writes[0].kind, 'takeoff')
  f.writes[0].resolve({ ok: true }); await tick()
  assert.deepEqual(f.preflights, [['test', 'tracked']])
  assert.deepEqual(f.commands, [{ path: '/api/engine/start', method: 'POST', body: {
    mode: 'recorded_follow', map_id: 'test', route_id: 'tracked', launch_token: 'one-use',
  } }])
  f.engine.snapshot.running = true
  const active = f.render()
  assert.ok(button(active.tree, '停止'))
  assert.ok(button(active.tree, '暂停'))
  assert.ok(active.flightMode.props.options.every(option => option.disabled))
  f.close()
}
for (const selected of [[], ['other'], ['tracked', 'other'], ['missing']]) {
  const f = await fixture({ selected })
  f.render().flightMode.props.onValueChange('recorded_follow')
  assert.equal(button(f.render().tree, '开始巡航').props.disabled, true)
  f.start(); await tick()
  assert.deepEqual(f.preflights, [])
  assert.deepEqual(f.starts, [])
  assert.deepEqual(f.writes, [])
  assert.equal(nodes(f.render().tree).some(node => node.props.role === 'alert'), false, '本地选择门不是请求失败')
  f.close()
}
const followFailure = /跟飞未开始：跟飞预检未通过：合成路线拒绝/
const alerts = f => nodes(f.render().tree).filter(node => node.props.role === 'alert').map(text).join('；')
const enterFollow = f => f.render().flightMode.props.onValueChange('recorded_follow')
const failingFollow = () => fixture({ confirmed: true, selected: ['tracked'], beforePreflight: id => {
  if (id === 'tracked') throw new Error('合成路线拒绝')
} })
{
  const f = await failingFollow()
  enterFollow(f); f.start(); await tick()
  assert.match(alerts(f), followFailure, '明确提交过的路线保留自己的拒绝详情')
  assert.deepEqual(f.preflights, [['test', 'tracked']])
  assert.deepEqual(f.starts, [], '预检拒绝不启动，也不回退至原有巡航')
  const staleClick = button(f.render().tree, '开始巡航').props.onClick
  f.change({ 巡航航线: ['other'] })
  assert.match(text(f.render().tree), /没有完整录制输入轨/)
  assert.equal(alerts(f), '')
  f.start(); await tick()
  assert.deepEqual(f.preflights, [['test', 'tracked']], '普通航线只显示说明，不提交预检')
  f.change({ 巡航航线: ['tracked-b'] })
  staleClick(); await tick()
  assert.deepEqual(f.preflights, [['test', 'tracked']], '旧点击不能启动替换后的航线')
  assert.equal(alerts(f), '', '另一条已录制航线不继承失败')
  f.start(); await tick()
  assert.deepEqual(f.preflights, [['test', 'tracked'], ['test', 'tracked-b']])
  assert.equal(f.commands.length, 1)
  assert.equal(f.commands[0].body.route_id, 'tracked-b')
  f.change({ 巡航航线: ['tracked'] })
  assert.equal(alerts(f), '', '切回也不恢复旧失败')
  f.close()
}
{
  const f = await fixture({ selected: ['tracked'], beforePreflight: () => { throw new Error('合成路线拒绝') } })
  enterFollow(f); f.start(); await tick(); f.choose(); await tick()
  f.writes[0].resolve({ ok: true }); await tick()
  assert.match(alerts(f), followFailure, '本次确认起飞方式后，仍显示当前路线的实际拒绝')
  assert.deepEqual(f.starts, [])
  f.close()
}
for (const transition of ['selection', 'route-version', 'map', 'engine', 'mode']) {
  const f = await failingFollow()
  enterFollow(f); f.start(); await tick()
  assert.match(alerts(f), followFailure)
  if (transition === 'selection') {
    f.change({ 巡航航线: ['tracked-b'] }); f.change({ 巡航航线: ['tracked'] })
  } else if (transition === 'route-version') {
    const key = ['routes', 'test'], before = f.qc.getQueryData(key)
    f.qc.setQueryData(key, { ...before, route_store: { routes: before.route_store.routes.map(route =>
      route.id === 'tracked' ? { ...route, name: '已替换版本' } : route) } })
    f.qc.setQueryData(key, before)
  } else if (transition === 'map') {
    f.ui.mapId = 'changed'; f.notify(); f.ui.mapId = 'test'; f.notify()
  } else if (transition === 'engine') {
    f.engine.snapshot.running = true; f.notify(); f.engine.snapshot.running = false; f.notify()
  } else {
    f.render().flightMode.props.onValueChange('legacy'); f.render(); enterFollow(f)
  }
  assert.equal(alerts(f), '', `${transition} 往返后不重新显示旧错误`)
  f.close()
}
{
  const held = deferred()
  const f = await fixture({ confirmed: true, selected: ['tracked'], beforePreflight: () => held.promise })
  enterFollow(f); f.start(); await tick()
  assert.deepEqual(f.preflights, [['test', 'tracked']])
  f.change({ 巡航航线: ['tracked-b'] })
  held.reject(new Error('合成路线拒绝')); await tick()
  assert.equal(alerts(f), '', '另一条航线不显示迟到的失败')
  assert.deepEqual(f.starts, [])
  f.change({ 巡航航线: ['tracked'] })
  assert.equal(alerts(f), '', '迟到失败在切回原路线后也不出现')
  f.close()
}
for (const failure of ['business', 'network', 'bad-schema']) {
  const f = await fixture()
  f.start(); await tick(); f.choose(); await tick()
  if (failure === 'network') f.writes[0].reject(new Error('合成断线'))
  else f.writes[0].resolve(failure === 'business' ? { ok: false, error: '合成拒绝' } : { ok: true, schema: { ready: false } })
  await tick()
  assert.equal(f.starts.length, 0)
  assert.equal(f.value(patrol.TAKEOFF_CONFIRMED_KEY), false)
  assert.match(text(f.render().tree), /起飞方式保存失败/)
  f.close()
}
// 状态往返仍永久取消旧点击；弹窗立即关闭，不能用迟到确认启动。
for (const phase of ['dialog', 'save']) {
  for (const change of ['page', 'map', 'route', 'gates', 'engine', 'config-write']) {
    const f = await fixture()
    f.start(); await tick()
    const stale = f.render().prompt
    if (phase === 'save') { f.choose(); await tick() }
    if (change === 'page' || change === 'map') {
      const key = change === 'page' ? 'page' : 'mapId', before = f.ui[key]
      f.ui[key] = 'changed'; f.notify(); f.ui[key] = before; f.notify()
    } else if (change === 'route') {
      f.change({ 巡航航线: ['other'] }); f.change({ 巡航航线: [] })
    } else if (change === 'gates') {
      const before = f.qc.getQueryData(['gates'])
      f.qc.setQueryData(['gates'], { rows: [] }); f.qc.setQueryData(['gates'], before)
    } else if (change === 'engine') {
      f.engine.connected = false; f.notify(); f.engine.connected = true; f.notify()
    } else {
      const mutation = new MutationObserver(f.qc, { mutationKey: ['config-write'], mutationFn: async () => ({ ok: true }) })
      await mutation.mutate({ key: 'unrelated', value: false })
    }
    stale.props.onChoose('长按空格')
    if (phase === 'save') f.writes[0].resolve({ ok: true })
    await tick()
    assert.equal(f.starts.length, 0, `${phase}/${change}`)
    assert.equal(f.render().prompt.props.prompt, null, '上下文变化关闭起飞弹窗')
    assert.match(text(f.render().tree), /启动已取消/)
    f.close()
  }
}
const recoverButton = (f) => button(f.render().tree, '失败后继续')
const assertRecoveryPost = (f) => assert.deepEqual(f.commands, [
  { path: '/api/engine/start', method: 'POST', body: { recovery_token: candidate.token } },
])
{
  const f = await fixture({ recovery: candidate })
  assert.equal(f.commands.length, 0, '收到快照和渲染并不启动恢复')
  assert.equal(recoverButton(f).props.disabled, false, '可恢复的航线不必是普通启动所选航线')
  const idle = text(f.render().tree)
  assert.match(idle, /待重跑测试航线.*第 4 航点失败.*2 条待恢复/)
  assert.match(idle, /近场接回尚未启用，改用传送（TP）/)
  assert.match(idle, /已下发或已完成的升降动作不会重发（本次跳过 1 个）/)
  assert.match(idle, /3 秒后自动切回游戏/)
  const click = recoverButton(f).props.onClick
  click(); click(); await tick()
  assert.ok(recoverButton(f).props.disabled && button(f.render().tree, '开始巡航').props.disabled)
  assert.match(text(f.render().dialog), /确认并恢复/)
  assert.match(text(f.render().dialog), /自动切回游戏/)
  f.choose(); await tick()
  assert.equal(f.writes.length, 1)
  assert.equal(f.writes[0].kind, 'takeoff')
  assert.equal(f.commands.length, 0, '起飞选择尚未确认，不能提交恢复')
  f.writes[0].resolve({ ok: true }); await tick()
  assertRecoveryPost(f)
  assert.deepEqual(f.value('巡航航线'), ['other'], '恢复不改变已选择的普通巡航航线')
  f.close()
}
for (const policy of ['teleport', 'defer']) {
  const f = await fixture({ confirmed: true, recovery: { ...candidate, policy } })
  assert.doesNotMatch(text(f.render().tree), /近场接回尚未启用/)
  recoverButton(f).props.onClick(); await tick()
  assertRecoveryPost(f)
  assert.equal(f.writes.length, 0)
  f.close()
}
{
  const f = await fixture({ recovery: candidate, confirmed: true })
  f.start(); await tick()
  assert.deepEqual(f.commands, [{ path: '/api/engine/start', method: 'POST', body: {} }], '普通启动不携带恢复令牌')
  f.engine.snapshot.paused = true; f.notify()
  assert.equal(recoverButton(f), undefined, '暂停继续与失败恢复是两个互斥入口')
  button(f.render().tree, '继续').props.onClick(); await tick()
  assert.deepEqual(f.commands.at(-1), { path: '/api/engine/resume', method: 'POST', body: {} })
  f.close()
}
{
  const f = await fixture({ recovery: candidate, confirmed: true, simulate: true })
  assert.equal(recoverButton(f).props.disabled, true)
  recoverButton(f).props.onClick(); await tick()
  assert.equal(f.commands.length, 0, '演示模式不恢复')
  f.close()
}
{
  const f = await fixture({ confirmed: true })
  f.engine.snapshot.recovery_reason = '上次失败航线已编辑或删除，不能恢复'; f.notify()
  assert.equal(recoverButton(f).props.disabled, true)
  assert.match(text(f.render().tree), /上次失败航线已编辑或删除，不能恢复/)
  f.close()
}
{
  const f = await fixture({ confirmed: true, recovery: candidate })
  const staleClick = recoverButton(f).props.onClick
  f.engine.snapshot.recovery = { ...candidate, token: 'b'.repeat(64) }; f.notify()
  staleClick(); await tick()
  assert.equal(f.commands.length, 0, '旧界面点击不得以新的候选令牌替代用户看到的令牌')
  assert.match(text(f.render().tree), /恢复状态已变化/)
  f.close()
}
for (const phase of ['calibration', 'dialog', 'save']) {
  for (const change of ['token', 'policy', 'candidate-map', 'map', 'config-policy', 'invalidated']) {
    const f = await fixture({ recovery: candidate, ...(phase === 'calibration' ? { calibration: '仅大地图' } : {}) })
    recoverButton(f).props.onClick(); await tick()
    const stale = f.render().prompt
    if (phase === 'save') { f.choose(); await tick() }
    if (change === 'map') {
      f.ui.mapId = 'changed'; f.notify(); f.ui.mapId = 'test'; f.notify()
    } else if (change === 'config-policy') {
      f.change({ [patrol.PATROL_FAILURE_POLICY_KEY]: 'defer' })
      f.change({ [patrol.PATROL_FAILURE_POLICY_KEY]: candidate.policy })
    } else {
      f.engine.snapshot.recovery = {
        token: { ...candidate, token: 'b'.repeat(64) },
        policy: { ...candidate, policy: 'defer' },
        'candidate-map': { ...candidate, map_id: 'changed' },
        invalidated: undefined,
      }[change]
      f.notify(); f.engine.snapshot.recovery = candidate; f.notify()
    }
    stale.props.onChoose('长按空格')
    if (phase !== 'dialog') f.writes[0].resolve({ ok: true })
    await tick()
    assert.equal(f.commands.length, 0, `${phase}/${change}的往返变化仍取消旧点击`)
    assert.equal(f.render().prompt.props.prompt, null)
    assert.match(text(f.render().tree), /恢复已取消/)
    f.close()
  }
}
console.log('首次起飞与失败恢复：共享准备、原子确认、异步取消门、独立恢复按钮及实际POST封装通过；仅合成网络，无游戏输入。')
