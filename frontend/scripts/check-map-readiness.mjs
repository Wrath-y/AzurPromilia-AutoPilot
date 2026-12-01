import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'
const asUrl = (source) => `data:text/javascript;base64,${Buffer.from(source).toString('base64')}`
const compile = async (name) =>
  ts.transpileModule(await readFile(new URL(`../src/lib/${name}.ts`, import.meta.url), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText
const readinessUrl = asUrl(await compile('map-readiness'))
const { mapReadiness, mapReadinessText, readReadyMap } = await import(readinessUrl)
let checks = 0
const equal = (actual, expected) => {
  assert.deepEqual(actual, expected)
  checks++
}
const throws = (fn) => {
  assert.throws(fn, Error)
  checks++
}
const maps = [{ id: 'island', name: '合成地图', revision: 'rev-a' }]
equal(mapReadiness('felis', undefined, true, null).status, 'loading')
equal(mapReadiness('felis', [], false, null).status, 'empty')
equal(mapReadiness('felis', maps, false, null).status, 'unavailable')
equal(mapReadiness('island', maps, false, new Error('故障')).status, 'error')
equal(mapReadiness('island', maps, true, null).ready, false)
equal(mapReadiness('island', maps, false, null).map, maps[0])
equal(mapReadiness('__proto__', maps, false, null).ready, false)
equal(mapReadiness('', maps, false, null).ready, false)
equal(mapReadinessText('ready'), '')
equal(mapReadinessText('empty').includes('地图管理'), true)
throws(() => readReadyMap(mapReadiness('felis', maps, false, null), () => assert.fail('不能读取')))
equal(
  readReadyMap(mapReadiness('island', maps, false, null), () => 0),
  0,
)

// 装载真正queries.ts，只替换React hooks/网络边界；不靠复制门控实现来测试自己。
globalThis.__mapQueryProbe = {
  maps: { data: undefined, isPending: true, error: null },
  config: { data: { ready: false } },
  snapshot: { enabled: false, running: false, paused: false },
  calls: [],
}
const queryStub =
  asUrl(`export const useQuery=(options)=>options.queryKey[0]==='maps'?globalThis.__mapQueryProbe.maps:options.queryKey[0]==='config'?globalThis.__mapQueryProbe.config:options;
export const useIsMutating=()=>0;export const useMutation=(options)=>options;export const useQueryClient=()=>({});`)
const apiStub = asUrl(
  `export const api=new Proxy({}, {get:(_,key)=>(...args)=>{globalThis.__mapQueryProbe.calls.push([key,...args]);if(globalThis.__mapQueryProbe.fail===key)return Promise.reject(new Error('合成后端读取失败'));return Promise.resolve({kind:key,args})}})`,
)
const engineStub = asUrl(`export const useEngine=(select)=>select({snapshot:globalThis.__mapQueryProbe.snapshot})`)
const uiStub = asUrl(
  `export const useUi=()=>({});useUi.getState=()=>({mapId:'island'});export const useRouteDraft=()=>({});useRouteDraft.getState=()=>({})`,
)
let program = await compile('queries')
for (const [name, url] of [
  ['@tanstack/react-query', queryStub],
  ['./api', apiStub],
  ['./map-readiness', readinessUrl],
  ['./patrol-state', asUrl(await compile('patrol-state'))],
  ['./live-state', asUrl(await compile('live-state'))],
  ['./config-writes', asUrl(await compile('config-writes'))],
  ['@/stores/engine', engineStub],
  ['@/stores/ui', uiStub],
  ['@/stores/routeDraft', uiStub],
])
  program = program
    .replaceAll(JSON.stringify(name), JSON.stringify(url))
    .replaceAll("'" + name + "'", JSON.stringify(url))
const hooks = await import(asUrl(program))
const cases = [
  ['geometry', 'useGeometry'],
  ['tiles', 'useTiles'],
  ['routes', 'useRoutes'],
  ['viewer', 'useViewer'],
  ['sightings', 'useSightings'],
  ['eggs', 'useEggs'],
]
for (const scenario of [
  { data: undefined, isPending: true, error: null },
  { data: undefined, isPending: false, error: new Error('离线') },
  { data: [], isPending: false, error: null },
  { data: maps, isPending: false, error: null },
  { data: maps, isPending: false, error: new Error('旧缓存不能冒充成功') },
]) {
  globalThis.__mapQueryProbe.maps = scenario
  for (const [, hook] of cases) {
    const query = hooks[hook]('felis', null)
    equal(query.enabled, false)
    throws(() => query.queryFn())
    if (['useViewer', 'useSightings', 'useEggs'].includes(hook)) equal(query.refetchInterval, false)
  }
}
equal(globalThis.__mapQueryProbe.calls, [])
globalThis.__mapQueryProbe.maps = { data: maps, isPending: false, error: null }
for (const [kind, hook] of cases) {
  const query = hooks[hook]('island', null)
  equal(query.enabled, true)
  equal(query.queryKey[0], kind)
  equal((await query.queryFn()).kind, kind)
}
equal(hooks.useGeometry('island').queryKey, ['geometry', 'island', 'rev-a'])
equal(hooks.useTiles('island').queryKey, ['tiles', 'island', 'rev-a'])
for (const snapshot of [
  { enabled: false, running: false, paused: false },
  { enabled: true, running: true, paused: false },
  { enabled: true, running: false, paused: true },
]) {
  globalThis.__mapQueryProbe.snapshot = snapshot
  equal(hooks.useViewer('island', null).refetchInterval, snapshot.enabled ? 1000 : false)
  equal(hooks.useViewer('island', 'old-run').refetchInterval, false)
  equal(hooks.useViewer('island', 'old-run').queryKey, ['viewer', 'island', 'old-run'])
}
equal(hooks.useSightings('island').refetchInterval, 10000)
equal(hooks.useEggs('island').refetchInterval, 10000)
const blocked = hooks.useViewer('deleted-map', null)
throws(() => blocked.queryFn())
equal(
  globalThis.__mapQueryProbe.calls.some((call) => call[1] === 'felis' || call[1] === 'deleted-map'),
  false,
)
globalThis.__mapQueryProbe.fail = 'routes'
await assert.rejects(hooks.useRoutes('island').queryFn(), /合成后端读取失败/)
checks++
// 模型目录只有 schema 就绪且实验模式或实验设置可见时才查询；默认不初始化模型。
for (const ready of [false, true]) {
  for (const mode of [undefined, 'existing', 'shadow', 'eggtrial']) {
    for (const visible of [false, true]) {
      globalThis.__mapQueryProbe.config = { data: { ready, categories: [{ items: mode === undefined ? [] : [{ key: '发现识别方式', value: mode }] }] } }
      const modelQuery = hooks.usePerceptionModels(visible)
      equal(modelQuery.enabled, ready && (visible || (mode !== undefined && mode !== 'existing')))
      equal(modelQuery.queryKey, ['perception-models'])
      equal(modelQuery.refetchInterval, modelQuery.enabled ? 5000 : false)
    }
  }
}
equal(globalThis.__mapQueryProbe.calls.some((call) => call[0] === 'perceptionModels'), false)
delete globalThis.__mapQueryProbe
console.log(`地图查询就绪：${checks}项断言通过（六类真实hook、目录状态、显式读取门控、版本与实时/历史轮询）`)
