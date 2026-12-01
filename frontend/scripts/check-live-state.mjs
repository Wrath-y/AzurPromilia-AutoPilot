import assert from 'node:assert/strict'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import ts from 'typescript'
const source = await readFile(new URL('../src/lib/live-state.ts', import.meta.url), 'utf8')
const output = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText
const { progressPercent, discoveryCount, viewerRefreshInterval, isLiveViewer } = await import(
  `data:text/javascript;base64,${Buffer.from(output).toString('base64')}`
)
for (const [input, expected] of [
  ['3/6', 50],
  [' 1 / 4 ', 25],
  ['0/6', 0],
  ['6/6', 100],
  ['8/6', 100],
  ['12.5%', 12.5],
  ['101%', 100],
  ['0%', 0],
  ['3/0', null],
  ['-1/6', null],
  ['阶段3', null],
  ['', null],
  [null, null],
])
  assert.equal(progressPercent(input), expected, JSON.stringify(input))
assert.equal(discoveryCount({ 'Special icon sightings': '7 | /tmp/sightings-123.json' }), 7)
assert.equal(discoveryCount({ 'Special icon sightings': '0 | /tmp/x', 发现计数: 10 }), 0)
assert.equal(discoveryCount({ 发现计数: 4 }), 4)
assert.equal(discoveryCount({ 发现计数: '6' }), 6)
assert.equal(discoveryCount({ 'Special icon sightings': '不可用', 发现计数: 3 }), 3)
for (const value of [undefined, null, '', ' ', true, -1, 1.5, 'x'])
  assert.equal(discoveryCount({ 发现计数: value }), null)
assert.equal(viewerRefreshInterval(null, true), 1000)
assert.equal(viewerRefreshInterval(null, false), false)
assert.equal(viewerRefreshInterval('history-1', true), false)
assert.equal(viewerRefreshInterval('history-1', false), false)
assert.equal(isLiveViewer(['viewer', 'felis', null]), true)
assert.equal(isLiveViewer(['viewer', 'felis', 'history-1']), false)
assert.equal(isLiveViewer(['routes', 'felis']), false)

const engineSource = await readFile(new URL('../src/stores/engine.ts', import.meta.url), 'utf8')
const engineOutput = ts.transpileModule(engineSource, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText
const engineCache = new URL('../node_modules/.cache/kibo-engine-check.mjs', import.meta.url)
await mkdir(new URL('.', engineCache), { recursive: true })
await writeFile(engineCache, engineOutput)
const { useEngine } = await import(engineCache.href)
const empty = useEngine.getState().snapshot
useEngine.getState().setSnapshot({
  ...empty,
  running: true,
  enabled: true,
  phase: '运行中',
  elapsed: 12,
  info: { 阶段: '保留的活动信息' },
})
useEngine.getState().setSnapshot({ ...empty, phase: '已停止', info: {} })
assert.equal(useEngine.getState().snapshot.phase, '已停止')
assert.equal(useEngine.getState().lastRun.info.阶段, '保留的活动信息')
assert.equal(useEngine.getState().lastRun.elapsed, 12)
useEngine.getState().setSnapshot({ ...empty, paused: true, phase: '暂停', elapsed: 15, info: { 阶段: '已暂停' } })
assert.equal(useEngine.getState().lastRun.elapsed, 15)
const recovery = { token: 'a'.repeat(64), map_id: 'map', route_id: 'route', waypoint: 1, pending: 1,
  policy: 'teleport', label: '起点传送', execution: 'teleport', skipped_altitudes: 0 }
useEngine.getState().setConnected(true)
useEngine.getState().setSnapshot({ ...empty, recovery })
assert.equal(useEngine.getState().snapshot.recovery, recovery)
assert.equal(useEngine.getState().lastRun.elapsed, 15, '失败恢复不把 idle 覆盖为历史运行')
useEngine.getState().setConnected(false)
useEngine.getState().setConnected(true)
assert.equal(useEngine.getState().snapshot.recovery, undefined, '重连后不复用旧快照令牌')
useEngine.getState().setSnapshot({ ...empty, recovery_reason: '已不可恢复' })
assert.equal(useEngine.getState().snapshot.recovery_reason, '已不可恢复')
useEngine.getState().setConnected(false)
assert.equal(useEngine.getState().snapshot.recovery_reason, undefined, '断线也清除旧的不可用原因')
console.log('实时状态：真实分数进度、旧计数字段、未知值、历史/实时刷新隔离和断线恢复令牌清除均通过')
