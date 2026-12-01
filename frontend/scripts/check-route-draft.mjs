import assert from 'node:assert/strict'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import ts from 'typescript'
const source = await readFile(new URL('../src/stores/routeDraft.ts', import.meta.url), 'utf8')
const output = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText
const cache = new URL('../node_modules/.cache/kibo-route-check.mjs', import.meta.url)
await mkdir(new URL('.', cache), { recursive: true })
const dialogStub = `data:text/javascript;base64,${Buffer.from('export const confirmAction=async(message)=>window.confirm(message);export const showMessage=async(message)=>window.alert(message)').toString('base64')}`
const numericSource = ts.transpileModule(
  await readFile(new URL('../src/lib/numeric-edit.ts', import.meta.url), 'utf8'),
  { compilerOptions: { module: ts.ModuleKind.ESNext } },
).outputText
const numericUrl = `data:text/javascript;base64,${Buffer.from(numericSource).toString('base64')}`
const departureSource = ts.transpileModule(await readFile(new URL('../src/lib/route-departure.ts', import.meta.url), 'utf8'),
  { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText
const departureUrl = `data:text/javascript;base64,${Buffer.from(departureSource).toString('base64')}`
const engineSource = ts.transpileModule(await readFile(new URL('../src/stores/engine.ts', import.meta.url), 'utf8'),
  { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText
const engineCache = new URL('../node_modules/.cache/kibo-engine-route-check.mjs', import.meta.url)
await writeFile(engineCache, engineSource)
const patrolSource = ts.transpileModule(await readFile(new URL('../src/lib/patrol-state.ts', import.meta.url), 'utf8'),
  { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText
const patrolUrl = `data:text/javascript;base64,${Buffer.from(patrolSource).toString('base64')}`
await writeFile(
  cache,
  output
    .replace(/['"]\.\/engine['"]/g, JSON.stringify(engineCache.href))
    .replace(/['"]@\/lib\/patrol-state['"]/g, JSON.stringify(patrolUrl))
    .replace(/['"]@\/lib\/dialogs['"]/g, JSON.stringify(dialogStub))
    .replace(/['"]@\/lib\/route-departure['"]/g, JSON.stringify(departureUrl))
    .replace(/['"]@\/lib\/numeric-edit['"]/g, JSON.stringify(numericUrl)),
)
const { useRouteDraft, confirmRouteLeave, copyRoute } = await import(cache.href)
const get = useRouteDraft.getState
{
  const track = { id: 'handflight-test', follow_mode: 'recorded_path', departure_input: 'ground_space_confirmed',
    departure_input_digest: 'opaque', input_track: { intervals: [{ key: 'Space', start: 1, end: 2 }] },
    waypoints: [{ id: 'tp', x: 0, y: 0, departure_ref: { x: 0, y: 0, kind: 'teleport', map_id: 'test' } }, { id: 'p', x: 1, y: 1 }] }
  get().install(track); get().edit(r => { r.name = '新名称' })
  assert.equal(get().route.departure_input_digest, 'opaque')
  get().edit(r => { r.input_track.intervals[0].end = 1.8 })
  assert.equal(get().route.input_track.intervals[0].end, 2)
  assert.equal(get().route.departure_input_digest, 'opaque')
  get().undo(); assert.equal(get().route.departure_input_digest, 'opaque')
  get().edit(r => { r.waypoints[0].x = 12 }); assert.equal(get().route.departure_input, undefined)
  assert.equal(copyRoute(track).departure_input, undefined)

  get().install(track)
  const original = get().route
  const overlay = { version: 1, source_digest: 'backend', overrides: [{ source_id: 'down', start: 2.5, seconds: .5 }] }
  const preview = { ...track, name: '后端规范化不会覆盖草稿', recorded_vertical: overlay }
  assert.equal(get().applyRecordedVertical(original, { ...preview, input_track: {} }), false)
  assert.equal(get().applyRecordedVertical(original, preview), true)
  assert.equal(get().dirty, true)
  assert.equal(get().history.length, 1)
  assert.deepEqual(get().route, { ...original, recorded_edit: undefined, recorded_vertical: overlay })
  assert.equal(get().route.input_track, original.input_track)
  assert.deepEqual(copyRoute(get().route).recorded_vertical, overlay)
  assert.notEqual(copyRoute(get().route).recorded_vertical, get().route.recorded_vertical)
  assert.equal(get().applyRecordedVertical(original, preview), false)
  get().undo(); assert.equal(get().dirty, false); assert.equal(get().route.recorded_vertical, undefined)
  get().redo(); assert.deepEqual(get().route.recorded_vertical, overlay)
  get().install(get().route)
  assert.equal(get().dirty, false)
  assert.equal(get().applyRecordedVertical(get().route, track), true) // 最后一项恢复时回执省略字段。
  assert.equal(get().route.recorded_vertical, undefined)
  assert.equal(get().dirty, true)
  get().undo(); assert.deepEqual(get().route.recorded_vertical, overlay); assert.equal(get().dirty, false)
  get().redo(); assert.equal(get().route.recorded_vertical, undefined)
}
const route = {
  id: 'test',
  name: '原始',
  waypoints: [
    { id: 'a', x: 1, y: 2 },
    { id: 'b', x: 3, y: 4 },
  ],
}
get().install(route)
assert.equal(get().dirty, false)
get().edit((r) => {
  r.waypoints[0].x = 10
})
assert.equal(route.waypoints[0].x, 1)
assert.equal(get().route.waypoints[0].x, 10)
assert.equal(get().dirty, true)
get().undo()
assert.equal(get().route.waypoints[0].x, 1)
assert.equal(get().dirty, false)
get().edit(() => {})
assert.equal(get().history.length, 0)
get().edit((r) => {
  r.waypoints.reverse()
})
assert.equal(get().route.waypoints[0].id, 'b')
get().undo()
get().select('b')
get().removeSelected()
assert.equal(get().route.waypoints.length, 1)
get().undo()
assert.equal(get().route.waypoints.length, 2)
get().setSaving(true)
get().edit((r) => {
  r.name = '禁止'
})
assert.equal(get().route.name, '原始')
get().setSaving(false)
get().install(route, true)
globalThis.window = { confirm: () => false, alert: () => {} }
assert.equal(await confirmRouteLeave(), false)
assert.equal(get().dirty, true)
globalThis.window.confirm = () => true
assert.equal(await confirmRouteLeave(false), true)
assert.equal(get().dirty, true)
assert.notEqual(get().route, null)
assert.equal(await confirmRouteLeave(), true)
assert.equal(get().route, null)
get().install(route)
for (let i = 0; i < 60; i++)
  get().edit((r) => {
    r.name = String(i)
  })
assert.equal(get().history.length, 50)
get().clear()
get().install(route)
assert.equal(get().mapEditing, false)
assert.equal(get().insertPoint({ x: NaN, y: 3 }), false)
get().select('a')
assert.equal(get().insertPoint({ x: 8, y: 9 }, true), true)
assert.equal(get().route.waypoints[1].x, 8)
assert.equal(get().route.waypoints[2].id, 'b')
assert.equal(get().selected, get().route.waypoints[1].id)
get().undo()
assert.equal(get().route.waypoints.length, 2)
const anchor = { name: 'TP 测试', x: 10, y: 20, departure_ref: { map_id: 'm', kind: 'teleport', x: 10, y: 20 } }
get().setStart(anchor)
assert.equal(get().route.waypoints[0].name, 'TP 测试')
assert.equal(get().route.waypoints[0].must_reach, false)
assert.deepEqual(get().route.waypoints[0].departure_ref, anchor.departure_ref)
assert.equal(get().route.waypoints.length, 3)
get().setStart(anchor)
const copied = copyRoute({ ...get().route, id: 'rec-99a6c519b849-all' })
assert.equal(copied.follow_mode, 'recorded_path')
assert.deepEqual(copied.waypoints, get().route.waypoints)
assert.notEqual(copied.id, get().route.id)
get().edit(r => { r.waypoints[0].must_reach = true })
assert.equal(get().route.waypoints[0].departure_ref, undefined)
get().setStart(anchor)
assert.equal(get().route.waypoints[1].must_reach, true)
get().undo(); get().undo()
assert.equal(get().route.waypoints.length, 3)
get().setAdding(true)
assert.equal(get().mapEditing, true)
get().setMapEditing(false)
assert.equal(get().adding, false)
get().clearPoints()
assert.equal(get().route.waypoints.length, 0)
assert.equal(get().selected, null)
get().undo()
assert.equal(get().route.waypoints.length, 3)
get().setSaving(true)
assert.equal(get().insertPoint({ x: 5, y: 6 }), false)
get().clearPoints()
assert.equal(get().route.waypoints.length, 3)
get().setSaving(false)
get().clear()

get().install({
  id: 'segment-test',
  name: '测试',
  waypoints: [
    { id: 'start', x: 0, y: 0, ground_arrival: false },
    { id: 'end', x: 10, y: 0, ground_arrival: true },
  ],
})
get().setMapTool('edit')
assert.equal(get().mapEditing, true)
assert.equal(get().adding, false)
assert.equal(get().insertPoint({ x: 4, y: 0 }, false, 1), true)
assert.equal(get().route.waypoints[1].ground_arrival, true)
assert.equal(get().route.waypoints[1].altitude_seconds, 0)
assert.equal(get().route.waypoints[2].id, 'end')
get().undo()
assert.equal(get().route.waypoints.length, 2)
assert.equal(get().insertPoint({ x: 4, y: 0 }, false, 0), false)
get().setAdding(true)
assert.equal(get().inserting, false)
get().setInserting(true)
get().setMapEditing(false)
assert.equal(get().inserting, false)
get().setInserting(true)
get().clear()
assert.equal(get().inserting, false)
console.log('航线草稿：基础编辑、模式互斥、航段插点、撤销与保存锁定回归通过')

const mixed = {
  id: 'mixed',
  name: '混合航线',
  waypoints: [
    { id: 'a', x: 0, y: 0, name: '起点', must_reach: true, altitude_seconds: 2, ground_arrival: false },
    { id: 'b', x: 8, y: 4, name: '终点', must_reach: true, altitude_seconds: 3, ground_arrival: true },
    { id: 'c', x: 16, y: 8, name: '第三点', must_reach: false, altitude_seconds: -1, ground_arrival: false },
  ],
}
get().install(mixed)
get().setAllLegs(true)
assert.deepEqual(
  get().route.waypoints.map((point) => point.ground_arrival),
  [false, true, true],
)
assert.deepEqual(
  get().route.waypoints.map((point) => [point.x, point.y, point.altitude_seconds, point.must_reach]),
  mixed.waypoints.map((point) => [point.x, point.y, point.altitude_seconds, point.must_reach]),
)
get().undo()
assert.equal(get().dirty, false)
get().setLegMode('a', true)
assert.equal(get().history.length, 0)
get().setLegMode('b', false)
assert.equal(get().route.waypoints[1].ground_arrival, false)
get().undo()
assert.equal(get().insertBetween(1), true)
const middle = get().route.waypoints[1]
assert.deepEqual(
  [middle.x, middle.y, middle.ground_arrival, middle.must_reach, middle.altitude_seconds],
  [4, 2, true, false, 0],
)
assert.equal(get().selected, middle.id)
assert.equal(get().route.waypoints[2].id, 'b')
assert.equal(get().history.length, 1)
get().undo()
assert.deepEqual(get().route, mixed)
for (const index of [0, 3, 1.5, NaN]) assert.equal(get().insertBetween(index), false)
get().setSaving(true)
get().setAllLegs(true)
get().setLegMode('b', false)
assert.equal(get().insertBetween(1), false)
assert.deepEqual(get().route, mixed)
get().setSaving(false)
assert.deepEqual(
  mixed.waypoints.map((point) => point.ground_arrival),
  [false, true, false],
)
console.log('航点时间线：中点插入继承/整条和逐段切换/首点语义/单步撤销/保存锁定通过')

get().install(mixed, true)
let resolveLeave
globalThis.window.confirm = () =>
  new Promise((resolve) => {
    resolveLeave = resolve
  })
const leaving = confirmRouteLeave()
get().install({ ...mixed, id: '替换后的草稿' }, true)
resolveLeave(true)
assert.equal(await leaving, false)
assert.equal(get().route.id, '替换后的草稿')
assert.equal(get().dirty, true)
get().clear()
console.log('异步确认：等待期间替换的草稿不会被陈旧确认清除')

const longRoute = {
  id: 'long-100',
  name: '长航线',
  waypoints: Array.from({ length: 100 }, (_, i) => ({
    id: `long-${i}`,
    name: `航点${i + 1}`,
    x: i,
    y: i,
    must_reach: false,
    altitude_seconds: 0,
    ground_arrival: i % 2 === 0,
  })),
}
get().install(longRoute)
get().select('long-79')
for (const tool of ['browse', 'edit']) {
  get().setMapTool(tool)
  assert.equal(get().mapEditing, tool === 'edit')
  assert.equal(get().adding, false)
  assert.equal(get().inserting, false)
  assert.equal(get().selected, 'long-79')
  assert.equal(get().dirty, false)
}
get().removeSelected()
assert.equal(get().route.waypoints.length, 99)
assert.equal(get().selected, 'long-80')
get().undo()
assert.equal(get().selected, 'long-79')
assert.equal(get().route.waypoints.length, 100)
assert.equal(get().dirty, false)
get().select('long-99')
get().removeSelected()
assert.equal(get().selected, 'long-98')
get().undo()
assert.equal(get().selected, 'long-99')
get().select('long-79')
get().insertBetween(80)
const newSelected = get().selected
assert.notEqual(newSelected, 'long-79')
get().undo()
assert.equal(get().selected, 'long-79')
get().edit((route) => {
  const [point] = route.waypoints.splice(79, 1)
  route.waypoints.splice(49, 0, point)
})
assert.equal(get().selected, 'long-79')
assert.equal(get().route.waypoints[49].id, 'long-79')
get().undo()
assert.equal(get().route.waypoints[79].id, 'long-79')
get().setSaving(true)
get().setMapTool('browse')
get().select('long-0')
get().removeSelected()
get().undo()
assert.equal(get().selected, 'long-79')
assert.equal(get().inserting, false)
get().setSaving(false)
get().clearPoints()
assert.equal(get().selected, null)
assert.equal(get().inserting, false)
get().setMapTool('edit')
assert.equal(get().inserting, false)
get().undo()
assert.equal(get().selected, 'long-79')
for (let i = 0; i < 60; i++)
  get().edit((route) => {
    route.name = String(i)
  })
assert.equal(get().selectionHistory.length, 50)
assert.equal(get().history.length, 50)
get().clear()
assert.equal(get().selectionHistory.length, 0)
console.log('长航线工作台：浏览/编辑两态、增删邻点/排序稳定ID/撤销恢复选择/保存锁/50步有界历史通过')

get().install(longRoute)
get().select('long-79')
const selectionVersion = get().selectionRevision
get().select('long-79')
assert.equal(get().selectionRevision, selectionVersion + 1)
get().edit((route) => {
  route.waypoints[79].altitude_seconds = 2.5
})
assert.equal(get().selectionRevision, selectionVersion + 1)
get().clear()
console.log('重复地图选点发出最小滚动请求；属性编辑不发送选择请求')

const { numericKey, parseNumeric, stepAltitude } = await import(numericUrl)
for (let tick = -150; tick < 150; tick++) {
  assert.equal(stepAltitude(tick / 10, 1), (tick + 1) / 10)
  assert.equal(stepAltitude((tick + 1) / 10, -1), tick / 10)
}
for (const [value, down, up] of [[3.01, 3, 3.1], [-3.01, -3.1, -3]]) {
  assert.equal(stepAltitude(value, -1), down)
  assert.equal(stepAltitude(value, 1), up)
}
assert.equal(stepAltitude(2.1, 1, true), 3.1)
for (const text of ['', '-', '.', '-.', '1e', '1e-', 'NaN', 'Infinity', '0x10'])
  assert.equal(parseNumeric(text, 'x').ok, false, text)
for (const [text, value] of [
  ['-.5', -0.5],
  ['-1.5', -1.5],
  ['1.', 1],
  ['.25', 0.25],
  ['1e-3', 0.001],
])
  assert.deepEqual(parseNumeric(text, 'x'), { ok: true, value })
assert.equal(parseNumeric('15.1', 'altitude_seconds').ok, false)
assert.equal(parseNumeric('1e13', 'x').ok, false)
get().install(longRoute)
const bufferKey = numericKey('long-79', 'altitude_seconds')
get().stageNumeric('long-79', 'altitude_seconds', '-')
assert.equal(get().dirty, true)
assert.equal(get().route.waypoints[79].altitude_seconds, 0)
assert.equal(get().commitNumeric(), false)
get().select('long-10')
assert.equal(get().numericEdits[bufferKey].text, '-')
get().stageNumeric('long-79', 'altitude_seconds', '1.')
assert.equal(get().commitNumeric(bufferKey), false)
get().select('long-79')
assert.equal(get().numericEdits[bufferKey].text, '1.')
assert.equal(get().route.waypoints[79].altitude_seconds, 0)
get().stageNumeric('long-79', 'altitude_seconds', '-1.5')
assert.equal(get().commitNumeric(), true)
assert.equal(get().route.waypoints[79].altitude_seconds, -1.5)
get().undo()
assert.equal(get().route.waypoints[79].altitude_seconds, 0)
get().stageNumeric('long-79', 'x', '')
get().setSaving(true)
assert.equal(get().commitNumeric(), false)
get().cancelNumeric()
assert.equal(get().numericEdits[numericKey('long-79', 'x')].text, '')
get().setSaving(false)
get().undo()
assert.equal(Object.keys(get().numericEdits).length, 0)
assert.equal(get().dirty, false)
get().clear()
// 落地等待：0～10 秒；旧航线缺字段时按 0 显示，提交后写入、撤销复原。
for (const text of ['-0.5', '10.5', '-']) assert.equal(parseNumeric(text, 'landing_seconds').ok, false, text)
assert.deepEqual(parseNumeric('0', 'landing_seconds'), { ok: true, value: 0 })
assert.deepEqual(parseNumeric('10', 'landing_seconds'), { ok: true, value: 10 })
get().cancelNumeric()
const legacyRoute = structuredClone(longRoute)
for (const point of legacyRoute.waypoints) delete point.landing_seconds
get().install(legacyRoute)
assert.equal(get().route.waypoints[5].landing_seconds, undefined)
get().stageNumeric('long-5', 'landing_seconds', '0')
assert.equal(get().dirty, false)
get().stageNumeric('long-5', 'landing_seconds', '1')
assert.equal(get().commitNumeric(), true)
assert.equal(get().route.waypoints[5].landing_seconds, 1)
get().undo()
assert.equal(get().route.waypoints[5].landing_seconds ?? 0, 0)
get().stageNumeric('long-5', 'landing_seconds', '11')
assert.equal(get().commitNumeric(), false)
get().cancelNumeric()
get().clear()
console.log('数值中间态：空/负号/科学计数与范围、落地等待、跨点保留、原子提交/撤销和保存锁通过')

get().install(longRoute)
get().select('long-79')
get().beginEdit('name:long-79')
for (const name of ['A', 'AB', 'ABC'])
  get().edit((route) => {
    route.waypoints[79].name = name
  }, 'name:long-79')
get().endEdit('name:long-79')
assert.equal(get().history.length, 1)
get().undo()
assert.equal(get().route.waypoints[79].name, '航点80')
assert.equal(get().dirty, false)
get().redo()
assert.equal(get().route.waypoints[79].name, 'ABC')
assert.equal(get().selected, 'long-79')
get().removeSelected()
get().undo()
assert.equal(get().selected, 'long-79')
get().redo()
assert.equal(get().selected, 'long-80')
assert.equal(get().route.waypoints.length, 99)
get().undo()
get().edit((route) => {
  route.name = '新分支'
})
assert.equal(get().future.length, 0)
get().undo()
get().setSaving(true)
get().redo()
assert.notEqual(get().route.name, '新分支')
get().setSaving(false)
get().redo()
assert.equal(get().route.name, '新分支')
get().install(longRoute)
get().beginEdit(bufferKey)
for (const text of ['1', '2', '3']) {
  get().stageNumeric('long-79', 'altitude_seconds', text)
  get().commitNumeric(bufferKey)
}
get().endEdit(bufferKey)
assert.equal(get().history.length, 1)
get().undo()
assert.equal(get().route.waypoints[79].altitude_seconds, 0)
get().redo()
assert.equal(get().route.waypoints[79].altitude_seconds, 3)
get().install(longRoute)
get().beginEdit('name:long-79')
get().edit((route) => {
  route.waypoints[79].name = '临时'
}, 'name:long-79')
get().edit((route) => {
  route.waypoints[79].name = '航点80'
}, 'name:long-79')
get().endEdit('name:long-79')
assert.equal(get().history.length, 0)
get().clear()
assert.equal(get().future.length, 0)
console.log('撤销/重做：字段事务合并、双栈/选择/分支/保存锁与净零编辑回收通过')

get().install(longRoute)
const snapshot = JSON.stringify(get().route)
assert.equal(
  get().setValidation({
    mapId: 'island',
    revision: '1',
    fingerprint: snapshot,
    issues: [{ code: 'test', message: '测试', segment_index: 1 }],
  }),
  true,
)
get().edit((route) => {
  route.waypoints[1].x++
})
assert.equal(get().validation, null)
assert.equal(get().setValidation({ mapId: 'island', revision: '1', fingerprint: snapshot, issues: [] }), false)
get().undo()
assert.equal(get().validation, null)
get().redo()
assert.equal(get().validation, null)
get().clear()
console.log('航线诊断：草稿指纹门控、编辑/撤销/重做清理过期诊断通过')

// v1 旧点往返不出现新字段；Shift 编辑进同一套关闭/保存/撤销模型。
get().install(route)
const getIntervals = () => get().route.waypoints[0].sprint_intervals
assert.equal(getIntervals(), undefined)
assert.equal(get().addSprint('a'), true)
for (const key of ['Ctrl', 'D', 'W', 'A', 'A']) get().toggleSprintKey('a', 0, key)
assert.deepEqual(getIntervals(), [{ offset_seconds: 0, duration_seconds: 1, keys: ['W', 'D', 'Ctrl'] }])
for (const [field, text] of [['offset_seconds', '-1'], ['offset_seconds', '1800.1'], ['duration_seconds', '0'], ['duration_seconds', '1801'], ['duration_seconds', '2.']]) {
  get().stageNumeric('a', `sprint:0:${field}`, text)
  assert.equal(get().commitNumeric(), false)
  assert.equal(get().removeSprint('a', 0), false)
  globalThis.window.confirm = () => false
  assert.equal(await confirmRouteLeave(), false)
  assert.equal(getIntervals()[0].duration_seconds, 1)
  get().cancelNumeric()
}
get().stageNumeric('a', 'sprint:0:duration_seconds', '0.25')
get().stageNumeric('a', 'sprint:0:offset_seconds', '1.125')
assert.equal(get().commitNumeric(), true)
assert.equal(getIntervals()[0].offset_seconds, 1.125)
assert.equal(getIntervals()[0].duration_seconds, 0.25)
assert.equal(get().addSprint('a'), true)
assert.equal(getIntervals()[1].offset_seconds, 1.375)
assert.equal(get().removeSprint('a', 1), true)
assert.equal(get().removeSprint('a', 0), true)
assert.deepEqual(get().route, route)
assert.equal(get().dirty, false)
get().undo(); assert.equal(getIntervals().length, 1)
get().redo(); assert.equal(getIntervals(), undefined)
const full = structuredClone(route)
full.waypoints[1].sprint_intervals = Array.from({ length: 4096 }, () => ({ offset_seconds: 0, duration_seconds: 1, keys: [] }))
get().install(full); assert.equal(get().addSprint('a'), false)
assert.equal(get().dirty, false)
get().clear()
console.log('Shift 编辑：偏移/时长边界、并行键排序、旧点无字段、跨点总上限、未完成输入保护、增删改和撤销通过')

// 两个工作台保留各自数值中间态、选择和撤销分支，运行后所有写入口拒绝。
const { useEngine } = await import(engineCache.href)
get().clearAll(); get().install(mixed)
get().edit(r => { r.name = '普通草稿' })
get().stageNumeric('b', 'x', '-')
const ordinary = get().route, ordinaryHistory = get().history
assert.equal(get().switchWorkspace('record'), true)
get().install({ ...mixed, id: 'r-12345678', follow_mode: 'recorded_path' })
get().edit(r => { r.name = '录制草稿' })
get().select('c')
const recordedDraft = get().route
get().switchWorkspace('edit')
assert.strictEqual(get().route, ordinary); assert.strictEqual(get().history, ordinaryHistory)
assert.equal(get().numericEdits[numericKey('b', 'x')].text, '-')
get().cancelNumeric(); get().undo(); assert.equal(get().route.name, '混合航线')
get().switchWorkspace('record'); assert.strictEqual(get().route, recordedDraft); assert.equal(get().selected, 'c')
assert.equal(get().anyDirty(), true)
for (const changes of [{ running: true }, { preparing: true }, { recording_active: true }, { paused: true }]) {
  useEngine.setState({ snapshot: { running: false, enabled: false, paused: false, info: {}, ...changes } })
  const frozen = JSON.stringify({ route: get().route, history: get().history, numeric: get().numericEdits })
  get().edit(r => { r.name = '禁止' }); get().undo(); get().redo(); get().clearPoints()
  get().stageNumeric('a', 'x', '42'); get().removeSelected(); get().setStart(anchor)
  assert.equal(get().insertPoint({ x: 5, y: 7 }), false)
  assert.equal(get().switchWorkspace('edit'), false)
  assert.equal(JSON.stringify({ route: get().route, history: get().history, numeric: get().numericEdits }), frozen)
}
useEngine.setState({ snapshot: { running: false, enabled: false, paused: false, info: {} } })
get().clearAll(); assert.equal(get().anyDirty(), false)

// 动作整条原子迁移后不再保legacy秒数，排序/删除可撤销；动作输入有真实范围。
get().install(mixed)
get().editActions('a', actions => actions.push({ id: 'extra', kind: 'descend', seconds: 1, mode: 'smooth' }))
assert.equal(get().route.actions_version, 1)
assert.deepEqual(get().route.waypoints[0].actions.map(a => a.kind), ['ascend', 'descend'])
assert.deepEqual(get().route.waypoints[1].actions.map(a => a.kind), ['takeoff', 'ascend'])
for (const point of get().route.waypoints) { assert.equal(point.altitude_seconds, 0); assert.equal(point.landing_seconds, 0); assert.equal(point.altitude_mode, undefined) }
get().stageNumeric('a', 'action:extra:seconds', '0'); assert.equal(get().commitNumeric(), false)
get().cancelNumeric(); get().stageNumeric('a', 'action:extra:seconds', '1.25'); assert.equal(get().commitNumeric(), true)
assert.equal(get().route.waypoints[0].actions.at(-1).seconds, 1.25)
get().undo(); get().undo(); assert.deepEqual(get().route, mixed)
get().clearAll()
get().install({ id: 'custom-new', name: '飞机航线', actions_version: 1, waypoints: [] }, true)
get().insertPoint({ x: 0, y: 0 }); get().insertPoint({ x: 20, y: 30 })
assert.deepEqual(get().route.waypoints[0].actions.map(a => a.kind), ['takeoff'])
get().setNewLegMode(true); get().insertPoint({ x: 40, y: 60 })
assert.deepEqual(get().route.waypoints.map(p => p.ground_arrival), [false, false, true])
get().clearAll()
console.log('双工作台独立撤销/未完成数字、所有运行写锁、动作迁移/范围/显式首起飞及逐段绘制默认通过')
