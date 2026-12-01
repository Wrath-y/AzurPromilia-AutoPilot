import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'
const source = await readFile(new URL('../src/lib/patrol-state.ts', import.meta.url), 'utf8')
const output = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
}).outputText
const patrol = await import(`data:text/javascript;base64,${Buffer.from(output).toString('base64')}`)
const {
  displayRuntimeInfo,
  isTaskActive,
  runtimePresentation,
  summarizeGates,
  summarizeRoutes,
  patrolControlOptions,
  patrolNavigationProblem,
  patrolStartState,
  PATROL_WASD,
  PATROL_CAMERA,
  PATROL_SCHEME_A,
  PATROL_SCHEME_B,
  PATROL_SCHEME_C,
  PATROL_LEGACY_KEY,
  MAP_EXPLORATION_KEY,
  MINIMAP_MASK_KEY,
  PATROL_STEER_KEY,
  PATROL_SCHEME_KEY,
  PATROL_CALIBRATION_KEY,
  PATROL_HYBRID,
} = patrol
const passed = [{ name: '测试环境', ok: true, text: '通过' }]
assert.equal(summarizeGates(undefined, true, null).status, 'loading')
assert.equal(summarizeGates([], false, null).status, 'empty')
assert.equal(summarizeGates(passed, false, new Error('503')).status, 'error')
assert.equal(summarizeGates(passed, false, null).status, 'passed')
assert.equal(summarizeGates([{ ...passed[0], ok: false }], false, null).status, 'failed')
assert.equal(isTaskActive({ enabled: false, running: false, paused: false }), false)
for (const key of ['enabled', 'running', 'paused', 'preparing'])
  assert.equal(isTaskActive({ enabled: false, running: false, paused: false, [key]: true }), true)
const routes = [
  { id: '201', waypoints: [{ x: 0, y: 0 }] },
  {
    id: '202',
    waypoints: [
      { x: 1, y: 1 },
      { x: 2, y: 2 },
    ],
  },
]
const all = summarizeRoutes('全地图巡航', '航点位巡航', [], routes)
assert.equal(all.count, 2)
assert.equal(all.waypoints, 3)
assert.match(all.description, /执行全部/)
assert.equal(all.error, '')
const subset = summarizeRoutes('全地图巡航', '航点位巡航', ['202'], routes)
assert.equal(subset.count, 1)
assert.equal(subset.waypoints, 2)
assert.match(summarizeRoutes('全地图巡航', '航点位巡航', ['999'], routes).error, /当前地图/)
assert.match(summarizeRoutes('全地图巡航', '航点位巡航', '201', routes).error, /列表/)
assert.match(summarizeRoutes('全地图巡航', '航点位巡航', [], []).description, /今日待访问点/)
for (const selected of [[], ['201'], ['999']]) {
  for (const [mode, scan] of [
    ['录制模式', '航点位巡航'],
    ['全地图巡航', '奇波点位巡航'],
    ['录制模式', '奇波点位巡航'],
  ]) {
    const legacy = summarizeRoutes(mode, scan, selected, routes)
    assert.match(legacy.error, /请先切换为航线巡航/)
    assert.equal(legacy.count, 0)
    assert.equal(legacy.waypoints, 0)
    assert.deepEqual(legacy.routes, [])
  }
}
assert.match(summarizeRoutes('录制模式', '航点位巡航', [], routes).error, /录制模式/)
assert.match(summarizeRoutes('全地图巡航', '奇波点位巡航', [], routes).error, /奇波点位巡航/)
assert.match(summarizeRoutes(undefined, '航点位巡航', [], routes).error, /运行模式/)
for (const scan of [undefined, null, '', '未知方式', {}])
  assert.match(summarizeRoutes('全地图巡航', scan, [], routes).error, /扫描方式/)
assert.deepEqual(summarizeRoutes('全地图巡航', '航点位巡航', ['202', '202'], routes).routes, [routes[1]])
console.log('巡航状态：门控五态、启用锁定、空选全部、旧模式和未知扫描方式禁止新启动回归通过')

assert.equal(runtimePresentation(true).startLabel, '运行界面演示')
assert.equal(runtimePresentation(true).kind, 'demo')
assert.match(runtimePresentation(true).hint, /不会切换游戏、执行所选航线/)
assert.equal(runtimePresentation(false).startLabel, '开始巡航')
assert.equal(runtimePresentation(false).kind, 'real')
for (const value of [undefined, null, 0, 1, 'false', 'true', {}])
  assert.equal(runtimePresentation(value).kind, 'unknown')
console.log('运行模式：演示/真实明确分开，旧后端缺字段时禁止误启动')

const legacyMock = { 当前区域: '演示虚构区域', 命中目标: 12, 帧率: '60 fps' }
assert.deepEqual(Object.keys(displayRuntimeInfo(legacyMock, true)), ['运行模式', '状态说明'])
assert.equal(displayRuntimeInfo(legacyMock, false), legacyMock)
assert.deepEqual(Object.keys(displayRuntimeInfo(legacyMock, undefined)), ['运行模式', '状态说明'])
console.log('旧Mock遥测隔离：演示/未知模式不显示虚构业务数据，真实模式保留原字段')

const control = (key, value, options = []) => ({ key, value, options })
const steer = control(PATROL_STEER_KEY, PATROL_CAMERA, [PATROL_WASD, PATROL_CAMERA])
const scheme = control(PATROL_SCHEME_KEY, PATROL_SCHEME_B, [PATROL_SCHEME_A, PATROL_SCHEME_B, PATROL_SCHEME_C])
assert.deepEqual(patrolControlOptions(undefined), [])
assert.deepEqual(
  patrolControlOptions(steer).map(({ value, label }) => [value, label]),
  [
    [PATROL_CAMERA, '镜头转向 + W'],
    [PATROL_WASD, 'WASD 固定镜头'],
  ],
)
assert.deepEqual(
  patrolControlOptions(scheme, true).map(({ value }) => value),
  [PATROL_SCHEME_B, PATROL_SCHEME_C],
)
assert.equal(patrolControlOptions(scheme, true)[1].disabled, true)
assert.match(patrolControlOptions(scheme, true)[1].hint, /预留，暂不可用/)
assert.deepEqual(patrolControlOptions({ ...scheme, options: [] }), [])
assert.deepEqual(patrolControlOptions({ ...scheme, options: ['未知方案'] }), [])
assert.equal(PATROL_SCHEME_KEY, '镜头导航方案')
assert.deepEqual(scheme.options, [
  '现行方案 A（稳定）',
  '全新方案 B Autopilot（实验）',
  '方案 C Autopilot+LoFTR（需 NVIDIA CUDA，预留）',
])
for (const value of [PATROL_CAMERA, PATROL_WASD]) {
  const mode = { ...steer, value }
  for (const value of [PATROL_SCHEME_B])
    assert.equal(patrolNavigationProblem(mode, { ...scheme, value }, true), '')
  for (const value of [PATROL_SCHEME_A, PATROL_SCHEME_C, '未知方案', undefined, null, ''])
    assert.notEqual(patrolNavigationProblem(mode, { ...scheme, value }, true), '')
  assert.notEqual(patrolNavigationProblem(mode, undefined), '')
  assert.notEqual(patrolNavigationProblem(mode, { ...scheme, options: [] }), '')
  assert.notEqual(patrolNavigationProblem(mode, { ...scheme, options: [PATROL_SCHEME_A] }), '')
}
assert.notEqual(patrolNavigationProblem(undefined, scheme), '')
assert.notEqual(patrolNavigationProblem({ ...steer, value: '固定镜头' }, scheme), '')
const context = {
  snapshot: { enabled: false, running: false, paused: false },
  connected: true,
  mapId: 'test',
  schema: {
    data: {
      ready: true,
      map_id: 'test',
      categories: [
        {
          key: 'task',
          items: [
            steer,
            scheme,
            control(PATROL_LEGACY_KEY, true),
            control(MAP_EXPLORATION_KEY, {}),
            control(MINIMAP_MASK_KEY, false),
            control(PATROL_CALIBRATION_KEY, '仅大地图', [PATROL_HYBRID, '仅大地图']),
            control('运行模式', '全地图巡航'),
            control('扫描方式', '航点位巡航'),
            control('地图', 'test'),
            control('巡航航线', ['201']),
          ],
        },
      ],
    },
  },
  health: { data: { simulate: false, readonly: false } },
  maps: { data: [{ id: 'test', name: '测试地图', revision: '1' }] },
  routes: { data: { route_store: { active_route_id: '202', routes } } },
  gates: { data: { rows: passed } },
  configPending: false,
  mapPending: false,
  commandPending: false,
  conversionProblem: '',
}
const start = patrolStartState(context)
assert.equal(start.problem, '')
const recordingContext = { ...context, snapshot: { ...context.snapshot, recording_active: true } }
assert.match(patrolStartState(recordingContext).problem, /先到航线页停止录制/)
assert.notEqual(patrolStartState(recordingContext).token, start.token)
assert.equal(start.calibration.value, '仅大地图')
const changedItem = (key, update) => {
  const next = structuredClone(context)
  const items = next.schema.data.categories[0].items
  const index = items.findIndex((item) => item.key === key)
  if (update) Object.assign(items[index], update)
  else items.splice(index, 1)
  return next
}
const contextBefore = structuredClone(context)
for (const steerValue of [PATROL_CAMERA, PATROL_WASD]) {
  const baseline = changedItem(PATROL_STEER_KEY, { value: steerValue })
  const baselineToken = patrolStartState(baseline).token
  for (const value of [PATROL_SCHEME_A, PATROL_SCHEME_B, PATROL_SCHEME_C, '未知方案', undefined, null, '']) {
    const next = changedItem(PATROL_SCHEME_KEY, { value })
    next.schema.data.categories[0].items.find((item) => item.key === PATROL_STEER_KEY).value = steerValue
    const state = patrolStartState(next)
    assert.equal(state.problem === '', [PATROL_SCHEME_B].includes(value))
    assert.deepEqual(state.selection.routes, [routes[0]])
    if (value === PATROL_SCHEME_A) assert.notEqual(state.token, baselineToken)
  }
  const missing = structuredClone(baseline)
  missing.schema.data.categories[0].items = missing.schema.data.categories[0].items.filter(
    (item) => item.key !== PATROL_SCHEME_KEY,
  )
  assert.match(patrolStartState(missing).problem, /缺少导航选择项/)
}
assert.deepEqual(context, contextBefore)
assert.notEqual(patrolStartState(changedItem(PATROL_CALIBRATION_KEY, { value: PATROL_HYBRID })).token, start.token)
assert.equal(patrolStartState(changedItem(PATROL_CALIBRATION_KEY, { value: PATROL_HYBRID }), {
  [PATROL_CALIBRATION_KEY]: { before: '仅大地图', after: PATROL_HYBRID },
}).token, start.token)
for (const key of [PATROL_STEER_KEY, PATROL_SCHEME_KEY, PATROL_CALIBRATION_KEY, '地图', '巡航航线'])
  assert.notEqual(patrolStartState(changedItem(key, null)).problem, '', key)
for (const [key, value] of [
  [PATROL_STEER_KEY, PATROL_WASD],
  [PATROL_SCHEME_KEY, PATROL_SCHEME_A],
  ['巡航航线', []],
])
  assert.notEqual(patrolStartState(changedItem(key, { value })).token, start.token, key)
assert.notEqual(patrolStartState(changedItem(PATROL_CALIBRATION_KEY, { options: [] })).problem, '')
for (const change of [
  { connected: false },
  { mapId: 'unknown' },
  { conversionProblem: '切换失败' },
  { configPending: true },
  { mapPending: true },
  { commandPending: true },
  { schema: { data: { ready: false } } },
  { schema: { ...context.schema, error: new Error('配置失败') } },
  { maps: { ...context.maps, error: new Error('目录失败') } },
  { routes: { isPending: true } },
  { gates: { data: { rows: [] } } },
  { health: { data: {} } },
  { snapshot: { enabled: true, running: false, paused: false } },
])
  assert.notEqual(patrolStartState({ ...context, ...change }).problem, '')
assert.equal(patrolStartState(context).token, start.token)
console.log('启动门控：schema原值投影、镜头与WASD均校验A/B、C未知缺键阻断、选线不变及混合启动上下文token回归通过')

assert.match(patrolNavigationProblem(steer, { ...scheme, value: PATROL_SCHEME_A }), /旧版导航已停用/)
assert.deepEqual(patrolControlOptions(scheme, true).map((option) => option.value), [PATROL_SCHEME_B, PATROL_SCHEME_C])
assert.match(patrol.schemeLabel(PATROL_SCHEME_B), /基准导航/)
assert.match(patrol.schemeLabel(PATROL_SCHEME_A), /已停用导航/)
const preference = { test: { choice: 'low', mask: true } }
const explorationContext = changedItem(MAP_EXPLORATION_KEY, { value: preference })
explorationContext.schema.data.categories[0].items.find((entry) => entry.key === MINIMAP_MASK_KEY).value = true
const writes = {
  [MAP_EXPLORATION_KEY]: { before: {}, after: preference },
  [MINIMAP_MASK_KEY]: { before: false, after: true },
}
assert.equal(patrolStartState(explorationContext, writes).token, start.token)
explorationContext.schema.data.categories[0].items.find((entry) => entry.key === '巡航航线').value = []
assert.notEqual(patrolStartState(explorationContext, writes).token, start.token)
assert.notEqual(patrolStartState({ ...context, page: 'settings' }).problem, '')

const { PERCEPTION_MODE_KEY, PERCEPTION_MODEL_KEY, PERCEPTION_EXISTING, PERCEPTION_SHADOW, PERCEPTION_EGG_TRIAL } = patrol
for (const mode of [PERCEPTION_SHADOW, PERCEPTION_EGG_TRIAL]) {
  for (const steerValue of [PATROL_WASD, PATROL_CAMERA]) {
    const trial = changedItem(PATROL_STEER_KEY, { value: steerValue })
    trial.schema.data.categories[0].items.push(control(PERCEPTION_MODE_KEY, mode), control(PERCEPTION_MODEL_KEY, 'model-a'))
    trial.perceptionModels = { data: { ok: true,
      models: [{ id: 'model-a', usable: true }],
      selected: { mode, model_ref: 'model-a', fingerprint: 'fingerprint-a', ready: true, reason: '' } },
      isPending: false, error: null }
    const ready = patrolStartState(trial)
    assert.equal(ready.problem, '')
    assert.equal(ready.perceptionFingerprint, 'fingerprint-a')
    const changed = structuredClone(trial)
    changed.perceptionModels.data.selected.fingerprint = 'fingerprint-b'
    assert.notEqual(patrolStartState(changed).token, ready.token)
    changed.perceptionModels.data.selected.fingerprint = 'fingerprint-a'
    changed.perceptionModels.data.checked_at = 123
    changed.perceptionModels.data.metrics = { latency_ms: 50 }
    assert.equal(patrolStartState(changed).token, ready.token, '时间戳与性能统计不进入启动token')
    for (const update of [
      { isPending: true }, { error: new Error('读取失败') }, { data: undefined },
      { data: { ...trial.perceptionModels.data, models: [] } },
      { data: { ...trial.perceptionModels.data, selected: { ...trial.perceptionModels.data.selected, ready: false } } },
      { data: { ...trial.perceptionModels.data, selected: { ...trial.perceptionModels.data.selected, model_ref: 'other' } } },
    ]) assert.notEqual(patrolStartState({ ...trial, perceptionModels: { ...trial.perceptionModels, ...update } }).problem, '')
    const legacy = structuredClone(trial)
    legacy.schema.data.categories[0].items.find((item) => item.key === PATROL_SCHEME_KEY).value = PATROL_SCHEME_A
    assert.match(patrolStartState(legacy).problem, /旧版导航已停用/)
  }
}
const existing = structuredClone(context)
existing.schema.data.categories[0].items.push(control(PERCEPTION_MODE_KEY, PERCEPTION_EXISTING), control(PERCEPTION_MODEL_KEY, 'missing'))
existing.perceptionModels = { isPending: true, error: new Error('不应阻断默认') }
assert.equal(patrolStartState(existing).problem, '')
assert.equal(patrolStartState(existing).perceptionFingerprint, null)
assert.equal(patrolStartState(context).problem, '', '缺少旧配置键仍按现有识别')
for (const value of [null, undefined, '', 'trial', 1, {}]) {
  const invalid = structuredClone(existing)
  invalid.schema.data.categories[0].items.find((item) => item.key === PERCEPTION_MODE_KEY).value = value
  assert.match(patrolStartState(invalid).problem, /发现识别方式未知/)
}
console.log('发现识别状态：默认兼容、A双转向、模型文件门控、稳定指纹token与旧版导航阻断')

const { PATROL_SCHEME_AA, PATROL_MINIMAP, PATROL_BACKGROUND_KEY, PATROL_TWO_STAGE_KEY, PATROL_RECOVERY_KEY } = patrol
assert.equal(patrol.PATROL_SCHEME_DEFAULT, '全新方案 B Autopilot（实验）')
assert.equal(PATROL_SCHEME_AA, '方案 AA Autopilot（及时领取实验）')
assert.equal(patrol.schemeLabel(PATROL_SCHEME_AA), '推荐导航')
assert.equal(patrol.PATROL_PRODUCT_DEFAULT, PATROL_SCHEME_AA)
const aaScheme = { ...scheme, value: PATROL_SCHEME_AA, options: [...scheme.options, PATROL_SCHEME_AA] }
const aaConfig = { steer: PATROL_CAMERA, background: false, twoStage: false, recovery: false,
  calibration: control(PATROL_CALIBRATION_KEY, PATROL_HYBRID, [PATROL_HYBRID, PATROL_MINIMAP]) }
assert.deepEqual(patrolControlOptions(aaScheme, false, aaConfig).map((option) => option.value),
  [PATROL_SCHEME_AA])
assert.deepEqual(patrolControlOptions(aaScheme, true, aaConfig).map((option) => option.value),
  [PATROL_SCHEME_AA, patrol.PATROL_SCHEME_DEFAULT, patrol.PATROL_SCHEME_RESERVED])
assert.ok(!patrolControlOptions(aaScheme, true, aaConfig).some((option) => option.value.includes('方案 D')))
assert.equal(patrolNavigationProblem(steer, aaScheme, false, aaConfig), '')
for (const update of [{ steer: PATROL_WASD }, { background: true }, { twoStage: true }, { recovery: true },
  { background: undefined }, { twoStage: undefined }, { recovery: 'false' },
  { calibration: control(PATROL_CALIBRATION_KEY, '仅大地图', ['仅大地图']) }]) {
  assert.notEqual(patrol.patrolAaProblem({ ...aaConfig, ...update }), '')
  assert.equal(patrolControlOptions(aaScheme, false, { ...aaConfig, ...update })[0].disabled, true)
}
const aaContext = structuredClone(context)
const aaItems = aaContext.schema.data.categories[0].items
Object.assign(aaItems.find((item) => item.key === PATROL_SCHEME_KEY), aaScheme)
Object.assign(aaItems.find((item) => item.key === PATROL_CALIBRATION_KEY), aaConfig.calibration)
aaItems.push(control(PATROL_BACKGROUND_KEY, false), control(PATROL_TWO_STAGE_KEY, false),
  control(PATROL_RECOVERY_KEY, false), control('B实测航迹镜头纠正', true),
  control(PERCEPTION_MODE_KEY, PERCEPTION_EXISTING, [PERCEPTION_EXISTING, PERCEPTION_SHADOW, PERCEPTION_EGG_TRIAL]),
  control(PERCEPTION_MODEL_KEY, ''))
for (const calibration of [PATROL_HYBRID, PATROL_MINIMAP]) {
  aaItems.find((item) => item.key === PATROL_CALIBRATION_KEY).value = calibration
  const ready = patrolStartState(aaContext)
  assert.equal(ready.problem, '')
  assert.equal(ready.requiredCalibration, calibration)
  assert.equal(ready.perceptionFingerprint, null)
}
assert.equal(patrolStartState(context).requiredCalibration, PATROL_HYBRID, 'A仍保持原混合准备流程')
const aaBefore = structuredClone(aaContext)
const aaToken = patrolStartState(aaContext).token
for (const [key, value] of [[PATROL_BACKGROUND_KEY, true], [PATROL_TWO_STAGE_KEY, true], [PATROL_RECOVERY_KEY, true],
  [PATROL_STEER_KEY, PATROL_WASD], [PATROL_CALIBRATION_KEY, '仅大地图']]) {
  const changed = structuredClone(aaContext)
  changed.schema.data.categories[0].items.find((item) => item.key === key).value = value
  assert.notEqual(patrolStartState(changed).problem, '')
  assert.notEqual(patrolStartState(changed).token, aaToken)
}
const correctionOff = structuredClone(aaContext)
correctionOff.schema.data.categories[0].items.find((item) => item.key === 'B实测航迹镜头纠正').value = false
assert.equal(patrolStartState(correctionOff).problem, '', '沿用镜头纠正选择，不隐式开启')
assert.notEqual(patrolStartState(correctionOff).token, aaToken)
assert.deepEqual(aaContext, aaBefore)
const perceptionOptions = patrol.perceptionControlOptions(aaItems.find((item) => item.key === PERCEPTION_MODE_KEY), PATROL_SCHEME_AA)
assert.ok(perceptionOptions.every((option) => !option.disabled))
assert.equal(patrol.perceptionStartProblem('existing', '', PATROL_SCHEME_AA, { error: new Error('默认不读模型') }), '')
for (const mode of ['shadow', 'eggtrial']) {
  assert.match(patrol.perceptionStartProblem(mode, '', PATROL_SCHEME_AA), /明确选择/)
  const models = { data: { selected: { mode, model_ref: 'model-aa', fingerprint: 'aa-fingerprint', ready: true },
    models: [{ id: 'model-aa', usable: true }] } }
  assert.equal(patrol.perceptionStartProblem(mode, 'model-aa', PATROL_SCHEME_AA, models), '')
  const trial = structuredClone(aaContext)
  trial.schema.data.categories[0].items.find((item) => item.key === PERCEPTION_MODE_KEY).value = mode
  trial.schema.data.categories[0].items.find((item) => item.key === PERCEPTION_MODEL_KEY).value = 'model-aa'
  trial.perceptionModels = models
  assert.equal(patrolStartState(trial).problem, '')
  assert.equal(patrolStartState(trial).perceptionFingerprint, 'aa-fingerprint')
}
console.log('AA状态门控：原A默认不变、独立raw映射、前台镜头、旧实验拒绝、两定位策略与模型条件通过')
