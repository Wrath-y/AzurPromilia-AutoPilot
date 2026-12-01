import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { setImmediate } from 'node:timers/promises'
import vm from 'node:vm'
import ts from 'typescript'

// 加载实际组件与队列，只替换 React 渲染和网络边界；不启动服务、浏览器或引擎。
async function load(file, modules = {}) {
  const source = await readFile(new URL(file, import.meta.url), 'utf8')
  const output = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
  }).outputText
  const exports = {}
  vm.runInNewContext(output, {
    exports,
    Error,
    require(name) {
      assert.ok(Object.hasOwn(modules, name), `未替换的依赖：${name}`)
      return modules[name]
    },
    requestAnimationFrame: (callback) => callback(),
  })
  return exports
}
const visibility = await load('../src/lib/config-visibility.ts')
const patrol = await load('../src/lib/patrol-state.ts')
const { ConfigWriteQueue } = await load('../src/lib/config-writes.ts')
const hiddenKeys = [
  '冲刺加速', '冲刺时长(秒)', '冲刺冷却(秒)',
  '启用旧版方案C', 'A大角快速转向', 'A跟随宽容恢复', 'B大角两阶段转向', 'B预测偏航恢复',
  '运行模式',
  '扫描方式',
  '输出坐标清单',
  '输出标注图',
  '画调试框',
  '_配准置信度阈值',
  '_配准重试时限(秒)',
  '_图标聚类距离(米)',
  '_最少观测次数',
  '_到点容差(米)',
  '_校准间隔站数',
  '_转向增益',
  '_转向死区(度)',
  '_转向校正间隔(秒)',
  '_单次转向限幅(像素)',
  '_单次运行时长上限(秒)',
  '_检测间隔(秒)',
  '地图',
  '校准策略',
  '巡航航线',
  '巡航控制方式',
  '镜头导航方案',
  '发现识别方式',
  '地图探索偏好',
  'B转身点按时长倍率',
  'AA报告发布', 'AA持键续期', 'AA转身控制', 'AA发现领取',
  'AA定位影子', 'AA图标掩膜影子', 'AA跳变隔离影子', 'AA蛋壳复核影子',
  'AA图标时序识别', 'AA固定站点绑定',
  patrol.TAKEOFF_CONFIRMED_KEY,
]
const visibleKeys = [
  '飞行速度(单位)',
  'B实测航迹镜头纠正',
  '固定镜头标识',
  '_未来新增阈值',
  '未来未知参数',
  patrol.MINIMAP_MASK_KEY,
  patrol.PATROL_FAILURE_POLICY_KEY,
]
const failurePolicy = {
  value: 'teleport', default: 'teleport', type: 'drop_down',
  options: ['rejoin', 'teleport', 'defer'],
  option_labels: { rejoin: '尝试接回', teleport: '起点传送', defer: '批次结束后手动处理' },
}
const item = (
  key,
  value = key === 'B转身点按时长倍率' ? 1.0 : !['B预测偏航恢复', 'B实测航迹镜头纠正'].includes(key),
) => ({
  key,
  label: key,
  value,
  default: value,
  options: [],
  type: key === 'B转身点按时长倍率' ? 'float' : 'bool',
  ...(key === 'B转身点按时长倍率' ? { min: 0.6, max: 1.6, step: 0.05 } : {}),
  ...(key === patrol.PATROL_FAILURE_POLICY_KEY ? failurePolicy : {}),
})
const freeze = (value) => {
  if (value && typeof value === 'object') {
    for (const child of Object.values(value)) freeze(child)
    Object.freeze(value)
  }
  return value
}
const schema = freeze({
  ready: true,
  readonly: true,
  categories: [
    { key: 'legacy', title: '仅旧选项', items: hiddenKeys.slice(0, 2).map((key) => item(key)) },
    { key: 'task', title: '任务设置', items: [...hiddenKeys.slice(2), ...visibleKeys].map((key) => item(key)) },
    { key: 'empty', title: '空分类', items: [] },
  ],
})
const original = structuredClone(schema)
const categories = visibility.visibleConfigCategories(schema.categories, undefined, true)
assert.equal(hiddenKeys.length, 44)
assert.deepEqual(structuredClone(categories.map((category) => category.key)), ['flight', 'camera', 'localization', 'calibration', 'safety', 'experimental'])
const mask = categories.find((category) => category.key === 'localization').items[0]
assert.equal(mask.key, patrol.MINIMAP_MASK_KEY)
assert.equal(visibility.isAdvancedConfig(mask.key), false)
assert.equal(visibility.isExperimentalConfig(mask.key), false)
assert.deepEqual(new Set(categories.flatMap((category) => category.items.map((entry) => entry.key))), new Set(visibleKeys))
for (const key of hiddenKeys) assert.equal(visibility.isConfigVisible(key), false, key)
const correction = categories.find((c) => c.key === 'camera').items[0]
assert.equal(correction.label, '实测航迹镜头纠正')
assert.equal(correction.value, false)
assert.equal(visibility.isExperimentalConfig(correction.key), false)
assert.equal(categories.find((c) => c.key === 'calibration').items[0].label, '定位缓存标识')
assert.deepEqual(schema, original)
assert.equal(visibility.visibleConfigCategories(undefined).length, 0)
assert.ok(!visibility.visibleConfigCategories(schema.categories).some((c) => c.key === 'experimental'))
// 当前配置适用性只改变展示位置，不猜运行结果、不改raw/default，旧服务缺metadata仍兼容。
const applicability = freeze({ status: 'inapplicable', effective: false, consumer: '固定镜头按键控制器',
  scope: '基准 WASD', reason: '当前镜头模式不使用按键窗口。', context_reason: '',
  basis: 'configuration', runtime_verified: false })
const conditionalSchema = freeze([{ key: 'test', items: [{ ...item('巡航测试按键时长(秒)', 2), applicability }] }])
assert.equal(visibility.visibleConfigCategories(conditionalSchema).length, 0)
const conditional = visibility.visibleConfigCategories(conditionalSchema, undefined, true)
assert.equal(conditional[0].key, 'experimental')
assert.equal(conditional[0].items[0].value, 2)
assert.equal(conditional[0].items[0].applicability, applicability)
assert.match(conditional[0].items[0].desc, /固定镜头按键控制器/)
assert.equal(visibility.configApplicability(item('飞行速度(单位)')), undefined)
for (const key of [...visibleKeys, '_检测间隔(秒)的新项', '前缀运行模式', '检测间隔(秒)'])
  assert.equal(visibility.isConfigVisible(key), true, key)

let hookState
const react = {
  useCallback: (callback) => callback,
  useRef(initial) {
    const state = hookState
    const index = state.cursor++
    return (state.slots[index] ??= { current: initial })
  },
  useState(initial) {
    const state = hookState
    const index = state.cursor++
    if (!(index in state.slots)) state.slots[index] = typeof initial === 'function' ? initial() : initial
    return [
      state.slots[index],
      (next) => {
        state.slots[index] = typeof next === 'function' ? next(state.slots[index]) : next
      },
    ]
  },
  useEffect(effect, deps) {
    const state = hookState
    const index = state.cursor++
    const previous = state.slots[index]
    if (!previous || !deps || deps.some((value, index) => value !== previous.deps[index])) {
      previous?.cleanup?.()
      state.slots[index] = { deps, cleanup: effect() }
    }
  },
}
const instance = () => {
  const state = { slots: [], cursor: 0 }
  return (component, props) => {
    const previous = hookState
    state.cursor = 0
    hookState = state
    try {
      return component(props)
    } finally {
      hookState = previous
    }
  }
}
const jsx = (type, props) => ({ type, props })
const nodes = (tree) => {
  if (!tree || typeof tree !== 'object') return []
  if (Array.isArray(tree)) return tree.flatMap(nodes)
  return [tree, ...nodes(tree.props?.children)]
}
const text = (tree) => {
  if (tree == null || typeof tree === 'boolean') return ''
  if (Array.isArray(tree)) return tree.map(text).join('')
  return typeof tree === 'object' ? text(tree.props?.children) : String(tree)
}
const find = (tree, predicate) => nodes(tree).find(predicate)
const button = (tree, label) => find(tree, (node) => node.type === 'button' && text(node).includes(label))
const deferred = () => {
  let resolve, reject
  const promise = new Promise((yes, no) => {
    resolve = yes
    reject = no
  })
  return { promise, resolve, reject }
}
// 实际配置控件保留原始保存值、选项显示名与逐项恢复；数字控件仍校验原范围。
{
  const writes = []
  const resets = []
  const { ConfigControl, ConfigRow } = await load('../src/features/config/ConfigField.tsx', {
    react,
    'react/jsx-runtime': { jsx, jsxs: jsx },
    'lucide-react': { RotateCcw: 'icon', X: 'icon' },
    '@/components/ui/button': { Button: 'button' },
    '@/components/ui/checkbox': { Checkbox: 'checkbox' },
    '@/components/ui/input': { Input: 'input' },
    '@/components/ui/segmented': { Segmented: 'segmented' },
    '@/components/ui/select': { Select: 'select' },
    '@/components/ui/switch': { Switch: 'switch' },
    '@/components/ui/tooltip': { Tip: 'tip' },
    '@/lib/hotkey': { captureHotkey: () => ({ kind: 'pending' }) },
    '@/lib/queries': {
      useConfigSet: () => ({ mutate: (change) => writes.push(change), error: null }),
      useConfigReset: () => ({ mutate: (key) => resets.push(key), error: null }),
    },
    '@/lib/utils': { cn: (...classes) => classes.filter(Boolean).join(' ') },
    '@/stores/routeDraft': { confirmRouteLeave: async () => true },
  })
  let scaleItem = item('B转身点按时长倍率')
  const renderControl = instance()
  const renderInput = instance()
  const renderScale = () => {
    const control = renderControl(ConfigControl, { item: scaleItem })
    const value = find(control, (node) => typeof node.type === 'function')
    const input = value.type(value.props)
    return renderInput(input.type, input.props)
  }
  const inputOf = (tree) => find(tree, (node) => node.type === 'input')
  let tree = renderScale()
  assert.match(text(tree), /1\.00×≈0\.35秒/)
  assert.deepEqual([inputOf(tree).props.min, inputOf(tree).props.max, inputOf(tree).props.step], [0.6, 1.6, 0.05])
  for (const value of ['', '0.59', '1.61', 'Infinity', 'NaN', 'true', '1junk', '1e']) {
    inputOf(tree).props.onChange({ target: { value } })
    tree = renderScale()
    inputOf(tree).props.onBlur()
    tree = renderScale()
    assert.equal(writes.length, 0, value)
    assert.equal(inputOf(tree).props.value, value)
    assert.equal(inputOf(tree).props['aria-invalid'], true)
    assert.match(text(tree), /未保存/)
  }
  for (const value of [0.6, 0.86, 1.6]) {
    inputOf(tree).props.onChange({ target: { value: String(value) } })
    tree = renderScale()
    inputOf(tree).props.onBlur()
    assert.equal(writes.at(-1).key, 'B转身点按时长倍率')
    assert.equal(writes.at(-1).value, value)
    scaleItem = { ...scaleItem, value }
    renderScale() // 同步服务端确认值后的 effect。
    tree = renderScale()
    assert.equal(inputOf(tree).props['aria-invalid'], undefined)
    assert.ok(text(tree).includes(`${value.toFixed(2)}×≈${(0.35 * value).toFixed(2)}秒`))
  }
  assert.equal(writes.length, 3)

  // 使用实际 Select 输出验证显示标签；ConfigControl 仍只向原写入 hook 提交 raw 值。
  const captureItem = freeze({
    ...item('截图后端', 'bitblt'),
    type: 'drop_down',
    options: ['bitblt', 'wgc'],
    option_labels: { bitblt: 'BitBlt（默认）', wgc: 'WGC' },
  })
  const originalCapture = structuredClone(captureItem)
  const { Select } = await load('../src/components/ui/select.tsx', {
    'react/jsx-runtime': { jsx, jsxs: jsx },
    'lucide-react': { Check: 'icon', ChevronDown: 'icon' },
    'radix-ui': { Select: Object.fromEntries([
      'Root', 'Trigger', 'Value', 'Icon', 'Portal', 'Content', 'Viewport', 'Item', 'ItemText', 'ItemIndicator',
    ].map((name) => [name, `select-${name}`])) },
    '@/lib/utils': { cn: (...classes) => classes.filter(Boolean).join(' ') },
  })
  const renderDropdown = instance()
  const dropdown = (entry) => {
    const control = renderDropdown(ConfigControl, { item: entry })
    const value = find(control, (node) => typeof node.type === 'function')
    return value.type(value.props)
  }
  const dropdownProps = dropdown(captureItem).props
  assert.equal(dropdownProps['aria-label'], '截图后端')
  assert.equal(dropdownProps.value, 'bitblt')
  // 2～3个选项的可见设置渲染为分段选择；更多选项或隐藏键保持下拉。
  assert.equal(dropdown(captureItem).type, 'segmented', '≤3选项的可见设置用分段选择')
  assert.equal(dropdown({ ...captureItem, options: ['a', 'b', 'c', 'd'] }).type, 'select', '4个选项仍用下拉')
  assert.equal(dropdown({ ...captureItem, key: '_起飞方式已确认' }).type, 'select', '隐藏键保持下拉')
  const selectTree = Select(dropdownProps)
  const options = nodes(selectTree).filter((node) => node.type === 'select-Item')
  assert.deepEqual(options.map((node) => [node.props.value, text(node)]), [
    ['bitblt', 'BitBlt（默认）'], ['wgc', 'WGC'],
  ])
  assert.equal(writes.length, 3, '挂载与显示默认值不写配置')
  const disabledTree = Select({ ...dropdownProps, options: [
    { value: 'bitblt', label: '可用' }, { value: 'wgc', label: '不可用', disabled: true },
  ] })
  assert.deepEqual(nodes(disabledTree).filter((node) => node.type === 'select-Item').map((node) => Boolean(node.props.disabled)), [false, true], '逐选项disabled透传实际Radix Item')
  selectTree.props.onValueChange('wgc')
  const selectedTree = Select(dropdown({ ...captureItem, value: 'wgc' }).props)
  assert.equal(selectedTree.props.value, 'wgc', '已保存 WGC 不被显示默认项覆盖')
  selectedTree.props.onValueChange('bitblt')
  assert.deepEqual(structuredClone(writes.slice(3)), [
    { key: '截图后端', value: 'wgc' }, { key: '截图后端', value: 'bitblt' },
  ])
  for (const option_labels of [undefined, { bitblt: 'BitBlt（默认）' }]) {
    const fallback = Select(dropdown({ ...captureItem, option_labels }).props)
    assert.deepEqual(nodes(fallback).filter((node) => node.type === 'select-Item').map((node) => text(node)), [
      option_labels?.bitblt ?? 'bitblt', 'wgc',
    ], '未提供显示名的旧下拉选项仍显示原值')
  }
  const changedRow = ConfigRow({ item: { ...captureItem, value: 'wgc' } })
  assert.ok(find(changedRow, (node) => node.props?.title === '已修改'))
  const reset = find(changedRow, (node) => node.type === 'button' && node.props['aria-label'] === '恢复默认')
  assert.ok(!reset.props.className.includes('invisible'))
  reset.props.onClick()
  assert.deepEqual(resets, ['截图后端'], '恢复默认仅提交当前配置 key')
  assert.equal(writes.length, 5)
  assert.deepEqual(captureItem, originalCapture)

  const policy = categories.find((category) => category.key === 'safety').items[0]
  const policyControl = dropdown(policy)
  assert.equal(policyControl.type, 'select', '较长的失败处理标签使用通用下拉组件')
  assert.deepEqual(structuredClone(policyControl.props.options), Object.entries(failurePolicy.option_labels)
    .map(([value, label]) => ({ value, label })))
  policyControl.props.onValueChange('defer')
  assert.deepEqual(structuredClone(writes.pop()), { key: patrol.PATROL_FAILURE_POLICY_KEY, value: 'defer' })

  const maskItem = { ...mask, value: false, default: false }
  const maskControl = instance()(ConfigControl, { item: maskItem })
  const maskValue = find(maskControl, (node) => typeof node.type === 'function')
  const maskSwitch = maskValue.type(maskValue.props)
  assert.equal(maskSwitch.type, 'switch')
  assert.equal(maskSwitch.props['aria-label'], patrol.MINIMAP_MASK_KEY)
  assert.equal(maskSwitch.props.checked, false)
  maskSwitch.props.onCheckedChange(true)
  assert.deepEqual(structuredClone(writes.at(-1)), { key: patrol.MINIMAP_MASK_KEY, value: true })
  const maskReset = (value) => find(ConfigRow({ item: { ...maskItem, value } }),
    (node) => node.type === 'button' && node.props['aria-label'] === '恢复默认')
  assert.ok(maskReset(false).props.className.includes('invisible'))
  assert.ok(!maskReset(true).props.className.includes('invisible'))
  maskReset(true).props.onClick()
  assert.deepEqual(resets, ['截图后端', patrol.MINIMAP_MASK_KEY])
}
console.log('配置下拉通过：BitBlt/WGC显示标签、原值保存、旧选项fallback、挂载不写与逐项恢复')

const routeStore = { active_route_id: '202', routes: [{ id: '201', name: '测试航线', waypoints: [{ x: 0, y: 0 }] }] }
const optimizationDefaults = [
  ['AA报告发布', 'async', 'legacy'], ['AA持键续期', 'before_yaw', 'legacy'],
  ['AA转身控制', 'continuous', 'legacy'], ['AA发现领取', 'timely', 'legacy'],
  ['AA定位影子', 'off', 'candidate'], ['AA图标掩膜影子', 'off', 'candidate'],
  ['AA跳变隔离影子', 'off', 'candidate'], ['AA蛋壳复核影子', 'off', 'candidate'],
  ['AA图标时序识别', 'legacy', 'tracked'], ['AA固定站点绑定', 'legacy', 'catalog'],
  ['AA尺度定位备用', 'off', 'guarded'],
]
async function fixture({
  mode = '录制模式',
  scan = '奇波点位巡航',
  readonly = false,
  steer = patrol.PATROL_CAMERA,
  scheme = patrol.PATROL_SCHEME_B,
  calibration = patrol.PATROL_HYBRID,
  legacyEnabled = true,
  takeoffConfirmed = true,
  perception = patrol.PERCEPTION_EXISTING,
  model = '',
  aaAvailable = true,
  experimentalUnlocked = true,
} = {}) {
  let configSchema = {
    ready: true,
    readonly,
    map_id: 'test',
    ...(aaAvailable ? { experiments: {
      version: 'synthetic-registry-v1', score_scale: { min: -2, max: 2, description: '合成范围' },
      modules: optimizationDefaults.map(([key, defaultValue, alternative], index) => ({
        id: key === 'AA图标时序识别' ? 'icon_tracking' : key === 'AA固定站点绑定' ? 'site_binding'
          : key === 'AA尺度定位备用' ? 'scale_retry' : `synthetic-${index}`,
        key, label: key, default: defaultValue, mode: defaultValue === 'off' && alternative !== 'guarded' ? 'shadow' : 'live',
        variants: [defaultValue, alternative].map((value) => ({
          value, label: value, version: `${value}-v1`, status: 'candidate', available: true,
          runtime_available: true, expected_score: 1, measured_score: null, measurement_scope: '合成样本',
        })),
      })),
    } } : {}),
    categories: [
      {
        key: 'task',
        title: '任务',
        items: [
          item('运行模式', mode),
          item('扫描方式', scan),
          {
            ...item(patrol.PATROL_STEER_KEY, steer),
            type: 'drop_down',
            options: [patrol.PATROL_WASD, patrol.PATROL_CAMERA],
          },
          {
            ...item(patrol.PATROL_SCHEME_KEY, scheme),
            type: 'drop_down',
            options: [patrol.PATROL_SCHEME_A, patrol.PATROL_SCHEME_B, patrol.PATROL_SCHEME_C,
              ...(aaAvailable ? [patrol.PATROL_SCHEME_AA] : [])],
          },
          {
            ...item(patrol.PATROL_CALIBRATION_KEY, calibration),
            type: 'drop_down',
            options: ['仅大地图', patrol.PATROL_HYBRID, ...(aaAvailable ? [patrol.PATROL_MINIMAP] : [])],
          },
          item('巡航航线', ['201']),
          { ...item(patrol.PERCEPTION_MODE_KEY, perception), type: 'drop_down', options: ['existing', 'shadow', 'eggtrial'] },
          { ...item(patrol.PERCEPTION_MODEL_KEY, model), type: 'str', default: '' },
          item('地图', 'test'),
          item(patrol.PATROL_LEGACY_KEY, legacyEnabled),
          item(patrol.MAP_EXPLORATION_KEY, {}),
          item(patrol.MINIMAP_MASK_KEY, false),
          item(patrol.TAKEOFF_MODE_KEY, '双击空格', ['双击空格', '长按空格']),
          { ...item(patrol.TAKEOFF_CONFIRMED_KEY, takeoffConfirmed), hidden: true },
          ...(aaAvailable ? [item(patrol.PATROL_BACKGROUND_KEY, false), item(patrol.PATROL_TWO_STAGE_KEY, false),
            item(patrol.PATROL_RECOVERY_KEY, false), item('B实测航迹镜头纠正', true),
            ...optimizationDefaults.map(([key, value, alternative]) => ({ ...item(key, value), type: 'drop_down',
              options: [value, alternative] }))] : []),
        ],
      },
    ],
  }
  let configPending = 0
  let mapPending = false
  let commandPending = false
  let commandHold = null
  let holdAfterConfirm = null
  let betweenWrites = false
  const takeoffRequests = [], explorationRequests = []
  const unexpectedExploration = (method) => async () => {
    explorationRequests.push(method)
    throw new Error(`巡航不应发送探索度 ${method}`)
  }
  const mutationListeners = new Set()
  const listeners = new Set()
  const notify = () => listeners.forEach((listener) => listener())
  const subscribe = (listener) => {
    listeners.add(listener)
    return () => listeners.delete(listener)
  }
  const requests = [],
    commands = [],
    events = []
  const snapshot = { enabled: false, running: false, paused: false }
  const engine = { snapshot, connected: true }
  const ui = {
    mapId: 'test',
    page: 'patrol',
    experimentalUnlocked,
    settingsSection: 'legacy',
    setSettingsSection(value) {
      ui.settingsSection = value
    },
  }
  const queryData = {
    'perception-models': { data: {
      ok: true,
      models: model ? [{ id: model, label: '合成开发模型', version: '1', usable: true, development: true,
        backend: 'openvino', device: 'CPU', policy_version: 'egg-trial-v1', reason: '' }] : [],
      selected: { mode: perception, model_ref: model, fingerprint: 'model-fingerprint-a', ready: true, reason: '' },
      policy: { backend: 'openvino', device: 'CPU', calibrated: false, version: 'egg-trial-v1' },
    }, isPending: false, error: null },
    health: { data: { simulate: false, readonly } },
    gates: { data: { rows: [{ name: '测试门控', ok: true, text: '通过' }] }, isPending: false, error: null },
    maps: { data: [{ id: 'test', name: '测试地图' }], isPending: false },
    routes: { data: { route_store: structuredClone(routeStore) }, isPending: false },
  }
  const queue = new ConfigWriteQueue(
    () => configSchema,
    (next) => {
      configSchema = next
      notify()
    },
    (change) => {
      const call = { change, ...deferred() }
      requests.push(call)
      events.push(`write:${change.key}`)
      return call.promise
    },
    () => {},
  )
  const mutation = {
    async mutateAsync(change) {
      configPending++
      mutationListeners.forEach((listener) => listener({ type: 'updated', action: { type: 'pending' }, mutation: { options: { mutationKey: ['config-write'] }, state: { variables: change } } }))
      try {
        const response = await queue.enqueue({ kind: 'set', ...change })
        if (holdAfterConfirm) {
          const gate = holdAfterConfirm
          holdAfterConfirm = null
          betweenWrites = true
          configPending--
          await gate.promise
          configPending++
          betweenWrites = false
        }
        return response
      } finally {
        configPending--
      }
    },
  }
  const command = {
    mutate: (action) => commands.push(action),
    async mutateAsync(action) {
      commands.push(action)
      events.push(action)
      commandPending = true
      try {
        if (commandHold) await commandHold.promise
      } finally {
        commandPending = false
      }
    },
    get isPending() {
      return commandPending
    },
  }
  const queries = {
    useConfigItem: (key) =>
      configSchema.categories.flatMap((category) => category.items).find((entry) => entry.key === key),
    useConfigSchema: () => ({ data: configSchema }),
    useConfigSet: () => mutation,
    useTakeoffConfirm: () => ({
      async mutateAsync(operation) {
        configPending++
        mutationListeners.forEach((listener) => listener({ type: 'updated', action: { type: 'pending' }, mutation: { options: { mutationKey: ['config-write', 'takeoff-confirm'] }, state: { variables: operation } } }))
        const request = { operation, ...deferred() }
        takeoffRequests.push(request)
        try {
          const response = await request.promise
          if (!response.ok) throw new Error(response.error ?? '合成起飞保存失败')
          configSchema = { ...configSchema, categories: configSchema.categories.map((category) => ({
            ...category, items: category.items.map((entry) => entry.key === patrol.TAKEOFF_MODE_KEY
              ? { ...entry, value: operation.mode } : entry.key === patrol.TAKEOFF_CONFIRMED_KEY ? { ...entry, value: true } : entry),
          })) }
          notify()
          return { ...response, schema: configSchema }
        } finally { configPending-- }
      },
    }),
    useConfigPending: () => configPending > 0,
    useMapPending: () => mapPending,
    useHealth: () => queryData.health,
    useGates: () => queryData.gates,
    useMaps: () => queryData.maps,
    useRoutes: () => queryData.routes,
    usePerceptionModels: () => queryData['perception-models'],
    readMapExploration: unexpectedExploration('GET'),
    useMapExplorationSet: () => ({ mutateAsync: unexpectedExploration('POST'), error: null }),
    useEngineCommand: () => command,
    useRecordedFollow: () => ({ mutateAsync: async () => { throw new Error('此夹具不应启动录制跟飞') } }),
    useRecordedFollowPending: () => false,
  }
  const qc = {
    getQueryState: ([key]) => {
      const query = key === 'config' ? queries.useConfigSchema() : queryData[key]
      return (
        query && {
          data: query.data,
          error: query.error ?? null,
          status: query.isPending ? 'pending' : query.error ? 'error' : 'success',
        }
      )
    },
    isMutating: ({ mutationKey: [key] }) => (key === 'config-write' ? configPending : mapPending ? 1 : 0),
    getQueryCache: () => ({ subscribe }),
    invalidateQueries: async () => {},
    getMutationCache: () => ({ subscribe: (listener) => { mutationListeners.add(listener); return () => mutationListeners.delete(listener) } }),
  }
  const useEngine = Object.assign((selector) => (selector ? selector(engine) : engine), {
    getState: () => engine,
    subscribe,
  })
  const useUi = Object.assign(() => ui, { getState: () => ui, subscribe })
  const shared = {
    react,
    'react/jsx-runtime': { jsx, jsxs: jsx, Fragment: 'fragment' },
    'lucide-react': Object.fromEntries(
      [
        'CheckCircle2',
        'ChevronDown',
        'CircleAlert',
        'LoaderCircle',
        'Crosshair',
        'Pause',
        'Play',
        'Square',
        'RotateCcw',
        'TriangleAlert',
      ].map((name) => [name, 'icon']),
    ),
    'radix-ui': { Collapsible: {}, AlertDialog: Object.fromEntries(['Root', 'Portal', 'Overlay', 'Content', 'Title', 'Description', 'Cancel', 'Action'].map((name) => [name, name])) },
    '@/components/shell/Panel': { Panel: 'panel', Section: 'section' },
    '@/components/ui/button': { Button: 'button' },
    '@/components/ui/tooltip': { Tip: 'tip' },
    '@/components/ui/switch': { Switch: 'switch' },
    '@/components/ui/checkbox': { Checkbox: 'checkbox' },
    '@/components/ui/segmented': { Segmented: 'segmented' },
    '@/components/ui/select': { Select: 'select' },
    '@tanstack/react-query': { useQueryClient: () => qc },
    '@/features/config/ConfigField': { ConfigControl: 'control', ConfigRow: 'row' },
    '@/lib/queries': queries,
    '@/lib/patrol-state': patrol,
    '@/lib/utils': { cn: (...classes) => classes.filter(Boolean).join(' ') },
    '@/stores/engine': { useEngine },
    '@/stores/ui': { useUi },
  }
  const preflight = await load('../src/features/patrol/Preflight.tsx', shared)
  const { PatrolPanel } = await load('../src/features/patrol/PatrolPanel.tsx', {
    ...shared,
    './Preflight': preflight,
    './LiveStatus': { LiveStatus: 'live' },
    './LastResult': { LastResult: 'last' },
    './RouteList': { RouteList: 'routes', ROUTE_KEY: '巡航航线' },
    '@/features/map/controller': { mapController: {} },
    '@/features/setup/MissingResourcesNotice': { MissingResourcesNotice: 'missing-resources' },
  })
  const renderPanel = instance(),
    renderMode = instance(),
    renderActions = instance(),
    renderDialog = instance()
  const render = () => {
    const panel = renderPanel(PatrolPanel)
    const modeElement = find(panel, (node) => node.type === preflight.ModeSection)
    const modeTree = modeElement ? renderMode(modeElement.type, modeElement.props) : null
    const footer = panel.props.footer
    const actions = renderActions(footer.type, footer.props)
    const prompt = find(actions, (node) => typeof node.type === 'function' && node.type.name === 'TakeoffDialog')
    return {
      panel,
      mode: modeTree,
      conversion: modeElement?.props.conversion,
      actions,
      dialog: prompt ? renderDialog(prompt.type, prompt.props) : null,
      prompt,
      convert: button(modeTree, '切换为航线巡航') ?? button(modeTree, '正在切换'),
    }
  }
  return {
    render,
    requests,
    explorationRequests,
    takeoffRequests,
    commands,
    snapshot,
    engine,
    ui,
    queryData,
    events,
    notify,
    queries,
    shared,
    mutation,
    config: () => configSchema,
    value: (key) => queries.useConfigItem(key)?.value,
    pending: () => configPending > 0,
    between: () => betweenWrites,
    pauseAfterConfirm: () => (holdAfterConfirm = deferred()),
    pauseCommand: () => (commandHold = deferred()),
    updateItem: (key, update) => {
      configSchema = {
        ...configSchema,
        categories: configSchema.categories.map((category) => ({
          ...category,
          items: category.items.flatMap((entry) =>
            entry.key !== key ? [entry] : update ? [{ ...entry, ...update }] : [],
          ),
        })),
      }
      notify()
    },
    setReady: (ready) => {
      configSchema = { ...configSchema, ready }
      notify()
    },
    setPending: (value) => {
      configPending = value ? 1 : 0
    },
    setMapPending: (value) => {
      mapPending = value
      notify()
    },
  }
}
const assertStart = (view, disabled) => assert.equal(Boolean(button(view.actions, '开始巡航').props.disabled), disabled)
const assertPreserved = (f) => {
  assert.deepEqual(structuredClone(f.value('巡航航线')), ['201'])
  assert.equal(routeStore.active_route_id, '202')
  assert.equal(f.commands.length, 0)
  assert.ok(f.requests.every(({ change }) => ['运行模式', '扫描方式'].includes(change.key)))
}

// 实际 SettingsPage 使用展示投影；仅旧选项的分类被移除，原schema仍完整。
{
  const f = await fixture()
  const { SettingsPage } = await load('../src/features/settings/SettingsPage.tsx', {
    ...f.shared,
    '@/lib/queries': {
      useConfigSchema: () => ({ data: schema }),
      useConfigReset: () => {
        throw new Error('挂载不应重置')
      },
    },
    '@/lib/config-visibility': visibility,
    '@/components/ui/badge': { Badge: 'badge' },
    '@/features/setup/ResourceSetupPanel': { ResourceSetupPanel: 'resource-setup' },
    '@/features/setup/MissingResourcesNotice': { MissingResourcesNotice: 'missing-resources' },
    './AboutPage': { AboutPage: 'about' },
    './OptimizationModules': { OptimizationModules: 'optimization-modules' },
  })
  const render = instance()
  const tree = render(SettingsPage)
  assert.equal(nodes(tree).filter((node) => node.type === 'row').length, 1)
  assert.equal(button(tree, '仅旧选项'), undefined)
  assert.ok(button(tree, '关于与诊断'))
  assert.equal(button(tree, '全部恢复默认'), undefined)
  f.ui.settingsSection = 'experimental'
  const trial = render(SettingsPage)
  assert.deepEqual(new Set(nodes(trial).filter((node) => node.type === 'row').map((node) => node.props.item.key)),
    new Set(['_未来新增阈值', '未来未知参数']))
  assert.match(text(trial), /全部配置的适用范围（只读）/)
  assert.match(text(trial), /不代表已验证的效果/)
  assert.equal(nodes(trial).filter((node) => node.type === 'dt').length,
    schema.categories.flatMap((category) => category.items).length)
  f.ui.experimentalUnlocked = false
  const normal = render(SettingsPage)
  assert.equal(button(normal, '实验性选项'), undefined)
  assert.equal(find(normal, (node) => node.type === 'optimization-modules'), undefined)

  assert.deepEqual(schema, original)
}
console.log(`展示投影：${hiddenKeys.length}个夹具key精确隐藏、schema不变、未知fallback及实际SettingsPage保留`)

// 挂载不迁移；外部写入/地图更新及运行状态禁止切换，停止与暂停不被转换锁影响。
{
  const f = await fixture()
  let view = f.render()
  assert.equal(f.requests.length, 0)
  assert.match(text(view.mode), /录制模式.*奇波点位巡航/)
  assertStart(view, true)
  for (const setter of [f.setPending, f.setMapPending]) {
    setter(true)
    view = f.render()
    assert.equal(view.convert.props.disabled, true)
    view.convert.props.onClick()
    assert.equal(f.requests.length, 0)
    setter(false)
  }
  f.snapshot.running = true
  view = f.render()
  assert.equal(view.convert.props.disabled, true)
  assert.equal(button(view.actions, '暂停').props.disabled, false)
  assert.equal(button(view.actions, '停止').props.disabled, false)
  view.convert.props.onClick()
  assert.equal(f.requests.length, 0)
}

// 首项确认后故意留出isMutating=false的间隔；即使乐观schema已支持航线巡航，也不得提前消失或解锁。
{
  const f = await fixture({ mode: '全地图巡航' })
  const before = f.render()
  before.convert.props.onClick()
  before.convert.props.onClick()
  assert.equal(f.requests.length, 1)
  assert.equal(f.requests[0].change.key, '扫描方式')
  assert.equal(f.requests[0].change.value, '航点位巡航')
  assertStart(f.render(), true)
  assert.match(text(f.render().mode), /奇波点位巡航/)
  const gap = f.pauseAfterConfirm()
  f.requests[0].resolve({ ok: true })
  await setImmediate()
  assert.equal(f.between(), true)
  assert.equal(f.pending(), false)
  assert.equal(f.requests.length, 1)
  assertStart(f.render(), true)
  assert.equal(f.render().convert.props.disabled, true)
  gap.resolve()
  await setImmediate()
  assert.equal(f.requests.length, 2)
  assert.equal(f.requests[1].change.key, '运行模式')
  assert.equal(f.requests[1].change.value, '全地图巡航')
  assertStart(f.render(), true)
  f.snapshot.running = true
  let view = f.render()
  assert.equal(button(view.actions, '暂停').props.disabled, false)
  assert.equal(button(view.actions, '停止').props.disabled, false)
  f.snapshot.running = false
  f.snapshot.paused = true
  assert.equal(button(f.render().actions, '继续').props.disabled, false)
  f.snapshot.paused = false
  f.requests[1].resolve({ ok: true })
  await setImmediate()
  view = f.render()
  assertStart(view, false)
  assert.equal(view.convert, undefined)
  assertPreserved(f)
}

// HTTP200业务失败和网络失败都回滚首写，不继续提交运行模式；错误保持可见且可重试。
for (const failure of ['business', 'network']) {
  const f = await fixture()
  f.render().convert.props.onClick()
  if (failure === 'business') f.requests[0].resolve({ ok: false, error: '首写拒绝' })
  else f.requests[0].reject(new Error('首写断线'))
  await setImmediate()
  const view = f.render()
  assert.equal(f.requests.length, 1)
  assert.equal(f.value('扫描方式'), '奇波点位巡航')
  assert.equal(f.value('运行模式'), '录制模式')
  assert.match(text(view.mode), /扫描方式切换失败.*首写/)
  assert.equal(view.convert.props.disabled, false)
  assertStart(view, true)
  assertPreserved(f)
}

// 次写失败保留已确认扫描方式；当原mode已经正确，schema看似有效也必须保留错误与启动锁。
for (const initialMode of ['录制模式', '全地图巡航']) {
  const f = await fixture({ mode: initialMode })
  f.render().convert.props.onClick()
  f.requests[0].resolve({ ok: true })
  await setImmediate()
  f.requests[1].resolve({ ok: false, error: '次写拒绝' })
  await setImmediate()
  let view = f.render()
  assert.equal(f.value('扫描方式'), '航点位巡航')
  assert.equal(f.value('运行模式'), initialMode)
  assert.match(text(view.mode), /扫描方式已确认，运行模式切换失败.*次写拒绝/)
  assert.equal(view.convert.props.disabled, false)
  assertStart(view, true)
  assertPreserved(f)
  view.convert.props.onClick()
  f.requests[2].resolve({ ok: true })
  await setImmediate()
  f.requests[3].resolve({ ok: true })
  await setImmediate()
  view = f.render()
  assert.equal(view.conversion.error, '')
  assertStart(view, false)
  assertPreserved(f)
}

// 只读响应只承诺会话生效，不显示写盘成功；正常模式挂载也不会补写配置。
{
  const f = await fixture()
  f.render().convert.props.onClick()
  f.requests[0].resolve({ ok: true, readonly: true })
  await setImmediate()
  f.requests[1].resolve({ ok: true, readonly: true })
  await setImmediate()
  const view = f.render()
  assert.match(text(view.mode), /当前会话生效，未写盘/)
  assert.doesNotMatch(text(view.mode), /保存成功|已保存|写盘成功/)
  assertStart(view, false)
  assertPreserved(f)
  const normal = await fixture({ mode: '全地图巡航', scan: '航点位巡航' })
  assert.equal(normal.render().convert, undefined)
  assertStart(normal.render(), false)
  assert.equal(normal.requests.length, 0)
}
console.log('显式切换：真实组件与队列验证串行await、两步失败/重试、乐观更新/双写空档锁、只读提示、运行控制保留')

const normalOptions = { mode: '全地图巡航', scan: '航点位巡航' }
const segment = (view, label) =>
  find(view.mode, (node) => node.type === 'segmented' && node.props['aria-label'] === label)
const clickStart = (f) => button(f.render().actions, '开始巡航').props.onClick()
const preservedSelection = (f) => {
  assert.deepEqual(structuredClone(f.value('巡航航线')), ['201'])
  assert.equal(f.value('地图'), 'test')
  assert.equal(f.queryData.routes.data.route_store.active_route_id, '202')
}

const controlModes = [patrol.PATROL_CAMERA, patrol.PATROL_WASD]
const assertControlsLocked = (view, locked) => {
  for (const label of ['转向控制', '导航选择']) {
    const control = segment(view, label)
    if (control && locked) assert.ok(control.props.options.every((option) => option.disabled))
  }
  for (const fieldset of nodes(view.mode).filter((node) => node.type === 'fieldset')) assert.equal(fieldset.props.disabled, locked)
}
// 新展示：普通会话不挂载实验分段；旧选择保值，用户明确恢复。
{
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_AA, experimentalUnlocked: false })
  let view = f.render()
  assert.equal(segment(view, '导航选择'), undefined)
  assert.equal(segment(view, '发现识别方式'), undefined)
  assert.doesNotMatch(text(view.mode), /AA|方案|世界.*浮标/)
  assert.match(text(view.mode), /北向锁定方向/)
  assert.equal(f.requests.length, 0)
  f.updateItem(patrol.PERCEPTION_MODE_KEY, { value: 'shadow' })
  view = f.render()
  button(view.mode, '切换到标准识别').props.onClick()
  assert.equal(f.requests[0].change.value, 'existing')
  f.requests[0].resolve({ ok: true })
  await setImmediate()
  f.updateItem(patrol.PATROL_SCHEME_KEY, { value: patrol.PATROL_SCHEME_A })
  assertStart(f.render(), true)
  button(f.render().mode, '切换到推荐导航').props.onClick()
  assert.equal(f.requests[1].change.value, patrol.PATROL_SCHEME_AA)
  f.requests[1].resolve({ ok: true })
  await setImmediate()
  assertStart(f.render(), false)
  preservedSelection(f)
}
for (const active of ['enabled', 'running', 'paused', 'preparing']) {
  const f = await fixture(normalOptions)
  f.snapshot[active] = true
  const view = f.render()
  assertControlsLocked(view, true)
  segment(view, '导航选择').props.onValueChange(patrol.PATROL_SCHEME_AA)
  assert.equal(f.requests.length, 0)
  assert.equal(button(view.actions, '停止').props.disabled, false)
}
for (const failure of ['business', 'network']) {
  const f = await fixture(normalOptions)
  segment(f.render(), '导航选择').props.onValueChange(patrol.PATROL_SCHEME_AA)
  assertControlsLocked(f.render(), true)
  if (failure === 'business') f.requests[0].resolve({ ok: false, error: '保存拒绝' })
  else f.requests[0].reject(new Error('网络失败'))
  await setImmediate()
  assert.equal(f.value(patrol.PATROL_SCHEME_KEY), patrol.PATROL_SCHEME_B)
  assert.match(text(f.render().mode), /配置保存失败/)
  preservedSelection(f)
}
for (const value of [patrol.PATROL_SCHEME_A, patrol.PATROL_SCHEME_C, '未知导航']) {
  const f = await fixture({ ...normalOptions, scheme: value })
  assertStart(f.render(), true)
  clickStart(f)
  await setImmediate()
  assert.equal(f.commands.length, 0)
  assert.equal(f.requests.length, 0)
}
console.log('巡航控件：普通/实验展示、显式恢复、旧版禁选、写锁与失败回滚通过')

// 已经 hybrid 不补写；持有启动命令响应时同步双击也只能发一次。
for (const steer of controlModes) {
  const f = await fixture({ ...normalOptions, steer })
  const hold = f.pauseCommand()
  const start = button(f.render().actions, '开始巡航')
  start.props.onClick()
  start.props.onClick()
  await setImmediate()
  assert.equal(f.requests.length, 0)
  assert.deepEqual(f.commands, ['start'])
  assertStart(f.render(), true)
  hold.resolve()
  await setImmediate()
  assertStart(f.render(), false)
}
for (const steer of controlModes) {
  for (const readonly of [false, true]) {
    const f = await fixture({ ...normalOptions, steer, calibration: '仅大地图', readonly })
    const before = f.render()
    assert.equal(f.requests.length, 0)
    const start = button(before.actions, '开始巡航')
    start.props.onClick()
    start.props.onClick()
    await setImmediate()
    assert.equal(f.requests.length, 1)
    assert.equal(f.requests[0].change.key, patrol.PATROL_CALIBRATION_KEY)
    assert.equal(f.requests[0].change.value, patrol.PATROL_HYBRID)
    assert.equal(f.value(patrol.PATROL_CALIBRATION_KEY), patrol.PATROL_HYBRID)
    assert.equal(f.commands.length, 0) // 乐观hybrid不能代替响应确认。
    assertStart(f.render(), true)
    assert.ok(segment(f.render(), '转向控制').props.options.every((option) => option.disabled))
    assertControlsLocked(f.render(), true)
    segment(f.render(), '导航选择').props.onValueChange(patrol.PATROL_SCHEME_B)
    assert.equal(f.requests.length, 1)
    assert.ok(find(f.render().panel, (node) => node.type === 'routes').props.locked)
    const gap = f.pauseAfterConfirm()
    f.requests[0].resolve({ ok: true, readonly })
    await setImmediate()
    assert.equal(f.pending(), false)
    assertStart(f.render(), true)
    start.props.onClick()
    await setImmediate()
    assert.equal(f.requests.length, 1)
    assert.equal(f.commands.length, 0)
    gap.resolve()
    await setImmediate()
    assert.deepEqual(f.events, ['write:校准策略', 'start'])
    if (readonly) assert.match(text(f.render().actions), /当前会话生效，未写盘/)
    assert.doesNotMatch(text(f.render().actions), /保存成功|已保存|写盘成功/)
    preservedSelection(f)
  }
  for (const failure of ['business', 'network', 'unconfirmed']) {
    const f = await fixture({ ...normalOptions, steer, calibration: '仅大地图' })
    clickStart(f)
    await setImmediate()
  await setImmediate()
    if (failure === 'business') f.requests[0].resolve({ ok: false, error: '校准拒绝' })
    else if (failure === 'network') f.requests[0].reject(new Error('校准断线'))
    else {
      const responseSchema = structuredClone(f.config())
      responseSchema.categories[0].items.find((entry) => entry.key === patrol.PATROL_CALIBRATION_KEY).value = '仅大地图'
      f.requests[0].resolve({ ok: true, schema: responseSchema })
    }
    await setImmediate()
    assert.equal(f.commands.length, 0)
    assert.match(text(f.render().actions), /校准策略设置失败|启动已取消/)
    assert.equal(f.value(patrol.PATROL_CALIBRATION_KEY), '仅大地图')
    assertStart(f.render(), false)
    preservedSelection(f)
  }
}
console.log('固定混合：两mode挂载零写、hybrid不补写、先写后start、双击/跨await锁、失败/未确认不start、readonly会话语义')

// 变化不需要重渲染也必须取消；关键值恢复原状仍不能继续这次点击。
const changes = [
  [
    'active',
    (f) => {
      f.snapshot.enabled = true
    },
  ],
  [
    'disconnect',
    (f) => {
      f.engine.connected = false
    },
  ],
  [
    'map',
    (f) => {
      f.ui.mapId = 'other'
    },
  ],
  ['selection', (f) => f.updateItem('巡航航线', { value: [] })],
  ['scheme', (f) => f.updateItem(patrol.PATROL_SCHEME_KEY, { value: patrol.PATROL_SCHEME_AA })],
  ['steer', (f) => f.updateItem(patrol.PATROL_STEER_KEY, { value: patrol.PATROL_WASD })],
  ['legacy', (f) => f.updateItem('运行模式', { value: '录制模式' })],
  [
    'gates',
    (f) => {
      f.queryData.gates.data.rows[0].ok = false
    },
  ],
  [
    'gateDetail',
    (f) => {
      f.queryData.gates.data.rows[0].text = '条件已变化'
    },
  ],
  ['missingCalibration', (f) => f.updateItem(patrol.PATROL_CALIBRATION_KEY, null)],
  ['schemaNotReady', (f) => f.setReady(false)],
  [
    'mapsError',
    (f) => {
      f.queryData.maps.error = new Error('目录失败')
    },
  ],
  [
    'routeChange',
    (f) => {
      f.queryData.routes.data.route_store.routes[0].waypoints.push({ x: 2, y: 3 })
    },
  ],
  ['mapPending', (f) => f.setMapPending(true)],
  ['configPending', (f) => f.setPending(true)],
]
for (const [name, change] of changes) {
  const f = await fixture({ ...normalOptions, calibration: '仅大地图' })
  clickStart(f)
  await setImmediate()
  const gap = f.pauseAfterConfirm()
  f.requests[0].resolve({ ok: true })
  await setImmediate()
  change(f)
  f.notify()
  gap.resolve()
  await setImmediate()
  assert.equal(f.commands.length, 0, name)
  if (name !== 'active') assert.match(text(f.render().actions), /启动已取消/, name)
}
for (const steer of controlModes) {
  for (const stage of ['response', 'confirmed']) {
    for (const restore of [false, true]) {
      const f = await fixture({ ...normalOptions, steer, calibration: '仅大地图' })
      clickStart(f)
    await setImmediate()
  await setImmediate()
      assert.equal(f.commands.length, 0)
      const gap = stage === 'confirmed' ? f.pauseAfterConfirm() : null
      if (gap) {
        f.requests[0].resolve({ ok: true })
        await setImmediate()
        assert.equal(f.pending(), false)
      }
      f.updateItem(patrol.PATROL_SCHEME_KEY, { value: patrol.PATROL_SCHEME_AA })
      if (restore) f.updateItem(patrol.PATROL_SCHEME_KEY, { value: patrol.PATROL_SCHEME_B })
      if (gap) gap.resolve()
      else f.requests[0].resolve({ ok: true })
      await setImmediate()
      assert.equal(f.commands.length, 0, `${steer}/${stage}/${restore}`)
      assert.match(text(f.render().actions), /启动已取消/)
      assert.equal(f.requests.length, 1)
      assert.equal(f.requests[0].change.key, patrol.PATROL_CALIBRATION_KEY)
      preservedSelection(f)
    }
  }
}
console.log('方案启动竞态：两mode等待响应/确认空档中切换B均取消，恢复A也不能继续原启动')

for (const key of ['enabled', 'running', 'paused']) {
  const f = await fixture({ ...normalOptions, calibration: '仅大地图' })
  clickStart(f)
  await setImmediate()
  f.snapshot[key] = true
  f.notify()
  const active = f.render()
  assert.equal(button(active.actions, '停止').props.disabled, false)
  if (key === 'running') assert.equal(button(active.actions, '暂停').props.disabled, false)
  if (key === 'paused') assert.equal(button(active.actions, '继续').props.disabled, false)
  f.requests[0].resolve({ ok: true })
  await setImmediate()
  assert.equal(f.commands.length, 0)
}
for (const [key, alternate] of [
  ['connected', false],
  ['mapId', 'other'],
]) {
  const f = await fixture({ ...normalOptions, calibration: '仅大地图' })
  clickStart(f)
  await setImmediate()
  const owner = key === 'connected' ? f.engine : f.ui
  const previous = owner[key]
  owner[key] = alternate
  f.notify()
  owner[key] = previous
  f.notify()
  f.requests[0].resolve({ ok: true })
  await setImmediate()
  assert.equal(f.commands.length, 0)
  assert.match(text(f.render().actions), /启动已取消/)
}
{
  const f = await fixture(normalOptions)
  const stale = button(f.render().actions, '开始巡航')
  f.engine.connected = false
  stale.props.onClick()
  assert.equal(f.commands.length, 0)
  assert.equal(f.requests.length, 0)
}
{
  const f = await fixture(normalOptions)
  const view = f.render()
  assert.deepEqual(structuredClone(f.value(patrol.MAP_EXPLORATION_KEY)), {})
  assert.equal(f.value(patrol.MINIMAP_MASK_KEY), false)
  assert.ok(!nodes([view.panel, view.mode, view.actions]).some((node) =>
    node.type?.name === 'MaskOptions' || node.type?.name === 'ExplorationDialog' ||
      node.props['aria-label'] === patrol.MINIMAP_MASK_KEY))
  assert.doesNotMatch(text([view.panel, view.mode, view.actions]), /小地图图标遮挡掩膜|解谜和调查探索度/)
  clickStart(f)
  await setImmediate()
  assert.deepEqual(f.commands, ['start'], '首轮没有探索偏好也能直接启动')
  assert.deepEqual(f.explorationRequests, [], '未发送探索度 GET 或 POST')
  assert.deepEqual(f.requests, [], '没有隐式配置写入')
  assert.equal(f.render().prompt.props.prompt, null)
}

// 在剩余的校准写入、起飞弹窗和原子确认等待点验证同一份完整启动 token。
async function awaitStartPhase(f, phase) {
  clickStart(f)
  await setImmediate()
  assert.deepEqual(f.commands, [], `确实停在 ${phase} 等待点`)
  if (phase === 'calibration') {
    assert.equal(f.requests.length, 1)
    assert.equal(f.requests[0].change.key, patrol.PATROL_CALIBRATION_KEY)
    return () => f.requests[0].resolve({ ok: true })
  }
  const stale = f.render().prompt
  assert.ok(stale.props.prompt, '起飞弹窗已打开')
  if (phase === 'takeoff-save') {
    stale.props.onChoose('双击空格')
    await setImmediate()
    assert.equal(f.takeoffRequests.length, 1)
    assert.deepEqual(f.commands, [])
    return () => f.takeoffRequests[0].resolve({ ok: true })
  }
  return () => stale.props.onChoose('长按空格')
}
const startPhases = ['calibration', 'takeoff-dialog', 'takeoff-save']
const phaseOptions = (phase) => phase === 'calibration' ? { calibration: '仅大地图' } : { takeoffConfirmed: false }
for (const phase of startPhases) {
  for (const change of ['map', 'page', 'route', 'scheme', 'mask']) {
    const f = await fixture({ ...normalOptions, ...phaseOptions(phase) })
    const resume = await awaitStartPhase(f, phase)
    if (change === 'map' || change === 'page') {
      const key = change === 'map' ? 'mapId' : 'page'
      const previous = f.ui[key]
      f.ui[key] = change === 'map' ? 'other' : 'settings'
      f.notify()
      f.ui[key] = previous
      f.notify()
    } else {
      const key = change === 'route' ? '巡航航线' : change === 'scheme' ? patrol.PATROL_SCHEME_KEY : patrol.MINIMAP_MASK_KEY
      const previous = f.value(key)
      f.updateItem(key, { value: change === 'route' ? [] : change === 'scheme' ? patrol.PATROL_SCHEME_AA : true })
      f.updateItem(key, { value: previous })
    }
    resume()
    await setImmediate()
    assert.equal(f.commands.length, 0, `${phase}/${change}`)
    assert.match(text(f.render().actions), /启动已取消/)
  }
}
console.log('首轮无探索偏好直接启动且零探索请求；跨校准写入、起飞弹窗和起飞保存的上下文往返仍取消')

// 解锁也不在巡航提供选择；保存的试验仍由启动门控判断，可显式切回且不重置导航或模型。
for (const steer of controlModes) {
  const f = await fixture({ ...normalOptions, steer, scheme: patrol.PATROL_SCHEME_DEFAULT, experimentalUnlocked: true,
    perception: 'shadow', model: 'synthetic-model' })
  let view = f.render()
  assert.equal(segment(view, '发现识别方式'), undefined)
  assert.match(text(view.mode), /在设置的实验性选项中管理/)
  assert.equal(f.requests.length, 0)
  for (const key of ['enabled', 'running', 'paused', 'preparing']) {
    f.snapshot[key] = true
    const restore = button(f.render().mode, '切换到标准识别')
    assert.equal(restore.props.disabled, true)
    restore.props.onClick()
    assert.equal(f.requests.length, 0)
    f.snapshot[key] = false
  }
  button(f.render().mode, '切换到标准识别').props.onClick()
  assert.deepEqual(structuredClone(f.requests[0].change), { kind: 'set', key: patrol.PERCEPTION_MODE_KEY, value: 'existing' })
  f.requests[0].resolve({ ok: true })
  await setImmediate()
  view = f.render()
  assert.equal(segment(view, '发现识别方式'), undefined)
  assert.equal(button(view.mode, '切换到标准识别'), undefined)
  assert.equal(f.value(patrol.PATROL_SCHEME_KEY), patrol.PATROL_SCHEME_DEFAULT)
  assert.equal(f.value(patrol.PERCEPTION_MODEL_KEY), 'synthetic-model')
  assertStart(view, false)
  preservedSelection(f)
}
// 同步 QueryClient 观察指纹与状态；中途变化再恢复，也不得继续旧点击。
for (const phase of startPhases) {
  for (const change of ['fingerprint', 'error', 'pending', 'unusable', 'model', 'mode']) {
    const f = await fixture({ ...normalOptions, ...phaseOptions(phase), scheme: patrol.PATROL_SCHEME_DEFAULT,
      perception: 'eggtrial', model: 'synthetic-model' })
    const resume = await awaitStartPhase(f, phase)
    if (change === 'model' || change === 'mode') {
      const key = change === 'model' ? patrol.PERCEPTION_MODEL_KEY : patrol.PERCEPTION_MODE_KEY
      const previous = f.value(key)
      f.updateItem(key, { value: change === 'model' ? 'changed-model' : 'shadow' })
      f.updateItem(key, { value: previous })
    } else {
      const query = f.queryData['perception-models']
      const previous = structuredClone(query)
      if (change === 'fingerprint') query.data.selected.fingerprint = 'model-fingerprint-b'
      if (change === 'error') query.error = new Error('模型目录读取失败')
      if (change === 'pending') query.isPending = true
      if (change === 'unusable') query.data.models[0].usable = false
      f.notify()
      Object.assign(query, previous)
      f.notify()
    }
    resume()
    await setImmediate()
    assert.equal(f.commands.length, 0, `${phase}/${change}`)
    assert.match(text(f.render().actions), /启动已取消/)
  }
}
for (const perception of ['shadow', 'eggtrial']) {
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_DEFAULT,
    perception, model: 'synthetic-model' })
  clickStart(f)
  await setImmediate()
  assert.deepEqual(structuredClone(f.commands), [{ action: 'start', expected_perception: 'model-fingerprint-a' }])
  assert.equal(f.requests.length, 0)
}
{
  const f = await fixture(normalOptions)
  f.queryData['perception-models'] = { isPending: true, error: new Error('默认不依赖模型') }
  assertStart(f.render(), false)
  clickStart(f)
  await setImmediate()
  assert.deepEqual(f.commands, ['start'])
}
console.log('发现识别：默认零写、导航隔离、模型指纹与状态变化锁存、启动传递冻结指纹')

// AA使用实际ModeSection/ActionBar与配置队列，不切发现方式或校准策略。
{
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_DEFAULT, aaAvailable: true, legacyEnabled: false })
  let view = f.render()
  assert.deepEqual(Array.from(segment(view, '导航选择').props.options, (option) => option.label), ['推荐导航', '基准导航', '预留导航'])
  assert.equal(f.value(patrol.PATROL_SCHEME_KEY), patrol.PATROL_SCHEME_DEFAULT)
  assert.equal(f.requests.length, 0)
  segment(view, '导航选择').props.onValueChange(patrol.PATROL_SCHEME_AA)
  assert.equal(f.requests.length, 1)
  assert.equal(f.requests[0].change.value, '方案 AA Autopilot（及时领取实验）')
  f.requests[0].resolve({ ok: true })
  await setImmediate()
  view = f.render()
  assert.match(text(view.mode), /北向锁定方向/)
  assert.match(text(view.mode), /前台镜头转向/)
  assert.match(text(view.mode), /前台镜头转向/)
  assert.match(text(view.mode), /前台镜头转向/)
  assert.equal(segment(view, '发现识别方式'), undefined)
  assert.equal(f.value(patrol.PERCEPTION_MODE_KEY), 'existing')
  assert.equal(f.value(patrol.PERCEPTION_MODEL_KEY), '')
  assert.equal(f.value('B实测航迹镜头纠正'), true)
  assert.equal(f.commands.length, 0)
}
for (const failure of ['business', 'network']) {
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_DEFAULT, aaAvailable: true })
  segment(f.render(), '导航选择').props.onValueChange(patrol.PATROL_SCHEME_AA)
  if (failure === 'business') f.requests[0].resolve({ ok: false, error: 'AA保存拒绝' })
  else f.requests[0].reject(new Error('AA网络失败'))
  await setImmediate()
  assert.equal(f.value(patrol.PATROL_SCHEME_KEY), patrol.PATROL_SCHEME_DEFAULT)
  assert.match(text(f.render().mode), /配置保存失败/)
}
for (const [key, value] of [[patrol.PATROL_STEER_KEY, patrol.PATROL_WASD], [patrol.PATROL_BACKGROUND_KEY, true],
  [patrol.PATROL_TWO_STAGE_KEY, true], [patrol.PATROL_RECOVERY_KEY, true], [patrol.PATROL_CALIBRATION_KEY, '仅大地图']]) {
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_AA })
  f.updateItem(key, { value })
  const view = f.render()
  assertStart(view, true)
  assert.equal(segment(view, '导航选择').props.options.find((option) => option.value === patrol.PATROL_SCHEME_AA).disabled, true)
  clickStart(f)
  await setImmediate()
  assert.equal(f.commands.length, 0)
  assert.equal(f.requests.length, 0)
  assert.equal(f.value(key), value)
}
for (const calibration of [patrol.PATROL_HYBRID, patrol.PATROL_MINIMAP]) {
  for (const perception of ['existing', 'shadow', 'eggtrial']) {
    const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_AA, calibration, perception,
      model: perception === 'existing' ? '' : 'synthetic-model' })
    if (perception === 'existing') f.queryData['perception-models'] = { isPending: true, error: new Error('无需模型') }
    assertStart(f.render(), false)
    clickStart(f)
    await setImmediate()
    assert.deepEqual(structuredClone(f.commands), perception === 'existing' ? ['start']
      : [{ action: 'start', expected_perception: 'model-fingerprint-a' }])
    assert.equal(f.requests.length, 0)
    assert.equal(f.value(patrol.PATROL_CALIBRATION_KEY), calibration)
    assert.equal(f.value('B实测航迹镜头纠正'), true)
  }
}
for (const perception of ['shadow', 'eggtrial']) {
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_AA, perception, model: '' })
  assertStart(f.render(), true)
  assert.match(text(f.render().actions), /明确选择发现识别模型/)
}
for (const [key, next] of [[patrol.PATROL_SCHEME_KEY, patrol.PATROL_SCHEME_DEFAULT],
  [patrol.PATROL_CALIBRATION_KEY, patrol.PATROL_MINIMAP], [patrol.PATROL_STEER_KEY, patrol.PATROL_WASD],
  [patrol.PATROL_BACKGROUND_KEY, true], [patrol.PATROL_TWO_STAGE_KEY, true], [patrol.PATROL_RECOVERY_KEY, true],
  ['B实测航迹镜头纠正', false], [patrol.PERCEPTION_MODE_KEY, 'shadow']]) {
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_AA, takeoffConfirmed: false })
  const resume = await awaitStartPhase(f, 'takeoff-dialog')
  const before = f.value(key)
  f.updateItem(key, { value: next })
  f.updateItem(key, { value: before })
  resume()
  await setImmediate()
  assert.equal(f.commands.length, 0, key)
  assert.match(text(f.render().actions), /启动已取消/)
}
console.log('AA实际组件：显式raw保存/失败回滚、北向说明、三识别模式、镜头前台门控、保留校准策略与完整准备取消通过')

// 连续识别/站点绑定支持AA规则/CNN融合与影子；模型与运行写锁门仍保留。
for (const [key, , alternative] of optimizationDefaults.filter(([key]) => ['AA图标时序识别', 'AA固定站点绑定'].includes(key))) {
  for (const perception of ['shadow', 'eggtrial']) {
    const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_AA, perception, model: 'synthetic-model' })
    assertStart(f.render(), false, '两新模块legacy不额外限制原模型试用')
    f.updateItem(key, { value: alternative })
    assertStart(f.render(), false, '新模块允许同帧融合与影子')
    assert.equal(f.value(key), alternative, '不自动替换已保存选择')
    f.snapshot.running = true
    assert.equal(button(f.render().actions, '暂停').props.disabled, false)
    assert.equal(button(f.render().actions, '停止').props.disabled, false)
    f.snapshot.running = false
    f.snapshot.paused = true
    assert.equal(button(f.render().actions, '停止').props.disabled, false)
    f.snapshot.paused = false
    f.updateItem(patrol.PATROL_SCHEME_KEY, { value: patrol.PATROL_SCHEME_DEFAULT })
    assertStart(f.render(), false, 'A不受AA连续识别/站点绑定组合限制')
  }
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_AA, takeoffConfirmed: false })
  f.updateItem(key, { value: alternative })
  assertStart(f.render(), false, 'AA+现有识别允许新变体')
  const resume = await awaitStartPhase(f, 'takeoff-dialog')
  f.updateItem(patrol.PERCEPTION_MODE_KEY, { value: 'shadow' })
  f.updateItem(patrol.PERCEPTION_MODE_KEY, { value: 'existing' })
  resume()
  await setImmediate()
  assert.equal(f.commands.length, 0, `${key}准备期间识别方式往返仍取消启动`)
  assert.match(text(f.render().actions), /启动已取消/)
}

// 模块不可用只阻新一轮AA；完整选择和所选变体身份/可用性变化取消准备，评分文案不参与token。
for (const moduleIndex of [7, 8, 9]) for (const flag of ['available', 'runtime_available']) {
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_AA })
  const selected = f.config().experiments.modules[moduleIndex].variants[0]
  selected[flag] = false
  selected.unavailable_reason = '合成资源不可用'
  f.notify()
  assertStart(f.render(), true)
  assert.match(text(f.render().actions), /导航模块.*合成资源不可用/)
  clickStart(f)
  await setImmediate()
  assert.equal(f.commands.length, 0)
  assert.equal(f.requests.length, 0)
  f.snapshot.running = true
  assert.equal(button(f.render().actions, '暂停').props.disabled, false)
  assert.equal(button(f.render().actions, '停止').props.disabled, false)
  f.snapshot.running = false
  f.updateItem(patrol.PATROL_SCHEME_KEY, { value: patrol.PATROL_SCHEME_DEFAULT })
  assertStart(f.render(), false, 'A不受AA影子资源缺失影响')
}
for (const [key, value, alternative] of optimizationDefaults) {
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_AA, takeoffConfirmed: false })
  const resume = await awaitStartPhase(f, 'takeoff-dialog')
  f.updateItem(key, { value: alternative })
  f.updateItem(key, { value })
  resume()
  await setImmediate()
  assert.equal(f.commands.length, 0, `${key}变化往返仍取消`)
  assert.match(text(f.render().actions), /启动已取消/)
}
for (const moduleIndex of [0, 8, 9]) for (const [field, value] of [['available', false], ['runtime_available', false], ['version', 'changed-v2']]) {
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_AA, takeoffConfirmed: false })
  const selected = f.config().experiments.modules[moduleIndex].variants[0]
  const previous = selected[field]
  const resume = await awaitStartPhase(f, 'takeoff-dialog')
  selected[field] = value
  f.notify()
  selected[field] = previous
  f.notify()
  resume()
  await setImmediate()
  assert.equal(f.commands.length, 0, field)
  assert.match(text(f.render().actions), /启动已取消/)
}
{
  const f = await fixture({ ...normalOptions, scheme: patrol.PATROL_SCHEME_AA, takeoffConfirmed: false })
  const resume = await awaitStartPhase(f, 'takeoff-save')
  const catalog = f.config().experiments
  Object.assign(catalog.modules[0].variants[0], { expected_score: -1, measured_score: 0, evidence: 'new.md',
    measurement_scope: '只更新说明', checked_at: 123 })
  catalog.modules[0].variants[1].version = 'unselected-v2'
  f.notify()
  resume()
  await setImmediate()
  assert.deepEqual(f.commands, ['start'], '评分/范围/时间/未选变体版本变化不取消准备')
}
console.log('AA模块启动通过：仅AA不可用阻新启动、暂停停止保留、11项选择往返/版本/可用性锁存取消、评分与时间不入token')

console.log(
  '启动竞态：await后active/disconnect/map/选择/方案/转向/旧模式/门控/目录变化取消，恢复原值仍需重新点击，暂停停止保留',
)
